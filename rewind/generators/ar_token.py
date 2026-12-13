"""AR-Token generator: k-means codebook over 4-channel steps, per-frame player attention and causal time attention."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .. import config
from ..dtg.segments import HP
from ..dtg.model import ContextEncoder, sinusoidal


def codebook_path():
    return config.DATA / "v2_token_codebook.npz"


def build_codebook(ds, n_tok=None, n_sample=2_000_000, seed=0, out=None):
    from sklearn.cluster import MiniBatchKMeans
    n_tok = n_tok or HP["N_TOK"]
    out = out or codebook_path()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(len(ds), n_sample // HP["T_F"] // 10), replace=False)
    buf = []
    for k in idx:
        it = ds[int(k)]
        buf.append(it["fut"][it["alive"] > 0.5])
    X = np.concatenate(buf)
    km = MiniBatchKMeans(n_clusters=n_tok, random_state=seed, n_init=4, batch_size=8192).fit(X)
    np.savez(out, centers=km.cluster_centers_.astype(np.float32))
    return out


class ARBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(d) for _ in range(3))
        self.attn_a = nn.MultiheadAttention(d, heads, batch_first=True)
        self.attn_t = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, Tf, A, D = x.shape
        h = self.ln1(x).reshape(B * Tf, A, D)
        x = x + self.attn_a(h, h, h, need_weights=False)[0].reshape(B, Tf, A, D)
        h = self.ln2(x).permute(0, 2, 1, 3).reshape(B * A, Tf, D)
        mask = torch.triu(torch.ones(Tf, Tf, device=x.device, dtype=torch.bool), 1)
        h = self.attn_t(h, h, h, attn_mask=mask, need_weights=False)[0]
        x = x + h.reshape(B, A, Tf, D).permute(0, 2, 1, 3)
        return x + self.mlp(self.ln3(x))


class ARTokenV2(nn.Module):
    def __init__(self, n_champ, centers=None, n_tok=None, d=192, L=4):
        super().__init__()
        n_tok = n_tok or HP["N_TOK"]
        if centers is None:
            centers = np.load(codebook_path())["centers"]
        assert centers.shape == (n_tok, HP["VC"]), centers.shape
        self.ctx = ContextEncoder(n_champ)
        self.register_buffer("centers", torch.tensor(np.asarray(centers), dtype=torch.float32))
        self.emb = nn.Embedding(n_tok + 1, d)
        self.ctx_proj = nn.Linear(HP["D_CTX"], d)
        self.blocks = nn.ModuleList([ARBlock(d, HP["N_HEAD"]) for _ in range(L)])
        self.out = nn.Linear(d, n_tok)
        self.n_tok = n_tok

    def tokenize(self, y):
        d2 = ((y[..., None, :] - self.centers[None, None, None]) ** 2).sum(-1)
        return d2.argmin(-1)

    def _trunk(self, tok_in, batch):
        B, Tf, A = tok_in.shape
        ctx = self.ctx(batch["past"], batch["champ"], torch.zeros_like(batch["patch"]), batch["mob"])
        x = self.emb(tok_in) + self.ctx_proj(ctx)[:, None]
        x = x + sinusoidal(torch.arange(Tf, device=x.device), x.shape[-1])[None, :, None]
        for b in self.blocks:
            x = b(x)
        return self.out(x)

    def forward(self, batch, y0):
        tok = self.tokenize(y0)
        bos = torch.full_like(tok[:, :1], self.n_tok)
        return self._trunk(torch.cat([bos, tok[:, :-1]], 1), batch), tok

    def sample(self, batch, K, temp=1.0):
        B, A = batch["champ"].shape
        Tf = HP["T_F"]
        outs = []
        for _ in range(K):
            tok = torch.full((B, 1, A), self.n_tok, device=batch["past"].device, dtype=torch.long)
            for _t in range(Tf):
                logits = self._trunk(tok, batch)[:, -1] / temp
                nxt = torch.multinomial(logits.softmax(-1).reshape(B * A, -1), 1)
                tok = torch.cat([tok, nxt.reshape(B, 1, A)], 1)
            outs.append(self.centers[tok[:, 1:]])
        return torch.stack(outs, 1)

    def loss(self, batch, y0, beta=None):
        logits, tok = self(batch, y0)
        w = batch["alive"].reshape(-1)
        return (F.cross_entropy(logits.reshape(-1, self.n_tok), tok.reshape(-1), reduction="none") * w).sum() / w.sum().clamp(1)
