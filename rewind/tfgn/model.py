"""TFGN: edge-aware graph attention over players per frame, a Transformer over frames, last-frame readout."""
import math
import torch
import torch.nn as nn
from .features import N_FEAT, standardize, select_last_k, node_features, edge_features, frame_trends

HP = dict(d=128, gat_layers=2, gat_heads=8, edge_d=64, temporal_layers=2, temporal_heads=4,
          dropout=0.1, champ_dim=16, max_frames=32, alpha=0.6, gamma=2.5,
          lr=3e-4, weight_decay=0.01, epochs=50, batch=64, warmup=3, ema_decay=0.999)


class EdgeAwareGAT(nn.Module):
    def __init__(self, d, heads, edge_d):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.Wl = nn.Linear(d, d)
        self.Wr = nn.Linear(d, d)
        self.We = nn.Linear(edge_d, d)
        self.Wv = nn.Linear(d, d)
        self.a = nn.Parameter(torch.zeros(heads, self.dh))
        self.leaky = nn.LeakyReLU(0.2)
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        nn.init.xavier_uniform_(self.a)

    def forward(self, h, e, mask):
        G, M, d = h.shape
        hl = self.Wl(h).view(G, M, self.h, self.dh)
        hr = self.Wr(h).view(G, M, self.h, self.dh)
        ee = self.We(e).view(G, M, M, self.h, self.dh)
        s = self.leaky(hl[:, :, None] + hr[:, None, :] + ee)
        score = (s * self.a).sum(-1)
        score = score.masked_fill(~mask[..., None], float("-inf"))
        alpha = torch.nan_to_num(torch.softmax(score, dim=2), nan=0.0)
        v = self.Wv(h).view(G, M, self.h, self.dh)
        ctx = (alpha[..., None] * v[:, None]).sum(2).reshape(G, M, d)
        return self.norm(h + self.out(ctx))


class SinusoidalPE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.register_buffer("div", torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d)))

    def forward(self, x):
        L = x.size(-2)
        pos = torch.arange(L, device=x.device).unsqueeze(1).float()
        pe = torch.zeros(L, self.d, device=x.device, dtype=x.dtype)
        pe[:, 0::2] = torch.sin(pos * self.div)
        pe[:, 1::2] = torch.cos(pos * self.div)
        return x + pe


class TFGN(nn.Module):
    def __init__(self, champ_table, feat_median, feat_scale, d=128, gat_layers=2, gat_heads=8, edge_d=64,
                 temporal_layers=2, temporal_heads=4, dropout=0.1, champ_dim=16, max_frames=32, n_feat=N_FEAT,
                 use_temporal=True):
        super().__init__()
        self.d, self.max_frames, self.n_feat = d, max_frames, n_feat
        self.register_buffer("champ_table", torch.as_tensor(champ_table, dtype=torch.float32))
        self.register_buffer("feat_median", torch.as_tensor(feat_median, dtype=torch.float32))
        self.register_buffer("feat_scale", torch.as_tensor(feat_scale, dtype=torch.float32))
        self.champ_proj = nn.Sequential(nn.Linear(self.champ_table.shape[1], champ_dim), nn.GELU(),
                                        nn.Linear(champ_dim, champ_dim))
        node_in = n_feat + 3 + 3 + champ_dim
        self.proj_player = nn.Sequential(nn.Linear(node_in, d), nn.GELU(), nn.Linear(d, d))
        self.proj_pp = nn.Linear(9, edge_d)
        self.gats = nn.ModuleList([EdgeAwareGAT(d, gat_heads, edge_d) for _ in range(gat_layers)])
        self.use_temporal = use_temporal
        if use_temporal:
            self.pe = SinusoidalPE(d)
            enc = nn.TransformerEncoderLayer(d, temporal_heads, dim_feedforward=2 * d, dropout=dropout,
                                             batch_first=True, activation="gelu")
            self.tenc = nn.TransformerEncoder(enc, temporal_layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d, 1)

    def frames(self, X, time_mask, node_mask, team):
        champ_idx = X[..., -1].amax(dim=1).long().clamp(min=0)
        X = standardize(X[..., :self.n_feat], self.feat_median, self.feat_scale)
        if X.shape[1] > self.max_frames:
            Xk, kmask = select_last_k(X, time_mask, self.max_frames)
        else:
            Xk, kmask = X, time_mask
        B, K, N, _ = Xk.shape
        player = torch.cat([node_features(Xk), frame_trends(Xk)], dim=-1)
        ce = self.champ_proj(self.champ_table[champ_idx])
        player = torch.cat([player, ce[:, None].expand(B, K, N, -1)], dim=-1)
        pp, pp_mask = edge_features(Xk, node_mask, team)
        G = B * K
        h = self.proj_player(player).reshape(G, N, self.d)
        e = self.proj_pp(pp).reshape(G, N, N, -1)
        emask = pp_mask.reshape(G, N, N)
        h = self.spatial(h, e, emask, node_mask)
        return h.reshape(B, K, N, self.d), kmask

    def spatial(self, h, e, emask, node_mask):
        for gat in self.gats:
            h = gat(h, e, emask)
        return h

    def readout(self, h, kmask):
        B, K, N, d = h.shape
        last = (kmask.float() * torch.arange(K, device=h.device)).argmax(1)
        if not self.use_temporal:
            return h[torch.arange(B, device=h.device), last]
        hpe = self.pe(h.permute(0, 2, 1, 3))
        flat = hpe.reshape(B * N, K, d)
        pad = (~kmask)[:, None, :].expand(B, N, K).reshape(B * N, K)
        enc = torch.nan_to_num(self.tenc(flat, src_key_padding_mask=pad), nan=0.0)
        idx = last[:, None].expand(B, N).reshape(B * N)
        return enc[torch.arange(B * N, device=h.device), idx].reshape(B, N, d)

    def forward(self, X, time_mask, node_mask, team):
        h, kmask = self.frames(X, time_mask, node_mask, team)
        pooled = self.readout(h, kmask)
        return self.head(self.drop(pooled)).squeeze(-1)


def model_kwargs(hp):
    return dict(d=hp["d"], gat_layers=hp["gat_layers"], gat_heads=hp["gat_heads"], edge_d=hp["edge_d"],
                temporal_layers=hp["temporal_layers"], temporal_heads=hp["temporal_heads"], dropout=hp["dropout"],
                champ_dim=hp["champ_dim"], max_frames=hp["max_frames"])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
