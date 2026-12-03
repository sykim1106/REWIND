"""DTG denoiser: context encoder, factored time/player attention blocks (AdaLN-Zero), joint 4-channel denoiser and its ablations, EMA."""
import math
import torch
import torch.nn as nn
from .segments import HP


def sinusoidal(x, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / half)
    a = x[:, None].float() * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class ContextEncoder(nn.Module):
    def __init__(self, n_champ, use_champ=True):
        super().__init__()
        self.use_champ = use_champ
        self.gru = nn.GRU(HP["F_PAST"], HP["D_PAST"], batch_first=True)
        self.champ = nn.Embedding(n_champ, HP["D_CHAMP"])
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(32, HP["D_MAP"], 3, 2, 1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Linear(HP["D_PAST"] + HP["D_CHAMP"] + HP["MOB_DIM"] + HP["D_MAP"], HP["D_CTX"])

    def forward(self, past, champ, patch, mob):
        B, W, A, F = past.shape
        x = past.permute(0, 2, 1, 3).reshape(B * A, W, F)
        h = self.gru(x)[1][-1].reshape(B, A, -1)
        c = self.champ(champ)
        if not self.use_champ:
            c = c * 0; mob = mob * 0
        m = self.cnn(patch.reshape(B * A, 1, patch.shape[-1], patch.shape[-1])).reshape(B, A, -1)
        return self.proj(torch.cat([h, c, mob, m], -1))


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln = nn.ModuleList([nn.LayerNorm(d, elementwise_affine=False) for _ in range(3)])
        self.attn_t = nn.MultiheadAttention(d, heads, batch_first=True)
        self.attn_a = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))
        self.mod = nn.Linear(d, 9 * d)
        nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)

    def forward(self, x, temb):
        B, Tf, A, D = x.shape
        sh, sc, ga = self.mod(temb).chunk(3, -1)
        sh = sh.reshape(B, 1, 1, 3, D); sc = sc.reshape(B, 1, 1, 3, D); ga = ga.reshape(B, 1, 1, 3, D)
        h = self.ln[0](x) * (1 + sc[..., 0, :]) + sh[..., 0, :]
        h = h.permute(0, 2, 1, 3).reshape(B * A, Tf, D)
        h = self.attn_t(h, h, h, need_weights=False)[0].reshape(B, A, Tf, D).permute(0, 2, 1, 3)
        x = x + ga[..., 0, :] * h
        h = self.ln[1](x) * (1 + sc[..., 1, :]) + sh[..., 1, :]
        h = h.reshape(B * Tf, A, D)
        h = self.attn_a(h, h, h, need_weights=False)[0].reshape(B, Tf, A, D)
        x = x + ga[..., 1, :] * h
        h = self.ln[2](x) * (1 + sc[..., 2, :]) + sh[..., 2, :]
        return x + ga[..., 2, :] * self.mlp(h)


class NoAgentBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln = nn.ModuleList([nn.LayerNorm(d, elementwise_affine=False) for _ in range(2)])
        self.attn_t = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))
        self.mod = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)

    def forward(self, x, temb):
        B, Tf, A, D = x.shape
        sh, sc, ga = self.mod(temb).chunk(3, -1)
        sh = sh.reshape(B, 1, 1, 2, D); sc = sc.reshape(B, 1, 1, 2, D); ga = ga.reshape(B, 1, 1, 2, D)
        h = self.ln[0](x) * (1 + sc[..., 0, :]) + sh[..., 0, :]
        h = h.permute(0, 2, 1, 3).reshape(B * A, Tf, D)
        h = self.attn_t(h, h, h, need_weights=False)[0].reshape(B, A, Tf, D).permute(0, 2, 1, 3)
        x = x + ga[..., 0, :] * h
        h = self.ln[1](x) * (1 + sc[..., 1, :]) + sh[..., 1, :]
        return x + ga[..., 1, :] * self.mlp(h)


class JointDenoiserV2(nn.Module):
    def __init__(self, n_champ, use_champ=True, agent_attention=True, vc=None):
        super().__init__()
        d = HP["D_MODEL"]
        self.vc = vc or HP["VC"]
        self.ctx = ContextEncoder(n_champ, use_champ=use_champ)
        self.inp = nn.Linear(2 * self.vc + 2, d)
        self.ctx_proj = nn.Linear(HP["D_CTX"], d)
        self.temb = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        blk = Block if agent_attention else NoAgentBlock
        self.blocks = nn.ModuleList([blk(d, HP["N_HEAD"]) for _ in range(HP["N_BLOCK"])])
        self.out_ln = nn.LayerNorm(d, elementwise_affine=False)
        self.out = nn.Linear(d, self.vc)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def context(self, batch):
        return self.ctx(batch["past"], batch["champ"], batch["patch"], batch["mob"])

    def trunk(self, tok, h_agent, t):
        B, Tf = tok.shape[:2]
        x = self.inp(tok) + self.ctx_proj(h_agent)[:, None]
        x = x + sinusoidal(torch.arange(Tf, device=tok.device), x.shape[-1])[None, :, None, :]
        temb = self.temb(sinusoidal(t, x.shape[-1]))
        for b in self.blocks:
            x = b(x, temb)
        return self.out(self.out_ln(x))

    def forward(self, y_t, t, batch, obs, obs_flag):
        B, Tf, A, _ = y_t.shape
        tok = torch.cat([y_t, obs, obs_flag[:, None, :, None].expand(B, Tf, A, 1), batch["alive"][..., None]], -1)
        return self.trunk(tok, self.context(batch), t)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)
