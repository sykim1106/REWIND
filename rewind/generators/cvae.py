"""CVAE generator: flat ten-player GRU encoder, global latent, GRU joint decoder; the barrier variant projects samples out of walls."""
import torch
import torch.nn as nn
from ..dtg.segments import HP
from ..dtg.model import ContextEncoder

AC = 10 * HP["VC"]


class CVAEFlatV2(nn.Module):
    def __init__(self, n_champ, dz=64, h=256):
        super().__init__()
        self.ctx = ContextEncoder(n_champ)
        self.flat = nn.Linear(10 * HP["D_CTX"], h)
        self.enc_f = nn.GRU(AC, h, batch_first=True)
        self.q = nn.Linear(2 * h, 2 * dz)
        self.p0 = nn.Linear(h + dz, h)
        self.dec = nn.GRU(AC + dz, h, batch_first=True)
        self.out = nn.Linear(h, AC)
        self.dz, self.h = dz, h

    def _hpast(self, batch):
        hA = self.ctx(batch["past"], batch["champ"], torch.zeros_like(batch["patch"]), batch["mob"])
        return torch.tanh(self.flat(hA.reshape(hA.shape[0], -1)))

    def forward(self, batch, y0):
        B, Tf = y0.shape[:2]
        hp = self._hpast(batch)
        hf = self.enc_f(y0.reshape(B, Tf, AC))[1][-1]
        mu, lv = self.q(torch.cat([hp, hf], -1)).chunk(2, -1)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        rec = self._decode(hp, z, Tf)
        kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1).mean()
        return rec, kl

    def _decode(self, hp, z, Tf):
        B = hp.shape[0]
        h0 = torch.tanh(self.p0(torch.cat([hp, z], -1)))[None]
        x, h, outs = hp.new_zeros(B, 1, AC), h0.contiguous(), []
        for _ in range(Tf):
            o, h = self.dec(torch.cat([x, z[:, None]], -1), h)
            x = self.out(o)
            outs.append(x)
        return torch.cat(outs, 1).reshape(B, Tf, 10, HP["VC"])

    def sample(self, batch, K):
        B, Tf = batch["past"].shape[0], HP["T_F"]
        hp = self._hpast(batch)
        return torch.stack([self._decode(hp, torch.randn(B, self.dz, device=hp.device), Tf) for _ in range(K)], 1)

    def loss(self, batch, y0, beta):
        rec, kl = self(batch, y0)
        return ((rec - y0) ** 2 * batch["alive"][..., None]).mean() + beta * 1e-3 * kl


def barrier_project(gen4, batch, sdf, disp_scale):
    absp = batch["origin"][:, None, None] + torch.cumsum(gen4[..., :2], dim=2) * disp_scale
    pj = torch.from_numpy(sdf.project(absp.detach().cpu().numpy().reshape(-1, 2))).to(absp.dtype).to(absp.device).reshape(absp.shape)
    K = gen4.shape[1]
    prev = torch.cat([batch["origin"][:, None, None].expand(-1, K, 1, -1, -1), pj[:, :, :-1]], dim=2)
    return torch.cat([(pj - prev) / disp_scale, gen4[..., 2:]], dim=-1)
