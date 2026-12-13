"""GVRNN generator: per-player variational RNN with team and opponent message pooling."""
import torch
import torch.nn as nn
from ..dtg.segments import HP
from ..dtg.model import ContextEncoder

VC = HP["VC"]


def team_mats(team_sign):
    same = (team_sign[:, :, None] == team_sign[:, None, :]).float()
    eye = torch.eye(same.shape[-1], device=same.device)[None]
    same = same - eye
    diff = 1 - same - eye
    return same / same.sum(-1, keepdim=True).clamp(1), diff / diff.sum(-1, keepdim=True).clamp(1)


class GVRNNV2(nn.Module):
    def __init__(self, n_champ, h=128, dz=16, dm=64):
        super().__init__()
        self.ctx = ContextEncoder(n_champ)
        self.init_h = nn.Linear(HP["D_CTX"], h)
        self.msg_t = nn.Sequential(nn.Linear(h, dm), nn.SiLU())
        self.msg_e = nn.Sequential(nn.Linear(h, dm), nn.SiLU())
        self.prior = nn.Linear(h + 2 * dm, 2 * dz)
        self.post = nn.Linear(h + 2 * dm + VC, 2 * dz)
        self.dec = nn.Sequential(nn.Linear(h + 2 * dm + dz, h), nn.SiLU(), nn.Linear(h, VC))
        self.cell = nn.GRUCell(VC + dz + 2 * dm, h)
        self.dz = dz

    def _msgs(self, h, same, diff):
        mt = torch.einsum("bij,bjd->bid", same, self.msg_t(h))
        me = torch.einsum("bij,bjd->bid", diff, self.msg_e(h))
        return torch.cat([mt, me], -1)

    def forward(self, batch, y0, fixed=None, fixed_mask=None):
        B, A = batch["champ"].shape
        Tf = y0.shape[1] if y0 is not None else HP["T_F"]
        same, diff = team_mats(batch["past"][:, 0, :, 9])
        hA0 = self.ctx(batch["past"], batch["champ"], torch.zeros_like(batch["patch"]), batch["mob"])
        h = torch.tanh(self.init_h(hA0)).reshape(B * A, -1)
        rec_l, kl_l, outs = 0.0, 0.0, []
        for t in range(Tf):
            hA = h.reshape(B, A, -1)
            m = self._msgs(hA, same, diff)
            pin = torch.cat([hA, m], -1)
            pmu, plv = self.prior(pin).chunk(2, -1)
            if y0 is not None:
                qmu, qlv = self.post(torch.cat([pin, y0[:, t]], -1)).chunk(2, -1)
                z = qmu + torch.randn_like(qmu) * (0.5 * qlv).exp()
                kl_l = kl_l + 0.5 * ((qmu - pmu) ** 2 / plv.exp().clamp(1e-6) + (qlv - plv).exp() - 1 - qlv + plv).sum(-1).mean()
            else:
                z = pmu + torch.randn_like(pmu) * (0.5 * plv).exp()
            d = self.dec(torch.cat([pin, z], -1))
            if fixed is not None:
                fm = fixed_mask[:, None, :, None] if fixed_mask.dim() == 2 else fixed_mask
                d = fixed[:, t] * fm[:, 0, :, :1] + d * (1 - fm[:, 0, :, :1])
            outs.append(d)
            if y0 is not None:
                rec_l = rec_l + ((d - y0[:, t]) ** 2 * batch["alive"][:, t, :, None]).mean()
            inp = torch.cat([d if y0 is None else y0[:, t], z, m], -1)
            h = self.cell(inp.reshape(B * A, -1), h)
        gen = torch.stack(outs, 1)
        return (gen, rec_l / Tf, kl_l / Tf) if y0 is not None else gen

    def sample(self, batch, K):
        with torch.no_grad():
            return torch.stack([self.forward(batch, None) for _ in range(K)], 1)

    def loss(self, batch, y0, beta):
        _, rec, kl = self(batch, y0)
        return rec + beta * 0.1 * kl
