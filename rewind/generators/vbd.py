"""VBD-style generator: the DTG denoiser with a per-player behaviour-prior head whose predicted trajectory conditions the tokens."""
import torch
import torch.nn as nn
from ..dtg.segments import HP
from ..dtg.model import JointDenoiserV2, sinusoidal

PRIOR_LAMBDA = 0.1


class VBDDenoiser(JointDenoiserV2):
    def __init__(self, n_champ):
        super().__init__(n_champ)
        d, VC, Tf = HP["D_MODEL"], HP["VC"], HP["T_F"]
        self.inp = nn.Linear(2 * VC + 2 + VC, d)
        self.prior = nn.Sequential(nn.Linear(HP["D_CTX"], 256), nn.SiLU(), nn.Linear(256, Tf * VC))

    def prior_traj(self, batch):
        h = self.context(batch)
        B, A, _ = h.shape
        p = self.prior(h).reshape(B, A, HP["T_F"], HP["VC"]).permute(0, 2, 1, 3)
        return h, p

    def forward(self, y_t, t, batch, obs, obs_flag):
        h, p = self.prior_traj(batch)
        B, Tf, A, _ = y_t.shape
        tok = torch.cat([y_t, obs, obs_flag[:, None, :, None].expand(B, Tf, A, 1), batch["alive"][..., None], p], -1)
        return self.trunk(tok, h, t)

    def prior_loss(self, batch):
        _, p = self.prior_traj(batch)
        w = batch["alive"][..., None]
        return PRIOR_LAMBDA * (((p - batch["fut"]) ** 2 * w).sum() / w.sum().clamp(1))
