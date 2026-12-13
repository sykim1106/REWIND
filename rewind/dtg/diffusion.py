"""Diffusion schedule, masking curriculum, position-only cost guidance, clipping and DDIM sampling with RePaint clamping."""
import math
import numpy as np
import torch
from .segments import HP, GUID4
from .windows import disp_to_abs

GUIDE_B_REF = 128


def make_schedule(n=None):
    n = n or HP["N_DIFF"]
    t = np.arange(n + 1) / n
    f = np.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    ab = np.clip(f / f[0], 1e-5, 1.0)
    return dict(alpha_bar=ab[1:], alpha_bar_prev=ab[:-1], n=n)


def sample_obs_mask(B, A, team, rng):
    m = torch.zeros(B, A)
    for b in range(B):
        u = rng.random()
        if u < HP["P_JOINT"]:
            pass
        elif u < HP["P_JOINT"] + HP["P_SUBSET"]:
            m[b] = torch.from_numpy((rng.random(A) < 0.5).astype(np.float32))
        else:
            side = 100 if rng.random() < 0.5 else 200
            m[b] = torch.from_numpy((team[b] == side).astype(np.float32))
    return m


def guide_x0(x0, batch, guid_w, sdf, n_iter=1, lr=0.05):
    with torch.enable_grad():
        return _guide_x0_inner(x0, batch, guid_w, sdf, n_iter, lr)


def _guide_x0_inner(x0, batch, guid_w, sdf, n_iter, lr):
    def bmean(t):
        return t.sum() / (GUIDE_B_REF * t[0].numel())

    ds = batch["_disp_scale"]
    x = x0.detach().requires_grad_(True)
    alive = batch["alive"]
    for _ in range(n_iter):
        pos = disp_to_abs(batch["origin"], x, ds)
        c = x.new_zeros(())
        if guid_w.get("sdf"):
            pen = torch.relu(HP["SDF_MARGIN"] - sdf.at_torch(pos))
            wp = batch.get("_wallpass")
            if wp is not None:
                pw = float(guid_w.get("_pw", 0.0))
                pen = pen * ((1 - wp) + wp * pw)[:, None, :]
            c = c + guid_w["sdf"] * bmean(pen ** 2 * alive) / 1e4
        if guid_w.get("spd"):
            spd = x.norm(dim=-1) * ds
            q99 = batch["_q99"][:, None, :]
            c = c + guid_w["spd"] * bmean(torch.relu(spd - q99) ** 2 * alive) / 1e2
        if guid_w.get("rep"):
            d = torch.cdist(pos.reshape(-1, pos.shape[-2], 2), pos.reshape(-1, pos.shape[-2], 2))
            d = d.reshape(*pos.shape[:-2], pos.shape[-2], pos.shape[-2])
            eye = torch.eye(d.shape[-1], device=d.device)
            pen = torch.relu(HP["REP_MARGIN"] - d) * (1 - eye)
            am = alive[..., None] * alive[..., None, :]
            c = c + guid_w["rep"] * bmean(pen ** 2 * am) / 1e4
        gr = torch.autograd.grad(c, x)[0]
        x = (x - lr * gr).detach().requires_grad_(True)
    return x.detach()


def guidance_cost(x0, batch, guid_w, sdf):
    with torch.no_grad():
        pos = disp_to_abs(batch["origin"], x0, batch["_disp_scale"])
        pen = torch.relu(HP["SDF_MARGIN"] - sdf.at_torch(pos))
        return float((pen ** 2 * batch["alive"]).sum())


def clip_x0_v2(x0, smax):
    pos = torch.maximum(torch.minimum(x0[..., :2], smax), -smax)
    return torch.cat([pos, x0[..., 2:].clamp(-1.0, 1.0)], -1)


def clip_smax(disp, smax):
    n = disp.norm(dim=-1, keepdim=True).clamp(1e-9)
    lim = smax[:, None, None, :, None]
    return disp * torch.minimum(n, lim) / n


def clip_gen_v2(gen, smax):
    return torch.cat([clip_smax(gen[..., :2], smax), gen[..., 2:].clamp(-1, 1)], -1)


def ddim_sample_v2(model, batch, K, steps=None, guid_w=None, sdf=None, clamp=None, resample_r=0, seed=0):
    VC = HP["VC"]
    steps = steps or HP["DDIM_STEPS"]
    sch = make_schedule()
    dev = batch["past"].device
    ab = torch.tensor(sch["alpha_bar"], dtype=torch.float32, device=dev)
    n = sch["n"]
    ts = np.linspace(n - 1, 0, steps).round().astype(int)
    B, A = batch["champ"].shape
    Tf = HP["T_F"]
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    smax = batch["smax"][:, None, :, None]
    obs_flag = torch.zeros(B, A, device=dev)
    obs = torch.zeros(B, Tf, A, VC, device=dev)
    if clamp is not None:
        obs_flag, obs = clamp
    guided = bool(guid_w) and any(v for kk, v in guid_w.items() if not kk.startswith("_"))
    outs = []
    for _k in range(K):
        y = torch.randn(B, Tf, A, VC, generator=g).to(dev)
        for si, t in enumerate(ts):
            for r in range(resample_r + 1):
                if clamp is not None:
                    noise = torch.randn(B, Tf, A, VC, generator=g).to(dev)
                    y_obs = ab[t].sqrt() * obs + (1 - ab[t]).sqrt() * noise
                    m = obs_flag[:, None, :, None]
                    y = y_obs * m + y * (1 - m)
                tt = torch.full((B,), int(t), device=dev)
                with torch.no_grad():
                    eps = model(y, tt, batch, obs, obs_flag)
                x0 = (y - (1 - ab[t]).sqrt() * eps) / ab[t].sqrt()
                x0 = clip_x0_v2(x0.clamp(-1e4, 1e4), smax)
                if guided:
                    xp = guide_x0(x0[..., :2].contiguous(), batch, guid_w, sdf, n_iter=int(guid_w.get("_it", 1)), lr=float(guid_w.get("_lr", 0.05)))
                    x0 = clip_x0_v2(torch.cat([xp, x0[..., 2:]], -1), smax)
                if si < len(ts) - 1 and r == resample_r:
                    t_prev = ts[si + 1]
                    eps_eff = (y - ab[t].sqrt() * x0) / (1 - ab[t]).sqrt()
                    y = ab[t_prev].sqrt() * x0 + (1 - ab[t_prev]).sqrt() * eps_eff
                elif r < resample_r:
                    noise = torch.randn(B, Tf, A, VC, generator=g).to(dev)
                    y = ab[t].sqrt() * x0 + (1 - ab[t]).sqrt() * noise
                else:
                    y = x0
        if clamp is not None:
            m = obs_flag[:, None, :, None]
            y = obs * m + y * (1 - m)
        outs.append(y)
    return torch.stack(outs, 1)


def min_ade_fde(gen_abs, gt_abs, alive):
    d = (gen_abs - gt_abs[:, None]).norm(dim=-1)
    am = alive[:, None]
    ade = (d * am).sum((-2, -1)) / am.sum((-2, -1)).clamp(1)
    last = alive.cumsum(1).argmax(1)
    idx = last[:, None, None, :].expand(-1, d.shape[1], 1, -1)
    fde = d.gather(2, idx).squeeze(2)
    la = alive.gather(1, last[:, None]).squeeze(1)
    fde = (fde * la[:, None]).sum(-1) / la.sum(-1)[:, None].clamp(1)
    return ade.min(1).values.mean().item(), fde.min(1).values.mean().item()
