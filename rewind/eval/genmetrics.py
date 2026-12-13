"""Generation metrics (minJADE, minJFDE, wall and speed violations, ghosting, nearest-distance W1, team-scale rate, diversity, vitals MAE) and the full-test-set evaluation of a generator."""
import json
import os
import time
from collections import Counter
import numpy as np
import torch
from .. import config
from ..dtg.segments import HP, RHO_A
from ..dtg.terrain import SDF
from ..dtg.windows import VitalsWindowDataset, make_loader, prep_batch, disp_to_abs
from ..dtg.diffusion import min_ade_fde


def gate_fire(pos, alive, team, rngs):
    N, A, _ = pos.shape
    d = torch.cdist(pos, pos)
    hostile = team[:, :, None] != team[:, None, :]
    am = (alive[:, :, None] * alive[:, None, :]) > 0
    combat = (d <= torch.maximum(rngs[:, :, None], rngs[:, None, :])) & hostile & am
    assist = (d <= RHO_A) & ~hostile & am
    eye = torch.eye(A, device=pos.device, dtype=torch.bool)[None]
    adj = (combat | assist | eye) & (alive[:, :, None] > 0) & (alive[:, None, :] > 0)
    r = adj.float()
    for _ in range(4):
        r = ((r @ r) > 0).float()
    reach = r > 0
    size = reach.sum(-1)
    n100 = (reach & (team == 100)[:, None, :]).sum(-1)
    inside = torch.einsum("nij,njk,nik->ni", reach.float(), combat.float(), reach.float()) > 0
    ok = (size >= 4) & (n100 >= 2) & ((size - n100) >= 2) & inside & (alive > 0)
    return ok.any(-1)


def engagement_stats(pos, alive, team, rngs):
    N, T, A, _ = pos.shape
    out_min, out_ghost, out_decel = [], [], []
    spd = (pos[:, 1:] - pos[:, :-1]).norm(dim=-1)
    for i in range(A):
        for j in range(i + 1, A):
            hp_mask = team[:, i] != team[:, j]
            if not hp_mask.any():
                continue
            both = ((alive[:, :-1, i] * alive[:, 1:, i] * alive[:, :-1, j] * alive[:, 1:, j]) > 0)
            r0 = pos[:, :-1, i] - pos[:, :-1, j]
            v = (pos[:, 1:, i] - pos[:, :-1, i]) - (pos[:, 1:, j] - pos[:, :-1, j])
            ts = (-(r0 * v).sum(-1) / (v * v).sum(-1).clamp(1e-9)).clamp(0, 1)
            d = (r0 + ts[..., None] * v).norm(dim=-1)
            d = torch.where(both, d, torch.full_like(d, 1e9))
            dmin, tmin = d.min(1)
            enc = hp_mask & (dmin < 300)
            if not enc.any():
                continue
            out_min.append(dmin[enc])
            t0 = (tmin[enc] - HP["GHOST_WIN"]).clamp(0)
            si = spd[enc, :, i]; sj = spd[enc, :, j]
            r_i = si.gather(1, tmin[enc, None]).squeeze(1) / si.gather(1, t0[:, None]).squeeze(1).clamp(1e-3)
            r_j = sj.gather(1, tmin[enc, None]).squeeze(1) / sj.gather(1, t0[:, None]).squeeze(1).clamp(1e-3)
            ghost = (dmin[enc] < HP["GHOST_D"]) & (r_i > HP["GHOST_DECEL"]) & (r_j > HP["GHOST_DECEL"])
            out_ghost.append(ghost.float())
            thr = torch.maximum(rngs[:, i], rngs[:, j])[enc]
            din = d[enc] <= thr[:, None]
            has = din.any(1)
            if has.any():
                te = din.float().argmax(1)[has]
                t0e = (te - HP["GHOST_WIN"]).clamp(0)
                sie = spd[enc][has, :, i]
                out_decel.append(sie.gather(1, te[:, None]).squeeze(1) / sie.gather(1, t0e[:, None]).squeeze(1).clamp(1e-3))
    cat = lambda xs: torch.cat(xs) if xs else torch.zeros(0)
    return dict(nearest=cat(out_min), ghost=cat(out_ghost), decel=cat(out_decel))


def w1(a, b, n=20000, seed=0):
    from scipy.stats import wasserstein_distance
    rng = np.random.default_rng(seed)
    a = np.asarray(a); b = np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    if len(a) > n:
        a = rng.choice(a, n, replace=False)
    if len(b) > n:
        b = rng.choice(b, n, replace=False)
    return float(wasserstein_distance(a, b))


class MetricAccum:
    def __init__(self, sdf, enc_k=20):
        self.sdf = sdf; self.enc_k = enc_k
        self.ade, self.fde, self.div = [], [], []
        self.wall_n = Counter(); self.wall_in = Counter()
        self.spd_v, self.spd_n = 0, 0
        self.spd_samp, self.spd_gt = [], []
        self.near_g, self.near_gt = [], []
        self.ghost_g, self.ghost_gt = [], []
        self.dec_g, self.dec_gt = [], []
        self.form_g, self.form_gt = [], []
        self._B = 0

    def add(self, gen_abs, gt_abs, batch, disp_scale):
        alive = batch["alive"]; B, K, T, A, _ = gen_abs.shape
        ade, fde = min_ade_fde(gen_abs, gt_abs, alive)
        self.ade.append(ade * B); self.fde.append(fde * B)
        pd = (gen_abs[:, :, None] - gen_abs[:, None]).norm(dim=-1).mean((-2, -1))
        self.div.append(pd.sum((1, 2)).sum().item() / (K * (K - 1)) if K > 1 else 0.0)
        am = alive[:, None].expand(B, K, T, A) > 0
        inw = torch.as_tensor(self.sdf.at_np(gen_abs.cpu().numpy()) < 0)
        wp = batch["wp"][:, None, None, :].expand(B, K, T, A) > 0.5
        for key, sel in (("all", am), ("passer", am & wp.to(am.device)), ("nopass", am & ~wp.to(am.device))):
            s = sel.cpu()
            self.wall_n[key] += int(s.sum()); self.wall_in[key] += int((inw & s).sum())
        gd = torch.zeros_like(gen_abs[..., 0])
        gd[:, :, 1:] = (gen_abs[:, :, 1:] - gen_abs[:, :, :-1]).norm(dim=-1)
        sm = batch["smax"][:, None, None, :] * disp_scale
        vm = am & (torch.arange(T, device=am.device)[None, None, :, None] > 0)
        self.spd_v += int(((gd > sm * 1.001) & vm).sum()); self.spd_n += int(vm.sum())
        self.spd_samp.append(gd[vm][:: max(1, int(vm.sum()) // 2000)].cpu().numpy())
        gtd = torch.zeros_like(gt_abs[..., 0])
        gtd[:, 1:] = (gt_abs[:, 1:] - gt_abs[:, :-1]).norm(dim=-1)
        gvm = (alive > 0) & (torch.arange(T, device=am.device)[None, :, None] > 0)
        self.spd_gt.append(gtd[gvm][:: max(1, int(gvm.sum()) // 2000)].cpu().numpy())
        team = batch["team"]; rngs = batch["rng"]
        ku = min(K, self.enc_k)
        gp = gen_abs[:, :ku].reshape(B * ku, T, A, 2)
        st = engagement_stats(gp, alive.repeat_interleave(ku, 0), team.repeat_interleave(ku, 0), rngs.repeat_interleave(ku, 0))
        sgt = engagement_stats(gt_abs, alive, team, rngs)
        for src, (ng, gh, dc) in ((st, (self.near_g, self.ghost_g, self.dec_g)), (sgt, (self.near_gt, self.ghost_gt, self.dec_gt))):
            ng.append(src["nearest"].cpu().numpy()); gh.append(src["ghost"].cpu().numpy()); dc.append(src["decel"].cpu().numpy())
        ff = gate_fire(gp.reshape(-1, A, 2), alive.repeat_interleave(ku, 0).reshape(-1, A),
                       team.repeat_interleave(ku, 0)[:, None, :].expand(B * ku, T, A).reshape(-1, A),
                       rngs.repeat_interleave(ku, 0)[:, None, :].expand(B * ku, T, A).reshape(-1, A))
        self.form_g.append(ff.reshape(B * ku, T).any(1).float().cpu().numpy())
        fg = gate_fire(gt_abs.reshape(-1, A, 2), alive.reshape(-1, A), team[:, None, :].expand(B, T, A).reshape(-1, A),
                       rngs[:, None, :].expand(B, T, A).reshape(-1, A))
        self.form_gt.append(fg.reshape(B, T).any(1).float().cpu().numpy())
        self._B += B

    def summary(self):
        cc = np.concatenate
        gs, gt = cc(self.spd_samp), cc(self.spd_gt)
        ng, ngt = cc(self.near_g), cc(self.near_gt)
        gh = cc(self.ghost_g) if self.ghost_g else np.zeros(0)
        ght = cc(self.ghost_gt) if self.ghost_gt else np.zeros(0)
        dg = cc(self.dec_g) if self.dec_g else np.zeros(0)
        dgt = cc(self.dec_gt) if self.dec_gt else np.zeros(0)
        return dict(
            n=self._B, minADE=sum(self.ade) / self._B, minFDE=sum(self.fde) / self._B,
            diversity=float(np.sum(self.div) / self._B),
            ptwall={k: self.wall_in[k] / max(self.wall_n[k], 1) for k in self.wall_n},
            speed_viol=self.spd_v / max(self.spd_n, 1), speed_w1=w1(gs, gt),
            speed_q=dict(gen=np.percentile(gs, [25, 50, 75, 90, 99]).tolist(), gt=np.percentile(gt, [25, 50, 75, 90, 99]).tolist()),
            nearest_w1=w1(ng, ngt),
            nearest_q=dict(gen=np.percentile(ng, [10, 25, 50, 75, 90]).tolist() if len(ng) else [],
                           gt=np.percentile(ngt, [10, 25, 50, 75, 90]).tolist() if len(ngt) else []),
            ghost_rate=float(gh.mean()) if len(gh) else float("nan"), ghost_rate_gt=float(ght.mean()) if len(ght) else float("nan"),
            decel_mean=float(dg.mean()) if len(dg) else float("nan"), decel_mean_gt=float(dgt.mean()) if len(dgt) else float("nan"),
            formation=float(cc(self.form_g).mean()), formation_gt=float(cc(self.form_gt).mean()))


@torch.no_grad()
def per_window(gen_abs, gt_abs, b, sdf, disp_scale):
    alive = b["alive"]; B, K, Tn, A, _ = gen_abs.shape
    d = (gen_abs - gt_abs[:, None]).norm(dim=-1); am = alive[:, None]
    ade = ((d * am).sum((-2, -1)) / am.sum((-2, -1)).clamp(1)).min(1).values
    last = alive.cumsum(1).argmax(1); idx = last[:, None, None, :].expand(-1, K, 1, -1)
    la = alive.gather(1, last[:, None]).squeeze(1)
    fde = ((d.gather(2, idx).squeeze(2) * la[:, None]).sum(-1) / la.sum(-1)[:, None].clamp(1)).min(1).values
    amk = (alive[:, None].expand(B, K, Tn, A) > 0).cpu().numpy()
    inw = sdf.at_np(gen_abs.cpu().numpy()) < 0
    gd = torch.zeros_like(gen_abs[..., 0]); gd[:, :, 1:] = (gen_abs[:, :, 1:] - gen_abs[:, :, :-1]).norm(dim=-1)
    sm = b["smax"][:, None, None, :] * disp_scale
    vm = (alive[:, None].expand(B, K, Tn, A) > 0) & (torch.arange(Tn, device=gd.device)[None, None, :, None] > 0)
    return dict(ade=ade.cpu().numpy(), fde=fde.cpu().numpy(), pt_in=(inw & amk).sum((1, 2, 3)), pt_n=amk.sum((1, 2, 3)),
                spd_v=((gd > sm * 1.001) & vm).sum((1, 2, 3)).cpu().numpy(), spd_n=vm.sum((1, 2, 3)).cpu().numpy())


@torch.no_grad()
def vit_mae(gen4, b):
    alive = b["alive"]
    g = (gen4[..., 2:] + 1) / 2; t = (b["fut"][..., 2:] + 1) / 2
    e = (g - t[:, None]).abs()
    am = alive[:, None, :, :, None]
    per = (e * am).sum((2, 3)) / am.sum((2, 3)).clamp(1)
    return per[..., 0].min(1).values.cpu().numpy(), per[..., 1].min(1).values.cpu().numpy()


def test_windows(n_windows=0, seed=0):
    sdf = SDF()
    ds = VitalsWindowDataset("test", sdf=sdf)
    ds.index = [r for r in ds.index if r[3] == 1]
    if n_windows and len(ds.index) > n_windows:
        rng = np.random.default_rng(seed)
        ds.index = [ds.index[i] for i in rng.choice(len(ds.index), n_windows, replace=False)]
    return ds, sdf


def evaluate_generator(name, seed=42, K=None, n_windows=0, batch=64, device=None, ckpt_dir=None, out_dir=None, steps=None, enc_k=None, log=print):
    from ..generators.registry import load_generator
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    K = K or HP["K_EVAL"]
    ds, sdf = test_windows(n_windows)
    sampler = load_generator(name, seed, ckpt_dir, device, sdf=sdf, disp_scale=ds.disp_scale)
    acc = MetricAccum(sdf, enc_k=enc_k or K); pw = []; hpm, rsm = [], []
    ldr = make_loader(ds, batch, False, workers=2)
    t0 = time.time()
    for bi, bt in enumerate(ldr):
        b = prep_batch(bt, device, ds.disp_scale)
        gt_abs = disp_to_abs(b["origin"], b["fut_disp"], ds.disp_scale)
        g4 = sampler.sample4(b, K, seed=bi, steps=steps)
        ga = disp_to_abs(b["origin"][:, None], g4[..., :2], ds.disp_scale)
        acc.add(ga, gt_abs, b, ds.disp_scale); pw.append(per_window(ga, gt_abs, b, sdf, ds.disp_scale))
        h, r = vit_mae(g4, b); hpm.append(h); rsm.append(r)
        if (bi + 1) % 10 == 0:
            el = time.time() - t0
            log(f"[{name} s{seed}] batch {bi + 1}/{len(ldr)} {el / 60:.1f} min, eta {el / (bi + 1) * (len(ldr) - bi - 1) / 60:.0f} min")
    s = acc.summary()
    s["hp_mae"] = float(np.concatenate(hpm).mean()); s["res_mae"] = float(np.concatenate(rsm).mean())
    res = dict(generator=name, seed=seed, K=K, n_windows=len(ds.index), T_F=HP["T_F"], guided=sampler.guided, summary=s,
               minutes=(time.time() - t0) / 60)
    out_dir = out_dir or (config.RESULTS / "generation" / f"{name}_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out_dir / "eval.json", "w"), indent=1, default=float)
    np.savez_compressed(out_dir / "per_window.npz", window=np.arange(len(ds.index)), hp_mae=np.concatenate(hpm), res_mae=np.concatenate(rsm),
                        **{k: np.concatenate([p[k] for p in pw]) for k in pw[0]})
    return res
