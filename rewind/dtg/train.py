"""Training loops for DTG (with ablations), VBD-style and the baseline generators; checkpoint selection by the validation minJADE probe."""
import json
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from .. import config
from .segments import HP, n_champ as _n_champ
from .terrain import SDF
from .windows import VitalsWindowDataset, make_loader, to_dev, prep_batch, disp_to_abs
from .model import EMA
from .diffusion import make_schedule, sample_obs_mask, ddim_sample_v2, clip_gen_v2, min_ade_fde

DIFFUSION_NAMES = ("diff", "diff_nochamp", "diff_noagent", "vbd_joint")
BASELINE_NAMES = ("cvae_flat", "gvrnn", "ar_token")


def probe_metrics(gen, batch, disp_scale):
    ga = disp_to_abs(batch["origin"][:, None], gen[..., :2], disp_scale)
    gt = disp_to_abs(batch["origin"], batch["fut"][..., :2], disp_scale)
    ade, _ = min_ade_fde(ga, gt, batch["alive"])
    vg = (gen[..., 2:] + 1) / 2
    vt = (batch["fut"][..., 2:] + 1) / 2
    am = batch["alive"][:, None, :, :, None]
    vmae = ((vg - vt[:, None]).abs() * am).sum() / (am.sum().clamp(1) * gen.shape[1] * 2)
    return ade, float(vmae.item())


def _scheduler(opt, total, warm):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(warm, 1), 1.0) * (0.5 * (1 + math.cos(math.pi * min(s / total, 1)))))


def train_generator(name, seed=42, out_dir=None, epochs=None, limit=0, probe_n=None, workers=4, device=None, log=print):
    from ..generators.registry import build_model, checkpoint_name
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = out_dir or config.checkpoint_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    sdf = SDF()
    tr = VitalsWindowDataset("train", sdf=sdf); va = VitalsWindowDataset("val", sdf=sdf)
    if limit:
        tr.index = tr.index[:limit]; va.index = va.index[:max(8, limit // 4)]
    centers = None
    if name == "ar_token":
        from ..generators.ar_token import codebook_path, build_codebook
        if not codebook_path().exists():
            build_codebook(tr)
    diffusion = name in DIFFUSION_NAMES
    nc = _n_champ()
    model = build_model(name, nc, centers).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    epochs = epochs or (HP["EPOCHS"] if diffusion else HP["EPOCHS_BASE"])
    bs = min(HP["BATCH"], len(tr))
    lt = make_loader(tr, bs, True, workers=workers, seed=seed)
    lv = make_loader(va, bs, False, workers=workers)
    opt = torch.optim.AdamW(model.parameters(), lr=HP["LR"], weight_decay=HP["WD"])
    sched = _scheduler(opt, epochs * len(lt), HP["WARMUP_EP"] * len(lt))
    ema = EMA(model, HP["EMA"]) if diffusion else None
    dsch = make_schedule()
    ab = torch.tensor(dsch["alpha_bar"], dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    hist, best = [], (1e18, -1)
    probe_n = probe_n or HP["PROBE_N"]
    t_start = time.time()
    log(f"[{name} s{seed}] params={n_par/1e6:.2f}M train={len(tr)} val={len(va)} device={device}")
    for ep in range(epochs):
        model.train(); tl = 0.0; nb = 0
        beta = min(1.0, (ep + 1) / 10)
        for batch in lt:
            batch = to_dev(batch, device)
            y0 = batch["fut"]
            if diffusion:
                B, Tf, A, _ = y0.shape
                team = np.where(batch["past"][:, 0, :, 9].cpu().numpy() > 0, 100, 200)
                m = sample_obs_mask(B, A, team, rng).to(device)
                t = torch.randint(0, dsch["n"], (B,), device=device)
                noise = torch.randn_like(y0)
                y_t = ab[t].sqrt()[:, None, None, None] * y0 + (1 - ab[t]).sqrt()[:, None, None, None] * noise
                eps = model(y_t, t, batch, y0 * m[:, None, :, None], m)
                w = batch["alive"][..., None] * (1 - m)[:, None, :, None]
                loss = (F.mse_loss(eps, noise, reduction="none") * w).sum() / w.sum().clamp(1)
                if name == "vbd_joint":
                    loss = loss + model.prior_loss(batch)
            else:
                loss = model.loss(batch, y0, beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if ema is not None:
                ema.update(model)
            tl += loss.item(); nb += 1
        row = dict(ep=ep, train=tl / max(nb, 1), lr=sched.get_last_lr()[0])
        if diffusion:
            model.eval(); vl = 0.0; vn = 0
            with torch.no_grad():
                for batch in lv:
                    batch = to_dev(batch, device)
                    y0 = batch["fut"]; B = y0.shape[0]
                    t = torch.arange(B, device=device) % dsch["n"]
                    noise = torch.randn_like(y0)
                    y_t = ab[t].sqrt()[:, None, None, None] * y0 + (1 - ab[t]).sqrt()[:, None, None, None] * noise
                    eps = model(y_t, t, batch, torch.zeros_like(y0), torch.zeros(B, y0.shape[2], device=device))
                    w = batch["alive"][..., None]
                    vl += ((eps - noise) ** 2 * w).sum().item() / max(w.sum().item(), 1); vn += 1
            row["val"] = vl / max(vn, 1)
        if (ep + 1) % HP["PROBE_EVERY"] == 0 or ep == epochs - 1:
            if ema is not None:
                bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema.shadow)
            model.eval(); ades, vmaes, seen = [], [], 0
            with torch.no_grad():
                for batch in lv:
                    batch = prep_batch(batch, device, tr.disp_scale)
                    if diffusion:
                        gen = ddim_sample_v2(model, batch, K=HP["PROBE_K"], steps=25, seed=0)
                    else:
                        gen = clip_gen_v2(model.sample(batch, HP["PROBE_K"]), batch["smax"])
                    ade, vmae = probe_metrics(gen, batch, tr.disp_scale)
                    ades.append(ade); vmaes.append(vmae); seen += batch["origin"].shape[0]
                    if seen >= probe_n:
                        break
            row["probe_minade"] = float(np.mean(ades)); row["probe_vmae"] = float(np.mean(vmaes))
            if row["probe_minade"] < best[0]:
                best = (row["probe_minade"], ep)
                state = dict(ema=ema.shadow) if diffusion else dict(sd=model.state_dict())
                state.update(ep=ep, seed=seed, name=name, n_champ=nc, hp=HP)
                torch.save(state, out_dir / checkpoint_name(name, seed))
            if ema is not None:
                model.load_state_dict(bak)
        hist.append(row)
        log(f"[{name} s{seed}] ep{ep} train {row['train']:.4f}" + (f" val {row['val']:.4f}" if "val" in row else "")
            + (f" probe {row['probe_minade']:.1f}u vmae {row['probe_vmae']:.4f}" if "probe_minade" in row else ""))
    out = dict(name=name, seed=seed, params=n_par, best_probe_minade=best[0], best_ep=best[1], epochs=epochs,
               minutes=round((time.time() - t_start) / 60, 1), hist=hist, n_train=len(tr), n_val=len(va))
    res_dir = config.RESULTS / "generators"
    res_dir.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(res_dir / f"train_{name}_s{seed}.json", "w"), indent=1)
    return out
