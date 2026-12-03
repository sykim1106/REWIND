"""Training recipe shared by TFGN and its Table 1 variants: AdamW, warm-up + cosine, EMA, best validation F1 at 0.5."""
import json
import math
import os
import random
import time
import numpy as np
import torch
from .. import config, io
from .data import TeamfightDataset, make_loader, to_torch, load_assets
from .evaluate import evaluate
from .features import fill_channels
from .losses import focal_bce_loss
from .model import HP as DEFAULT_HP, count_parameters
from .variants import build_model


def set_determinism(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def store(self, model):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    def restore(self, model):
        model.load_state_dict(self.backup)


def train(arch="tfgn", seed=42, out_dir=None, epochs=None, mask=(), limit=0, device=None, num_workers=0,
          hp=None, feat_stats_path=None):
    hp = dict(DEFAULT_HP, **(hp or {}))
    if epochs:
        hp["epochs"] = epochs
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = config.RESULTS / "tfgn" if out_dir is None else out_dir
    os.makedirs(out_dir, exist_ok=True)
    set_determinism(seed)
    median, scale, _ = io.load_feat_stats(feat_stats_path)
    table, vocab = load_assets()
    mask = [int(c) for c in mask]
    fill = [float(median[c]) for c in mask]
    model = build_model(arch, table, median, scale, hp).to(device)
    tr = make_loader(TeamfightDataset("train", limit=limit), hp["batch"], True, num_workers)
    va = make_loader(TeamfightDataset("val", limit=limit), 64, False, num_workers)
    te = make_loader(TeamfightDataset("test", limit=limit), 64, False, num_workers)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    n_ep, warm = hp["epochs"], hp["warmup"]
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda ep: (ep + 1) / warm if ep < warm else 0.5 * (1 + math.cos(math.pi * (ep - warm) / max(n_ep - warm, 1))))
    ema = EMA(model, hp["ema_decay"])
    best, hist, best_sd, best_ep = -1.0, [], None, -1
    t_start = time.time()
    for ep in range(n_ep):
        model.train()
        for b in tr:
            d = to_torch(b, device)
            nm = d["node_mask"]
            fill_channels(d["X"], mask, fill)
            z = model(d["X"], d["time_mask"], nm, d["team"])
            loss = focal_bce_loss(z[nm], d["y"][nm], hp["gamma"], hp["alpha"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            ema.update(model)
        sch.step()
        ema.store(model)
        vm, _ = evaluate(model, va, device, mask, fill)
        ema.restore(model)
        hist.append(vm["f1"])
        if vm["f1"] > best:
            best, best_ep = vm["f1"], ep
            best_sd = {k: v.clone() for k, v in ema.shadow.items()}
        print(f"[{arch}_s{seed}] epoch {ep:02d} val F1 {vm['f1']:.4f}" + (" *" if best_ep == ep else ""), flush=True)
    model.load_state_dict(best_sd)
    tm, pred = evaluate(model, te, device, mask, fill)
    tag = f"{arch}_s{seed}" + (f"_mask{'-'.join(map(str, mask))}" if mask else "")
    result = {"arch": arch, "seed": seed, "masked_idx": mask, "n_params": count_parameters(model),
              "best_val_f1": best, "best_epoch": best_ep, "val_f1_curve": hist, "test": tm,
              "n_train": len(tr.dataset), "n_val": len(va.dataset), "n_test": len(te.dataset),
              "train_minutes": (time.time() - t_start) / 60, "hp": hp}
    json.dump(result, open(os.path.join(out_dir, f"{tag}.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(out_dir, f"{tag}_test.npz"), **pred)
    torch.save({"sd": best_sd, "HP": hp, "arch": arch, "max_frames": hp["max_frames"], "F": model.n_feat,
                "n_champ": len(vocab), "seed": seed, "masked_idx": mask, "fill_values": fill,
                "feat_stats": {"median": torch.as_tensor(median), "scale": torch.as_tensor(scale)}},
               os.path.join(out_dir, f"ckpt_{tag}.pt"))
    print(f"[{tag}] test F1 {tm['f1']:.4f} acc {tm['acc']:.4f} P {tm['precision']:.4f} R {tm['recall']:.4f} "
          f"AUC {tm['auc']:.4f}", flush=True)
    return result
