"""Checkpoint loading, per-player death probabilities and the Table 1 metrics at threshold 0.5."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from .data import to_torch, load_assets
from .variants import build_model
from .features import fill_channels


def load_tfgn(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    table, _ = load_assets()
    fs = ck["feat_stats"]
    model = build_model(ck["arch"], table, fs["median"].numpy(), fs["scale"].numpy(), ck["HP"])
    model.load_state_dict(ck["sd"])
    model.masked_idx = list(ck.get("masked_idx", []))
    model.fill_values = list(ck.get("fill_values", []))
    return model.to(device).eval()


@torch.no_grad()
def tfgn_probs(model, X28, team, chunk=512):
    device = next(model.parameters()).device
    team = np.asarray(team)
    if team.ndim == 1:
        team = np.broadcast_to(team, (len(X28), len(team)))
    out = []
    for s in range(0, len(X28), chunk):
        X = torch.as_tensor(np.asarray(X28[s:s + chunk]), dtype=torch.float32, device=device)
        tm = torch.as_tensor(np.asarray(team[s:s + chunk]), dtype=torch.long, device=device)
        B, T, N, _ = X.shape
        fill_channels(X, getattr(model, "masked_idx", []), getattr(model, "fill_values", []))
        z = model(X, torch.ones(B, T, dtype=torch.bool, device=device),
                  torch.ones(B, N, dtype=torch.bool, device=device), tm)
        out.append(torch.sigmoid(z).cpu().numpy())
    return np.concatenate(out, 0)


def metrics(z, y, per_fight):
    p = 1 / (1 + np.exp(-z))
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    v1 = [int(yi[np.argmax(zi)] == 1) for zi, yi in per_fight if yi.sum() > 0]
    return {"f1": 2 * prec * rec / max(prec + rec, 1e-12), "acc": float((pred == y).mean()),
            "precision": prec, "recall": rec,
            "ap": float(average_precision_score(y, p)), "auc": float(roc_auc_score(y, p)),
            "victim_recall@1": float(np.mean(v1)) if v1 else float("nan"),
            "n": int(len(y)), "pos_rate": float(y.mean())}


@torch.no_grad()
def predict(model, loader, device, masked_idx=(), fill_values=()):
    model.eval()
    per_fight = []
    for b in loader:
        d = to_torch(b, device)
        fill_channels(d["X"], list(masked_idx), list(fill_values))
        z = model(d["X"], d["time_mask"], d["node_mask"], d["team"])
        nm = d["node_mask"].cpu().numpy().astype(bool)
        zc, yc = z.cpu().numpy(), d["y"].cpu().numpy()
        for i in range(zc.shape[0]):
            per_fight.append((zc[i][nm[i]], yc[i][nm[i]].astype(int)))
    return per_fight


def evaluate(model, loader, device, masked_idx=(), fill_values=()):
    per_fight = predict(model, loader, device, masked_idx, fill_values)
    z = np.concatenate([zi for zi, _ in per_fight])
    y = np.concatenate([yi for _, yi in per_fight])
    m = metrics(z, y, per_fight)
    fid = np.concatenate([np.full(len(zi), k) for k, (zi, _) in enumerate(per_fight)])
    row = np.concatenate([np.arange(len(zi)) for zi, _ in per_fight])
    return m, dict(z=z.astype(np.float32), y=y.astype(np.int8), fight_idx=fid.astype(np.int32), row=row.astype(np.int16))
