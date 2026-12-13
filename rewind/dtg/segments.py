"""Fight segments for the generators: hyper-parameters, native-frame interpolation, window anchors, training statistics, lookup tables."""
import json
import hashlib
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
from .. import config

HP = dict(
    MAX_HOLD=4, W=32, T_F=config.T_F, W_RAW=32, TF_RAW=75, DELTA=39, STRIDE=16, NONCOMBAT_RATIO=0.15, TAU=14,
    F_PAST=10, SMAX_Q=99.9, SPD_HI_Q=99.0, TELEPORT_CUT=1500.0, WALLPASS_THR=0.0125, BODY_RADIUS=65.0,
    N_DIFF=100, DDIM_STEPS=50, D_MODEL=192, N_BLOCK=4, N_HEAD=6, D_CTX=192, D_PAST=128, D_CHAMP=32, D_MAP=64,
    P_JOINT=0.3, P_SUBSET=0.4, BATCH=128, LR=2e-4, WD=0.01, EPOCHS=60, WARMUP_EP=3, EMA=0.999,
    EPOCHS_BASE=50, PROBE_EVERY=10, PROBE_K=6,
    K_EVAL=20, SDF_MARGIN=30.0, REP_MARGIN=130.0, GHOST_D=65.0, GHOST_WIN=8, GHOST_DECEL=0.8, MOB_DIM=5, VC=4, N_TOK=256,
)
HP["PROBE_N"] = 4 * HP["BATCH"]
RHO_A = 400.0
GUID4 = {"sdf": 100.0, "spd": 100.0, "rep": 50.0, "_lr": 1.0, "_it": 5, "_pw": 0.5}


def load_champ_vocab():
    return json.load(open(config.ASSETS / "champ_vocab.json"))


def n_champ():
    return max(load_champ_vocab().values()) + 1


def attack_ranges():
    for p in (config.DATA / "attack_ranges.json", config.ASSETS / "attack_ranges.json"):
        if p.exists():
            d = json.load(open(p))
            return {k: float(v) for k, v in d["ranges"].items()}, float(d["default"])
    raise FileNotFoundError("attack_ranges.json not found in the data or assets directory")


def load_attack_ranges(data_dir=None):
    if data_dir is not None and (Path(data_dir) / "attack_ranges.json").exists():
        d = json.load(open(Path(data_dir) / "attack_ranges.json"))
        return {k: float(v) for k, v in d["ranges"].items()}, float(d["default"])
    return attack_ranges()


def load_nores():
    return set(json.load(open(config.DATA / "champ_nores.json"))["no_res"])


def load_train_stats(path=None):
    d = json.load(open(path or (config.DATA / "train_stats.json")))
    g = lambda k: d.get(k, d.get("champ_" + k))
    return dict(mobility=g("mobility"), smax=g("smax"), wallpass=g("wallpass"), disp_scale=float(g("disp_scale")["disp_scale"]))


def load_split_map():
    return json.load(open(config.DATA / "split_map.json"))


def anchors_for_segment(seg_len, W, T_F, stride):
    lo, hi = W, seg_len - T_F
    return list(range(lo, hi + 1, stride)) if hi >= lo else []


def make_windows_index(seg_dir=None, split_map=None, out_dir=None):
    seg_dir = seg_dir or config.segment_dir()
    split_map = split_map or load_split_map()
    out_dir = out_dir or config.DATA
    idx = {"train": [], "val": [], "test": []}
    for f in sorted(seg_dir.glob("*.npz")):
        mid = f.stem
        sp = split_map.get(mid)
        if sp is None:
            continue
        d = np.load(f)
        for si, ((s, e), flag) in enumerate(zip(d["seg_bounds"], d["enc_flag"])):
            for a in anchors_for_segment(int(e - s), HP["W_RAW"], HP["TF_RAW"], HP["STRIDE"]) if flag else [HP["W_RAW"]]:
                idx[sp].append((mid, si, int(a), int(flag)))
    for sp, rows in idx.items():
        json.dump(rows, open(out_dir / f"windows_index_{sp}.json", "w"))
    return {sp: len(v) for sp, v in idx.items()}


def interp_positions_native(pos_seg, dead=None, max_hold=None):
    L, A, _ = pos_seg.shape
    out = pos_seg.astype(np.float32).copy()
    mh = max_hold or HP["MAX_HOLD"]
    for a in range(A):
        p = pos_seg[:, a]
        chg = np.zeros(L, bool)
        chg[0] = True
        chg[1:] = (np.abs(p[1:] - p[:-1]) > 1e-6).any(-1)
        ks = np.flatnonzero(chg)
        for i in range(len(ks) - 1):
            k0, k1 = int(ks[i]), int(ks[i + 1])
            if k1 - k0 <= 1:
                continue
            if dead is not None and dead[k0:k1 + 1, a].any():
                continue
            s = k0 if (k1 - k0) <= mh else k1 - mh
            span = k1 - s
            w = (np.arange(1, span) / span)[:, None]
            out[s + 1:k1, a] = (1 - w) * p[s] + w * p[k1]
    return out


@lru_cache(maxsize=1024)
def seg_npz(seg_dir, mid):
    d = np.load(str(seg_dir) + f"/{mid}.npz", allow_pickle=False)
    out = {k: d[k] for k in d.files}
    dead = out["feat"][:, :, 4] > 0.5
    pos_i = out["pos"].astype(np.float32).copy()
    for (s, e) in out["seg_bounds"]:
        pos_i[s:e] = interp_positions_native(out["pos"][s:e], dead[s:e])
    out["pos_i"] = pos_i
    return out


_STATS_SDF = None


def _stats_worker(f):
    global _STATS_SDF
    if _STATS_SDF is None:
        from .terrain import SDF
        _STATS_SDF = SDF()
    d = np.load(f)
    pos, feat, champ = d["pos"], d["feat"], d["champ"].tolist()
    dead = feat[:, :, 4] > 0.5
    disp = {c: [] for c in set(champ)}
    frames = Counter(); inwall = Counter()
    for (a, b) in d["seg_bounds"]:
        if b - a < 4:
            continue
        rp = interp_positions_native(pos[a:b], dead[a:b])
        dd = dead[a:b]
        dp = np.linalg.norm(np.diff(rp, axis=0), axis=-1)
        ok = ~(dd[1:] | dd[:-1])
        inw = _STATS_SDF.at_np(rp) < 0
        for i, c in enumerate(champ):
            v = dp[:, i][ok[:, i]]
            if len(v):
                disp[c].append(v.astype(np.float32))
            n_alive = int((~dd[:, i]).sum())
            frames[c] += n_alive
            if n_alive:
                inwall[c] += int(inw[~dd[:, i], i].sum())
    return {c: (np.concatenate(v) if v else np.zeros(0, np.float32)) for c, v in disp.items()}, frames, inwall


def compute_train_stats(train_files, out_path=None, workers=16):
    from multiprocessing import Pool
    from collections import defaultdict
    champ_disp = defaultdict(list)
    frames = Counter(); inwall = Counter()
    train_files = [str(f) for f in train_files]
    with Pool(workers) as pool:
        for dsp, fr, iw in pool.imap_unordered(_stats_worker, train_files, chunksize=16):
            for c, v in dsp.items():
                if len(v):
                    champ_disp[c].append(v)
            frames.update(fr); inwall.update(iw)
    cut = HP["TELEPORT_CUT"]
    all_disp = np.concatenate([v for vs in champ_disp.values() for v in vs])
    all_cut = all_disp[all_disp < cut]
    disp_scale = float(np.percentile(all_cut, HP["SPD_HI_Q"]))
    STOP_EPS = 1.0

    def mobility(v):
        mv = v[v >= STOP_EPS]
        med = float(np.median(mv)) if len(mv) else 0.0
        return [med, float(np.percentile(v, 90)), float(np.percentile(v, HP["SPD_HI_Q"])),
                float(np.percentile(v, HP["SMAX_Q"])), float((v < STOP_EPS).mean())]

    per_champ, per_q99, per_mob = {}, {}, {}
    for c, vs in champ_disp.items():
        v = np.concatenate(vs); v = v[v < cut]
        if len(v) >= 5000:
            per_champ[c] = float(np.percentile(v, HP["SMAX_Q"]))
            per_q99[c] = float(np.percentile(v, HP["SPD_HI_Q"]))
            per_mob[c] = mobility(v)
    wallpass = {c: inwall[c] / max(frames[c], 1) for c in frames}
    passer = [c for c, r in wallpass.items() if r > HP["WALLPASS_THR"]]
    out = dict(
        disp_scale=dict(disp_scale=disp_scale),
        smax=dict(per_champ=per_champ, default=float(np.percentile(all_cut, HP["SMAX_Q"])), q99=per_q99, q99_default=disp_scale,
                  quantile=HP["SMAX_Q"], teleport_cut=cut, teleport_frac=float((all_disp >= cut).mean())),
        wallpass=dict(rate=wallpass, thr=HP["WALLPASS_THR"], gt_inwall=sum(inwall.values()) / max(sum(frames.values()), 1), passer=passer),
        mobility=dict(per_champ=per_mob, default=mobility(all_cut), stop_eps=STOP_EPS, dims="med_move,q90,q99,smax,stop_frac"),
    )
    out_path = out_path or (config.DATA / "train_stats.json")
    json.dump(out, open(out_path, "w"))
    return out


def split_hash(mid, seed=42):
    h = int(hashlib.md5(f"{seed}:{mid}".encode()).hexdigest(), 16) % 10
    return "train" if h < 8 else ("val" if h == 8 else "test")
