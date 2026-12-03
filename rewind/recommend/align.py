"""Alignment of the 1,871 test fights to generator segments (the 32-68 frame rule) and the recommendation fight index."""
import json
from pathlib import Path
import numpy as np
from .. import config, io

POS_C, POS_S = 7500.0, 7500.0
MAX_LEAD = 68
MIN_LEAD = 32
OBJECTIVES = {"baron": (4950.0, 10400.0), "dragon": (9850.0, 4400.0)}
OBJ_RADIUS = 2300.0


def to_raw(xz):
    return xz * POS_S + POS_C


def align_fight(d, seg, fight_name, W=None, T_F=None):
    W = W or config.W
    T_F = T_F or config.T_F
    champs = [str(c) for c in seg["champ"]]
    team_s = np.asarray(seg["team"])
    Np = d["X"].shape[1]
    amap = []
    for p in range(Np):
        cand = [i for i in range(len(champs)) if team_s[i] == d["team"][p] and champs[i] == str(d["champ"][p])]
        if len(cand) != 1:
            return None, "champ_map_fail"
        amap.append(cand[0])
    amap = np.array(amap)
    X = d["X"]
    T_pre = X.shape[0]
    raw_last = to_raw(X[-1, :, 0:2])
    pos = seg["pos"]
    for si, ((s0, s1), fl) in enumerate(zip(seg["seg_bounds"], seg["enc_flag"])):
        if fl != 1:
            continue
        sp = pos[s0:s1]
        diff = np.abs(sp[:, amap, :] - raw_last[None]).max(axis=(1, 2))
        for h in np.where(diff < 1.0)[0]:
            kk = min(3, T_pre - 1, h)
            ok = all(np.abs(sp[h - k, amap] - to_raw(X[-1 - k, :, 0:2])).max() < 1.0 for k in range(1, kk + 1))
            if not ok:
                continue
            a_loc = int(s0 + h + 1)
            g = max(int(s0) + W, a_loc - MAX_LEAD)
            if a_loc - g < MIN_LEAD or a_loc - g > T_F or g - W < s0 or a_loc > s1:
                return None, "window_out_of_segment"
            return dict(mid=str(d["match_id"]), si=int(si), a_loc=a_loc, g_loc=int(g), t0_loc=int(a_loc - T_pre),
                        amap=amap.tolist(), fight=fight_name, short_future=bool(g + T_F > s1)), None
    return None, "position_match_fail"


def describe(rec, d):
    cen = to_raw(d["X"][-1, :, 0:2]).mean(axis=0)
    rec["objective"] = next((k for k, (ox, oz) in OBJECTIVES.items() if (cen[0] - ox) ** 2 + (cen[1] - oz) ** 2 <= OBJ_RADIUS ** 2), None)
    rec["centroid"] = [float(cen[0]), float(cen[1])]
    rec["n_parts"] = int(d["X"].shape[1])
    rec["n_deaths"] = int(d["y"].sum())
    n_blue = int((d["team"] == 100).sum())
    rec["n_blue"], rec["n_red"] = n_blue, rec["n_parts"] - n_blue
    return rec


def build_case_index(tensor_dir, segment_dir, W=None, T_F=None):
    tensor_dir, segment_dir = Path(tensor_dir), Path(segment_dir)
    aligned, reasons = [], {}
    for f in sorted(tensor_dir.glob("*.npz")):
        d = io.load_fight(f)
        if int(d["y"].sum()) < 1:
            continue
        seg_path = segment_dir / f"{d['match_id']}.npz"
        if not seg_path.exists():
            reasons["no_segment_file"] = reasons.get("no_segment_file", 0) + 1
            continue
        rec, err = align_fight(d, io.load_segment(seg_path), f.name, W, T_F)
        if err:
            reasons[err] = reasons.get(err, 0) + 1
            continue
        aligned.append(describe(rec, d))
    return dict(aligned=aligned, skip_reasons=reasons, rule=f"g = max(s0+W, a-{MAX_LEAD}); {MIN_LEAD} <= a-g <= T_F")


def load_case_index(kind="aligned", data_dir=None):
    data_dir = Path(data_dir or config.DATA)
    name = {"aligned": "case_index.json", "recovered": "case_index_recovered.json"}[kind]
    recs = json.load(open(data_dir / name))["aligned"]
    for r in recs:
        r["kind"] = kind
    return recs


def segment_path(rec, data_dir=None):
    data_dir = Path(data_dir or config.DATA)
    sub = "segments_recovered" if rec.get("kind") == "recovered" else "segments"
    return data_dir / sub / f"{rec['mid']}.npz"


def is_short_future(rec, seg, T_F=None):
    T_F = T_F or config.T_F
    s1 = int(seg["seg_bounds"][rec["si"]][1])
    return rec["g_loc"] + T_F > s1


def filtered_index(records, min_blue=2, min_parts=4, drop_short_future=True, data_dir=None, T_F=None):
    out = []
    for r in records:
        if r["n_blue"] < min_blue or r["n_parts"] < min_parts:
            continue
        if drop_short_future:
            short = r.get("short_future")
            if short is None:
                p = segment_path(r, data_dir)
                short = is_short_future(r, io.load_segment(p), T_F) if p.exists() else False
            if short:
                continue
        out.append(r)
    return out


def fight_list(fights="all", data_dir=None, **kw):
    out = []
    if fights in ("all", "aligned944", "aligned"):
        recs = filtered_index(load_case_index("aligned", data_dir), data_dir=data_dir, **kw)
        out += [(i, r) for i, r in enumerate(recs)]
    if fights in ("all", "recovered"):
        recs = filtered_index(load_case_index("recovered", data_dir), data_dir=data_dir, drop_short_future=False)
        out += [(100000 + i, r) for i, r in enumerate(recs)]
    return out
