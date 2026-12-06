import json
import numpy as np

CHAMPS = ["Aatrox", "Ahri", "Akali", "Alistar", "Amumu", "Anivia", "Annie", "Ashe", "Azir", "Bard"]
TEAM = np.array([100, 100, 100, 100, 100, 200, 200, 200, 200, 200], np.int16)
FEATURE_NAMES = ["pos_x", "pos_z", "hp_ratio", "resource_ratio", "no_resource", "is_alive", "ad", "ap", "armor", "mr", "move_speed",
                 "level", "gold_total", "kills", "deaths", "assists", "R_available", "team_is_blue", "joined", "n_enemies_near",
                 "n_allies_near", "dist_nearest_enemy", "dist_nearest_ally", "flash_available", "q_available", "w_available", "e_available"]


def make_segment(F=200, seed=0, seg_bounds=None):
    rng = np.random.default_rng(seed)
    base = rng.uniform(3000, 11000, size=(10, 2))
    steps = rng.normal(0, 25, size=(F, 10, 2))
    pos = (base[None] + np.cumsum(steps, 0)).astype(np.float32)
    feat = np.zeros((F, 10, 6), np.float32)
    feat[:, :, 0] = rng.uniform(0.3, 1.0, size=(F, 10))
    feat[:, :, 1] = rng.uniform(0.2, 1.0, size=(F, 10))
    feat[:, :, 2] = 0.9
    feat[:, :, 3] = 0.6
    feat[:, :, 5] = np.where(TEAM == 100, 1.0, -1.0)[None]
    sb = np.array(seg_bounds if seg_bounds is not None else [[0, F]], np.int64)
    return dict(pos=pos, feat=feat, champ=np.array(CHAMPS, dtype="<U12"), team=TEAM.copy(), seg_bounds=sb,
                enc_flag=np.ones(len(sb), np.int64), dt=np.float32(0.128))


def make_fight(seg, parts, a_loc, T_pre, mid, name, y=None, shift=0.0):
    parts = list(parts)
    t0 = a_loc - T_pre
    X = np.zeros((T_pre, len(parts), 28), np.float32)
    for j, p in enumerate(parts):
        X[:, j, 0:2] = (seg["pos"][t0:a_loc, p] + shift - 7500.0) / 7500.0
        X[:, j, 2] = seg["feat"][t0:a_loc, p, 0]
        X[:, j, 3] = seg["feat"][t0:a_loc, p, 1]
        X[:, j, 5] = 1.0
        X[:, j, 17] = float(seg["team"][p] == 100)
        X[:, j, 27] = p + 1
    yy = np.zeros(len(parts), np.int8) if y is None else np.array(y, np.int8)
    if y is None:
        yy[0] = 1
    return dict(X=X, y=yy, team=seg["team"][parts].astype(np.int16), joined=np.ones(len(parts), np.int8),
                champ=seg["champ"][parts], frame_indices=np.arange(t0, a_loc, dtype=np.int32),
                feature_names=np.array(FEATURE_NAMES, dtype="<U18"), fight_id=np.array(name.replace(".npz", "")),
                match_id=np.array(mid), fight_level=np.int8(1), is_no_death=np.bool_(False))


def write_release(root, n_fights=2, T_pre=40, a_loc=100, F=200):
    root.mkdir(parents=True, exist_ok=True)
    (root / "tensors_tau14c" / "test").mkdir(parents=True)
    (root / "segments").mkdir()
    (root / "segments_recovered").mkdir()
    (root / "segments_padded").mkdir()
    recs, recs_r, recs_p = [], [], []
    for k in range(n_fights):
        mid = f"M{k+1:04d}"
        seg = make_segment(F, seed=k)
        np.savez_compressed(root / "segments" / f"{mid}.npz", **seg)
        parts = [0, 1, 2, 5, 6, 7]
        name = f"{mid}_e000.npz"
        d = make_fight(seg, parts, a_loc, T_pre, mid, name)
        np.savez_compressed(root / "tensors_tau14c" / "test" / name, **d)
        g = max(0 + 32, a_loc - 68)
        recs.append(dict(mid=mid, si=0, a_loc=a_loc, g_loc=g, t0_loc=a_loc - T_pre, amap=parts, fight=name, objective=None,
                         centroid=[7500.0, 7500.0], n_parts=len(parts), n_deaths=1, n_blue=3, n_red=3))
        segr = make_segment(F, seed=100 + k)
        np.savez_compressed(root / "segments_recovered" / f"{mid}.npz", **segr)
        name_r = f"{mid}_e001.npz"
        dr = make_fight(segr, parts, a_loc, T_pre, mid, name_r)
        np.savez_compressed(root / "tensors_tau14c" / "test" / name_r, **dr)
        recs_r.append(dict(mid=mid, si=0, a_loc=a_loc, g_loc=a_loc - 68, t0_loc=a_loc - T_pre, amap=parts, fight=name_r, n_blue=3,
                           n_parts=len(parts), raw_anchor=a_loc))
        segp = make_segment(F, seed=200 + k)
        np.savez_compressed(root / "segments_padded" / f"{mid}.npz", **segp)
        name_p = f"{mid}_e002.npz"
        dp = make_fight(segp, parts, a_loc, T_pre, mid, name_p)
        np.savez_compressed(root / "tensors_tau14c" / "test" / name_p, **dp)
        recs_p.append(dict(mid=mid, si=0, a_loc=a_loc, g_loc=a_loc - 68, t0_loc=a_loc - T_pre, amap=parts, fight=name_p, n_blue=3,
                           n_parts=len(parts), raw_anchor=a_loc))
    json.dump(dict(aligned=recs, skip_reasons={}, rule="synthetic"), open(root / "case_index.json", "w"))
    json.dump(dict(aligned=recs_r, skip_reasons={}, n_skipped=0, rule="synthetic"), open(root / "case_index_recovered.json", "w"))
    json.dump(dict(aligned=recs_p, rule="synthetic"), open(root / "case_index_padded.json", "w"))
    json.dump(dict(no_res=["Aatrox"]), open(root / "champ_nores.json", "w"))
    return recs, recs_r
