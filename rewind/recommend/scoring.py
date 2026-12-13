"""Counterfactual scoring: substitute generated positions and vitals into the fight tensor and read TFGN death risks."""
import numpy as np
from .align import POS_C, POS_S

IDX_HP, IDX_RES = 2, 3
IDX_NE, IDX_NA, IDX_DE, IDX_DA = 19, 20, 21, 22
SP_RAD = 1300.0
IS_DEAD = 4


def default_probs_fn():
    from ..tfgn.evaluate import tfgn_probs
    return tfgn_probs


def scored_frames(rec, T_pre):
    return [t for t in range(T_pre) if rec["t0_loc"] + t >= rec["g_loc"]]


def counterfactual_windows(rec, abs_pos, d, seg, vit=None, nores=None):
    X = d["X"].astype(np.float32)
    T_pre, Np, _ = X.shape
    team_p = np.asarray(d["team"])
    team_s = np.asarray(seg["team"])
    amap = np.array(rec["amap"])
    feat = seg["feat"]
    N = abs_pos.shape[0]
    ts = scored_frames(rec, T_pre)
    Xc = np.repeat(X[None], N, axis=0)
    champs = [str(c) for c in d["champ"]]
    res_inject = np.array([nores is None or c not in nores for c in champs], bool)
    for t in ts:
        gi = rec["t0_loc"] + t - rec["g_loc"]
        fr = rec["t0_loc"] + t
        all10 = abs_pos[:, gi]
        living = feat[fr, :, IS_DEAD] == 0
        for p in range(Np):
            Xc[:, t, p, 0:2] = (abs_pos[:, gi, amap[p]] - POS_C) / POS_S
            if vit is not None:
                Xc[:, t, p, IDX_HP] = vit[:, gi, amap[p], 0]
                if res_inject[p]:
                    Xc[:, t, p, IDX_RES] = vit[:, gi, amap[p], 1]
        for p in range(Np):
            me = amap[p]
            pp = all10[:, me]
            dist = np.linalg.norm(all10 - pp[:, None], axis=2)
            dist[:, me] = np.inf
            dist[:, ~living] = np.inf
            opp_m = (team_s != team_p[p])[None]
            de = np.where(opp_m, dist, np.inf)
            da = np.where(~opp_m, dist, np.inf)
            da[:, me] = np.inf
            Xc[:, t, p, IDX_NE] = (de <= SP_RAD).sum(1) / 5.0
            Xc[:, t, p, IDX_NA] = (da <= SP_RAD).sum(1) / 5.0
            Xc[:, t, p, IDX_DE] = np.minimum(de.min(1), POS_S) / POS_S
            Xc[:, t, p, IDX_DA] = np.minimum(da.min(1), POS_S) / POS_S
    return X, Xc, ts


def score_joint(tfgn, rec, ally, abs_pos, d, seg, vit=None, nores=None, return_xc=False, probs_fn=None):
    probs_fn = probs_fn or default_probs_fn()
    X, Xc, ts = counterfactual_windows(rec, abs_pos, d, seg, vit, nores)
    team_p = np.asarray(d["team"])
    Np = X.shape[1]
    p_base = probs_fn(tfgn, X[None], team_p)[0]
    p_cand = probs_fn(tfgn, Xc, team_p)
    ally_rows = np.array([p for p in range(Np) if team_p[p] == ally])
    opp_rows = np.array([p for p in range(Np) if team_p[p] != ally])
    if return_xc:
        return p_base, p_cand, ally_rows, opp_rows, X, Xc, ts
    return p_base, p_cand, ally_rows, opp_rows


def risk_means(p_base, p_cand, ally_rows, opp_rows):
    Ra_b = float(p_base[ally_rows].mean())
    Ro_b = float(p_base[opp_rows].mean())
    Ra = p_cand[:, ally_rows].mean(1)
    Ro = p_cand[:, opp_rows].mean(1)
    return Ra_b, Ro_b, Ra, Ro
