"""Table 1 baselines on the last pre-anchor frame: HP@k, kNN-spatial, decision tree and a tuned XGBoost model."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from .. import io
from .data import load_assets
from .evaluate import metrics
from .features import HP as HPR, PX, PZ, N_FEAT

CONT = [0, 1, 2, 3, 10, 19, 20, 21, 22]
KWIN = 32


def load_split(split, min_deaths=1, limit=0):
    out = []
    for f in io.list_fights(split):
        d = io.load_fight(f)
        y = d["y"].astype(int)
        if y.sum() < min_deaths:
            continue
        out.append({"X": d["X"].astype(np.float32), "y": y, "team": d["team"].astype(int)})
        if limit and len(out) >= limit:
            break
    return out


def score(fights):
    from sklearn.metrics import average_precision_score, roc_auc_score
    s = np.concatenate([f[0] for f in fights])
    p = np.concatenate([f[1] if f[1] is not None else (f[0] >= 0.5).astype(int) for f in fights])
    y = np.concatenate([f[2] for f in fights])
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    v1 = [int(f[2][np.argmax(f[0])] == 1) for f in fights if f[2].sum() > 0]
    return {"f1": 2 * prec * rec / max(prec + rec, 1e-12), "acc": float((p == y).mean()),
            "precision": prec, "recall": rec,
            "ap": float(average_precision_score(y, s)), "auc": float(roc_auc_score(y, s)),
            "victim_recall@1": float(np.mean(v1)) if v1 else float("nan"), "n": int(len(y))}


def hp_topk(data, k):
    fights = []
    for d in data:
        s = 1 - d["X"][-1, :, HPR]
        pred = np.zeros(len(s), int)
        pred[np.argsort(-s)[:min(k, len(s))]] = 1
        fights.append((s, pred, d["y"]))
    return fights


def knn_spatial(data, k):
    fights = []
    for d in data:
        pos = d["X"][-1, :, [PX, PZ]].T
        team, n = d["team"], len(d["y"])
        s, pred = np.zeros(n), np.zeros(n, int)
        for i in range(n):
            dist = np.linalg.norm(pos - pos[i], axis=1)
            dist[i] = np.inf
            kk = min(k, n - 1)
            nb = np.argsort(dist)[:kk]
            n_enemy = int((team[nb] != team[i]).sum())
            n_ally = kk - n_enemy + 1
            s[i] = (n_enemy - n_ally) / max(kk, 1)
            pred[i] = int(n_enemy > n_ally)
        fights.append((s, pred, d["y"]))
    return fights


def decision_tree(train, data, seed=42):
    Xtr = np.concatenate([d["X"][-1, :, :N_FEAT] for d in train])
    ytr = np.concatenate([d["y"] for d in train])
    clf = DecisionTreeClassifier(random_state=seed, min_samples_leaf=50).fit(Xtr, ytr)
    return [(clf.predict_proba(d["X"][-1, :, :N_FEAT])[:, 1], None, d["y"]) for d in data]


def featurize(X, team, champ_table):
    T, N, _ = X.shape
    Wn = X[-KWIN:]
    last = X[-1, :, :N_FEAT]
    ci = np.clip(X[-1, :, N_FEAT].astype(int), 0, champ_table.shape[0] - 1)
    f = [last, champ_table[ci]]
    c = Wn[:, :, CONT]
    f += [c.mean(0), c.min(0), c.max(0), c[-1] - c[0], c.std(0), (c[-1] - c[-2]) if Wn.shape[0] >= 2 else np.zeros_like(c[-1])]
    f += [Wn[:, :, 5].mean(0)[:, None], Wn[:, :, [16, 24, 25, 26]].mean(0)]
    pos, hp, gold, lvl = last[:, 0:2], last[:, 2], last[:, 12], last[:, 11]
    ctx = np.zeros((N, 18), np.float32)
    for p in range(N):
        al = team == team[p]
        en = ~al
        al_o = al.copy()
        al_o[p] = False
        ctx[p, 0], ctx[p, 1], ctx[p, 2], ctx[p, 3] = al.sum(), en.sum(), N, min(T, 131)
        ctx[p, 4] = hp[al].mean()
        ctx[p, 5] = hp[en].mean() if en.any() else 0
        ctx[p, 6] = hp[p] - hp[al].mean()
        ctx[p, 7] = (hp[al] < hp[p]).sum()
        ctx[p, 8] = gold[al].sum() - (gold[en].sum() if en.any() else 0)
        ctx[p, 9] = lvl[al].mean() - (lvl[en].mean() if en.any() else 0)
        ctx[p, 10] = gold[p] - (gold[en].mean() if en.any() else 0)
        ctx[p, 11] = np.linalg.norm(pos[p] - pos.mean(0))
        ctx[p, 12] = np.linalg.norm(pos[p] - pos[en].mean(0)) if en.any() else 0
        ctx[p, 13] = np.linalg.norm(pos[p] - pos[al].mean(0))
        ctx[p, 14] = hp[en].min() if en.any() else 0
        ctx[p, 15] = last[en, 16].sum() if en.any() else 0
        ctx[p, 16] = last[al, 16].sum()
        ctx[p, 17] = hp[al_o].min() if al_o.any() else 1.0
    f.append(ctx)
    return np.concatenate(f, 1).astype(np.float32)


def xgboost_tuned(train, val, test, seeds=(42, 1, 2), n_trials=40, n_rounds=3000, early_stopping=100, nthread=8):
    import xgboost as xgb
    table, _ = load_assets()
    fx = lambda data: (np.concatenate([featurize(d["X"], d["team"], table) for d in data]),
                       np.concatenate([d["y"] for d in data]))
    Xtr, ytr = fx(train)
    Xva, yva = fx(val)
    Xte, yte = fx(test)
    dtr, dva, dte = (xgb.DMatrix(X, y, nthread=nthread) for X, y in ((Xtr, ytr), (Xva, yva), (Xte, yte)))
    rng = np.random.default_rng(0)
    pos_w = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    base = {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "nthread": nthread}
    f1 = lambda y, p: metrics(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))), y, [])["f1"]
    trials = []
    for _ in range(n_trials):
        hp = dict(max_depth=int(rng.integers(3, 10)), eta=float(10 ** rng.uniform(-2.0, -0.7)),
                  min_child_weight=float(10 ** rng.uniform(0, 1.7)), subsample=float(rng.uniform(0.6, 1.0)),
                  colsample_bytree=float(rng.uniform(0.4, 1.0)), reg_lambda=float(10 ** rng.uniform(-1, 1.5)),
                  gamma=float(rng.choice([0, 0.5, 1, 2])), scale_pos_weight=float(rng.choice([1.0, np.sqrt(pos_w), pos_w])))
        b = xgb.train({**hp, **base, "seed": 42}, dtr, num_boost_round=n_rounds, evals=[(dva, "val")],
                      early_stopping_rounds=early_stopping, verbose_eval=False)
        pv = b.predict(dva, iteration_range=(0, b.best_iteration + 1))
        trials.append(dict(hp=hp, rounds=int(b.best_iteration + 1), val_f1=f1(yva, pv)))
    best = max(trials, key=lambda r: r["val_f1"])
    runs = {}
    for seed in seeds:
        b = xgb.train({**best["hp"], **base, "seed": int(seed)}, dtr, best["rounds"])
        pt = b.predict(dte)
        z = np.log(np.clip(pt, 1e-6, 1 - 1e-6) / (1 - np.clip(pt, 1e-6, 1 - 1e-6)))
        per_fight, s = [], 0
        for d in test:
            n = len(d["y"])
            per_fight.append((z[s:s + n], yte[s:s + n]))
            s += n
        runs[str(seed)] = metrics(z, yte, per_fight)
    return dict(best=best, n_trials=len(trials), n_features=int(Xtr.shape[1]), per_seed=runs)


def run_all(seeds=(42, 1, 2, 3, 4, 5, 6, 7, 8, 9), fast=False, nthread=8):
    limit = 40 if fast else 0
    tr, va, te = load_split("train", limit=limit), load_split("val", limit=limit), load_split("test", limit=limit)
    k_hp = max(range(1, 6), key=lambda k: score(hp_topk(va, k))["f1"])
    k_nn = max(range(1, 10), key=lambda k: score(knn_spatial(va, k))["f1"])
    out = {"n_fights": {"train": len(tr), "val": len(va), "test": len(te)},
           "hp_topk": {"k": k_hp, "test": score(hp_topk(te, k_hp))},
           "knn_spatial": {"k": k_nn, "test": score(knn_spatial(te, k_nn))},
           "decision_tree": {"per_seed": {str(s): score(decision_tree(tr, te, seed=s)) for s in seeds}}}
    out["xgboost"] = xgboost_tuned(tr, va, te, seeds=seeds[:3], n_trials=3 if fast else 40,
                                   n_rounds=50 if fast else 3000, early_stopping=10 if fast else 100, nthread=nthread)
    return out
