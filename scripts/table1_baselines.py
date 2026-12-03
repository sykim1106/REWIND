"""Run the Table 1 rule-based, decision-tree and XGBoost baselines on the fight tensors."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rewind import config
from rewind.tfgn.baselines import run_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else config.RESULTS / "table1_baselines.json"
    res = run_all(tuple(a.seeds), fast=a.fast, nthread=a.threads)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    for name in ("hp_topk", "knn_spatial"):
        t = res[name]["test"]
        print(f"{name} k={res[name]['k']} F1 {t['f1']:.4f} AUC {t['auc']:.4f}")
    for name in ("decision_tree", "xgboost"):
        ps = res[name]["per_seed"]
        f1 = [v["f1"] for v in ps.values()]
        print(f"{name} F1 {sum(f1) / len(f1):.4f} over {len(f1)} seeds")


if __name__ == "__main__":
    main()
