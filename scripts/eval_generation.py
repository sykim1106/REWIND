import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rewind.eval.genmetrics import evaluate_generator
from rewind.generators.registry import NAMES


def main():
    ap = argparse.ArgumentParser(description="Generation metrics of a generator on the windows of the 1,871 test fights (all 8,628 windows by default).")
    ap.add_argument("--gen", required=True, choices=NAMES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-windows", type=int, default=0, help="0 = all 8,628 windows of the 1,871 test fights")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--ckpt-dir", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    a = ap.parse_args()
    r = evaluate_generator(a.gen, a.seed, K=a.k, n_windows=a.n_windows, batch=a.batch,
                           ckpt_dir=Path(a.ckpt_dir) if a.ckpt_dir else None, out_dir=Path(a.out) if a.out else None)
    s = r["summary"]
    print(f"{a.gen} s{a.seed}: n={r['n_windows']} minJADE {s['minADE']:.1f} minJFDE {s['minFDE']:.1f} "
          f"Pt-wall {100 * s['ptwall']['all']:.2f}% Ghost {100 * s['ghost_rate']:.1f}% Near-W1 {s['nearest_w1']:.1f} "
          f"Form {100 * s['formation']:.1f}% Div {s['diversity']:.0f} hpMAE {s['hp_mae']:.3f} resMAE {s['res_mae']:.3f}")


if __name__ == "__main__":
    main()
