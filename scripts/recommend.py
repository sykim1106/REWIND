"""Command line for the recommendation experiment and its summary."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rewind.recommend import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="diff")
    ap.add_argument("--gen-seed", type=int, default=42)
    ap.add_argument("--tfgn-ckpt", default=None)
    ap.add_argument("--fights", default="all", choices=["all", "aligned944", "recovered"])
    ap.add_argument("--s", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rule", default="paper", choices=["paper", "eq12"])
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--eta1", type=float, default=0.0)
    ap.add_argument("--eta2", type=float, default=0.0)
    ap.add_argument("--eps", type=float, default=0.0)
    ap.add_argument("--presets", default="", help="comma-separated preset names (aggressive,neutral,defensive) or weights")
    ap.add_argument("--save-probs", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        out_d = Path(a.out or run.config.RESULTS / "recommend") / f"{a.gen}_s{a.gen_seed}"
        res = run.summarize(out_d)
        print(json.dumps({k: res[k] for k in ("n_rows", "all", "aligned", "recovered")}, indent=1))
        return
    presets = [p for p in a.presets.split(",") if p] or None
    r = run.recommend(a.gen, a.gen_seed, a.tfgn_ckpt, a.fights, a.s, a.chunk, a.shard, a.nshard, a.limit, a.out, a.device, presets,
                      rule=a.rule, w=a.w, eta1=a.eta1, eta2=a.eta2, eps=a.eps, save_probs=a.save_probs)
    print(json.dumps(r))
    if r["n_skipped"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
