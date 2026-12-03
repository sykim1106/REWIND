import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rewind import config
from rewind.dtg.train import train_generator, DIFFUSION_NAMES, BASELINE_NAMES


def main():
    ap = argparse.ArgumentParser(description="Train DTG, one of its ablations, VBD-style or a baseline generator.")
    ap.add_argument("--gen", required=True, choices=DIFFUSION_NAMES + BASELINE_NAMES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="train on the first N windows only (smoke runs)")
    ap.add_argument("--out", type=str, default="", help="checkpoint directory (default: REWIND_DATA/checkpoints)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out) if a.out else config.checkpoint_dir()
    r = train_generator(a.gen, a.seed, out, epochs=a.epochs or None, limit=a.limit, workers=a.workers)
    print(f"best probe minJADE {r['best_probe_minade']:.1f} at epoch {r['best_ep']} ({r['minutes']} min)")


if __name__ == "__main__":
    main()
