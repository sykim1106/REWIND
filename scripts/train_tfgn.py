"""Train TFGN or a Table 1 variant on the fight tensors and evaluate it on the 1,871 test fights."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rewind.tfgn.train import train
from rewind.tfgn.variants import ARCHS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="tfgn", choices=ARCHS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mask", default="")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    mask = [int(c) for c in a.mask.split(",") if c.strip()]
    train(a.arch, a.seed, out_dir=a.out, epochs=a.epochs, mask=mask, limit=a.limit, device=a.device, num_workers=a.workers)


if __name__ == "__main__":
    main()
