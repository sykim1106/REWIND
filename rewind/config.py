import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("REWIND_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("REWIND_RESULTS", ROOT / "results"))
ASSETS = ROOT / "assets"
TAU = 14
W = 32
T_F = int(os.environ.get("REWIND_TF", 75))
DT = 0.128
N_PLAYERS = 10
MAP_SIZE = 15000.0
SPLITS = ("train", "val", "test")


def tensor_dir(split):
    return DATA / "tensors_tau14c" / split


def segment_dir():
    return DATA / "segments"


def checkpoint_dir():
    return DATA / "checkpoints"
