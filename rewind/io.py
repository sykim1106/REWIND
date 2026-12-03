import json
from pathlib import Path
import numpy as np
from . import config


def list_fights(split):
    return sorted(config.tensor_dir(split).glob("*.npz"))


def load_fight(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_segment(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_feat_stats(path=None):
    z = np.load(path or (config.DATA / "feat_stats_tau14.npz"), allow_pickle=False)
    return z["median"].astype(np.float32), z["scale"].astype(np.float32), z["binary"].astype(bool)


def load_json(path):
    return json.load(open(path))


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1)
