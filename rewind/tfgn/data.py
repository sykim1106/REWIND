"""Per-fight tensor dataset, padding collate and device transfer for TFGN training and evaluation."""
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .. import config, io


class TeamfightDataset(Dataset):
    def __init__(self, split, min_deaths=1, limit=0, files=None):
        files = list(files) if files is not None else io.list_fights(split)
        if min_deaths > 0:
            files = [f for f in files if int(np.load(f, allow_pickle=False)["y"].sum()) >= min_deaths]
        self.files = files[:limit] if limit else files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = io.load_fight(self.files[i])
        return {"X": d["X"].astype(np.float32), "y": d["y"], "team": d["team"], "joined": d["joined"]}


def collate(batch):
    B = len(batch)
    t_max = max(b["X"].shape[0] for b in batch)
    n_max = max(b["X"].shape[1] for b in batch)
    feat = batch[0]["X"].shape[2]
    X = np.zeros((B, t_max, n_max, feat), dtype=np.float32)
    y = np.full((B, n_max), -100, dtype=np.int64)
    team = np.zeros((B, n_max), dtype=np.int64)
    time_mask = np.zeros((B, t_max), dtype=bool)
    node_mask = np.zeros((B, n_max), dtype=bool)
    for i, b in enumerate(batch):
        t, n = b["X"].shape[0], b["X"].shape[1]
        X[i, :t, :n] = b["X"]
        y[i, :n] = b["y"]
        team[i, :n] = b["team"]
        time_mask[i, :t] = True
        node_mask[i, :n] = True
    return {"X": X, "y": y, "team": team, "time_mask": time_mask, "node_mask": node_mask}


def make_loader(ds, batch_size, shuffle, num_workers=0):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=collate)


def to_torch(batch, device):
    return {"X": torch.from_numpy(batch["X"]).float().to(device),
            "y": torch.from_numpy(batch["y"]).float().to(device),
            "team": torch.from_numpy(batch["team"]).long().to(device),
            "node_mask": torch.from_numpy(batch["node_mask"]).to(device),
            "time_mask": torch.from_numpy(batch["time_mask"]).to(device)}


def load_assets():
    table = np.load(config.ASSETS / "champ_static.npz", allow_pickle=False)["table"]
    vocab = json.load(open(config.ASSETS / "champ_vocab.json"))
    return table, vocab
