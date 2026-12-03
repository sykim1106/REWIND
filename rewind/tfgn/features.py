"""Feature layout of the per-fight tensors and the robust standardization used by every model."""
import numpy as np
import torch

FEATURE_NAMES = [
    "pos_x", "pos_z", "hp_ratio", "resource_ratio", "no_resource", "is_alive",
    "ad", "ap", "armor", "mr", "move_speed", "level", "gold_total",
    "kills", "deaths", "assists", "R_available", "team_is_blue", "joined",
    "n_enemies_near", "n_allies_near", "dist_nearest_enemy", "dist_nearest_ally",
    "flash_available", "q_available", "w_available", "e_available",
]
N_FEAT = len(FEATURE_NAMES)
CHAMP_COL = N_FEAT
BINARY_COLS = [4, 5, 16, 17, 18, 23, 24, 25, 26]
PX, PZ, HP, RES, ALIVE, LEVEL, GOLD = 0, 1, 2, 3, 5, 11, 12
FEAT_CLIP = 10.0


def standardize(X, median, scale, clip=FEAT_CLIP):
    X = torch.as_tensor(X)
    median = torch.as_tensor(median, dtype=X.dtype, device=X.device)
    scale = torch.as_tensor(scale, dtype=X.dtype, device=X.device)
    present = (X != 0).any(-1, keepdim=True)
    Xs = ((X - median) / scale).clamp(-clip, clip)
    return torch.where(present, Xs, torch.zeros_like(Xs))


def select_last_k(X, time_mask, K):
    B, T, N, F = X.shape
    L = time_mask.sum(1)
    off = torch.arange(K, device=X.device)
    raw = L[:, None] - K + off[None, :]
    kmask = raw >= 0
    idx = raw.clamp(min=0)
    Xk = torch.gather(X, 1, idx[:, :, None, None].expand(B, K, N, F))
    return Xk, kmask


def frame_velocity(Xk):
    pos = Xk[..., [PX, PZ]]
    v = torch.zeros_like(pos)
    v[:, 1:] = pos[:, 1:] - pos[:, :-1]
    return v[..., 0], v[..., 1]


def frame_trends(Xk):
    cols = Xk[..., [HP, LEVEL, GOLD]]
    d = torch.zeros_like(cols)
    d[:, 1:] = cols[:, 1:] - cols[:, :-1]
    return d


def node_features(Xk):
    vx, vz = frame_velocity(Xk)
    speed = torch.sqrt(vx ** 2 + vz ** 2 + 1e-9)
    return torch.cat([Xk, vx[..., None], vz[..., None], speed[..., None]], dim=-1)


def edge_features(Xk, node_mask, team):
    B, K, N, F = Xk.shape
    px, pz = Xk[..., PX], Xk[..., PZ]
    rel_x = px[..., None, :] - px[..., :, None]
    rel_z = pz[..., None, :] - pz[..., :, None]
    dist = torch.sqrt(rel_x ** 2 + rel_z ** 2 + 1e-9)
    opp = (team[:, None, :, None] != team[:, None, None, :]).float().expand(B, K, N, N)
    lvl = Xk[..., LEVEL]
    lvl_gap = lvl[..., None, :] - lvl[..., :, None]
    vx, vz = frame_velocity(Xk)
    rel_vx = vx[..., None, :] - vx[..., :, None]
    rel_vz = vz[..., None, :] - vz[..., :, None]
    pp = torch.stack([dist, rel_x, rel_z, rel_vx, rel_vz, rel_x / dist, rel_z / dist, opp, lvl_gap], dim=-1)
    vm = node_mask[:, None, :]
    pair = (vm[..., :, None] & vm[..., None, :]).expand(B, K, N, N).clone()
    eye = torch.eye(N, dtype=torch.bool, device=Xk.device)
    return pp, pair & ~eye[None, None]


def fill_channels(X, cols, values):
    if cols:
        X[..., cols] = torch.as_tensor(values, dtype=X.dtype, device=X.device)
    return X
