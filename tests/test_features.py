import numpy as np
import torch
from rewind.tfgn.features import FEATURE_NAMES, BINARY_COLS, N_FEAT, standardize, select_last_k

EXPECTED = ["pos_x", "pos_z", "hp_ratio", "resource_ratio", "no_resource", "is_alive", "ad", "ap", "armor", "mr",
            "move_speed", "level", "gold_total", "kills", "deaths", "assists", "R_available", "team_is_blue", "joined",
            "n_enemies_near", "n_allies_near", "dist_nearest_enemy", "dist_nearest_ally", "flash_available",
            "q_available", "w_available", "e_available"]


def test_feature_order():
    assert FEATURE_NAMES == EXPECTED
    assert N_FEAT == 27
    assert BINARY_COLS == [4, 5, 16, 17, 18, 23, 24, 25, 26]
    assert FEATURE_NAMES.index("flash_available") == 23


def test_standardize_keeps_absent_rows_zero_and_clips():
    X = torch.zeros(1, 2, 3, 27)
    X[0, :, 0, :] = 1.0
    X[0, 0, 1, 2] = 1000.0
    median = np.zeros(27, np.float32)
    scale = np.full(27, 0.5, np.float32)
    Xs = standardize(X, median, scale)
    assert torch.all(Xs[0, :, 2, :] == 0)
    assert torch.allclose(Xs[0, :, 0, :], torch.full((2, 27), 2.0))
    assert float(Xs[0, 0, 1, 2]) == 10.0


def test_select_last_k_takes_most_recent_valid_frames():
    X = torch.arange(6, dtype=torch.float32).view(1, 6, 1, 1).expand(1, 6, 2, 3).clone()
    tm = torch.tensor([[True, True, True, True, False, False]])
    Xk, kmask = select_last_k(X, tm, 3)
    assert Xk[0, :, 0, 0].tolist() == [1.0, 2.0, 3.0]
    assert kmask.all()
    Xk, kmask = select_last_k(X, tm, 6)
    assert kmask[0].tolist() == [False, False, True, True, True, True]
