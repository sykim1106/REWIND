import os
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not os.environ.get("REWIND_DATA"), reason="REWIND_DATA not set")


def test_train_one_epoch_and_reload(tmp_path):
    from rewind import config
    from rewind.tfgn.train import train
    from rewind.tfgn.evaluate import load_tfgn, tfgn_probs
    from rewind.tfgn.data import TeamfightDataset, make_loader
    from rewind.tfgn import baselines
    if not list(config.tensor_dir("train").glob("*.npz")):
        pytest.skip("no tensors under REWIND_DATA")
    res = train("tfgn", seed=1, out_dir=tmp_path, epochs=1, limit=12, device="cpu", mask=[23])
    assert np.isfinite(res["test"]["f1"]) and res["test"]["n"] > 0
    ck = tmp_path / "ckpt_tfgn_s1_mask23.pt"
    assert ck.exists() and (tmp_path / "tfgn_s1_mask23.json").exists() and (tmp_path / "tfgn_s1_mask23_test.npz").exists()
    model = load_tfgn(ck, "cpu")
    ds = TeamfightDataset("test", limit=2)
    b = next(iter(make_loader(ds, 2, False)))
    p = tfgn_probs(model, b["X"], b["team"])
    assert p.shape == (b["X"].shape[0], b["X"].shape[2]) and np.all((p >= 0) & (p <= 1))
    out = baselines.run_all(seeds=(42, 1), fast=True, nthread=2)
    assert np.isfinite(out["decision_tree"]["per_seed"]["42"]["f1"])
    assert "42" in out["xgboost"]["per_seed"]
