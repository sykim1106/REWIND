import json
import numpy as np
import pytest
import torch
from rewind import config
from rewind.dtg.segments import HP, anchors_for_segment, interp_positions_native
from rewind.dtg.windows import VitalsWindowDataset, make_loader, expand_item, make_batch, batch_for

HAVE_DATA = (config.DATA / "windows_index_test.json").exists() and (config.DATA / "train_stats.json").exists()


def test_anchors_and_interpolation():
    assert anchors_for_segment(107, 32, 75, 16) == [32]
    assert anchors_for_segment(106, 32, 75, 16) == []
    L = 40
    stair = np.zeros((L, 3, 2), np.float32)
    stair[:, 0, 0] = (np.arange(L) // 3) * 150.0; stair[:, 0, 1] = 500.0
    stair[:, 1] = 3000.0
    ip = interp_positions_native(stair)
    st = np.diff(ip[:36, 0, 0])
    assert abs(st.mean() - 50) < 2 and st.std() < 5
    assert np.abs(ip[:, 1] - 3000).max() < 1e-6


@pytest.mark.skipif(not HAVE_DATA, reason="fight data not available")
def test_window_shapes():
    ds = VitalsWindowDataset("test")
    it = ds[0]
    W, Tf = HP["W"], HP["T_F"]
    assert it["past"].shape == (W, 10, 10) and it["fut"].shape == (Tf, 10, 4) and it["fut_disp"].shape == (Tf, 10, 2)
    assert it["alive"].shape == (Tf, 10) and it["patch"].shape == (10, 1, 33, 33) and it["champ"].shape == (10,)
    assert np.isfinite(it["fut"]).all() and it["fut"][..., 2:].min() >= -1 and it["fut"][..., 2:].max() <= 1
    assert np.allclose(it["fut"][..., :2], it["fut_disp"])
    ldr = make_loader(ds, 2, False, workers=0)
    b = next(iter(ldr))
    assert b["past"].shape == (2, W, 10, 10) and b["team"].dtype == torch.int64
    mid, si, a, flag = ds.index[0]
    rec = dict(mid=mid, si=si, g_loc=int(a + ds_seg_start(ds, mid, si)))
    bb, seg = batch_for(ds, rec, 3, "cpu")
    assert bb["past"].shape == (3, W, 10, 10) and torch.allclose(bb["past"][0], torch.as_tensor(it["past"]))
    from rewind.dtg.segments import seg_npz
    d = seg_npz(ds.seg_dir, mid)
    s0, _ = d["seg_bounds"][si]
    mb = make_batch(ds, d["pos_i"][s0 + a - W:s0 + a], d["feat"][s0 + a - W:s0 + a], d["champ"].tolist(), d["team"], 2, "cpu")
    assert torch.allclose(mb["past"][0], torch.as_tensor(it["past"]), atol=1e-5)


def ds_seg_start(ds, mid, si):
    from rewind.dtg.segments import seg_npz
    return int(seg_npz(ds.seg_dir, mid)["seg_bounds"][si][0])
