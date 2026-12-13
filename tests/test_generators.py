import os
from pathlib import Path
import numpy as np
import pytest
import torch
from rewind import config
from rewind.dtg.segments import HP
from rewind.dtg.terrain import SDF
from rewind.generators.registry import NAMES, build_model, checkpoint_name, load_state, Sampler

HAVE_DATA = (config.DATA / "windows_index_test.json").exists() and (config.DATA / "train_stats.json").exists()
CKPT_SRC = Path(os.environ.get("REWIND_REF_CKPT", str(config.checkpoint_dir())))


def synthetic_batch(B=2):
    A, W, Tf = 10, HP["W"], HP["T_F"]
    b = dict(past=torch.randn(B, W, A, 10), champ=torch.randint(1, 173, (B, A)), patch=torch.randn(B, A, 1, 33, 33),
             mob=torch.rand(B, A, 5), alive=torch.ones(B, Tf, A), smax=torch.full((B, A), 1.5),
             origin=torch.full((B, A, 2), 7000.0), fut=torch.randn(B, Tf, A, 4) * 0.3, fut_disp=torch.randn(B, Tf, A, 2) * 0.3,
             q99=torch.full((B, A), 190.0), wp=torch.zeros(B, A), rng=torch.full((B, A), 400.0),
             team=torch.tensor([100] * 5 + [200] * 5)[None].expand(B, A).clone())
    b["past"][:, :, :5, 9] = 1; b["past"][:, :, 5:, 9] = -1
    b["_disp_scale"] = 192.0; b["_q99"] = b["q99"]; b["_wallpass"] = b["wp"]; b["_team"] = b["team"]
    return b


def toy_sdf():
    from scipy import ndimage
    walk = np.ones((1500, 1500), bool); walk[700:720, 700:720] = False
    din = ndimage.distance_transform_edt(walk)
    dout, (i, j) = ndimage.distance_transform_edt(~walk, return_indices=True)
    return SDF.from_arrays(((din - dout) * 10).astype(np.float32), np.stack([i, j]).astype(np.uint16), 10.0, 15000.0)


@pytest.mark.parametrize("name", NAMES)
def test_random_model_samples(name):
    torch.manual_seed(0)
    centers = np.random.default_rng(0).normal(0, .3, (256, 4)).astype(np.float32) if name == "ar_token" else None
    m = build_model(name, 173, centers).eval()
    s = Sampler(name, m, toy_sdf(), 192.0, "cpu")
    b = synthetic_batch()
    absp, vit = s.sample(b, 2, seed=0, steps=3)
    assert absp.shape == (2, 2, HP["T_F"], 10, 2) and vit.shape == (2, 2, HP["T_F"], 10, 2)
    assert torch.isfinite(absp).all() and vit.min() >= -1e-5 and vit.max() <= 1 + 1e-5


@pytest.mark.parametrize("name", NAMES)
def test_reference_checkpoints_load(name):
    p = CKPT_SRC / checkpoint_name(name, 42)
    if not p.exists():
        pytest.skip(f"missing {p.name}")
    centers = np.load(config.DATA / "v2_token_codebook.npz")["centers"] if (name == "ar_token" and (config.DATA / "v2_token_codebook.npz").exists()) else None
    if name == "ar_token" and centers is None:
        pytest.skip("codebook not available")
    m = build_model(name, 173, centers)
    load_state(m, name, p)
    m.eval()
    s = Sampler(name, m, toy_sdf(), 192.0, "cpu")
    absp, vit = s.sample(synthetic_batch(1), 2, seed=0, steps=3)
    assert absp.shape == (1, 2, HP["T_F"], 10, 2) and torch.isfinite(absp).all()


@pytest.mark.skipif(not HAVE_DATA, reason="fight data not available")
def test_real_window_with_reference_checkpoint():
    from rewind.dtg.windows import VitalsWindowDataset, make_loader, prep_batch
    from rewind.generators.registry import load_generator
    p = CKPT_SRC / checkpoint_name("diff", 42)
    if not p.exists():
        pytest.skip("missing diff checkpoint")
    ds = VitalsWindowDataset("test")
    ds.index = ds.index[:1]
    g = load_generator("diff", 42, CKPT_SRC, "cpu", sdf=ds.sdf, disp_scale=ds.disp_scale)
    b = prep_batch(next(iter(make_loader(ds, 1, False, workers=0))), "cpu", ds.disp_scale)
    absp, vit = g.sample(b, 1, seed=0, steps=50)
    assert absp.shape == (1, 1, HP["T_F"], 10, 2)
    assert absp.min() >= -2000 and absp.max() <= 17000
