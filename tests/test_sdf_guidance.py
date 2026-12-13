import numpy as np
import torch
from scipy import ndimage
from rewind.dtg.terrain import SDF
from rewind.dtg.diffusion import guide_x0, guidance_cost, make_schedule, clip_x0_v2


def toy_sdf():
    walk = np.ones((60, 60), bool); walk[20:40, 20:40] = False
    din = ndimage.distance_transform_edt(walk)
    dout, (i, j) = ndimage.distance_transform_edt(~walk, return_indices=True)
    return SDF.from_arrays(((din - dout) * 10).astype(np.float32), np.stack([i, j]).astype(np.uint16), 10.0, 600.0)


def test_sdf_sign_and_projection():
    s = toy_sdf()
    assert s.at_np([550, 550]) > 0 and s.at_np([300, 300]) < 0
    pr = s.project(np.array([[300.0, 300.0], [550.0, 550.0]]))
    assert s.at_np(pr[0]) >= 0 and np.allclose(pr[1], [550, 550])
    tv = s.at_torch(torch.tensor([[550.0, 550.0], [300.0, 300.0]]))
    assert tv[0] > 0 and tv[1] < 0
    p = s.patch(np.array([[200.0, 200.0]]))
    assert p.shape == (1, 1, 33, 33) and p.min() >= -1 and p.max() <= 1


def test_guidance_reduces_wall_penalty():
    s = toy_sdf()
    B, T, A = 2, 5, 10
    team = torch.tensor([100] * 5 + [200] * 5)[None].expand(B, A)
    batch = dict(origin=torch.full((B, A, 2), 100.0), alive=torch.ones(B, T, A), _disp_scale=50.0,
                 _q99=torch.full((B, A), 40.0), _wallpass=torch.zeros(B, A), _team=team)
    x0 = torch.full((B, T, A, 2), 0.9)
    before = guidance_cost(x0, batch, None, s)
    out = guide_x0(x0, batch, dict(sdf=100.0, spd=100.0, rep=50.0, _lr=1.0, _it=5, _pw=0.5), s, n_iter=5, lr=1.0)
    after = guidance_cost(out, batch, None, s)
    assert torch.isfinite(out).all() and after < before


def test_schedule_and_clip():
    ab = make_schedule()["alpha_bar"]
    assert (np.diff(ab) < 0).all() and 0 < ab[-1] < ab[0] <= 1
    x = torch.randn(1, 3, 10, 4) * 5
    smax = torch.full((1, 1, 10, 1), 1.5)
    c = clip_x0_v2(x, smax)
    assert c[..., :2].abs().max() <= 1.5 and c[..., 2:].abs().max() <= 1.0
