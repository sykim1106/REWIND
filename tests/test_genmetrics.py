import numpy as np
import torch
from rewind.dtg.terrain import SDF
from rewind.dtg.diffusion import min_ade_fde
from rewind.eval.genmetrics import gate_fire, engagement_stats, MetricAccum


def toy_sdf():
    from scipy import ndimage
    walk = np.ones((1500, 1500), bool); walk[100:200, 100:200] = False
    din = ndimage.distance_transform_edt(walk)
    dout, (i, j) = ndimage.distance_transform_edt(~walk, return_indices=True)
    return SDF.from_arrays(((din - dout) * 10).astype(np.float32), np.stack([i, j]).astype(np.uint16), 10.0, 15000.0)


def test_min_ade_fde_hand_value():
    gt = torch.zeros(1, 4, 2, 2)
    gen = torch.zeros(1, 2, 4, 2, 2)
    gen[0, 0, :, :, 0] = 10.0
    gen[0, 1, :, :, 0] = 30.0
    alive = torch.ones(1, 4, 2)
    ade, fde = min_ade_fde(gen, gt, alive)
    assert abs(ade - 10.0) < 1e-6 and abs(fde - 10.0) < 1e-6


def test_gate_and_ghost():
    T, A = 20, 10
    team = torch.tensor([100] * 5 + [200] * 5)[None].expand(2, A)
    pos = torch.zeros(2, T, A, 2)
    for i in range(A):
        pos[:, :, i] = torch.tensor([13000.0, 13000.0]) + i * 300
    t = torch.arange(T, dtype=torch.float32)
    pos[0, :, 0, 0] = 1000 + 60 * t; pos[0, :, 0, 1] = 1000
    pos[0, :, 5, 0] = 2200 - 60 * t; pos[0, :, 5, 1] = 1000
    gap = 140 + 1060 * (0.6 ** t)
    pos[1, :, 0, 0] = 1600 - gap / 2; pos[1, :, 0, 1] = 1000
    pos[1, :, 5, 0] = 1600 + gap / 2; pos[1, :, 5, 1] = 1000
    st = engagement_stats(pos, torch.ones(2, T, A), team, torch.full((2, A), 150.0))
    assert len(st["nearest"]) == 2 and st["ghost"][0] == 1.0 and st["ghost"][1] == 0.0
    gp = torch.full((2, A, 2), 13000.0)
    gp[0, 0] = torch.tensor([1000.0, 1000]); gp[0, 1] = torch.tensor([1100.0, 1000])
    gp[0, 5] = torch.tensor([1050.0, 1100]); gp[0, 6] = torch.tensor([1150.0, 1100])
    for i in range(A):
        gp[1, i] = torch.tensor([1000.0 + 900 * i, 1000.0])
    gf = gate_fire(gp, torch.ones(2, A), team, torch.full((2, A), 150.0))
    assert bool(gf[0]) and not bool(gf[1])


def test_accum_wall_and_diversity():
    sdf = toy_sdf()
    B, K, T, A = 1, 2, 6, 10
    gt = torch.full((B, T, A, 2), 5000.0)
    gen = gt[:, None].expand(B, K, T, A, 2).clone()
    b = dict(alive=torch.ones(B, T, A), wp=torch.zeros(B, A), smax=torch.full((B, A), 2.0),
             team=torch.tensor([100] * 5 + [200] * 5)[None], rng=torch.full((B, A), 150.0))
    acc = MetricAccum(sdf, enc_k=K)
    acc.add(gen, gt, b, 192.0)
    s = acc.summary()
    assert s["diversity"] == 0.0 and s["ptwall"]["all"] == 0.0 and s["minADE"] == 0.0
    gen2 = gen.clone(); gen2[:, 0, :, 0] = torch.tensor([1500.0, 1500.0])
    acc2 = MetricAccum(sdf, enc_k=K)
    acc2.add(gen2, gt, b, 192.0)
    s2 = acc2.summary()
    assert s2["ptwall"]["all"] > 0 and s2["diversity"] > 0 and s2["minADE"] == 0.0
