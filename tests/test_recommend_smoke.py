import json
import numpy as np
from rewind.recommend import run, scoring
from tests import synth


class StubSampler:
    name = "stub"
    guided = False

    def sample(self, batch, K, seed):
        rng = np.random.default_rng(seed)
        fut = batch["fut_pos"]
        abs_pos = fut[None] + rng.normal(0, 60.0, size=(K,) + fut.shape)
        vit = rng.uniform(0.0, 1.0, size=(K, fut.shape[0], fut.shape[1], 2))
        return abs_pos.astype(np.float32), vit.astype(np.float32)


def stub_batch(seg, rec, device):
    sl = run.window_slices(seg, rec)
    return dict(fut_pos=sl["fut_pos"], rng=np.full((1, 10), 550.0, np.float32))


def stub_probs(model, X28, team, chunk=512):
    hp = X28[:, -1, :, scoring.IDX_HP]
    return 1.0 / (1.0 + np.exp(-(2.0 - 6.0 * hp)))


def test_recommend_smoke(tmp_path):
    synth.write_release(tmp_path / "data", n_fights=2)
    out = tmp_path / "res"
    r = run.recommend("stub", 42, fights="all", S=16, chunk=8, out=out, device="cpu", sampler=StubSampler(), tfgn=object(),
                      probs_fn=stub_probs, batch_fn=stub_batch, data_dir=tmp_path / "data", presets=["aggressive", "neutral", "defensive"],
                      log_every=0)
    assert r["n_done"] == 4 and r["n_skipped"] == 0
    rows = [json.loads(l) for l in open(out / "stub_s42" / "shard0.jsonl")]
    assert len(rows) == 4 and {x["kind"] for x in rows} == {"aligned", "recovered"}
    for x in rows:
        assert set(run.ROW_KEYS[:12]) <= set(x) and x["gen_frames"] == 68 and 0 <= x["best_k"] < 16
        assert abs((x["dRo"] - x["dRa"]) - x["U"]) <= 0.5 * max(x["dRa"], 0) ** 2 + 1e-9
        assert set(x["presets"]) == {"aggressive", "neutral", "defensive"}
    r2 = run.recommend("stub", 42, fights="all", S=16, chunk=8, out=out, device="cpu", sampler=StubSampler(), tfgn=object(),
                       probs_fn=stub_probs, batch_fn=stub_batch, data_dir=tmp_path / "data", log_every=0)
    assert r2["n_done"] == 0 and len(run.load_rows(out / "stub_s42")) == 4
    s = run.summarize(out / "stub_s42", B=50)
    assert s["all"]["n"] == 4 and s["aligned"]["n"] == 2 and s["recovered"]["n"] == 2
    assert len(s["all"]["dRa_ci"]) == 2 and (out / "stub_s42" / "summary.json").exists()


def test_score_joint_identity_candidate(tmp_path):
    synth.write_release(tmp_path / "data", n_fights=1)
    from rewind import io
    from rewind.recommend import align
    rec = align.load_case_index("aligned", tmp_path / "data")[0]
    d = io.load_fight(tmp_path / "data" / "tensors_tau14c" / "test" / rec["fight"])
    seg = io.load_segment(align.segment_path(rec, tmp_path / "data"))
    T_F = 75
    abs_pos = seg["pos"][rec["g_loc"]:rec["g_loc"] + T_F][None].astype(np.float32)
    vit = seg["feat"][rec["g_loc"]:rec["g_loc"] + T_F, :, 0:2][None].astype(np.float32)
    X, Xc, ts = scoring.counterfactual_windows(rec, abs_pos, d, seg, vit=vit, nores=set())
    assert len(ts) == 40 - (rec["g_loc"] - rec["t0_loc"]) if rec["g_loc"] > rec["t0_loc"] else len(ts) == 40
    np.testing.assert_allclose(Xc[0, :, :, 0:4], X[:, :, 0:4], atol=1e-5)
    assert np.all(Xc[0, ts, :, scoring.IDX_NE] <= 1.0) and np.all(Xc[0, ts, :, scoring.IDX_DE] <= 1.0)
    p_base, p_cand, ar, orr = scoring.score_joint(object(), rec, 100, abs_pos, d, seg, vit=vit, nores=set(), probs_fn=stub_probs)
    np.testing.assert_allclose(p_cand[0], p_base, atol=1e-6)
    assert ar.tolist() == [0, 1, 2] and orr.tolist() == [3, 4, 5]
