import numpy as np
import pytest
from rewind.recommend import align
from tests import synth


def test_align_accepts_matching_fight():
    seg = synth.make_segment(F=200)
    parts = [0, 1, 2, 5, 6, 7]
    d = synth.make_fight(seg, parts, a_loc=100, T_pre=40, mid="M0001", name="M0001_e000.npz")
    rec, err = align.align_fight(d, seg, "M0001_e000.npz", W=32, T_F=75)
    assert err is None
    assert rec["a_loc"] == 100 and rec["g_loc"] == 32 and rec["t0_loc"] == 60 and rec["amap"] == parts
    assert not rec["short_future"]
    rec = align.describe(rec, d)
    assert rec["n_parts"] == 6 and rec["n_blue"] == 3 and rec["n_red"] == 3 and rec["n_deaths"] == 1


def test_align_rejections():
    seg = synth.make_segment(F=200)
    parts = [0, 1, 2, 5, 6, 7]
    d = synth.make_fight(seg, parts, a_loc=100, T_pre=40, mid="M0001", name="x.npz")
    bad = dict(d, champ=np.array(["Zed"] + list(d["champ"][1:]), dtype="<U12"))
    assert align.align_fight(bad, seg, "x.npz")[1] == "champ_map_fail"
    shifted = synth.make_fight(seg, parts, a_loc=100, T_pre=40, mid="M0001", name="x.npz", shift=5.0)
    assert align.align_fight(shifted, seg, "x.npz")[1] == "position_match_fail"
    early = synth.make_fight(seg, parts, a_loc=50, T_pre=40, mid="M0001", name="x.npz")
    assert align.align_fight(early, seg, "x.npz")[1] == "window_out_of_segment"
    late = synth.make_fight(seg, parts, a_loc=195, T_pre=40, mid="M0001", name="x.npz")
    rec, err = align.align_fight(late, seg, "x.npz")
    assert err is None and rec["short_future"]


def test_build_and_filter_index(tmp_path):
    recs, recs_r = synth.write_release(tmp_path, n_fights=2)
    ci = align.build_case_index(tmp_path / "tensors_tau14c" / "test", tmp_path / "segments")
    assert len(ci["aligned"]) == 2 and ci["skip_reasons"].get("position_match_fail") == 4
    recs_loaded = align.load_case_index("aligned", tmp_path)
    assert [r["kind"] for r in recs_loaded] == ["aligned", "aligned"]
    recs_loaded[0]["n_blue"] = 1
    assert len(align.filtered_index(recs_loaded, data_dir=tmp_path)) == 1
    short = dict(recs_loaded[1], short_future=True)
    assert align.filtered_index([short], data_dir=tmp_path) == []
    fl = align.fight_list(tmp_path)
    assert [i for i, _ in fl] == [0, 1, 100000, 100001, 200000, 200001]
    assert align.segment_path(fl[2][1], tmp_path).parent.name == "segments_recovered"
    assert align.segment_path(fl[4][1], tmp_path).parent.name == "segments_padded"
