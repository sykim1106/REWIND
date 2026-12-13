import re
import pytest
from rewind import config, io

pytestmark = pytest.mark.skipif(not (config.DATA / "tensors_tau14c" / "test").exists(), reason="fight data not present")


def test_split_sizes():
    assert {s: len(io.list_fights(s)) for s in config.SPLITS} == {"train": 14101, "val": 1755, "test": 1871}


def test_split_is_match_level():
    seen = {}
    for s in config.SPLITS:
        for p in io.list_fights(s):
            m = p.name.split("_e")[0]
            assert seen.setdefault(m, s) == s


def test_identifiers_are_anonymous():
    pat = re.compile(r"^M\d{4}_e\d{3}\.npz$")
    for s in config.SPLITS:
        for p in io.list_fights(s)[:50]:
            assert pat.match(p.name)
            f = io.load_fight(p)
            assert str(f["fight_id"]) == p.name[:-4] and str(f["match_id"]) == p.name.split("_e")[0]


def test_windows_and_alignment_counts():
    from rewind.dtg import windows as W
    from rewind.recommend import align
    idx = W.load_windows_index("test")
    assert sum(int(r[3]) for r in idx) == 8628
    fl = align.fight_list()
    assert len(fl) == 1871 and {r["fight"] for _, r in fl} == {p.name for p in io.list_fights("test")}
