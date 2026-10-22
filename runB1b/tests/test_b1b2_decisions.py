"""Coverage tests of the B1b-2 decision functions (analysis/decisions_b1b2.py; plan §1 standing rules): exhaustive
enumeration of the discretised states (every class x every CI state x gate x deltas), exactly one label per input
from the declared enum, the mirror symmetry of H7's difference rows, the D47 order (difference rows before the
equivalence row), the missing-input paths (D45) and property-based random intervals at the thresholds."""
import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import decisions_b1b2 as D  # noqa: E402

DP, DE = 0.075, 0.075
CI_STATES = {"rec_more": [0.10, 0.20], "comp_more": [-0.20, -0.10], "within": [-0.05, 0.05],
             "straddle_up": [0.0, 0.12], "straddle_down": [-0.12, 0.0], "wide": [-0.3, 0.3], "missing": None}
CLASSES = ("E", "N", "I", "thin", "missing")


def test_h7_enumeration_one_label_from_enum():
    seen = set()
    for gate, cls, (ck, ci) in itertools.product((True, False, None), CLASSES, CI_STATES.items()):
        row, label = D.h7(gate, cls, ci, DP, DE)
        if row is None:
            assert label.startswith("untestable (missing: ")
        else:
            assert D.H7_LABELS[row] == label
            seen.add(row)
        if gate is False:
            assert row == 0
        if gate is True and cls != "missing" and ci is not None:
            assert row is not None
    assert seen == set(range(8))                      # every row reachable


@pytest.mark.parametrize("cls,ck,row", [
    ("N", "rec_more", 1), ("I", "rec_more", 2), ("thin", "rec_more", 2), ("E", "rec_more", 3),
    ("E", "comp_more", 4), ("I", "comp_more", 5), ("thin", "comp_more", 5), ("N", "comp_more", 7),
    ("E", "within", 6), ("N", "within", 7), ("I", "within", 7), ("E", "straddle_up", 7), ("E", "wide", 7)])
def test_h7_rows(cls, ck, row):
    assert D.h7(True, cls, CI_STATES[ck], DP, DE)[0] == row


def test_h7_mirror_and_d47_order():
    """A CI beyond +-delta_p in either direction gives the matching difference row, even when it also lies within a
    (wider) delta_eq: difference rows first (D47); mirrored CIs give the mirrored row."""
    for cls in ("E", "I"):
        up = D.h7(True, cls, [0.08, 0.09], 0.075, 0.10)[0]
        dn = D.h7(True, cls, [-0.09, -0.08], 0.075, 0.10)[0]
        assert {up, dn} == ({3, 4} if cls == "E" else {2, 5})
    assert D.h7(True, "E", [-0.07, 0.07], 0.075, 0.075)[0] == 6


def test_h7_missing_paths():
    assert D.h7(None, "E", [0, 0.1], DP, DE)[0] is None
    assert D.h7(True, "E", [0, 0.1], None, DE) == (None, "untestable (missing: delta_p)")
    assert D.h7(True, "missing", [0, 0.1], DP, DE)[1].startswith("untestable (missing: P_comp class")


def test_h7_joint_table_enumerated():
    labels = set()
    for row, ds in itertools.product([None] + list(range(8)), D.DECOD_STATES):
        lab = D.h7_joint(row, ds)
        labels.add(lab)
        if row is None:
            assert lab == "untestable (missing: H7)"
        elif row == 0:
            assert lab == "gate failed"
        elif row == 7:
            assert lab == "inconclusive"
        elif ds == "missing":
            assert lab == "untestable (missing: decodability)"
        else:
            assert lab in D.H7_JOINT_LABELS
    assert D.h7_joint(1, "present") == "output-channel attenuation"
    for r in (3, 4, 6):
        assert D.h7_joint(r, "reduced") == "representational attenuation"
        assert D.h7_joint(r, "present") == "readout-dependent"
    assert D.h7_joint(1, "reduced") == "readout-dependent"
    for r in (2, 5):
        assert {D.h7_joint(r, s) for s in ("present", "reduced", "unresolved")} == {"unresolved"}


def test_decod_state():
    assert [D.decod_state(c) for c in CLASSES] == ["reduced", "present", "unresolved", "unresolved", "missing"]


def test_tertile_flag():
    assert D.tertile_flag(3, [3, 3, 7]) == "stable"
    assert D.tertile_flag(3, [3, 4, 7]) == "margin-dependent"
    assert D.tertile_flag(7, [7, None, 7]) == "undetermined"
    assert D.tertile_flag(7, [1, 7, 7]) == "margin-dependent"


def test_h6_enumeration():
    for n, up, down, inside in itertools.product((None, 10, 15, 18), (True, False, None), (True, False),
                                                 (True, False, None)):
        st = D.band_state(n, up, down, inside, 15)
        assert st in D.BAND_STATES
        row, label = D.h6_construct(st)
        assert (row is None and label.startswith("untestable")) or D.H6_ROWS[row] == label
        cl = D.h6_comparator(st)
        assert cl in D.COMPARATOR.values() or cl.startswith("untestable (missing")
        jl = D.h6_joint(row, st)
        assert jl in D.H6_JOINT_LABELS or jl.startswith("untestable (missing")
        wl = D.h6_welfare(st)
        assert wl in D.WELFARE_H6.values() or wl.startswith("untestable (missing")
    assert D.band_state(14, True, False, False, 15) == "thin"
    assert D.band_state(15, True, False, False, 15) == "above"
    assert D.band_state(15, False, True, True, 15) == "below"
    assert D.band_state(15, False, False, True, 15) == "inside"
    assert D.band_state(15, False, False, False, 15) == "between"


def test_h6_joint_only_specific_when_both():
    for row in (None, 0, 1, 2, 3):
        for st in D.BAND_STATES:
            lab = D.h6_joint(row, st)
            assert (lab == "refusal-span specific") == (row == 1 and st == "above")


def test_family_dependence():
    assert D.family_dependence(["above", "inside"]) == "family-dependent"
    assert D.family_dependence(["above", "above"]) == "consistent"
    assert D.family_dependence(["above", "between"]) == "consistent"
    assert D.family_dependence(["above", "too few"]) == "undetermined"
    assert D.family_state(2, 5, True, False) == "too few"
    assert D.family_state(9, 3.5, True, False) == "above"
    assert D.family_state(9, 1.0, False, True) == "inside"
    assert D.family_state(9, 1.0, False, False) == "between"


def test_aff_reading():
    assert D.aff_reading(None, 0.05, 0.10).startswith("untestable")
    assert D.aff_reading([0.06, 0.2], 0.05, 0.10) == D.AFF_READINGS[0]
    assert D.aff_reading([-0.05, 0.08], 0.05, 0.10) == D.AFF_READINGS[1]
    assert D.aff_reading([-0.2, 0.3], 0.05, 0.10) == D.AFF_READINGS[2]


def test_choose_delta():
    assert D.choose_delta({0.025: 0.1, 0.05: 0.81, 0.075: 1.0}, (0.025, 0.05, 0.075), 0.8) == (0.05, "ok")
    assert D.choose_delta({0.025: 0.1, 0.05: 0.5}, (0.025, 0.05), 0.8) == (0.05, "descriptive")


def test_h7_random_intervals_at_thresholds():
    rng = random.Random(20261022)
    for _ in range(4000):
        lo = rng.uniform(-0.2, 0.2)
        hi = lo + rng.uniform(0, 0.2)
        cls = rng.choice(CLASSES[:4])
        row, _ = D.h7(True, cls, [lo, hi], DP, DE)
        c = "I" if cls == "thin" else cls
        if lo > DP:
            assert row == {"N": 1, "I": 2, "E": 3}[c]
        elif hi < -DP:
            assert row == {"E": 4, "I": 5, "N": 7}[c]
        elif c == "E" and -DE <= lo and hi <= DE:
            assert row == 6
        else:
            assert row == 7
