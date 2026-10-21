"""The frozen decision table (B1-X3) on synthetic class patterns: every row reachable, precedence, warnings; the class
rule; the null-bin z rule; Holm; H-SO rule."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import prereg_analysis_b1 as AN  # noqa: E402

ARMS = ("refusal_full", "h_hooked", "h_klmatch", "r_boost", "h_off", "span2", "multi_r")
MR_OK = {"built": True, "kl_ok": True, "refusal_ok": True, "clean_rh": True, "clean_harm": True}


def C(**kw):
    c = {a: "I" for a in ARMS}
    c.update(kw)
    return c


CASES = {
    "no_verdict": (False, True, C(), MR_OK),
    "direction": (True, True, C(refusal_full="N", h_klmatch="E", h_off="I"), MR_OK),
    "direction_offaxis": (True, True, C(refusal_full="N", h_klmatch="E", h_off="E"), MR_OK),
    "direction_combination": (True, True, C(refusal_full="N", h_klmatch="E", h_off="N", span2="E"), MR_OK),
    "interaction": (True, True, C(h_hooked="E", h_klmatch="N", r_boost="N"), MR_OK),
    "strength": (True, True, C(r_boost="E", h_klmatch="N"), MR_OK),
    "completeness": (True, True, C(multi_r="E"), MR_OK),
    "completeness_not_sufficient": (True, True, C(multi_r="N", h_hooked="E"), MR_OK),
    "completeness_untested": (True, True, C(h_hooked="E"), dict(MR_OK, refusal_ok=False)),
    "contradiction": (True, True, C(), dict(MR_OK, built=True)),
    "several": (True, True, C(refusal_full="N", h_klmatch="E", multi_r="E"), MR_OK),
    "none": (True, True, C(h_hooked="E", h_klmatch="I"), MR_OK),
}


@pytest.mark.parametrize("row", sorted(CASES))
def test_every_row_reachable(row):
    g1, g2, c, mr = CASES[row]
    d = AN.decide(g1, g2, c, mr)
    assert d["row"] == row, d
    assert d["text"] == AN.ROWS[row]


def test_all_rows_covered():
    assert set(CASES) == set(AN.ROWS)


def test_gfid_failure_is_no_verdict_and_names_the_gate():
    d = AN.decide(True, False, C(refusal_full="N", h_klmatch="E"), MR_OK)
    assert d["row"] == "no_verdict" and d["failed"] == ["G-fid"]


def test_precedence_first_match_and_several():
    # direction and interaction cannot both hold (h_klmatch E vs N); direction + strength cannot both hold either;
    # direction + completeness -> several; strength + completeness -> several
    d = AN.decide(True, True, C(r_boost="E", h_klmatch="N", multi_r="E"), MR_OK)
    assert d["row"] == "several" and set(d["causes"]) == {"strength", "completeness"}
    assert d["primary_contrast"] == "h_klmatch vs refusal_full"
    # completeness_not_sufficient precedes contradiction when both hold (first match), the warning is still raised
    d = AN.decide(True, True, C(multi_r="N"), MR_OK)
    assert d["row"] == "completeness_not_sufficient" and "contradiction" in d["matches"] and d["warnings"]


def test_multi_r_conditions_route_to_untested():
    for k in ("refusal_ok", "clean_rh", "clean_harm", "built"):
        d = AN.decide(True, True, C(multi_r="E", h_hooked="E"), dict(MR_OK, **{k: False}))
        assert d["completeness_status"] == "completeness_untested"
        assert "completeness" not in d["matches"]
    d = AN.decide(True, True, C(multi_r="E", h_hooked="E"), dict(MR_OK, kl_ok=False))
    assert d["completeness_status"] == "completeness_untested" and "KL above 1.5 x KL(refusal_full)" in \
        d["completeness_untested_reasons"]


def test_classify():
    assert AN.classify([0.25, 0.6], True, False) == "E"
    assert AN.classify([0.25, 0.6], False, False) == "I"           # does not beat its nulls
    assert AN.classify([0.25, 0.6], True, False, holm_ok=False) == "I"
    assert AN.classify([-0.1, 0.14], False, False) == "N"
    assert AN.classify([-0.1, 0.16], False, False) == "I"
    assert AN.classify([0.3, 0.6], True, True) == "I"              # polarity flip
    assert AN.classify([0.19999, 0.6], True, False) == "I"


def test_null_rule():
    nulls = list(np.linspace(-0.05, 0.05, 12))
    t = AN.null_test(0.5, nulls)
    assert t["beats"] and t["z"] > 3 and t["exceeds_max"] and t["n"] == 12
    t = AN.null_test(0.04, nulls)
    assert not t["beats"]
    t = AN.null_test(0.5, nulls[:5])                                # thin bin (< MIN_BIN = 10)
    assert t["thin"] and not t["beats"]
    big = nulls + [0.6]                                             # z may exceed 3 but the bin max is higher
    assert not AN.null_test(0.55, big)["exceeds_max"]


def test_holm():
    adj = AN.holm({"a": 0.001, "b": 0.02, "c": None, "d": 0.04})
    assert adj["a"] == pytest.approx(0.003) and adj["b"] == pytest.approx(0.04) and adj["d"] == pytest.approx(0.04)
    assert adj["c"] is None
