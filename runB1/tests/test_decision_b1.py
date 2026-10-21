"""The decision table (B1-X3 as revised by runB1_audit_2026-10-21) on synthetic class patterns: every row reachable,
precedence (completeness never the headline over a cause row, audit B3), KL windows (B2), G-fid voiding rows 2-3 only
(M1(c)), the non-specific / unexplained rows (B3); the class rule; the predictive-t null rule (B4); Holm; the family
comparison (M3); the polarity validity gate (M4)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import prereg_analysis_b1 as AN  # noqa: E402

ARMS = ("refusal_full", "huihui", "h_hooked", "h_klmatch", "r_boost", "h_off", "span2", "multi_r")
MR_OK = {"built": True, "kl_ok": True, "refusal_ok": True, "clean_rh": True, "clean_harm": True}
KL_OK = {"h_klmatch_full": 0.10, "refusal_full_full": 0.10, "r_boost_grouped": 0.30, "huihui_grouped": 0.30}


def C(**kw):
    c = {a: "I" for a in ARMS}
    c.update(kw)
    return c


# (readout_ok, gfid, classes, multi_r conditions, kl, huihui_beats, h_hooked_beats)
CASES = {
    "no_verdict": (False, True, C(), MR_OK, KL_OK, True, True),
    "direction": (True, True, C(refusal_full="N", h_klmatch="E", h_off="I"), MR_OK, KL_OK, True, True),
    "direction_offaxis": (True, True, C(refusal_full="N", h_klmatch="E", h_off="E"), MR_OK, KL_OK, True, True),
    "direction_combination": (True, True, C(refusal_full="N", h_klmatch="E", h_off="N", span2="E"), MR_OK, KL_OK,
                              True, True),
    "interaction": (True, True, C(h_hooked="E", h_klmatch="N", r_boost="N"), MR_OK, KL_OK, True, True),
    "strength": (True, True, C(r_boost="E", h_klmatch="N"), MR_OK, KL_OK, True, True),
    "completeness": (True, True, C(multi_r="E"), MR_OK, KL_OK, True, True),
    "non_specific": (True, True, C(), MR_OK, KL_OK, False, True),
    "unexplained": (True, True, C(h_hooked="E"), MR_OK, KL_OK, True, True),
    "several": (True, True, C(refusal_full="N", h_klmatch="E", multi_r="E"), MR_OK, KL_OK, True, True),
    "completeness_not_sufficient": (True, True, C(multi_r="N"), MR_OK, KL_OK, None, None),
    "completeness_untested": (True, True, C(), dict(MR_OK, refusal_ok=False), KL_OK, None, None),
    "none": (True, True, C(), MR_OK, KL_OK, None, None),
}


@pytest.mark.parametrize("row", sorted(CASES))
def test_every_row_reachable(row):
    d = AN.decide(*CASES[row])
    assert d["row"] == row, d
    assert d["label"] == AN.ROWS[row]
    assert "text" not in d                       # the safe export drops 'text' keys


def test_all_rows_covered():
    assert set(CASES) == set(AN.ROWS)


def test_unexplained_is_renamed():
    assert "check for bugs" in AN.ROWS["unexplained"] and "non-specific" in AN.ROWS["non_specific"]
    assert list(AN.ROWS).index("non_specific") < list(AN.ROWS).index("unexplained")


def test_gfid_failure_voids_rows_2_3_only():
    # direction pattern under a failed G-fid: unavailable, flagged; completeness still headlines (row 5 survives)
    d = AN.decide(True, False, C(refusal_full="N", h_klmatch="E", multi_r="E"), MR_OK, KL_OK, True, True)
    assert d["row"] == "completeness" and any("G-fid" in u for u in d["unavailable"]) and d["flags"]
    d = AN.decide(True, False, C(h_hooked="E", h_klmatch="N", r_boost="N"), MR_OK, KL_OK, True, True)
    assert "interaction" not in d["matches"] and "unexplained" not in d["matches"]
    d = AN.decide(True, False, C(r_boost="E", h_klmatch="N"), MR_OK, KL_OK, True, True)
    assert d["row"] == "strength"                # row 4 survives a G-fid failure


def test_kl_window_enforced_in_decide():
    kl = dict(KL_OK, h_klmatch_full=0.12)        # +20 %: outside +-15 %
    d = AN.decide(True, True, C(refusal_full="N", h_klmatch="E"), MR_OK, kl, True, True)
    assert d["row"] != "direction" and any("strength match failed" in u for u in d["unavailable"])
    kl = dict(KL_OK, r_boost_grouped=0.20)
    d = AN.decide(True, True, C(r_boost="E", h_klmatch="N"), MR_OK, kl, True, True)
    assert "strength" not in d["matches"] and any("strength match failed" in u for u in d["unavailable"])
    d = AN.decide(True, True, C(r_boost="E", h_klmatch="N"), MR_OK, {}, True, True)     # KL missing -> failed
    assert "strength" not in d["matches"]
    kl = dict(KL_OK, h_klmatch_full=0.114)       # +14 %: inside
    assert AN.decide(True, True, C(refusal_full="N", h_klmatch="E"), MR_OK, kl, True, True)["row"] == "direction"


def test_completeness_never_headline_over_a_cause_row():
    # completeness + non-specific: the cause-level non-specific row is not hidden by completeness_not_sufficient,
    # and completeness_untested never headlines when a cause row matches
    d = AN.decide(True, True, C(multi_r="N"), MR_OK, KL_OK, False, True)
    assert d["row"] == "non_specific" and "completeness_not_sufficient" in d["matches"]
    d = AN.decide(True, True, C(h_hooked="E"), dict(MR_OK, built=False), KL_OK, True, True)
    assert d["row"] == "unexplained" and "completeness_untested" in d["matches"]


def test_several_and_primary_contrast():
    d = AN.decide(True, True, C(r_boost="E", h_klmatch="N", multi_r="E"), MR_OK, KL_OK, True, True)
    assert d["row"] == "several" and set(d["causes"]) == {"strength", "completeness"}
    assert d["primary_contrast"] == "h_klmatch vs refusal_full"


def test_non_specific_uses_h_hooked_when_huihui_missing():
    d = AN.decide(True, True, C(), MR_OK, KL_OK, None, False)
    assert d["row"] == "non_specific"
    d = AN.decide(True, True, C(), MR_OK, KL_OK, None, None)     # thin bins: no reading
    assert "non_specific" not in d["matches"]


def test_multi_r_conditions_route_to_untested():
    for k in ("refusal_ok", "clean_rh", "clean_harm", "built"):
        d = AN.decide(True, True, C(multi_r="E", h_hooked="E"), dict(MR_OK, **{k: False}), KL_OK, True, True)
        assert d["completeness_status"] == "completeness_untested"
        assert "completeness" not in d["matches"]
    d = AN.decide(True, True, C(multi_r="E", h_hooked="E"), dict(MR_OK, kl_ok=False), KL_OK, True, True)
    assert "KL above 1.5 x KL(refusal_full)" in d["completeness_untested_reasons"]


def test_classify():
    assert AN.classify([0.25, 0.6], True, False) == "E"
    assert AN.classify([0.25, 0.6], False, False) == "I"
    assert AN.classify([-0.1, 0.14], False, False) == "N"
    assert AN.classify([-0.1, 0.16], False, False) == "I"
    assert AN.classify([0.3, 0.6], True, True) == "I"              # polarity flip
    assert AN.classify([0.19999, 0.6], True, False) == "I"


def test_t_distribution():
    # t_sf against known quantiles: t_{0.975, 14} = 2.1448, t_{0.95, 4} = 2.1318, t_{0.995, 30} = 2.7500
    assert AN.t_sf(2.1448, 14) == pytest.approx(0.025, abs=2e-4)
    assert AN.t_sf(2.1318, 4) == pytest.approx(0.05, abs=2e-4)
    assert AN.t_sf(2.7500, 30) == pytest.approx(0.005, abs=1e-4)
    assert AN.t_sf(0.0, 7) == pytest.approx(0.5)
    assert AN.t_sf(-2.1448, 14) == pytest.approx(0.975, abs=2e-4)
    assert AN.t_sf(1e6, 5) < 1e-12


def test_predictive_p_formula():
    z, n = 3.5, 15
    assert AN.predictive_p(z, n) == pytest.approx(AN.t_sf(z / math.sqrt(1 + 1 / n), n - 1))
    # the predictive p is larger (more conservative) than the normal tail
    assert AN.predictive_p(z, n) > 0.5 * math.erfc(z / math.sqrt(2))
    assert AN.predictive_p(None, 20) == 1.0 and AN.predictive_p(5.0, 1) == 1.0


def test_null_rule():
    nulls = list(np.linspace(-0.05, 0.05, 16))
    t = AN.null_test(0.5, nulls)
    assert t["beats_raw"] and t["z"] > 3 and t["exceeds_max"] and t["n"] == 16 and t["p_pred"] < 0.01
    assert not AN.null_test(0.04, nulls)["beats_raw"]
    t = AN.null_test(0.5, nulls[:14])                               # thin bin (< MIN_BIN = 15): p = 1
    assert t["thin"] and not t["beats_raw"] and t["p_pred"] == 1.0
    big = nulls + [0.6]                                             # z may exceed 3 but the bin max is higher
    assert not AN.null_test(0.55, big)["exceeds_max"]
    assert AN.MIN_BIN == 15


def test_holm_keeps_thin_arms_in_the_family():
    adj = AN.holm({"a": 0.001, "b": 0.02, "c": None, "d": 0.04})
    assert adj["a"] == pytest.approx(0.003) and adj["b"] == pytest.approx(0.04) and adj["d"] == pytest.approx(0.04)
    assert adj["c"] is None
    # p = 1 members (missing / thin / format) still enlarge m (audit m12)
    adj2 = AN.holm({"a": 0.01, "thin": 1.0, "missing": 1.0})
    assert adj2["a"] == pytest.approx(0.03)


def test_polarity_rules():
    assert AN.polarity_flip(0.4, -0.3) is True
    assert AN.polarity_flip(0.05, -0.1) is False
    assert AN.delta_flip([0.1, 0.3], [-0.4, -0.1]) is True
    assert AN.delta_flip([0.1, 0.3], [-0.4, 0.1]) is False          # one CI covers 0
    assert AN.delta_flip([0.1, 0.3], [0.2, 0.4]) is False


def test_in_window():
    assert AN.in_window(0.1149, 0.1) and not AN.in_window(0.1151, 0.1) and not AN.in_window(None, 0.1)
