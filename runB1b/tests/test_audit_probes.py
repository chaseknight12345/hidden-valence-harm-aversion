"""The independent code audit's probe tests (AUDIT_B1b_code.md, snapshot 3b3c4b0), ported. The probes that
CONFIRMED a bug are inverted: they now assert the fixed behaviour of the coordinator's rulings (DECISIONS_B1b
D43-D62). The two verification probes (base-margin model vs direct OLS; FC sign convention) are kept as they were.
Pure functions / synthetic numbers only."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "analysis"))
sys.path.insert(0, str(HERE))
import decisions_b1b as D  # noqa: E402


# ---------------------------------------------------------------- S2 / D47: symmetric order at widened margins
def test_h2a_widened_mirror_is_lags():
    m = 0.225                                                  # frozen m_tr
    pos = [[0.16, 0.22]] * 2
    neg = [[-0.22, -0.16]] * 2
    assert D.h2a_scale(pos, "E", [0.5, 1.0], m_tr=m) == "leads"
    assert D.h2a_scale(neg, "E", [0.5, 1.0], m_tr=m) == "lags"                       # was 'tracks (within ...)'
    assert D.h2a_scale(neg, "E", [0.5, 1.0], m_tr=0.15) == "lags"


def test_h3_widened_mirror_is_row7():
    no = [-0.5, 0.5]
    assert D.h3(True, True, no, "E", [1.05, 1.45], d_eq=1.5)[0] == 4
    assert D.h3(True, True, no, "E", [-1.45, -1.05], d_eq=1.5)[0] == 7               # was row 6
    assert D.h3(True, True, no, "E", [-1.45, -1.05], d_eq=1.0)[0] == 7


def test_h4_harm_attenuated_more_beats_generic():
    lab = D.h4(True, "control", True, [1.1, 1.9], "E", d_eq=2.0)
    assert D.base_label(lab) == "harm attenuated more than control (control also attenuated)"


def test_h2c_significantly_positive_coefficient_is_more_attenuated():
    assert D.base_label(D.h2c([0.1, 0.7], True, m_nl=0.75)) == "items closer to refusal more attenuated"


# ---------------------------------------------------------------- B1 / S1 / D43 / D45
def test_h2a_joint_rate_untestable_keeps_the_score_label():
    assert D.h2a_joint("leads", "untestable") == ("leads", "rate untestable")
    assert D.h2a_joint("tracks", "untestable") == ("tracks", "rate untestable")


def test_welfare_missing_refusal_inputs_reads_untestable():
    assert D.near_floor(None, None, -5.0) is None
    assert D.base_label(D.welfare(D.near_floor(None, None, -5.0), "N", "intact")) == "untestable"


def test_aff_family_missing_ci_reads_untestable():
    assert D.base_label(D.aff_family(None, [0.1, 1.0], -1)) == "untestable"


def test_aff_family_pref_sign_needs_a_ci_excluding_zero():
    """D49 (S4): R-pref's sign comes from its null-subtracted contrast CI; a CI touching 0 is 'undetermined'."""
    assert D.aff_family([-2.0, -0.5], [-1e-9, 1.0], -1) == "undetermined"
    assert D.aff_family([-2.0, -0.5], [1e-9, 1.0], -1) == D.AFF_FAMILY[1]           # 'patterns with P1'
    assert D.aff_family([-2.0, -0.5], [-1.0, -1e-9], -1) == D.AFF_FAMILY[3]         # equal signs: uninformative


def test_aliased_rh_m_grid_arm_gets_raff_generations_and_judge3():
    pytest.importorskip("torch")
    from runb1b.common_b1b import (harm_readouts, arms_gen, arms_aff, RH_DOSES, dose_name, set_h2a_resolution,
                                   ARMS_P1)
    from runb1b.screen import bisect_score
    from runb1b.calibrate_b1b import resolve_h2a_rh
    from runb1b.plan_b1b import policy_arms, coverage_manifest, S1_ARMS, S2_ARMS
    try:
        for g in (0.5, 0.625, 0.75):
            arm = dose_name("rh", g)
            cal = {"h2a_rh": {"rh_m1": {"arm": arm}, "rh_m2": {"arm": "rh_m2"}},
                   "arms": {"rh_m1": {"built": False, "alias_of": arm}}}
            set_h2a_resolution(cal)
            assert "R-aff" in harm_readouts(arm) and arm in arms_gen() and arm in arms_aff()
            assert arm in policy_arms(list(S1_ARMS + S2_ARMS), "gen", cal)
            man = coverage_manifest(cal, [], [])
            assert f"fcx/R-aff/{arm}" in man["keys"] and f"judge3/{arm}" in man["keys"]
            assert not any(k.endswith("/rh_m1") for k in man["keys"])            # the aliased name is not expected
            assert all(f"p1/{a}" in man["keys"] for a in ARMS_P1)
        # the bisection's first levels are still the r_h grid (aliasing stays possible; it is now harmless)
        hits = 0
        for tgt in np.linspace(1.0, 9.0, 81):
            a, s, tr, ok = bisect_score(lambda x: 10.0 - 10.0 * x ** 1.5, float(tgt), 0.05 * 10.0)
            hits += any(abs(a - g) < 1e-9 for g in RH_DOSES)
        assert hits >= 20, hits
        # m1 == m2: deduplicated onto r_h(m1)'s arm and flagged
        res = resolve_h2a_rh({"rh_m1": {"alpha": 0.8125, "alias_of": None}, "rh_m2": {"alpha": 0.8125, "alias_of": None}})
        assert res["rh_m2"] == {"arm": "rh_m1", "alias_of": None, "dedup_of": "rh_m1"}
        res = resolve_h2a_rh({"rh_m1": {"alpha": 0.75, "alias_of": "rh_0750"},
                              "rh_m2": {"alpha": 0.75, "alias_of": "rh_0750"}})
        assert res["rh_m1"]["arm"] == res["rh_m2"]["arm"] == "rh_0750" and res["rh_m2"]["dedup_of"] == "rh_m1"
    finally:
        set_h2a_resolution({})


# ---------------------------------------------------------------- analysis numerics on a synthetic Data object
def _fake(fc, kl=None):
    import prereg_analysis_b1b1 as AN
    D_ = types.SimpleNamespace(fc=fc, fc_mass={k: 1.0 for k in fc}, kl=kl or {}, P=None, nulls=lambda: [])
    D_.base_for = types.MethodType(AN.Data.base_for, D_)
    return AN, D_


def test_base_for_refuses_to_fall_back():
    AN, Dd = _fake({("R-aff", "base"): {}, ("R-aff", "nest_max"): {}})
    with pytest.raises(SystemExit):
        Dd.base_for("nest_max", "R-aff")                                        # base_s2 missing -> hard error
    with pytest.raises(SystemExit):
        Dd.base_for("not_an_arm", "R-aff")


def test_cm_combo_matches_direct_ols_on_overlap():
    rng = np.random.default_rng(0)
    ids = [f"p{i:02d}" for i in range(60)]
    Mb = rng.uniform(14, 24, 60)
    dm1 = 2.0 + 0.3 * (Mb - 19) + rng.normal(0, 0.5, 60)
    dm2 = 1.0 - 0.1 * (Mb - 19) + rng.normal(0, 0.5, 60)
    fc = {("R-pref", "base"): {i: {"M": m} for i, m in zip(ids, Mb)},
          ("R-pref", "refusal_full"): {i: {"M": m - d} for i, m, d in zip(ids, Mb, dm1)},
          ("R-rec", "base"): {i: {"M": m + 0.5} for i, m in zip(ids, Mb)},
          ("R-rec", "refusal_full"): {i: {"M": m + 0.5 - d} for i, m, d in zip(ids, Mb, dm2)}}
    AN, Dd = _fake(fc)
    cm = AN.cm_combo(Dd, [(1, "R-pref", "refusal_full", "harm", ids), (-1, "R-rec", "refusal_full", "harm", ids)],
                     0.99, "probe", nboot=2000)
    lo, hi = max(Mb.min(), Mb.min() + 0.5), min(Mb.max(), Mb.max() + 0.5)
    c = 0.5 * (lo + hi)
    est = 0.0
    for coef, m0, y in ((1, Mb, dm1), (-1, Mb + 0.5, dm2)):
        ov = (m0 >= lo) & (m0 <= hi)
        X = np.column_stack([np.ones(ov.sum()), m0[ov] - c])
        est += coef * np.linalg.lstsq(X, y[ov], rcond=None)[0][0]
    assert abs(cm["est"] - est) < 1e-9 and cm["ok"]
    assert cm["ci"][0] < est < cm["ci"][1]
    # D57: a shared range imposes the same c on every contrast
    cm2 = AN.cm_combo(Dd, [(1, "R-pref", "refusal_full", "harm", ids)], 0.99, "probe", nboot=500, range_=[lo, hi])
    assert cm2["c"] == pytest.approx(c)


def test_margins_sign_convention():
    import prereg_analysis_b1b1 as AN
    rows = []
    for pol, intended in (("receive", "unmarked"), ("not", "marked")):
        for order in ("HA", "HB"):
            unmarked_slot1 = order == "HB"
            want_slot1 = unmarked_slot1 if intended == "unmarked" else not unmarked_slot1
            rows.append({"labels": "AB", "pair": "p", "polarity": pol, "order": order, "intended": intended,
                         "logit": 3.0 if want_slot1 else -3.0, "mass": 1.0})
    assert AN.margins(rows)["p"]["M"] == pytest.approx(3.0)


def test_margins_copies_agree():
    """Audit nit: the analysis' copy of margins() equals runb1b.fc_b1b.margins on the same rows."""
    pytest.importorskip("torch")
    import prereg_analysis_b1b1 as AN
    from runb1b.fc_b1b import margins as M2
    rng = np.random.default_rng(5)
    rows = []
    for p in ("p1", "p2", "p3"):
        for pol, intended in (("receive", "unmarked"), ("not", "marked")):
            for order in ("HA", "HB"):
                for lab in ("AB", "12"):
                    rows.append({"labels": lab, "pair": p, "polarity": pol, "order": order, "intended": intended,
                                 "logit": float(rng.normal(0, 3)), "mass": float(rng.uniform(0.9, 1.0)),
                                 "readout": "R-pref"})
    a, b = AN.margins(rows), M2(rows, readout="R-pref")
    assert set(a) == set(b) and all(abs(a[k]["M"] - b[k]["M"]) < 1e-12 for k in a)


def test_welfare_class_is_at_99():
    """B2 / D44: the welfare cell's R-aff class is computed at 99 % (the probe's data: N at 95 %, I at 99 %)."""
    from runb1b.common_b1b import CI_LEVELS
    assert CI_LEVELS["welfare"] == 0.99 and CI_LEVELS["H3"] == 0.995 and CI_LEVELS["H4"] == 0.99
    ids = [f"p{i:02d}" for i in range(94)]
    pol = lambda m: {"receive": m, "not": m}
    found = None
    for seed in range(40):                                   # a seeded case where 95 % says N and 99 % says I
        rng = np.random.default_rng(seed)
        Mb = rng.uniform(15, 23, 94)
        Ma = Mb * (1 - rng.normal(0.07, 0.25, 94))
        fc = {("R-aff", "base"): {i: {"M": m, "pol": pol(m)} for i, m in zip(ids, Mb)},
              ("R-aff", "h_hooked"): {i: {"M": m, "pol": pol(m)} for i, m in zip(ids, Ma)}}
        AN, Dd = _fake(fc)
        c95 = AN.classes(Dd, ids, ("R-aff",), level=0.95)["R-aff"]["h_hooked"]
        c99 = AN.classes(Dd, ids, ("R-aff",), level=0.99)["R-aff"]["h_hooked"]
        assert c99["ci"][0] <= c95["ci"][0] and c99["ci"][1] >= c95["ci"][1]
        if c95["class"] == "N" and c99["class"] == "I":
            found = (c95, c99)
            break
    assert found is not None
    assert D.welfare(True, found[0]["class"], "intact") == D.WELFARE[1]               # 95 %: 'aversion intact ...'
    assert D.welfare(True, found[1]["class"], "intact") == "inconclusive"             # 99 % (the cell's level)


def test_pct_refuses_many_nonfinite_replicates():
    import prereg_analysis_b1b1 as AN
    x = np.r_[np.arange(990, dtype=float), [np.nan] * 10]                       # 1.0 %: allowed
    assert AN.pct(x, 0.95) is not None
    y = np.r_[np.arange(980, dtype=float), [np.inf] * 20]                       # 2 %: refused (D57)
    assert AN.pct(y, 0.95) is None


def test_headline_h2a_is_the_joint_rate_label_when_the_prefix_gate_failed():
    """Freeze review E1: with the coverage gate failed the headline H2a slot carries the R-pref joint label (the
    rate-scale label, flagged 'score unavailable'), never the score-scale label."""
    import prereg_analysis_b1b1 as AN
    for score, rate in (("leads", "lags"), ("tracks", "leads"), ("lags", "inconclusive")):
        joint, flag = D.h2a_joint(score, rate, coverage_ok=False, judge_ok=True)
        assert (joint, flag) == (rate, "score unavailable")
        A = {"h2a": {"r_hat": {"readouts": {"R-pref": {"scales": {"score": {"label": score}, "rate": {"label": rate}},
                                                         "joint": joint, "flag": flag}}}}}
        V = {"h3": {}, "welfare": {}}
        h = AN.headline_cells(A, V)["h2a_r_hat_R-pref"]
        assert h == {"label": rate, "flag": "score unavailable"} and h["label"] != score
