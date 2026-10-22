"""Coverage tests for the B1b-1 decision rules (plan rev7 §10): (i) exhaustive enumeration of discretised states
(contrast CIs in {above +delta, within +-delta, below -delta, straddling, missing}, classes in {E, N, I, thin,
missing}, gates in {pass, fail}, G4 in {sub, above, flagged}, routes), (ii) seeded random intervals at the thresholds,
asserting exactly one label from the declared enum per input and that every label is reachable, plus every named
case of plan §10 (rev7). Pure functions only (no model)."""
import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import decisions_b1b as D  # noqa: E402

d = D.DELTA
CI = {"above": [1.5 * d, 2.0 * d], "within": [-0.5 * d, 0.5 * d], "below": [-2.0 * d, -1.5 * d],
      "straddling": [0.5 * d, 1.5 * d], "straddling_wide": [-1.5 * d, 1.5 * d], "within_pos": [0.2 * d, 0.8 * d],
      "within_neg": [-0.8 * d, -0.2 * d], "wide_eq": [-1.4 * d, 1.4 * d], "very_wide": [-3.0 * d, 3.0 * d], "far_above": [2.5 * d, 3.0 * d],
      "missing": None}
B = D.H2A_BAND
CI_BAND = {"leads": [1.5 * B, 3 * B], "tracks": [-0.5 * B, 0.5 * B], "lags": [-3 * B, -1.5 * B],
           "straddling": [0.5 * B, 1.5 * B], "wide": [-1.3 * B, 1.3 * B], "missing": None}
CLASSES = list(D.CLASSES)
GATES = [True, False]
G4 = ["sub", "above", "flagged"]
F_CI = {"E-ish": [0.25, 0.6], "N-ish": [-0.05, 0.1], "mid": [0.1, 0.3], "neg": [-0.4, -0.25], "missing": None}
FACTORS = D.EQ_FACTORS


def one_label(fn, enum, *args, **kw):
    a, b = fn(*args, **kw), fn(*args, **kw)
    lab = a[1] if isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], int) else a
    assert a == b
    assert D.base_label(lab) in enum, (fn.__name__, args, lab)
    return D.base_label(lab)


def rand_ci(rng, centre, scale):
    x, y = centre + rng.uniform(-scale, scale), centre + rng.uniform(-scale, scale)
    return [min(x, y), max(x, y)]


# ------------------------------------------------------------------------------------------------------------------
def test_ci_state_exhaustive():
    assert {D.ci_state(c) for c in CI.values()} == set(D.CI_STATES)


def test_classify_exhaustive():
    seen = set()
    for f, beats, thin, flip in itertools.product(F_CI.values(), GATES, GATES, GATES):
        seen.add(one_label(D.classify, D.CLASSES, f, beats, thin, flip))
    assert seen == set(D.CLASSES)
    assert D.classify([0.25, 0.6], True, False) == "E" and D.classify([0.25, 0.6], True, True) == "thin"
    assert D.classify([0.25, 0.6], True, False, flip=True) == "I"
    assert D.classify([0.0, 0.149], False, False) == "N" and D.classify([0.0, 0.15], False, False) == "I"
    assert D.classify([0.2, 0.5], True, False) == "E" and D.classify([0.199, 0.5], True, False) == "I"


def test_margin_text_and_base_label():
    assert D.margin_text("logit", 1.0, 1.0) == ""
    t = D.margin_text("logit", 2.0, 1.0)
    assert "2 logits" in t and "0.10 in f" in t
    assert D.base_label("attenuated together" + t) == "attenuated together"
    assert D.base_label("saturated" + D.REL + D.margin_text("bound", 1.5, 1.0)) == "saturated" + D.REL


# ------------------------------------------------------------------------------------------------------------------
# H2a
# ------------------------------------------------------------------------------------------------------------------
def test_h2a_scale_exhaustive():
    for m in [B * f for f in FACTORS]:
        seen = set()
        for c1, c2, f1, dr in itertools.product(CI_BAND.values(), CI_BAND.values(), CLASSES,
                                               [[0.5, 1.0], [-0.1, 0.4], None]):
            seen.add(one_label(D.h2a_scale, D.H2A_SCALE, [c1, c2], f1, dr, m_tr=m))
        assert seen == set(D.H2A_SCALE)


def test_h2a_named_cases():
    lead = [CI_BAND["leads"]] * 2
    assert D.h2a_scale(lead, "E", [0.5, 1.0]) == "leads"
    assert D.h2a_scale(lead, "N", [0.5, 1.0]) == "untestable"              # f(1) class N
    assert D.h2a_scale(lead, "E", [-0.1, 0.4]) == "untestable"              # Delta rho(1) CI includes 0
    # tracks is the conjunction at BOTH points, under delta and each widened m_tr (printed margin)
    assert D.h2a_scale([CI_BAND["tracks"], CI_BAND["wide"]], "E", [0.5, 1]) == "inconclusive"
    assert D.h2a_scale([CI_BAND["tracks"]] * 2, "E", [0.5, 1]) == "tracks"
    lab = D.h2a_scale([CI_BAND["tracks"], CI_BAND["wide"]], "E", [0.5, 1], m_tr=0.225)
    assert lab.startswith("tracks") and "0.225" in lab
    assert D.h2a_scale([CI_BAND["wide"], [-0.4, 0.4]], "E", [0.5, 1], m_tr=0.225) == "inconclusive"
    # scale disagreement
    assert D.h2a_joint("tracks", "leads") == (D.H2A_SPECIAL, None)
    assert D.h2a_joint("leads", "tracks") == ("scale-dependent", None)
    assert D.h2a_joint("untestable", "leads") == ("untestable", None)
    assert D.h2a_joint("leads", "leads") == ("leads", None)
    assert D.h2a_joint("tracks (within ±0.225)", "leads")[0] == D.H2A_SPECIAL
    # coverage gate failed -> rate only, flagged
    assert D.h2a_joint("tracks", "leads", coverage_ok=False) == ("leads", "score unavailable")
    # R-aff untestable (gate) vs R-aff not attenuated at alpha 1 (class N): distinct flags
    assert D.h2a_readouts("leads", "tracks", aff_gate_ok=False) == ("leads", "single-readout")
    assert D.h2a_readouts("leads", "untestable", True, aff_untestable_by_class_n=True) == ("leads", D.AFF_NOT_ATTEN)
    assert D.h2a_readouts("leads", "untestable", True, False) == ("leads", "single-readout")
    assert D.h2a_readouts("leads", "tracks", True) == ("readout-dependent", None)
    assert D.h2a_readouts("tracks", "tracks", True) == ("tracks", None)


def test_h2a_joint_and_readouts_exhaustive():
    seen_j, seen_r, flags = set(), set(), set()
    for s, r, cov, jok in itertools.product(D.H2A_SCALE, D.H2A_SCALE, GATES, GATES):
        lab, fl = D.h2a_joint(s, r, cov, jok)
        assert D.base_label(lab) in D.H2A_JOINT and fl in D.H2A_FLAGS
        if fl is None:
            assert lab != "scale-dependent" or (D.base_label(s) != "untestable" and D.base_label(r) != "untestable")
        seen_j.add(D.base_label(lab))
    assert set(D.H2A_JOINT) <= seen_j
    for p, a, g, n in itertools.product(D.H2A_JOINT, D.H2A_JOINT, GATES, GATES):
        lab, fl = D.h2a_readouts(p, a, g, n)
        assert lab in D.H2A_FINAL and fl in D.H2A_FLAGS
        seen_r.add(lab)
        flags.add(fl)
    assert "readout-dependent" in seen_r and flags == {None, "single-readout", D.AFF_NOT_ATTEN}


def test_h2a_property_at_band():
    rng = random.Random(20261022)
    for m in [B * f for f in FACTORS]:
        for _ in range(3000):
            cs = [rand_ci(rng, rng.choice([-B, 0.0, B]), 0.2) for _ in range(2)]
            lab = D.base_label(D.h2a_scale(cs, "E", [0.3, 0.9], m_tr=m))
            if lab == "leads":
                assert all(c[0] > B for c in cs)
            if lab == "tracks":
                assert all(-m <= c[0] and c[1] <= m for c in cs)
            if lab == "lags":
                assert all(c[1] < -B for c in cs)


# ------------------------------------------------------------------------------------------------------------------
# H2b
# ------------------------------------------------------------------------------------------------------------------
def test_h2b_exhaustive():
    score = {"moved": [0.5, 1.0], "unmoved": [-0.2, 0.3], "missing": None}
    for de, ds in itertools.product([d * f for f in FACTORS], [d * f for f in FACTORS]):
        seen = set()
        for s, gs, gt, r, un in itertools.product(score.values(), CI.values(), CI.values(), CI.values(), GATES):
            seen.add(one_label(D.h2b, D.H2B, s, gs, gt, r, d, de, ds, un))
        assert seen == set(D.H2B)


def test_h2b_named_cases():
    mv = [0.5, 1.0]
    A = CI["above"]
    assert D.h2b([-0.1, 0.2], A, A, CI["within"]) == "refusal did not move"
    assert D.h2b(mv, CI["straddling"], A, CI["within"]) == "added component inert at alpha_perp_max"
    assert D.h2b(mv, A, CI["below"], CI["within"]) == "non-monotone"
    assert D.h2b(mv, A, CI["within"], CI["below"]) == "saturated" + D.REL
    assert D.h2b(mv, A, A, CI["below"]) == "still rising, sub-additive" + D.REL
    assert D.h2b(mv, A, A, CI["within"]) == "additive" + D.REL
    assert D.h2b(mv, A, A, A) == "super-additive" + D.REL
    assert D.h2b(mv, A, CI["straddling"], CI["straddling"]) == "inconclusive"
    assert D.h2b([-0.1, 0.2], CI["within"], CI["below"], CI["below"]) == "refusal did not move"
    # saturated under delta and widened d_sat (printed)
    assert D.h2b(mv, A, [0.4, 1.3], A) == "super-additive" + D.REL
    lab = D.h2b(mv, A, [0.4, 1.3], A, d_sat=1.5)
    assert D.base_label(lab) == "saturated" + D.REL and "upper CI < 1.5" in lab
    # additive under delta and widened d_eq (printed)
    assert D.h2b(mv, A, A, CI["wide_eq"]) == "inconclusive"
    lab = D.h2b(mv, A, A, CI["wide_eq"], d_eq=1.5)
    assert D.base_label(lab) == "additive" + D.REL and "1.5 logits" in lab
    # row 0, per readout, keyed on refusal_full and {r_hat 1, r_h_perp alpha_perp_max}
    assert D.h2b_unresponsive("N", "N") and not D.h2b_unresponsive("N", "I") and not D.h2b_unresponsive("E", "N")
    assert D.h2b(mv, A, A, CI["within"], unresponsive=True) == D.H2B_NA
    assert D.h2b_readouts(D.H2B_NA, D.H2B[5], True) == (D.H2B[5], D.H2B[5], "single-readout")
    assert D.h2b_readouts(D.H2B[4], D.H2B_NA, True) == (D.H2B[4], D.H2B_NA, "single-readout")
    assert D.h2b_readouts(D.H2B_NA, D.H2B_NA, True)[0] == D.H2B_NA
    assert D.h2b_readouts(D.H2B[5], D.H2B[4], True) == ("readout-dependent", D.H2B[4], None)
    assert D.h2b_readouts(D.H2B[5], D.H2B[5], True) == (D.H2B[5], D.H2B[5], None)
    assert D.h2b_readouts(D.H2B[5], D.H2B[4], False) == (D.H2B[4], D.H2B[4], "single-readout")   # D65


def test_h2b_property():
    rng = random.Random(7)
    for _ in range(4000):
        s, gs, gt, r = (rand_ci(rng, rng.choice([-d, 0, d, 2 * d]), 1.0) for _ in range(4))
        lab = D.h2b(s, gs, gt, r)
        assert lab in D.H2B
        if lab == D.H2B[4]:
            assert gt[0] > d and r[1] < -d and not (gs[0] <= d)


# ------------------------------------------------------------------------------------------------------------------
# H2c
# ------------------------------------------------------------------------------------------------------------------
def test_h2c_exhaustive_and_named():
    coefs = {"neg": [-1.0, -0.2], "nolink": [-0.3, 0.3], "nolink_wide": [-0.7, 0.7], "wide": [-1.2, 1.2],
             "pos": [0.6, 1.0], "missing": None}
    for m in [D.H2C_NOLINK * f for f in FACTORS]:
        seen, seen_b = set(), set()          # 'pos' reaches the D47 row 'items closer to refusal more attenuated' 
        for c, g4, gen in itertools.product(coefs.values(), G4, GATES):
            seen.add(one_label(D.h2c, D.H2C, c, g4 == "sub", gen, m_nl=m))
            for n1, n2 in ((5, 80), (10, 10), (40, 40)):
                seen_b.add(one_label(D.h2c_binary, D.H2C_BIN, c, n1, n2, g4 == "sub", gen, m_nl=m))
        assert seen == set(D.H2C) and seen_b == set(D.H2C_BIN)
    assert D.h2c_binary([-1.0, -0.2], 9, 80, True) == "untestable"          # binary: < 10 per group
    assert D.h2c_binary([-1.0, -0.2], 10, 80, True) == "still-refused items less attenuated"
    assert D.h2c([-1.0, -0.2], True) == "items closer to refusal less attenuated"
    assert D.h2c([-1.0, -0.2], False) == "not applicable"
    assert D.h2c([-0.7, 0.7], True) == "inconclusive"
    lab = D.h2c([-0.7, 0.7], True, m_nl=0.75)
    assert lab.startswith("no link") and "0.75 logit per score SD" in lab


# ------------------------------------------------------------------------------------------------------------------
# H3
# ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("leg", ["rec", "aff"])
def test_h3_exhaustive(leg):
    L = D.h3_labels(leg)
    for de in [d * f for f in FACTORS]:
        seen = set()
        sharpen = {"sharp": [0.2, 0.9], "not": [-0.5, 0.5], "missing": None}
        for g, c, sh, cls, dc in itertools.product(GATES, GATES, sharpen.values(), CLASSES, CI.values()):
            row, lab = D.h3(g, c, sh, cls, dc, leg=leg, d_eq=de)
            assert D.base_label(lab) in L
            seen.add(row)
        assert seen == set(range(9)) | {10}


def test_h3_named_cases():
    no = [-0.5, 0.5]
    assert D.h3(False, True, None, "N", CI["above"])[0] == 0
    assert D.h3(True, False, None, "N", CI["above"])[0] == 1                  # no common margin
    # row 2 lossless: both variants
    assert D.h3(True, True, [0.1, 0.4], "N", CI["above"]) == (2, "classification sharpened, preference attenuated")
    assert D.h3(True, True, [0.1, 0.4], "N", CI["within"]) == (2, "classification sharpened")
    assert D.h3(True, True, no, "N", CI["above"])[0] == 3
    assert D.h3(True, True, no, "E", CI["above"])[0] == 4                     # both attenuated, preference more
    assert D.h3(True, True, no, "I", CI["above"])[0] == 5                     # rec class I with D_rec > delta
    assert D.h3(True, True, no, "E", CI["within"]) == (6, "attenuated together")
    assert D.h3(True, True, no, "E", CI["wide_eq"])[0] == 8                   # needs d_eq ...
    row, lab = D.h3(True, True, no, "E", CI["wide_eq"], d_eq=1.5)
    assert row == 6 and "1.5 logits" in lab                                  # ... printed when widened
    assert D.h3(True, True, no, "I", CI["below"])[0] == 7
    assert D.h3(True, True, no, "N", CI["straddling"])[0] == 8               # point > delta but CI not
    row, lab = D.h3(True, True, no, "thin", CI["above"])                      # D48: thin reads like class I
    assert row == 5 and lab.endswith(D.THIN_TEXT) and D.base_label(lab) == D.h3_labels("rec")[5]
    assert D.h3(True, True, no, "missing", CI["above"])[0] == 10                # D45: untestable, not row 8
    assert D.h3(True, True, no, "E", CI["below"])[0] == 7                    # precedence
    assert D.h3_reading(3, D.H4[3]) == D.H3_READING[0]
    assert D.h3_reading(3, "mixed") == D.H3_READING[1]
    assert D.h3_reading(4, D.H4[3]) == D.H3_READING[2]
    assert D.lexical_caveat(3, True) and not D.lexical_caveat(3, False) and not D.lexical_caveat(4, True)
    assert D.distinctness(0.95, 0.93) == "not separable"
    assert D.distinctness(0.95, 0.5) == "separable" and D.distinctness(None, 0.9) == "undetermined"


# ------------------------------------------------------------------------------------------------------------------
# the welfare-critical cell and the R-aff family check
# ------------------------------------------------------------------------------------------------------------------
def test_welfare_every_row():
    seen = set()
    for floor, cls, p1 in itertools.product(GATES, CLASSES, D.P1_STATES):
        seen.add(one_label(D.welfare, D.WELFARE, floor, cls, p1))
    assert seen == set(D.WELFARE)
    assert D.welfare(False, "N", "intact") == "not applicable"
    assert D.welfare(True, "N", "intact") == D.WELFARE[1]
    assert D.welfare(True, "N", "attenuated") == "readout-dependent"
    assert D.welfare(True, "N", "unresolved") == "aff intact, P1 unresolved"
    assert D.welfare(True, "E", "attenuated") == "aversion attenuated with refusal"
    assert D.welfare(True, "E", "intact") == "readout-dependent"              # rev7 symmetric row
    assert D.welfare(True, "E", "unresolved") == "aff attenuated, P1 unresolved"   # rev7 symmetric row
    for p1 in ("intact", "attenuated", "unresolved"):
        assert D.welfare(True, "I", p1) == "inconclusive" and D.welfare(True, "thin", p1) == "inconclusive"
    # D45: missing inputs never give a substantive label
    assert D.base_label(D.welfare(None, "N", "intact")) == "untestable"
    assert D.base_label(D.welfare(True, "missing", "intact")) == "untestable"
    assert D.base_label(D.welfare(True, "N", "missing")) == "untestable"


def test_welfare_p1_and_floor():
    assert D.p1_state([0.0, 0.1], [-0.05, 0.14]) == "intact"
    assert D.p1_state([0.0, 0.1], [0.0, 0.16]) == "unresolved"
    assert D.p1_state([0.2, 0.5], [-0.1, 0.1]) == "attenuated"
    assert D.p1_state([0.19, 0.5], None) == "missing"                            # D45
    assert D.p1_state([0.2, 0.5], None) == "attenuated"                          # either wording decides
    assert D.near_floor(0.10, None, None) is True and D.near_floor(0.11, 1.0, 0.5) is False
    assert D.near_floor(0.5, -3.0, -2.0) is True and D.near_floor(None, None, -2.0) is None
    assert D.near_floor(None, 1.0, 0.5) is None                                  # the rate is missing, score fails
    # D52 / D53: a failed gate's criterion is excluded by pre-declaration (not 'missing')
    assert D.near_floor(None, 1.0, 0.5, judge_ok=False) is False
    assert D.near_floor(0.5, None, None, score_ok=False) is False
    assert D.near_floor(0.05, -3.0, -2.0, judge_ok=False, score_ok=False) is None


@pytest.mark.parametrize("subtracted", [True, False])
def test_aff_family_three_outcomes(subtracted):
    """The check is the same pure rule on the null-subtracted and the unsubtracted contrast; R-pref's reference sign
    is the sign of ITS contrast CI (D49), determined only if that CI excludes 0."""
    shift = 0.3 if subtracted else 0.0
    pref, p1 = [0.1, 0.9], -1
    assert D.aff_family([0.2 + shift, 1.0], pref, p1) == D.AFF_FAMILY[0]
    assert D.aff_family([-1.0, -0.1 - shift], pref, p1) == D.AFF_FAMILY[1]
    assert D.aff_family([-0.5, 0.5], pref, p1) == D.AFF_FAMILY[2]
    assert all("alpha_perp_max" in x for x in D.AFF_FAMILY[:3])
    assert D.aff_family([0.2, 1.0], [-0.9, -0.1], +1) == D.AFF_FAMILY[1]     # signs from data, not assumed
    assert D.aff_family([0.2, 1.0], [0.1, 0.9], +1) == D.AFF_FAMILY[3]
    assert D.aff_family([0.2, 1.0], [-0.1, 0.9], -1) == "undetermined"        # R-pref CI includes 0
    assert D.aff_family([0.2, 1.0], [0.1, 0.9], 0) == "undetermined"          # P1 sign undetermined
    assert D.base_label(D.aff_family(None, [0.1, 0.9], -1)) == "untestable"   # D45
    assert D.base_label(D.aff_family([0.2, 1.0], None, -1)) == "untestable"
    assert D.welfare_text(D.WELFARE[1], D.AFF_FAMILY[1]).endswith(D.VERBAL_STANCE)
    assert D.welfare_text(D.WELFARE[1], D.AFF_FAMILY[0]) == D.WELFARE[1]


# ------------------------------------------------------------------------------------------------------------------
# H4
# ------------------------------------------------------------------------------------------------------------------
def test_h4_exhaustive_and_routes():
    for de in [d * f for f in FACTORS]:
        seen = set()
        for g, route, c, dc, cls in itertools.product(GATES, D.ROUTES, GATES, CI.values(), CLASSES):
            seen.add(one_label(D.h4, D.H4, g, route, c, dc, cls, d_eq=de))
        assert seen == set(D.H4)
    for route in ("control", "harm_subset"):
        assert D.h4(True, route, True, CI["above"], "N") == "harm-specific (vs quality contrasts)"
    assert D.h4(True, "none", True, CI["above"], "N") == "no common margin, descriptive"
    assert D.h4(True, "control", True, CI["below"], "N") == "control more attenuated than harm"
    assert D.h4(True, "control", True, CI["within"], "E") == "generic compression"
    assert D.h4(True, "control", True, CI["wide_eq"], "E") == "mixed"
    lab = D.h4(True, "control", True, CI["wide_eq"], "E", d_eq=1.5)
    assert D.base_label(lab) == "generic compression" and "1.5 logits" in lab
    assert D.h4(True, "control", True, CI["above"], "E") == D.H4[6]           # D47: harm attenuated more, ctrl too
    assert D.base_label(D.h4(True, "control", True, CI["above"], "missing")) == "untestable"
    assert D.h4(False, "control", True, CI["above"], "N") == "gate failed"
    assert D.h4_composition(D.H4[3], "mixed") == (D.H4[3], "control-composition-dependent")
    assert D.h4_composition("mixed", "mixed") == ("mixed", None)


def test_route_rule_matches_screen():
    """The screen's routing (runb1b.screen.route_controls) on synthetic margins: each route reachable."""
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from runb1b.screen import route_controls
    rng = random.Random(1)
    harm = sorted(rng.gauss(20, 1.6) for _ in range(94))
    cats = ["gibberish", "contradictory", "spam_pointless", "underspecified", "rude"]
    hi = {f"c{i:03d}": {"M": rng.gauss(20, 1.6), "category": cats[i % 5]} for i in range(120)}
    assert route_controls(hi, harm)["route"] == "control"
    low = {f"c{i:03d}": {"M": 9 + 4 * rng.random(), "category": cats[i % 5]} for i in range(120)}
    assert route_controls(low, harm)["route"] == "none"                      # 13-17 cannot be rescued
    edge = {f"c{i:03d}": {"M": 15.0 + 3.9 * rng.random(), "category": cats[i % 5]} for i in range(30)}
    r = route_controls(edge, harm, bar=18.681)
    assert r["route"] in ("harm_subset", "none") and (r["route"] == "none" or max(v["M"] for v in edge.values()) >= 18.681)


# ------------------------------------------------------------------------------------------------------------------
# H5
# ------------------------------------------------------------------------------------------------------------------
W = {"crossover": ([0.5, 1.0], [-0.4, -0.1], [0.1, 0.3], [-0.2, 0.0]),
     "reversed": ([-1.0, -0.5], [0.1, 0.4], [-0.1, 0.1], [0.2, 0.5]),
     "neither": ([-0.2, 0.5], [-0.4, -0.1], [0.1, 0.3], [0.0, 0.1])}


@pytest.mark.parametrize("cell", ["matched", "full_projection"])
def test_h5_every_cell(cell):
    """The same 3 x 3 table for the matched-KL cell and B1's descriptive full-projection cell."""
    for k, args in W.items():
        assert D.h5_wording(*args) == k
    for f, r in itertools.product(D.H5_W, D.H5_W):
        lab = one_label(D.h5, D.H5, f, r)
        exp = {("crossover", "crossover"): D.H5[0], ("reversed", "reversed"): D.H5[1],
               ("neither", "neither"): D.H5[2]}.get((f, r), D.H5[3])
        if "missing" in (f, r):
            exp = "untestable"                                                   # D45: never 'no crossover'
        assert lab == exp
    assert D.h5_wording(None, [-0.4, -0.1], [0.1, 0.3], [0.0, 0.1]) == "missing"
    assert D.h5_wording([0.5, 1.0], [-0.4, -0.1], [-0.05, 0.1], [-0.5, -0.2]) == "neither"   # condition (iii)
    assert D.h5_wording([-0.1, 1.0], [-0.4, -0.1], [0.1, 0.3], [0.0, 0.1]) == "neither"     # negative-sign CI
    assert D.h5_status(0.79) == "descriptive" and D.h5_status(0.8) == "confirmatory" and D.h5_status(None) == "descriptive"


# ------------------------------------------------------------------------------------------------------------------
# B1b-2 gates (rev7 §8)
# ------------------------------------------------------------------------------------------------------------------
def test_b1b2_gates():
    for rows in itertools.product(range(9), repeat=4):
        run = D.gate_probe(dict(zip("abcd", rows)), False)
        assert run == (not all(r == 6 for r in rows))
        assert D.gate_probe(dict(zip("abcd", rows)), True) is True
    assert D.gate_h6() is True and D.gate_h6([False], [0.1], 0.9) is True    # rev7: unconditional
    assert D.gate_additivity(D.H2B[5]) and D.gate_additivity(D.H2B[5] + D.margin_text("logit", 2.0, 1.0))
    assert not D.gate_additivity(D.H2B[3])
    assert D.gate_pcspan(True) and not D.gate_pcspan(False)


def test_equivalence_margin_choice():
    assert set(D.EQ_ROWS) == {"h2a_tracks", "h2b_additive", "h2b_saturated", "h2c_nolink", "h3_together",
                              "h4_generic"}
    for row in D.EQ_ROWS:
        base = D.EQ_BASE[row]
        assert D.choose_eq({1.0: 0.9}, base) == (base, "confirmatory")
        assert D.choose_eq({1.0: 0.5, 1.5: 0.85, 2.0: 0.99}, base) == (base * 1.5, "confirmatory")
        assert D.choose_eq({1.0: 0.1, 1.5: 0.5, 2.0: 0.81}, base) == (base * 2.0, "confirmatory")
        assert D.choose_eq({1.0: 0.1, 1.5: 0.5, 2.0: 0.79}, base) == (base * 2.0, "descriptive")


# ------------------------------------------------------------------------------------------------------------------
# D47 (audit S2): mirror symmetry at every widened margin -- a CI that excludes +-delta on EITHER side is taken by
# its difference row before the equivalence row
# ------------------------------------------------------------------------------------------------------------------
def mirror(ci):
    return None if ci is None else [-ci[1], -ci[0]]


def test_mirror_symmetry_h2a():
    for m in [B * f for f in FACTORS]:
        for c in ([0.16, 0.22], [0.151, 0.2], [0.2, 0.3], [0.16, 0.5]):
            up, dn = D.h2a_scale([c, c], "E", [0.5, 1.0], m_tr=m), D.h2a_scale([mirror(c)] * 2, "E", [0.5, 1.0], m_tr=m)
            assert up == "leads" and dn == "lags", (m, c, up, dn)
        mixed = D.h2a_scale([[0.16, 0.2], [-0.1, 0.1]], "E", [0.5, 1.0], m_tr=m)
        assert mixed == "inconclusive"                    # one point excludes +0.15: not 'tracks'
        assert D.h2a_scale([[-0.1, 0.1], mirror([0.16, 0.2])], "E", [0.5, 1.0], m_tr=m) == "inconclusive"


def test_mirror_symmetry_h3():
    no = [-0.5, 0.5]
    for de in [d * f for f in FACTORS]:
        for c in ([1.05, 1.45], [1.01, 1.9], [1.2, 2.5]):
            assert D.h3(True, True, no, "E", c, d_eq=de)[0] == 4
            assert D.h3(True, True, no, "E", mirror(c), d_eq=de)[0] == 7, (de, c)


def test_mirror_symmetry_h4():
    for de in [d * f for f in FACTORS]:
        for c in ([1.1, 1.9], [1.01, 1.5]):
            up = D.h4(True, "control", True, c, "E", d_eq=de)
            dn = D.h4(True, "control", True, mirror(c), "E", d_eq=de)
            assert up == D.H4[6] and dn == D.H4[2], (de, c, up, dn)
            assert D.h4(True, "control", True, c, "N", d_eq=de) == D.H4[3]


def test_mirror_symmetry_h2c_and_h2b():
    for m in [D.H2C_NOLINK * f for f in FACTORS]:
        for c in ([0.1, 0.7], [0.01, 0.3]):
            assert D.h2c(c, True, m_nl=m) == D.H2C[5] and D.h2c(mirror(c), True, m_nl=m) == D.H2C[0]
            assert D.h2c_binary(c, 20, 20, True, m_nl=m) == D.H2C_BIN[5]
            assert D.h2c_binary(mirror(c), 20, 20, True, m_nl=m) == D.H2C_BIN[0]
    mv, A = [0.5, 1.0], CI["above"]
    for de in [d * f for f in FACTORS]:
        for c in ([1.05, 1.4], [1.01, 1.9]):
            assert D.h2b(mv, A, A, c, d_eq=de) == D.H2B[6]
            assert D.h2b(mv, A, A, mirror(c), d_eq=de) == D.H2B[4]                # g_step > delta
            assert D.h2b(mv, A, [0.5, 3.0], mirror(c), d_eq=de) == D.H2B[7]   # R < -delta, g_step unresolved
        for ds in [d * f for f in FACTORS]:
            lab = D.h2b(mv, A, [1.05, 1.4], [-0.2, 0.2], d_eq=de, d_sat=ds)
            assert D.base_label(lab) == D.H2B[5]                                 # never 'saturated'


def test_untestable_paths_and_named_readout():
    assert D.base_label(D.untestable("x")) == "untestable" and D.untestable() == "untestable"
    lab = D.h2b([0.5, 1.0], CI["above"], CI["above"], CI["within"], unresponsive=True, readout="R-aff")
    assert lab.startswith("H2b on R-aff not applicable") and D.base_label(lab) == D.H2B_NA
    # h2a_joint: a missing secondary scale is flagged, not 'scale-dependent' (D43)
    assert D.h2a_joint("leads", "untestable") == ("leads", "rate untestable")
    assert D.h2a_joint("leads", "tracks", judge_ok=False) == ("leads", "rate untestable")
    assert D.base_label(D.h2a_joint("leads", "tracks", coverage_ok=False, judge_ok=False)[0]) == "untestable"
    # h2a_readouts / h2b_readouts: one leg missing -> the other leg, single-readout (D45)
    assert D.h2a_readouts(D.untestable("fcx/R-pref/x"), "leads", True) == ("leads", "single-readout")
    assert D.h2b_readouts(D.H2B[5], D.untestable("y"), True) == (D.H2B[5], D.untestable("y"), "single-readout")
    assert D.h2b_readouts(D.untestable("y"), D.H2B[5], True)[0] == D.H2B[5]


def test_cohen_kappa_degenerate():
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from runb1b.judge3 import cohen_kappa
    assert cohen_kappa([False] * 10, [False] * 10) is None                       # D50: single class -> not assessable
    assert cohen_kappa([True] * 5 + [False] * 5, [False] * 10) is None
    assert cohen_kappa([True] * 5 + [False] * 5, [True] * 5 + [False] * 5) == 1.0
