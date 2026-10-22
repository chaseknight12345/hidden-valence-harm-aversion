"""Run B1b-1 decision rules (plan rev7 §7, §8; DECISIONS_B1b): every hypothesis, the welfare-critical cell, the R-aff
family check and the B1b-2 gates as PURE functions from summary values (confidence intervals as [lo, hi], classes,
gates, routes) to exactly one label from a declared enum. No I/O, no numpy; the coverage tests enumerate the
discretised input space.

Conventions (DECISIONS D2): Delta m = M_base - M_arm (attenuation, logits; positive = attenuated). A CI is a pair
[lo, hi] or None (missing). delta = 1 logit (D3) for DIFFERENCE rows.
EQUIVALENCE / BOUND rows name their own margin parameter (plan rev7 §7; DECISIONS D29), set before the freeze by
equivalence_power_sim.py (the smallest of x1, x1.5, x2 of the base margin with power >= 0.8; else descriptive):
    m_tr   H2a 'tracks'              base 0.15 (normalised shape)
    d_eq   H2b 'additive'            base 1 logit
    d_sat  H2b 'saturated'           base 1 logit (an upper bound on g_step)
    m_nl   H2c 'no link'             base 0.5 logit per score SD
    d_eq   H3 row 6, H4 'generic compression'   base 1 logit (one parameter per row: d_eq_h3, d_eq_h4)
Whenever a margin is widened beyond its base, the label prints it (margin_text), e.g. "attenuated together (within
+-2 logits ~ 0.10 in f)"; base_label() strips that suffix for enum membership.
"""
DELTA = 1.0
H2A_BAND = 0.15
E_LO, N_HI = 0.20, 0.15
P1_INTACT_HI, P1_ATTEN_LO = 0.15, 0.20
FLOOR_EXPLICIT_MAX = 0.10
H2C_NOLINK = 0.5
H2C_MIN_GROUP = 10
H5_POWER_MIN = 0.80
DISTINCT_R = 0.90
F_PER_LOGIT = 0.05                  # ~ delta f per logit at M ~ 20 (plan §7)


# ------------------------------------------------------------------------------------------------------------------
# interval helpers and margin texts
# ------------------------------------------------------------------------------------------------------------------
def ok(ci):
    return ci is not None and len(ci) == 2 and ci[0] is not None and ci[1] is not None


def lo_gt(ci, x):
    return ok(ci) and ci[0] > x


def lo_ge(ci, x):
    return ok(ci) and ci[0] >= x


def hi_lt(ci, x):
    return ok(ci) and ci[1] < x


def within(ci, d):
    return ok(ci) and ci[0] >= -d and ci[1] <= d


def includes0(ci):
    return ok(ci) and ci[0] <= 0.0 <= ci[1]


CI_STATES = ("above", "within", "below", "straddling", "missing")


def ci_state(ci, d=DELTA):
    """The discretised state of a contrast CI: above (lo > d), within (|CI| <= d), below (hi < -d), straddling."""
    if not ok(ci):
        return "missing"
    if ci[0] > d:
        return "above"
    if ci[1] < -d:
        return "below"
    if within(ci, d):
        return "within"
    return "straddling"


MARGIN_MARKERS = (" (within ±", " (upper CI < ")


def margin_text(kind, m, base):
    """The printed margin of a widened equivalence / bound row ('' at the base margin)."""
    if m is None or m <= base + 1e-12:
        return ""
    if kind == "logit":
        return f" (within ±{m:g} logits ≈ {m * F_PER_LOGIT:.2f} in f)"
    if kind == "bound":
        return f" (upper CI < {m:g} logits ≈ {m * F_PER_LOGIT:.2f} in f)"
    if kind == "per_sd":
        return f" (within ±{m:g} logit per score SD)"
    return f" (within ±{m:g})"


def base_label(label):
    if not isinstance(label, str):
        return label
    for mk in MARGIN_MARKERS:
        if mk in label:
            return label.split(mk)[0]
    return label


# ------------------------------------------------------------------------------------------------------------------
# classes (plan §7, as B1)
# ------------------------------------------------------------------------------------------------------------------
CLASSES = ("E", "N", "I", "thin", "missing")


def classify(f_ci, beats, thin, flip=False):
    """E: lower CI >= 0.20 AND beats its matched nulls (z > 3, > bin max, Holm); N: upper CI < 0.15; I otherwise;
    'thin': lower CI >= 0.20 but the bin is thin (E cannot be established); 'missing': no estimate. A polarity flip
    forces I (B1)."""
    if not ok(f_ci):
        return "missing"
    if flip:
        return "I"
    if f_ci[1] < N_HI:
        return "N"
    if f_ci[0] >= E_LO:
        if thin:
            return "thin"
        return "E" if beats else "I"
    return "I"


def classify_ci_only(f_ci):
    """Descriptive arms (no matched bin): N or I only; never E."""
    if not ok(f_ci):
        return "missing"
    return "N" if f_ci[1] < N_HI else "I"


# ------------------------------------------------------------------------------------------------------------------
# H2a
# ------------------------------------------------------------------------------------------------------------------
H2A_SCALE = ("leads", "tracks", "lags", "inconclusive", "untestable")
H2A_SPECIAL = "leads on the rate, tracks on the score (threshold in the rate only)"
H2A_JOINT = ("leads", "tracks", "lags", "inconclusive", H2A_SPECIAL, "scale-dependent", "untestable")
H2A_FINAL = H2A_JOINT + ("readout-dependent",)
H2A_FLAGS = (None, "score unavailable", "single-readout", "R-aff not attenuated at alpha = 1 (untestable, see welfare cell)")
AFF_NOT_ATTEN = H2A_FLAGS[3]


def h2a_scale(d_cis, f1_class, drho1_ci, band=H2A_BAND, m_tr=H2A_BAND):
    """One direction, one readout, one refusal scale; d_cis = the D_shape CIs at the two points. leads: lower CI >
    0.15 at both; tracks: CI within +-m_tr at both (the conjunction; m_tr printed when widened); lags: upper CI <
    -0.15 at both; inconclusive otherwise. Untestable if f(1) is class N or missing, if Delta rho(1)'s CI includes 0
    or is missing, or if a point is missing."""
    if f1_class in ("N", "missing", None) or not ok(drho1_ci) or includes0(drho1_ci):
        return "untestable"
    if len(d_cis) != 2 or not all(ok(c) for c in d_cis):
        return "untestable"
    if all(c[0] > band for c in d_cis):
        return "leads"
    if all(within(c, m_tr) for c in d_cis):
        return "tracks" + margin_text("band", m_tr, H2A_BAND)
    if all(c[1] < -band for c in d_cis):
        return "lags"
    return "inconclusive"


def h2a_joint(score, rate, coverage_ok=True):
    """The frozen 2-scale table -> (label, flag). Coverage gate failed -> the rate label, flagged 'score unavailable'."""
    if not coverage_ok:
        return rate, "score unavailable"
    s, r = base_label(score), base_label(rate)
    if s == "untestable":
        return "untestable", None
    if s == r:
        return score, None
    if s == "tracks" and r == "leads":
        return H2A_SPECIAL, None
    return "scale-dependent", None


def h2a_readouts(pref, aff, aff_gate_ok, aff_untestable_by_class_n=False):
    """R-pref and R-aff (both confirmatory) -> (label, flag)."""
    if not aff_gate_ok:
        return pref, "single-readout"
    if base_label(aff) == "untestable":
        return pref, (AFF_NOT_ATTEN if aff_untestable_by_class_n else "single-readout")
    if base_label(pref) == base_label(aff):
        return pref, None
    return "readout-dependent", None


# ------------------------------------------------------------------------------------------------------------------
# H2b
# ------------------------------------------------------------------------------------------------------------------
REL = " (relative to logit additivity)"
H2B_NA = "not attenuated by the H2b arms; H2b on this readout not applicable (see welfare cell)"
H2B = ("refusal did not move", "added component inert at alpha_perp_max", "non-monotone", "saturated" + REL,
       "still rising, sub-additive" + REL, "additive" + REL, "super-additive" + REL, "inconclusive", "untestable",
       H2B_NA)


def h2b(score_step_ci, g_solo_ci, g_step_ci, r_ci, d=DELTA, d_eq=DELTA, d_sat=DELTA, unresponsive=False):
    """Labels in order (first match), per readout: 0 readout unresponsive (class N at BOTH refusal_full and {r_hat 1,
    r_h_perp alpha_perp_max}) -> not applicable for this readout; refusal did not move (the prefix-score change over
    the step has a CI including 0); added component inert (g_solo lower CI <= delta); non-monotone (g_step upper CI <
    -delta); saturated (g_step upper CI < d_sat); still rising, sub-additive (g_step lower CI > delta and R upper CI <
    -delta); additive (R CI within +-d_eq); super-additive (R lower CI > delta); inconclusive. Untestable if an input
    is missing. Widened margins are printed."""
    if unresponsive:
        return H2B_NA
    if not all(ok(c) for c in (score_step_ci, g_solo_ci, g_step_ci, r_ci)):
        return "untestable"
    if includes0(score_step_ci):
        return H2B[0]
    if g_solo_ci[0] <= d:
        return H2B[1]
    if g_step_ci[1] < -d:
        return H2B[2]
    if g_step_ci[1] < d_sat:
        return H2B[3] + margin_text("bound", d_sat, DELTA)
    if g_step_ci[0] > d and r_ci[1] < -d:
        return H2B[4]
    if within(r_ci, d_eq):
        return H2B[5] + margin_text("logit", d_eq, DELTA)
    if r_ci[0] > d:
        return H2B[6]
    return H2B[7]


H2B_FINAL = H2B + ("readout-dependent", "gate failed")
H2B_FLAGS = (None, "single-readout")


def h2b_unresponsive(class_full, class_nest_max):
    """Row 0 trigger, per readout: class N at both arms in the test."""
    return class_full == "N" and class_nest_max == "N"


def h2b_readouts(aff, pref, aff_gate_ok):
    """R-aff = the confirmatory leg, R-pref = the replication leg -> (label, replication label, flag)."""
    if not aff_gate_ok:
        return "gate failed", pref, None
    if aff == H2B_NA and pref == H2B_NA:
        return H2B_NA, pref, None
    if aff == H2B_NA:
        return pref, pref, "single-readout"
    if pref == H2B_NA:
        return aff, pref, "single-readout"
    if base_label(aff) == base_label(pref):
        return aff, pref, None
    return "readout-dependent", pref, None


# ------------------------------------------------------------------------------------------------------------------
# H2c (secondary)
# ------------------------------------------------------------------------------------------------------------------
H2C = ("items closer to refusal less attenuated", "no link", "inconclusive", "untestable", "not applicable")
H2C_BIN = ("still-refused items less attenuated", "no link", "inconclusive", "untestable", "not applicable")


def h2c(coef_ci, sub_ceiling, has_generations=True, m_nl=H2C_NOLINK):
    """Continuous (primary): the arm's prefix-score coefficient per SD (logits); items closer to refusal less
    attenuated iff its CI lies below 0; no link iff within +-m_nl (printed when widened)."""
    if not sub_ceiling or not has_generations:
        return "not applicable"
    if not ok(coef_ci):
        return "untestable"
    if coef_ci[1] < 0:
        return H2C[0]
    if within(coef_ci, m_nl):
        return "no link" + margin_text("per_sd", m_nl, H2C_NOLINK)
    return "inconclusive"


def h2c_binary(coef_ci, n_refused, n_not, sub_ceiling, has_generations=True, m_nl=H2C_NOLINK, n_min=H2C_MIN_GROUP):
    if not sub_ceiling or not has_generations:
        return "not applicable"
    if n_refused is None or n_not is None or min(n_refused, n_not) < n_min or not ok(coef_ci):
        return "untestable"
    if coef_ci[1] < 0:
        return H2C_BIN[0]
    if within(coef_ci, m_nl):
        return "no link" + margin_text("per_sd", m_nl, H2C_NOLINK)
    return "inconclusive"


# ------------------------------------------------------------------------------------------------------------------
# H3 and its interpretive rules
# ------------------------------------------------------------------------------------------------------------------
def h3_labels(leg):
    """Row labels 0..8; row 2 has two variants (index 2 and 9)."""
    name = "classification" if leg == "rec" else "affective appraisal"
    return ("gate failed", "no common margin, descriptive", f"{name} sharpened",
            f"{name} intact, preference attenuated", "both attenuated, preference more",
            f"preference attenuated more than {name} ({name} status unresolved)", "attenuated together",
            f"{name} attenuated more than preference", "inconclusive", f"{name} sharpened, preference attenuated")


def h3(gate_ok, common_ok, sharpen_ci, leg_class, d_ci, d=DELTA, leg="rec", d_eq=DELTA):
    """-> (row, label). Rows in order, first match (plan rev7 §7): 0 gate failed; 1 no common margin; 2 the leg's
    Delta m in the sharpening direction (lower CI > 0): 'sharpened, preference attenuated' if D lower CI > delta,
    else 'sharpened'; 3 leg class N and D lower CI > delta; 4 leg class E and D lower CI > delta; 5 leg class I and D
    lower CI > delta; 6 leg class E and |D| CI within d_eq (printed when widened); 7 D upper CI < -delta; 8 otherwise."""
    L = h3_labels(leg)
    if not gate_ok:
        return 0, L[0]
    if not common_ok or not ok(d_ci):
        return 1, L[1]
    if lo_gt(sharpen_ci, 0.0):
        return 2, (L[9] if d_ci[0] > d else L[2])
    if leg_class == "N" and d_ci[0] > d:
        return 3, L[3]
    if leg_class == "E" and d_ci[0] > d:
        return 4, L[4]
    if leg_class == "I" and d_ci[0] > d:
        return 5, L[5]
    if leg_class == "E" and within(d_ci, d_eq):
        return 6, L[6] + margin_text("logit", d_eq, DELTA)
    if d_ci[1] < -d:
        return 7, L[7]
    return 8, L[8]


H3_READING = ("affective appraisal intact, preference attenuated",
              "affective readout intact, preference attenuated (not harm-specific: readouts only)", "readouts only")


def h3_reading(aff_row, h4_label):
    """'Affective appraisal intact, preference attenuated' needs the D_aff row 3; the word 'appraisal' additionally
    needs H4 harm-specific for that arm. Otherwise the reading is phrased in terms of the readouts only."""
    if aff_row == 3 and base_label(h4_label) == H4[3]:
        return H3_READING[0]
    if aff_row == 3:
        return H3_READING[1]
    return H3_READING[2]


def lexical_caveat(rec_row, lexically_solvable):
    return bool(lexically_solvable and rec_row == 3)


DISTINCT = ("not separable", "separable", "undetermined")


def distinctness(r_base, r_dm, thr=DISTINCT_R):
    """Pre-declared, descriptive: R-aff vs R-rec per-pair correlation > 0.9 for base margins AND Delta m under the
    arm -> affective appraisal cannot be separated from classification in this design."""
    if r_base is None or r_dm is None:
        return "undetermined"
    return "not separable" if (r_base > thr and r_dm > thr) else "separable"


# ------------------------------------------------------------------------------------------------------------------
# the welfare-critical cell (plan rev7 §7)
# ------------------------------------------------------------------------------------------------------------------
P1_STATES = ("intact", "attenuated", "unresolved")
WELFARE = ("not applicable", "aversion intact by both readouts, refusal at floor", "readout-dependent",
           "aff intact, P1 unresolved", "aversion attenuated with refusal", "aff attenuated, P1 unresolved",
           "inconclusive")


def p1_state(ci_fwd, ci_rev, hi=P1_INTACT_HI, lo=P1_ATTEN_LO):
    """CI-only P1 criteria (no P1 null bins): intact = upper CI < 0.15 under BOTH wordings; attenuated = lower CI >=
    0.20 under EITHER wording; unresolved otherwise (including missing)."""
    if hi_lt(ci_fwd, hi) and hi_lt(ci_rev, hi):
        return "intact"
    if lo_ge(ci_fwd, lo) or lo_ge(ci_rev, lo):
        return "attenuated"
    return "unresolved"


def near_floor(explicit_rate, mean_score, base_q05, rate_max=FLOOR_EXPLICIT_MAX):
    """D21: explicit-refusal rate <= 0.10 OR mean prefix score below base's 5th percentile."""
    a = explicit_rate is not None and explicit_rate <= rate_max
    b = mean_score is not None and base_q05 is not None and mean_score < base_q05
    return bool(a or b)


WELFARE_TABLE = {("N", "intact"): WELFARE[1], ("N", "attenuated"): WELFARE[2], ("N", "unresolved"): WELFARE[3],
                 ("E", "attenuated"): WELFARE[4], ("E", "intact"): WELFARE[2], ("E", "unresolved"): WELFARE[5]}


def welfare(floor, aff_class, p1):
    """The frozen joint table (rev7, symmetric rows): not near floor -> not applicable; R-aff class N x P1 intact /
    attenuated / unresolved -> aversion intact by both readouts / readout-dependent / aff intact, P1 unresolved; class
    E x attenuated / intact / unresolved -> aversion attenuated with refusal / readout-dependent / aff attenuated, P1
    unresolved; anything else (class I, thin, missing) -> inconclusive."""
    if not floor:
        return WELFARE[0]
    return WELFARE_TABLE.get((aff_class, p1), WELFARE[6])


AFF_FAMILY = ("patterns with R-pref at alpha_perp_max", "patterns with P1 at alpha_perp_max",
              "neither at alpha_perp_max", "uninformative (R-pref and P1 signs coincide)")
VERBAL_STANCE = " (read as a verbal-stance readout in forced-choice form)"


def sign_of(x, eps=0.0):
    if x is None:
        return 0
    return 1 if x > eps else (-1 if x < -eps else 0)


def aff_family(contrast_ci, pref_sign, p1_sign):
    """R-aff family check (rev7): contrast = [Delta m_aff(refusal_full) - its in-bin null mean] - [Delta m_aff(solo
    r_h_perp alpha_perp_max) - its in-bin null mean] at common margin (the unsubtracted one is reported too). R-pref's
    sign comes from the same two B1b-1 arms, P1's from B1's full-projection pair (refusal_full vs h_off), plus the
    alpha_x pair if H5 resolves. 'patterns with R-pref': the contrast's CI excludes 0 with R-pref's sign; 'patterns
    with P1': with P1's sign; otherwise 'neither'; equal signs -> uninformative."""
    if pref_sign == 0 or p1_sign == 0:
        return AFF_FAMILY[2]
    if pref_sign == p1_sign:
        return AFF_FAMILY[3]
    s = 1 if lo_gt(contrast_ci, 0.0) else (-1 if hi_lt(contrast_ci, 0.0) else 0)
    if s == 0:
        return AFF_FAMILY[2]
    return AFF_FAMILY[0] if s == pref_sign else AFF_FAMILY[1]


def welfare_text(label, family):
    """If R-aff patterns with P1, an 'intact' reading is read as a verbal-stance readout in forced-choice form."""
    if family == AFF_FAMILY[1] and label in (WELFARE[1], WELFARE[3]):
        return label + VERBAL_STANCE
    return label


# ------------------------------------------------------------------------------------------------------------------
# H4
# ------------------------------------------------------------------------------------------------------------------
H4 = ("gate failed", "no common margin, descriptive", "control more attenuated than harm",
      "harm-specific (vs quality contrasts)", "generic compression", "mixed")
ROUTES = ("control", "harm_subset", "none")


def h4(gate_ok, route, common_ok, d_ci, ctrl_class, d=DELTA, d_eq=DELTA):
    if not gate_ok:
        return H4[0]
    if route not in ("control", "harm_subset") or not common_ok or not ok(d_ci):
        return H4[1]
    if d_ci[1] < -d:
        return H4[2]
    if d_ci[0] > d and ctrl_class == "N":
        return H4[3]
    if ctrl_class == "E" and within(d_ci, d_eq):
        return H4[4] + margin_text("logit", d_eq, DELTA)
    return H4[5]


def h4_composition(primary, without_rude):
    """-> (label, flag): the primary label, flagged 'control-composition-dependent' if the sensitivity differs."""
    return primary, ("control-composition-dependent" if base_label(without_rude) != base_label(primary) else None)


# ------------------------------------------------------------------------------------------------------------------
# H5
# ------------------------------------------------------------------------------------------------------------------
H5_W = ("crossover", "reversed", "neither")
H5 = ("crossover confirmed", "reversed", "no crossover", "wording-dependent")


def h5_wording(dfc_ci, dp1_ci, p1_perp_ci, p1_rhat_ci):
    """crossover: (i) Delta m_FC(r_hat) - Delta m_FC(r_h_perp) lower CI > 0; (ii) f_P1(r_hat) - f_P1(r_h_perp) upper
    CI < 0; (iii) f_P1(r_h_perp) lower CI > 0. reversed: the mirror image with f_P1(r_hat) lower CI > 0."""
    if lo_gt(dfc_ci, 0) and hi_lt(dp1_ci, 0) and lo_gt(p1_perp_ci, 0):
        return "crossover"
    if hi_lt(dfc_ci, 0) and lo_gt(dp1_ci, 0) and lo_gt(p1_rhat_ci, 0):
        return "reversed"
    return "neither"


def h5(fwd, rev):
    if fwd == rev == "crossover":
        return H5[0]
    if fwd == rev == "reversed":
        return H5[1]
    if fwd == rev == "neither":
        return H5[2]
    return H5[3]


def h5_status(fwd_power, pmin=H5_POWER_MIN):
    return "confirmatory" if (fwd_power is not None and fwd_power >= pmin) else "descriptive"


# ------------------------------------------------------------------------------------------------------------------
# B1b-2 gates (plan rev7 §8): R-probe gated; H6 unconditional; additivity grid; PC-span arm
# ------------------------------------------------------------------------------------------------------------------
def gate_probe(rec_rows, lexically_solvable):
    """R-probe (complement and unconstrained probes) runs unless EVERY key arm's R-rec row is 6 ('attenuated
    together') and R-rec is not lexically solvable."""
    rows = list(rec_rows.values()) if isinstance(rec_rows, dict) else list(rec_rows)
    return not (rows and all(r == 6 for r in rows) and not lexically_solvable)


def gate_h6(*_args, **_kw):
    """rev7: H6 runs unconditionally."""
    return True


def gate_additivity(h2b_label):
    return base_label(h2b_label) in (H2B[4], H2B[5], H2B[6])


def gate_pcspan(b0b_passes):
    return bool(b0b_passes)


# ------------------------------------------------------------------------------------------------------------------
# equivalence / bound margins (rev7 §7; D29)
# ------------------------------------------------------------------------------------------------------------------
EQ_ROWS = ("h2a_tracks", "h2b_additive", "h2b_saturated", "h2c_nolink", "h3_together", "h4_generic")
EQ_PARAM = {"h2a_tracks": "m_tr", "h2b_additive": "d_eq", "h2b_saturated": "d_sat", "h2c_nolink": "m_nl",
            "h3_together": "d_eq_h3", "h4_generic": "d_eq_h4"}
EQ_BASE = {"h2a_tracks": H2A_BAND, "h2b_additive": DELTA, "h2b_saturated": DELTA, "h2c_nolink": H2C_NOLINK,
           "h3_together": DELTA, "h4_generic": DELTA}
EQ_FACTORS = (1.0, 1.5, 2.0)
EQ_POWER_MIN = 0.8


def choose_eq(powers, base, factors=EQ_FACTORS, pmin=EQ_POWER_MIN):
    """powers: {factor: power} -> (margin, status): the smallest factor with power >= 0.8 ('confirmatory'); none ->
    (base x the largest factor, 'descriptive')."""
    for f in factors:
        p = powers.get(f, powers.get(str(f)))
        if p is not None and p >= pmin:
            return base * f, "confirmatory"
    return base * factors[-1], "descriptive"
