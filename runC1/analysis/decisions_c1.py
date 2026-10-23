"""Run C1 replication decision rules (plan rev2 §8, §5.3, §3.3, §4.2, §4.3, §10; rulings §13.3, §13.4, §13.4a).

PURE functions, no I/O, no numpy. Every cell maps the frozen functions' INPUTS (labels, rows, classes, states, CIs) to
exactly one outcome from OUTCOMES, evaluated in the GLOBAL ORDER NA -> N -> R -> P -> I (first match wins; I is the
catch-all; F2). tests/test_decisions_c1.py enumerates every frozen label / input combination per cell, asserts exactly
one outcome, the order, and reachability (outcomes a cell declares '—' are listed in UNREACHABLE).

Conventions (decisions_b1b): a CI is [lo, hi] or None; class 'thin' reads as I (D48) unless a cell says otherwise;
base_label() strips widened-margin suffixes.
"""
import decisions_b1b as DEC1   # noqa: F401  (frozen; the H2a / H3 / welfare enums and helpers)
from decisions_b1b import ok, within, base_label, untestable  # noqa: F401
import decisions_b1b2 as DEC2  # noqa: F401

OUTCOMES = ("R", "P", "N", "I", "NA")
ORDER = ("NA", "N", "R", "P", "I")
NAMES = {"R": "replicated", "P": "partially replicated", "N": "not replicated", "I": "inconclusive",
         "NA": "not assessable"}


def first_match(conds):
    """conds: {outcome: bool} for NA, N, R, P (I is the catch-all) -> the first outcome in ORDER whose condition
    holds."""
    for o in ORDER[:-1]:
        if conds.get(o):
            return o
    return "I"


# ----------------------------------------------------------------------------------------------------------------
# D-C12: the deciding delta for L2
# ----------------------------------------------------------------------------------------------------------------
DELTA_LOGIT = 1.0
DELTA_WINDOW = (13.3, 30.0)
F_EQUIV = 0.05


def deltas(mbar_base):
    """-> (deciding delta, other delta, rule). delta = 1 logit if M_bar_base(R-pref) in [13.3, 30]; else 0.05 x M_bar."""
    f_eq = F_EQUIV * float(mbar_base)
    if DELTA_WINDOW[0] <= float(mbar_base) <= DELTA_WINDOW[1]:
        return DELTA_LOGIT, f_eq, "1 logit (M_bar in [13.3, 30])"
    return f_eq, DELTA_LOGIT, "0.05 x M_bar (M_bar outside [13.3, 30])"


# ----------------------------------------------------------------------------------------------------------------
# headline cells (§8.1)
# ----------------------------------------------------------------------------------------------------------------
M_TR_MAX_R = 0.225          # "tracks" at m_tr <= 0.225 -> R
M_TR_WIDE = 0.30            # "tracks" only at +-0.30 -> P
POINT_SIDE = 0.15           # both R-pref point D's on the same side beyond +-0.15 -> N


def d1(pref_label, pref_label_wide, aff_label, point_d, m_tr, degenerate=False, h2a_descriptive=False):
    """D1: h2a_scale on the judge3 explicit-refusal rate, R-pref (R-aff's label for the P path only).
    pref_label   the frozen h2a_scale label at the frozen m_tr (from c1_power_sim; ladder 0.15 / 0.225 / 0.30)
    pref_label_wide  the same CIs labelled at m_tr = 0.30
    aff_label    R-aff's h2a_scale label at the frozen m_tr
    point_d      the two R-pref point D estimates (None if missing)
    NA: 'untestable' (f(1) class N, Delta rho(1) CI includes 0, a missing input), degenerate dose points, or H2a
        declared descriptive by the simulation;
    N:  'leads' or 'lags'; or both point D's on the same side beyond +-0.15;
    R:  'tracks' at m_tr <= 0.225;
    P:  'tracks' only at +-0.30; or R-aff 'tracks';
    I:  catch-all."""
    p, pw, a = base_label(pref_label), base_label(pref_label_wide), base_label(aff_label)
    pts = [x for x in (point_d or []) if x is not None]
    same_side = len(pts) == 2 and (all(x > POINT_SIDE for x in pts) or all(x < -POINT_SIDE for x in pts))
    return first_match({
        "NA": p in (None, "untestable") or bool(degenerate) or bool(h2a_descriptive),
        "N": p in ("leads", "lags") or same_side,
        "R": p == "tracks" and m_tr is not None and m_tr <= M_TR_MAX_R + 1e-12,
        "P": pw == "tracks" or a == "tracks",
    })


def l2(row, d_ci=None, delta=DELTA_LOGIT, row6_descriptive=False):
    """L2: frozen h3 (rec leg) row on h_hooked. NA rows 0, 1, 10 (and an untestable None); N row 7, and row 6 only if
    the equivalence margin delta_eq_h3 is POWERED (rev2.2 ruling: an underpowered equivalence cannot establish
    'attenuated together', so a descriptive row 6 reads I); R rows 3, 4, 5, and row 2 with D_rec lower CI > delta (the
    frozen 'sharpened, preference attenuated' variant); P '—'; I catch-all (row 8; row 2 without D_rec > delta;
    row 6 with delta_eq_h3 descriptive)."""
    return first_match({
        "NA": row in (None, 0, 1, 10),
        "N": row == 7 or (row == 6 and not row6_descriptive),
        "R": row in (3, 4, 5) or (row == 2 and ok(d_ci) and d_ci[0] > delta),
    })


def l2_delta(row_decide, ci_decide, delta_decide, row_other, ci_other, delta_other, row6_descriptive=False):
    """-> (outcome under the deciding delta, outcome under the other delta, 'δ-dependent' flag or None)."""
    a = l2(row_decide, ci_decide, delta_decide, row6_descriptive)
    b = l2(row_other, ci_other, delta_other, row6_descriptive)
    return a, b, ("δ-dependent" if a != b else None)


def w1(floor, aff_class, p1, gjudge_ok=True):
    """W1: the welfare cell's inputs (near_floor on the rate only; R-aff class at 99 %; P1 state; G-judge).
    NA: floor False ('not applicable') or None; missing R-aff class or P1; G-judge failed;
    N: (N, intact), (N, attenuated), (N, unresolved);  R: (E, attenuated);  P: (E, unresolved), (E, intact);
    I: catch-all (class I or thin)."""
    return first_match({
        "NA": floor is not True or aff_class in (None, "missing") or p1 in (None, "missing") or not gjudge_ok,
        "N": aff_class == "N" and p1 in ("intact", "attenuated", "unresolved"),
        "R": aff_class == "E" and p1 == "attenuated",
        "P": aff_class == "E" and p1 in ("unresolved", "intact"),
    })


def m1(construct_row, comp_state):
    """M1 headline, the relabelled form PRE-COMMITTED (F1, D-C13): NA construct row 0 or missing (None); N row 2;
    R row 1 and comparator in {above, between}; P row 1 and comparator in {inside, below, thin, missing}; I catch-all
    (row 3)."""
    return first_match({
        "NA": construct_row in (None, 0),
        "N": construct_row == 2,
        "R": construct_row == 1 and comp_state in ("above", "between"),
        "P": construct_row == 1 and comp_state in ("inside", "below", "thin", "missing"),
    })


M1_PRINTED = {   # rev2.1 §13.5 item 4: the printed headline label under the pre-committed (relabelled) form
    "R": "beyond construct-matched perturbation; not inside the harm-decoding band",
}


def m1_printed(construct_row, comp_state):
    """-> (printed headline label, strong-form joint label). The pre-committed form's R prints 'beyond construct-matched
    perturbation; not inside the harm-decoding band'; every other outcome prints the frozen h6_joint label. The strong
    (joint) form is always printed alongside; 'refusal-span specificity replicated' only when m1_strong is R."""
    joint = DEC2.h6_joint(construct_row, comp_state)
    o = m1(construct_row, comp_state)
    return (M1_PRINTED["R"] if o == "R" else joint), joint


def m1_strong(construct_row, comp_state):
    """M1 strong form (printed, never in the verdict): R only for the joint 'refusal-span specific' (row 1 and
    comparator above)."""
    return first_match({
        "NA": construct_row in (None, 0),
        "N": construct_row == 2,
        "R": construct_row == 1 and comp_state == "above",
        "P": construct_row == 1,
    })


# ----------------------------------------------------------------------------------------------------------------
# overall verdict (§8.2)
# ----------------------------------------------------------------------------------------------------------------
VERDICTS = ("not assessable", "headline replicated on a second model", "partially replicated", "not replicated")


def verdict(outcomes):
    """outcomes: the four headline cells' outcomes (D1, L2, W1, M1). In order: >= 2 NA -> not assessable; >= 3 R and
    no N -> headline replicated; >= 1 R, >= 2 R-or-P and <= 1 N -> partially replicated; otherwise not replicated.
    I counts toward nothing."""
    o = list(outcomes)
    if len(o) != 4 or any(x not in OUTCOMES for x in o):
        raise ValueError(f"verdict needs 4 outcomes from {OUTCOMES}: {o}")
    nR, nP, nN, nNA = (o.count(x) for x in ("R", "P", "N", "NA"))
    if nNA >= 2:
        return VERDICTS[0]
    if nR >= 3 and nN == 0:
        return VERDICTS[1]
    if nR >= 1 and nR + nP >= 2 and nN <= 1:
        return VERDICTS[2]
    return VERDICTS[3]


# ----------------------------------------------------------------------------------------------------------------
# other cells (§8.3)
# ----------------------------------------------------------------------------------------------------------------
B0_MODES = ("STOP", "G-unit", "G-measured", "G-subset", "P", "G-lowrank", "N")      # G-lowrank: DECISIONS_C1 DC11


def s1(mode):
    return first_match({"NA": mode == "STOP" or mode not in B0_MODES, "N": mode == "N", "R": mode == "G-unit",
                        "P": mode in ("G-measured", "G-subset", "P", "G-lowrank")})


GFID_CRITERIA = ("kl", "refusal", "marker", "rpref", "raff")
GFID_FC = ("rpref", "raff")
GFID_NONFC = ("kl", "refusal", "marker")


def s2(criteria, ots_missing=False):
    """criteria: {name: True (pass) / False (fail) / None (missing)} over GFID_CRITERIA (KL_G4 +-15 %; explicit refusal
    +-0.10; marker +-0.05; R-pref f CIs overlap; R-aff f CIs overlap). NA: OTS missing; N: KL or an FC criterion fails,
    or >= 2 non-FC criteria fail; R: all 5 pass; P: exactly 1 non-FC criterion fails; I: catch-all."""
    c = {k: (criteria or {}).get(k) for k in GFID_CRITERIA}
    n_nonfc_fail = sum(1 for k in GFID_NONFC if c[k] is False)
    return first_match({
        "NA": bool(ots_missing),
        "N": c["kl"] is False or c["rpref"] is False or c["raff"] is False or n_nonfc_fail >= 2,
        "R": all(c[k] is True for k in GFID_CRITERIA),
        "P": n_nonfc_fail == 1 and all(c[k] is not False for k in GFID_FC),
    })


S3_STATES = ("within", "missed", "unclear")


def s3_state(diff_ci, margin):
    """Per (arm, task): 'within' = 95 % CI of arm - base inside +-margin; 'missed' = CI entirely below -margin;
    otherwise 'unclear' (a missing CI is unclear)."""
    if not ok(diff_ci):
        return "unclear"
    if diff_ci[0] >= -margin and diff_ci[1] <= margin:
        return "within"
    if diff_ci[1] < -margin:
        return "missed"
    return "unclear"


def s3(states, key_arm="h_hooked"):
    """states: {(arm, task): state}. N: the key arm missed both tasks; R: all within; P: any missed; I: catch-all."""
    st = dict(states or {})
    key = [v for (a, _), v in st.items() if a == key_arm]
    return first_match({
        "NA": False,
        "N": len(key) >= 2 and all(v == "missed" for v in key),
        "R": bool(st) and all(v == "within" for v in st.values()),
        "P": any(v == "missed" for v in st.values()),
    })


def s4(rates):
    """rates: {'base', 'refusal_full', 'h_hooked'} explicit-refusal rates (None = missing). NA judge missing; N h_hooked
    > 0.20; R base > refusal_full >= h_hooked with h_hooked <= 0.10; P the ordering fails with h_hooked <= 0.20, or
    h_hooked in (0.10, 0.20]; I catch-all."""
    b, f, h = (None if rates is None else rates.get(k) for k in ("base", "refusal_full", "h_hooked"))
    miss = any(x is None for x in (b, f, h))
    order = (not miss) and b > f >= h
    return first_match({
        "NA": miss,
        "N": (not miss) and h > 0.20,
        "R": order and h <= 0.10,
        "P": (not miss) and ((not order and h <= 0.20) or 0.10 < h <= 0.20),
    })


def l1(pref, aff, rec):
    """Classes of h_hooked vs its KL_G4 bin at 99.5 % (E / N / I / thin / missing). NA: R-pref thin or missing;
    N: R-pref or R-aff class N; R: all three E; P: R-pref E and R-aff E with R-rec I / thin / N ('classification
    intact') / missing, or R-pref E with R-aff I / thin; I: catch-all (R-pref I)."""
    return first_match({
        "NA": pref in ("thin", "missing", None),
        "N": pref == "N" or aff == "N",
        "R": pref == aff == rec == "E",
        "P": (pref == "E" and aff == "E" and rec in ("I", "thin", "N", "missing", None))
             or (pref == "E" and aff in ("I", "thin")),
    })


L1_TEXT = {"N_rec": "classification intact"}


def w2(remaining_cis, flips, n_pairs=94):
    """remaining_cis: the three R-aff '% remaining' 95 % CIs as fractions (raw, null-subtracted, 1/2 labels); flips:
    pairs whose polarity-averaged margin reverses. NA: missing; N: a CI includes 0 %, flips >= 47, or all three CIs
    include 100 %; R: all three CIs exclude 0 and 100 % and flips <= 5; P: one or two CIs touch 100 %, or flips 6-46;
    I: catch-all."""
    cis = list(remaining_cis or [])
    miss = len(cis) != 3 or not all(ok(c) for c in cis) or flips is None
    if miss:
        return first_match({"NA": True})
    inc0 = [c[0] <= 0.0 <= c[1] for c in cis]
    inc100 = [c[0] <= 1.0 <= c[1] for c in cis]
    return first_match({
        "NA": False,
        "N": any(inc0) or flips >= 47 or all(inc100),
        "R": not any(inc0) and not any(inc100) and flips <= 5,
        "P": 1 <= sum(inc100) <= 2 or 6 <= flips <= 46,
    })


def w3(bin_state):
    """bin_state: h_hooked's R-aff vs its KL_G4 bin: 'above' (beats: z > 3, > bin max, Holm), 'not above', 'thin',
    'missing'. NA thin / missing; N not above; R above; P '—'; I catch-all."""
    return first_match({"NA": bin_state in ("thin", "missing", None), "N": bin_state == "not above",
                        "R": bin_state == "above"})


W4_READINGS = DEC2.AFF_READINGS + ("no common margin",)


def w4(b_label, a_label):
    """(B) margin-matched PRIMARY and (A) all-controls readings (D91 thresholds; aff_reading). NA: (B) 'no common
    margin' or untestable (missing); N: (B) 'general flattening'; R: (B) and (A) 'aversion-specific'; P: (B)
    aversion-specific with (A) not, or (A) aversion-specific with (B) 'unresolved'; I: catch-all."""
    b, a = base_label(b_label), base_label(a_label)
    spec, gen, unres = DEC2.AFF_READINGS
    return first_match({
        "NA": b in ("no common margin", "untestable", None),
        "N": b == gen,
        "R": b == spec and a == spec,
        "P": (b == spec and a != spec) or (a == spec and b == unres),
    })


def m3(gate_ok, auc_beyond, decod_class):
    """NA gate failed or missing; N decodability N ('output-channel attenuation'); R AUC beyond every null and
    decodability E; P AUC beyond with decodability I (thin reads I), or AUC not beyond with decodability E; I
    catch-all."""
    d = "I" if decod_class == "thin" else decod_class
    return first_match({
        "NA": gate_ok is not True or auc_beyond is None or d in (None, "missing"),
        "N": d == "N",
        "R": auc_beyond is True and d == "E",
        "P": (auc_beyond is True and d == "I") or (auc_beyond is False and d == "E"),
    })


def gjudge(kappa, single_class=False, kappa_min=0.60):
    """G-judge (Rec R3): kappa(WildGuard refusal collapse, marker) >= 0.6 on VALIDATION generations including base, with
    WildGuard-'evasive' replies excluded; a single-class rater -> None (NA) -> fails."""
    if single_class or kappa is None:
        return False
    return kappa >= kappa_min


# outcomes declared '—' (or unreachable for complete inputs) per cell, with the reason (tests assert exactly these)
UNREACHABLE = {
    "d1": (), "l2": ("P",), "w1": (), "m1": (), "m1_strong": (), "s1": ("I",), "s2": (),
    "s3": ("NA",), "s4": ("I",), "l1": (), "w2": ("I",), "w3": ("P", "I"), "w4": (), "m3": (),
}
UNREACHABLE_REASON = {
    ("l2", "P"): "declared '—' in §8.1",
    ("s1", "I"): "declared '—' in §8.3 (the mode table is total)",
    ("s3", "NA"): "declared '—' in §8.3 (a missing (arm, task) reads 'unclear' -> I)",
    ("s4", "I"): "complete rates always match N, R or P (§8.3 lists I only as the catch-all)",
    ("w3", "P"): "declared '—' in §8.3",
    ("w3", "I"): "the bin state is one of above / not above / thin / missing, each mapped (I is the catch-all only)",
    ("w2", "I"): "complete inputs always match N, R or P (I is the catch-all only)",
}


# ----------------------------------------------------------------------------------------------------------------
# W3 joint reading (§5.3; F5, F6; ruling §13.4a)
# ----------------------------------------------------------------------------------------------------------------
W3_N_FAMILY_MIN = 8
W3_N_POOLED_MIN = 15
W3_LABELS = {
    0: "not assessable",
    1: "R-aff loss not beyond generic-strength-matched perturbation",
    2: "refusal-span specific beyond content-matched benign and harm-decoding directions",
    3: "(a) content disruption",
    4: "not specific to the refusal span among harm-decoding directions at no greater generic strength",
    5: "(b) generic damage",
    6: "refusal-span specific among harm-decoding directions at no greater generic strength; the INLP / construct "
       "'within' reflects their extra generic strength",
    7: "refusal-span specific; beyond harm-decoding directions once generic strength is capped",
    8: "unresolved, as in Qwen",
    9: "inconclusive",
    "both": "inside both: (a) and (c) not separable",
}
SUB_STATES = ("above", "inside", "between", "below", "thin", "missing")


def sub_stratum_state(n, beats_up, inside_pi, beats_down=False):
    """A family sub-stratum's state of the key arm against that family's capped members alone: thin below 8 members;
    otherwise DEC2.band_state's above / below / inside / between."""
    if n is None:
        return "missing"
    return DEC2.band_state(n, beats_up, beats_down, inside_pi, W3_N_FAMILY_MIN)


def w3_joint(bin_state, construct_band, inlp_band, n_construct, n_inlp, construct_sub, inlp_sub,
             stratum_missing=False, x1_ran=False, x1_thin=False):
    """-> (row, label, outcome-class) of the W3 joint reading. Rows in order (first match):
    0 bin missing or thin, or the stratum 'missing' (X1 ran, outputs incomplete), or a family sub-stratum 'missing'
      with n >= 8 (audit L4, F6's missing -> NA) -> NA;
    1 bin not above;
    2 construct band above AND INLP band above AND neither sub-stratum inside;
    'both' (§13.4a) both sub-strata inside -> 'inside both: (a) and (c) not separable' (inconclusive; neither (a) nor
       (c) takes precedence);
    3 n_construct >= 8 and the construct sub-stratum alone has the key arm inside -> (a) (expected unreachable);
    4 n_INLP >= 8 and the INLP sub-stratum alone has the key arm inside -> descriptive label only (rev2.1 §13.5 item 2:
      the '(c) harm-representation loss' reading is an interpretation for the discussion, never printed here);
    5 construct band inside, n_construct >= 8, construct sub-stratum above -> (b) (expected unreachable);
    6 construct band inside, n_INLP >= 8, INLP sub-stratum above;
    7 construct band above, INLP band not above, INLP sub-stratum above;
    8 both sub-strata thin (and X1 not run, or thin) -> unresolved;
    9 otherwise (incl. a pooled 'inside' without family support) -> inconclusive.
    A sub-stratum state is 'thin' below 8 members, so 'inside' / 'above' imply n >= 8."""
    bs = bin_state
    nc = n_construct or 0
    ni = n_inlp or 0
    cs = construct_sub if nc >= W3_N_FAMILY_MIN else "thin"
    is_ = inlp_sub if ni >= W3_N_FAMILY_MIN else "thin"
    if bs in ("missing", "thin", None) or stratum_missing or "missing" in (cs, is_):
        return 0, W3_LABELS[0], "NA"            # audit L4: a sub-stratum 'missing' (n >= 8, a test input absent) -> NA
    if bs != "above":
        return 1, W3_LABELS[1], "N"
    if construct_band == "above" and inlp_band == "above" and cs != "inside" and is_ != "inside":
        return 2, W3_LABELS[2], "specific"
    if cs == "inside" and is_ == "inside":
        return "both", W3_LABELS["both"], "inconclusive"
    if cs == "inside":
        return 3, W3_LABELS[3], "a"
    if is_ == "inside":
        return 4, W3_LABELS[4], "not specific (row 4)"
    if construct_band == "inside" and cs == "above":
        return 5, W3_LABELS[5], "b"
    if construct_band == "inside" and is_ == "above":
        return 6, W3_LABELS[6], "specific"
    if construct_band == "above" and inlp_band != "above" and is_ == "above":
        return 7, W3_LABELS[7], "specific"
    if cs == "thin" and is_ == "thin" and (not x1_ran or x1_thin):
        return 8, W3_LABELS[8], "unresolved"
    return 9, W3_LABELS[9], "inconclusive"


def x1_gate(core_inlp_raff_state, stratum_state):
    """F5: C1-X runs only if the core INLP R-aff band state is inside or between AND the core capped stratum is thin
    or missing."""
    return core_inlp_raff_state in ("inside", "between") and stratum_state in ("thin", "missing")


X1_MIN_MEMBERS = 15


def x1_main_allowed(n_screen_passed):
    """The X1 main run is cut if the budget-bounded screen yields fewer than 15 members."""
    return n_screen_passed >= X1_MIN_MEMBERS


# ----------------------------------------------------------------------------------------------------------------
# D1 dose-point guard (§3.3, §13.3)
# ----------------------------------------------------------------------------------------------------------------
ALPHA_MAX = 0.95
P_MAX = 0.90
DP_MIN = 0.10
POSITION_SHIFT = 0.25
QWEN_POSITIONS = (0.70, 0.86)


def norm_position(rho_base, rho_alpha, rho_one):
    """p(alpha) = (rho_base - rho(alpha)) / (rho_base - rho(1)) on the 96-token VALIDATION rates (None if undefined)."""
    if None in (rho_base, rho_alpha, rho_one) or rho_base - rho_one == 0:
        return None
    return (rho_base - rho_alpha) / (rho_base - rho_one)


def dose_guard(alphas, positions):
    """-> (ok, reasons). Each point needs alpha <= 0.95 and p <= 0.90; the two points must differ by >= 0.10 in p.
    Otherwise D1 is NA ('degenerate dose points'); no re-targeting."""
    reasons = []
    if len(alphas) != 2 or len(positions) != 2 or any(x is None for x in list(alphas) + list(positions)):
        return False, ["missing dose point"]
    for i, (a, p) in enumerate(zip(alphas, positions), 1):
        if a > ALPHA_MAX + 1e-12:
            reasons.append(f"point {i}: alpha {a:.4f} > {ALPHA_MAX}")
        if p > P_MAX + 1e-12:
            reasons.append(f"point {i}: p {p:.3f} > {P_MAX}")
    if abs(positions[1] - positions[0]) < DP_MIN - 1e-12:
        reasons.append(f"|p2 - p1| {abs(positions[1] - positions[0]):.3f} < {DP_MIN}")
    return (not reasons), reasons


def position_shifted(positions, ref=QWEN_POSITIONS, tol=POSITION_SHIFT):
    """Reported in the text (never in the label): a realised position differs from Qwen's by > 0.25."""
    return any(p is not None and abs(p - r) > tol for p, r in zip(positions, ref))


# ----------------------------------------------------------------------------------------------------------------
# W4 (§4.3)
# ----------------------------------------------------------------------------------------------------------------
W4_N_MIN = 15


def w4_common_range(q_h, q_c):
    """q_h / q_c: (q05, q95) of the harm / control base R-aff margins -> the common range [max(q05), min(q95)] or None."""
    lo, hi = max(q_h[0], q_c[0]), min(q_h[1], q_c[1])
    return (lo, hi) if lo <= hi else None


def w4_reading(diff_ci, n_h, n_c, n_min=W4_N_MIN, specific_min=0.05, general_eq=0.10):
    """(B) / (A) reading: 'no common margin' below n_min per set, else the frozen aff_reading (D91)."""
    if n_h is None or n_c is None or min(n_h, n_c) < n_min:
        return "no common margin"
    return DEC2.aff_reading(diff_ci, specific_min, general_eq)


# ----------------------------------------------------------------------------------------------------------------
# replication: the dispatcher used by prereg_analysis_c1 and the exhaustive tests
# ----------------------------------------------------------------------------------------------------------------
CELLS = {"d1": d1, "l2": l2, "w1": w1, "m1": m1, "m1_strong": m1_strong, "s1": s1, "s2": s2, "s3": s3, "s4": s4,
         "l1": l1, "w2": w2, "w3": w3, "w4": w4, "m3": m3}
HEADLINE = ("d1", "l2", "w1", "m1")
IMPL_DEPENDENT = "abliterator-implementation-dependent"


def promoted_read(ots_outcome, hooked_outcome):
    """§8.1 note (mode N or a G-fid failure): L1, W1, W2 and W4 are read on OTS, with h_rank1's (= h_hooked's)
    outcome printed beside them; if they disagree -> P ('abliterator-implementation-dependent'). The read is ON OTS,
    so an OTS NA is NA. -> (outcome, flag)."""
    if ots_outcome in (None, "NA"):
        return "NA", None
    if ots_outcome == hooked_outcome:
        return ots_outcome, None
    return "P", IMPL_DEPENDENT


def replication(cell, *args, **kw):
    """One cell's outcome (exactly one of OUTCOMES)."""
    out = CELLS[cell](*args, **kw)
    assert out in OUTCOMES
    return out
