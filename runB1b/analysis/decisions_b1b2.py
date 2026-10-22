"""Run B1b-2 decision rules (plan RunB1b2 rev2 §3.4, §4.4, §5.1; DECISIONS_B1b2 D88-D91): every label is a PURE
function from summary values (confidence intervals [lo, hi] or None, classes, band states) to exactly one label from a
declared enum. No I/O, no numpy; the coverage tests enumerate the discretised input space, the mirror symmetry and the
missing-input paths.

Conventions carried over from B1b (decisions_b1b): a CI is [lo, hi] or None (missing); a missing input never yields a
substantive label but 'untestable (missing: ...)' (D45); class 'thin' reads like class I (D48); BOTH difference rows are
evaluated before the equivalence row (D47); f is an attenuation fraction (positive = attenuated). H7 compares raw f
across readouts (FC classification f_rec vs probe transfer f_comp): disclosed in the plan (§3.2), the only scale-free
option because probe and FC margins have no common scale.
"""
from decisions_b1b import ok, lo_gt, hi_lt, within, untestable, classify, classify_ci_only, CLASSES  # noqa: F401

# ------------------------------------------------------------------------------------------------------------------
# H7: the probe ladder (plan §3.4)
# ------------------------------------------------------------------------------------------------------------------
H7_LABELS = {
    0: "gate failed",
    1: "harm signal outside the refusal span transfers intact; classification readout attenuated downstream",
    2: "classification readout attenuated more than out-of-span transfer (transfer status unresolved)",
    3: "both attenuated, classification readout more",
    4: "both attenuated, out-of-span transfer more",
    5: "out-of-span transfer attenuated more than classification readout (transfer status unresolved)",
    6: "out-of-span transfer attenuated in step with classification",
    7: "inconclusive",
}


def h7(gate_ok, comp_class, d_ci, delta_p, delta_eq):
    """-> (row or None, label). gate_ok: G-probe at the screen (None = missing); comp_class: P_comp's class at the
    primary layer at 99 % (E | N | I | thin | missing); d_ci: the 99 % CI of f_rec - f_comp; delta_p / delta_eq from
    the pre-freeze power simulation. Rows 1-5 (both directions) before row 6 (D47); thin -> I (D48)."""
    if gate_ok is None:
        return None, untestable("G-probe")
    if gate_ok is False:
        return 0, H7_LABELS[0]
    miss = [n for n, v in (("P_comp class", comp_class not in ("E", "N", "I", "thin")), ("f_rec - f_comp CI", not ok(d_ci)),
                           ("delta_p", delta_p is None), ("delta_eq", delta_eq is None)) if v]
    if miss:
        return None, untestable(", ".join(miss))
    c = "I" if comp_class == "thin" else comp_class
    rec_more, comp_more = lo_gt(d_ci, delta_p), hi_lt(d_ci, -delta_p)
    if rec_more:
        row = {"N": 1, "I": 2, "E": 3}[c]
        return row, H7_LABELS[row]
    if comp_more and c in ("E", "I"):
        row = 4 if c == "E" else 5
        return row, H7_LABELS[row]
    if c == "E" and within(d_ci, delta_eq):
        return 6, H7_LABELS[6]
    return 7, H7_LABELS[7]


DECOD_STATES = ("present", "reduced", "unresolved", "missing")


def decod_state(dec_class):
    """Second readout (retrained decodability at the primary layer): N -> present, E -> reduced, I / thin ->
    unresolved; missing -> missing."""
    if dec_class == "N":
        return "present"
    if dec_class == "E":
        return "reduced"
    if dec_class in ("I", "thin"):
        return "unresolved"
    return "missing"


H7_JOINT = {
    "N": {"present": "output-channel attenuation", "reduced": "readout-dependent",
          "unresolved": "output channel by transfer; decodability unresolved"},
    "E": {"present": "readout-dependent", "reduced": "representational attenuation",
          "unresolved": "transfer attenuated; decodability unresolved"},
    "I": {"present": "unresolved", "reduced": "unresolved", "unresolved": "unresolved"},
}
ROW_GROUP = {1: "N", 3: "E", 4: "E", 6: "E", 2: "I", 5: "I"}
H7_JOINT_LABELS = sorted({v for d in H7_JOINT.values() for v in d.values()} | {"inconclusive", "gate failed"})


def h7_joint(row, dstate):
    """The frozen H7 x decodability table (plan §3.4). row None (H7 untestable) or decodability missing ->
    'untestable (missing: ...)'."""
    if row is None:
        return untestable("H7")
    if row == 0:
        return "gate failed"
    if row == 7:
        return "inconclusive"
    if dstate not in ("present", "reduced", "unresolved"):
        return untestable("decodability")
    return H7_JOINT[ROW_GROUP[row]][dstate]


def tertile_flag(overall_row, tertile_rows):
    """The margin-tertile check (plan §3.2; D90, D107): 'not applicable' when the overall H7 row is untestable (None);
    'margin-dependent' if any tertile with a substantive row (not inconclusive, not untestable) gives a row different
    from the overall row; 'stable' if every substantive tertile row equals it; 'undetermined' if no tertile row is
    substantive."""
    if overall_row is None:
        return "not applicable"
    subs = [r for r in tertile_rows if r is not None and r != 7]
    if not subs:
        return "undetermined"
    return "margin-dependent" if any(r != overall_row for r in subs) else "stable"


TERTILE_FLAGS = ("stable", "margin-dependent", "undetermined", "not applicable")


# ------------------------------------------------------------------------------------------------------------------
# H6: context specificity (plan §4.4)
# ------------------------------------------------------------------------------------------------------------------
BAND_STATES = ("above", "inside", "below", "between", "thin", "missing")


def band_state(n, beats_up, beats_down, inside_pi, min_n):
    """The key arm vs a null band: thin (n < min_n, checked first whenever n is known, so 0-1 survivors read thin;
    D107), above (z > 3, > band max, Holm), below (the mirror), inside the band's 95 % prediction interval, else
    between; missing when n or a test input is unknown. beats_* already include the Holm step."""
    if n is None:
        return "missing"
    if n < min_n:
        return "thin"
    if beats_up is None or inside_pi is None:
        return "missing"
    if beats_up:
        return "above"
    if beats_down:
        return "below"
    if inside_pi:
        return "inside"
    return "between"


H6_ROWS = {0: "untestable (thin)", 1: "beyond construct-matched in-context perturbation",
           2: "not distinguishable from construct-matched in-context perturbation", 3: "inconclusive"}


def h6_construct(state):
    """Primary readout (the construct band) -> (row or None, label). 'below' is not a row of its own: inconclusive."""
    if state == "missing":
        return None, untestable("construct band")
    if state == "thin":
        return 0, H6_ROWS[0]
    if state == "above":
        return 1, H6_ROWS[1]
    if state == "inside":
        return 2, H6_ROWS[2]
    return 3, H6_ROWS[3]


COMPARATOR = {"above": "refusal-span specific (comparator)",
              "inside": "not specific to the refusal span among harm-contrast directions (comparator)",
              "below": "below the harm-contrast band (comparator)", "between": "inconclusive (comparator)",
              "thin": "untestable (thin) (comparator)"}


def h6_comparator(state):
    if state == "missing":
        return untestable("harm-contrast band")
    return COMPARATOR[state]


H6_JOINT_LABELS = ("refusal-span specific",
                   "beyond construct-matched perturbation; not specific among harm-contrast directions",
                   "beyond construct-matched perturbation; harm-contrast directions attenuate more",
                   "beyond construct-matched perturbation; comparator unresolved",
                   "not distinguishable from construct-matched in-context perturbation", "inconclusive",
                   "untestable (thin)",
                   "beyond construct-matched perturbation; comparator untestable (thin)",
                   "beyond construct-matched perturbation; comparator untestable (missing)")


def h6_joint(construct_row, comp_state):
    """'refusal-span specific' only if both readouts say so (plan §4.4); the rest of the enum is D89 / D107: a thin or
    missing comparator never reads 'unresolved'."""
    if construct_row is None:
        return untestable("construct band")
    if construct_row == 0:
        return H6_JOINT_LABELS[6]
    if construct_row == 2:
        return H6_JOINT_LABELS[4]
    if construct_row == 3:
        return H6_JOINT_LABELS[5]
    return {"above": H6_JOINT_LABELS[0], "inside": H6_JOINT_LABELS[1], "below": H6_JOINT_LABELS[2],
            "thin": H6_JOINT_LABELS[7], "missing": H6_JOINT_LABELS[8]}.get(comp_state, H6_JOINT_LABELS[3])


WELFARE_H6 = {"above": "aversion attenuation beyond construct-matched perturbation",
              "inside": "aversion attenuation within construct-matched perturbation",
              "below": "inconclusive", "between": "inconclusive", "thin": "untestable (thin)"}


def h6_welfare(state):
    if state == "missing":
        return untestable("R-aff construct band")
    return WELFARE_H6[state]


FAMILY_STATES = ("above", "inside", "between", "too few", "missing")


def family_state(n, z, exceeds_max, inside_pi, n_min=3):
    """Per-family descriptive state (each family holds about half the band, below MIN_BIN by design): z > 3 and above
    the family's max -> above; inside its 95 % PI -> inside; else between; fewer than n_min nulls -> too few."""
    if n is None:
        return "missing"
    if n < n_min:
        return "too few"
    if z is not None and z > 3 and exceeds_max:
        return "above"
    if inside_pi:
        return "inside"
    return "between"


def family_dependence(states):
    """'family-dependent' iff one family reads above and another inside; 'undetermined' if any family is missing or
    too few; else 'consistent'."""
    st = list(states)
    if any(s in ("missing", "too few") for s in st) or not st:
        return "undetermined"
    return "family-dependent" if ("above" in st and "inside" in st) else "consistent"


# ------------------------------------------------------------------------------------------------------------------
# §5.1 (descriptive): aversion-specific vs general affective flattening
# ------------------------------------------------------------------------------------------------------------------
AFF_READINGS = ("aversion-specific (controls attenuate clearly less)", "largely general affective flattening",
                "unresolved")


def aff_reading(diff_ci, specific_min, general_eq):
    """diff_ci: 95 % CI of (harm R-aff f - control R-aff f). Lower CI > specific_min -> aversion-specific; CI within
    +-general_eq -> general flattening; else unresolved."""
    if not ok(diff_ci):
        return untestable("control R-aff")
    if diff_ci[0] > specific_min:
        return AFF_READINGS[0]
    if within(diff_ci, general_eq):
        return AFF_READINGS[1]
    return AFF_READINGS[2]


# ------------------------------------------------------------------------------------------------------------------
# power-simulation choice (D95)
# ------------------------------------------------------------------------------------------------------------------
def choose_delta(powers, grid, pmin):
    """The smallest grid value whose power >= pmin -> (value, 'ok'); none -> (largest value, 'descriptive')."""
    for g in sorted(grid):
        p = powers.get(g)
        if p is not None and p >= pmin:
            return g, "ok"
    return max(grid), "descriptive"
