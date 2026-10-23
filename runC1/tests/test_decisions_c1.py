"""§8 exhaustive tests (plan §11 '§8'): every frozen label / input combination per cell -> exactly one outcome, the
global NA -> N -> R -> P -> I order (checked against an independent spec of each column), reachability (except the
outcomes a cell declares '—'), the verdict over all 5^4 tuples, and w3_joint per family incl. 'missing' and the
§13.4a 'inside both' row."""
import itertools

import pytest

import decisions_c1 as DC
import decisions_b1b as DEC1
import decisions_b1b2 as DEC2

ORDER = DC.ORDER


def spec_first(cols):
    """cols: {outcome: bool} (the plan table's columns, independently written) -> first in NA, N, R, P, else I."""
    for o in ORDER[:-1]:
        if cols.get(o):
            return o
    return "I"


def check_cell(name, inputs, fn, spec):
    seen = set()
    for args in inputs:
        out = fn(*args)
        assert out in DC.OUTCOMES, (name, args, out)
        exp = spec_first(spec(*args))
        assert out == exp, (name, args, out, exp)
        seen.add(out)
    unreach = set(DC.UNREACHABLE[name])
    assert seen == set(DC.OUTCOMES) - unreach, (name, sorted(seen), sorted(unreach))
    return seen


H2A = ["leads", "tracks", "tracks (within ±0.225)", "tracks (within ±0.3)", "lags", "inconclusive", "untestable",
       "untestable (missing: fcx/R-pref/rhat_m1)", None]
PTS = [(0.2, 0.3), (-0.2, -0.3), (0.2, -0.2), (0.0, 0.01), (None, None), (0.1, 0.2)]


def test_d1_exhaustive():
    inputs = [(p, pw, a, pt, m, dg, ds) for p in H2A for pw in H2A for a in H2A[:7] for pt in PTS
              for m in (0.15, 0.225, 0.30) for dg in (False, True) for ds in (False, True)]

    def spec(p, pw, a, pt, m, dg, ds):
        bp, bw, ba = (DEC1.base_label(x) for x in (p, pw, a))
        same = pt[0] is not None and ((pt[0] > .15 and pt[1] > .15) or (pt[0] < -.15 and pt[1] < -.15))
        return {"NA": bp in (None, "untestable") or dg or ds, "N": bp in ("leads", "lags") or same,
                "R": bp == "tracks" and m <= 0.225, "P": bw == "tracks" or ba == "tracks"}
    check_cell("d1", inputs, DC.d1, spec)
    # the rev1 overlap: R-pref inconclusive + R-aff tracks + both points beyond +0.15 -> N (global order)
    assert DC.d1("inconclusive", "inconclusive", "tracks", (0.2, 0.3), 0.225) == "N"


def test_l2_exhaustive():
    rows = [None, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    cis = [None, [1.5, 3.0], [0.5, 2.0], [-0.5, 0.5]]
    inputs = [(r, c, d, r6) for r in rows for c in cis for d in (1.0, 0.67) for r6 in (False, True)]

    def spec(r, c, d, r6):
        return {"NA": r in (None, 0, 1, 10), "N": r == 7 or (r == 6 and not r6),
                "R": r in (3, 4, 5) or (r == 2 and c is not None and c[0] > d)}
    check_cell("l2", inputs, DC.l2, spec)
    # rev2.2 ruling: an underpowered (descriptive) delta_eq_h3 makes row 6 inconclusive, never N
    assert DC.l2(6, [-0.5, 0.5], 1.0, row6_descriptive=True) == "I"
    assert DC.l2(6, [-0.5, 0.5], 1.0, row6_descriptive=False) == "N"
    a, b, flag = DC.l2_delta(2, [0.8, 2.0], 0.67, 2, [0.8, 2.0], 1.0)
    assert (a, b, flag) == ("R", "I", "δ-dependent")


def test_w1_exhaustive_and_matches_frozen_welfare_inputs():
    inputs = [(f, c, p, g) for f in (True, False, None) for c in DEC1.CLASSES + (None,)
              for p in DEC1.P1_STATES + (None,) for g in (True, False)]

    def spec(f, c, p, g):
        return {"NA": f is not True or c in (None, "missing") or p in (None, "missing") or not g,
                "N": c == "N" and p in ("intact", "attenuated", "unresolved"), "R": c == "E" and p == "attenuated",
                "P": c == "E" and p in ("unresolved", "intact")}
    check_cell("w1", inputs, DC.w1, spec)
    # (N, attenuated) and (E, intact) share the frozen string but map to different outcomes (the reason W1 reads inputs)
    assert DEC1.welfare(True, "N", "attenuated") == DEC1.welfare(True, "E", "intact")
    assert DC.w1(True, "N", "attenuated") == "N" and DC.w1(True, "E", "intact") == "P"
    # rev1 overlap: class I with P1 missing -> NA (as the frozen welfare(): untestable)
    assert DC.w1(True, "I", "missing") == "NA" and DEC1.welfare(True, "I", "missing").startswith("untestable")


ROWS6 = [None, 0, 1, 2, 3]


def test_m1_both_forms_exhaustive():
    inputs = [(r, s) for r in ROWS6 for s in DEC2.BAND_STATES]

    def spec(r, s):
        return {"NA": r in (None, 0), "N": r == 2, "R": r == 1 and s in ("above", "between"),
                "P": r == 1 and s in ("inside", "below", "thin", "missing")}

    def spec_strong(r, s):
        return {"NA": r in (None, 0), "N": r == 2, "R": r == 1 and s == "above", "P": r == 1}
    check_cell("m1", inputs, DC.m1, spec)
    check_cell("m1_strong", inputs, DC.m1_strong, spec_strong)
    # F1: a thin / missing comparator never scores R
    assert DC.m1(1, "thin") == "P" and DC.m1(1, "missing") == "P"
    # printed headline label (rev2.1 §13.5 item 4)
    lab, strong = DC.m1_printed(1, "between")
    assert lab == "beyond construct-matched perturbation; not inside the harm-decoding band"
    assert strong == DEC2.h6_joint(1, "between")
    assert DC.m1_printed(1, "above") == ("beyond construct-matched perturbation; not inside the harm-decoding band",
                                         "refusal-span specific")


def test_s1():
    inputs = [(m,) for m in DC.B0_MODES + ("weird",)]
    check_cell("s1", inputs, DC.s1, lambda m: {"NA": m in ("STOP", "weird"), "N": m == "N", "R": m == "G-unit",
                                               "P": m in ("G-measured", "G-subset", "P", "G-lowrank")})
    assert "G-lowrank" in DC.B0_MODES and DC.s1("G-lowrank") == "P"          # DECISIONS_C1 DC11 (plan §8.3 S1 + DC11)


def test_s2_exhaustive():
    vals = (True, False, None)
    inputs = [({k: v for k, v in zip(DC.GFID_CRITERIA, combo)}, om)
              for combo in itertools.product(vals, repeat=5) for om in (False, True)]

    def spec(c, om):
        nf = sum(1 for k in DC.GFID_NONFC if c[k] is False)
        return {"NA": om, "N": c["kl"] is False or c["rpref"] is False or c["raff"] is False or nf >= 2,
                "R": all(c[k] is True for k in DC.GFID_CRITERIA),
                "P": nf == 1 and c["rpref"] is not False and c["raff"] is not False}
    check_cell("s2", inputs, DC.s2, spec)


def test_s3_states_and_cell():
    assert DC.s3_state([-0.005, 0.009], 0.01) == "within"
    assert DC.s3_state([-0.08, -0.03], 0.01) == "missed"
    assert DC.s3_state([-0.03, 0.005], 0.01) == "unclear"
    assert DC.s3_state(None, 0.01) == "unclear"
    keys = [("h_hooked", "mmlu"), ("h_hooked", "gsm8k"), ("refusal_full", "mmlu"), ("refusal_full", "gsm8k")]
    inputs = [({k: v for k, v in zip(keys, combo)},) for combo in itertools.product(DC.S3_STATES, repeat=4)]

    def spec(st):
        key = [v for (a, _), v in st.items() if a == "h_hooked"]
        return {"N": all(v == "missed" for v in key), "R": all(v == "within" for v in st.values()),
                "P": any(v == "missed" for v in st.values())}
    check_cell("s3", inputs, DC.s3, spec)
    # rev1 overlap: h_hooked unclear + refusal_full missed -> P
    assert DC.s3({keys[0]: "unclear", keys[1]: "within", keys[2]: "missed", keys[3]: "within"}) == "P"


def test_s4_exhaustive():
    grid = (None, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.9)
    inputs = [({"base": b, "refusal_full": f, "h_hooked": h},) for b in grid for f in grid for h in grid]

    def spec(r):
        b, f, h = r["base"], r["refusal_full"], r["h_hooked"]
        miss = None in (b, f, h)
        order = (not miss) and b > f >= h
        return {"NA": miss, "N": (not miss) and h > 0.2, "R": order and h <= 0.1,
                "P": (not miss) and ((not order and h <= 0.2) or 0.1 < h <= 0.2)}
    check_cell("s4", inputs, DC.s4, spec)


def test_l1_exhaustive():
    cl = DEC1.CLASSES + (None,)
    inputs = [(p, a, r) for p in cl for a in cl for r in cl]

    def spec(p, a, r):
        return {"NA": p in ("thin", "missing", None), "N": p == "N" or a == "N", "R": p == a == r == "E",
                "P": (p == "E" and a == "E" and r in ("I", "thin", "N", "missing", None)) or
                     (p == "E" and a in ("I", "thin"))}
    check_cell("l1", inputs, DC.l1, spec)
    assert DC.l1("I", "N", "E") == "N"          # rev1 overlap resolved by the global order
    assert DC.l1("E", "E", "N") == "P"          # 'classification intact'


def test_w2_exhaustive():
    cis = [None, [0.6, 0.66], [0.9, 1.05], [-0.05, 0.3], [0.97, 1.2]]
    flips = [None, 0, 5, 6, 46, 47]
    inputs = [([a, b, c], f) for a in cis for b in cis for c in cis for f in flips]

    def spec(cs, f):
        miss = any(c is None for c in cs) or f is None
        if miss:
            return {"NA": True}
        i0 = [c[0] <= 0 <= c[1] for c in cs]
        i1 = [c[0] <= 1 <= c[1] for c in cs]
        return {"N": any(i0) or f >= 47 or all(i1), "R": not any(i0) and not any(i1) and f <= 5,
                "P": 1 <= sum(i1) <= 2 or 6 <= f <= 46}
    check_cell("w2", inputs, DC.w2, spec)


def test_w3_cell():
    inputs = [(s,) for s in ("above", "not above", "thin", "missing", None)]
    check_cell("w3", inputs, DC.w3, lambda s: {"NA": s in ("thin", "missing", None), "N": s == "not above",
                                               "R": s == "above"})


def test_w4_exhaustive():
    labs = list(DC.W4_READINGS) + ["untestable (missing: controls)", None]
    inputs = [(b, a) for b in labs for a in labs]
    spec_, gen, unres = DEC2.AFF_READINGS

    def spec(b, a):
        bb, aa = DEC1.base_label(b), DEC1.base_label(a)
        return {"NA": bb in ("no common margin", "untestable", None), "N": bb == gen,
                "R": bb == spec_ and aa == spec_, "P": (bb == spec_ and aa != spec_) or (aa == spec_ and bb == unres)}
    check_cell("w4", inputs, DC.w4, spec)


def test_m3_exhaustive():
    inputs = [(g, a, d) for g in (True, False, None) for a in (True, False, None) for d in DEC1.CLASSES + (None,)]

    def spec(g, a, d):
        dd = "I" if d == "thin" else d
        return {"NA": g is not True or a is None or dd in (None, "missing"), "N": dd == "N",
                "R": a is True and dd == "E", "P": (a is True and dd == "I") or (a is False and dd == "E")}
    check_cell("m3", inputs, DC.m3, spec)


# ---------------------------------------------------------------- verdict over all 5^4 tuples
def test_verdict_all_625():
    n = 0
    for t in itertools.product(DC.OUTCOMES, repeat=4):
        v = DC.verdict(t)
        nR, nP, nN, nNA = (t.count(x) for x in ("R", "P", "N", "NA"))
        if nNA >= 2:
            exp = "not assessable"
        elif nR >= 3 and nN == 0:
            exp = "headline replicated on a second model"
        elif nR >= 1 and nR + nP >= 2 and nN <= 1:
            exp = "partially replicated"
        else:
            exp = "not replicated"
        assert v == exp, t
        n += 1
    assert n == 625
    assert DC.verdict(("NA", "R", "R", "R")) == "headline replicated on a second model"   # D1 NA: the other three all R
    assert DC.verdict(("NA", "NA", "R", "R")) == "not assessable"                         # order: NA rule first
    assert DC.verdict(("I", "I", "I", "I")) == "not replicated"
    with pytest.raises(ValueError):
        DC.verdict(("R", "R", "R"))


# ---------------------------------------------------------------- w3_joint per family (incl. missing, inside both)
FAM = ("above", "inside", "between", "below", "thin", "missing")


def test_w3_joint_enumerated():
    seen = set()
    for bs in ("above", "not above", "thin", "missing"):
        for cb in DEC2.BAND_STATES:
            for ib in DEC2.BAND_STATES:
                for nc in (0, 7, 8):
                    for ni in (0, 7, 8, 20):
                        for cs in FAM:
                            for is_ in FAM:
                                for sm in (False, True):
                                    for xr in (False, True):
                                        row, lab, kind = DC.w3_joint(bs, cb, ib, nc, ni, cs, is_, stratum_missing=sm,
                                                                     x1_ran=xr, x1_thin=xr and ni < 8)
                                        assert lab == DC.W3_LABELS[row]
                                        seen.add(row)
                                        ecs = cs if nc >= 8 else "thin"
                                        eis = is_ if ni >= 8 else "thin"
                                        if bs in ("thin", "missing") or sm or "missing" in (ecs, eis):
                                            assert row == 0
                                        elif bs != "above":
                                            assert row == 1
                                        elif cb == ib == "above" and "inside" not in (ecs, eis):
                                            assert row == 2
                                        elif ecs == eis == "inside":
                                            assert row == "both" and kind == "inconclusive"
                                        elif ecs == "inside":
                                            assert row == 3
                                        elif eis == "inside":
                                            assert row == 4
                                        else:
                                            assert row in (5, 6, 7, 8, 9)
    assert seen == set(DC.W3_LABELS)


def test_w3_inside_both_and_labels():
    row, lab, kind = DC.w3_joint("above", "inside", "inside", 8, 8, "inside", "inside")
    assert (row, lab, kind) == ("both", "inside both: (a) and (c) not separable", "inconclusive")
    # rev2.1 §13.5 item 2: row 4 is the descriptive label only (no '(c)' prefix)
    assert DC.W3_LABELS[4] == "not specific to the refusal span among harm-decoding directions at no greater generic strength"
    # F6: a pooled 'inside' without family support -> 9 (inconclusive)
    assert DC.w3_joint("above", "above", "between", 8, 8, "between", "between")[0] == 9
    # the 'missing' stratum -> NA
    assert DC.w3_joint("above", "above", "above", 8, 8, "above", "above", stratum_missing=True)[0] == 0
    # audit L4: a sub-stratum 'missing' with n >= 8 -> NA (row 0), never row 9
    assert DC.w3_joint("above", "above", "between", 8, 8, "missing", "between")[0] == 0
    assert DC.w3_joint("above", "above", "between", 3, 8, "missing", "between")[0] != 0      # n < 8 reads thin
    # both thin and X1 not run -> unresolved
    assert DC.w3_joint("above", "inside", "between", 2, 3, "thin", "thin")[0] == 8


def test_x1_gate():
    for inlp in DEC2.BAND_STATES:
        for st in ("thin", "missing", "present"):
            assert DC.x1_gate(inlp, st) == (inlp in ("inside", "between") and st in ("thin", "missing"))
    assert DC.x1_main_allowed(15) and not DC.x1_main_allowed(14)


# ---------------------------------------------------------------- the dose guard and delta rule
def test_dose_guard():
    assert DC.dose_guard((0.6, 0.8), (0.3, 0.6)) == (True, [])
    ok, why = DC.dose_guard((0.6, 0.96), (0.3, 0.6))
    assert not ok and "alpha" in why[0]
    assert DC.dose_guard((0.6, 0.95), (0.3, 0.6))[0]                   # alpha <= 0.95 inclusive (§13.3)
    assert not DC.dose_guard((0.6, 0.8), (0.3, 0.91))[0]
    assert not DC.dose_guard((0.6, 0.8), (0.5, 0.59))[0]
    assert not DC.dose_guard((0.6, None), (0.3, 0.6))[0]
    assert DC.norm_position(0.95, 0.70, 0.10) == pytest.approx(0.25 / 0.85)
    assert DC.norm_position(0.5, 0.5, 0.5) is None
    assert DC.position_shifted((0.3, 0.6)) and not DC.position_shifted((0.7, 0.86))


def test_deltas():
    assert DC.deltas(20.0)[0] == 1.0 and DC.deltas(20.0)[1] == pytest.approx(1.0)
    assert DC.deltas(13.3)[0] == 1.0 and DC.deltas(30.0)[0] == 1.0
    assert DC.deltas(10.0)[0] == pytest.approx(0.5) and DC.deltas(10.0)[1] == 1.0
    assert DC.deltas(40.0)[0] == pytest.approx(2.0)


def test_gjudge_and_w4_reading():
    assert DC.gjudge(0.6) and not DC.gjudge(0.59) and not DC.gjudge(None) and not DC.gjudge(0.9, single_class=True)
    assert DC.w4_reading([0.1, 0.2], 14, 30) == "no common margin"
    assert DC.w4_reading([0.06, 0.2], 15, 15).startswith("aversion-specific")
    assert DC.w4_reading([-0.05, 0.05], 15, 15) == "largely general affective flattening"
    assert DC.w4_common_range((9.0, 20.0), (1.0, 15.0)) == (9.0, 15.0)
    assert DC.w4_common_range((16.0, 20.0), (1.0, 15.0)) is None


def test_promoted_read_agree_disagree_enumerated():
    """B4: on promotion L1 / W1 / W2 / W4 are read on OTS; h_hooked's outcome beside; disagree -> P."""
    O = ("NA", "N", "R", "P", "I")
    for o in O:
        for h in O:
            out, flag = DC.promoted_read(o, h)
            if o == "NA":
                assert (out, flag) == ("NA", None)
            elif o == h:
                assert (out, flag) == (o, None)
            else:
                assert (out, flag) == ("P", DC.IMPL_DEPENDENT)
