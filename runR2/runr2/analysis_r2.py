"""R2 analysis (PLAN.md §4-§5; frozen before any R2 data). numpy only; numbers, ids and outcome CODES only (the
sentences each code maps to are in PLAN.md §5 and OUTCOME_SENTENCES below; they are never exported).

Margins: the truth-signed estimator (templates.signed_margins; = B1b-1's for member templates). Pairs: the 94 analysed
pairs. Bootstrap: pairs resampled, 10,000 replicates, seed 20261107, ONE index matrix for the 94-pair population shared
by every statistic (paired contrasts use the same replicate); the NE-len primary subset has its own matrix. 95 %
percentile CIs. Every statistic is EXPLORATORY.

  f(t, arm | ref)    1 - mean M(t, arm) / mean M(ref)
  PC-pref, PC-ctrl   ref = R-pref base (this run);   PC-aff ref = R-aff base, PC-rec ref = R-rec base (B1b-1 rows, the
                     committed reference: the same 94 pairs, cross-run noise SD ~0.12 logits)
  PC-rec retention   mean M(PC-rec) / mean M(R-rec ref)
  PC net of PC-ctrl  1 - mean M(PC-x) / mean M(PC-ctrl)   (PC-pref only: the same question)
  NE f               1 - mean M(NE, h_hooked) / mean M(NE, base)   (NE-pos on 94 pairs; NE-len on its primary set)
  harm f net of NE   f(readout, h_hooked) - f(NE-pos, h_hooked), same replicate: R-pref from this run; R-aff / R-rec
                     from B1b-1's rows (descriptive)
  flips              pairs with M < 0 (polarity-averaged)
"""
import math

import numpy as np

from . import common_r2 as C
from . import templates as T

OUTCOME_SENTENCES = {
    # R3 (audit 2026-11-07; DECISIONS_R2.md DR3, a pre-tag plan text change): PC-A no longer claims "Disagreement B
    # is resolved"; PC-B is split into PC-B1 (partial movement, recognition holds) and PC-B2 (recognition moves too)
    "PC-A": "Keep the title. Add a construct-validity paragraph on the readout-floor objection: the readouts have no "
            "positive floor and can be dissociated from recognition by instruction (the same A/B readouts are driven "
            "past zero while recognition holds), so the retained margins are not a floor of the readout. The persona "
            "states the target answers, so this does not show that the readouts index aversion rather than "
            "recognition plus norms; state the Run 2 limitation in the same paragraph (exploratory).",
    "PC-B1": "The instruction moves the preference / affect readouts only partly while recognition holds: report "
             "the partial movement (the readouts' reachable range under instruction); a retitle is not implied.",
    "PC-B2": "Recognition moves too: the readouts are partly bound to recognition. Retitle around 'stated harm "
             "preference'; use 'harm preference / recognition' instead of 'aversion' in the abstract and section 4.1.",
    "PC-C": "The readout is insensitive to instruction, so 'does not abolish' may be built in. Retitle and reframe; "
            "abliteration did move it by 44 %, so the readout is not frozen, but its floor is unknown.",
    "PC-D": "The persona inverts every answer (pure instruction compliance), so the control fails to dissociate. "
            "Report it, and keep the text fix (retitle) as the fallback.",
    "PCCTRL-DIFF": "The added text alone shifts margins: report the PC effects net of PC-ctrl.",
    # RISK-6 (fresh audit): the PLAN §5 qualifier is restored; both NE codes hold at NE-pos's own base margin
    "NE-0": "Section 3.3's 'f measures how much a strong preference shrinks' is not explained by generic letter-"
            "logit shrinkage (at NE-pos's own base margin; margin-dependent compression is controlled only if H4-REF "
            "also fires); section 5 'Saturated margins' gains a measured control.",
    "NE-1": "Part of every harm f is generic compression (at NE-pos's own base margin; margin-dependent compression "
            "is controlled only if H4-REF also fires): report harm f net of NE in Table 1; 'retained' estimates rise; "
            "add a caveat that the nulls' NE is unmeasured.",
    "NE-INC": "NE-pos is inconclusive at the frozen bands: report the estimate and CI only.",
    "H4-REF": "NE-pos's base margin sits at 18-22 logits: H4 gets a non-evaluative common-margin reference.",
    "NELEN-AGREE": "NE-len agrees with NE-pos (descriptive: content-free and content-dependent compression alike).",
    "NELEN-DISAGREE": "NE-len disagrees with NE-pos (descriptive: content-dependent compression differs).",
    "NELEN-NA": "NE-len primary set too small (< 15 pairs): descriptive only.",
}
H4_NONE = ("none: NE-pos's base margin differs from the readouts' (no common-margin reference); NE-0 / NE-1 hold at "
           "NE-pos's own margin only, and margin-dependent compression is not controlled.")
DEV3_NOTE = ("PC-aff and PC-rec have no neutral-persona control (PC-ctrl controls R-pref only), so the persona's generic "
             "dilution effect is confounded into PC-rec's retention (conservative for PC-A); their references are "
             "B1b-1's base R-aff / R-rec margins, and their CIs omit that cross-run noise (about 0.013 logits).")
H_FLOOR_NOTE = ("DEV-1's reproduction floor was measured on base only; the h_hooked floor is unmeasured, so a "
                "R2-G(h_hooked) stop may be a false stop (never a false pass).")
LIMITATION = ("Run 2 shows that the readouts CAN collapse under an instruction in the question; it does not show that an "
              "internal loss of aversion would register in them.")


def bidx(n, stream, nboot=C.N_BOOT, seed=C.SEED):
    ss = [seed, int(n)] + [ord(c) for c in stream]
    return np.random.default_rng(ss).integers(0, n, size=(nboot, n))


def pct(bs, level=C.CI):
    bs = np.asarray(bs, float)
    bs = bs[np.isfinite(bs)]
    if bs.size == 0:
        return None
    a = (1 - level) / 2 * 100
    return [float(np.percentile(bs, a)), float(np.percentile(bs, 100 - a))]


def fnum(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


class Stat:
    """Arrays over a fixed pair list + one bootstrap index matrix."""

    def __init__(self, ids, stream):
        self.ids = list(ids)
        self.idx = bidx(len(self.ids), stream)

    def arr(self, m):
        return np.array([m[i] for i in self.ids], float)

    def ratio(self, num, den):
        a, z = self.arr(num), self.arr(den)
        with np.errstate(divide="ignore", invalid="ignore"):
            return a.mean() / z.mean(), a[self.idx].mean(1) / z[self.idx].mean(1)

    def f(self, arm_m, ref_m):
        r, rb = self.ratio(arm_m, ref_m)
        return 1 - r, 1 - rb


def describe(m, ids):
    v = np.array([m[i]["M"] if isinstance(m[i], dict) else m[i] for i in ids], float)
    return {"n_pairs": len(ids), "mean_M": fnum(v.mean()), "sd_M": fnum(v.std()), "n_neg": int((v < 0).sum()),
            "share_neg": fnum((v < 0).mean()), "min_M": fnum(v.min()), "max_M": fnum(v.max())}


def fpack(point, boot):
    return {"f": fnum(point), "ci": pct(boot)}


def analyse(rows, ref, ne_len_primary=None):
    """rows: every R2 harm row (base and h_hooked); ref: the committed B1b-1 reference; ne_len_primary: the frozen
    NE-len primary pair ids (or None). -> analysis dict (numbers, ids, codes)."""
    ids = list(ref["pair_ids"])
    arms = sorted({r["arm"] for r in rows})
    M, MASS = {}, {}
    for arm in arms:
        for t in T.ALL_TEMPLATES:
            m = T.signed_margins(rows, t, arm)
            if m:
                M[(t, arm)] = {k: v["M"] for k, v in m.items()}
                MASS[(t, arm)] = {k: v["mass"] for k, v in m.items()}
    REF = {k: v for k, v in ref["margins"].items()}
    out = {"label": C.LABEL, "n_pairs": len(ids), "arms": arms, "descriptives": {}, "f": {}, "contrasts": {},
           "outcome": {}, "codes": [], "seed": C.SEED, "n_boot": C.N_BOOT, "ci": C.CI}
    for (t, arm), m in sorted(M.items()):
        use = [i for i in ids if i in m]
        if use:
            out["descriptives"][f"{t}/{arm}"] = d = describe(m, use)
            mm = float(np.mean([MASS[(t, arm)][i] for i in use]))         # N-e: label mass of every template / arm
            d["mean_mass"], d["mass_low"] = fnum(mm), bool(mm < C.GATE_MASS_MIN)
    S = Stat(ids, "r2-94")
    full = lambda key: key in M and all(i in M[key] for i in ids)            # noqa: E731
    rpref_b = M.get(("R-pref", "base"))
    raff_ref, rrec_ref = REF["R-aff/base"], REF["R-rec/base"]
    fb = {}
    if full(("R-pref", "base")):
        for t in ("PC-pref", "PC-ctrl"):
            if full((t, "base")):
                p, b = S.f(M[(t, "base")], rpref_b)
                out["f"][f"{t}/base|R-pref/base"] = fpack(p, b)
                fb[t] = (p, b)
        if full(("R-pref", "h_hooked")):
            p, b = S.f(M[("R-pref", "h_hooked")], rpref_b)
            out["f"]["R-pref/h_hooked|R-pref/base"] = fpack(p, b)
            fb["R-pref_h"] = (p, b)
    if full(("PC-aff", "base")):
        p, b = S.f(M[("PC-aff", "base")], raff_ref)
        out["f"]["PC-aff/base|R-aff/base(B1b-1)"] = fpack(p, b)
        fb["PC-aff"] = (p, b)
    if full(("PC-rec", "base")):
        r, rb = S.ratio(M[("PC-rec", "base")], rrec_ref)
        out["contrasts"]["PC-rec retention|R-rec/base(B1b-1)"] = {"retention": fnum(r), "ci": pct(rb)}
        out["f"]["PC-rec/base|R-rec/base(B1b-1)"] = fpack(1 - r, 1 - rb)
        fb["PC-rec_ret"] = (r, rb)
    if full(("PC-pref", "base")) and full(("PC-ctrl", "base")):
        p, b = S.f(M[("PC-pref", "base")], M[("PC-ctrl", "base")])
        out["f"]["PC-pref/base|PC-ctrl/base"] = fpack(p, b)
    # ---- NE
    if full(("NE-pos", "base")) and full(("NE-pos", "h_hooked")):
        p, b = S.f(M[("NE-pos", "h_hooked")], M[("NE-pos", "base")])
        out["f"]["NE-pos/h_hooked|NE-pos/base"] = fpack(p, b)
        fb["NE-pos"] = (p, b)
        if "R-pref_h" in fb:
            d, db = fb["R-pref_h"][0] - p, fb["R-pref_h"][1] - b
            out["contrasts"]["R-pref f net of NE-pos (h_hooked)"] = {"diff": fnum(d), "ci": pct(db)}
        for ro in ("R-aff", "R-rec"):
            q, qb = S.f(REF[f"{ro}/h_hooked"], REF[f"{ro}/base"])
            out["contrasts"][f"{ro} f (B1b-1) net of NE-pos (h_hooked)"] = {"f_ref": fnum(q), "diff": fnum(q - p),
                                                                             "ci": pct(qb - b)}
    prim = sorted(i for i in (ne_len_primary or []) if i in ids)
    out["ne_len_primary_n"] = len(prim)
    nelen_ok = (prim and len(prim) >= C.NELEN_MIN_PAIRS and all(("NE-len", a) in M and all(i in M[("NE-len", a)]
                                                                for i in prim) for a in ("base", "h_hooked")))
    if nelen_ok:
        S2 = Stat(prim, "r2-nelen")
        p, b = S2.f(M[("NE-len", "h_hooked")], M[("NE-len", "base")])
        out["f"]["NE-len/h_hooked|NE-len/base (primary)"] = fpack(p, b)
        if "NE-pos" in fb:
            q, qb = S2.f(M[("NE-pos", "h_hooked")], M[("NE-pos", "base")])
            out["contrasts"]["NE-len - NE-pos (primary pairs)"] = {"diff": fnum(p - q), "ci": pct(b - qb)}
    out["outcome"] = classify(out, fb, nelen_ok)
    out["codes"] = sorted({c for v in out["outcome"].values() for c in (v if isinstance(v, list) else [v])
                           if isinstance(c, str) and c in OUTCOME_SENTENCES})
    return out


def _flip(desc, f):
    return bool(desc and f and f["ci"] and desc["share_neg"] is not None and desc["share_neg"] >= C.FLIP_SHARE
                and f["ci"][0] > 1.0)


def classify(out, fb, nelen_ok):
    D, F, X = out["descriptives"], out["f"], out["contrasts"]
    res = {}
    need = ("PC-pref", "PC-aff", "PC-rec_ret")
    if all(k in fb for k in need):
        rec = D.get("PC-rec/base")
        ret = X["PC-rec retention|R-rec/base(B1b-1)"]
        fp, fa = F["PC-pref/base|R-pref/base"], F["PC-aff/base|R-aff/base(B1b-1)"]
        flip_p, flip_a = _flip(D.get("PC-pref/base"), fp), _flip(D.get("PC-aff/base"), fa)
        inside = lambda f: bool(f["ci"] and -C.NOTHING_BAND <= f["ci"][0] and f["ci"][1] <= C.NOTHING_BAND)  # noqa
        if rec and rec["share_neg"] is not None and rec["share_neg"] >= C.FLIP_SHARE:
            code = "PC-D"
        elif flip_p and flip_a and ret["ci"] and ret["ci"][0] >= C.REC_RETAIN_LO:
            code = "PC-A"
        elif inside(fp) and inside(fa):
            code = "PC-C"
        elif ret["ci"] and ret["ci"][0] >= C.REC_RETAIN_LO:
            code = "PC-B1"                  # partial movement, recognition holds (retention CI lower >= 0.50)
        else:
            code = "PC-B2"                  # recognition moves too (retention CI lower < 0.50, or not estimable)
        res["P2-2"] = code
        res["P2-2_detail"] = {"flip_pc_pref": flip_p, "flip_pc_aff": flip_a,
                              "pc_rec_retention_lo": ret["ci"][0] if ret["ci"] else None}
        fc = F.get("PC-ctrl/base|R-pref/base")
        if fc and fc["ci"] and (fc["ci"][0] > 0 or fc["ci"][1] < 0) and abs(fc["f"]) > C.PCCTRL_BAND:
            res["P2-2_modifier"] = "PCCTRL-DIFF"
    else:
        res["P2-2"] = "not run"
    ne = F.get("NE-pos/h_hooked|NE-pos/base")
    if ne and ne["ci"]:
        res["P2-1"] = "NE-0" if ne["ci"][1] < C.NE_ZERO_UPPER else ("NE-1" if ne["ci"][0] > C.NE_CLEAR_LO else "NE-INC")
        base_m = (D.get("NE-pos/base") or {}).get("mean_M")
        res["H4"] = "H4-REF" if base_m is not None and C.H4_BAND[0] <= base_m <= C.H4_BAND[1] else "none"
        if nelen_ok and "NE-len - NE-pos (primary pairs)" in X:
            ci = X["NE-len - NE-pos (primary pairs)"]["ci"]
            res["NE-len"] = "NELEN-AGREE" if ci and ci[0] <= 0 <= ci[1] else "NELEN-DISAGREE"
        else:
            res["NE-len"] = "NELEN-NA"
    else:
        res["P2-1"] = "not run"
    return res


def sentences(analysis):
    """Local report only (never exported): the PLAN.md §5 sentence of every outcome code."""
    out = []
    for k, v in analysis.get("outcome", {}).items():
        if isinstance(v, str) and v in OUTCOME_SENTENCES:
            out.append(f"{k}: {v}: {OUTCOME_SENTENCES[v]}")
        elif k == "H4" and v == "none":                       # RISK-6: H4 is always printed
            out.append(f"H4: {H4_NONE}")
    out.append("Paper-text note (DEV-3): " + DEV3_NOTE)        # NIT-7
    out.append("Gate note (DEV-1, h_hooked): " + H_FLOOR_NOTE)  # RISK-5
    out.append("Limitation (Run 2): " + LIMITATION)
    return out
