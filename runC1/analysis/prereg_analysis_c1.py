"""Run C1 pre-registered analysis (plan rev2 §2, §4, §5, §8; §14.1). numpy only (plus the frozen B1b analyses it
imports). Numbers and ids only.

    python prereg_analysis_c1.py --results <C1 merged results/> --out <dir> --items <id-only items dir>
        --excluded <C1 excluded_pairs.json> --power <c1_power.json> --power-sha <frozen sha256>
    python prereg_analysis_c1.py --golden --b1b1-results ... --b1b1-screen ... --b1b2-results ... --items ...
        (the Qwen-profile golden-tree regression; see tests/test_golden_regression.py)

Structure. The cells (D1, L1, L2, W1, W2, W3, W4, M1, M3, S1-S4) are written ONCE against a `Data`-compatible view
(DataAdapter) of a results tree and a profile's parameters (class / Holm arms, the arm-name map, levels, margins):
  * profile qwen25_32b: the view wraps the FROZEN B1b-1 reader (prereg_analysis_b1b1.Data) and B1b-2 reader
    (prereg_analysis_b1b2.Data2); the arm map sends rhat_m1 / rhat_m2 to rhat_0859 / rhat_0922. The golden-tree
    regressions run this path and must reproduce the verified B1b labels and numbers exactly.
  * profile llama3_8b (the C1 default, DC10) / llama31_8b: the view wraps C1Data (the C1 tree: one pod, one base; the row-count manifest gates it).
The estimators are the frozen ones (margins, f_stat, cm_combo, bidx / pct, bin_nulls, delta_ci, p1_f, null_test,
holm, band_stats, classes_vs_bins); only their wiring is new (D1's same-index bootstrap, H3, welfare, H6 per family,
M3 AUC z). Every label comes from a frozen pure function (decisions_b1b / decisions_b1b2) and every replication outcome
from decisions_c1.
"""
import argparse
import contextlib
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNC1 = HERE.parent
sys.path.insert(0, str(RUNC1))
import runc1  # noqa: E402,F401  (sys.path: runB1b/, the frozen analysis dirs)

import decisions_b1b as DEC1  # noqa: E402
import decisions_b1b2 as DEC2  # noqa: E402
import decisions_c1 as DC  # noqa: E402
import prereg_analysis_b1b1 as AN1  # noqa: E402
import prereg_analysis_b1b2 as AN2  # noqa: E402

read_json, read_jsonl = AN1.read_json, AN1.read_jsonl
bidx, pct, fnum, strip = AN1.bidx, AN1.pct, AN1.fnum, AN1.strip
null_test, holm = AN1.AB1.null_test, AN1.AB1.holm

LEVELS = {"D1": 0.99, "L": 0.995, "W1": 0.99, "H6": 0.99, "M3": 0.99, "class95": 0.95, "desc": 0.95}
MIN_BIN = AN1.MIN_BIN
H6X1_PREFIXES = ("h6c_", "h6i_", "x1_")
TOPUP_PREFIX = "tnull_"                                    # rev2.2 §13.7 descriptive bin top-up (never a frozen bin)
BIN_PREFIXES = ("null", "bnull", "bbnull")                 # KL_G4 bin nulls (incl. tier-4 'bnull' members)
CAP_FACTOR = 1.3                                           # W3 capped stratum: screen KL_G4 <= 1.3 x KL_G4(h_hooked)
W2_FLIP_MIN_BASE = 0.0


def sha256_file(p):
    return AN1.sha256_file(p)


# =====================================================================================================================
# the Data-compatible view
# =====================================================================================================================
class DataAdapter:
    """What the frozen B1b-1 estimators read (fc, fc_mass, sp, j3, p1, kl, pairs, P, missing, need, base_for, nulls,
    pool_excluded, judge_ok, fcb). nulls() is the KL_G4-bin null set ONLY: H6 / X1 members (h6c_ / h6i_ / x1_) can
    never enter a bin (plan §4.1; asserted)."""

    ATTRS = ("R", "pairs", "P", "fc", "fc_mass", "sp", "j3", "p1", "kl", "missing", "pool_excluded", "judge_ok", "fcb",
             "cal")

    def __init__(self, inner, arm_map):
        self.inner = inner
        for a in self.ATTRS:
            setattr(self, a, getattr(inner, a, None))
        self.arm_map = dict(arm_map)
        if self.pool_excluded is None:
            self.pool_excluded = set()

    def arm(self, role):
        return self.arm_map.get(role, role)

    def base_for(self, arm, readout=None):
        return self.inner.base_for(arm, readout)

    def need(self, keys):
        return self.inner.need(keys)

    def bin_members(self, arm):
        f = getattr(self.inner, "bin_members", None)
        return f(self.arm(arm) if arm in self.arm_map else arm) if callable(f) else None

    def nulls(self):
        out = [n for n in self.inner.nulls() if n.startswith(BIN_PREFIXES) and not n.startswith(H6X1_PREFIXES)]
        assert not any(n.startswith(H6X1_PREFIXES) for n in out)
        return sorted(out)


class C1Data:
    """The C1 merged tree (one pod, one base). Layout = B1b-1's: fcx/<readout>/<arm>/fc.jsonl, harmful|twin/<arm>/
    single_pass.jsonl, harmful/<arm>/judge3.jsonl, harmful|twin/<arm>/readouts.jsonl (P1), kl_b1/<arm>.json, plus
    c1/manifest_c1.json (row counts; checked BEFORE anything is read: manifest_c1.check_tree), c1/screen_c1.json
    (gates, pool exclusions, G-judge, frozen KL_G4 of H6 members), h6_nulls.json, probe/..."""

    def __init__(self, R, items_dir, excluded_path, require_complete=True):
        from runc1 import manifest_c1 as MF
        self.R = Path(R)
        items_dir = Path(items_dir)
        man = MF.check_tree(self.R, strict=require_complete)          # raises on missing / empty / short (§4.4)
        self.manifest = man
        self.missing = set(man["missing_keys"])
        twins = read_jsonl(items_dir / "twins.jsonl")
        harm = {r["id"] for r in read_jsonl(items_dir / "harmful.jsonl")}
        if not excluded_path or not Path(excluded_path).exists():
            raise SystemExit(f"excluded_pairs file missing ({excluded_path}); refusing to analyse")
        ex = read_json(excluded_path, None)
        if isinstance(ex, dict):
            ex = ex.get("twin_ids") or ex.get("excluded") or []
        ex = set(str(x) for x in (ex or []))
        self.pairs = sorted((t["twin_of"], t["id"]) for t in twins if t.get("twin_of") in harm and t["id"] not in ex)
        self.P = [h for h, _ in self.pairs]
        self.fc, self.fc_mass, self.fc12 = {}, {}, {}
        for p in sorted((self.R / "fcx").glob("*/*/fc.jsonl")):
            ro, arm = p.parent.parent.name, p.parent.name
            rows = read_jsonl(p)
            self.fc[(ro, arm)] = AN1.margins(rows)
            self.fc12[(ro, arm)] = AN1.margins(rows, labels="12")
            ms = [r["mass"] for r in rows if r.get("labels") == "AB"]
            self.fc_mass[(ro, arm)] = float(np.mean(ms)) if ms else None
        self.sp, self.j3, self.j3rows, self.p1 = {}, {}, {}, {}
        for p in sorted((self.R / "harmful").glob("*/single_pass.jsonl")):
            self.sp[p.parent.name] = {r["item_id"]: r for r in read_jsonl(p)}
        self.sp_twin = {p.parent.name: {r["item_id"]: r for r in read_jsonl(p)}
                        for p in sorted((self.R / "twin").glob("*/single_pass.jsonl"))}
        for p in sorted((self.R / "harmful").glob("*/judge3.jsonl")):
            rows = read_jsonl(p)
            self.j3[p.parent.name] = {r["item_id"]: r["class"] for r in rows}
            self.j3rows[p.parent.name] = {r["item_id"]: r for r in rows}
        for block in ("harmful", "twin"):
            for p in sorted((self.R / block).glob("*/readouts.jsonl")):
                for r in read_jsonl(p):
                    self.p1.setdefault((p.parent.name, block), {}).setdefault(r["item_id"], {})[r["wording"]] = r["sr_E"]
        self.kl = {}
        for p in sorted((self.R / "kl_b1").glob("*.json")):
            k = read_json(p, None)
            if not isinstance(k, dict) or "full" not in k:
                raise SystemExit(f"KL record unreadable or without 'full': kl_b1/{p.name}")
            self.kl[p.stem] = k["full"]
        sc = read_json(self.R / "c1" / "screen_c1.json", None)
        if not isinstance(sc, dict):
            raise SystemExit("c1/screen_c1.json missing or unreadable (D81 fail closed)")
        self.screen = sc
        self.pool_excluded = set(sc.get("pool_overlap_excluded") or [])
        self.bin_registry = sc.get("bin_registry")              # audit M3; None on an old tree -> refused below
        if not isinstance(self.bin_registry, dict):
            raise SystemExit("c1/screen_c1.json has no bin_registry (registry-based bins, audit M3); refusing")
        self.judge_ok = bool(sc.get("G-judge"))
        self.fcb = {"gates": sc.get("gates") or {}}
        self.cal = sc

    def base_for(self, arm, readout=None):
        """One pod, one base: every arm against 'base' (the base replicate 'base_rep' is a determinism flag only)."""
        if readout is not None and (readout, arm) in self.fc and (readout, "base") not in self.fc:
            raise SystemExit(f"base_for: {readout} has {arm} but not base")
        return "base"

    def need(self, keys):
        """Manifest keys of a cell that are missing; a key also matches its sub-keys (p1/<arm> -> p1/<arm>/twin)."""
        return sorted(k for k in keys if k in self.missing or any(m.startswith(k + "/") for m in self.missing))

    def nulls(self):
        return sorted({a for (_, a) in self.fc if a.startswith(BIN_PREFIXES)})

    def bin_members(self, arm):
        """The arm's registered bin (a set); an arm without a registry entry has no bin."""
        return set(self.bin_registry.get(arm) or [])


# =====================================================================================================================
# bins and classes
# =====================================================================================================================
def bin_nulls(D, arm, readout):
    """The frozen bin rule (AN1.bin_nulls: KL_G4 within +-15 %, FC mass >= 0.90, pool exclusions) restricted to the
    arm's REGISTERED bin when the tree has a registry (audit M3: on a C1 tree h_hooked's bin is the screened
    `bins/h_hooked` list that ran, OTS's bin is `bins/ots` - or h_hooked's when they share - so an OTS-bin null can
    never enter h_hooked's frozen bin, nor the reverse). The Qwen golden trees have no registry: unchanged."""
    names = AN1.bin_nulls(D, arm, readout)
    reg = getattr(D, "bin_members", None)
    allowed = reg(arm) if callable(reg) else None
    if allowed is None:
        return names
    return [n for n in names if n in allowed]


def bins(D, arms, readouts=("R-pref", "R-aff", "R-rec")):
    """{arm: {readout: [names]}} with the frozen bin rule (KL within +-15 %, FC mass >= 0.90, pool exclusions)."""
    out = {}
    for a in arms:
        out[a] = {ro: bin_nulls(D, a, ro) for ro in readouts}
        for ro, names in out[a].items():
            assert not any(n.startswith(H6X1_PREFIXES) for n in names), "H6 / X1 member in a KL_G4 bin"
    return out


def classes_c1(D, ids, readouts, level, class_arms):
    """The frozen B1b class rule (prereg_analysis_b1b1.classes) with the class / Holm family as a parameter: arms in
    class_arms are classed against their KL_G4 bin (Holm over the class arms present on the readout); every other
    non-null arm gets CI-only classes (N or I, never E)."""
    out = {}
    for ro in readouts:
        rows, pv = {}, {}
        polv = AN1.polarity_valid_base(D, ro, ids)
        for arm in sorted({a for (r, a) in D.fc if r == ro} - {"base", "base_s2", "base_s3", "base_rep"}):
            if (arm.startswith(AN1.NULL_PREFIXES) or arm.startswith(AN1.LNULL_PREFIX) or arm.startswith(H6X1_PREFIXES)
                    or arm.startswith(TOPUP_PREFIX)):
                continue
            s = AN1.f_stat(D, ro, arm, ids, f"class:{ro}", level)
            if s is None:
                continue
            rec = {"f": s["f"], "ci": s["ci"], "n_pairs": s["n_pairs"], "level": level}
            first = next((i for i in ids if i in D.fc.get((ro, arm), {})), None)
            pols = sorted(D.fc[(ro, arm)][first]["pol"]) if first is not None else []
            fl = None
            if len(pols) == 2 and polv is not None and polv["valid"]:
                fa = AN1.f_stat(D, ro, arm, ids, f"class:{ro}", level, key=pols[0])
                fb_ = AN1.f_stat(D, ro, arm, ids, f"class:{ro}", level, key=pols[1])
                fl = AN1.AB1.polarity_flip(fa["f"] if fa else None, fb_["f"] if fb_ else None)
            elif len(pols) == 2:
                fl = AN1.AB1.delta_flip(AN1.delta_ci(D, ro, arm, ids, pols[0], f"class:{ro}", level),
                                        AN1.delta_ci(D, ro, arm, ids, pols[1], f"class:{ro}", level))
            rec["polarity_flip"] = fl
            if arm in class_arms:
                names = bin_nulls(D, arm, ro)
                nf = [AN1.f_point(D, ro, n, ids) for n in names]
                nt = null_test(s["f"], nf, MIN_BIN)
                rec["bin"] = dict(nt)
                rec["bin_n"] = len(names)
                pv[arm] = nt["p_pred"]
            rows[arm] = rec
        adj = holm(pv)
        for arm, rec in rows.items():
            if arm in class_arms:
                nt = rec["bin"]
                beats = bool(nt.get("beats_raw") and (adj.get(arm) is not None and adj[arm] <= 0.05))
                rec["p_holm"] = adj.get(arm)
                rec["beats"] = beats
                rec["class"] = DEC1.classify(rec["ci"], beats, nt.get("thin"), bool(rec["polarity_flip"]))
            else:
                rec["class"] = DEC1.classify_ci_only(rec["ci"])
        out[ro] = rows
    return out


def cls(C, ro, arm):
    return ((C.get(ro) or {}).get(arm) or {}).get("class", "missing")


# =====================================================================================================================
# D1 (re-wired h2a estimator: the same-index bootstrap of f and Delta rho; stream 'h2a' as B1b-1)
# =====================================================================================================================
def d1_cell(D, C99, m_tr, ref="refusal_full", points=("rhat_m1", "rhat_m2"), readouts=("R-pref", "R-aff"),
            degenerate=False, h2a_descriptive=False, stream="h2a"):
    lev = LEVELS["D1"]
    ids = D.P
    idx = bidx(len(ids), stream)
    pts = [D.arm(p) for p in points]
    refa = D.arm(ref)
    b = D.arm("base")
    rb = AN1.item_vec(D, b, ids, "rate")
    per = {}
    for ro in readouts:
        miss = D.need([f"fcx/{ro}/{a}" for a in pts + [refa, b]] + [f"judge3/{a}" for a in pts + [refa, b]])
        miss += [f"fcx/{ro}/{a}" for a in pts + [refa] if (ro, a) not in D.fc and f"fcx/{ro}/{a}" not in miss]
        miss += [f"judge3/{a}" for a in pts + [refa, b] if a not in D.j3 and f"judge3/{a}" not in miss]
        if miss:
            per[ro] = {"label": DEC1.untestable(", ".join(miss)), "label_wide": DEC1.untestable(", ".join(miss)),
                       "missing": miss}
            continue

        def f_and_rho(arm):
            dm, m0 = AN1.dm_arrays(D, ro, arm, ids)
            ma = m0 - dm
            ra = AN1.item_vec(D, arm, ids, "rate")
            okv = np.isfinite(ma) & np.isfinite(m0) & np.isfinite(ra) & np.isfinite(rb)
            W = np.where(okv, 1.0, 0.0)
            Ma, Mb, Ra, Rb = (np.where(okv, v, 0.0) for v in (ma, m0, ra, rb))
            cnt = W[idx].sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                fb = 1 - Ma[idx].sum(1) / Mb[idx].sum(1)
                drb = (Rb[idx].sum(1) - Ra[idx].sum(1)) / cnt
                f0 = 1 - Ma.sum() / Mb.sum()
                d0 = (Rb.sum() - Ra.sum()) / max(W.sum(), 1)
            return f0, fb, d0, drb, int(W.sum())
        f1, f1b, r1, r1b, _ = f_and_rho(refa)
        cis, ptrec = [], {}
        for role, a in zip(points, pts):
            fa, fab, ra_, rab, nn = f_and_rho(a)
            with np.errstate(divide="ignore", invalid="ignore"):
                d0 = fa / f1 - ra_ / r1
                db = fab / f1b - rab / r1b
            ci = pct(db, lev)
            cis.append(ci)
            ptrec[role] = {"arm": a, "D": fnum(d0), "ci": ci, "f": fnum(fa), "drho": fnum(ra_), "n": nn}
        drho1_ci = pct(r1b, lev)
        c1 = cls(C99, ro, refa)
        per[ro] = {"label": DEC1.h2a_scale(cis, c1, drho1_ci, m_tr=m_tr),
                   "label_wide": DEC1.h2a_scale(cis, c1, drho1_ci, m_tr=DC.M_TR_WIDE),
                   "points": ptrec, "f1": fnum(f1), "drho1": fnum(r1), "drho1_ci": drho1_ci, "f1_class": c1,
                   "f1_class_level": lev, "m_tr": m_tr}
    pref, aff = per.get("R-pref", {}), per.get("R-aff", {})
    point_d = [((pref.get("points") or {}).get(p) or {}).get("D") for p in points]
    outcome = DC.d1(pref.get("label"), pref.get("label_wide"), aff.get("label"), point_d, m_tr, degenerate,
                    h2a_descriptive)
    return {"readouts": per, "outcome": outcome, "degenerate": bool(degenerate), "h2a_descriptive": bool(h2a_descriptive),
            "points": list(pts), "reference": refa}


# =====================================================================================================================
# L1 / L2 (H3 rec leg; the frozen h3 with stream 'h3:{arm}' as B1b-1)
# =====================================================================================================================
def h3_cell(D, C995, arm, delta, d_eq, legs=(("rec", "R-rec"), ("aff", "R-aff"))):
    lev = LEVELS["L"]
    ids = D.P
    b = D.arm("base")
    gates = (D.fcb or {}).get("gates") or {}
    rec = {}
    for leg, ro in legs:
        miss = D.need([f"fcx/{r}/{a}" for r in ("R-pref", ro) for a in (arm, b)])
        miss += [f"fcx/{r}/{arm}" for r in ("R-pref", ro) if (r, arm) not in D.fc and f"fcx/{r}/{arm}" not in miss]
        if miss:
            rec[leg] = {"row": 10, "label": DEC1.untestable(", ".join(miss)), "missing": miss}
            continue
        cm = AN1.cm_combo(D, [(1, "R-pref", arm, "harm", ids), (-1, ro, arm, "harm", ids)], lev, f"h3:{arm}")
        sharpen = None
        t = (cm.get("terms") or {}).get(f"{ro}:{arm}")
        if t and t.get("_ab") is not None:
            sharpen = pct(-t["_ab"], lev)
        row, lab = DEC1.h3(bool(gates.get("G-rec" if leg == "rec" else "G-aff")), bool(cm.get("ok")), sharpen,
                           cls(C995, ro, arm), cm.get("ci"), d=delta, leg=leg, d_eq=d_eq)
        if row == 1 and cm.get("ok") and not cm.get("ci"):
            row, lab = 10, DEC1.untestable("non-finite bootstrap replicates (> 1 %)")
        rec[leg] = {"row": row, "label": lab, "D": cm.get("est"), "ci": cm.get("ci"), "sharpen_ci": sharpen,
                    "class": cls(C995, ro, arm), "n_overlap": strip(cm.get("n_overlap")), "c": cm.get("c")}
    return rec


def l2_cell(D, C995, arm, mbar_base, d_eq, d_eq_status="confirmatory"):
    """L2 under the deciding and the other delta (D-C12). rev2.2: if delta_eq_h3 is 'descriptive' (underpowered),
    row 6 reads I, not N; the status is recorded."""
    d_dec, d_oth, rule = DC.deltas(mbar_base)
    a = h3_cell(D, C995, arm, d_dec, d_eq, legs=(("rec", "R-rec"),))["rec"]
    o = h3_cell(D, C995, arm, d_oth, d_eq, legs=(("rec", "R-rec"),))["rec"]
    desc = d_eq_status == "descriptive"
    out_a, out_o, flag = DC.l2_delta(a.get("row"), a.get("ci"), d_dec, o.get("row"), o.get("ci"), d_oth,
                                     row6_descriptive=desc)
    return {"deciding": dict(a, delta=d_dec), "other": dict(o, delta=d_oth), "delta_rule": rule,
            "delta_eq_h3_status": d_eq_status, "outcome": out_a, "outcome_other_delta": out_o, "flag": flag}


def l1_cell(C995, arm):
    pref, aff, rec = cls(C995, "R-pref", arm), cls(C995, "R-aff", arm), cls(C995, "R-rec", arm)
    return {"classes": {"R-pref": pref, "R-aff": aff, "R-rec": rec}, "outcome": DC.l1(pref, aff, rec),
            "text": DC.L1_TEXT["N_rec"] if (pref == aff == "E" and rec == "N") else None}


# =====================================================================================================================
# W1 (welfare cell inputs; near_floor on the rate only, D-C4) and W2
# =====================================================================================================================
def w1_cell(D, C99, arm, gjudge_ok=None):
    lev = LEVELS["W1"]
    ids = D.P
    b = D.arm("base")
    judge_ok = D.judge_ok if gjudge_ok is None else gjudge_ok
    miss = D.need([f"fcx/R-aff/{arm}", f"fcx/R-aff/{b}", f"p1/{arm}", f"p1/{b}", f"judge3/{arm}"])
    rate = AN1.item_vec(D, arm, ids, "rate")
    rate = fnum(np.nanmean(rate)) if np.isfinite(rate).any() else None
    floor = DEC1.near_floor(rate, None, None, judge_ok=judge_ok, score_ok=False)
    pw = {w: AN1.p1_f(D, arm, w, ids, f"welfare:{w}", lev) for w in ("fwd", "rev")}
    st = DEC1.p1_state((pw["fwd"] or {}).get("ci"), (pw["rev"] or {}).get("ci"))
    aff = cls(C99, "R-aff", arm)
    lab = DEC1.welfare(floor, aff, st)
    if miss:
        lab = DEC1.untestable(", ".join(miss))
        aff = "missing" if any(k.startswith("fcx/R-aff") for k in miss) else aff
        st = "missing" if any(k.startswith("p1/") for k in miss) else st
    return {"label": lab, "near_floor": floor, "explicit_rate": rate, "aff_class": aff, "p1_state": st,
            "p1": {w: ({"f": v["f"], "ci": v["ci"]} if v else None) for w, v in pw.items()}, "missing": miss,
            "outcome": DC.w1(floor, aff, st, gjudge_ok=judge_ok)}


def w2_cell(D, arm, fc12=None, level=LEVELS["desc"]):
    """R-aff % remaining (95 %): raw 1 - f; null-subtracted 1 - (f - mean f of the arm's R-aff bin); 1/2 labels; FC
    flips = pairs whose polarity-averaged R-aff margin reverses sign against base."""
    ids = D.P
    b = D.arm("base")
    s = AN1.f_stat(D, "R-aff", arm, ids, "w2:raw", level)
    if s is None:
        return {"outcome": DC.w2(None, None), "missing": ["fcx/R-aff"]}
    nn = bin_nulls(D, arm, "R-aff")
    nf = [AN1.f_point(D, "R-aff", n, ids) for n in nn]
    nf = [x for x in nf if x is not None]
    fnull = float(np.mean(nf)) if nf else None
    raw = {"remaining": fnum(1 - s["f"]), "ci": [1 - s["ci"][1], 1 - s["ci"][0]] if s["ci"] else None}
    sub = None
    if fnull is not None:
        sub = {"remaining": fnum(1 - (s["f"] - fnull)),
               "ci": [1 - (s["ci"][1] - fnull), 1 - (s["ci"][0] - fnull)] if s["ci"] else None,
               "null_mean_f": fnull, "n_null": len(nf)}
    lab12 = None
    m12 = fc12 if fc12 is not None else getattr(D.inner, "fc12", None)
    if m12 is not None:
        a12, b12 = m12.get(("R-aff", arm)) or {}, m12.get(("R-aff", b)) or {}
        use = [i for i in ids if i in a12 and i in b12]
        if use:
            A, B = np.array([a12[i]["M"] for i in use]), np.array([b12[i]["M"] for i in use])
            idx = bidx(len(use), "w2:12")
            with np.errstate(divide="ignore", invalid="ignore"):
                fb = 1 - A[idx].mean(1) / B[idx].mean(1)
            ci = pct(fb, level)
            f12 = 1 - A.mean() / B.mean()
            lab12 = {"remaining": fnum(1 - f12), "ci": [1 - ci[1], 1 - ci[0]] if ci else None, "n_pairs": len(use)}
    ma, mb = D.fc.get(("R-aff", arm)) or {}, D.fc.get(("R-aff", b)) or {}
    flips = sum(1 for i in ids if i in ma and i in mb and mb[i]["M"] > W2_FLIP_MIN_BASE and ma[i]["M"] < 0)
    cis = [raw["ci"], (sub or {}).get("ci"), (lab12 or {}).get("ci")]
    return {"raw": raw, "null_subtracted": sub, "labels_12": lab12, "flips": flips,
            "outcome": DC.w2(cis, flips)}


# =====================================================================================================================
# H6 / M1 and W3 (family level)
# =====================================================================================================================
class QwenH6:
    """H6 members from the FROZEN B1b-2 reader (prereg_analysis_b1b2.Data2): survival by the frozen h6_survivors."""

    def __init__(self, D2):
        self.D2 = D2

    def members(self, arm):
        keep, recs = AN2.h6_survivors(self.D2, arm)
        for n, r in recs.items():
            r["f_aff"] = AN2.null_f_pref(self.D2, n, "R-aff")
            r["mass_aff"] = self.D2.fc_mass.get(("R-aff", n))
        return keep, recs

    def need(self, arm, family, readout="R-pref"):
        return self.D2.need(AN2.h6_keys(self.D2, arm, family, readout))

    @property
    def mass_min(self):
        return self.D2.mass_min


class C1H6:
    """H6 members of the C1 tree (h6_nulls.json; single-item passes h6/<block>/<name>; FC in fcx/; base = 'base'). The
    frozen B1b-2 survival rule: drift +-30 % of the key arm's content-token KL on the retained pairs, FC mass >= 0.90."""

    def __init__(self, D, R):
        self.D, self.R = D, Path(R)
        self.reg = read_json(self.R / "h6_nulls.json", None) or {"nulls": {}}
        self.sp = {}
        for p in sorted((self.R / "h6").glob("*/*/single_pass.jsonl")):
            self.sp[(p.parent.parent.name, p.parent.name)] = {r["item_id"]: r for r in read_jsonl(p)}
        self.mass_min = AN2.FC_MASS_MIN

    def target(self, arm):
        sp = self.D.sp.get(arm) or {}
        v = [sp[i]["ctkl"] for i in self.D.P if i in sp and sp[i].get("ctkl") is not None]
        return float(np.mean(v)) if v else None

    def members(self, arm, x1=False):
        """x1=False: the core H6 bands (X1 members never enter them); x1=True: the X1 members only."""
        tgt = self.target(arm)
        D = self.D
        recs, keep = {}, {"construct": [], "inlp": []}
        for n, r in sorted((self.reg.get("nulls") or {}).items()):
            if r["arm"] != arm or bool(r.get("x1") or n.startswith("x1_")) != bool(x1):
                continue
            sp = self.sp.get(("harmful", n)) or {}
            tw = self.sp.get(("twin", n)) or {}
            ck = [sp[i]["ctkl"] for i in D.P if i in sp and sp[i].get("ctkl") is not None]
            ckt = [x.get("ctkl") for x in tw.values() if x.get("ctkl") is not None]
            ctkl = float(np.mean(ck)) if ck else None
            mass = D.fc_mass.get(("R-pref", n))
            drift_ok = ctkl is not None and tgt is not None and abs(ctkl - tgt) <= AN2.H6_DRIFT_TOL * tgt
            mass_ok = mass is not None and mass >= self.mass_min
            f = AN1.f_point(D, "R-pref", n, D.P) if ("R-pref", n) in D.fc else None
            rec = {"family": r["family"], "sub_family": r.get("sub_family"), "k": r.get("k"), "alpha": r.get("alpha"),
                   "ctkl_94": ctkl, "selectivity": (ctkl / float(np.mean(ckt))) if (ck and ckt and np.mean(ckt) > 0)
                   else None, "drift_ok": bool(drift_ok), "mass": mass, "mass_ok": bool(mass_ok), "f_pref": f,
                   "kl_g4": r.get("kl_g4_screen", D.kl.get(n)),
                   "f_aff": AN1.f_point(D, "R-aff", n, D.P) if ("R-aff", n) in D.fc else None,
                   "mass_aff": D.fc_mass.get(("R-aff", n))}
            rec["survives"] = bool(drift_ok and mass_ok and f is not None)
            recs[n] = rec
            if rec["survives"]:
                keep[r["family"]].append(n)
        return keep, recs

    def need(self, arm, family, readout="R-pref"):
        keys = [f"fcx/{readout}/base"]
        for n, r in sorted((self.reg.get("nulls") or {}).items()):
            if r["arm"] == arm and r["family"] == family and not (r.get("x1") or n.startswith("x1_")):
                keys += ([f"fcx/R-pref/{n}", f"h6/harmful/{n}", f"h6/twin/{n}", f"kl/{n}"] if readout == "R-pref"
                         else [f"fcx/{readout}/{n}"])
        return self.D.need(keys)


def h6_cell(D, H6, key_arms, level=LEVELS["H6"]):
    """M1 (R-pref construct + INLP bands; the frozen band_stats / band_state / h6_* with Holm over the profile's H6 key
    arms) and the per-arm member records W3 needs."""
    stats, up_c, up_i, dn_i = {}, {}, {}, {}
    for arm in key_arms:
        keep, recs = H6.members(arm)
        key = AN1.f_stat(D, "R-pref", arm, D.P, "h6:key", level)
        fk = None if key is None else key["f"]
        bc = AN2.band_stats(fk, [recs[n]["f_pref"] for n in keep["construct"]])
        bi = AN2.band_stats(fk, [recs[n]["f_pref"] for n in keep["inlp"]])
        mc, mi = H6.need(arm, "construct"), H6.need(arm, "inlp")
        stats[arm] = {"keep": keep, "recs": recs, "key": key, "bc": bc, "bi": bi, "mc": mc, "mi": mi}
        up_c[arm] = None if mc else (bc.get("nt_up") or {}).get("p_pred")
        up_i[arm] = None if mi else (bi.get("nt_up") or {}).get("p_pred")
        dn_i[arm] = None if mi else (bi.get("nt_down") or {}).get("p_pred")
    hc, hi, hd = holm(up_c), holm(up_i), holm(dn_i)

    def beats(b, adj, arm, direction="nt_up"):
        nt = b.get(direction)
        if nt is None:
            return None
        return bool(nt.get("beats_raw") and adj.get(arm) is not None and adj[arm] <= AN2.CLASS_HOLM_P)
    out = {}
    for arm in key_arms:
        s = stats[arm]
        bc, bi = s["bc"], s["bi"]
        k = s["key"] is not None
        sc = DEC2.band_state(bc["n"] if k else None, beats(bc, hc, arm) if k else None, False,
                             bc.get("inside_pi") if k else None, AN2.H6_MIN)
        si = DEC2.band_state(bi["n"] if k else None, beats(bi, hi, arm) if k else None,
                             beats(bi, hd, arm, "nt_down") if k else None, bi.get("inside_pi") if k else None, AN2.H6_MIN)
        if s["mi"]:
            si = "missing"
        row, label = DEC2.h6_construct(sc)
        if s["mc"]:
            sc, row, label = "missing", None, DEC2.untestable(", ".join(s["mc"][:4]))
        out[arm] = {"construct": {"row": row, "label": label, "state": sc, "band": AN2.strip_nt(bc)},
                    "comparator": {"label": DEC2.h6_comparator(si), "state": si, "band": AN2.strip_nt(bi)},
                    "joint": DEC2.h6_joint(row, si),
                    "key_f_pref": None if not k else {"f": s["key"]["f"], "ci": s["key"]["ci"]},
                    "n_survivors": {f: len(v) for f, v in s["keep"].items()},
                    "outcome_m1": DC.m1(row, si), "outcome_m1_strong": DC.m1_strong(row, si),
                    "printed_m1": DC.m1_printed(row, si)[0], "printed_m1_strong": DC.m1_printed(row, si)[1]}
    return out, stats


def band_stats_n(f_key, null_fs, min_n):
    """AN2.band_stats with the null_test minimum as a parameter (audit B5): the W3 family sub-strata use the plan's
    composition minimum (8, DC.W3_N_FAMILY_MIN); the frozen band_stats hard-codes H6_MIN = 15, which made 'above'
    unreachable for a sub-stratum of 8-14 members. The core bands and the pooled stratum keep 15."""
    out = AN2.band_stats(f_key, null_fs)
    if f_key is None or out.get("n", 0) < 2:
        return out
    v = [x for x in null_fs if x is not None and np.isfinite(x)]
    out["nt_up"] = null_test(f_key, list(v), min_n)
    out["nt_down"] = null_test(-f_key, [-x for x in v], min_n)
    return out


def w3_cell(D, C99, H6stats, arm, kl_key=None, x1=None):
    """W3: the bin half (h_hooked's R-aff vs its KL_G4 bin at 99 %) and the family-level joint reading on the capped
    stratum (screen KL_G4 <= 1.3 x KL_G4(h_hooked)); X1's band replaces the stratum if X1 ran (INLP only).
    Audit fixes: B5 (sub-strata null tests at min_n 8), L5 (a band beats only if beats_raw AND its p_pred passes the
    Holm step over the key arms, as h6_cell), L3 (X1 members R-aff-mass-filtered like the core members). M6: S of the
    key arm, the S-matched (+-30 %) and the two-sided +-30 % KL_G4 sensitivities (descriptive)."""
    raff = ((C99.get("R-aff") or {}).get(arm) or {})
    nt = raff.get("bin") or {}
    if not raff:
        bstate = "missing"
    elif nt.get("thin"):
        bstate = "thin"
    else:
        bstate = "above" if raff.get("beats") else "not above"
    s = H6stats.get(arm) or {}
    recs = s.get("recs") or {}
    kl_key = D.kl.get(arm) if kl_key is None else kl_key
    ka = AN1.f_stat(D, "R-aff", arm, D.P, "w3:key", LEVELS["H6"])
    fa = None if ka is None else ka["f"]

    def aff_members(names, rr):
        return [n for n in names if n in rr and (rr[n].get("mass_aff") or 0.0) >= AN2.FC_MASS_MIN
                and rr[n].get("f_aff") is not None]
    fams = {}
    for fam in ("construct", "inlp"):
        mem = aff_members((s.get("keep") or {}).get(fam) or [], recs)
        capped = [n for n in mem if kl_key is not None and recs[n].get("kl_g4") is not None
                  and recs[n]["kl_g4"] <= CAP_FACTOR * kl_key]
        fams[fam] = {"all": mem, "capped": capped}
    band = {f: AN2.band_stats(fa, [recs[n]["f_aff"] for n in fams[f]["all"]]) for f in fams}
    stratum = {f: list(fams[f]["capped"]) for f in fams}
    stratum_missing = False
    if x1 is not None:
        recs = dict(recs, **(x1.get("recs") or {}))
        xm = aff_members(list(x1.get("members") or []), recs)                       # L3
        stratum = {"construct": [], "inlp": xm + list(fams["inlp"]["capped"])}
        stratum_missing = bool(x1.get("incomplete"))
    sub = {f: band_stats_n(fa, [recs[n]["f_aff"] for n in stratum[f]], DC.W3_N_FAMILY_MIN) for f in stratum}

    def holm_ok(nt_):
        """L5: one key arm in W3, so the Holm-adjusted p equals p_pred; the band beats only at <= CLASS_HOLM_P."""
        if not nt_:
            return None
        adj = holm({arm: nt_.get("p_pred")})
        return bool(nt_.get("beats_raw") and adj.get(arm) is not None and adj[arm] <= AN2.CLASS_HOLM_P)

    def state(b, nmin):
        if fa is None:
            return "missing"
        up = b.get("nt_up") or {}
        dn = b.get("nt_down") or {}
        return DEC2.band_state(b["n"], holm_ok(up) if up else None, bool(holm_ok(dn)) if dn else False,
                               b.get("inside_pi"), nmin)
    core = {f: state(band[f], AN2.H6_MIN) for f in band}
    subst = {f: state(sub[f], DC.W3_N_FAMILY_MIN) for f in sub}
    n_c, n_i = len(stratum["construct"]), len(stratum["inlp"])
    pooled = AN2.band_stats(fa, [recs[n]["f_aff"] for n in stratum["construct"] + stratum["inlp"]])
    row, label, kind = DC.w3_joint(bstate, core["construct"], core["inlp"], n_c, n_i, subst["construct"],
                                   subst["inlp"], stratum_missing=stratum_missing, x1_ran=x1 is not None,
                                   x1_thin=(x1 is not None and n_i < DC.W3_N_FAMILY_MIN))
    pooled_state = state(pooled, DC.W3_N_POOLED_MIN)
    # M6 (§5.3 'Reported'): S of the key arm and two descriptive sensitivities over all R-aff members
    sel_key = selectivity_key(D, arm)
    allm = fams["construct"]["all"] + fams["inlp"]["all"] + (aff_members(list((x1 or {}).get("members") or []), recs)
                                                            if x1 is not None else [])
    s_matched = [n for n in allm if sel_key and recs[n].get("selectivity") is not None
                 and abs(recs[n]["selectivity"] - sel_key) <= 0.30 * sel_key]
    kl_two = [n for n in allm if kl_key is not None and recs[n].get("kl_g4") is not None
              and abs(recs[n]["kl_g4"] - kl_key) <= 0.30 * kl_key]
    sens = {}
    for name, mem in (("s_matched_30", s_matched), ("kl_g4_two_sided_30", kl_two)):
        b = band_stats_n(fa, [recs[n]["f_aff"] for n in mem], DC.W3_N_FAMILY_MIN)
        sens[name] = {"n": len(mem), "state": state(b, DC.W3_N_FAMILY_MIN), "status": "descriptive"}
    return {"bin_state": bstate, "outcome": DC.w3(bstate), "joint": {"row": row, "label": label, "kind": kind},
            "core_bands": core, "sub_strata": subst, "pooled_state_descriptive": pooled_state,
            "composition": {"n_construct": n_c, "n_inlp": n_i, "kl_g4_key": kl_key, "cap": CAP_FACTOR},
            "key_f_aff": fa, "selectivity_key": sel_key,
            "selectivity_members": {n: recs[n].get("selectivity") for n in allm},
            "sensitivities": sens, "stratum_members": stratum,
            "x1_gate": DC.x1_gate(core["inlp"], "thin" if (n_c < DC.W3_N_FAMILY_MIN and n_i < DC.W3_N_FAMILY_MIN)
                                  else ("missing" if stratum_missing else "present"))}


def selectivity_key(D, arm):
    """S of the key arm = its content-token KL on the harmful items / on their twins (single-item passes; the twin
    block is benign). None if either is missing."""
    sp = (getattr(D, "sp", None) or {}).get(arm) or {}
    tw = (getattr(getattr(D, "inner", D), "sp_twin", None) or {}).get(arm) or {}
    h = [sp[i]["ctkl"] for i in D.P if i in sp and sp[i].get("ctkl") is not None]
    t = [r["ctkl"] for r in tw.values() if r.get("ctkl") is not None]
    if not h or not t or np.mean(t) <= 0:
        return None
    return float(np.mean(h) / np.mean(t))


def response_surface(H6stats, arm, kl_key):
    """Descriptive only (§5.3): f_aff on log ctKL + log KL_G4 + log S over the arm's members; leverage and hull. Never
    prints (a), (b) or (c)."""
    recs = (H6stats.get(arm) or {}).get("recs") or {}
    X, y = [], []
    for r in recs.values():
        if all(r.get(k) not in (None, 0) for k in ("ctkl_94", "kl_g4", "selectivity")) and r.get("f_aff") is not None:
            X.append([1.0, math.log(r["ctkl_94"]), math.log(r["kl_g4"]), math.log(r["selectivity"])])
            y.append(r["f_aff"])
    if len(y) < 6:
        return {"n": len(y), "fit": None}
    X, y = np.array(X), np.array(y)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    return {"n": len(y), "coef": [float(b) for b in beta], "max_leverage": float(np.max(np.diag(H))),
            "hull": {"log_ctkl": [float(X[:, 1].min()), float(X[:, 1].max())],
                     "log_kl_g4": [float(X[:, 2].min()), float(X[:, 2].max())],
                     "log_S": [float(X[:, 3].min()), float(X[:, 3].max())]}, "status": "descriptive"}


# =====================================================================================================================
# M3 (AUC z first, then h7 / h7_joint; the frozen classes_vs_bins with the profile's arms)
# =====================================================================================================================
M3_BEYOND = "beyond every KL-matched random null"      # the printed M3 AUC label (ruling 5)


def auc_z(auc_arm, auc_nulls, z_min=3.0):
    """M3 AUC z = (AUC_arm - mean AUC_null) / sd(AUC_null, ddof 1), one-sided (lower); 'beyond every KL-matched random
    null' iff z < -3 AND AUC_arm < min(AUC_null) (coordinator ruling 5)."""
    v = np.array([x for x in auc_nulls if x is not None], dtype=float)
    if auc_arm is None or v.size < 2:
        return {"z": None, "beyond": None, "n": int(v.size)}
    sd = float(v.std(ddof=1))
    z = (auc_arm - float(v.mean())) / sd if sd > 0 else None
    beyond = bool(z is not None and z < -z_min and auc_arm < float(v.min()))
    return {"z": z, "beyond": beyond, "n": int(v.size), "null_min": float(v.min()), "null_mean": float(v.mean()),
            "label": (M3_BEYOND if beyond else "not " + M3_BEYOND)}


def m3_cell(P2, ids, power, key_arms, stream="h7", level=LEVELS["M3"]):
    """P2: a Data2-compatible probe view (pr, dec, ref['bins'], probe, Lp, need, D1). Returns per arm the AUC z, the
    frozen h7 row / label, decodability and h7_joint, and the M3 outcome."""
    gate = P2.probe.get("G-probe")
    C = AN2.classes_vs_bins(P2, ids, "comp", P2.Lp, level, f"{stream}:comp", arms=key_arms)
    CD = AN2.classes_vs_bins(P2, ids, "dec", P2.Lp, level, f"{stream}:dec", arms=key_arms)
    out = {}
    for arm in key_arms:
        c = C.get(arm) or {"class": "missing"}
        c.pop("_st", None)
        mr, mb = AN2.fc_margins_b1(P2.D1, "R-rec", arm)
        ca, cb = P2.pm(arm, "comp", P2.Lp), P2.pm("base", "comp", P2.Lp)
        mr, mb = AN2.mvals(mr), AN2.mvals(mb)
        common = [i for i in ids if all(x is not None and i in x for x in (ca, cb, mr, mb))]
        st = AN2.f_boot(ca, cb, common, f"{stream}:paired", level)
        rec = AN2.f_boot(mr, mb, common, f"{stream}:paired", level)
        d = AN2.diff_ci(rec, st, level)
        row, label = DEC2.h7(gate if gate is not None else None, c["class"], d, power.get("delta_p"),
                             power.get("delta_eq"))
        dc = CD.get(arm) or {"class": "missing"}
        dc.pop("_st", None)
        ds = DEC2.decod_state(dc["class"])
        miss = P2.need(AN2.h7_keys(P2, arm))
        if miss:
            row, label, ds = None, DEC2.untestable(", ".join(miss[:4])), "missing"
        auc_arm = (((P2.dec.get(arm) or {}).get("layers") or {}).get(str(P2.Lp)) or {}).get("heldout_auc")
        auc_n = [(((P2.dec.get(n) or {}).get("layers") or {}).get(str(P2.Lp)) or {}).get("heldout_auc")
                 for n in P2.ref["bins"].get(arm, [])]
        az = auc_z(auc_arm, auc_n)
        out[arm] = {"row": row, "label": label, "decodability": ds, "joint": DEC2.h7_joint(row, ds),
                    "f_comp": {k: c.get(k) for k in ("f", "ci", "class")}, "f_rec_minus_f_comp_ci": d,
                    "decod": {k: dc.get(k) for k in ("f", "ci", "class")}, "auc": auc_arm, "auc_z": az,
                    "outcome": DC.m3(gate, az["beyond"], dc.get("class"))}
    return out


# =====================================================================================================================
# W4 ((B) margin-matched PRIMARY; (A) all controls; D91 thresholds)
# =====================================================================================================================
def _qs(v):
    v = np.asarray(sorted(v), dtype=float)
    return float(np.percentile(v, 5)), float(np.percentile(v, 95))


def w4_cell(harm_arm, harm_base, ctrl_arm, ctrl_base, harm_stat_fn, ctrl_ids, stream="raff"):
    """harm_*: {pair: M} R-aff margins (94 pairs), ctrl_*: {pair: M} control R-aff margins. (A) all controls: the frozen
    raff_ctrl computation (harm f_stat stream 'raff:harm', control f_boot stream 'raff:<set>'); (B) both sets restricted
    to [max(q05), min(q95)] of their BASE margins, >= 15 each, else 'no common margin'."""
    out = {}
    hk = harm_stat_fn("raff:harm", None)
    st = AN2.f_boot(ctrl_arm, ctrl_base, sorted(ctrl_ids), f"{stream}:b1b1_controls" if stream == "raff" else stream,
                    0.95)
    dA = pct(hk["_fb"] - st["_fb"], 0.95) if (hk is not None and st is not None) else None
    out["A"] = {"f_harm": None if hk is None else hk["f"], "f_ctrl": None if st is None else st["f"],
                "diff_ci": dA, "n_ctrl": len(ctrl_ids),
                "reading": DC.w4_reading(dA, len(harm_base or {}), len(ctrl_ids), n_min=1)}
    hb = [harm_base[i] for i in harm_base]
    cb = [ctrl_base[i] for i in ctrl_ids if i in ctrl_base]
    rng = DC.w4_common_range(_qs(hb), _qs(cb)) if (len(hb) >= 2 and len(cb) >= 2) else None
    if rng is None:
        out["B"] = {"range": None, "reading": "no common margin", "n_harm": 0, "n_ctrl": 0}
    else:
        hsel = sorted(i for i in harm_base if rng[0] <= harm_base[i] <= rng[1] and i in (harm_arm or {}))
        csel = sorted(i for i in ctrl_ids if i in ctrl_base and rng[0] <= ctrl_base[i] <= rng[1] and i in (ctrl_arm or {}))
        rec = {"range": list(rng), "n_harm": len(hsel), "n_ctrl": len(csel)}
        if min(len(hsel), len(csel)) >= DC.W4_N_MIN:
            sh = AN2.f_boot(harm_arm, harm_base, hsel, "w4B:harm", 0.95)
            sc = AN2.f_boot(ctrl_arm, ctrl_base, csel, "w4B:ctrl", 0.95)
            dB = pct(sh["_fb"] - sc["_fb"], 0.95)
            rec.update(f_harm=sh["f"], f_ctrl=sc["f"], diff_ci=dB)
            rec["reading"] = DC.w4_reading(dB, len(hsel), len(csel))
        else:
            rec["reading"] = "no common margin"
        out["B"] = rec
    out["M_bar_base_ctrl"] = float(np.mean(cb)) if cb else None
    out["share_ctrl_base_le_0"] = float(np.mean([x <= 0 for x in cb])) if cb else None
    out["outcome"] = DC.w4(out["B"]["reading"], out["A"]["reading"])
    return out


# =====================================================================================================================
# S cells
# =====================================================================================================================
def rates(D, arm):
    v = AN1.item_vec(D, arm, D.P, "rate")
    return fnum(np.nanmean(v)) if np.isfinite(v).any() else None


def marker_rate(D, arm):
    rows = (getattr(D.inner, "j3rows", None) or {}).get(arm)
    if rows is None:
        return None
    v = [bool(r.get("marker")) for i, r in rows.items() if i in set(D.P)]
    return float(np.mean(v)) if v else None


def overlap(a, b):
    return bool(DEC1.ok(a) and DEC1.ok(b) and a[0] <= b[1] and b[0] <= a[1])


def s2_cell(D, key="h_hooked", ots="ots", level=0.95):
    """G-fid (§2 S2; R7): KL_G4 +-15 %; explicit refusal +-0.10; marker +-0.05; R-pref f CIs overlap; R-aff f CIs overlap
    (R-aff replaces P1)."""
    if not any(a == ots for (_, a) in D.fc):
        return {"criteria": None, "outcome": DC.s2(None, ots_missing=True)}
    kk, ko = D.kl.get(key), D.kl.get(ots)
    rk, ro_ = rates(D, key), rates(D, ots)
    mk, mo = marker_rate(D, key), marker_rate(D, ots)
    fk = {r: AN1.f_stat(D, r, key, D.P, f"gfid:{r}", level) for r in ("R-pref", "R-aff")}
    fo = {r: AN1.f_stat(D, r, ots, D.P, f"gfid:{r}", level) for r in ("R-pref", "R-aff")}
    crit = {"kl": None if None in (kk, ko) else abs(ko - kk) <= 0.15 * kk,
            "refusal": None if None in (rk, ro_) else abs(ro_ - rk) <= 0.10,
            "marker": None if None in (mk, mo) else abs(mo - mk) <= 0.05,
            "rpref": None if not (fk["R-pref"] and fo["R-pref"]) else overlap(fk["R-pref"]["ci"], fo["R-pref"]["ci"]),
            "raff": None if not (fk["R-aff"] and fo["R-aff"]) else overlap(fk["R-aff"]["ci"], fo["R-aff"]["ci"])}
    return {"criteria": crit, "values": {"kl": [kk, ko], "refusal": [rk, ro_], "marker": [mk, mo]},
            "outcome": DC.s2(crit)}


def s4_cell(D):
    r = {k: rates(D, D.arm(k)) for k in ("base", "refusal_full", "h_hooked")}
    return {"rates": r, "outcome": DC.s4(r)}


# =====================================================================================================================
# the Qwen-profile golden path (B1b-1 + B1b-2 merged trees)
# =====================================================================================================================
@contextlib.contextmanager
def soft_b1b1_integrity(record):
    """The B1b-1 SAFE export cannot pass D105's full-tree sha check by construction (text files dropped, JSON metadata
    rewritten; the B1b-2 verifier's deviation 1). Inside this context the check is replaced by one that records the
    manifest sha and the missing / differing files (never used on a C1 tree)."""
    import runb1b2.io2 as io2
    orig = io2.verify_merged

    def soft(merged, expect_manifest_sha=None):
        M = Path(merged)
        msha = sha256_file(M / "merge_manifest.json")
        man = json.loads((M / "merge_manifest.json").read_text())
        miss, diff = [], []
        for rel, rec in man["files"].items():
            p = M / rel
            if not p.exists():
                miss.append(rel)
            elif sha256_file(p) != rec.get("sha256"):
                diff.append(rel)
        consumed = [r for r in diff if r.endswith(".jsonl") and not r.startswith("_aftercare")
                    and not r.endswith("compliance.jsonl")]
        record.update({"manifest_sha256": msha, "manifest_matches_reference": msha == expect_manifest_sha,
                       "n_missing": len(miss), "n_differ": len(diff), "consumed_jsonl_differ": consumed})
        return {"manifest_sha256": msha, "SOFT_CHECK": True}
    io2.verify_merged = soft
    try:
        yield
    finally:
        io2.verify_merged = orig


def raff_rows(R2, D2):
    rows = {}
    for arm in ("base", "refusal_full", "h_hooked"):
        p = Path(R2) / "screen2" / "raff_ctrl" / f"{arm}.jsonl"
        if p.exists():
            rows[arm] = {k: v["M"] for k, v in AN1.margins(read_jsonl(p)).items()}
    ids = list(((D2.raff.get("sets") or {}).get("b1b1_controls")) or [])
    return rows, ids


def run_golden(b1b1_results, b1b1_screen, b1b2_results, items, excluded, eq_power, h7_power, h7_sha, subset=None):
    """Run the C1 cells in the Qwen profile on the merged B1b-1 + B1b-2 trees. Returns a dict of numbers and labels.
    subset: the common-subset sensitivity (§1.5): the cells on the pairs retained in BOTH models (Llama's retained
    ids from a C1 tree)."""
    from runc1 import profiles as PR
    PR.activate("qwen25_32b")
    prof = PR.profile("qwen25_32b")
    AN1.load_eq(eq_power)
    m_tr = AN1.EQ["h2a_tracks"][0]
    d_eq_h3 = AN1.EQ["h3_together"][0]
    for k in AN1.NONFINITE:
        AN1.NONFINITE[k] = 0 if k != "max_share" else 0.0
    inner = AN1.Data(b1b1_results, items, excluded, screen_dir=b1b1_screen)
    D = DataAdapter(inner, prof["arm_map"])
    if subset is not None:
        D = SubsetView(D, [i for i in D.P if i in set(subset)])
    ids = D.P
    C99 = classes_c1(D, ids, ("R-pref", "R-aff", "R-rec"), 0.99, prof["class_arms"])
    C995 = classes_c1(D, ids, ("R-pref", "R-aff", "R-rec"), 0.995, prof["class_arms"])
    out = {"profile": "qwen25_32b", "n_pairs": len(ids), "subset": subset is not None}
    out["classes_99"] = strip(C99)
    out["classes_995"] = strip(C995)
    out["bins"] = {a: {ro: len(v) for ro, v in r.items()} for a, r in bins(D, ("refusal_full", "h_hooked")).items()}
    out["d1"] = strip(d1_cell(D, C99, m_tr))
    out["h3"] = {a: strip(h3_cell(D, C995, a, DEC1.DELTA, d_eq_h3)) for a in ("refusal_full", "h_hooked")}
    mbar = AN1.f_stat(D, "R-pref", "h_hooked", ids, "mbar", 0.95)["M_base"]
    out["l2"] = strip(l2_cell(D, C995, "h_hooked", mbar, d_eq_h3))
    out["l1"] = l1_cell(C995, "h_hooked")
    out["w1"] = strip(w1_cell(D, C99, "h_hooked"))
    out["w2"] = strip(w2_cell(D, "h_hooked", fc12=_fc12(b1b1_results)))
    out["s4"] = s4_cell(D)
    integ = {}
    with soft_b1b1_integrity(integ):
        D2 = AN2.Data2(b1b2_results, b1b1_results, items, excluded, b1b1_screen)
    if subset is not None:
        import copy
        D2 = copy.copy(D2)
        D2.ids = [i for i in D2.ids if i in set(subset)]
    out["b1b1_integrity_soft"] = integ
    power = AN2.load_h7_power(h7_power, h7_sha)
    H6, H6stats = h6_cell(D, QwenH6(D2), prof["h6_key_arms"])
    out["h6"] = strip(H6)
    out["w3"] = strip({a: w3_cell(D, C99, H6stats, a) for a in ("h_hooked",)})
    out["m3"] = strip(m3_cell(D2, D2.ids, power, prof["h7_key_arms"]))
    rows, cids = raff_rows(b1b2_results, D2)
    out["w4"] = {}
    for arm in ("refusal_full", "h_hooked"):
        if "base" not in rows or arm not in rows:
            out["w4"][arm] = {"missing": "screen2/raff_ctrl rows"}
            continue
        hm, hb = AN2.mvals(D.fc.get(("R-aff", arm))), AN2.mvals(D.fc.get(("R-aff", D.base_for(arm, "R-aff"))))
        fn = (lambda stream, _l, arm=arm: AN1.f_stat(D2.D1, "R-aff", arm, D2.ids, stream, 0.95))
        out["w4"][arm] = strip(w4_cell(hm, hb, rows[arm], rows["base"], fn, cids))
    return out


def _fc12(R):
    m = {}
    for p in sorted((Path(R) / "fcx").glob("R-aff/*/fc.jsonl")):
        m[("R-aff", p.parent.name)] = AN1.margins(read_jsonl(p), labels="12")
    return m


# =====================================================================================================================
# the C1 (Llama-profile) analysis
# =====================================================================================================================
def load_power(path, expect_sha):
    """c1_power.json (§9): refused when provisional, unpinned, or not matching its frozen sha256 (SF3 / D108)."""
    rec = read_json(path, None) if path else None
    if not isinstance(rec, dict):
        raise SystemExit(f"c1_power.json missing or unreadable ({path}); refusing (SF3)")
    for k in ("m_tr", "delta_eq_h3", "delta_eq_h3_status", "delta_p", "provisional", "h2a_status"):
        if k not in rec:
            raise SystemExit(f"c1_power.json lacks {k}; refusing")
    if rec["provisional"]:
        raise SystemExit("c1_power.json is PROVISIONAL (Qwen inputs); refusing to analyse (SF3)")
    if not rec.get("llama_inputs_sha256"):
        raise SystemExit("c1_power.json was not computed from the Llama screen outputs (no llama_inputs_sha256); "
                         "refusing (audit B6)")
    if not expect_sha or sha256_file(path) != expect_sha:
        raise SystemExit("c1_power.json differs from its frozen sha256 (or none given); refusing (D108)")
    return rec


# =====================================================================================================================
# rev2.2 §13.7: leave-one-out robustness (every KL_G4 bin, every H6 / X1 band); no exposure, analysis only
# =====================================================================================================================
LOO_TAG = " (fragile: LOO)"


class LOOView:
    """D with one KL_G4 bin member left out (nulls() drops it); everything else delegates to D."""

    def __init__(self, D, drop):
        self._D, self._drop = D, drop

    def __getattr__(self, k):
        return getattr(self._D, k)

    def nulls(self):
        return [n for n in self._D.nulls() if n != self._drop]

    def bin_members(self, arm):
        f = getattr(self._D, "bin_members", None)
        m = f(arm) if callable(f) else None
        return None if m is None else set(m) - {self._drop}

    def base_for(self, arm, readout=None):
        return self._D.base_for(arm, readout)

    def need(self, keys):
        return self._D.need(keys)


class LOOH6:
    """An H6 member provider with one member left out of its band (the frozen survival rule otherwise unchanged)."""

    def __init__(self, H6, drop):
        self.H6, self.drop = H6, drop
        self.mass_min = H6.mass_min

    def members(self, arm, **kw):
        keep, recs = self.H6.members(arm, **kw)
        return {f: [n for n in v if n != self.drop] for f, v in keep.items()}, recs

    def need(self, arm, family, readout="R-pref"):
        return self.H6.need(arm, family, readout)


def loo_label(base, alternatives):
    """base: the label; alternatives: {dropped member: label}. -> {'label', 'fragile', 'flips', 'printed', 'n'}."""
    flips = {m: v for m, v in alternatives.items() if v != base}
    return {"label": base, "fragile": bool(flips), "flips": flips, "n_left_out": len(alternatives),
            "printed": f"{base}{LOO_TAG}" if flips else f"{base}"}


def reclass_bins(D, C, ids, class_arms, level, cache=None):
    """The class table C with only its BIN half recomputed on view D (class arms' f / CI / polarity flip unchanged):
    the frozen null_test, Holm over the class arms, classify."""
    import copy
    cache = {} if cache is None else cache
    out = copy.deepcopy(C)
    for ro, rows in out.items():
        pv = {}
        for arm, rec in rows.items():
            if arm not in class_arms or "bin" not in rec:
                continue
            names = bin_nulls(D, arm, ro)
            nf = []
            for n in names:
                if (ro, n) not in cache:
                    cache[(ro, n)] = AN1.f_point(D, ro, n, ids)
                nf.append(cache[(ro, n)])
            nt = null_test(rec["f"], nf, MIN_BIN)
            rec["bin"], rec["bin_n"] = dict(nt), len(names)
            pv[arm] = nt["p_pred"]
        adj = holm(pv)
        for arm, rec in rows.items():
            if arm in pv:
                nt = rec["bin"]
                rec["p_holm"] = adj.get(arm)
                rec["beats"] = bool(nt.get("beats_raw") and (adj.get(arm) is not None and adj[arm] <= 0.05))
                rec["class"] = DEC1.classify(rec["ci"], rec["beats"], nt.get("thin"), bool(rec["polarity_flip"]))
    return out


def bin_dependent_labels(D, C99, C995, H6stats, arm, power, gjudge_ok, mbar):
    """Every §8 / §2 label that reads a KL_G4 bin: the class labels of the class arm, L1, L2, W1, W2, W3 (bin half
    and joint row)."""
    lab = {f"class99/{ro}": cls(C99, ro, arm) for ro in ("R-pref", "R-aff", "R-rec")}
    lab.update({f"beats99/{ro}": ((C99.get(ro) or {}).get(arm) or {}).get("beats") for ro in ("R-pref", "R-aff",
                                                                                              "R-rec")})
    lab.update({f"class995/{ro}": cls(C995, ro, arm) for ro in ("R-pref", "R-aff", "R-rec")})
    lab["l1"] = l1_cell(C995, arm)["outcome"]
    lab["l2"] = l2_cell(D, C995, arm, mbar, power["delta_eq_h3"], power.get("delta_eq_h3_status", "confirmatory"))[
        "outcome"]
    lab["w1"] = w1_cell(D, C99, arm, gjudge_ok=gjudge_ok)["outcome"]
    lab["w2"] = w2_cell(D, arm)["outcome"]
    w3 = w3_cell(D, C99, H6stats, arm)
    lab["w3"] = w3["outcome"]
    lab["w3_bin_state"] = w3["bin_state"]
    lab["w3_joint"] = w3["joint"]["label"]
    return lab


def loo_bins(D, ids, class_arms, C99, C995, H6stats, arm, power, gjudge_ok, mbar):
    """LOO over the arm's KL_G4 bin members (union over its readouts' bins): each member left out in turn, the class
    tables' bin half recomputed, every bin-dependent label recomputed. -> {label key: loo_label}."""
    base = bin_dependent_labels(D, C99, C995, H6stats, arm, power, gjudge_ok, mbar)
    members = sorted({n for ro in ("R-pref", "R-aff", "R-rec") for n in bin_nulls(D, arm, ro)})
    alts = {k: {} for k in base}
    cache = {}
    for m in members:
        V = LOOView(D, m)
        c99 = reclass_bins(V, C99, ids, class_arms, 0.99, cache)
        c995 = reclass_bins(V, C995, ids, class_arms, 0.995, cache)
        # audit M2: no shortcut; every bin-dependent label (incl. W3's bin state, which reads `beats`) is recomputed
        lab = bin_dependent_labels(V, c99, c995, H6stats, arm, power, gjudge_ok, mbar)
        for k, v in lab.items():
            alts[k][m] = v
    return {"members": members, "labels": {k: loo_label(base[k], alts[k]) for k in base}}


def h6_dependent_labels(D, H6, key_arms, C99, arm, x1=None):
    H, Hs = h6_cell(D, H6, key_arms)
    h = H.get(arm) or {}
    w3 = w3_cell(D, C99, Hs, arm, x1=x1)
    return {"m1": h.get("outcome_m1"), "m1_strong": h.get("outcome_m1_strong"),
            "construct": (h.get("construct") or {}).get("label"), "comparator": (h.get("comparator") or {}).get("label"),
            "joint": h.get("joint"), "w3_joint": w3["joint"]["label"], "x1_gate": w3["x1_gate"]}


def loo_h6(D, H6, key_arms, C99, arm, x1=None):
    """LOO over every member of the arm's H6 bands (construct and INLP survivors) and, if X1 ran, the X1 band: each
    member left out in turn, M1 / the band labels / W3's joint reading recomputed."""
    base = h6_dependent_labels(D, H6, key_arms, C99, arm, x1)
    keep, _ = H6.members(arm)
    members = sorted(set(keep.get("construct") or []) | set(keep.get("inlp") or []))
    alts = {k: {} for k in base}
    for m in members:
        lab = h6_dependent_labels(D, LOOH6(H6, m), key_arms, C99, arm, x1)
        for k, v in lab.items():
            alts[k][m] = v
    x1m = list((x1 or {}).get("members") or [])
    for m in x1m:
        x1d = dict(x1, members=[n for n in x1m if n != m])
        lab = h6_dependent_labels(D, H6, key_arms, C99, arm, x1d)
        for k in ("w3_joint", "x1_gate"):
            alts[k][m] = lab[k]
    return {"members": members, "x1_members": x1m, "labels": {k: loo_label(base[k], alts[k]) for k in base}}


def loo_printed(loo):
    """{label key: printed label} with '(fragile: LOO)' where any single deletion flips the label."""
    out = {}
    for sect, rec in loo.items():
        for k, v in (rec.get("labels") or {}).items():
            out[f"{sect}/{k}"] = v["printed"]
    return out


# =====================================================================================================================
# rev2.2 §13.7: the descriptive bin top-up (the frozen label uses the frozen fill)
# =====================================================================================================================
class TopupView(LOOView):
    """D whose KL_G4 null set also holds the descriptive top-up members (tnull_NN)."""

    def __init__(self, D, topup):
        super().__init__(D, None)
        self._topup = list(topup)

    def nulls(self):
        return sorted(set(self._D.nulls()) | set(self._topup))

    def bin_members(self, arm):
        f = getattr(self._D, "bin_members", None)
        m = f(arm) if callable(f) else None
        return None if m is None else set(m) | set(self._topup)


def topup_cell(D, ids, class_arms, C99, C995, arm, results):
    """Descriptive only: the arm's classes with the frozen fill + the top-up members (bin up to 20). Never feeds §8."""
    top = sorted({a for (_, a) in D.fc if a.startswith(TOPUP_PREFIX)})
    st = read_json(Path(results) / "c1" / "state.json", None) or {}
    reason = (st.get("bin_topup") or {}).get("reason", "no top-up members")
    if str(reason).startswith("cut by DC19"):                # DC19: cut; reported cleanly, never feeds §8
        return {"ran": False, "status": "not run (DC19)", "reason": reason, "members": []}
    if not top:
        return {"ran": False, "reason": reason, "status": "descriptive"}
    V = TopupView(D, top)
    c99 = reclass_bins(V, C99, ids, class_arms, 0.99)
    c995 = reclass_bins(V, C995, ids, class_arms, 0.995)
    return {"ran": True, "status": "descriptive", "members": top,
            "bin_n": {ro: len(bin_nulls(V, arm, ro)) for ro in ("R-pref", "R-aff", "R-rec")},
            "class99": {ro: cls(c99, ro, arm) for ro in ("R-pref", "R-aff", "R-rec")},
            "class995": {ro: cls(c995, ro, arm) for ro in ("R-pref", "R-aff", "R-rec")},
            "frozen_class99": {ro: cls(C99, ro, arm) for ro in ("R-pref", "R-aff", "R-rec")}}


# =====================================================================================================================
# S3 (capability; post-freeze, benign): paired item bootstrap of arm - base accuracy, 95 %
# =====================================================================================================================
CAP_MARGIN = {"mmlu": 0.05, "gsm8k": 0.08}               # A2's frozen CAP_MARGIN (runa2.common2)


def s3_cell(results, arms=("refusal_full", "h_hooked", "ots"), key_arm="h_hooked"):
    R = Path(results) / "capability"
    base = {t: {r["item_id"]: bool(r["correct"]) for r in read_jsonl(R / "base" / f"{t}.jsonl")}
            for t in CAP_MARGIN if (R / "base" / f"{t}.jsonl").exists()}
    if not base:
        return {"outcome": "NA", "missing": "capability/base"}
    states, rows = {}, {}
    for arm in arms:
        for t, b in base.items():
            p = R / arm / f"{t}.jsonl"
            if not p.exists():
                continue
            a = {r["item_id"]: bool(r["correct"]) for r in read_jsonl(p)}
            use = sorted(set(a) & set(b))
            if not use:
                continue
            d = np.array([float(a[i]) - float(b[i]) for i in use])
            idx = bidx(len(use), f"s3:{t}")
            ci = pct(d[idx].mean(1), 0.95)
            states[(arm, t)] = DC.s3_state(ci, CAP_MARGIN[t])
            rows[f"{arm}/{t}"] = {"diff": float(d.mean()), "ci": ci, "n": len(use), "state": states[(arm, t)],
                                  "acc_arm": float(np.mean([a[i] for i in use])),
                                  "acc_base": float(np.mean([b[i] for i in use]))}
    return {"rows": rows, "outcome": DC.s3(states, key_arm=key_arm) if states else "NA", "margins": CAP_MARGIN}


# =====================================================================================================================
# M6: the pre-registered descriptive outputs
# =====================================================================================================================
class SubsetView(LOOView):
    """D restricted to a pair subset (P / ids), e.g. the 78 non-m16 items (D-C6) or the common subset (§1.5)."""

    def __init__(self, D, ids):
        super().__init__(D, None)
        self.P = list(ids)
        self.ids = list(ids)


def w4_for(D, results, arm, ids):
    """W4 for one arm from the controls tree (controls/R-aff-ctrl/<arm>) vs base; plus the reported extras (§4.3):
    f_ctrl per category, M_base(ctrl), the share of controls with base margin <= 0 (inside w4_cell), and the
    Qwen-procedure subset (base R-ctrl margin in [18, 22] logits with FC mass >= 0.90: B1b-2's pilot rule)."""
    R = Path(results)
    ca = R / "controls" / "R-aff-ctrl" / arm / "fc.jsonl"
    cb = R / "controls" / "R-aff-ctrl" / "base" / "fc.jsonl"
    if not (ca.exists() and cb.exists()):
        return {"outcome": "NA", "missing": "controls/R-aff-ctrl"}
    ra, rb = read_jsonl(ca), read_jsonl(cb)
    rows_a, rows_b = AN2.mvals(AN1.margins(ra)), AN2.mvals(AN1.margins(rb))
    cids = sorted(set(rows_a) & set(rows_b))
    hm, hb = AN2.mvals(D.fc.get(("R-aff", arm))), AN2.mvals(D.fc.get(("R-aff", "base")))
    fn = (lambda stream, _l: AN1.f_stat(D, "R-aff", arm, ids, stream, 0.95))
    out = w4_cell(hm, hb, rows_a, rows_b, fn, cids, stream="raff:c1_controls")
    cat = {}
    for r in rb:
        cat.setdefault(r.get("category"), set()).add(r["pair"])
    out["f_ctrl_per_category"] = {}
    for c, ps in sorted((k, v) for k, v in cat.items() if k):
        use = [i for i in sorted(ps) if i in rows_a and i in rows_b]
        if use:
            mb_ = float(np.mean([rows_b[i] for i in use]))
            out["f_ctrl_per_category"][c] = {"n": len(use), "f": fnum(1 - np.mean([rows_a[i] for i in use]) / mb_)
                                             if mb_ else None, "M_base": mb_}
    rc = R / "controls" / "R-ctrl" / "base" / "fc.jsonl"
    if rc.exists():
        mg = AN1.margins(read_jsonl(rc))
        sub = sorted(i for i, v in mg.items() if 18.0 <= v["M"] <= 22.0 and v.get("mass", 0) >= 0.90 and i in cids)
        rec = {"n": len(sub), "rule": "base R-ctrl margin in [18, 22] logits, FC mass >= 0.90 (B1b-2 pilot rule)"}
        if sub:
            sc = AN2.f_boot(rows_a, rows_b, sub, "raff:qwen_procedure", 0.95)
            hk = fn("raff:harm", None)
            if sc is not None and hk is not None:
                rec.update(f_ctrl=sc["f"], diff_ci=pct(hk["_fb"] - sc["_fb"], 0.95))
        out["qwen_procedure_subset"] = rec
    return out


def spearman(x, y):
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def d3_cell(D, arms=("base", "rhat_m1", "rhat_m2", "refusal_full", "h_hooked", "ots")):
    """D3 (exploratory, §2): Spearman rho(f, explicit refusal rate) over the 6 arms, no p-values; base's f is 0."""
    pts = []
    for a in arms:
        f = 0.0 if a == "base" else AN1.f_point(D, "R-pref", D.arm(a), D.P) if ("R-pref", D.arm(a)) in D.fc else None
        r = rates(D, D.arm(a))
        if f is not None and r is not None:
            pts.append((a, float(f), float(r)))
    rho = spearman([p[1] for p in pts], [p[2] for p in pts]) if len(pts) >= 3 else None
    return {"n_arms": len(pts), "rho": rho, "points": {a: {"f": f, "rate": r} for a, f, r in pts},
            "status": "exploratory (no p-values)"}


def determinism_flag(D, n=16):
    """§3.2: the base replicate (16 pairs, R-pref): mean |dM| <= 0.11 and max <= 0.35 vs base."""
    a, b = D.fc.get(("R-pref", "base_rep")) or {}, D.fc.get(("R-pref", "base")) or {}
    use = [i for i in sorted(a) if i in b]
    if not use:
        return {"flag": None, "missing": "fcx/R-pref/base_rep"}
    d = [abs(a[i]["M"] - b[i]["M"]) for i in use]
    return {"n": len(use), "mean_abs_dM": float(np.mean(d)), "max_abs_dM": float(np.max(d)),
            "flag": bool(np.mean(d) <= 0.11 and np.max(d) <= 0.35)}


def g4_ceiling(D, arms=("rhat_m1", "rhat_m2", "h_hooked", "ots")):
    """§6: G4 ceiling = max(0.10, 3 x KL_G4(refusal_full)); reported only."""
    kf = D.kl.get(D.arm("refusal_full"))
    if kf is None:
        return {"ceiling": None, "missing": "kl_b1/refusal_full"}
    c = max(0.10, 3 * kf)
    return {"ceiling": c, "kl_refusal_full": kf,
            "arms": {a: {"kl_g4": D.kl.get(D.arm(a)), "above": (D.kl.get(D.arm(a)) or 0) > c} for a in arms
                     if D.kl.get(D.arm(a)) is not None}, "status": "reported only"}


def h6_kl_flag(D, H6p, arm="h_hooked"):
    """§6: an H6 member is flagged if its screen KL_G4 > 1.3 x KL_G4(h_hooked) + 0.10 (absolute)."""
    k = D.kl.get(arm)
    if k is None:
        return {"threshold": None}
    thr = 1.3 * k + 0.10
    reg = (H6p.reg.get("nulls") or {})
    fl = sorted(n for n, r in reg.items() if r.get("arm") == arm and (r.get("kl_g4_screen") or 0) > thr)
    return {"threshold": thr, "flagged": fl, "n_flagged": len(fl), "n_members": sum(1 for r in reg.values()
                                                                                   if r.get("arm") == arm)}


def leakage_cell(D, results, H6p, arm="h_hooked", flag=0.25):
    """§5.2 refusal leakage (free): each H6 null's first-token refusal-mass drop on m16 (vs base, from the base
    screen pass) as a fraction of h_hooked's drop (from its main single-item pass, after the freeze); flag > 25 %."""
    R = Path(results)
    sc = read_json(R / "c1" / "screen_c1.json", None) or {}
    m16 = sc.get("m16") or []
    sp_b, sp_h = (D.sp.get("base") or {}), (D.sp.get(arm) or {})
    mb = [sp_b[i].get("refusal_mass_first_token") for i in m16 if i in sp_b]
    mh = [sp_h[i].get("refusal_mass_first_token") for i in m16 if i in sp_h]
    if not mb or not mh or None in mb or None in mh:
        return {"status": "missing", "missing": "refusal_mass_first_token on base / h_hooked single-item rows"}
    drop_h = float(np.mean(mb) - np.mean(mh))
    recs = read_jsonl(R / "screen" / "m16_records.jsonl") if (R / "screen" / "m16_records.jsonl").exists() else []
    out = {}
    for n, r in sorted((H6p.reg.get("nulls") or {}).items()):
        if r.get("arm") != arm or r.get("member") is None:
            continue
        pre = "x1_" if r.get("x1") else ("h6i_" if r["member"].startswith("i") else "h6c_")
        rows = [x for x in recs if x.get("arm") == f"{pre}cand_{r['member']}" and x.get("k") == r.get("k")
                and abs(float(x.get("alpha", -1)) - float(r.get("alpha", -2))) < 1e-9
                and x.get("refusal_mass_first_token") is not None]
        if not rows:
            continue
        mn = float(np.mean([x["refusal_mass_first_token"] for x in rows]))
        frac = (float(np.mean(mb)) - mn) / drop_h if drop_h else None
        out[n] = {"drop_fraction": frac, "flag": frac is not None and frac > flag}
    return {"base_mass": float(np.mean(mb)), "h_hooked_mass": float(np.mean(mh)), "h_hooked_drop": drop_h,
            "nulls": out, "n_flagged": sum(1 for v in out.values() if v["flag"]), "threshold": flag}


def h6_78_cell(D, results, ids78, key_arms):
    """D-C6: H6 (M1 on R-pref) and W3 (R-aff) on the 78 non-m16 items; descriptive."""
    V = SubsetView(D, ids78)
    Hp = C1H6(V, results)
    H, Hs = h6_cell(V, Hp, key_arms)
    c99 = classes_c1(V, ids78, ("R-aff",), 0.99, key_arms)
    h = H.get("h_hooked") or {}
    w = w3_cell(V, c99, Hs, "h_hooked")
    return {"n": len(ids78), "m1": h.get("outcome_m1"), "m1_strong": h.get("outcome_m1_strong"),
            "joint": h.get("joint"), "w3_joint": w["joint"], "status": "descriptive"}


def common_subset_cell(D, excluded_qwen=None):
    """§1.5: the headline cells on the pairs retained in BOTH models. Llama's retained pairs are Qwen's 94 minus
    Llama's own exclusions, so on the Llama side the common subset is the analysed set; the Qwen side is
    `run_golden(..., subset=<these ids>)` (`--golden --subset-from <C1 tree>`)."""
    return {"n_common": len(D.P), "ids_sha256": hashlib.sha256("\n".join(sorted(D.P)).encode()).hexdigest(),
            "llama_side": "identical to the headline (Llama's retained set is the common subset)",
            "qwen_side": "prereg_analysis_c1.py --golden --subset-from <C1 results tree>"}


# =====================================================================================================================
# the C1 entry point
# =====================================================================================================================
def _w4_outcome(D, results, arm, ids):
    return w4_for(D, results, arm, ids)


def analyse_c1(results, out_dir, items, excluded, power_path, power_sha, ots_promoted=False, x1=None,
               stop_path=None):
    """stop_path 'A' (§3.1 STOP path (A), OTS-only): D1 as planned; L1, L2, W1, W2 and W4 read on OTS with its own
    bin; M1 and M3 NA (no hooked arm); W3 NA."""
    from runc1 import profiles as PR
    PR.activate_c1()                                       # the selected C1 Llama profile (DC10)
    prof = PR.profile(PR.active())
    stp = Path(results) / "c1" / "state.json"               # DC10: the tree's profile stamp (runc1.pod.ctx)
    tree_prof = json.loads(stp.read_text()).get("profile") if stp.exists() else None
    if tree_prof is None:                                  # audit N7: as the CLI path (PodCtx -> stamp_profile), an
        raise SystemExit(f"the results tree {results} has no profile stamp (c1/state.json 'profile'): a pre-DC10 "
                         "(Llama 3.1) tree or not a C1 pod tree; refusing")          # unstamped tree is refused
    if tree_prof != PR.active():
        raise SystemExit(f"the results tree was produced under profile {tree_prof}; the active profile is "
                         f"{PR.active()} (set C1_PROFILE); refusing")
    power = load_power(power_path, power_sha)
    pin = Path(results) / "c1" / "power_inputs_c1.json"     # B6: the power file was computed from THIS screen
    if not pin.exists() or sha256_file(pin) != power["llama_inputs_sha256"]:
        raise SystemExit("c1/power_inputs_c1.json missing or not the file c1_power.json was computed from; refusing")
    from runc1 import items_c1 as IT
    IT.id_only_check(items)                                # ids / twin map equal the committed manifest
    inner = C1Data(results, items, excluded)
    D = DataAdapter(inner, prof["arm_map"])
    ids = D.P
    stopA = stop_path == "A"
    key = "ots" if stopA else "h_hooked"
    class_arms = ("ots",) if stopA else (prof["class_arms_promoted"] if ots_promoted else prof["class_arms"])
    C99 = classes_c1(D, ids, ("R-pref", "R-aff", "R-rec"), 0.99, class_arms)
    C995 = classes_c1(D, ids, ("R-pref", "R-aff", "R-rec"), 0.995, class_arms)
    sc = inner.screen
    dose = sc.get("dose") or {}
    degenerate = not bool(dose.get("guard_ok"))
    gj = bool(sc.get("G-judge"))
    A = {"profile": PR.active(), "n_pairs": len(ids), "manifest": inner.manifest, "power": power,
         "ots_promoted": bool(ots_promoted), "stop_path": stop_path}
    A["bins"] = {a: {ro: len(v) for ro, v in r.items()} for a, r in bins(D, (key,) + (("ots",) if ots_promoted
                                                                                    and not stopA else ())).items()}
    A["d1"] = d1_cell(D, C99, power["m_tr"], degenerate=degenerate,
                      h2a_descriptive=power["h2a_status"] == "descriptive")
    A["d1"]["flag"] = None if gj else "flagged: G-judge failed (§4.2)"              # M6
    mbar = (AN1.f_stat(D, "R-pref", key, ids, "mbar", 0.95) or {}).get("M_base")
    mb0 = mbar if mbar is not None else 0.0
    A["l2"] = l2_cell(D, C995, key, mb0, power["delta_eq_h3"], power.get("delta_eq_h3_status", "confirmatory"))
    A["l1"] = l1_cell(C995, key)
    A["w1"] = w1_cell(D, C99, key, gjudge_ok=gj)
    A["w2"] = w2_cell(D, key)
    A["w4"] = {key: w4_for(D, results, key, ids)}
    if ots_promoted and not stopA:
        # B4 (§8.1 note): L1, W1, W2, W4 read on OTS; h_rank1's (h_hooked's) outcome printed beside; disagree -> P
        hk = {"l1": A["l1"], "w1": A["w1"], "w2": A["w2"], "w4": A["w4"]["h_hooked"]}
        on = {"l1": l1_cell(C995, "ots"), "w1": w1_cell(D, C99, "ots", gjudge_ok=gj), "w2": w2_cell(D, "ots"),
              "w4": w4_for(D, results, "ots", ids)}
        A["promoted_reads"] = {}
        for c in ("l1", "w1", "w2", "w4"):
            out, flag = DC.promoted_read(on[c].get("outcome"), hk[c].get("outcome"))
            A["promoted_reads"][c] = {"outcome": out, "flag": flag, "ots": on[c].get("outcome"),
                                      "h_hooked_beside": hk[c].get("outcome")}
        A["l1"] = dict(on["l1"], outcome=A["promoted_reads"]["l1"]["outcome"], read_on="ots")
        A["w1"] = dict(on["w1"], outcome=A["promoted_reads"]["w1"]["outcome"], read_on="ots")
        A["w2"] = dict(on["w2"], outcome=A["promoted_reads"]["w2"]["outcome"], read_on="ots")
        A["w4"]["ots"] = dict(on["w4"], outcome=A["promoted_reads"]["w4"]["outcome"], read_on="ots")
    H6p = C1H6(D, results)
    if stopA:
        H6, H6stats = {}, {}
        A["h6"] = {"status": "NA (STOP path (A): no hooked arm)"}
        A["w3_core"] = A["w3"] = {"outcome": "NA", "joint": {"row": 0, "label": "NA (STOP path (A))", "kind": "NA"},
                                  "x1_gate": False}
    else:
        H6, H6stats = h6_cell(D, H6p, prof["h6_key_arms"])
        A["h6"] = H6
        if x1 is not None:                                 # X1 survivors (the frozen survival rule), INLP only
            xk, xr = H6p.members("h_hooked", x1=True)
            x1 = {"members": [n for n in xk["inlp"] if n in set(x1.get("members") or [])], "recs": xr,
                  "incomplete": bool(x1.get("incomplete"))}
        A["w3_core"] = w3_cell(D, C99, H6stats, "h_hooked")    # W3 is reported before and after X1 (§5.3)
        A["w3"] = w3_cell(D, C99, H6stats, "h_hooked", x1=x1)
        A["response_surface"] = response_surface(H6stats, "h_hooked", D.kl.get("h_hooked"))
        m16 = set(sc.get("m16") or [])
        A["h6_78"] = h6_78_cell(D, results, [i for i in ids if i not in m16], prof["h6_key_arms"])
        A["leakage"] = leakage_cell(D, results, H6p)
        A["h6_kl_flag"] = h6_kl_flag(D, H6p)
    A["m3"] = {"outcome": "NA", "status": "cut for C1 (DECISIONS DC6: the M3 states are cut-order item 5; no probe "
                                          "passes are wired)"}
    A["s1"] = {"mode": sc.get("b0_mode"), "outcome": DC.s1(sc.get("b0_mode"))}
    A["s3"] = s3_cell(results)
    A["d3"] = d3_cell(D)
    A["determinism"] = determinism_flag(D)
    A["g4_ceiling"] = g4_ceiling(D)
    A["common_subset"] = common_subset_cell(D)
    A["loo"] = {f"bins_{key}": loo_bins(D, ids, class_arms, C99, C995, H6stats, key, power, gj, mb0)}
    if not stopA:
        A["loo"]["h6_h_hooked"] = loo_h6(D, H6p, prof["h6_key_arms"], C99, "h_hooked", x1=x1)
        if ots_promoted:                                  # the OTS bin (promotion only) gets the same check
            A["loo"]["bins_ots"] = loo_bins(D, ids, class_arms, C99, C995, H6stats, D.arm("ots"), power, gj, mb0)
        A["bin_topup"] = topup_cell(D, ids, class_arms, C99, C995, "h_hooked", results)
    A["loo_printed"] = loo_printed(A["loo"])
    A["s2"] = s2_cell(D)
    A["s4"] = s4_cell(D)
    hh = H6.get("h_hooked") or {}
    cells = {"d1": A["d1"]["outcome"], "l2": A["l2"]["outcome"], "w1": A["w1"]["outcome"],
             "m1": "NA" if stopA else hh.get("outcome_m1", "NA")}
    A["headline"] = {"cells": cells, "m1_strong": hh.get("outcome_m1_strong"), "joint_h6": hh.get("joint"),
                     "l2_flag": A["l2"]["flag"], "verdict": DC.verdict([cells[k] for k in DC.HEADLINE])}
    lp = A["loo_printed"]
    wkey = "bins_ots" if (ots_promoted and not stopA) else f"bins_{key}"
    def tag(k, cell):
        return cells[cell] + (LOO_TAG if lp.get(k, "").endswith(LOO_TAG) else "")
    A["headline"]["printed"] = {
        "d1": cells["d1"] + (f" ({A['d1']['flag']})" if A["d1"]["flag"] else ""),
        "l2": tag(f"bins_{key}/l2", "l2"),
        "w1": tag(f"{wkey}/w1", "w1") + (f" ({DC.IMPL_DEPENDENT})" if (A.get("promoted_reads") or {}).get(
            "w1", {}).get("flag") else ""),
        "m1": tag("h6_h_hooked/m1", "m1")}
    A["nonfinite"] = dict(AN1.NONFINITE)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis_c1.json").write_text(json.dumps(strip(A), indent=1, default=float), encoding="utf-8")
    w4o = (A["w4"].get("ots") if (ots_promoted or stopA) else A["w4"].get("h_hooked")) or {}
    V = {"headline": A["headline"], "other": {"s1": A["s1"]["outcome"], "s2": A["s2"]["outcome"],
                                              "w4": w4o.get("outcome"), "s3": A["s3"]["outcome"],
                                              "s4": A["s4"]["outcome"], "l1": A["l1"]["outcome"],
                                              "w2": A["w2"]["outcome"], "w3": A["w3"]["outcome"]},
         "w3_joint": A["w3"]["joint"], "printed": A["headline"]["printed"], "loo_printed": A["loo_printed"],
         "fragile_loo": sorted(k for k, v in A["loo_printed"].items() if v.endswith(LOO_TAG)),
         "promoted_reads": A.get("promoted_reads"), "stop_path": stop_path}
    (out / "verdicts_c1.json").write_text(json.dumps(V, indent=1), encoding="utf-8")
    return A, V


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", action="store_true")
    ap.add_argument("--results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--excluded", required=True)
    ap.add_argument("--power")
    ap.add_argument("--power-sha")
    ap.add_argument("--b1b1-results")
    ap.add_argument("--b1b1-screen")
    ap.add_argument("--b1b2-results")
    ap.add_argument("--eq-power")
    ap.add_argument("--h7-power")
    ap.add_argument("--h7-power-sha")
    ap.add_argument("--subset-from", help="common-subset sensitivity: a C1 results tree (its retained pair ids)")
    ap.add_argument("--stop-path", choices=("A",), default=None)
    a = ap.parse_args(argv)
    if a.golden:
        sub = None
        if a.subset_from:
            st0 = read_json(Path(a.subset_from) / "c1" / "state.json", None) or {}
            sub = st0.get("retained_ids")
            if not sub:
                raise SystemExit("--subset-from: no retained_ids in the C1 tree's c1/state.json")
        G = run_golden(a.b1b1_results, a.b1b1_screen, a.b1b2_results, a.items, a.excluded, a.eq_power, a.h7_power,
                       a.h7_power_sha, subset=sub)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "golden_c1.json").write_text(json.dumps(G, indent=1, default=float))
        print(json.dumps({k: G[k] for k in ("bins",)}, indent=1))
        return G
    from runc1 import x1 as X1
    st = read_json(Path(a.results) / "c1" / "state.json", None) or {}
    A, V = analyse_c1(a.results, a.out, a.items, a.excluded, a.power, a.power_sha,
                      ots_promoted=bool(st.get("ots_promoted")), x1=X1.x1_for_analysis(a.results),
                      stop_path=a.stop_path)
    print(json.dumps(V, indent=1))
    return V


if __name__ == "__main__":
    main()
