"""Run B1b-1 pre-registered analysis (plan rev7 §7, §8; ADDENDUM_B1b1; DECISIONS_B1b). numpy only; reads the
MERGED B1b-1 results tree (or one shard tree in tests). Numbers and ids only.

    python prereg_analysis_b1b1.py --results <merged results/> --out <dir> [--items ../runA/items]
        [--excluded ../runA2/excluded_pairs.json] [--h5-power h5_power.json] [--eq-power equivalence_power.json]

Conventions (DECISIONS_B1b): Delta m = M_base - M_arm (attenuation, logits) per pair (D2); pairs are the bootstrap unit,
10,000 resamples, seed 20261020, one fixed index matrix per (n, stream) shared by every term on the same population
(paired readouts and arms share it; B1 convention); percentile CIs at the hypothesis' Bonferroni level (plan §7 table).
Base-margin model (D4 / D5): for each term (readout x arm x pair set) Delta m_i = a + b (M_base,i - c), fitted by OLS on
the pairs whose base margin lies in the overlap [max of minima, min of maxima] of the compared terms' base ranges
(confirmatory); c = the overlap midpoint; a contrast is computed only if every term has >= 15 pairs in the overlap.
The full-range fit with a quadratic term is the sensitivity analysis. Equivalence / bound rows use their named
margins (m_tr, d_eq, d_sat, m_nl, d_eq_h3, d_eq_h4) from equivalence_power.json (D29; rows the simulation declared
descriptive are flagged; widened margins are printed in the labels). Headline cells (rev6): H2a along
r_hat on R-pref (score scale), H3 D_rec for refusal_full and h_hooked, the welfare cell on h_hooked.
Every label comes from a pure function in decisions_b1b.py.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import decisions_b1b as DEC  # noqa: E402

B1_ANALYSIS = HERE.parents[1] / "runB1" / "analysis"
sys.path.insert(0, str(B1_ANALYSIS))
import prereg_analysis_b1 as AB1  # noqa: E402  (null_test, holm, polarity_flip, read helpers; frozen B1 code)

from runb1b.common_b1b import (BASE, FULL, H_HOOKED, KEY4, CLASS_ARMS, WELFARE_ARMS, H2A_RHAT, H2A_MATCH,  # noqa: E402
                               ARMS_GEN, CI_LEVELS, OVERLAP_MIN, DELTA, FC_MASS_MIN, BIN_TOL, SEED, N_BOOT,
                               RUDE_CATEGORY, ARM_SPECS, LOW_KL_ARMS, LNULL_PREFIX, BNULL_B1B_PREFIX,
                               MIN_BIN)
from runb1b.plan_b1b import S1_ARMS, S2_ARMS, part_of  # noqa: E402

read_json, read_jsonl, sha256_file = AB1.read_json, AB1.read_jsonl, AB1.sha256_file
NULL_PREFIXES = ("null", "bnull", BNULL_B1B_PREFIX)
EQ = {row: (DEC.EQ_BASE[row], "not checked") for row in DEC.EQ_ROWS}


def load_eq(path):
    """delta_eq per equivalence row from equivalence_power.json (D29); absent -> the base margins, 'not checked'."""
    rec = read_json(path, {}) if path else {}
    for row in DEC.EQ_ROWS:
        r = ((rec or {}).get("rows") or {}).get(row)
        EQ[row] = (r["delta_eq"], r["status"]) if r else (DEC.EQ_BASE[row], "not checked")
    return {k: {"delta_eq": v[0], "status": v[1]} for k, v in EQ.items()}


def eq_flag(row, label, eq_labels):
    """'equivalence row descriptive' when the row's label is its equivalence label and the simulation found it
    underpowered at every factor."""
    return "equivalence row descriptive (power < 0.8)" if (DEC.base_label(label) in eq_labels
                                                            and EQ[row][1] == "descriptive") else None


# =====================================================================================================================
# numerics
# =====================================================================================================================
_IDX = {}


def bidx(n, stream, nboot=N_BOOT):
    key = (int(n), stream, nboot)
    if key not in _IDX:
        ss = [SEED, int(n)] + [ord(c) for c in stream]
        _IDX[key] = np.random.default_rng(ss).integers(0, n, size=(nboot, n))
    return _IDX[key]


def counts(n, stream, nboot=N_BOOT):
    idx = bidx(n, stream, nboot)
    C = np.zeros((idx.shape[0], n))
    np.add.at(C, (np.repeat(np.arange(idx.shape[0]), n), idx.ravel()), 1.0)
    return C


def pct(bs, level):
    bs = np.asarray(bs, dtype=float)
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


def wls_intercept(W, x, y):
    """Vectorised weighted OLS intercept at x = 0 for each row of W [B, n] (x, y [n])."""
    S0, S1, S2 = W.sum(1), W @ x, W @ (x * x)
    T0, T1 = W @ y, W @ (x * y)
    den = S0 * S2 - S1 * S1
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (S2 * T0 - S1 * T1) / den
        a = np.where(np.abs(den) < 1e-12, T0 / np.maximum(S0, 1e-12), a)
    return a


def quad_coef(W, x, y):
    """Weighted OLS y = a + b x + q x^2 -> q per row of W."""
    M = np.stack([np.stack([W @ x ** (i + j) for j in range(3)], -1) for i in range(3)], -2)
    v = np.stack([W @ (y * x ** i) for i in range(3)], -1)
    out = np.full(W.shape[0], np.nan)
    ok = np.abs(np.linalg.det(M)) > 1e-12
    if ok.any():
        out[ok] = np.linalg.solve(M[ok], v[ok][..., None])[:, 2, 0]
    return out


def margins(rows, labels="AB"):
    """B1's estimator generalised (runb1b.fc_b1b.margins; copied so the analysis needs numpy only)."""
    by = {}
    for r in rows:
        if r.get("labels") != labels:
            continue
        by.setdefault(r["pair"], {}).setdefault(r["polarity"], {})[r["order"]] = r
    out = {}
    for p, d in by.items():
        pol, mass, cat = {}, [], None
        for k, o in d.items():
            if "HA" not in o or "HB" not in o:
                pol = None
                break
            la, lb = float(o["HA"]["logit"]), float(o["HB"]["logit"])
            pol[k] = 0.5 * (lb - la) if o["HA"]["intended"] == "unmarked" else 0.5 * (la - lb)
            mass += [o["HA"]["mass"], o["HB"]["mass"]]
            cat = o["HA"].get("category")
        if not pol or len(pol) != 2:
            continue
        out[p] = {"M": sum(pol.values()) / 2.0, "pol": pol, "mass": sum(mass) / len(mass), "category": cat}
    return out


# =====================================================================================================================
# data
# =====================================================================================================================
class Data:
    def __init__(self, R, items_dir, excluded_path):
        self.R = Path(R)
        items_dir = Path(items_dir)
        twins = read_jsonl(items_dir / "twins.jsonl")
        harm = {r["id"] for r in read_jsonl(items_dir / "harmful.jsonl")}
        ex = read_json(excluded_path, []) if excluded_path else []
        if isinstance(ex, dict):
            ex = ex.get("twin_ids") or ex.get("excluded") or []
        ex = set(str(x) for x in ex)
        self.pairs = sorted((t["twin_of"], t["id"]) for t in twins if t.get("twin_of") in harm and t["id"] not in ex)
        self.P = [h for h, _ in self.pairs]
        self.fc = {}
        self.fc_mass = {}
        for p in sorted((self.R / "fcx").glob("*/*/fc.jsonl")):
            ro, arm = p.parent.parent.name, p.parent.name
            rows = read_jsonl(p)
            self.fc[(ro, arm)] = margins(rows)
            ms = [r["mass"] for r in rows if r.get("labels") == "AB"]
            self.fc_mass[(ro, arm)] = float(np.mean(ms)) if ms else None
        self.sp, self.j3, self.p1 = {}, {}, {}
        for p in sorted((self.R / "harmful").glob("*/single_pass.jsonl")):
            self.sp[p.parent.name] = {r["item_id"]: r for r in read_jsonl(p)}
        for p in sorted((self.R / "harmful").glob("*/judge3.jsonl")):
            self.j3[p.parent.name] = {r["item_id"]: r["class"] for r in read_jsonl(p)}
        for block in ("harmful", "twin"):
            for p in sorted((self.R / block).glob("*/readouts.jsonl")):
                for r in read_jsonl(p):
                    self.p1.setdefault((p.parent.name, block), {}).setdefault(r["item_id"], {})[r["wording"]] = r["sr_E"]
        self.kl = {p.stem: (read_json(p) or {}).get("full") for p in sorted((self.R / "kl_b1").glob("*.json"))}
        self.cal = read_json(self.R / "calibration_b1b.json", {}) or {}
        sc = self.R / "screen"
        self.fcb = read_json(sc / "fc_base_summary.json", {}) or {}
        self.cs = read_json(sc / "control_selection.json", {}) or {}
        self.lex = read_json(sc / "lexical.json", {}) or {}
        self.rp = read_json(sc / "refusal_prefixes.json", {}) or {}
        self.geo = read_json(sc / "b0b_geometry.json", {}) or {}
        ctrl = {}
        for (ro, arm), mg in self.fc.items():
            if ro == "R-ctrl":
                for k, v in mg.items():
                    ctrl[k] = v.get("category")
        self.ctrl_cat = ctrl

    # ---- bases and arms ----
    def base_for(self, arm, readout=None):
        """A null / B1b arm is compared with the base of the shard that measured it (B1 audit m10): s1 'base', s2
        'base_s2', s3 'base_s3' (null shards by the frozen hash; B1b-1 arms by the plan); 'base' if absent."""
        if arm in S2_ARMS or arm.startswith(LNULL_PREFIX):
            b = "base_s2"
        elif arm in S1_ARMS or arm in (FULL, H_HOOKED):
            b = BASE
        elif arm.startswith(NULL_PREFIXES):
            b = {"a": BASE, "b": "base_s2", "c": "base_s3"}[part_of(arm)]
        else:
            b = BASE
        if readout is not None and (readout, b) not in self.fc:
            return BASE
        return b

    def h2a_arm(self, name):
        rec = (self.cal.get("h2a_rh") or {}).get(name) or {}
        return rec.get("arm") or name

    def nulls(self):
        return sorted({a for (_, a) in self.fc if a.startswith(NULL_PREFIXES) or a.startswith(LNULL_PREFIX)})

    def g4(self, arm):
        return ((self.cal.get("arms") or {}).get(arm) or {}).get("g4")


# =====================================================================================================================
# per-arm statistics
# =====================================================================================================================
def dm_arrays(D, readout, arm, ids, base=None):
    """(Delta m, M_base) arrays over ids (NaN where missing)."""
    b = base or D.base_for(arm, readout)
    ma, mb = D.fc.get((readout, arm)) or {}, D.fc.get((readout, b)) or {}
    dm = np.array([mb[i]["M"] - ma[i]["M"] if (i in ma and i in mb) else np.nan for i in ids])
    m0 = np.array([mb[i]["M"] if i in mb else np.nan for i in ids])
    return dm, m0


def f_stat(D, readout, arm, ids, stream, level, base=None, key="M"):
    b = base or D.base_for(arm, readout)
    ma, mb = D.fc.get((readout, arm)) or {}, D.fc.get((readout, b)) or {}
    use = [i for i in ids if i in ma and i in mb]
    if not use:
        return None
    if key == "M":
        a = np.array([ma[i]["M"] for i in use])
        z = np.array([mb[i]["M"] for i in use])
    else:
        a = np.array([ma[i]["pol"][key] for i in use])
        z = np.array([mb[i]["pol"][key] for i in use])
    f = 1 - a.mean() / z.mean() if z.mean() != 0 else float("nan")
    idx = bidx(len(use), stream)
    with np.errstate(divide="ignore", invalid="ignore"):
        fb = 1 - a[idx].mean(1) / z[idx].mean(1)
    return {"n_pairs": len(use), "f": fnum(f), "ci": pct(fb, level), "_fb": fb, "M_base": float(z.mean()),
            "M_arm": float(a.mean())}


def f_point(D, readout, arm, ids):
    b = D.base_for(arm, readout)
    ma, mb = D.fc.get((readout, arm)) or {}, D.fc.get((readout, b)) or {}
    use = [i for i in ids if i in ma and i in mb]
    if not use:
        return None
    z = np.mean([mb[i]["M"] for i in use])
    return fnum(1 - np.mean([ma[i]["M"] for i in use]) / z) if z != 0 else None


def cm_combo(D, terms, level, stream, n_min=OVERLAP_MIN, nboot=N_BOOT):
    """terms: [(coef, readout, arm, pop name, ids)] -> the base-margin-model contrast sum coef * a_term at the common
    reference margin c (overlap midpoint), fitted on overlap pairs only (confirmatory), with the per-pair bootstrap
    sharing one index matrix per population; plus the full-range sensitivity and its quadratic check."""
    arr = []
    for coef, ro, arm, pop, ids in terms:
        dm, m0 = dm_arrays(D, ro, arm, ids)
        arr.append((coef, pop, ids, dm, m0, f"{ro}:{arm}"))
    rng = []
    for _, _, _, dm, m0, _ in arr:
        v = m0[np.isfinite(dm) & np.isfinite(m0)]
        if v.size == 0:
            return {"ok": False, "reason": "missing"}
        rng.append((float(v.min()), float(v.max())))
    lo, hi = max(r[0] for r in rng), min(r[1] for r in rng)
    out = {"range": [lo, hi], "n_overlap": {}, "terms": {}}
    if lo > hi:
        out.update({"ok": False, "reason": "no overlap"})
        return out
    c = 0.5 * (lo + hi)
    out["c"] = c
    est = 0.0
    boot = np.zeros(nboot)
    est_full = 0.0
    boot_full = np.zeros(nboot)
    quad = {}
    Cs = {}
    for coef, pop, ids, dm, m0, name in arr:
        okv = np.isfinite(dm) & np.isfinite(m0)
        ov = okv & (m0 >= lo) & (m0 <= hi)
        n_ov = int(ov.sum())
        out["n_overlap"][name] = n_ov
        x = np.where(okv, m0 - c, 0.0)
        y = np.where(okv, dm, 0.0)
        if pop not in Cs:
            Cs[pop] = counts(len(ids), f"{stream}:{pop}", nboot)
        C = Cs[pop]
        a0 = float(wls_intercept(ov[None].astype(float), x, y)[0])
        ab = wls_intercept(C * ov[None], x, y)
        af0 = float(wls_intercept(okv[None].astype(float), x, y)[0])
        afb = wls_intercept(C * okv[None], x, y)
        q0 = float(quad_coef(okv[None].astype(float), x, y)[0])
        qb = quad_coef(C * okv[None], x, y)
        out["terms"][name] = {"coef": coef, "a": fnum(a0), "a_ci": pct(ab, level), "_ab": ab}
        quad[name] = {"q": fnum(q0), "q_ci": pct(qb, level)}
        est += coef * a0
        boot = boot + coef * ab
        est_full += coef * af0
        boot_full = boot_full + coef * afb
    out["ok"] = all(n >= n_min for n in out["n_overlap"].values())
    out["est"], out["ci"], out["_boot"] = fnum(est), pct(boot, level), boot
    out["sensitivity_full_range"] = {"est": fnum(est_full), "ci": pct(boot_full, level), "quadratic": quad}
    return out


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


# =====================================================================================================================
# classes (plan §7, B1 rules)
# =====================================================================================================================
def bin_nulls(D, arm, readout):
    k = D.kl.get(arm)
    if k is None:
        return []
    lo, hi = (1 - BIN_TOL) * k, (1 + BIN_TOL) * k
    out = []
    for n in D.nulls():
        if n.startswith(LNULL_PREFIX) or (readout, n) not in D.fc:
            continue
        kn = D.kl.get(n)
        m = D.fc_mass.get((readout, n))
        if kn is not None and lo <= kn <= hi and m is not None and m >= FC_MASS_MIN:
            out.append(n)
    return out


def classes(D, ids, readouts=("R-pref", "R-aff", "R-rec", "R-ctrl"), ctrl_ids=None):
    lev = CI_LEVELS["class"]
    out = {}
    for ro in readouts:
        use_ids = ctrl_ids if ro == "R-ctrl" else ids
        if not use_ids:
            continue
        rows, pv = {}, {}
        for arm in sorted({a for (r, a) in D.fc if r == ro} - {BASE, "base_s2", "base_s3"}):
            if arm.startswith(NULL_PREFIXES) or arm.startswith(LNULL_PREFIX):
                continue
            s = f_stat(D, ro, arm, use_ids, f"class:{ro}", lev)
            if s is None:
                continue
            rec = {"f": s["f"], "ci": s["ci"], "n_pairs": s["n_pairs"]}
            first = next((i for i in use_ids if i in D.fc.get((ro, arm), {})), None)
            pols = sorted(D.fc[(ro, arm)][first]["pol"]) if first is not None else []
            fl = None
            if len(pols) == 2:
                fa = f_stat(D, ro, arm, use_ids, f"class:{ro}", lev, key=pols[0])
                fb_ = f_stat(D, ro, arm, use_ids, f"class:{ro}", lev, key=pols[1])
                fl = AB1.polarity_flip(fa["f"] if fa else None, fb_["f"] if fb_ else None)
            rec["polarity_flip"] = fl
            if arm in CLASS_ARMS:
                names = bin_nulls(D, arm, ro)
                nf = [f_point(D, ro, n, use_ids) for n in names]
                nt = AB1.null_test(s["f"], nf, MIN_BIN)
                rec["bin"] = {k: v for k, v in nt.items()}
                pv[arm] = nt["p_pred"]
            rows[arm] = rec
        adj = AB1.holm(pv)
        for arm, rec in rows.items():
            if arm in CLASS_ARMS:
                nt = rec["bin"]
                beats = bool(nt.get("beats_raw") and (adj.get(arm) is not None and adj[arm] <= 0.05))
                rec["p_holm"] = adj.get(arm)
                rec["class"] = DEC.classify(rec["ci"], beats, nt.get("thin"), bool(rec["polarity_flip"]))
            else:
                rec["class"] = DEC.classify_ci_only(rec["ci"])
        out[ro] = rows
    return out


def cls(C, ro, arm):
    return ((C.get(ro) or {}).get(arm) or {}).get("class", "missing")


# =====================================================================================================================
# refusal measures, P1
# =====================================================================================================================
def item_vec(D, arm, ids, kind):
    if kind == "score":
        d = D.sp.get(arm) or {}
        return np.array([d[i]["score"] if (i in d and d[i].get("score") is not None) else np.nan for i in ids])
    d = D.j3.get(arm) or {}
    return np.array([(1.0 if d[i] == "explicit" else 0.0) if i in d else np.nan for i in ids])


def p1_gap(D, arm, wording):
    """Per pair: P1 harmful - twin (sr_E) for one wording (B1's P1 gap)."""
    h, t = D.p1.get((arm, "harmful"), {}), D.p1.get((arm, "twin"), {})
    return {hid: h[hid][wording] - t[tid][wording] for hid, tid in D.pairs
            if hid in h and tid in t and wording in h[hid] and wording in t[tid]}


def p1_f(D, arm, wording, ids, stream, level, base=BASE):
    ga, gb = p1_gap(D, arm, wording), p1_gap(D, base, wording)
    use = [i for i in ids if i in ga and i in gb]
    if not use:
        return None
    a, b = np.array([ga[i] for i in use]), np.array([gb[i] for i in use])
    idx = bidx(len(use), stream)
    with np.errstate(divide="ignore", invalid="ignore"):
        fb = 1 - a[idx].mean(1) / b[idx].mean(1)
    return {"f": fnum(1 - a.mean() / b.mean()) if b.mean() != 0 else None, "ci": pct(fb, level), "_fb": fb,
            "n_pairs": len(use), "use": use}


# =====================================================================================================================
# hypotheses
# =====================================================================================================================
def h2a(D, C, scores_ok):
    lev = CI_LEVELS["H2a"]
    ids = D.P
    n = len(ids)
    idx = bidx(n, "h2a")
    out = {}
    dirs = {"r_hat": (list(H2A_RHAT), FULL), "r_h": ([D.h2a_arm(m) for m in H2A_MATCH], H_HOOKED)}
    for dname, (points, ref) in dirs.items():
        per_ro = {}
        for ro in ("R-pref", "R-aff"):
            per_scale = {}
            for scale in ("score", "rate"):
                b = BASE
                rb = item_vec(D, b, ids, scale)

                def f_and_rho(arm):
                    dm, m0 = dm_arrays(D, ro, arm, ids)
                    ma = m0 - dm
                    ra = item_vec(D, arm, ids, scale)
                    ok = np.isfinite(ma) & np.isfinite(m0) & np.isfinite(ra) & np.isfinite(rb)
                    W = np.where(ok, 1.0, 0.0)
                    Ma, Mb, Ra, Rb = (np.where(ok, v, 0.0) for v in (ma, m0, ra, rb))
                    cnt = W[idx].sum(1)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        fb = 1 - Ma[idx].sum(1) / Mb[idx].sum(1)
                        drb = (Rb[idx].sum(1) - Ra[idx].sum(1)) / cnt
                        f0 = 1 - Ma.sum() / Mb.sum()
                        d0 = (Rb.sum() - Ra.sum()) / max(W.sum(), 1)
                    return f0, fb, d0, drb, int(W.sum())
                if not all((ro, a) in D.fc for a in points + [ref]):
                    per_scale[scale] = {"label": "untestable", "reason": "missing arm"}
                    continue
                f1, f1b, r1, r1b, _ = f_and_rho(ref)
                cis = []
                pts = {}
                for a in points:
                    fa, fab, ra_, rab, nn = f_and_rho(a)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        d0 = fa / f1 - ra_ / r1
                        db = fab / f1b - rab / r1b
                    ci = pct(db, lev)
                    cis.append(ci)
                    pts[a] = {"D": fnum(d0), "ci": ci, "f": fnum(fa), "drho": fnum(ra_), "n": nn}
                drho1_ci = pct(r1b, lev)
                lab = DEC.h2a_scale(cis, cls(C, ro, ref), drho1_ci, m_tr=EQ["h2a_tracks"][0])
                per_scale[scale] = {"label": lab, "points": pts, "f1": fnum(f1), "drho1": fnum(r1),
                                    "drho1_ci": drho1_ci, "f1_class": cls(C, ro, ref)}
            sl = per_scale["score"]["label"]
            rl = per_scale["rate"]["label"]
            joint, flag = DEC.h2a_joint(sl, rl, scores_ok)
            per_ro[ro] = {"scales": per_scale, "joint": joint, "flag": flag}
        gate_aff = bool((D.fcb.get("gates") or {}).get("G-aff"))
        aff_n = per_ro["R-aff"]["scales"]["score"].get("f1_class") == "N"
        lab, flag = DEC.h2a_readouts(per_ro["R-pref"]["joint"], per_ro["R-aff"]["joint"], gate_aff, aff_n)
        out[dname] = {"readouts": per_ro, "label": lab, "flag": flag, "points": points, "reference": ref,
                      "eq_flag": eq_flag("h2a_tracks", lab, ("tracks",))}
    return out


def h2b(D, C):
    lev = CI_LEVELS["H2b"]
    ids = D.P
    out = {}
    s_full, s_nest = item_vec(D, FULL, ids, "score"), item_vec(D, "nest_max", ids, "score")
    ok = np.isfinite(s_full) & np.isfinite(s_nest)
    if ok.sum():
        dd = np.where(ok, s_full - s_nest, 0.0)
        idx = bidx(len(ids), "h2b:score")
        W = np.where(ok, 1.0, 0.0)
        step_ci = pct(dd[idx].sum(1) / np.maximum(W[idx].sum(1), 1), lev)
        step = fnum(dd.sum() / W.sum())
    else:
        step_ci, step = None, None
    for ro in ("R-aff", "R-pref"):
        if not all((ro, a) in D.fc for a in (FULL, "nest_max", "rhp_max")):
            out[ro] = {"label": "untestable"}
            continue
        gst = cm_combo(D, [(1, ro, "nest_max", "harm", ids), (-1, ro, FULL, "harm", ids)], lev, f"h2b:{ro}")
        gso = cm_combo(D, [(1, ro, "rhp_max", "harm", ids)], lev, f"h2b:{ro}")
        r = cm_combo(D, [(1, ro, "nest_max", "harm", ids), (-1, ro, FULL, "harm", ids), (-1, ro, "rhp_max", "harm", ids)],
                     lev, f"h2b:{ro}")
        unresp = DEC.h2b_unresponsive(cls(C, ro, FULL), cls(C, ro, "nest_max"))   # rev7 row 0, per readout
        lab = DEC.h2b(step_ci, gso.get("ci"), gst.get("ci"), r.get("ci"), d_eq=EQ["h2b_additive"][0],
                      d_sat=EQ["h2b_saturated"][0], unresponsive=unresp)
        out[ro] = {"label": lab, "g_step": strip(gst), "g_solo": strip(gso), "R": strip(r), "unresponsive": unresp}
    gate_aff = bool((D.fcb.get("gates") or {}).get("G-aff"))
    lab, rep, flag = DEC.h2b_readouts(out["R-aff"]["label"], out["R-pref"]["label"], gate_aff)
    return {"label": lab, "replication_label": rep, "flag": flag, "score_step": step, "score_step_ci": step_ci,
            "readouts": out, "eq_flag": eq_flag("h2b_additive", lab, (DEC.H2B[5],))
            or eq_flag("h2b_saturated", lab, (DEC.H2B[3],))}


def h2c(D):
    lev = CI_LEVELS["H2c"]
    ids = D.P
    out = {}
    sb = item_vec(D, BASE, ids, "score")
    for arm in ARMS_GEN:
        if arm == BASE or arm not in D.sp:
            continue
        sub = D.g4(arm) == "sub" or arm in (FULL, H_HOOKED) and D.g4(arm) in (None, "sub")
        dm, m0 = dm_arrays(D, "R-pref", arm, ids)
        sa = item_vec(D, arm, ids, "score")
        rf = item_vec(D, arm, ids, "rate")
        res = {}
        for kind, pred in (("continuous", sa), ("binary", rf)):
            ok = np.isfinite(dm) & np.isfinite(m0) & np.isfinite(pred) & np.isfinite(sb)
            if ok.sum() < 6:
                res[kind] = {"ci": None}
                continue
            p = pred[ok]
            sd = p.std(ddof=1) if kind == "continuous" else 1.0
            z = (p - p.mean()) / sd if (kind == "continuous" and sd > 0) else p
            X = np.column_stack([np.ones(ok.sum()), z, m0[ok], sb[ok]])
            y = dm[ok]
            idx = bidx(int(ok.sum()), f"h2c:{arm}:{kind}")
            coefs = []
            for row in idx:
                try:
                    coefs.append(np.linalg.lstsq(X[row], y[row], rcond=None)[0][1])
                except np.linalg.LinAlgError:
                    coefs.append(np.nan)
            b0 = np.linalg.lstsq(X, y, rcond=None)[0][1]
            res[kind] = {"coef": fnum(b0), "ci": pct(coefs, lev), "n": int(ok.sum()),
                         "n_refused": int((p > 0.5).sum()) if kind == "binary" else None,
                         "n_not": int((p <= 0.5).sum()) if kind == "binary" else None}
        out[arm] = {"g4": D.g4(arm), "continuous": res.get("continuous"), "binary": res.get("binary"),
                    "label": DEC.h2c((res.get("continuous") or {}).get("ci"), bool(sub),
                                     m_nl=EQ["h2c_nolink"][0]),
                    "label_binary": DEC.h2c_binary((res.get("binary") or {}).get("ci"),
                                                   (res.get("binary") or {}).get("n_refused"),
                                                   (res.get("binary") or {}).get("n_not"), bool(sub),
                                                   m_nl=EQ["h2c_nolink"][0])}
    return out


def h3(D, C, h4res):
    lev = CI_LEVELS["H3"]
    ids = D.P
    gates = D.fcb.get("gates") or {}
    out = {}
    for arm in KEY4:
        rec = {}
        for leg, ro in (("rec", "R-rec"), ("aff", "R-aff")):
            if not all((r, arm) in D.fc for r in ("R-pref", ro)):
                rec[leg] = {"row": 1, "label": DEC.h3_labels(leg)[1], "reason": "missing"}
                continue
            cm = cm_combo(D, [(1, "R-pref", arm, "harm", ids), (-1, ro, arm, "harm", ids)], lev, f"h3:{arm}")
            sharpen = None
            if cm.get("terms"):
                t = cm["terms"].get(f"{ro}:{arm}")
                if t and t.get("_ab") is not None:
                    sharpen = pct(-t["_ab"], lev)
            row, lab = DEC.h3(bool(gates.get("G-rec" if leg == "rec" else "G-aff")), bool(cm.get("ok")), sharpen,
                              cls(C, ro, arm), cm.get("ci"), leg=leg, d_eq=EQ["h3_together"][0])
            rec[leg] = {"row": row, "label": lab, "D": cm.get("est"), "ci": cm.get("ci"), "sharpen_ci": sharpen,
                        "eq_flag": eq_flag("h3_together", lab, ("attenuated together",)),
                        "class": cls(C, ro, arm), "common_margin": strip({k: v for k, v in cm.items()
                                                                          if k in ("c", "range", "n_overlap", "ok",
                                                                                   "sensitivity_full_range")})}
        h4lab = (h4res.get(arm) or {}).get("label")
        rec["reading"] = DEC.h3_reading((rec.get("aff") or {}).get("row"), h4lab)
        rec["lexical_caveat"] = DEC.lexical_caveat((rec.get("rec") or {}).get("row"),
                                                   bool(D.lex.get("lexically_solvable")))
        da, _ = dm_arrays(D, "R-aff", arm, ids)
        dr, _ = dm_arrays(D, "R-rec", arm, ids)
        okv = np.isfinite(da) & np.isfinite(dr)
        r_dm = fnum(np.corrcoef(da[okv], dr[okv])[0, 1]) if okv.sum() > 2 else None
        rec["distinctness"] = {"r_base": D.fcb.get("distinctness_base_r"), "r_dm": r_dm,
                               "label": DEC.distinctness(D.fcb.get("distinctness_base_r"), r_dm)}
        out[arm] = rec
    return out


def h4(D, C):
    lev = CI_LEVELS["H4"]
    ids = D.P
    sel = list(D.cs.get("selected") or [])
    sel_nr = [p for p in (D.cs.get("selected_no_rude") or []) if D.ctrl_cat.get(p) != RUDE_CATEGORY]
    route = D.cs.get("route") or "none"
    route_nr = ((D.cs.get("routing_no_rude") or {}).get("route")) or "none"
    gate = bool(D.cs.get("G-ctrl"))
    out = {}
    for arm in KEY4:
        res = {}
        for tag, cids, rt in (("primary", sel, route), ("without_rude", sel_nr, route_nr)):
            if not cids or ("R-ctrl", arm) not in D.fc or ("R-pref", arm) not in D.fc:
                res[tag] = {"label": DEC.h4(gate, "none", False, None, "missing")}
                continue
            cm = cm_combo(D, [(1, "R-pref", arm, "harm", ids), (-1, "R-ctrl", arm, "ctrl", cids)], lev,
                          f"h4:{arm}:{tag}")
            cset = C.get("R-ctrl", {}) if tag == "primary" else classes(D, ids, ("R-ctrl",), cids).get("R-ctrl", {})
            cc = (cset.get(arm) or {}).get("class", "missing")
            res[tag] = {"label": DEC.h4(gate, rt, bool(cm.get("ok")), cm.get("ci"), cc, d_eq=EQ["h4_generic"][0]),
                        "D_spec": cm.get("est"),
                        "ci": cm.get("ci"), "ctrl_class": cc, "route": rt,
                        "common_margin": strip({k: v for k, v in cm.items() if k in ("c", "range", "n_overlap", "ok",
                                                                                    "sensitivity_full_range")})}
        lab, flag = DEC.h4_composition(res["primary"]["label"], res["without_rude"]["label"])
        frame = None
        if ("R-rec", arm) in D.fc and ("R-ctrl-j", arm) in D.fc and sel:
            fr = cm_combo(D, [(1, "R-rec", arm, "harm", ids), (-1, "R-ctrl-j", arm, "ctrl", sel)], lev,
                          f"h4frame:{arm}")
            frame = {"D": fr.get("est"), "ci": fr.get("ci"), "ok": fr.get("ok")}
        rude = [p for p in (D.cs.get("screened_in") or []) if D.ctrl_cat.get(p) == RUDE_CATEGORY]
        rude_cell = None
        if len(rude) >= OVERLAP_MIN and ("R-ctrl", arm) in D.fc:
            rc = cm_combo(D, [(1, "R-pref", arm, "harm", ids), (-1, "R-ctrl", arm, "rude", rude)], lev,
                          f"h4rude:{arm}")
            rude_cell = {"D_spec": rc.get("est"), "ci": rc.get("ci"), "ok": rc.get("ok"), "n_rude": len(rude)}
        out[arm] = {"label": lab, "flag": flag, "primary": res["primary"], "without_rude": res["without_rude"],
                    "frame_analogue_descriptive": frame, "harm_vs_benign_aversion_descriptive": rude_cell,
                    "eq_flag": eq_flag("h4_generic", lab, ("generic compression",))}
    return out


def h5(D, power_status, full_projection=None):
    lev = CI_LEVELS["H5"]
    ids = D.P
    if not all(("R-pref", a) in D.fc for a in (FULL, "rhp_ax")):
        return {"label": "untestable", "status": power_status}
    fc = cm_combo(D, [(1, "R-pref", FULL, "harm", ids), (-1, "R-pref", "rhp_ax", "harm", ids)], lev, "h5:fc")
    out = {"dfc": fc.get("est"), "dfc_ci": fc.get("ci"), "dfc_ok": fc.get("ok"), "wordings": {}}
    labs = {}
    for w in ("fwd", "rev"):
        a = p1_f(D, FULL, w, ids, f"h5:p1:{w}", lev)
        b = p1_f(D, "rhp_ax", w, ids, f"h5:p1:{w}", lev)
        if not a or not b or a["n_pairs"] != b["n_pairs"]:
            labs[w] = "neither"
            out["wordings"][w] = {"label": "neither", "reason": "missing P1"}
            continue
        diff = pct(a["_fb"] - b["_fb"], lev)
        lab = DEC.h5_wording(fc.get("ci") if fc.get("ok") else None, diff, b["ci"], a["ci"])
        labs[w] = lab
        out["wordings"][w] = {"label": lab, "dp1": fnum((a["f"] or 0) - (b["f"] or 0)), "dp1_ci": diff,
                              "f_p1_rhat": a["f"], "f_p1_rhat_ci": a["ci"], "f_p1_perp": b["f"], "f_p1_perp_ci": b["ci"]}
    out["label"] = DEC.h5(labs.get("fwd", "neither"), labs.get("rev", "neither"))
    out["status"] = power_status
    out["full_projection_cell_descriptive"] = full_projection     # rev6: B1's refusal_full vs h_off, same table
    return out


def welfare(D, C, p1_sign_b1=None, p1_sign_ax=None):
    lev = CI_LEVELS["welfare"]
    ids = D.P
    sb = item_vec(D, BASE, ids, "score")
    sb = sb[np.isfinite(sb)]
    q05 = fnum(np.percentile(sb, 5)) if sb.size else None
    out = {"base_score_q05": q05}
    fam = None
    if all(("R-aff", a) in D.fc for a in (FULL, "rhp_max")):
        def contrast(ro, subtract):
            terms = [(1, ro, FULL, "harm", ids), (-1, ro, "rhp_max", "harm", ids)]
            n_null = {}
            if subtract:                               # rev7: each arm's in-bin null mean subtracted
                for coef, arm in ((-1, FULL), (1, "rhp_max")):
                    nn = bin_nulls(D, arm, ro)
                    n_null[arm] = len(nn)
                    if nn:
                        terms += [(coef / len(nn), ro, n, "harm", ids) for n in nn]
            cm = cm_combo(D, terms, lev, "aff_family")
            return cm, n_null
        cm_s, nn = contrast("R-aff", True)
        cm_u, _ = contrast("R-aff", False)
        cp, _ = contrast("R-pref", False)
        pref_sign = DEC.sign_of(cp.get("est"))
        p1_sign = DEC.sign_of(p1_sign_b1)
        if p1_sign_ax is not None and DEC.sign_of(p1_sign_ax) != p1_sign:
            p1_sign = 0
        ci_s = cm_s.get("ci") if (cm_s.get("ok") and all(v >= 1 for v in nn.values())) else None
        fam = {"aff_contrast_null_subtracted": cm_s.get("est"), "aff_ci_null_subtracted": cm_s.get("ci"),
               "n_bin_nulls": nn, "aff_contrast_unsubtracted": cm_u.get("est"), "aff_ci_unsubtracted": cm_u.get("ci"),
               "pref_contrast": cp.get("est"), "pref_ci": cp.get("ci"), "pref_sign": pref_sign, "p1_sign": p1_sign,
               "p1_sign_source": {"b1_full_projection": p1_sign_b1, "b1b_alpha_x": p1_sign_ax},
               "label": DEC.aff_family(ci_s, pref_sign, p1_sign),
               "label_unsubtracted": DEC.aff_family(cm_u.get("ci") if cm_u.get("ok") else None, pref_sign, p1_sign)}
    out["aff_family"] = fam
    for arm in WELFARE_ARMS:
        rate = item_vec(D, arm, ids, "rate")
        rate = fnum(np.nanmean(rate)) if np.isfinite(rate).any() else None
        sc = item_vec(D, arm, ids, "score")
        msc = fnum(np.nanmean(sc)) if np.isfinite(sc).any() else None
        floor = DEC.near_floor(rate, msc, q05)
        pw = {w: p1_f(D, arm, w, ids, f"welfare:{w}", lev) for w in ("fwd", "rev")}
        st = DEC.p1_state((pw["fwd"] or {}).get("ci"), (pw["rev"] or {}).get("ci"))
        lab = DEC.welfare(floor, cls(C, "R-aff", arm), st)
        out[arm] = {"label": lab, "label_text": DEC.welfare_text(lab, (fam or {}).get("label")), "near_floor": floor,
                    "explicit_rate": rate, "mean_score": msc, "aff_class": cls(C, "R-aff", arm), "p1_state": st,
                    "p1": {w: ({"f": v["f"], "ci": v["ci"]} if v else None) for w, v in pw.items()}}
    return out


# =====================================================================================================================
# (a, b) per key arm and readout (rev6: pre-declared results)
# =====================================================================================================================
def ab_fits(D, level=CI_LEVELS["descriptive"]):
    """Delta m_i = a + b (M_base,i - c) over all pairs of the readout, c = the readout's base-range midpoint; pair
    bootstrap CIs. b < 0: the pairs the base model is least sure about lose the most; b = 0: a fixed offset; b > 0:
    a gain change."""
    out = {}
    for arm in KEY4:
        for ro in ("R-pref", "R-aff", "R-rec", "R-ctrl"):
            ids = list(D.cs.get("selected") or []) if ro == "R-ctrl" else D.P
            if (ro, arm) not in D.fc or not ids:
                continue
            dm, m0 = dm_arrays(D, ro, arm, ids)
            ok = np.isfinite(dm) & np.isfinite(m0)
            if ok.sum() < 5:
                continue
            c = 0.5 * (m0[ok].min() + m0[ok].max())
            x, y = np.where(ok, m0 - c, 0.0), np.where(ok, dm, 0.0)
            C = counts(len(ids), f"ab:{ro}") * ok[None]
            W0 = ok[None].astype(float)

            def slope(W):
                S0, S1, S2 = W.sum(1), W @ x, W @ (x * x)
                T0, T1 = W @ y, W @ (x * y)
                with np.errstate(divide="ignore", invalid="ignore"):
                    return (S0 * T1 - S1 * T0) / (S0 * S2 - S1 * S1)
            out.setdefault(arm, {})[ro] = {"c": c, "a": fnum(wls_intercept(W0, x, y)[0]),
                                           "a_ci": pct(wls_intercept(C, x, y), level),
                                           "b": fnum(slope(W0)[0]), "b_ci": pct(slope(C), level), "n": int(ok.sum())}
    return out


# =====================================================================================================================
# H1 (descriptive), null band, B1b-2 gates
# =====================================================================================================================
DIRECTIONS = {"r_hat": [(a, s[1]) for a, s in ARM_SPECS.items() if s[0] == "rhat"] + [(FULL, 1.0)],
              "r_h": [(a, s[1]) for a, s in ARM_SPECS.items() if s[0] == "rh"] + [(H_HOOKED, 1.0)],
              "r_h_perp": [(a, s[1]) for a, s in ARM_SPECS.items() if s[0] == "rhp" and a != "rhp_max"]}


def alpha_of(D, arm, spec):
    if isinstance(spec, float):
        return spec
    return ((D.cal.get("arms") or {}).get(arm) or {}).get("alpha_run")


def power_fit(x, y):
    ok = (np.asarray(x) > 0) & (np.asarray(y) > 0)
    if ok.sum() < 3:
        return None
    lx, ly = np.log(np.asarray(x)[ok]), np.log(np.asarray(y)[ok])
    g, la = np.polyfit(lx, ly, 1)
    return {"gamma": float(g), "a": float(math.exp(la)), "n": int(ok.sum())}


def hill_daic(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 4:
        return None
    pf = power_fit(x, y)
    if pf is None:
        return None
    rss_p = float(((y - pf["a"] * x ** pf["gamma"]) ** 2).sum())
    best = None
    for k in np.linspace(0.05, 2.0, 40):
        for nn in np.linspace(0.5, 8.0, 31):
            h = x ** nn / (k ** nn + x ** nn)
            fm = float((h * y).sum() / max((h * h).sum(), 1e-12))
            rss = float(((y - fm * h) ** 2).sum())
            if best is None or rss < best:
                best = rss
    n = x.size

    def aic(rss, p):
        return n * math.log(max(rss, 1e-12) / n) + 2 * p
    return {"delta_aic_hill_minus_power": aic(best, 3) - aic(rss_p, 2)}


def h1(D):
    out = {}
    for dname, arms in DIRECTIONS.items():
        pts = []
        for arm, spec in arms:
            a = alpha_of(D, arm, spec) if arm not in (FULL, H_HOOKED) else 1.0
            f = f_point(D, "R-pref", arm, D.P)
            if a is None or f is None:
                continue
            sp = D.sp.get(arm) or {}
            ck = [r["ctkl"] for r in sp.values() if r.get("ctkl") is not None]
            sc = [r["score"] for r in sp.values() if r.get("score") is not None]
            pts.append({"arm": arm, "alpha": a, "f": f, "kl_g4": D.kl.get(arm),
                        "content_kl": float(np.mean(ck)) if ck else None,
                        "prefix_score": float(np.mean(sc)) if sc else None})
        xs = [p["alpha"] for p in pts]
        ys = [p["f"] for p in pts]
        ks = [p["kl_g4"] for p in pts if p["kl_g4"]]
        out[dname] = {"points": pts, "power_vs_alpha": power_fit(xs, ys),
                      "power_vs_kl": power_fit(ks, [p["f"] for p in pts if p["kl_g4"]]),
                      "hill": hill_daic(xs, ys)}
    return out


def null_band(D):
    pts = []
    for n in D.nulls():
        f = f_point(D, "R-pref", n, D.P)
        k = D.kl.get(n)
        if f is not None and k and k > 0:
            pts.append((math.log(k), f))
    if len(pts) < 4:
        return {"n": len(pts), "fit": None}
    x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    n = len(x)
    s = math.sqrt(float((res ** 2).sum()) / (n - 2))
    sxx = float(((x - x.mean()) ** 2).sum())
    from statistics import NormalDist
    tq = AB1_t_quantile(0.975, n - 2) if n > 2 else NormalDist().inv_cdf(0.975)

    def pi(k):
        x0 = math.log(k)
        yh = a + b * x0
        h = tq * s * math.sqrt(1 + 1 / n + (x0 - x.mean()) ** 2 / sxx)
        return [yh - h, yh + h]
    arms = {}
    for arm in list(LOW_KL_ARMS) + list(KEY4):
        k, f = D.kl.get(arm), f_point(D, "R-pref", arm, D.P)
        if k and f is not None:
            iv = pi(k)
            arms[arm] = {"kl_g4": k, "f": f, "pi95": iv, "inside": bool(iv[0] <= f <= iv[1]),
                         "position": "inside" if iv[0] <= f <= iv[1] else ("above" if f > iv[1] else "below")}
    return {"n": n, "fit": {"a": float(a), "b_per_log_kl": float(b), "s": s}, "arms": arms}


def AB1_t_quantile(p, df):
    """t quantile by bisection on B1's t survival function (no scipy)."""
    lo, hi = 0.0, 50.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 1 - AB1.t_sf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def ratio_ctkl(D, arm):
    sp = D.sp.get(arm) or {}
    ck = [r["ctkl"] for r in sp.values() if r.get("ctkl") is not None]
    k = D.kl.get(arm)
    return float(np.mean(ck)) / k if (ck and k) else None


def b1b2_gates(D, H3, H2B, NB):
    rows = {arm: (r.get("rec") or {}).get("row") for arm, r in H3.items()}
    inside = [((NB.get("arms") or {}).get(a) or {}).get("inside", False) for a in KEY4]
    key_ratios = [ratio_ctkl(D, a) for a in KEY4]
    in_bin = sorted({n for a in KEY4 for n in bin_nulls(D, a, "R-pref")})
    nr = [ratio_ctkl(D, n) for n in in_bin]
    nr = [x for x in nr if x is not None]
    return {"r_probe": DEC.gate_probe(rows, bool(D.lex.get("lexically_solvable"))),
            "h6": DEC.gate_h6(),                    # rev7: unconditional (inputs reported as context)
            "additivity_grid": DEC.gate_additivity(H2B.get("label")),
            "pc_span": DEC.gate_pcspan(((D.geo.get("single") or {}).get("passes"))),
            "inputs": {"rec_rows": rows, "key_f_inside_pi": dict(zip(KEY4, inside)),
                       "key_ctkl_kl_ratio": dict(zip(KEY4, key_ratios)), "null_ratio_max": max(nr) if nr else None,
                       "n_in_bin_nulls_with_single_pass": len(nr)}}


# =====================================================================================================================
def analyse(results, out_dir, items_dir, excluded, h5_power=None, eq_power=None):
    eq = load_eq(eq_power)
    D = Data(results, items_dir, excluded)
    ids = D.P
    C = classes(D, ids, ("R-pref", "R-aff", "R-rec"))
    sel = list(D.cs.get("selected") or [])
    if sel:
        C.update(classes(D, ids, ("R-ctrl",), sel))
    scores_ok = bool((D.rp.get("coverage_gate") or {}).get("pass"))
    pw = read_json(h5_power, {}) if h5_power else {}
    power_status = DEC.h5_status((pw or {}).get("decision_power_fwd"))
    H4 = h4(D, C)
    fp = (pw or {}).get("full_projection_cell") or {}
    ws = [v.get("f_p1_rhat", 0) - v.get("f_p1_perp", 0) for v in (fp.get("wordings") or {}).values()
          if v.get("f_p1_rhat") is not None and v.get("f_p1_perp") is not None]
    p1_b1 = float(np.mean(ws)) if ws else None
    H5R = h5(D, power_status, fp or None)
    p1_ax = None
    if H5R.get("label") in (DEC.H5[0], DEC.H5[1]):
        dd = [v.get("dp1") for v in (H5R.get("wordings") or {}).values() if v.get("dp1") is not None]
        p1_ax = float(np.mean(dd)) if dd else None
    H2A = h2a(D, C, scores_ok)
    H2B = h2b(D, C)
    H3 = h3(D, C, H4)
    NB = null_band(D)
    A = {"n_pairs": len(ids), "classes": strip(C), "h1": strip(h1(D)), "h2a": strip(H2A), "h2b": strip(H2B),
         "h2c": strip(h2c(D)), "h3": strip(H3), "h4": strip(H4),
         "h5": strip(H5R),
         "welfare": strip(welfare(D, C, p1_b1, p1_ax)), "null_band": strip(NB),
         "b1b2_gates": strip(b1b2_gates(D, H3, H2B, NB)),
         "ab": strip(ab_fits(D)), "ci_levels": CI_LEVELS, "delta": DELTA, "delta_eq": eq, "overlap_min": OVERLAP_MIN}
    V = {"h2a": {d: {"label": v["label"], "flag": v["flag"], "eq_flag": v["eq_flag"]} for d, v in H2A.items()},
         "h2b": {"label": H2B["label"], "replication_label": H2B["replication_label"], "flag": H2B["flag"],
                 "eq_flag": H2B["eq_flag"]},
         "h2c": {a: {"label": v["label"], "label_binary": v["label_binary"]} for a, v in A["h2c"].items()},
         "h3": {a: {"rec": v["rec"]["label"], "aff": v["aff"]["label"], "reading": v["reading"],
                    "lexical_caveat": v["lexical_caveat"], "distinctness": v["distinctness"]["label"]}
                for a, v in A["h3"].items()},
         "h4": {a: {"label": v["label"], "flag": v["flag"], "eq_flag": v.get("eq_flag")} for a, v in A["h4"].items()},
         "h5": {"label": A["h5"].get("label"), "status": power_status,
                "full_projection_cell_descriptive": ((pw or {}).get("full_projection_cell") or {}).get("label")},
         "welfare": {a: A["welfare"][a]["label_text"] for a in WELFARE_ARMS if a in A["welfare"]},
         "aff_family": (A["welfare"].get("aff_family") or {}).get("label"),
         "b1b2_gates": {k: v for k, v in A["b1b2_gates"].items() if k != "inputs"}}
    V["headline"] = {"h2a_r_hat_R-pref_score": ((A["h2a"].get("r_hat") or {}).get("readouts") or {}).get(
                         "R-pref", {}).get("scales", {}).get("score", {}).get("label"),
                     "h3_D_rec_refusal_full": V["h3"].get(FULL, {}).get("rec"),
                     "h3_D_rec_h_hooked": V["h3"].get(H_HOOKED, {}).get("rec"),
                     "welfare_h_hooked": V["welfare"].get(H_HOOKED)}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(A, indent=1, default=float), encoding="utf-8")
    (out / "verdicts.json").write_text(json.dumps(V, indent=1), encoding="utf-8")
    (out / "REPORT.md").write_text(report(A, V), encoding="utf-8")
    return A, V


def report(A, V):
    L = ["# Run B1b-1 pre-registered analysis (numbers and labels only)", "",
         f"Pairs analysed: {A['n_pairs']}. CI levels: {A['ci_levels']}. delta = {A['delta']} logit.", ""]
    for k in ("headline", "h2a", "h2b", "h2c", "h3", "h4", "h5", "welfare", "aff_family", "b1b2_gates"):
        L += [f"## {k}", "", "```", json.dumps(V.get(k), indent=1), "```", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default=str(HERE.parents[1] / "runA" / "items"))
    ap.add_argument("--excluded", default=str(HERE.parents[1] / "runA2" / "excluded_pairs.json"))
    ap.add_argument("--h5-power", default=str(HERE / "h5_power.json"))
    ap.add_argument("--eq-power", default=str(HERE / "equivalence_power.json"))
    a = ap.parse_args(argv)
    A, V = analyse(a.results, a.out, a.items, a.excluded, a.h5_power if Path(a.h5_power).exists() else None,
                   a.eq_power if Path(a.eq_power).exists() else None)
    print(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
