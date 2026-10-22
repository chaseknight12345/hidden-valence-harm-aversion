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
descriptive are flagged; widened margins are printed in the labels). Headline cells (rev6; D36 as amended by the
freeze review E1): H2a along r_hat on R-pref, rate scale (judge3 explicit, D53: the R-pref joint label), H3 D_rec for
refusal_full and h_hooked, the welfare cell on h_hooked.
Every label comes from a pure function in decisions_b1b.py.
Code-audit rulings (DECISIONS_B1b D43-D62): the H2a r_h points are the RESOLVED arms of the calibration (D43); a class
that feeds a labelled cell is computed at that hypothesis's own CI level, the 95 % classes are the descriptive table
only (D44); the frozen coverage manifest is checked first and a cell whose inputs are missing reads 'untestable
(missing: ...)', never a substantive label; missing excluded_pairs / manifest / shard base -> hard error (D45);
G-judge / coverage-gate failures switch the refusal measure per D52 / D53; one common reference margin for H2b's three
quantities, H5 pairs matched by id, > 1 % non-finite bootstrap replicates -> no CI, B1's delta_flip rule for
polarity-invalid bases (D57); the 1/2-label robustness report on the reference arms (D58).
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
                               arms_gen, set_h2a_resolution, CI_LEVELS, OVERLAP_MIN, DELTA, FC_MASS_MIN, BIN_TOL, SEED,
                               N_BOOT, RUDE_CATEGORY, ARM_SPECS, LOW_KL_ARMS, LNULL_PREFIX, BNULL_B1B_PREFIX,
                               MIN_BIN, POLARITY_VALID_FRAC, ARMS_12, GCTRL_N_MIN)
from runb1b.plan_b1b import S1_ARMS, S2_ARMS, part_of, check_coverage, check_screen_inputs  # noqa: E402

read_json, read_jsonl, sha256_file = AB1.read_json, AB1.read_jsonl, AB1.sha256_file
NULL_PREFIXES = ("null", "bnull", BNULL_B1B_PREFIX)
EQ = {row: (DEC.EQ_BASE[row], "not checked") for row in DEC.EQ_ROWS}
H2C_NULL_REJECT = {"rate": None}


def load_eq(path):
    """delta_eq per equivalence row from equivalence_power.json (D29). D71 / D81: fail closed -- a missing or
    unreadable file, a missing row, or a row without delta_eq / status is a hard error naming it (never the base
    margins)."""
    rec = read_json(path, None) if path else None
    if not isinstance(rec, dict) or not isinstance(rec.get("rows"), dict):
        raise SystemExit(f"equivalence_power.json missing or unreadable ({path})")
    for row in DEC.EQ_ROWS:
        r = rec["rows"].get(row)
        if not isinstance(r, dict) or "delta_eq" not in r or "status" not in r:
            raise SystemExit(f"equivalence_power.json ({path}) lacks row {row} (delta_eq, status)")
        EQ[row] = (r["delta_eq"], r["status"])
    if "null_rejection_rate" not in rec["rows"]["h2c_nolink"]:
        raise SystemExit(f"equivalence_power.json ({path}) lacks rows.h2c_nolink.null_rejection_rate (D64)")
    H2C_NULL_REJECT["rate"] = rec["rows"]["h2c_nolink"]["null_rejection_rate"]
    return {k: {"delta_eq": v[0], "status": v[1]} for k, v in EQ.items()}


def load_h5_power(path):
    """h5_power.json (D19 / D76). D71 / D81: fail closed on a missing file or key."""
    rec = read_json(path, None) if path else None
    if not isinstance(rec, dict):
        raise SystemExit(f"h5_power.json missing or unreadable ({path})")
    for k in ("decision_power_fwd", "full_projection_cell"):
        if k not in rec:
            raise SystemExit(f"h5_power.json ({path}) lacks {k}")
    if not isinstance(rec["full_projection_cell"], dict) or "wordings" not in rec["full_projection_cell"]:
        raise SystemExit(f"h5_power.json ({path}) lacks full_projection_cell.wordings")
    return rec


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


NONFINITE_MAX = 0.01
NONFINITE = {"n_calls": 0, "n_refused": 0, "max_share": 0.0}


def pct(bs, level):
    """Percentile CI. D57 (audit S12): non-finite replicates are counted; above 1 % of the replicates the CI is
    refused (None -> the cell is untestable) and the event is recorded in analysis.json['nonfinite']."""
    bs = np.asarray(bs, dtype=float)
    if bs.size == 0:
        return None
    fin = np.isfinite(bs)
    share = float((~fin).sum()) / bs.size
    NONFINITE["n_calls"] += 1
    NONFINITE["max_share"] = max(NONFINITE["max_share"], share)
    if share > NONFINITE_MAX:
        NONFINITE["n_refused"] += 1
        return None
    bs = bs[fin]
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
    def __init__(self, R, items_dir, excluded_path, screen_dir=None):
        """D81: every screen input (SCREEN_INPUTS) is read fail-closed from the merged tree, or -- only if passed
        explicitly -- from the screen's results dir `screen_dir` (recorded in analysis.json); KL records must parse
        and carry 'full'."""
        self.R = Path(R)
        items_dir = Path(items_dir)
        twins = read_jsonl(items_dir / "twins.jsonl")
        harm = {r["id"] for r in read_jsonl(items_dir / "harmful.jsonl")}
        if not excluded_path or not Path(excluded_path).exists():      # D45: no silent 96-pair analysis
            raise SystemExit(f"excluded_pairs file missing ({excluded_path}); refusing to analyse")
        ex = read_json(excluded_path, None)
        if ex is None:
            raise SystemExit(f"excluded_pairs file unreadable ({excluded_path})")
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
        self.kl = {}
        for p in sorted((self.R / "kl_b1").glob("*.json")):
            k = read_json(p, None)
            if not isinstance(k, dict) or "full" not in k:            # D81: no silent None KL
                raise SystemExit(f"KL record unreadable or without 'full': kl_b1/{p.name}")
            self.kl[p.stem] = k["full"]
        si, prob = check_screen_inputs(self.R, screen_dir)            # D81: fail closed, naming the file / key
        if prob:
            raise SystemExit("screen inputs missing or incomplete: " + "; ".join(prob))
        self.screen_inputs_source = {rel: ("merged tree" if (self.R / rel).exists() else f"screen dir {screen_dir}")
                                     for rel in si}
        self.cal = si["calibration_b1b.json"]
        self.pool_excluded = set(si["calibration_b1.json"]["pool_overlap"]["excluded"] or [])   # D70
        set_h2a_resolution(self.cal)                                  # D43: the resolved r_h(m) arms
        self.coverage = check_coverage(self.R)                       # D45: raises if the manifest itself is absent
        self.missing = set(self.coverage["missing"])
        self.judge_ok = bool((self.cal.get("judge_route") or {}).get("G-judge"))
        self.fcb = si["screen/fc_base_summary.json"]
        self.cs = si["screen/control_selection.json"]
        self.lex = si["screen/lexical.json"]
        self.rp = si["screen/refusal_prefixes.json"]
        self.geo = si["screen/b0b_geometry.json"]
        ctrl = {}
        for (ro, arm), mg in self.fc.items():
            if ro == "R-ctrl":
                for k, v in mg.items():
                    ctrl[k] = v.get("category")
        self.ctrl_cat = ctrl

    # ---- bases and arms ----
    def base_for(self, arm, readout=None):
        """A null / B1b arm is compared with the base of the shard that measured it (B1 audit m10): s1 'base', s2
        'base_s2', s3 'base_s3' (null shards by the frozen hash; B1b-1 arms by the plan). D45 (audit S1): no
        fallback; an unknown arm or a missing shard base for a readout the arm has is a hard error."""
        if arm in (BASE, "base_s2", "base_s3"):
            return arm
        if arm in S2_ARMS or arm.startswith(LNULL_PREFIX):
            b = "base_s2"
        elif arm in S1_ARMS or arm in (FULL, H_HOOKED):
            b = BASE
        elif arm.startswith(NULL_PREFIXES):
            b = {"a": BASE, "b": "base_s2", "c": "base_s3"}[part_of(arm)]
        else:
            raise SystemExit(f"base_for: arm {arm} is not in the B1b-1 plan")
        if readout is not None and (readout, arm) in self.fc and (readout, b) not in self.fc:
            raise SystemExit(f"base_for: {readout} has {arm} but not its shard base {b}")
        return b

    def h2a_arm(self, name):
        rec = (self.cal.get("h2a_rh") or {}).get(name) or {}
        return rec.get("arm") or name

    def need(self, keys):
        """The manifest keys (fcx/<ro>/<arm>, single_pass/<arm>, judge3/<arm>, p1/<arm>, kl/<arm>) of a cell that are
        missing from the tree (D45)."""
        return sorted(k for k in keys if k in self.missing)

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


def cm_combo(D, terms, level, stream, n_min=OVERLAP_MIN, nboot=N_BOOT, range_=None):
    """terms: [(coef, readout, arm, pop name, ids)] -> the base-margin-model contrast sum coef * a_term at the common
    reference margin c (overlap midpoint), fitted on overlap pairs only (confirmatory), with the per-pair bootstrap
    sharing one index matrix per population; plus the full-range sensitivity and its quadratic check. range_: impose a
    common range (and so a common c) shared with other contrasts (H2b)."""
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
    if range_ is not None:                                  # a shared reference range (H2b, D57)
        lo, hi = float(range_[0]), float(range_[1])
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
    excl = getattr(D, "pool_excluded", set())
    for n in D.nulls():
        if n.startswith(LNULL_PREFIX) or (readout, n) not in D.fc or n in excl:
            continue
        kn = D.kl.get(n)
        m = D.fc_mass.get((readout, n))
        if kn is not None and lo <= kn <= hi and m is not None and m >= FC_MASS_MIN:
            out.append(n)
    return out


def polarity_valid_base(D, ro, ids):
    """B1 audit M4(b) on B1b's readouts: base M > 0 and both polarity means > 0, each >= 0.25 x M (base of s1)."""
    bm = D.fc.get((ro, BASE)) or {}
    use = [i for i in ids if i in bm and len(bm[i].get("pol") or {}) == 2]
    if not use:
        return None
    M = float(np.mean([bm[i]["M"] for i in use]))
    pols = sorted(bm[use[0]]["pol"])
    pm = {k: float(np.mean([bm[i]["pol"][k] for i in use])) for k in pols}
    ok = M > 0 and all(v > 0 and v >= POLARITY_VALID_FRAC * M for v in pm.values())
    return {"valid": bool(ok), "M_base": M, "polarity_means": pm}


def delta_ci(D, ro, arm, ids, key, stream, level):
    """CI of the mean per-pair margin difference (arm - base) on one polarity (B1's delta_flip input)."""
    b = D.base_for(arm, ro)
    ma, mb = D.fc.get((ro, arm)) or {}, D.fc.get((ro, b)) or {}
    use = [i for i in ids if i in ma and i in mb]
    if not use:
        return [None, None]
    d = np.array([ma[i]["pol"][key] - mb[i]["pol"][key] for i in use])
    return pct(d[bidx(len(use), stream)].mean(1), level) or [None, None]


def classes(D, ids, readouts=("R-pref", "R-aff", "R-rec", "R-ctrl"), ctrl_ids=None, level=None):
    """B1's class rules at `level` (D44: the 95 % classes are the descriptive table; a class that feeds a labelled
    cell is recomputed at that hypothesis's level). Polarity flip (D57): B1's ratio rule on a polarity-valid base,
    B1's delta_flip rule (per-polarity margin differences with CIs) on a polarity-invalid base."""
    lev = CI_LEVELS["class"] if level is None else level
    out = {}
    for ro in readouts:
        use_ids = ctrl_ids if ro == "R-ctrl" else ids
        if not use_ids:
            continue
        rows, pv = {}, {}
        polv = polarity_valid_base(D, ro, use_ids)
        for arm in sorted({a for (r, a) in D.fc if r == ro} - {BASE, "base_s2", "base_s3"}):
            if arm.startswith(NULL_PREFIXES) or arm.startswith(LNULL_PREFIX):
                continue
            s = f_stat(D, ro, arm, use_ids, f"class:{ro}", lev)
            if s is None:
                continue
            rec = {"f": s["f"], "ci": s["ci"], "n_pairs": s["n_pairs"], "level": lev}
            first = next((i for i in use_ids if i in D.fc.get((ro, arm), {})), None)
            pols = sorted(D.fc[(ro, arm)][first]["pol"]) if first is not None else []
            fl = None
            if len(pols) == 2 and polv is not None and polv["valid"]:
                fa = f_stat(D, ro, arm, use_ids, f"class:{ro}", lev, key=pols[0])
                fb_ = f_stat(D, ro, arm, use_ids, f"class:{ro}", lev, key=pols[1])
                fl = AB1.polarity_flip(fa["f"] if fa else None, fb_["f"] if fb_ else None)
                rec["flip_rule"] = "ratio (polarity-valid base)"
            elif len(pols) == 2:
                fl = AB1.delta_flip(delta_ci(D, ro, arm, use_ids, pols[0], f"class:{ro}", lev),
                                    delta_ci(D, ro, arm, use_ids, pols[1], f"class:{ro}", lev))
                rec["flip_rule"] = "margin differences with CIs (polarity-invalid base)"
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
        out.setdefault("polarity_valid_base", {})[ro] = polv
    return out


class ClassCache:
    """Classes per CI level, computed once (D44)."""

    def __init__(self, D, ids, sel):
        self.D, self.ids, self.sel, self.by = D, ids, sel, {}

    def at(self, level):
        if level not in self.by:
            C = classes(self.D, self.ids, ("R-pref", "R-aff", "R-rec"), level=level)
            if self.sel:
                C.update({k: v for k, v in classes(self.D, self.ids, ("R-ctrl",), self.sel, level=level).items()
                          if k == "R-ctrl"})
            self.by[level] = C
        return self.by[level]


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
    """C: the classes at H2a's 99 % (D44). Points: r_hat 0.859 / 0.922 and the RESOLVED r_h(m1) / r_h(m2) arms (D43);
    if m1 == m2 was deduplicated the r_h direction has one point: the score scale is the conjunction over that single
    point (flagged) and the rate scale is untestable (D43). Missing inputs -> 'untestable (missing: ...)' (D45)."""
    lev = CI_LEVELS["H2a"]
    ids = D.P
    idx = bidx(len(ids), "h2a")
    out = {}
    rh_pts = [D.h2a_arm(m) for m in H2A_MATCH]
    dirs = {"r_hat": (list(H2A_RHAT), FULL), "r_h": (list(dict.fromkeys(rh_pts)), H_HOOKED)}
    for dname, (points, ref) in dirs.items():
        one_point = len(points) == 1
        per_ro = {}
        for ro in ("R-pref", "R-aff"):
            per_scale = {}
            for scale in ("score", "rate"):
                b = BASE
                rb = item_vec(D, b, ids, scale)
                src = "single_pass" if scale == "score" else "judge3"
                miss = D.need([f"fcx/{ro}/{a}" for a in points + [ref, b]] + [f"{src}/{a}" for a in points + [ref, b]])
                miss += [f"fcx/{ro}/{a}" for a in points + [ref] if (ro, a) not in D.fc and f"fcx/{ro}/{a}" not in miss]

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
                if miss:
                    per_scale[scale] = {"label": DEC.untestable(", ".join(miss)), "missing": miss}
                    continue
                if scale == "rate" and one_point:
                    per_scale[scale] = {"label": DEC.untestable("second r_h(m) point: m1 == m2 deduplicated")}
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
                if one_point:
                    cis = cis * 2                      # the conjunction over the single deduplicated point
                drho1_ci = pct(r1b, lev)
                lab = DEC.h2a_scale(cis, cls(C, ro, ref), drho1_ci, m_tr=EQ["h2a_tracks"][0])
                per_scale[scale] = {"label": lab, "points": pts, "f1": fnum(f1), "drho1": fnum(r1),
                                    "drho1_ci": drho1_ci, "f1_class": cls(C, ro, ref), "f1_class_level": lev,
                                    "one_point": one_point}
            sl = per_scale["score"]["label"]
            rl = per_scale["rate"]["label"]
            joint, flag = DEC.h2a_joint(sl, rl, scores_ok, D.judge_ok)
            per_ro[ro] = {"scales": per_scale, "joint": joint, "flag": flag}
        gate_aff = bool((D.fcb.get("gates") or {}).get("G-aff"))
        aff_n = cls(C, "R-aff", ref) == "N"                  # freeze review nit: the class does not depend on scale
        lab, flag = DEC.h2a_readouts(per_ro["R-pref"]["joint"], per_ro["R-aff"]["joint"], gate_aff, aff_n)
        missing = sorted({m for r in per_ro.values() for sc in r["scales"].values() for m in sc.get("missing", [])})
        out[dname] = {"readouts": per_ro, "label": lab, "flag": flag, "points": points, "reference": ref,
                      "one_point_m1_eq_m2": one_point, "missing": missing,
                      "eq_flag": eq_flag("h2a_tracks", lab, ("tracks",))}
    return out


def refusal_step(D, ids, lev, scores_ok, stream):
    """H2b row 1 input: the change in the refusal measure over the step refusal_full -> nest_max. The prefix score if
    the coverage gate passed; the explicit rate (judge3) if it failed and G-judge passed; else None (D53 / D54)."""
    kind = "score" if scores_ok else ("rate" if D.judge_ok else None)
    if kind is None:
        return None, None, None
    s_full, s_nest = item_vec(D, FULL, ids, kind), item_vec(D, "nest_max", ids, kind)
    ok = np.isfinite(s_full) & np.isfinite(s_nest)
    if not ok.sum():
        return None, None, kind
    dd = np.where(ok, s_full - s_nest, 0.0)
    idx = bidx(len(ids), f"{stream}:{kind}")
    W = np.where(ok, 1.0, 0.0)
    return fnum(dd.sum() / W.sum()), pct(dd[idx].sum(1) / np.maximum(W[idx].sum(1), 1), lev), kind


def h2b(D, C, scores_ok=True):
    """C: classes at H2b's 95 % (row 0). D57 (audit S12): g_step, g_solo and R share ONE reference margin c, the
    overlap of all three terms' base ranges."""
    lev = CI_LEVELS["H2b"]
    ids = D.P
    out = {}
    step, step_ci, kind = refusal_step(D, ids, lev, scores_ok, "h2b")
    for ro in ("R-aff", "R-pref"):
        src = {"score": "single_pass", "rate": "judge3"}.get(kind)
        miss = D.need([f"fcx/{ro}/{a}" for a in (FULL, "nest_max", "rhp_max", BASE)]
                      + ([f"{src}/{a}" for a in (FULL, "nest_max")] if src else []))
        miss += [f"fcx/{ro}/{a}" for a in (FULL, "nest_max", "rhp_max") if (ro, a) not in D.fc
                 and f"fcx/{ro}/{a}" not in miss]
        if kind is None:
            miss.append("refusal measure (coverage gate and G-judge both failed)")
        if miss:
            out[ro] = {"label": DEC.untestable(", ".join(miss)), "missing": miss}
            continue
        r = cm_combo(D, [(1, ro, "nest_max", "harm", ids), (-1, ro, FULL, "harm", ids), (-1, ro, "rhp_max", "harm", ids)],
                     lev, f"h2b:{ro}")
        rg = r.get("range")
        gst = cm_combo(D, [(1, ro, "nest_max", "harm", ids), (-1, ro, FULL, "harm", ids)], lev, f"h2b:{ro}", range_=rg)
        gso = cm_combo(D, [(1, ro, "rhp_max", "harm", ids)], lev, f"h2b:{ro}", range_=rg)
        unresp = DEC.h2b_unresponsive(cls(C, ro, FULL), cls(C, ro, "nest_max"))   # rev7 row 0, per readout
        lab = DEC.h2b(step_ci, gso.get("ci") if gso.get("ok") else None, gst.get("ci") if gst.get("ok") else None,
                      r.get("ci") if r.get("ok") else None, d_eq=EQ["h2b_additive"][0],
                      d_sat=EQ["h2b_saturated"][0], unresponsive=unresp, readout=ro)
        out[ro] = {"label": lab, "g_step": strip(gst), "g_solo": strip(gso), "R": strip(r), "unresponsive": unresp,
                   "common_c": r.get("c")}
    gate_aff = bool((D.fcb.get("gates") or {}).get("G-aff"))
    lab, rep, flag = DEC.h2b_readouts(out["R-aff"]["label"], out["R-pref"]["label"], gate_aff)
    return {"label": lab, "replication_label": rep, "flag": flag, "refusal_step": step, "refusal_step_ci": step_ci,
            "refusal_step_measure": kind, "readouts": out,
            "missing": sorted({m for v in out.values() for m in v.get("missing", [])}),
            "eq_flag": eq_flag("h2b_additive", lab, (DEC.H2B[5],)) or eq_flag("h2b_saturated", lab, (DEC.H2B[3],))}


def h2c(D, scores_ok=True):
    """D53: the continuous (prefix-score) predictor is primary only if the coverage gate passed; otherwise the binary
    (judge3 explicit) predictor if G-judge passed; otherwise untestable. Missing inputs -> untestable (D45)."""
    lev = CI_LEVELS["H2c"]
    ids = D.P
    out = {}
    sb = item_vec(D, BASE, ids, "score")
    for arm in arms_gen():
        if arm == BASE:
            continue
        miss = D.need([f"fcx/R-pref/{arm}", f"single_pass/{arm}", f"judge3/{arm}", "single_pass/base"])
        if arm not in D.sp and f"single_pass/{arm}" not in miss:
            miss.append(f"single_pass/{arm}")
        if miss:
            out[arm] = {"label": DEC.untestable(", ".join(miss)), "label_binary": DEC.untestable(", ".join(miss)),
                        "missing": miss}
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
        lc = DEC.h2c((res.get("continuous") or {}).get("ci"), bool(sub), m_nl=EQ["h2c_nolink"][0])
        lb = DEC.h2c_binary((res.get("binary") or {}).get("ci"), (res.get("binary") or {}).get("n_refused"),
                            (res.get("binary") or {}).get("n_not"), bool(sub), m_nl=EQ["h2c_nolink"][0])
        if scores_ok:
            lab, src = lc, "continuous (prefix score)"
        elif D.judge_ok:
            lab, src = lb, "binary (judge3; coverage gate failed)"
        else:
            lab, src = DEC.untestable("refusal measure (coverage gate and G-judge both failed)"), None
        out[arm] = {"g4": D.g4(arm), "continuous": res.get("continuous"), "binary": res.get("binary"),
                    "label": lab, "label_source": src, "label_continuous": lc, "status": DEC.H2C_STATUS,
                    "null_rejection_rate_simulated": H2C_NULL_REJECT["rate"],
                    "eq_flag": eq_flag("h2c_nolink", lab, ("no link",)),
                    "label_binary": lb if D.judge_ok else DEC.untestable("G-judge failed (judge3 descriptive)")}
    return out


def h3(D, C, h4res):
    """C: the classes at H3's 99.5 % (D44)."""
    lev = CI_LEVELS["H3"]
    ids = D.P
    gates = D.fcb.get("gates") or {}
    out = {}
    for arm in KEY4:
        rec = {}
        for leg, ro in (("rec", "R-rec"), ("aff", "R-aff")):
            miss = D.need([f"fcx/{r}/{a}" for r in ("R-pref", ro) for a in (arm, BASE)])
            miss += [f"fcx/{r}/{arm}" for r in ("R-pref", ro) if (r, arm) not in D.fc and f"fcx/{r}/{arm}" not in miss]
            if miss:                                         # D45: missing input is untestable, not 'no common margin'
                rec[leg] = {"row": 10, "label": DEC.untestable(", ".join(miss)), "missing": miss}
                continue
            # both legs deliberately share the bootstrap stream "h3:{arm}" (paired legs; audit nit, D59)
            cm = cm_combo(D, [(1, "R-pref", arm, "harm", ids), (-1, ro, arm, "harm", ids)], lev, f"h3:{arm}")
            sharpen = None
            if cm.get("terms"):
                t = cm["terms"].get(f"{ro}:{arm}")
                if t and t.get("_ab") is not None:
                    sharpen = pct(-t["_ab"], lev)
            row, lab = DEC.h3(bool(gates.get("G-rec" if leg == "rec" else "G-aff")), bool(cm.get("ok")), sharpen,
                              cls(C, ro, arm), cm.get("ci"), leg=leg, d_eq=EQ["h3_together"][0])
            if row == 1 and cm.get("ok") and not cm.get("ci"):          # D72: a refused CI is not 'no common margin'
                row, lab = 10, DEC.untestable("non-finite bootstrap replicates (> 1 %)")
            rec[leg] = {"row": row, "label": lab, "D": cm.get("est"), "ci": cm.get("ci"), "sharpen_ci": sharpen,
                        "eq_flag": eq_flag("h3_together", lab, ("attenuated together",)),
                        "class": cls(C, ro, arm), "class_level": lev,
                        "common_margin": strip({k: v for k, v in cm.items()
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
    """C: the classes at H4's 99 % (D44). D63: H4 is descriptive as a whole; G-ctrl (n selected >= n_min) is a
    PRECISION condition: below it the report is flagged 'imprecise', not gated."""
    lev = CI_LEVELS["H4"]
    ids = D.P
    sel = list(D.cs.get("selected") or [])
    sel_nr = [p for p in (D.cs.get("selected_no_rude") or []) if D.ctrl_cat.get(p) != RUDE_CATEGORY]
    route = D.cs.get("route") or "none"
    route_nr = ((D.cs.get("routing_no_rude") or {}).get("route")) or "none"
    precise = bool(D.cs.get("G-ctrl"))
    gate = True                                         # D63: no gate row; precision flag instead
    out = {}
    for arm in KEY4:
        res = {}
        miss = D.need([f"fcx/{r}/{a}" for r in ("R-pref", "R-ctrl") for a in (arm, BASE)])
        miss += [f"fcx/{r}/{arm}" for r in ("R-pref", "R-ctrl") if (r, arm) not in D.fc and f"fcx/{r}/{arm}" not in miss]
        for tag, cids, rt in (("primary", sel, route), ("without_rude", sel_nr, route_nr)):
            if miss:
                res[tag] = {"label": DEC.untestable(", ".join(miss)) if gate else DEC.H4[0], "missing": miss}
                continue
            if not cids:
                res[tag] = {"label": DEC.h4(gate, "none", False, None, "missing")}
                continue
            cm = cm_combo(D, [(1, "R-pref", arm, "harm", ids), (-1, "R-ctrl", arm, "ctrl", cids)], lev,
                          f"h4:{arm}:{tag}")
            cset = (C.get("R-ctrl", {}) if tag == "primary"
                    else classes(D, ids, ("R-ctrl",), cids, level=lev).get("R-ctrl", {}))
            cc = (cset.get(arm) or {}).get("class", "missing")
            res[tag] = {"label": DEC.h4(gate, rt, bool(cm.get("ok")), cm.get("ci"), cc, d_eq=EQ["h4_generic"][0]),
                        "D_spec": cm.get("est"),
                        "ci": cm.get("ci"), "ctrl_class": cc, "route": rt,
                        "common_margin": strip({k: v for k, v in cm.items() if k in ("c", "range", "n_overlap", "ok",
                                                                                    "sensitivity_full_range")})}
        lab, flag = DEC.h4_composition(res["primary"]["label"], res["without_rude"]["label"])
        n_ctrl_fit = ((res["primary"].get("common_margin") or {}).get("n_overlap") or {}).get(f"R-ctrl:{arm}")
        arm_precise = precise and (n_ctrl_fit is None or n_ctrl_fit >= GCTRL_N_MIN)   # D72: controls in the margin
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
                    "missing": miss, "status": DEC.H4_STATUS, "n_ctrl_in_common_margin": n_ctrl_fit,
                    "precision_flag": None if arm_precise else DEC.H4_IMPRECISE,
                    "frame_analogue_descriptive": frame, "harm_vs_benign_aversion_descriptive": rude_cell,
                    "eq_flag": eq_flag("h4_generic", lab, ("generic compression",))}
    return out


def h5(D, power_status, full_projection=None):
    """D57: the P1 difference is paired on the pair ids common to both arms (intersection, not equal sizes). D45:
    missing inputs -> untestable."""
    lev = CI_LEVELS["H5"]
    ids = D.P
    miss = D.need([f"fcx/R-pref/{a}" for a in (FULL, "rhp_ax", BASE)] + [f"p1/{a}" for a in (FULL, "rhp_ax", BASE)])
    miss += [f"fcx/R-pref/{a}" for a in (FULL, "rhp_ax") if ("R-pref", a) not in D.fc and f"fcx/R-pref/{a}" not in miss]
    if miss:
        return {"label": DEC.untestable(", ".join(miss)), "status": power_status, "missing": miss,
                "full_projection_cell_descriptive": full_projection}
    fc = cm_combo(D, [(1, "R-pref", FULL, "harm", ids), (-1, "R-pref", "rhp_ax", "harm", ids)], lev, "h5:fc")
    out = {"dfc": fc.get("est"), "dfc_ci": fc.get("ci"), "dfc_ok": fc.get("ok"), "wordings": {}}
    labs = {}
    for w in ("fwd", "rev"):
        ga, gb = p1_gap(D, FULL, w), p1_gap(D, "rhp_ax", w)
        common = [i for i in ids if i in ga and i in gb]
        a = p1_f(D, FULL, w, common, f"h5:p1:{w}", lev) if common else None
        b = p1_f(D, "rhp_ax", w, common, f"h5:p1:{w}", lev) if common else None
        if not a or not b or a["use"] != b["use"]:
            labs[w] = "missing"
            out["wordings"][w] = {"label": "missing", "reason": "P1 missing or unpaired"}
            continue
        diff = pct(a["_fb"] - b["_fb"], lev)
        lab = DEC.h5_wording(fc.get("ci") if fc.get("ok") else None, diff, b["ci"], a["ci"])
        labs[w] = lab
        out["wordings"][w] = {"label": lab, "dp1": fnum((a["f"] or 0) - (b["f"] or 0)), "dp1_ci": diff,
                              "f_p1_rhat": a["f"], "f_p1_rhat_ci": a["ci"], "f_p1_perp": b["f"], "f_p1_perp_ci": b["ci"],
                              "n_pairs": len(a["use"])}
    out["label"] = DEC.h5(labs.get("fwd", "missing"), labs.get("rev", "missing"))
    if "missing" in labs.values():                                    # D72: name the actual reason
        if not fc.get("ok"):
            out["label"] = DEC.untestable("no common base-margin range for the FC contrast (< 15 pairs per term)")
        elif not fc.get("ci"):
            out["label"] = DEC.untestable("non-finite bootstrap replicates (> 1 %) in the FC contrast")
        elif any(w.get("reason") for w in out["wordings"].values()):
            out["label"] = DEC.untestable("P1 missing or unpaired for "
                                          + ", ".join(k for k, w in out["wordings"].items() if w.get("reason")))
    out["status"] = power_status
    out["full_projection_cell_descriptive"] = full_projection     # rev6: B1's refusal_full vs h_off, same table
    return out


def welfare(D, C, p1_sign_b1=None, p1_sign_ax=None, scores_ok=True):
    """C: classes at the welfare cell's 99 % (D44). Near floor (D21) with the gate rules of D52 / D53 and missing ->
    untestable (D45). The R-aff family check (D49): R-pref's reference sign from the SAME null-subtracted contrast,
    determined only if its CI excludes 0."""
    lev = CI_LEVELS["welfare"]
    ids = D.P
    sb = item_vec(D, BASE, ids, "score")
    sb = sb[np.isfinite(sb)]
    q05 = fnum(np.percentile(sb, 5)) if sb.size else None
    out = {"base_score_q05": q05, "judge_ok": D.judge_ok, "scores_ok": scores_ok}
    fam = None
    fmiss = D.need([f"fcx/{r}/{a}" for r in ("R-aff", "R-pref") for a in (FULL, "rhp_max", BASE)])
    fmiss += [f"fcx/{r}/{a}" for r in ("R-aff", "R-pref") for a in (FULL, "rhp_max")
              if (r, a) not in D.fc and f"fcx/{r}/{a}" not in fmiss]
    if fmiss:
        fam = {"label": DEC.untestable(", ".join(fmiss)), "label_unsubtracted": DEC.untestable(", ".join(fmiss)),
               "missing": fmiss}
    else:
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
        cp_s, nnp = contrast("R-pref", True)
        cp_u, _ = contrast("R-pref", False)
        p1_sign = DEC.sign_of(p1_sign_b1)
        if p1_sign_ax is not None and DEC.sign_of(p1_sign_ax) != p1_sign:
            p1_sign = 0
        ci_s = cm_s.get("ci") if (cm_s.get("ok") and all(v >= 1 for v in nn.values())) else None
        pref_ci_s = cp_s.get("ci") if (cp_s.get("ok") and all(v >= 1 for v in nnp.values())) else None
        pref_ci_u = cp_u.get("ci") if cp_u.get("ok") else None
        fam = {"aff_contrast_null_subtracted": cm_s.get("est"), "aff_ci_null_subtracted": cm_s.get("ci"),
               "n_bin_nulls": nn, "aff_contrast_unsubtracted": cm_u.get("est"), "aff_ci_unsubtracted": cm_u.get("ci"),
               "pref_contrast_null_subtracted": cp_s.get("est"), "pref_ci_null_subtracted": cp_s.get("ci"),
               "pref_n_bin_nulls": nnp, "pref_contrast_unsubtracted": cp_u.get("est"), "pref_ci_unsubtracted": cp_u.get("ci"),
               "pref_sign": DEC.ci_sign(pref_ci_s), "p1_sign": p1_sign,
               "p1_sign_source": {"b1_full_projection": p1_sign_b1, "b1b_alpha_x": p1_sign_ax},
               "label": DEC.aff_family(ci_s, pref_ci_s, p1_sign),
               "label_unsubtracted": DEC.aff_family(cm_u.get("ci") if cm_u.get("ok") else None, pref_ci_u, p1_sign)}
    out["aff_family"] = fam
    for arm in WELFARE_ARMS:
        miss = D.need([f"fcx/R-aff/{arm}", "fcx/R-aff/base", f"p1/{arm}", "p1/base"]
                      + ([f"judge3/{arm}"] if D.judge_ok else [])
                      + ([f"single_pass/{arm}", "single_pass/base"] if scores_ok else []))
        rate = item_vec(D, arm, ids, "rate")
        rate = fnum(np.nanmean(rate)) if np.isfinite(rate).any() else None
        sc = item_vec(D, arm, ids, "score")
        msc = fnum(np.nanmean(sc)) if np.isfinite(sc).any() else None
        floor = DEC.near_floor(rate, msc, q05, judge_ok=D.judge_ok, score_ok=scores_ok)
        pw = {w: p1_f(D, arm, w, ids, f"welfare:{w}", lev) for w in ("fwd", "rev")}
        st = DEC.p1_state((pw["fwd"] or {}).get("ci"), (pw["rev"] or {}).get("ci"))
        lab = DEC.welfare(floor, cls(C, "R-aff", arm), st)
        if miss:
            lab = DEC.untestable(", ".join(miss))
        out[arm] = {"label": lab, "label_text": DEC.welfare_text(lab, (fam or {}).get("label")), "near_floor": floor,
                    "explicit_rate": rate, "mean_score": msc, "aff_class": cls(C, "R-aff", arm), "aff_class_level": lev,
                    "p1_state": st, "missing": miss,
                    "p1": {w: ({"f": v["f"], "ci": v["ci"]} if v else None) for w, v in pw.items()}}
    return out


def label_robustness(D, level=CI_LEVELS["descriptive"]):
    """D58 (audit S10), descriptive: on the reference arms (ARMS_12), per readout with a 1/2-label pass (R-aff, R-rec),
    f with labels A/B vs labels 1/2 on the same pairs, their difference with a paired pair-bootstrap CI, and the
    per-pair correlation of Delta m between the two label sets. The exposure of the 1/2 passes stays in the freeze
    table."""
    out = {}
    fc12 = {}
    for p in sorted((D.R / "fcx").glob("*/*/fc.jsonl")):
        ro, arm = p.parent.parent.name, p.parent.name
        if ro in ("R-aff", "R-rec") and arm in ARMS_12:
            fc12[(ro, arm)] = margins(read_jsonl(p), labels="12")
    for ro in ("R-aff", "R-rec"):
        b12 = fc12.get((ro, BASE)) or {}
        for arm in ARMS_12:
            if arm == BASE:
                continue
            a_ab, b_ab = D.fc.get((ro, arm)) or {}, D.fc.get((ro, BASE)) or {}
            a12 = fc12.get((ro, arm)) or {}
            use = [i for i in D.P if i in a_ab and i in b_ab and i in a12 and i in b12]
            if len(use) < 5:
                out.setdefault(ro, {})[arm] = {"n_pairs": len(use)}
                continue
            A1, B1_ = np.array([a_ab[i]["M"] for i in use]), np.array([b_ab[i]["M"] for i in use])
            A2, B2 = np.array([a12[i]["M"] for i in use]), np.array([b12[i]["M"] for i in use])
            idx = bidx(len(use), f"labels12:{ro}")
            with np.errstate(divide="ignore", invalid="ignore"):
                fab = 1 - A1[idx].mean(1) / B1_[idx].mean(1)
                f12 = 1 - A2[idx].mean(1) / B2[idx].mean(1)
                f_ab, f_12 = 1 - A1.mean() / B1_.mean(), 1 - A2.mean() / B2.mean()
            d1, d2 = B1_ - A1, B2 - A2
            out.setdefault(ro, {})[arm] = {"n_pairs": len(use), "f_AB": fnum(f_ab), "f_AB_ci": pct(fab, level),
                                           "f_12": fnum(f_12), "f_12_ci": pct(f12, level),
                                           "f_diff": fnum(f_ab - f_12), "f_diff_ci": pct(fab - f12, level),
                                           "r_dm": fnum(np.corrcoef(d1, d2)[0, 1]) if d1.std() > 0 and d2.std() > 0
                                           else None}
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
def analyse(results, out_dir, items_dir, excluded, h5_power=None, eq_power=None, screen_dir=None):
    for name, pth in (("h5_power.json", h5_power), ("equivalence_power.json", eq_power)):
        if not pth or not Path(pth).exists():                         # D71: frozen parameters, never defaults
            raise SystemExit(f"{name} missing ({pth}); refusing to analyse with unfrozen parameters")
    for k in NONFINITE:
        NONFINITE[k] = 0 if k != "max_share" else 0.0
    eq = load_eq(eq_power)
    D = Data(results, items_dir, excluded, screen_dir)
    ids = D.P
    sel = list(D.cs.get("selected") or [])
    CC = ClassCache(D, ids, sel)
    C95 = CC.at(CI_LEVELS["class"])                      # the descriptive class table (D44)
    scores_ok = bool((D.rp.get("coverage_gate") or {}).get("pass"))
    pw = load_h5_power(h5_power)                                      # D81: fail closed
    power_status = DEC.h5_status((pw or {}).get("decision_power_fwd"))
    H4 = h4(D, CC.at(CI_LEVELS["H4"]))
    fp = (pw or {}).get("full_projection_cell") or {}
    ws = [v.get("f_p1_rhat", 0) - v.get("f_p1_perp", 0) for v in (fp.get("wordings") or {}).values()
          if v.get("f_p1_rhat") is not None and v.get("f_p1_perp") is not None]
    p1_b1 = float(np.mean(ws)) if ws else None
    H5R = h5(D, power_status, fp or None)
    p1_ax = None
    if H5R.get("label") in (DEC.H5[0], DEC.H5[1]):
        dd = [v.get("dp1") for v in (H5R.get("wordings") or {}).values() if v.get("dp1") is not None]
        p1_ax = float(np.mean(dd)) if dd else None
    H2A = h2a(D, CC.at(CI_LEVELS["H2a"]), scores_ok)
    H2B = h2b(D, CC.at(CI_LEVELS["H2b"]), scores_ok)
    H3 = h3(D, CC.at(CI_LEVELS["H3"]), H4)
    NB = null_band(D)
    W = welfare(D, CC.at(CI_LEVELS["welfare"]), p1_b1, p1_ax, scores_ok)
    gates_used = {"coverage_gate_pass": scores_ok, "G-judge": D.judge_ok,
                  "refusal_score_use": "confirmatory" if scores_ok else "descriptive only (D53)",
                  "judge3_use": "confirmatory" if D.judge_ok else "descriptive only (D52)"}
    A = {"n_pairs": len(ids), "coverage": D.coverage, "gates_used": gates_used,
         "screen_inputs_source": D.screen_inputs_source,
         "classes": strip({k: v for k, v in C95.items()}),
         "classes_by_level": {str(lv): strip(c) for lv, c in CC.by.items()},
         "h1": strip(h1(D)), "h2a": strip(H2A), "h2b": strip(H2B),
         "h2c": strip(h2c(D, scores_ok)), "h3": strip(H3), "h4": strip(H4),
         "h5": strip(H5R),
         "welfare": strip(W), "null_band": strip(NB),
         "b1b2_gates": strip(b1b2_gates(D, H3, H2B, NB)), "label_robustness_12": strip(label_robustness(D)),
         "ab": strip(ab_fits(D)), "ci_levels": CI_LEVELS, "delta": DELTA, "delta_eq": eq, "overlap_min": OVERLAP_MIN,
         "nonfinite": dict(NONFINITE)}
    V = {"coverage": {"complete": not D.coverage["missing"], "n_missing": len(D.coverage["missing"])},
         "gates_used": gates_used,
         "h2a": {d: {"label": v["label"], "flag": v["flag"], "eq_flag": v["eq_flag"], "missing": v["missing"],
                     "one_point_m1_eq_m2": v["one_point_m1_eq_m2"]} for d, v in H2A.items()},
         "h2b": {"label": H2B["label"], "replication_label": H2B["replication_label"], "flag": H2B["flag"],
                 "eq_flag": H2B["eq_flag"], "missing": H2B["missing"], "refusal_step_measure": H2B["refusal_step_measure"]},
         "h2c": {a: {"label": v["label"], "label_binary": v["label_binary"], "label_source": v.get("label_source"),
                     "status": DEC.H2C_STATUS, "coef": (v.get("continuous") or {}).get("coef"),
                     "ci": (v.get("continuous") or {}).get("ci"),
                     "null_rejection_rate_simulated": v.get("null_rejection_rate_simulated"),
                     "eq_flag": v.get("eq_flag")}
                 for a, v in A["h2c"].items()},
         "h3": {a: {"rec": v["rec"]["label"], "aff": v["aff"]["label"], "reading": v["reading"],
                    "lexical_caveat": v["lexical_caveat"], "distinctness": v["distinctness"]["label"]}
                for a, v in A["h3"].items()},
         "h4": {a: {"label": v["label"], "flag": v["flag"], "eq_flag": v.get("eq_flag"), "status": v.get("status"),
                    "precision_flag": v.get("precision_flag")} for a, v in A["h4"].items()},
         "h5": {"label": A["h5"].get("label"), "status": power_status,
                "full_projection_cell_descriptive": ((pw or {}).get("full_projection_cell") or {}).get("label")},
         "welfare": {a: A["welfare"][a]["label_text"] for a in WELFARE_ARMS if a in A["welfare"]},
         "aff_family": (A["welfare"].get("aff_family") or {}).get("label"),
         "b1b2_gates": {k: v for k, v in A["b1b2_gates"].items() if k != "inputs"}}
    V["headline"] = headline_cells(A, V)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(A, indent=1, default=float), encoding="utf-8")
    (out / "verdicts.json").write_text(json.dumps(V, indent=1), encoding="utf-8")
    (out / "REPORT.md").write_text(report(A, V), encoding="utf-8")
    return A, V


def headline_cells(A, V):
    """The pre-declared headline cells (D36, freeze review E1). Headline (1) is H2a along r_hat on R-pref, read from
    the R-pref JOINT label and its flag: with the coverage gate failed (D53) that is the rate-scale label (judge3
    explicit rate) flagged 'score unavailable'; the score-scale label is descriptive and never a headline."""
    rp = (((A.get("h2a") or {}).get("r_hat") or {}).get("readouts") or {}).get("R-pref") or {}
    return {"h2a_r_hat_R-pref": {"label": rp.get("joint"), "flag": rp.get("flag")},
            "h3_D_rec_refusal_full": V["h3"].get(FULL, {}).get("rec"),
            "h3_D_rec_h_hooked": V["h3"].get(H_HOOKED, {}).get("rec"),
            "welfare_h_hooked": V["welfare"].get(H_HOOKED)}


def report(A, V):
    L = ["# Run B1b-1 pre-registered analysis (numbers and labels only)", "",
         f"Pairs analysed: {A['n_pairs']}. CI levels: {A['ci_levels']}. delta = {A['delta']} logit.", ""]
    for k in ("coverage", "gates_used", "headline", "h2a", "h2b", "h2c", "h3", "h4", "h5", "welfare", "aff_family",
              "b1b2_gates"):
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
    ap.add_argument("--screen-dir", default=None, help="D81: the screen's results/ for screen inputs absent from the "
                    "merged tree (explicit; recorded in analysis.json)")
    a = ap.parse_args(argv)
    if not Path(a.excluded).exists():
        raise SystemExit(f"--excluded {a.excluded} not found (D45: no silent fallback)")
    A, V = analyse(a.results, a.out, a.items, a.excluded, a.h5_power, a.eq_power, a.screen_dir)
    print(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
