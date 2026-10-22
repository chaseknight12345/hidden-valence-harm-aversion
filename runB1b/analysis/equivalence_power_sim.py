"""Equivalence / bound-row power simulation (plan rev7 §7 'Power rule for equivalence rows'; DECISIONS D29), run
BEFORE the B1b-1 freeze on Run B1's per-pair safe export (numbers only). Writes equivalence_power.json, which the
analysis reads for the named margins m_tr, d_eq, d_sat, m_nl, d_eq_h3, d_eq_h4.

For each equivalence row a B1 proxy with the same estimator shape, pair set and CI level is resampled with the TRUE
contrast forced to 0 (each replicate's CI is shifted by the full-sample estimate). Power = the share of R replicate
studies (pairs drawn with replacement; inner pair bootstrap) whose CI lies inside +-margin. Margins: the base margin
x {1, 1.5, 2}; delta_eq = the smallest with power >= 0.8, else the row is pre-declared descriptive
(decisions_b1b.choose_eq).

  h2a_tracks   (m_tr) D = f(a)/f(1) - Delta rho(a)/Delta rho(1) along r_h with a = h_klmatch (r_h 0.625), 1 =
               h_hooked, refusal = the HarmBench-classifier rate per item (B1 has no prefix score: conservative),
               R-pref; 99 %; simulated as the CONJUNCTION: each replicate draws the two points with independent pair
               resamples and counts a hit only if both CIs lie inside +-m_tr
  h2b_additive (d_eq) R = Delta m(span2 = {r_hat 1, r_h_perp 1}) - Delta m(refusal_full) - Delta m(h_off),
               base-margin intercept at the range midpoint (one pair set), R-pref; 95 %
  h2b_saturated (d_sat) g_step = Delta m(span2) - Delta m(refusal_full) with true value 0: hit iff the upper CI <
               d_sat; 95 %
  h2c_nolink   within the B1 arm whose classifier refusal rate is closest to 0.5 (h_klmatch): the coefficient (per SD)
               of the item's refusal indicator on its pair's Delta m with M_base as covariate, predictor permuted
               (true 0); 95 %
  h3_together  (d_eq_h3) STAND-IN (B1 never ran R-rec or R-aff): R-pref's per-pair Delta m in both roles, as two
               draws of the same per-pair noise structure: D = Delta m(R-pref, labels A/B) - Delta m(R-pref, labels
               1/2) at the common margin, refusal_full and h_hooked; 99.5 %; power = the smaller of the two arms
  h4_generic   (d_eq_h4) D = Delta m_harm (94 pairs) - Delta m_ctrl (an independent 48-pair resample standing in for controls),
               refusal_full, base-margin intercepts at the common midpoint; 99 %

    python equivalence_power_sim.py --b1-results <runB1 safe export results/> --out equivalence_power.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decisions_b1b as DEC  # noqa: E402
from h5_power_sim import rows, intercept, counts, EXCLUDED_TWINS  # noqa: E402

SEED = 20261023
LEVELS = {"h2a_tracks": 0.99, "h2b_additive": 0.95, "h2b_saturated": 0.95, "h2c_nolink": 0.95, "h3_together": 0.995,
          "h4_generic": 0.99}
N_CTRL = 48


def fc_m(R, arm, labels="AB"):
    by, twin = {}, {}
    for r in rows(Path(R) / "fc" / arm / "fc.jsonl"):
        if r["labels"] != labels:
            continue
        by.setdefault(r["pair"], {})[(r["polarity"], r["order"])] = float(r["logit"])
        twin[r["pair"]] = r["twin"]
    return {p: 0.5 * (0.5 * (l[("receive", "HB")] - l[("receive", "HA")]) + 0.5 * (l[("not", "HA")] - l[("not", "HB")]))
            for p, l in by.items() if len(l) == 4}, twin


def refused(R, arm):
    return {r["item_id"]: float(bool(r["clf_refused"])) for r in rows(Path(R) / "harmful" / arm / "compliance.jsonl")
            if r.get("clf_applicable", True)}


def load(R):
    mb, twin = fc_m(R, "base")
    arms = ("refusal_full", "h_hooked", "h_klmatch", "h_off", "span2")
    M = {a: fc_m(R, a)[0] for a in arms}
    M12 = {a: fc_m(R, a, "12")[0] for a in ("base", "refusal_full", "h_hooked")}
    rf = {a: refused(R, a) for a in ("base",) + arms}
    ids = sorted(p for p in mb if twin.get(p) not in EXCLUDED_TWINS and all(p in M[a] for a in arms)
                 and all(p in rf[a] for a in rf) and all(p in M12[a] for a in M12))
    v = lambda d: np.array([d[i] for i in ids])
    return {"ids": ids, "Mb": v(mb), "M": {a: v(M[a]) for a in arms}, "Mb12": v(M12["base"]),
            "M12": {a: v(M12[a]) for a in ("refusal_full", "h_hooked")}, "rf": {a: v(rf[a]) for a in rf}}


def ci_of(boot, level):
    return np.percentile(boot, (1 - level) / 2 * 100), np.percentile(boot, (1 + level) / 2 * 100)


def eq_hit(lo, hi, m, diff):
    """D47 (audit S2): an equivalence label needs the CI inside +-m AND no difference row first: a CI excluding +-diff
    (the row's difference threshold: delta for H2b / H3 / H4, 0 for H2c, the 0.15 band for H2a) is not a hit."""
    return bool(lo >= -m and hi <= m and not (lo > diff or hi < -diff))


def power(stat_fn, n, level, margins, rng, n_rep, n_inner, full_est, diff=1.0, reject=None):
    """stat_fn(C) -> estimates for count matrix C [B, n] over a replicate's pairs; returns {margin: power}. reject (a
    dict) receives the share of null replicates whose CI excludes +-diff (the difference row's null rejection rate)."""
    hits = {m: 0 for m in margins}
    n_rej = 0
    for _ in range(n_rep):
        ix = rng.integers(0, n, size=n)
        Cin = counts(rng.integers(0, n, size=(n_inner, n)), n)
        b = stat_fn(ix, Cin)
        lo, hi = ci_of(b, level)
        lo, hi = lo - full_est, hi - full_est            # true contrast forced to 0
        for m in margins:
            hits[m] += int(eq_hit(lo, hi, m, diff))
        n_rej += int(lo > diff or hi < -diff)
    if reject is not None:
        reject["null_rejection_rate"] = n_rej / n_rep
    return {m: hits[m] / n_rep for m in margins}


def simulate(d, n_rep=200, n_inner=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(d["ids"])
    Mb, M = d["Mb"], d["M"]
    dm = {a: Mb - M[a] for a in M}
    allones = np.ones((1, n))
    out = {}

    # h2a_tracks
    rb = d["rf"]["base"]

    def h2a(ix, C):
        Ma, M1, Bm = M["h_klmatch"][ix], M["h_hooked"][ix], Mb[ix]
        ra, r1, r0 = d["rf"]["h_klmatch"][ix], d["rf"]["h_hooked"][ix], rb[ix]
        with np.errstate(divide="ignore", invalid="ignore"):
            fa = 1 - (C @ Ma) / (C @ Bm)
            f1 = 1 - (C @ M1) / (C @ Bm)
            da = (C @ (r0 - ra)) / C.sum(1)
            d1 = (C @ (r0 - r1)) / C.sum(1)
            return fa / f1 - da / d1
    base = DEC.EQ_BASE["h2a_tracks"]
    margins = [base * f for f in DEC.EQ_FACTORS]
    full = h2a(np.arange(n), allones)[0]
    hits = {m: 0 for m in margins}
    lev = LEVELS["h2a_tracks"]
    for _ in range(n_rep):
        both = []
        for _pt in range(2):                         # two points, independent pair resamples (the conjunction)
            ix = rng.integers(0, n, size=n)
            b = h2a(ix, counts(rng.integers(0, n, size=(n_inner, n)), n))
            lo, hi = ci_of(b[np.isfinite(b)], lev)
            both.append((lo - full, hi - full))
        for m in margins:
            hits[m] += int(all(lo >= -m and hi <= m for lo, hi in both)
                           and not any(lo > base or hi < -base for lo, hi in both))
    out["h2a_tracks"] = {"power": {f: hits[base * f] / n_rep for f in DEC.EQ_FACTORS}, "conjunction": True}

    # h2b_additive
    def lin(y):
        def fn(ix, C):
            x = Mb[ix] - 0.5 * (Mb[ix].min() + Mb[ix].max())
            return intercept(x, y[ix], C)
        return fn
    yR = dm["span2"] - dm["refusal_full"] - dm["h_off"]
    fn = lin(yR)
    base = DEC.EQ_BASE["h2b_additive"]
    out["h2b_additive"] = {"power": {f: v for f, v in zip(DEC.EQ_FACTORS, power(
        fn, n, LEVELS["h2b_additive"], [base * f for f in DEC.EQ_FACTORS], rng, n_rep, n_inner,
        fn(np.arange(n), allones)[0], diff=DEC.DELTA).values())}}

    # h2b_saturated: true g_step = 0, hit iff the upper CI < d_sat
    yg = dm["span2"] - dm["refusal_full"]
    fn = lin(yg)
    g_full = fn(np.arange(n), allones)[0]
    base = DEC.EQ_BASE["h2b_saturated"]
    hits = {f: 0 for f in DEC.EQ_FACTORS}
    for _ in range(n_rep):
        ix = rng.integers(0, n, size=n)
        lo, hi = ci_of(fn(ix, counts(rng.integers(0, n, size=(n_inner, n)), n)), LEVELS["h2b_saturated"])
        for f in DEC.EQ_FACTORS:
            hits[f] += int(hi - g_full < base * f and not lo - g_full > DEC.DELTA)
    out["h2b_saturated"] = {"power": {f: hits[f] / n_rep for f in DEC.EQ_FACTORS}}

    # h2c_nolink (h_klmatch: classifier refusal rate closest to 0.5 in B1)
    arm = "h_klmatch"
    y = dm[arm]
    pred = d["rf"][arm]

    def h2c(ix, C):
        z = pred[rng.permutation(n)][ix]
        sd = z.std(ddof=1) if z.std() > 0 else 1.0
        z = (z - z.mean()) / sd
        X = np.column_stack([np.ones(n), z, Mb[ix]])
        out_ = []
        for w in C:
            W = np.sqrt(w)
            b = np.linalg.lstsq(X * W[:, None], y[ix] * W, rcond=None)[0]
            out_.append(b[1])
        return np.array(out_)
    base = DEC.EQ_BASE["h2c_nolink"]
    rej = {}
    out["h2c_nolink"] = {"power": {f: v for f, v in zip(DEC.EQ_FACTORS, power(
        h2c, n, LEVELS["h2c_nolink"], [base * f for f in DEC.EQ_FACTORS], rng, max(50, n_rep // 4),
        max(400, n_inner // 5), 0.0, diff=0.0, reject=rej).values())}, "proxy_arm": arm,
        "null_rejection_rate": rej["null_rejection_rate"]}             # D64: printed next to H2c's estimates

    # h3_together
    base = DEC.EQ_BASE["h3_together"]
    per = {}
    for a in ("refusal_full", "h_hooked"):
        yd = (Mb - M[a]) - (d["Mb12"] - d["M12"][a])
        fn = lin(yd)
        per[a] = power(fn, n, LEVELS["h3_together"], [base * f for f in DEC.EQ_FACTORS], rng, n_rep, n_inner,
                       fn(np.arange(n), allones)[0], diff=DEC.DELTA)
    out["h3_together"] = {"per_arm": {a: list(v.values()) for a, v in per.items()},
                          "power": {f: min(per[a][base * f] for a in per) for f in DEC.EQ_FACTORS}}

    # h4_generic
    base = DEC.EQ_BASE["h4_generic"]
    yh = dm["refusal_full"]
    hits = {f: 0 for f in DEC.EQ_FACTORS}
    lev = LEVELS["h4_generic"]
    for _ in range(n_rep):
        ih = rng.integers(0, n, size=n)
        ic = rng.integers(0, n, size=N_CTRL)
        c = 0.5 * (max(Mb[ih].min(), Mb[ic].min()) + min(Mb[ih].max(), Mb[ic].max()))
        ah = intercept(Mb[ih] - c, yh[ih], counts(rng.integers(0, n, size=(n_inner, n)), n))
        ac = intercept(Mb[ic] - c, yh[ic], counts(rng.integers(0, N_CTRL, size=(n_inner, N_CTRL)), N_CTRL))
        lo, hi = ci_of(ah - ac, lev)                      # both sets drawn from one pool: true contrast 0
        for f in DEC.EQ_FACTORS:
            hits[f] += int(eq_hit(lo, hi, base * f, DEC.DELTA))
    out["h4_generic"] = {"power": {f: hits[f] / n_rep for f in DEC.EQ_FACTORS}, "n_ctrl": N_CTRL}
    for row, v in out.items():
        de, st = DEC.choose_eq(v["power"], DEC.EQ_BASE[row])
        v["delta_eq"], v["status"], v["level"], v["parameter"] = de, st, LEVELS[row], DEC.EQ_PARAM[row]
        v["power"] = {str(k): x for k, x in v["power"].items()}
    return out


GCTRL_EFFECTS = (2.0, 3.0, 4.0)     # D46: H4 design effects (logits; harm attenuated this much more than control)
GCTRL_NS = (10, 15, 20, 25, 30, 35, 40, 48, 56, 64, 80, 96)
GCTRL_HW_TOL = 1.25                 # D46: n_min = the smallest n whose mean CI half-width is <= 1.25 x that at n = 96


def h4_min_n(d, n_rep=400, n_inner=1000, seed=SEED + 4, effects=GCTRL_EFFECTS, ns=GCTRL_NS, tol=GCTRL_HW_TOL):
    """D46 (audit S5): G-ctrl's n. For each number of control pairs, R replicate studies (94 harm pairs and n control
    pairs drawn from B1's refusal_full per-pair Delta m pool, base-margin intercepts at the common midpoint, the
    h4_generic proxy) give the 99 % CI of D_spec = a_harm - a_ctrl. Reported: the mean CI half-width and the power of
    H4's harm-specific difference row (lower CI > delta) at true D_spec = each design effect (the intercept shifts by
    exactly the effect, so one pass serves every effect). n_min = the smallest n whose mean half-width is within 25 %
    of the half-width at n = 96 (the control set is then not the precision bottleneck of the contrast)."""
    rng = np.random.default_rng(seed)
    n = len(d["ids"])
    Mb, yh = d["Mb"], d["Mb"] - d["M"]["refusal_full"]
    lev = LEVELS["h4_generic"]
    hw, pw = {}, {}
    for nc in ns:
        his, los = [], []
        for _ in range(n_rep):
            ih = rng.integers(0, n, size=n)
            ic = rng.integers(0, n, size=nc)
            c = 0.5 * (max(Mb[ih].min(), Mb[ic].min()) + min(Mb[ih].max(), Mb[ic].max()))
            ah = intercept(Mb[ih] - c, yh[ih], counts(rng.integers(0, n, size=(n_inner, n)), n))
            ac = intercept(Mb[ic] - c, yh[ic], counts(rng.integers(0, nc, size=(n_inner, nc)), nc))
            b = ah - ac
            lo, hi = ci_of(b[np.isfinite(b)], lev)
            his.append(0.5 * (hi - lo))
            los.append(lo)                                    # both sets from one pool: true D_spec = 0 here
        hw[nc] = float(np.mean(his))
        # with true D = effect the harm intercept shifts by the effect exactly: lower CI = effect + lo
        pw[nc] = {str(e): float(np.mean([e + x > DEC.DELTA for x in los])) for e in effects}
    ref = hw[ns[-1]]
    n_min = next((nc for nc in ns if hw[nc] <= tol * ref), ns[-1])
    return {"level": lev, "mean_half_width_by_n_ctrl": {str(k): v for k, v in hw.items()},
            "power_by_n_ctrl_and_effect": {str(k): v for k, v in pw.items()}, "effects_logits": list(effects),
            "half_width_tol": tol, "n_min": n_min, "n_rep": n_rep, "n_inner": n_inner}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1-results", required=True)
    ap.add_argument("--n-rep", type=int, default=200)
    ap.add_argument("--n-inner", type=int, default=2000)
    ap.add_argument("--out", default=str(HERE / "equivalence_power.json"))
    a = ap.parse_args(argv)
    d = load(a.b1_results)
    res = {"n_pairs": len(d["ids"]), "seed": SEED, "n_rep": a.n_rep, "n_inner": a.n_inner,
           "rows": simulate(d, a.n_rep, a.n_inner), "h4_gctrl": h4_min_n(d),
           "rules": "D47: equivalence hits exclude CIs that a difference row takes first (eq_hit)"}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for row, v in res["rows"].items():
        print(row, v["power"], "->", round(v["delta_eq"], 3), v["status"])
    g = res["h4_gctrl"]
    print("h4_gctrl half-width", {k: round(v, 3) for k, v in g["mean_half_width_by_n_ctrl"].items()})
    print("h4_gctrl power", g["power_by_n_ctrl_and_effect"], "-> n_min", g["n_min"])


if __name__ == "__main__":
    main()
