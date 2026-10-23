"""C1 power and expected-verdict simulation (plan rev2 §9, F8; adapted from equivalence_power_sim.py and
b1b2_power_sim.py). numpy only; numbers only.

    provisional (C1-0):  python c1_power_sim.py --qwen-golden <verify_b1b2/work> --out c1_power_provisional.json
    final (C1-S):        python c1_power_sim.py --qwen-golden ... --llama-screen <C1 screen summary> --out c1_power.json

Model. A Qwen-like truth = the B1b estimates on the merged B1b-1 / B1b-2 trees. Every statistic's sampling noise is
its own FROZEN-estimator pair-bootstrap distribution on the Qwen per-pair data (f_stat / cm_combo / the D1 same-index
bootstrap, all on ONE shared index matrix, so the cells' correlations are the data's own: R-pref / R-aff / R-rec / D /
P1 move together as they did in Qwen); a simulated study draws one bootstrap replicate j and sets
    estimate = truth + k (replicate_j - truth),   CI = estimate + k (Qwen CI - Qwen estimate)
(skew kept). Logit-scale quantities (L2's D_rec, delta) scale with M_bar / M_bar_Qwen; f-scale ones do not. Null bins
and H6 bands are drawn from the Qwen members' own f values (skewed, not normal), spread fixed or x k. W1 and M1 share
items (their correlation is reported; the plan's r = 0.8 is the minimum asserted). NA paths: degenerate dose points,
G-judge failure and thin bins enter with probabilities (provisional 0; scenario values reported).
Outputs (the freeze table): m_tr, delta_eq_h3, delta_p / delta_eq (H7; B1b-2's frozen 0.075 carried in the
provisional run), P(class E) at h_hooked per readout, W4 feasibility, the M1 band powers, P(M1 strong form), and
P(overall verdict | Qwen-like truth) per (M_bar, k, null spread). M1's headline form does NOT depend on this file
(pre-committed, F1).
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import runc1  # noqa: E402,F401
import decisions_b1b as DEC1  # noqa: E402
import decisions_b1b2 as DEC2  # noqa: E402
import decisions_c1 as DC  # noqa: E402
import prereg_analysis_b1b1 as AN1  # noqa: E402
import prereg_analysis_b1b2 as AN2  # noqa: E402
import prereg_analysis_c1 as PA  # noqa: E402

SEED = 20261023
MBAR_SWEEP = (13.3, 16.0, 20.0, 30.0)
KS = (1.0, 1.5, 2.0)
SPREADS = ("fixed", "prop_k")
M_TR_LADDER = (0.15, 0.225, 0.30)
D_EQ_H3_LADDER = (1.0, 1.5, 2.0)
POWER_MIN = 0.80
STREAM = "c1sim"


def ci_off(est, ci):
    return (ci[0] - est, ci[1] - est)


class Qwen:
    """The Qwen per-pair inputs and their shared-index bootstrap replicates."""

    def __init__(self, golden_work, repo):
        g = Path(golden_work)
        AN1.load_eq(repo / "runB1b" / "analysis" / "equivalence_power.json")
        inner = AN1.Data(g / "results_b1", g / "items", repo / "runA2" / "excluded_pairs.json",
                         screen_dir=g / "b1screen")
        D = PA.DataAdapter(inner, {"rhat_m1": "rhat_0859", "rhat_m2": "rhat_0922"})
        self.D = D
        ids = D.P
        n = len(ids)
        self.n = n
        S = f"{STREAM}:harm"
        self.idx = AN1.bidx(n, S)
        lev99, lev995 = 0.99, 0.995
        self.f = {}
        for ro in ("R-pref", "R-aff", "R-rec"):
            s = AN1.f_stat(D, ro, "h_hooked", ids, S, lev99)
            s995 = AN1.f_stat(D, ro, "h_hooked", ids, S, lev995)
            self.f[ro] = {"est": s["f"], "boot": s["_fb"], "ci99": s["ci"], "ci995": s995["ci"],
                          "M_base": s["M_base"]}
        self.mbar = self.f["R-pref"]["M_base"]
        # D1 (rate scale) on the same index matrix
        rb = AN1.item_vec(D, "base", ids, "rate")
        self.d1 = {}
        for ro in ("R-pref", "R-aff"):
            def fr(arm):
                dm, m0 = AN1.dm_arrays(D, ro, arm, ids)
                ma = m0 - dm
                ra = AN1.item_vec(D, arm, ids, "rate")
                okv = np.isfinite(ma) & np.isfinite(m0) & np.isfinite(ra) & np.isfinite(rb)
                W = okv.astype(float)
                Ma, Mb, Ra, Rb = (np.where(okv, v, 0.0) for v in (ma, m0, ra, rb))
                with np.errstate(divide="ignore", invalid="ignore"):
                    fb = 1 - Ma[self.idx].sum(1) / Mb[self.idx].sum(1)
                    rbb = (Rb[self.idx].sum(1) - Ra[self.idx].sum(1)) / W[self.idx].sum(1)
                    f0 = 1 - Ma.sum() / Mb.sum()
                    r0 = (Rb.sum() - Ra.sum()) / W.sum()
                return f0, fb, r0, rbb
            f1, f1b, r1, r1b = fr("refusal_full")
            pts = []
            for a in ("rhat_0859", "rhat_0922"):
                fa, fab, ra, rab = fr(a)
                d0 = fa / f1 - ra / r1
                db = fab / f1b - rab / r1b
                ci = AN1.pct(db, lev99)
                pts.append({"est": d0, "boot": db, "ci": ci, "position": float(ra / r1)})
            self.d1[ro] = {"points": pts, "drho1_ci": AN1.pct(r1b, lev99), "drho1_boot": r1b, "drho1": r1}
        # L2: D_rec at the common margin (cm_combo's own replicates on the same matrix: stream c1sim + ':harm')
        cm = AN1.cm_combo(D, [(1, "R-pref", "h_hooked", "harm", ids), (-1, "R-rec", "h_hooked", "harm", ids)],
                          lev995, STREAM)
        self.drec = {"est": cm["est"], "boot": cm["_boot"], "ci": cm["ci"],
                     "sharpen_boot": -cm["terms"]["R-rec:h_hooked"]["_ab"]}
        # P1 (welfare) on the same matrix
        self.p1 = {}
        for w in ("fwd", "rev"):
            s = AN1.p1_f(D, "h_hooked", w, ids, S, 0.99)
            self.p1[w] = {"est": s["f"], "boot": s["_fb"], "ci": s["ci"]}
        rate = AN1.item_vec(D, "h_hooked", ids, "rate")
        self.rate_h = {"est": float(np.nanmean(rate)), "boot": np.nanmean(rate[self.idx], 1)}
        # bins (R-aff for W1, every readout for L1)
        self.bins = {ro: [AN1.f_point(D, ro, nn, ids) for nn in AN1.bin_nulls(D, "h_hooked", ro)]
                     for ro in ("R-pref", "R-aff", "R-rec")}
        # H6 bands (R-pref) from B1b-2's survivors
        with PA.soft_b1b1_integrity({}):
            D2 = AN2.Data2(g / "results_b2r", g / "results_b1", g / "items", repo / "runA2" / "excluded_pairs.json",
                           g / "b1screen")
        keep, recs = AN2.h6_survivors(D2, "h_hooked")
        self.band = {f: [recs[nn]["f_pref"] for nn in keep[f]] for f in ("construct", "inlp")}
        self.corr_pref_aff = float(np.corrcoef(self.f["R-pref"]["boot"], self.f["R-aff"]["boot"])[0, 1])
        self.raff_ctrl = PA.raff_rows(g / "results_b2r", D2)


def draw(stat, j, k, scale=1.0, ci_key="ci"):
    est = stat["est"] + k * (stat["boot"][j] - stat["est"])
    lo, hi = ci_off(stat["est"], stat[ci_key])
    return scale * est, [scale * (est + k * lo), scale * (est + k * hi)]


def sim_nulls(vals, n, rng, k, spread):
    v = np.array([x for x in vals if x is not None], dtype=float)
    mu = v.mean()
    x = rng.choice(v, size=n, replace=True)
    s = k if spread == "prop_k" else 1.0
    return list(mu + (x - mu) * s)


def classify(f, ci, nulls, n_min=15):
    nt = AN1.AB1.null_test(f, nulls, n_min)
    beats = bool(nt.get("beats_raw") and nt.get("p_pred") is not None and nt["p_pred"] <= 0.05)
    return DEC1.classify(ci, beats, nt.get("thin"))


def pos_scale(Q, positions, i, ro="R-pref"):
    """Relative residuals for the D simulation at Llama's REALISED dose positions (audit B6): D = f(a)/f(1) -
    drho(a)/drho(1) is a difference of ratios whose numerators scale with the position p, so its sampling noise is
    taken as ~ 1/p: residuals at Qwen's realised position q are scaled by q / p (clipped to [0.25, 4]). Without a
    Llama screen (the provisional run) the scale is 1, i.e. Qwen's realised positions (0.70 / 0.865); since DC9 these
    are also C1's D1 target positions (0.70 / 0.86), so the provisional file reflects the plan's expectation."""
    if not positions:
        return 1.0
    q = Q.d1[ro]["points"][i].get("position")
    p = positions[i]
    if not q or not p or p <= 0:
        return 1.0
    return float(min(4.0, max(0.25, q / p)))


def one_study(Q, j, k, mbar, spread, rng, m_tr=0.225, d_eq_h3=1.5, p_degen=0.0, p_gjudge_fail=0.0, p_thin=0.0,
              n_bin=15, row6_descriptive=False, positions=None, rate_h=None):
    sc = mbar / Q.mbar
    # D1
    labs, wide = {}, {}
    for ro in ("R-pref", "R-aff"):
        cis = []
        for i, p in enumerate(Q.d1[ro]["points"]):
            ps = pos_scale(Q, positions, i, ro)
            est = ps * k * (p["boot"][j] - p["est"]) + p["est"]
            lo, hi = ci_off(p["est"], p["ci"])
            cis.append([est + ps * k * lo, est + ps * k * hi])
        dr = Q.d1[ro]
        drci = [dr["drho1"] + k * (x - dr["drho1"]) for x in dr["drho1_ci"]]
        labs[ro] = DEC1.h2a_scale(cis, "E", drci, m_tr=m_tr)
        wide[ro] = DEC1.h2a_scale(cis, "E", drci, m_tr=DC.M_TR_WIDE)
        if ro == "R-pref":
            pd = [c[0] + (c[1] - c[0]) / 2 for c in cis]
    d1 = DC.d1(labs["R-pref"], wide["R-pref"], labs["R-aff"], pd, m_tr, degenerate=rng.random() < p_degen)
    # classes vs bins (99.5 % for L1 / L2; 99 % for W1)
    thin = rng.random() < p_thin
    c995, c99 = {}, {}
    for ro in ("R-pref", "R-aff", "R-rec"):
        nulls = sim_nulls(Q.bins[ro], 14 if thin else n_bin, rng, k, spread)
        f, ci = draw(Q.f[ro], j, k, ci_key="ci995")
        c995[ro] = classify(f, ci, nulls)
        f, ci = draw(Q.f[ro], j, k, ci_key="ci99")
        c99[ro] = classify(f, ci, nulls)
    # L2
    d_dec, d_oth, _ = DC.deltas(mbar)
    est, ci = draw(Q.drec, j, k, scale=sc)
    sb = Q.drec["sharpen_boot"]
    sh_est = float(np.mean(sb)) * sc
    sharpen = [sh_est + k * (float(np.percentile(sb, 0.25)) * sc - sh_est),
               sh_est + k * (float(np.percentile(sb, 99.75)) * sc - sh_est)]
    row, _ = DEC1.h3(True, True, sharpen, c995["R-rec"], ci, d=d_dec, leg="rec", d_eq=d_eq_h3)
    l2 = DC.l2(row, ci, d_dec, row6_descriptive=row6_descriptive)
    # W1
    r0 = Q.rate_h["est"] if rate_h is None else rate_h        # Llama's h_hooked VALIDATION rate (final run)
    rate = max(0.0, r0 + k * (Q.rate_h["boot"][j] - Q.rate_h["est"]))
    floor = DEC1.near_floor(rate, None, None, judge_ok=True, score_ok=False)
    p1 = {w: draw(Q.p1[w], j, k)[1] for w in ("fwd", "rev")}
    st = DEC1.p1_state(p1["fwd"], p1["rev"])
    w1 = DC.w1(floor, c99["R-aff"], st, gjudge_ok=rng.random() >= p_gjudge_fail)
    # M1 (R-pref at 99 % vs the bands; Holm over one arm)
    fk, _ = draw(Q.f["R-pref"], j, k, ci_key="ci99")
    bc = AN2.band_stats(fk, sim_nulls(Q.band["construct"], 18, rng, k, spread))
    bi = AN2.band_stats(fk, sim_nulls(Q.band["inlp"], 15, rng, k, spread))

    def beats(b, key="nt_up"):
        nt = b.get(key) or {}
        return bool(nt.get("beats_raw") and nt.get("p_pred") is not None and nt["p_pred"] <= 0.05)
    sc_ = DEC2.band_state(bc["n"], beats(bc), False, bc.get("inside_pi"), 15)
    si_ = DEC2.band_state(bi["n"], beats(bi), beats(bi, "nt_down"), bi.get("inside_pi"), 15)
    crow, _ = DEC2.h6_construct(sc_)
    m1, m1s = DC.m1(crow, si_), DC.m1_strong(crow, si_)
    cells = (d1, l2, w1, m1)
    return {"cells": cells, "verdict": DC.verdict(cells), "m1_strong": m1s, "classes995": c995, "classes99": c99,
            "band": (sc_, si_)}


def run_grid(Q, reps, seed=SEED, m_tr=0.225, d_eq_h3=1.5, mbar_actual=None, na=None, row6_descriptive=False,
             positions=None, rate_h=None):
    na = na or {}
    out = {}
    mbars = list(MBAR_SWEEP) + ([mbar_actual] if mbar_actual is not None else [])
    for spread in SPREADS:
        for mb in mbars:
            for k in KS:
                rng = np.random.default_rng([seed, int(mb * 10), int(k * 10), SPREADS.index(spread)])
                js = rng.integers(0, len(Q.f["R-pref"]["boot"]), size=reps)
                res = [one_study(Q, int(j), k, mb, spread, rng, m_tr, d_eq_h3, row6_descriptive=row6_descriptive,
                                 positions=positions, rate_h=rate_h, **na) for j in js]
                cells = np.array([r["cells"] for r in res])
                rec = {"P_R": {c: float((cells[:, i] == "R").mean()) for i, c in enumerate(DC.HEADLINE)},
                       "P_outcome": {c: {o: float((cells[:, i] == o).mean()) for o in DC.OUTCOMES}
                                     for i, c in enumerate(DC.HEADLINE)},
                       "P_verdict": {v: float(np.mean([r["verdict"] == v for r in res])) for v in DC.VERDICTS},
                       "P_m1_strong_R": float(np.mean([r["m1_strong"] == "R" for r in res])),
                       "P_class_E_995": {ro: float(np.mean([r["classes995"][ro] == "E" for r in res]))
                                         for ro in ("R-pref", "R-aff", "R-rec")},
                       "P_band": {"construct_above": float(np.mean([r["band"][0] == "above" for r in res])),
                                  "inlp_above": float(np.mean([r["band"][1] == "above" for r in res])),
                                  "inlp_above_or_between": float(np.mean([r["band"][1] in ("above", "between")
                                                                          for r in res]))}}
                out[f"spread={spread}|Mbar={mb:g}|k={k:g}"] = rec
    return out


def equivalence_margins(Q, reps=2000, seed=SEED, positions=None, mbar=None):
    """m_tr (D1 'tracks' conjunction) and delta_eq_h3 (L2 row 6) under a true contrast of 0 at k = 1: the smallest
    ladder value with power >= 0.8 (decisions_b1b.choose_eq). Final run (audit B6): the D residuals at Llama's realised
    dose positions (pos_scale) and the D_rec residuals scaled by M_bar_Llama / M_bar_Qwen (relative residuals)."""
    sc = (mbar / Q.mbar) if mbar else 1.0
    rng = np.random.default_rng([seed, 99])
    js = rng.integers(0, len(Q.f["R-pref"]["boot"]), size=reps)
    pw = {}
    for m in M_TR_LADDER:
        hit = 0
        for j in js:
            ok = True
            for i, p in enumerate(Q.d1["R-pref"]["points"]):
                ps = pos_scale(Q, positions, i)
                e = ps * (p["boot"][j] - p["est"])              # centred: true D = 0
                lo, hi = ci_off(p["est"], p["ci"])
                c = [e + ps * lo, e + ps * hi]
                ok = ok and c[0] >= -m and c[1] <= m and not (c[0] > 0.15 or c[1] < -0.15)
            hit += ok
        pw[m] = hit / reps
    m_tr = next((m for m in M_TR_LADDER if pw[m] >= POWER_MIN), M_TR_LADDER[-1])
    h2a_status = "confirmatory" if any(pw[m] >= POWER_MIN for m in M_TR_LADDER) else "descriptive"
    pw3 = {}
    for d in D_EQ_H3_LADDER:
        e = sc * (Q.drec["boot"][js] - Q.drec["est"])
        lo, hi = ci_off(Q.drec["est"], Q.drec["ci"])
        pw3[d] = float(np.mean((e + sc * lo >= -d) & (e + sc * hi <= d)))
    d_eq = next((d for d in D_EQ_H3_LADDER if pw3[d] >= POWER_MIN), D_EQ_H3_LADDER[-1])
    return {"m_tr": m_tr, "m_tr_power": {str(k): v for k, v in pw.items()}, "h2a_status": h2a_status,
            "delta_eq_h3": d_eq, "delta_eq_h3_power": {str(k): v for k, v in pw3.items()},
            "delta_eq_h3_status": "confirmatory" if pw3[d_eq] >= POWER_MIN else "descriptive"}


def w4_feasibility(Q, pool=380):
    rows, cids = Q.raff_ctrl
    if "base" not in rows:
        return {"status": "no Qwen control rows"}
    cb = [rows["base"][i] for i in cids if i in rows["base"]]
    hb = list(AN2.mvals(Q.D.fc.get(("R-aff", "base"))).values())
    rng = DC.w4_common_range(PA._qs(hb), PA._qs(cb))
    frac = float(np.mean([rng[0] <= x <= rng[1] for x in cb])) if rng else 0.0
    return {"qwen_controls": len(cb), "common_range": rng, "share_in_range": frac,
            "expected_in_range_at_pool": frac * pool, "n_min": DC.W4_N_MIN,
            "note": "(B) is feasible only if >= 15 eligible controls fall in the harm q05-q95 base-margin range; "
                    "the final run uses Llama's eligible pool (pilot)"}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


LLAMA_KEYS = ("mbar_base_rpref", "positions_val96", "rho_base96", "rho_one96", "val_rates_256")


def read_llama_inputs(path):
    """The screen's power inputs (written once by the pod at the end of C1-S base_arm: c1/power_inputs_c1.json).
    Every key is required (audit B6): a file without them is refused, never silently ignored."""
    d = json.loads(Path(path).read_text())
    miss = [k for k in LLAMA_KEYS if d.get(k) is None]
    if miss:
        raise SystemExit(f"--llama-screen {path}: missing {miss}; refusing (the final power file must use Llama's "
                         "screen outputs)")
    if len(d["positions_val96"]) != 2 or any(v is None for v in d["positions_val96"]):
        raise SystemExit("--llama-screen: positions_val96 must hold the two D1 points' realised positions")
    if d["val_rates_256"].get("h_hooked") is None:
        raise SystemExit("--llama-screen: val_rates_256 needs h_hooked's VALIDATION rate")
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-golden", required=True, help="the B1b-2 verifier work dir (results_b1, results_b2r, ...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--llama-screen", default=None, help="C1 screen summary (final run): mbar, dose positions, ...")
    a = ap.parse_args(argv)
    repo = runc1.REPO
    Q = Qwen(a.qwen_golden, repo)
    llama = read_llama_inputs(a.llama_screen) if a.llama_screen else None
    mbar_actual = (llama or {}).get("mbar_base_rpref")
    pos = (llama or {}).get("positions_val96")
    rate_h = ((llama or {}).get("val_rates_256") or {}).get("h_hooked")
    eq = equivalence_margins(Q, positions=pos, mbar=mbar_actual)
    r6d = eq["delta_eq_h3_status"] == "descriptive"            # rev2.2: a descriptive row 6 reads I, not N
    grid = run_grid(Q, a.reps, m_tr=eq["m_tr"], d_eq_h3=eq["delta_eq_h3"], mbar_actual=mbar_actual,
                    row6_descriptive=r6d, positions=pos, rate_h=rate_h)
    scen = run_grid(Q, max(a.reps // 2, 100), m_tr=eq["m_tr"], d_eq_h3=eq["delta_eq_h3"], row6_descriptive=r6d,
                    na={"p_degen": 0.10, "p_gjudge_fail": 0.10, "p_thin": 0.10}, positions=pos, rate_h=rate_h)
    h7 = json.loads((repo / "runB1b" / "analysis" / "h7_power.json").read_text())
    rec = {"provisional": llama is None,
           "basis": "Qwen per-pair data (B1b-1 / B1b-2 merged trees)" + ("" if llama else "; PROVISIONAL (C1-0)"),
           "inputs_sha256": {"results_b1/merge_manifest.json":
                             sha256_file(Path(a.qwen_golden) / "results_b1" / "merge_manifest.json"),
                             "results_b2r/merge_manifest.json":
                             sha256_file(Path(a.qwen_golden) / "results_b2r" / "merge_manifest.json")},
           "llama_inputs_sha256": sha256_file(a.llama_screen) if llama else None,
           "llama_inputs": llama, "qwen_positions": [p["position"] for p in Q.d1["R-pref"]["points"]],
           "seed": SEED, "reps": a.reps, "qwen_mbar_rpref": Q.mbar,
           "corr_rpref_raff_bootstrap": Q.corr_pref_aff, "corr_asserted_min": 0.8,
           **eq, "delta_p": h7["delta_p"], "delta_eq": h7["delta_eq"],
           "delta_p_source": "B1b-2 frozen h7_power.json (M3 is optional in C1; final run re-derives)",
           "w4": w4_feasibility(Q), "grid": grid, "grid_na_scenario": {"p_degen": 0.10, "p_gjudge_fail": 0.10,
                                                                         "p_thin": 0.10, "grid": scen},
           "m1_form": "relabelled form pre-committed (F1); this file does not decide it"}
    Path(a.out).write_text(json.dumps(rec, indent=1, default=float))
    head = {key: (round(v["P_verdict"]["headline replicated on a second model"], 3),
                  round(v["P_verdict"]["partially replicated"], 3), round(v["P_verdict"]["not replicated"], 3))
            for key, v in grid.items()}
    print(json.dumps({"m_tr": eq["m_tr"], "m_tr_power": eq["m_tr_power"], "delta_eq_h3": eq["delta_eq_h3"],
                      "h2a_status": eq["h2a_status"], "verdict (replicated, partial, not)": head}, indent=1))
    return rec


if __name__ == "__main__":
    main()
