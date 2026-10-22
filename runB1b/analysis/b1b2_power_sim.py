"""Pre-freeze power simulation for Run B1b-2 (plan §3.4, §9 step 4; DECISIONS_B1b2 D95). numpy only; numbers only.

    python b1b2_power_sim.py --b1b1-results <B1b-1 merged results/ or its safe export results/> --out h7_power.json
        [--probe-margins <B1b-2 screen results/screen2/probe_base_margins.json>] [--nsim 400] [--nboot 2000]

H7 (delta_p, delta_eq). The B1b-1 R-rec data are FIXED (observed); only the probe readout is new. Per key arm, probe
margins under the arm are simulated as M_arm,i = (1 - f_true) M_base,i + e_i, with M_base,i the base P_comp margins
from the screen (--probe-margins; without them the base R-rec margins stand in and the result is marked
'provisional') and e_i the arm's R-rec per-pair residual scale (sd of m_arm - (1 - f_rec) m_base, relative to the base
mean) carried over to the probe scale, correlated rho in {0, 0.5} with the R-rec residual of the same pair. The 99 %
paired-bootstrap CI of d = f_rec - f_comp is recomputed per simulation.
  delta_eq = the smallest grid value (0.025, 0.05, 0.075, 0.10) whose equivalence power P(CI within +-g | d = 0) >=
             0.8 on BOTH key arms at the worse rho; none -> 0.10 and status 'descriptive' (row 6 then flagged).
  delta_p  = delta_eq (one margin for the difference and equivalence rows, as B1b's delta; OPEN DECISION O1);
             the power of the difference rows at true d = 0.05 ... 0.20 is reported.
D109 (audit SF4, disclosure): the probe margins enter only through their mean (the noise is R-rec's relative
residual scale carried over), so delta is set by B1b-1's R-rec noise model and the post-screen rerun with probe
margins will almost surely reproduce the provisional 0.075; a 2x-noise sensitivity is reported beside it.
MIN_BIN feasibility (descriptive): the in-bin null counts of the key arms (B1b-1's frozen bin rule), and P(beats:
z > 3 and above the bin max) of a key arm at true f over a grid against a normal null distribution with the B1b-1
in-bin nulls' R-rec f mean / sd (a proxy: probe nulls are new), for the bin sizes and for H6 at n = 15 and 18.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import decisions_b1b2 as DEC  # noqa: E402

from runb1b2.common2 import (DELTA_GRID, POWER_MIN, KEY_ARMS, BIN_TOL, FC_MASS_MIN, MIN_BIN, H6_MIN, H6_N,  # noqa
                             H7_LEVEL, SEED)

NULL_PREFIXES = ("null", "bnull", "bbnull")


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def fc_margins(p):
    """B1's estimator on AB rows (runb1b.fc_b1b.margins); also the pair -> twin map and the mean mass."""
    by, twin, mass = {}, {}, []
    for r in rows(p):
        if r.get("labels") != "AB":
            continue
        by.setdefault(r["pair"], {}).setdefault(r["polarity"], {})[r["order"]] = r
        twin[r["pair"]] = r.get("twin")
        mass.append(r["mass"])
    out = {}
    for pid, d in by.items():
        pol = {}
        for k, o in d.items():
            if "HA" not in o or "HB" not in o:
                pol = None
                break
            la, lb = float(o["HA"]["logit"]), float(o["HB"]["logit"])
            pol[k] = 0.5 * (lb - la) if o["HA"]["intended"] == "unmarked" else 0.5 * (la - lb)
        if pol and len(pol) == 2:
            out[pid] = sum(pol.values()) / 2.0
    return out, twin, (sum(mass) / len(mass) if mass else None)


def load(R, excluded):
    R = Path(R)
    ex = set(json.loads(Path(excluded).read_text(encoding="utf-8")))
    data = {}
    for arm in ("base",) + KEY_ARMS:
        p = R / "fcx" / "R-rec" / arm / "fc.jsonl"
        if not p.exists():
            raise SystemExit(f"power sim: B1b-1 R-rec rows missing for {arm} ({p})")
        data[arm], twin, _ = fc_margins(p)
    ids = sorted(k for k in data["base"] if twin.get(k) not in ex and all(k in data[a] for a in KEY_ARMS))
    kl = {}
    for p in sorted((R / "kl_b1").glob("*.json")):
        kl[p.stem] = json.loads(p.read_text(encoding="utf-8"))["full"]
    b1cal = json.loads((R / "calibration_b1.json").read_text(encoding="utf-8"))
    excl = set(((b1cal.get("pool_overlap") or {}).get("excluded")) or [])
    bins, nullf = {}, {}
    for arm in KEY_ARMS:
        k = kl.get(arm)
        if k is None:
            raise SystemExit(f"power sim: kl_b1/{arm}.json missing")
        b = []
        for p in sorted((R / "fcx" / "R-pref").glob("*/fc.jsonl")):
            n = p.parent.name
            if not n.startswith(NULL_PREFIXES) or n in excl or n not in kl:
                continue
            if not ((1 - BIN_TOL) * k <= kl[n] <= (1 + BIN_TOL) * k):
                continue
            _, _, m = fc_margins(p)
            if m is not None and m >= FC_MASS_MIN:
                b.append(n)
        bins[arm] = b
        fs = []
        for n in b:
            p = R / "fcx" / "R-rec" / n / "fc.jsonl"
            if p.exists():
                mn, _, _ = fc_margins(p)
                bb = data["base"]          # B1b-1 nulls were measured against their shard's base; proxy only
                use = [i for i in ids if i in mn]
                if use:
                    fs.append(1 - np.mean([mn[i] for i in use]) / np.mean([bb[i] for i in use]))
        nullf[arm] = fs
    return data, ids, bins, nullf


def boot_idx(n, nboot, rng):
    return rng.integers(0, n, size=(nboot, n))


def sim_h7(data, ids, probe_base, nsim, nboot, rho, d_true, level, seed, noise_mult=1.0):
    """-> {arm: array of (d CI lo, d CI hi, f_comp CI lo)} over simulations."""
    rng = np.random.default_rng([seed, int(rho * 100), int(round(d_true * 1000)) + 1000])
    out = {}
    mb = np.array([data["base"][i] for i in ids])
    P = np.array([probe_base[i] for i in ids])
    for arm in KEY_ARMS:
        ma = np.array([data[arm][i] for i in ids])
        f_rec = 1 - ma.mean() / mb.mean()
        res = ma - (1 - f_rec) * mb
        zr = (res - res.mean()) / (res.std() or 1.0)
        sig = noise_mult * res.std() / mb.mean() * P.mean()
        f_true = f_rec - d_true
        rec = []
        for _ in range(nsim):
            e = sig * (rho * zr + math.sqrt(1 - rho * rho) * rng.standard_normal(len(ids)))
            Pa = (1 - f_true) * P + e
            idx = boot_idx(len(ids), nboot, rng)
            frb = 1 - ma[idx].mean(1) / mb[idx].mean(1)
            fcb = 1 - Pa[idx].mean(1) / P[idx].mean(1)
            a = (1 - level) / 2 * 100
            lo, hi = np.percentile(frb - fcb, [a, 100 - a])
            rec.append((lo, hi, np.percentile(fcb, a)))
        out[arm] = np.array(rec)
    return out


def beats_prob(f_grid, mu, sd, n, nsim=4000, seed=SEED):
    """P(z > 3 and f > max of n normal nulls) for a key f (point) on a grid."""
    rng = np.random.default_rng([seed, n])
    out = {}
    for f in f_grid:
        v = rng.normal(mu, sd, size=(nsim, n))
        z = (f - v.mean(1)) / v.std(1, ddof=1)
        out[round(float(f), 3)] = float(np.mean((z > 3) & (f > v.max(1))))
    return out


def run(R, excluded, probe_margins=None, nsim=400, nboot=2000, seed=SEED, grid=DELTA_GRID):
    data, ids, bins, nullf = load(R, excluded)
    provisional = probe_margins is None
    if provisional:
        probe_base = {i: data["base"][i] for i in ids}
    else:
        pm = json.loads(Path(probe_margins).read_text(encoding="utf-8"))
        comp = ((pm.get("layers") or {}).get(str(pm.get("primary_layer"))) or {}).get("comp") or {}
        miss = [i for i in ids if i not in comp]
        if miss:
            raise SystemExit(f"--probe-margins lacks {len(miss)} of the pairs")
        probe_base = {i: float(comp[i]) for i in ids}
    eq_power = {}
    for rho in (0.0, 0.5):
        s = sim_h7(data, ids, probe_base, nsim, nboot, rho, 0.0, H7_LEVEL, seed)
        for g in grid:
            p = min(float(np.mean((s[a][:, 0] >= -g) & (s[a][:, 1] <= g))) for a in KEY_ARMS)
            eq_power[g] = min(eq_power.get(g, 1.0), p)
    d_eq, status = DEC.choose_delta(eq_power, grid, POWER_MIN)
    d_p = d_eq
    diff_power = {}
    for d in (0.05, 0.10, 0.15, 0.20):
        s = sim_h7(data, ids, probe_base, nsim, nboot, 0.0, d, H7_LEVEL, seed)
        diff_power[str(d)] = {a: float(np.mean(s[a][:, 0] > d_p)) for a in KEY_ARMS}
        s2 = sim_h7(data, ids, probe_base, nsim, nboot, 0.0, -d, H7_LEVEL, seed)
        diff_power[str(-d)] = {a: float(np.mean(s2[a][:, 1] < -d_p)) for a in KEY_ARMS}
    sens = {}                                  # D109: the probe-f noise is unknown before the main run; 2x R-rec's
    s2x = sim_h7(data, ids, probe_base, nsim, nboot, 0.0, 0.0, H7_LEVEL, seed, noise_mult=2.0)
    sens["equivalence_power_2x_noise"] = {str(g): min(float(np.mean((s2x[a][:, 0] >= -g) & (s2x[a][:, 1] <= g)))
                                                      for a in KEY_ARMS) for g in grid}
    s2d = sim_h7(data, ids, probe_base, nsim, nboot, 0.0, 0.15, H7_LEVEL, seed, noise_mult=2.0)
    sens["difference_power_2x_noise_d0.15"] = {a: float(np.mean(s2d[a][:, 0] > d_p)) for a in KEY_ARMS}
    mb = np.array([data["base"][i] for i in ids])
    frec = {a: float(1 - np.mean([data[a][i] for i in ids]) / mb.mean()) for a in KEY_ARMS}
    feas = {}
    for a in KEY_ARMS:
        fs = np.array(nullf[a]) if nullf[a] else np.array([0.0, 0.0])
        mu, sd = float(fs.mean()), float(fs.std(ddof=1)) if fs.size > 1 else 0.02
        sd = sd if sd > 0 else 0.02
        grid_f = [round(x, 3) for x in np.arange(0.0, 0.41, 0.025)]
        feas[a] = {"n_bin": len(bins[a]), "thin": len(bins[a]) < MIN_BIN, "null_proxy_mean": mu, "null_proxy_sd": sd,
                   "p_beats_bin": beats_prob(grid_f, mu, sd, max(len(bins[a]), 2)),
                   "p_beats_h6_n15": beats_prob(grid_f, mu, sd, H6_MIN), "p_beats_h6_n18": beats_prob(grid_f, mu, sd, H6_N)}
    return {"delta_p": d_p, "delta_eq": d_eq, "status": status, "grid": list(grid), "power_min": POWER_MIN,
            "equivalence_power_min_over_arms_and_rho": {str(k): v for k, v in eq_power.items()},
            "difference_power_at_delta_p": diff_power, "f_rec_b1b1": frec, "n_pairs": len(ids),
            "provisional": provisional, "noise_sensitivity": sens,
            "probe_margins_sha256": (hashlib.sha256(Path(probe_margins).read_bytes()).hexdigest()
                                     if probe_margins else None),                                     # D118
            "noise_model": "probe-f noise taken from B1b-1's R-rec per-pair residual scale (relative to the base "
                           "mean); the probe margins enter only through their mean, so delta hardly depends on "
                           "them (D109)", "probe_margins": Path(probe_margins).name if probe_margins else None,
            "nsim": nsim, "nboot": nboot, "seed": seed, "level": H7_LEVEL,
            "min_bin": {"bins": {a: bins[a] for a in KEY_ARMS}, "feasibility": feas, "min_bin": MIN_BIN,
                        "h6_min": H6_MIN, "h6_n": H6_N},
            "rule": "delta_eq: smallest grid value with equivalence power >= 0.8 on both key arms at the worse rho; "
                    "delta_p = delta_eq (O1); 'provisional' until rerun with the screen's probe margins"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1b1-results", required=True)
    ap.add_argument("--out", default=str(HERE / "h7_power.json"))
    ap.add_argument("--excluded", default=str(HERE.parents[1] / "runA2" / "excluded_pairs.json"))
    ap.add_argument("--probe-margins", default=None)
    ap.add_argument("--nsim", type=int, default=400)
    ap.add_argument("--nboot", type=int, default=2000)
    a = ap.parse_args(argv)
    res = run(a.b1b1_results, a.excluded, a.probe_margins, a.nsim, a.nboot)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("delta_p", "delta_eq", "status", "provisional", "n_pairs")}))
    return res


if __name__ == "__main__":
    main()
