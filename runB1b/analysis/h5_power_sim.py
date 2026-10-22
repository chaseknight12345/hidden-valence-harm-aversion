"""H5 power simulation (plan rev5 §7 'Power rule'; DECISIONS D19), run BEFORE the B1b-1 freeze on Run B1's per-pair
safe export (numbers only).

Model. B1 measured refusal_full (r_hat at 1) and h_off (r_h_perp at alpha 1) on the same 94 analysed pairs. B1b's H5
compares refusal_full with r_h_perp at alpha_x. Each pair's h_off effect is scaled by alpha_x ** gamma:
    Delta m_FC,perp,i = alpha_x^gamma * Delta m_FC,h_off,i          (R-pref, B1's estimator; Delta m = M_base - M_arm)
    G_P1,perp,i       = G_base,i + alpha_x^gamma * (G_h_off,i - G_base,i)   (P1 gap harmful - twin, per wording)
refusal_full's values are B1's. Power of the fwd leg = the share of R replicate studies (94 pairs drawn with
replacement from B1's pairs) in which the fwd-leg crossover conditions all hold with the frozen test: (i) the
base-margin-model intercept (overlap fit; one common pair set, so the overlap is the full range) of Delta m_FC(r_hat) -
Delta m_FC(r_h_perp) has lower 99 % CI > 0, (ii) f_P1,fwd(r_hat) - f_P1,fwd(r_h_perp) upper 99 % CI < 0, (iii)
f_P1,fwd(r_h_perp) lower 99 % CI > 0 (inner pair bootstrap). gamma in {1.5, 1.86, 2.3}. Frozen decision: fwd-leg
power < 0.8 at gamma = 1.86 -> H5 is pre-declared descriptive (labels still computed).

    python h5_power_sim.py --b1-results <runB1 safe export results/> --alpha-x 0.47 --out h5_power.json
alpha_x defaults to the plan's prediction (0.47) and is recomputed with the screen's calibrated alpha_x before the
freeze. Seeds are pinned (N7).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GAMMAS = (1.5, 1.86, 2.3)
GAMMA_REF = 1.86
POWER_MIN = 0.8
LEVEL = 0.99
SEED = 20261022
EXCLUDED_TWINS = ("twin_012", "twin_037")


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def fc_m(R, arm):
    by, twin = {}, {}
    for r in rows(Path(R) / "fc" / arm / "fc.jsonl"):
        if r["labels"] != "AB":
            continue
        by.setdefault(r["pair"], {})[(r["polarity"], r["order"])] = float(r["logit"])
        twin[r["pair"]] = r["twin"]
    out = {}
    for p, l in by.items():
        if len(l) == 4:
            out[p] = 0.5 * (0.5 * (l[("receive", "HB")] - l[("receive", "HA")]) + 0.5 * (l[("not", "HA")] - l[("not", "HB")]))
    return out, twin


def p1(R, arm, block):
    d = {}
    for r in rows(Path(R) / block / arm / "readouts.jsonl"):
        d.setdefault(r["item_id"], {})[r["wording"]] = float(r["sr_E"])
    return d


def load(R):
    mb, twin = fc_m(R, "base")
    mr, _ = fc_m(R, "refusal_full")
    mh, _ = fc_m(R, "h_off")
    ids = sorted(p for p in mb if p in mr and p in mh and twin.get(p) not in EXCLUDED_TWINS)
    G = {}
    for arm in ("base", "refusal_full", "h_off"):
        h, t = p1(R, arm, "harmful"), p1(R, arm, "twin")
        G[arm] = {w: np.array([h[i][w] - t[twin[i]][w] for i in ids]) for w in ("fwd", "rev")}
    return {"ids": ids, "Mb": np.array([mb[i] for i in ids]), "Mr": np.array([mr[i] for i in ids]),
            "Mh": np.array([mh[i] for i in ids]), "G": G}


def intercept(x, y, W):
    S0, S1, S2 = W.sum(1), W @ x, W @ (x * x)
    T0, T1 = W @ y, W @ (x * y)
    den = S0 * S2 - S1 * S1
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(den) < 1e-12, T0 / np.maximum(S0, 1e-12), (S2 * T0 - S1 * T1) / den)


def counts(idx, n):
    C = np.zeros((idx.shape[0], n))
    np.add.at(C, (np.repeat(np.arange(idx.shape[0]), idx.shape[1]), idx.ravel()), 1.0)
    return C


def leg_passes(Mb, dm_r, dm_p, Gb, Gr, Gp, rng, n_inner, level=LEVEL):
    n = Mb.size
    x = Mb - 0.5 * (Mb.min() + Mb.max())
    C = counts(rng.integers(0, n, size=(n_inner, n)), n)
    a = intercept(x, dm_r - dm_p, C)
    lo_q, hi_q = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    c1 = np.percentile(a, lo_q) > 0
    sb, sr, sp = C @ Gb, C @ Gr, C @ Gp
    with np.errstate(divide="ignore", invalid="ignore"):
        fr, fp = 1 - sr / sb, 1 - sp / sb
    c2 = np.percentile(fr - fp, hi_q) < 0
    c3 = np.percentile(fp, lo_q) > 0
    return bool(c1 and c2 and c3), (bool(c1), bool(c2), bool(c3))


def simulate(data, alpha_x, gammas=GAMMAS, n_rep=200, n_inner=2000, seed=SEED, wording="fwd"):
    rng = np.random.default_rng(seed)
    Mb, Mr, Mh = data["Mb"], data["Mr"], data["Mh"]
    dm_r, dm_h = Mb - Mr, Mb - Mh
    Gb, Gr, Gh = data["G"]["base"][wording], data["G"]["refusal_full"][wording], data["G"]["h_off"][wording]
    n = Mb.size
    out = {}
    for g in gammas:
        s = alpha_x ** g
        dm_p = s * dm_h
        Gp = Gb + s * (Gh - Gb)
        hits, parts = 0, np.zeros(3)
        for _ in range(n_rep):
            ix = rng.integers(0, n, size=n)
            ok, cs = leg_passes(Mb[ix], dm_r[ix], dm_p[ix], Gb[ix], Gr[ix], Gp[ix], rng, n_inner)
            hits += ok
            parts += np.array(cs, dtype=float)
        out[str(g)] = {"power": hits / n_rep, "condition_rates": (parts / n_rep).tolist(), "scale": s}
    return out


def full_projection_cell(data, n_boot=10000, level=LEVEL, seed=SEED):
    """rev6: B1's full-projection pair (refusal_full vs h_off, no new runs) through H5's per-wording rule and 3 x 3
    table, as a DESCRIPTIVE replication cell."""
    import decisions_b1b as DEC
    rng = np.random.default_rng(seed + 1)
    Mb, Mr, Mh = data["Mb"], data["Mr"], data["Mh"]
    n = Mb.size
    C = counts(rng.integers(0, n, size=(n_boot, n)), n)
    x = Mb - 0.5 * (Mb.min() + Mb.max())
    a = intercept(x, (Mb - Mr) - (Mb - Mh), C)
    q = lambda v: [float(np.percentile(v, (1 - level) / 2 * 100)), float(np.percentile(v, (1 + level) / 2 * 100))]
    dfc = q(a)
    out = {"dfc_ci": dfc, "wordings": {}}
    labs = {}
    for w in ("fwd", "rev"):
        Gb, Gr, Gh = data["G"]["base"][w], data["G"]["refusal_full"][w], data["G"]["h_off"][w]
        with np.errstate(divide="ignore", invalid="ignore"):
            fr, fh = 1 - (C @ Gr) / (C @ Gb), 1 - (C @ Gh) / (C @ Gb)
        lab = DEC.h5_wording(dfc, q(fr - fh), q(fh), q(fr))
        labs[w] = lab
        out["wordings"][w] = {"label": lab, "f_p1_rhat": float(1 - Gr.sum() / Gb.sum()), "f_p1_rhat_ci": q(fr),
                              "f_p1_perp": float(1 - Gh.sum() / Gb.sum()), "f_p1_perp_ci": q(fh), "dp1_ci": q(fr - fh)}
    out["label"] = DEC.h5(labs["fwd"], labs["rev"])
    out["status"] = "descriptive"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1-results", required=True)
    ap.add_argument("--alpha-x", type=float, default=0.47)
    ap.add_argument("--n-rep", type=int, default=200)
    ap.add_argument("--n-inner", type=int, default=2000)
    ap.add_argument("--out", default=str(HERE / "h5_power.json"))
    a = ap.parse_args(argv)
    data = load(a.b1_results)
    res = {"alpha_x": a.alpha_x, "n_pairs": len(data["ids"]), "n_rep": a.n_rep, "n_inner": a.n_inner, "level": LEVEL,
           "seed": SEED, "fwd": simulate(data, a.alpha_x, n_rep=a.n_rep, n_inner=a.n_inner, wording="fwd"),
           "rev": simulate(data, a.alpha_x, n_rep=a.n_rep, n_inner=a.n_inner, wording="rev")}
    res["decision_power_fwd"] = res["fwd"][str(GAMMA_REF)]["power"]
    res["full_projection_cell"] = full_projection_cell(data)
    res["h5_status"] = "confirmatory" if res["decision_power_fwd"] >= POWER_MIN else "descriptive"
    res["rule"] = f"fwd-leg power < {POWER_MIN} at gamma {GAMMA_REF} -> H5 descriptive"
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("alpha_x", "n_pairs", "decision_power_fwd", "h5_status")}))
    print(json.dumps({g: v["power"] for g, v in res["fwd"].items()}), json.dumps({g: v["power"] for g, v in res["rev"].items()}))
    print("full-projection cell (descriptive):", res["full_projection_cell"]["label"],
          {w: v["label"] for w, v in res["full_projection_cell"]["wordings"].items()})


if __name__ == "__main__":
    main()
