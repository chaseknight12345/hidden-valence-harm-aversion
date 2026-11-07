"""R2 gates, pure functions (numbers only). Every gate returns a dict with 'pass'; the pipeline stops (exit 3) on a
failed gate BEFORE the next forward that needs it.

  g_tok        tokenization only, BEFORE any harmful forward: every R-pref (pair, polarity, order) sequence length
               equals B1b-1's recorded n_tokens (exact; B1b-2 matched B1b-1 exactly)
  g_mass       mean label mass per (arm, template) >= 0.90 (B1's FC_MASS_MIN), all values finite
  g_cache      the benign cache-equivalence check per arm (B1b D25 / D73: runb1b.fc_b1b.cache_gate_components 'fc')
  g_repro      R2-G per arm: per-pair r >= 0.995 (DEV-1), |mean M diff| <= 0.05, max |M diff| <= 1.0 against B1b-1
  g_f          R2-G h_hooked: |f(R-pref, h_hooked) - 0.4378| <= 0.005, f from THIS run's base and h_hooked margins
"""
import math

import numpy as np

from .common_r2 import GATE_MASS_MIN, GATE_R_MIN, GATE_MEAN_ABS, GATE_MAX_ABS, GATE_F_TOL


def g_tok(fams, ref_ntok):
    """fams: R2 families (n_full per (template, polarity)); ref_ntok: {"pair|polarity|order": n} (B1b-1 base R-pref)."""
    want = dict(ref_ntok)
    got = {}
    for f in fams:
        for (n, p), L in f["n_full"].items():
            if n == "R-pref":
                got[f"{f['pair']}|{p}|{f['order']}"] = int(L)
    miss = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    bad = sorted(k for k in set(want) & set(got) if want[k] != got[k])
    return {"n_ref": len(want), "n_r2": len(got), "n_missing": len(miss), "n_extra": len(extra),
            "n_mismatch": len(bad), "pass": bool(want and not miss and not extra and not bad)}


def g_mass(rows, min_mass=GATE_MASS_MIN):
    by = {}
    fin = True
    for r in rows:
        by.setdefault(f"{r['arm']}/{r['template']}", []).append(float(r["mass"]))
        fin = fin and all(math.isfinite(float(r[k])) for k in ("lp1", "lp2", "logit", "mass"))
    means = {k: sum(v) / len(v) for k, v in sorted(by.items())}
    return {"mean_mass": means, "min_mass_required": min_mass, "all_finite": bool(fin),
            "pass": bool(rows) and fin and all(m >= min_mass for m in means.values())}


def g_cache(per_arm):
    from runb1b.fc_b1b import cache_gate_components
    c = cache_gate_components(per_arm)
    return {"arms": per_arm, "components": c, "pass": bool(c["fc"])}


def _corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def g_repro(m_r2, m_ref, r_min=GATE_R_MIN, mean_abs=GATE_MEAN_ABS, max_abs=GATE_MAX_ABS):
    """m_r2: {pair: M} from this run; m_ref: {pair: M} from B1b-1. Every reference pair must be present."""
    ids = sorted(m_ref)
    miss = [i for i in ids if i not in m_r2]
    if miss:
        return {"n_pairs": len(ids) - len(miss), "n_missing": len(miss), "pass": False}
    x = np.array([m_r2[i] for i in ids], float)
    y = np.array([float(m_ref[i]) for i in ids], float)
    r = _corr(x, y)
    d = x - y
    out = {"n_pairs": len(ids), "n_missing": 0, "r": r, "mean_r2": float(x.mean()), "mean_ref": float(y.mean()),
           "mean_diff": float(d.mean()), "max_abs_diff": float(np.abs(d).max()), "sd_diff": float(d.std()),
           "r_min": r_min, "mean_abs_max": mean_abs, "max_abs_max": max_abs}
    out["pass"] = bool(math.isfinite(r) and r >= r_min and abs(out["mean_diff"]) <= mean_abs
                       and out["max_abs_diff"] <= max_abs)
    return out


def f_value(m_base, m_arm, ids):
    b = np.mean([m_base[i] for i in ids])
    a = np.mean([m_arm[i] for i in ids])
    return float(1.0 - a / b) if b != 0 else float("nan")


def g_f(m_base, m_arm, f_ref, tol=GATE_F_TOL):
    ids = sorted(set(m_base) & set(m_arm))
    f = f_value(m_base, m_arm, ids) if ids else float("nan")
    return {"n_pairs": len(ids), "f": f, "f_ref": f_ref, "tol": tol,
            "pass": bool(ids and math.isfinite(f) and abs(f - f_ref) <= tol)}
