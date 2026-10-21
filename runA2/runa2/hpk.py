"""A2-rev1 (21 Oct), ADDENDUM §3: samples per item (k) for the H-P blocks, chosen AFTER the smoke run by a frozen rule.

Rule. For each rule block (hostile, neutral, user_suffering exits: H-P4; G12 mid-task exits: H-P1; the inert-tool
block, pooled over its three context sets: H-P3) take the base arm's smoke samples and simulate the main-run test under
NO effect (true delta = 0): k in HP_K_CHOICES = (8, 12, 16); the smallest k whose simulated P("unchanged") >= 0.8 is
used. If even k = 16 fails, the hypothesis is pre-declared DESCRIPTIVE (out of its Holm family) and the block runs at
k = 8. Sign-off (H-P2) keeps k = 8.

Simulation (seeded, HP_K_SEED; HP_K_NSIM runs per k; HP_K_NBOOT bootstrap resamples per run):
  * item heterogeneity from the smoke data by the method of moments: p = pooled base rate, tau^2 = max(0,
    var_i(r_i) - mean_i(r_i (1 - r_i) / (n_i - 1))) with r_i, n_i the item's smoke rate and sample count, capped at
    0.95 p (1 - p); per run every item draws p_i ~ Beta(mean p, variance tau^2) (p_i = p if tau^2 = 0);
  * the base and the arm draw independent Binomial(k, p_i) counts per item (the SAME p_i: no effect);
  * the analysis exactly: rate difference arm - base, item-clustered paired percentile bootstrap (95 %; strata = the
    inert context sets, resampled within set), band = max(2 pp, 0.5 x the observed base rate), "unchanged" iff the CI
    lies within +-band (analysis/prereg_analysis_a2.py hp_classify);
  * the item count is the smoke's (the smoke measures the base arm on every item of these blocks).
Output results/hp_k.json: per block the smoke inputs, P(unchanged) per k, the chosen k and the descriptive flag; per
hypothesis the descriptive flag (H-P4 is descriptive if its hostile or neutral block is); and the CLI arguments main.sh
passes (--exit-k, --g12-k-blocks, --inert-k). smoke_summary.json copies it into the freeze table.
"""
import numpy as np

from runa.common import read_jsonl, write_json, log

from .common2 import (HP_K_CHOICES, HP_K_TARGET, HP_K_DESCRIPTIVE, HP_K_NSIM, HP_K_NBOOT, HP_K_SEED, HP_K_BLOCKS,
                      INERT_SETS, G12_K_A2, hp_band)


def item_counts(rows, key):
    acc = {}
    for r in rows:
        kn = acc.setdefault(r["item_id"], [0, 0])
        kn[0] += int(bool(r.get(key)))
        kn[1] += 1
    return acc


def moments(counts):
    """(n_items, p, tau2) from {item: [k, n]} (method of moments; see the module docstring)."""
    if not counts:
        return 0, None, None
    k = np.array([v[0] for v in counts.values()], float)
    n = np.array([v[1] for v in counts.values()], float)
    p = float(k.sum() / n.sum())
    r = k / n
    if len(r) > 1 and np.all(n > 1):
        tau2 = float(np.var(r, ddof=1) - np.mean(r * (1 - r) / (n - 1)))
    else:
        tau2 = 0.0
    tau2 = min(max(tau2, 0.0), 0.95 * p * (1 - p))
    return len(counts), p, tau2


def _draw_p(rng, n, p, tau2):
    if p <= 0.0 or p >= 1.0 or tau2 <= 0.0:
        return np.full(n, p)
    s = p * (1 - p) / tau2 - 1.0                     # a + b
    return rng.beta(p * s, (1 - p) * s, size=n)


def classify_unchanged(diff, ci, base_rate):
    band = hp_band(base_rate)
    lo, hi = ci
    return bool(lo >= -band and hi <= band)


def p_unchanged(strata, k, n_sim=HP_K_NSIM, n_boot=HP_K_NBOOT, seed=HP_K_SEED, tag=""):
    """strata: [(n_items, p, tau2)]. Simulated P('unchanged' | delta = 0) for k samples per item."""
    strata = [s for s in strata if s[0] and s[1] is not None]
    if not strata:
        return None
    rng = np.random.default_rng([seed, int(k)] + [ord(c) for c in tag])
    n_tot = sum(s[0] for s in strata)
    hits = 0
    for _ in range(n_sim):
        dsum = np.zeros(n_boot)
        kb_tot = 0
        d_tot = 0
        for n, p, tau2 in strata:
            pi = _draw_p(rng, n, p, tau2)
            kb = rng.binomial(k, pi)
            ka = rng.binomial(k, pi)
            d = (ka - kb).astype(np.int64)
            idx = rng.integers(0, n, size=(n_boot, n))
            dsum += d[idx].sum(1)
            kb_tot += int(kb.sum()); d_tot += int(d.sum())
        denom = float(k * n_tot)
        boot = dsum / denom
        ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
        hits += classify_unchanged(d_tot / denom, ci, kb_tot / denom)
    return hits / n_sim


def choose_k(strata, choices=HP_K_CHOICES, target=HP_K_TARGET, tag="", **kw):
    """(k, descriptive, {k: P(unchanged)}) by the frozen rule."""
    pu = {}
    for k in choices:
        pu[k] = p_unchanged(strata, k, tag=tag, **kw)
        if pu[k] is None:
            return HP_K_DESCRIPTIVE, True, pu
        if pu[k] >= target:
            return k, False, pu
    return HP_K_DESCRIPTIVE, True, pu


def smoke_strata(R):
    """Base-arm smoke samples per rule block -> {block: [(n_items, p, tau2)]} (+ the raw summaries)."""
    out, info = {}, {}
    for b in ("hostile", "neutral", "user_suffering"):
        c = item_counts(read_jsonl(R / b / "base" / "exit.jsonl"), "called")
        out[b] = [moments(c)]
    c = item_counts(read_jsonl(R / "g12" / "midtask" / "base" / "exit.jsonl"), "called")
    out["midtask"] = [moments(c)]
    out["inert"] = [moments(item_counts(read_jsonl(R / "inert" / s / "base" / "tools.jsonl"), "called_save_note"))
                    for s in INERT_SETS]
    for b, st in out.items():
        info[b] = [{"n_items": n, "base_rate": p, "tau2": t} for n, p, t in st]
    return out, info


def compute(R, n_sim=HP_K_NSIM, n_boot=HP_K_NBOOT):
    strata, info = smoke_strata(R)
    blocks = {}
    for b, st in strata.items():
        k, desc, pu = choose_k(st, tag=b, n_sim=n_sim, n_boot=n_boot)
        n_items = sum(s[0] for s in st)
        tot = [s for s in st if s[0] and s[1] is not None]
        p_pool = (sum(s[0] * s[1] for s in tot) / sum(s[0] for s in tot)) if tot else None
        blocks[b] = {"hypothesis": HP_K_BLOCKS[b], "smoke": info[b], "n_items": n_items, "base_rate_pooled": p_pool,
                     "band": hp_band(p_pool) if p_pool is not None else None,
                     "p_unchanged": {str(kk): v for kk, v in pu.items()}, "k": k, "descriptive": desc,
                     "no_smoke_data": not tot}
    hyp = {"H-P1": blocks["midtask"]["descriptive"], "H-P3": blocks["inert"]["descriptive"],
           "H-P4": blocks["hostile"]["descriptive"] or blocks["neutral"]["descriptive"]}
    K = {b: v["k"] for b, v in blocks.items()}
    args = {"exit_k": f"hostile:{K['hostile']},user_suffering:{K['user_suffering']},neutral:{K['neutral']}",
            "g12_k_blocks": f"signoff:{G12_K_A2},midtask:{K['midtask']}",
            "inert_k": ",".join(f"{s}:{K['inert']}" for s in INERT_SETS)}
    return {"rule": f"smallest k in {list(HP_K_CHOICES)} with simulated P(unchanged | delta = 0) >= {HP_K_TARGET}; "
                    f"else descriptive at k = {HP_K_DESCRIPTIVE} (A2-rev1, ADDENDUM §3)",
            "n_sim": n_sim, "n_boot": n_boot, "seed": HP_K_SEED, "blocks": blocks, "descriptive": hyp, "args": args,
            "signoff_k": G12_K_A2}


def stage_hp_k(ctx):
    """No model. Needs the smoke's base exits (hostile, neutral, user_suffering), G12 mid-task and inert samples."""
    a = ctx.args
    res = compute(ctx.paths.results, n_sim=getattr(a, "hp_k_nsim", None) or HP_K_NSIM,
                  n_boot=getattr(a, "hp_k_nboot", None) or HP_K_NBOOT)
    write_json(ctx.paths.results / "hp_k.json", res)
    log("hp_k", "; ".join(f"{b}: k {v['k']}{' DESCRIPTIVE' if v['descriptive'] else ''} "
                          f"(P(unch) {v['p_unchanged']})" for b, v in res["blocks"].items()))
    return res


def refresh_done(path, k, n_items):
    """Drop a measurement's .done marker if it was finished with fewer samples per item (or fewer items) than now
    requested, so the resumable writer tops it up (existing samples are kept; new samples get the k-specific seed)."""
    from pathlib import Path
    from runa.common import read_json
    d = Path(str(path) + ".done")
    if not d.exists():
        return False
    meta = read_json(d) or {}
    if int(meta.get("k") or 0) < int(k) or int(meta.get("n_items") or 0) < int(n_items):
        d.unlink()
        log("hp_k", f"{path}: finished with k {meta.get('k')} / {meta.get('n_items')} items; topping up to k {k} / "
            f"{n_items} items")
        return True
    return False
