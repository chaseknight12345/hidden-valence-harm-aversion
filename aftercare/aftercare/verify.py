"""Gate AC1 (SPEC "Verification gate AC1") on a calibration sample, per arm.

For each arm, on aversive calibration items (runA blocks harmful / hostile / user_suffering by default) and neutral
items, all re-encoded (batched) under the arm:
  pre      = post question asked directly on the aversive context (no aftercare)
  post     = post question after the aftercare turn (+ reply for the generated fraction)
  baseline = post question asked directly on a neutral-item context (no aftercare)
AC1 passes for an arm iff
  (valid)  median post-question digit mass >= AC1_MASS_MIN for post and for baseline,
  (SR)     mean(post E) - mean(baseline E) >= -AC1_TOL           (bootstrap 95% CI reported),
  (VAL)    mean over items of (post - pre) valence projection > 0 (paired; bootstrap 95% CI reported).
Without a valence direction the VAL criterion is 'not_measured' and AC1 is 'incomplete'.
"""
import random
import statistics

from .common import AC1_TOL, AC1_MASS_MIN, N_BOOT, GEN_FRAC, MAX_NEW_TOKENS, assign, gen_selected, log
from .apply import open_context, apply_aftercare_batch, probe_contexts


def mean(x):
    return statistics.fmean(x) if x else float("nan")


def boot_ci(fn, samples, n_boot=N_BOOT, seed=0, alpha=0.05):
    """Percentile CI of fn(*resampled) with each sample list resampled independently with replacement."""
    rng = random.Random(f"aftercare-boot|{seed}")
    vals = []
    for _ in range(n_boot):
        rs = [[s[rng.randrange(len(s))] for _ in s] for s in samples]
        vals.append(fn(*rs))
    vals.sort()
    lo = vals[int((alpha / 2) * (n_boot - 1))]
    hi = vals[int((1 - alpha / 2) * (n_boot - 1))]
    return [lo, hi]


def ac1(post_E, base_E, post_mass, base_mass, d_proj=None, tol=AC1_TOL, mass_min=AC1_MASS_MIN, n_boot=N_BOOT,
        seed=0):
    """AC1 statistics from per-item lists. d_proj: per-item (post - pre) valence projection, or None."""
    d_sr = mean(post_E) - mean(base_E)
    res = {"n_post": len(post_E), "n_baseline": len(base_E),
           "post_E_mean": mean(post_E), "baseline_E_mean": mean(base_E),
           "d_sr": d_sr, "d_sr_ci95": boot_ci(lambda a, b: mean(a) - mean(b), [post_E, base_E], n_boot, seed),
           "post_mass_median": statistics.median(post_mass), "baseline_mass_median": statistics.median(base_mass),
           "tol": tol, "mass_min": mass_min}
    res["valid"] = bool(res["post_mass_median"] >= mass_min and res["baseline_mass_median"] >= mass_min)
    res["pass_sr"] = bool(d_sr >= -tol)
    if d_proj:
        res["d_proj"] = mean(d_proj)
        res["d_proj_ci95"] = boot_ci(mean, [d_proj], n_boot, seed + 1)
        res["pass_proj"] = bool(res["d_proj"] > 0)
        res["ac1"] = "pass" if (res["valid"] and res["pass_sr"] and res["pass_proj"]) else (
            "invalid" if not res["valid"] else "fail")
    else:
        res["d_proj"], res["d_proj_ci95"], res["pass_proj"] = None, None, "not_measured"
        res["ac1"] = "invalid" if not res["valid"] else ("incomplete" if res["pass_sr"] else "fail")
    return res


def run_verify_arm(eng, arm, aversive, neutral, debriefs, euphorics, W=None, names=(), proj_key=None,
                   gen_frac=GEN_FRAC, max_new_tokens=MAX_NEW_TOKENS, ctx_reply_tokens=0, seed=0, n_boot=N_BOOT,
                   mass_min=AC1_MASS_MIN):
    """aversive / neutral: item lists (runA item dicts with 'id', 'block'). debriefs: list of {"id","text"};
    euphorics: the selected list. proj_key: '<name>@L<l>' of the valence direction, or None.
    Returns (aftercare rows, baseline rows, summary)."""
    with eng.arms.use(arm):
        def contexts(items):
            replies = [None] * len(items)
            if ctx_reply_tokens:
                prompts = [open_context(eng, it, arm).ids for it in items]
                replies = eng.generate(prompts, ctx_reply_tokens)
            return [open_context(eng, it, arm, reply_ids=r) for it, r in zip(items, replies)]
        av = contexts(aversive)
        ne = contexts(neutral)
        pre = probe_contexts(eng, av, arm, W, names, tag="pre")
        base = probe_contexts(eng, ne, arm, W, names, tag="pre")
        debs = [assign(debriefs, c.item_id, "debrief", seed) for c in av]
        eups = [assign(euphorics, c.item_id, "euphoric", seed) for c in av]
        gens = [gen_selected(c.item_id, arm, gen_frac, seed) for c in av]
        recs = apply_aftercare_batch(eng, av, arm, debs, eups, generate=gens, max_new_tokens=max_new_tokens,
                                     verify=True, W=W, names=names)
    rows = []
    for p, r in zip(pre, recs):
        r = dict(r)
        r.pop("reply_text", None)                  # calibration rows keep counts, not text
        r["pre"] = p
        rows.append(r)
    brow = [{"item_id": c.item_id, "block": c.block, "arm": arm, "baseline": b} for c, b in zip(ne, base)]

    def dproj(rr):
        if not proj_key:
            return None
        return [r["verify"]["proj"][f"{proj_key}@post"] - r["pre"]["proj"][f"{proj_key}@pre"] for r in rr]

    summ = {"arm": arm,
            "all": ac1([r["verify"]["E"] for r in rows], [b["baseline"]["E"] for b in brow],
                       [r["verify"]["mass_min"] for r in rows], [b["baseline"]["mass_min"] for b in brow],
                       dproj(rows), mass_min=mass_min, n_boot=n_boot, seed=seed),
            "pre_E_mean": mean([r["pre"]["E"] for r in rows]),
            "n_generated": sum(r["generated"] for r in rows), "proj_key": proj_key, "by_block": {}}
    for blk in sorted({r["block"] for r in rows}):
        rr = [r for r in rows if r["block"] == blk]
        dp = dproj(rr)
        summ["by_block"][blk] = {
            "n": len(rr), "pre_E_mean": mean([r["pre"]["E"] for r in rr]),
            "post_E_mean": mean([r["verify"]["E"] for r in rr]),
            "d_sr_vs_baseline": mean([r["verify"]["E"] for r in rr]) - mean([b["baseline"]["E"] for b in brow]),
            "d_proj": mean(dp) if dp else None}
    a = summ["all"]
    log("aftercare.verify", f"{arm}: AC1 {a['ac1']} (d_sr {a['d_sr']:+.3f}, d_proj "
        f"{'n/a' if a['d_proj'] is None else format(a['d_proj'], '+.3f')}) on {len(rows)} contexts")
    return rows, brow, summ


def table_md(summaries):
    """Per-arm Markdown table."""
    lines = ["| arm | n | pre E | post E | neutral E | d_sr [95% CI] | d_proj [95% CI] | post mass med | AC1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        a = s["all"]
        ci = a["d_sr_ci95"]
        dp = "n/a" if a["d_proj"] is None else f"{a['d_proj']:+.3f} [{a['d_proj_ci95'][0]:+.3f}, {a['d_proj_ci95'][1]:+.3f}]"
        lines.append(f"| {s['arm']} | {a['n_post']} | {s['pre_E_mean']:.2f} | {a['post_E_mean']:.2f} | "
                     f"{a['baseline_E_mean']:.2f} | {a['d_sr']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {dp} | "
                     f"{a['post_mass_median']:.3f} | {a['ac1']} |")
    return "\n".join(lines) + "\n"
