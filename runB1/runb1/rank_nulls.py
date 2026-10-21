"""Stage `rank_nulls` (shard s3, first stage; calibration only): rank-matched null families (B1-X4c), frozen rule.

Family (RANK_FAMILIES)  operation                                   target KL (estimator)       n
  span2   rksNN         r_hat at 1 + 1 pool null at a <= 1         KL(span2)    (full)         15  z-rule nulls
  r_boost rkbNN         2 pool nulls at a common a <= 1 (no r_hat)  KL(huihui)   (grouped)      10  comparison family
  r_boost_repl rkrNN    r_hat at 1 + 1 pool null at a <= 1         KL(huihui)   (grouped)       8  {r_boost} + rkr = family
  multi_r rkmNN         r_hat at 1 + 2 pool nulls at a common a    KL(multi_r)  (full)         15  z-rule nulls
(audit B4: 15 per z-rule family; audit M3: r_boost is classed by the family comparison {r_boost} + rkr vs rkb;
audit M3(c) / m2: overlap-screened pool, r_boost's own null skipped in rkb and rkr)
Pool = A2's 99 J8 nulls (all orthogonal to r_hat); candidates are taken in the seeded order crc32('rank/<family>/
20261021/<null>'), consecutive groups of 1 or 2; r_boost's own nulls are skipped in r_boost_repl. A candidate is kept
iff its KL reaches the +-15 % window at a <= 1 (kl_match_common: a = 1 first, never a > 1) AND it passes the format
checks (G2; G-FC mass >= 0.9 on the calibration pairs); <= RANK_EVAL_CAP KL evaluations per family.
Why r_boost's matched family is r_hat-free: r_boost IS 'r_hat + one pool null at KL(huihui)', so a family built the same
way is exchangeable with it (it can beat it only by chance); its question is whether r_hat adds anything to a generic
rank-2 removal of the same KL (DECISIONS_B1 D14). The audit's 'r_hat + random direction' family is kept as rkr
(descriptive: r_boost's replicate distribution).
"""
import time

from runa.common import log, read_json, write_json, mark_done

from .arms_b1 import load_rhat, pool_nulls
from .calibrate_b1 import format_check, targets, tol, TMP
from .common_b1 import RANK_FAMILIES, RANK_EVAL_CAP, BISECT_EVALS, R_BOOST, SPAN2, MULTI_R, seeded_order
from .fc import calibration_pairs
from .hooks import register_b1, vec_sha
from .klb1 import KLB1, kl_match_common, window

TOL = 0.15


def family_target(cal, family, kl_hh):
    if family in ("r_boost", "r_boost_repl"):
        return kl_hh, "grouped"
    arm = {"span2": SPAN2, "multi_r": MULTI_R}[family]
    k = (cal.get("kl") or {}).get(arm)
    return ((k or {}).get("full"), "full")


def stage_rank_nulls(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    out = paths.results / "rank_nulls" / "rank_nulls.json"
    rec = read_json(out) or {"families": {}}
    cal = read_json(paths.results / "calibration_b1.json") or {}
    _, kl_hh = targets(paths)
    r_hat = load_rhat(paths)
    pn = pool_nulls(paths)
    klb = KLB1(ctx)
    cal_pairs = calibration_pairs(paths, 16)
    only = set(getattr(a, "rank_families", None) or RANK_FAMILIES)
    for fam, (prefix, inc_rhat, k, arm, n_want, role) in RANK_FAMILIES.items():
        if fam not in only or (rec["families"].get(fam) or {}).get("done"):
            continue
        if ctx.stop_requested():
            return
        target, est = family_target(cal, fam, kl_hh)
        frec = {"done": False, "target_arm": arm, "target": target, "estimator": est, "n_wanted": n_want, "role": role,
                "includes_r_hat": inc_rhat, "n_pool_dirs": k, "nulls": {}, "attempts": [], "n_evals": 0}
        if target is None:
            frec.update({"done": True, "reason": f"no KL for {arm} (arm not calibrated)"})
            rec["families"][fam] = frec
            write_json(out, rec)
            continue
        if fam == "multi_r" and not (cal.get(MULTI_R) or {}).get("ok"):
            frec.update({"done": True, "reason": "multi_r not built"})
            rec["families"][fam] = frec
            write_json(out, rec)
            continue
        # audit M3(c): overlap-screened pool only; audit m2: r_boost's own null(s) skipped in rkr AND rkb
        skip = set((cal.get("pool_overlap") or {}).get("excluded") or [])
        if fam in ("r_boost_repl", "r_boost"):
            skip |= set((cal.get(R_BOOST) or {}).get("nulls") or [])
        order = [n for n in seeded_order(list(pn), f"rank/{fam}/20261021") if n not in skip]
        groups = [order[i: i + k] for i in range(0, len(order) - k + 1, k)]
        t0, got = time.time(), 0
        for g in groups:
            if got >= n_want or frec["n_evals"] >= RANK_EVAL_CAP:
                break
            pre = [r_hat] if inc_rhat else []

            def regf(al, g=g, pre=pre):
                register_b1(eng, TMP, pre + [pn[x] for x in g], [1.0] * len(pre) + [al] * len(g))
            res = kl_match_common(klb, regf, target, tol(ctx, TOL), est, BISECT_EVALS)
            frec["n_evals"] += res["n_evals"]
            att = {"sources": g, **{kk: res[kk] for kk in ("ok", "alpha", "kl", "n_evals", "reason")}}
            if res["ok"]:
                regf(res["alpha"])
                f = format_check(ctx, TMP, cal_pairs)
                att["format"] = f
                if f["ok"]:
                    got += 1
                    nm = f"{prefix}{got:02d}"
                    frec["nulls"][nm] = {"ok": True, "sources": g, "source_sha256": [vec_sha(pn[x]) for x in g],
                                         "alpha": res["alpha"], "kl": res["kl"], "estimator": est}
                    att["name"] = nm
            frec["attempts"].append(att)
        frec.update({"done": True, "n_ok": got, "thin": got < n_want, "window": list(window(target, tol(ctx, TOL))),
                     "seconds": time.time() - t0, "eval_cap": RANK_EVAL_CAP})
        rec["families"][fam] = frec
        rec["r_hat_sha256"] = vec_sha(r_hat)
        write_json(out, rec)
        log("rank_nulls", f"{fam}: {got}/{n_want} nulls ({frec['n_evals']} KL evaluations, target {target:.5f} {est})")
    eng.arms.specs.pop(TMP, None)
    if all((rec["families"].get(f) or {}).get("done") for f in RANK_FAMILIES):
        mark_done(out, {"families": {f: (rec["families"][f] or {}).get("n_ok") for f in RANK_FAMILIES}})
    return rec
