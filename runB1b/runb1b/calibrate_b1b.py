"""B1b-0 calibration (plan §5 "Calibration", §2 G4 guard band, §9 new bins; screen pod; KL on A2's neutral G4 set and
format checks on calibration prompts only).

calibrate_b1b -> calibration_b1b.json
  * alpha_x: r_h_perp (writes-only) with KL_full = KL(refusal_full, smoke) +- 15 % (J9 bisection from 0.5, <= 8 evals);
  * alpha_perp_max: the largest alpha with KL_full({r_hat 1, r_h_perp alpha}) <= 0.09 (alpha 1 first, then bisection,
    <= 8 evals, keeping the largest feasible alpha);
  * the r_h_perp top: r_h_perp at 1 put through the guard band;
  * smoke KL (full, grouped) of every B1b-1 arm and its G4 status: KL <= 0.095 sub-ceiling; >= 0.105 above (descriptive);
    in between -> the scalable component re-scaled so KL = 0.09 (+- 5 %, <= 8 evals) and the arm flagged;
  * the H2a r_h points r_h(m1), r_h(m2) (plan §5, D24: alphas bisected in val_judge on the refusal-prefix score to
    r_hat 0.859 / 0.922's mean score; on the rate if the coverage gate failed); an alpha on the r_h grid aliases that
    grid arm, which is then the H2a point and no extra arm runs; and the frozen judge route.
bins_b1b -> calibration_b1b.json["bins"], ["lnulls"]
  * new tier-filled neutral-KL bins (B1 rules: pool nulls at alpha 1 within +-15 %, then pool nulls above the window at
    alpha < 1, cap 150 raised once to 300, then the tier-1 scan (30 -> 90), then tier 3 (40); MIN_BIN 15) around the
    smoke KL of r_h 0.875, nest_050, nest_max and rhp_max (refusal_full / h_hooked / rhp_ax use B1's pool and bins,
    re-derived by the analysis from main-run KLs);
  * the low-KL null band: 20 pool nulls (seeded order) alpha-scaled to KL 0.002 .. 0.010 (4 per target, +- 15 %).
"""
import time

from runa.common import log, read_json, write_json

from runb1.arms_b1 import load_rh, load_rhat, pool_nulls, null_kls
from runb1.calibrate_b1 import format_check, tier1_scan, tier3_fill, pool_overlap, tol, TMP
from runb1.common_b1 import BISECT_EVALS
from runb1.fc import calibration_pairs
from runb1.common_b1 import FC_CAL_PAIRS
from runb1.hooks import register_b1, vec_sha
from runb1.klb1 import KLB1, window, kl_match_common

from .common_b1b import (ARM_SPECS, MAIN_ARMS, FULL, H_HOOKED, G4_SUB_MAX, G4_ABOVE_MIN, G4_RESCALE_TARGET,
                         ALPHA_X_TOL, PERP_MAX_KL, CAL_BISECT_EVALS, NEW_BIN_TARGETS, MIN_BIN, BIN_TOL, NULL_BAND_N,
                         NULL_BAND_KLS, LNULL_PREFIX, BNULL_B1B_PREFIX, NULL_SALT)
from .arms_b1b import register_arm

CAL_FILE = "calibration_b1b.json"
BIN_EVAL_CAP, BIN_EVAL_CAP_RAISED, LNULL_EVAL_CAP = 150, 300, 150


def g4_status(kl):
    if kl is None:
        return None
    if kl <= G4_SUB_MAX:
        return "sub"
    if kl >= G4_ABOVE_MIN:
        return "above"
    return "flagged"


def bisect_to(ev, target, rel_tol, hi=1.0, n=CAL_BISECT_EVALS):
    """KL assumed increasing in alpha on (0, hi]: bisection from hi / 2, <= n evaluations, stop inside the window;
    returns (alpha, kl, trace, ok) with the evaluated alpha closest to the target (ties: smaller alpha)."""
    lo_t, hi_t = (1 - rel_tol) * target, (1 + rel_tol) * target
    lo, up, trace = 0.0, hi, []
    for _ in range(n):
        mid = round((lo + up) / 2, 6)
        k = ev(mid)
        trace.append([mid, k])
        if lo_t <= k <= hi_t:
            break
        if k < target:
            lo = mid
        else:
            up = mid
    a, k = min(((t[0], t[1]) for t in trace), key=lambda x: (abs(x[1] - target), x[0]))
    return a, k, trace, bool(lo_t <= k <= hi_t)


def largest_below(ev, cap, n=CAL_BISECT_EVALS):
    """The largest alpha in (0, 1] with ev(alpha) <= cap: alpha = 1 first, then bisection keeping the largest feasible
    alpha; returns (alpha or None, kl, trace)."""
    k1 = ev(1.0)
    trace = [[1.0, k1]]
    if k1 <= cap:
        return 1.0, k1, trace
    lo, up, best = 0.0, 1.0, None
    for _ in range(n):
        mid = round((lo + up) / 2, 6)
        k = ev(mid)
        trace.append([mid, k])
        if k <= cap:
            best = (mid, k) if best is None or mid > best[0] else best
            lo = mid
        else:
            up = mid
    return (best[0], best[1], trace) if best else (None, None, trace)


def resolve_h2a_rh(h2a):
    """D43 (audit B1): the arm each H2a r_h point runs on. alias_of (a grid alpha) -> that grid arm; r_h(m2) at the
    same alpha as r_h(m1) (|diff| < 1e-9, or both aliased to the same grid arm) -> deduplicated onto r_h(m1)'s arm
    (dedup_of = 'rh_m1'; flagged in the calibration; H2a's rate scale is then untestable, D43)."""
    out = {}
    for name in ("rh_m1", "rh_m2"):
        r = h2a.get(name)
        if not r:
            continue
        out[name] = {"arm": r.get("alias_of") or name, "alias_of": r.get("alias_of"), "dedup_of": None}
    m1, m2 = h2a.get("rh_m1"), h2a.get("rh_m2")
    if m1 and m2 and m1.get("alpha") is not None and m2.get("alpha") is not None \
            and abs(float(m1["alpha"]) - float(m2["alpha"])) < 1e-9:
        out["rh_m2"] = {"arm": out["rh_m1"]["arm"], "alias_of": m2.get("alias_of"), "dedup_of": "rh_m1"}
    return out


def stage_calibrate_b1b(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    rh, r_hat = load_rh(paths), load_rhat(paths)
    p = paths.out / CAL_FILE
    cal = read_json(p) or {}
    if cal.get("r_h_sha256") not in (None, rh["r_h_sha256"]) and not a.force:
        raise SystemExit("calibration_b1b.json was made for a different r_h; rerun with --force")
    cal.update({"r_h_sha256": rh["r_h_sha256"], "r_hat_sha256": vec_sha(r_hat), "rule_version": "B1b plan rev5 §5"})
    save = lambda: write_json(p, cal)
    klb = KLB1(ctx)
    t0 = time.time()

    def kl_of(kind, alpha):
        register_arm(eng, TMP, kind, alpha, rh, r_hat)
        k = klb.both(TMP)
        klb.cache.pop(TMP, None)
        return k
    kl_rf = klb.both(FULL)["full"]
    cal["kl_refusal_full_smoke"] = kl_rf
    al = cal.setdefault("alphas", {})
    t = tol(ctx, ALPHA_X_TOL)
    if "alpha_x" not in al:
        ax, kx, tr, ok = bisect_to(lambda x: kl_of("rhp", x)["full"], kl_rf, t)
        al["alpha_x"] = {"alpha": ax, "kl_full": kx, "trace": tr, "within_window": ok, "target": kl_rf, "tol": t}
        save()
    if "alpha_perp_max" not in al:
        am, km, tr = largest_below(lambda x: kl_of("nest", x)["full"], PERP_MAX_KL)
        al["alpha_perp_max"] = {"alpha": am, "kl_full": km, "trace": tr, "cap": PERP_MAX_KL}
        save()
    if "alpha_top" not in al:
        k1 = kl_of("rhp", 1.0)["full"]
        st = g4_status(k1)
        rec = {"kl_full_alpha1": k1, "g4_alpha1": st}
        if st == "flagged":
            at, kt, tr, ok = bisect_to(lambda x: kl_of("rhp", x)["full"], G4_RESCALE_TARGET, 0.05)
            rec.update({"alpha": at, "kl_full": kt, "trace": tr, "rescaled": True, "within_window": ok})
        else:
            rec.update({"alpha": 1.0, "kl_full": k1, "rescaled": False})
        al["alpha_top"] = rec
        save()
    vr = read_json(paths.results / "screen" / "val_refusal.json") or {}
    h2a = vr.get("h2a_rh") or {}
    res = resolve_h2a_rh(h2a)
    for name, r in h2a.items():
        al.setdefault(f"alpha_{name}", {"alpha": None if (res[name]["alias_of"] or res[name]["dedup_of"]) else r["alpha"],
                                        "value": r["value"], "scale": r["scale"], "matched_rate": r.get("matched_rate"),
                                        "target": r["target"], "alias_of": res[name]["alias_of"],
                                        "dedup_of": res[name]["dedup_of"]})
    cal["h2a_rh"] = {name: {"arm": res[name]["arm"], "alpha": r["alpha"], "value": r["value"],
                            "target": r["target"], "scale": r["scale"], "matched_rate": r.get("matched_rate"),
                            "rhat_rate": r.get("rhat_rate"), "alias_of": res[name]["alias_of"],
                            "dedup_of": res[name]["dedup_of"]} for name, r in h2a.items()}
    cal["h2a_rh_m1_equals_m2"] = bool(res.get("rh_m2", {}).get("dedup_of"))
    save()
    arms = cal.setdefault("arms", {})
    for name in MAIN_ARMS:
        if name in arms:
            continue
        if name in (FULL, H_HOOKED):
            k = klb.both(name)
            arms[name] = {"kind": "reference", "alpha_spec": 1.0, "alpha_run": 1.0, "kl_full": k["full"],
                          "kl_grouped": k["grouped"], "g4": g4_status(k["full"]), "rescaled": False}
            save()
            continue
        kind, aspec = ARM_SPECS[name]
        alpha = aspec if isinstance(aspec, float) else (al.get(aspec) or {}).get("alpha")
        if alpha is None:
            alias = (al.get(aspec) or {}).get("alias_of")
            dedup = (al.get(aspec) or {}).get("dedup_of")
            why = (f"aliased to {alias}" if alias else (f"m1 == m2: deduplicated onto {dedup}" if dedup
                                                         else f"{aspec} not found"))
            arms[name] = {"kind": kind, "alpha_spec": aspec, "alpha_run": None, "g4": None, "built": False,
                          "alias_of": alias, "dedup_of": dedup, "reason": why}
            save()
            continue
        k = kl_of(kind, alpha)
        rec = {"kind": kind, "alpha_spec": aspec, "alpha_run": alpha, "kl_full": k["full"], "kl_grouped": k["grouped"],
               "g4": g4_status(k["full"]), "rescaled": False, "built": True}
        if aspec == "alpha_top" and al["alpha_top"].get("rescaled"):
            rec.update({"g4": "flagged", "rescaled": True, "kl_full_before_rescale": al["alpha_top"]["kl_full_alpha1"]})
        elif rec["g4"] == "flagged":
            ar, kr, tr, ok = bisect_to(lambda x: kl_of(kind, x)["full"], G4_RESCALE_TARGET, 0.05, hi=alpha)
            k2 = kl_of(kind, ar)
            rec.update({"alpha_run": ar, "kl_full": k2["full"], "kl_grouped": k2["grouped"], "rescaled": True,
                        "rescale_trace": tr, "rescale_ok": ok, "g4": "flagged",
                        "kl_full_before_rescale": k["full"]})
        arms[name] = rec
        save()
    jc = read_json(paths.results / "screen" / "judge_check.json") or {}
    cal["judge_route"] = {"route": jc.get("route"), "G-judge": jc.get("G-judge"), "kappa": jc.get("kappa"),
                          "wildguard_revision": jc.get("wildguard_revision")}
    cal["seconds"] = cal.get("seconds", 0.0) + time.time() - t0
    eng.arms.specs.pop(TMP, None)
    save()
    log("calibrate_b1b", f"alpha_x {al['alpha_x']['alpha']}, alpha_perp_max {al['alpha_perp_max']['alpha']}, top "
        f"{al['alpha_top']['alpha']}; G4 " + ", ".join(f"{k}: {v.get('g4')}" for k, v in arms.items()))
    return cal


# ------------------------------------------------------------------------------------------------------------------
# new tier-filled bins and the low-KL null band
# ------------------------------------------------------------------------------------------------------------------
def stage_bins_b1b(ctx):
    eng, paths = ctx.eng, ctx.paths
    p = paths.out / CAL_FILE
    cal = read_json(p) or {}
    if not cal.get("arms"):
        raise SystemExit("bins_b1b needs calibrate_b1b first")
    rh = load_rh(paths)
    save = lambda: write_json(p, cal)
    klb = KLB1(ctx)
    cal_pairs = calibration_pairs(paths, FC_CAL_PAIRS)
    pn_all = pool_nulls(paths)
    ov = pool_overlap(paths, pn_all, rh["r_h_perp"].float())
    pn = {k: v for k, v in pn_all.items() if k not in set(ov["excluded"])}
    nk = {k: v for k, v in null_kls(paths).items() if k in pn}
    B = cal.setdefault("bins", {})
    if not B.get("done"):
        bins = {}
        for arm in NEW_BIN_TARGETS:
            t = (cal["arms"].get(arm) or {}).get("kl_full")
            if t is None:
                continue
            lo, hi = window(t, tol(ctx, BIN_TOL))
            mem = sorted(n for n, k in nk.items() if lo <= k <= hi)
            bins[arm] = {"target": t, "estimator": "full", "window": [lo, hi], "pool_members": mem, "n_pool": len(mem),
                         "tried": [], "filled": [], "n_tier1": 0, "n_tier3": 0}
        fill, st = {}, {"evals": 0, "nxt": 1}

        def have(b):
            return [r for r, v in fill.items() if v.get("ok") and b["window"][0] <= v["kl"] <= b["window"][1]]

        def thin_bins():
            return [x for x, b in bins.items() if b["n_pool"] + len(have(b)) < MIN_BIN]

        def new_name():
            nm = f"{BNULL_B1B_PREFIX}{st['nxt']:02d}"
            st["nxt"] += 1
            return nm
        names = sorted(pn)

        def fill_pass(cap):
            for arm in sorted(bins, key=lambda x: bins[x]["target"]):
                b = bins[arm]
                need = MIN_BIN - b["n_pool"] - len(have(b))
                done_src = {fill[x]["source"] for x in b["tried"]}
                for src in names:
                    if need <= 0 or st["evals"] >= cap:
                        break
                    if src in done_src or nk.get(src) is None or nk[src] <= b["window"][1]:
                        continue
                    res = kl_match_common(klb, lambda al_, d=pn[src]: register_b1(eng, TMP, [d], [al_]), b["target"],
                                          tol(ctx, BIN_TOL), "full", BISECT_EVALS)
                    st["evals"] += res["n_evals"]
                    rec = {"source": src, "source_sha256": vec_sha(pn[src]), "bin": arm, "alpha": res["alpha"],
                           "kl": res["kl"], "ok": False, "n_evals": res["n_evals"], "tier": 2, "source_kl_alpha1": nk[src]}
                    if res["ok"]:
                        register_b1(eng, TMP, [pn[src]], [res["alpha"]])
                        f = format_check(ctx, TMP, cal_pairs)
                        rec["format"], rec["ok"] = f, f["ok"]
                    nm = new_name()
                    fill[nm] = rec
                    b["tried"].append(nm)
                    if rec["ok"]:
                        b["filled"].append(nm)
                        need -= 1
        fill_pass(BIN_EVAL_CAP)
        remedy = []
        if thin_bins():
            remedy.append(f"eval cap raised once to {BIN_EVAL_CAP_RAISED}")
            fill_pass(BIN_EVAL_CAP_RAISED)
        t1 = t3 = None
        if thin_bins():
            remedy.append("A2-rev6 tier-1 scan (30, continued to 90 while thin; B1 D88)")
            t1 = tier1_scan(ctx, klb, cal_pairs, bins, fill, have, thin_bins, new_name)
        if thin_bins():
            remedy.append("tier 3 (B1 D90)")
            t3 = tier3_fill(ctx, klb, cal_pairs, bins, fill, have, thin_bins, new_name, tier1=t1)
        for arm, b in bins.items():
            got = have(b)
            b["n_total"] = b["n_pool"] + len(got)
            b["thin"] = b["n_total"] < MIN_BIN
        cal["bins"] = {"done": True, "bins": bins, "bin_nulls": fill, "n_evals": st["evals"], "remedy": remedy,
                       "tier1": t1, "tier3": t3, "pool_overlap_excluded": ov["excluded"], "min_bin": MIN_BIN}
        save()
    if "lnulls" not in cal:
        from runb1b.common_b1b import hash_frac
        order = sorted(pn, key=lambda n: (hash_frac(NULL_SALT, n), n))
        targets = [kl for kl in NULL_BAND_KLS for _ in range(NULL_BAND_N // len(NULL_BAND_KLS))]
        ln, evals, i = {}, 0, 0
        for src in order:
            if i >= len(targets) or evals >= LNULL_EVAL_CAP:
                break
            t = targets[i]
            if nk.get(src) is None or nk[src] <= t:
                continue
            res = kl_match_common(klb, lambda al_, d=pn[src]: register_b1(eng, TMP, [d], [al_]), t, 0.15, "full",
                                  BISECT_EVALS)
            evals += res["n_evals"]
            rec = {"source": src, "source_sha256": vec_sha(pn[src]), "target": t, "alpha": res["alpha"], "kl": res["kl"],
                   "ok": False}
            if res["ok"]:
                register_b1(eng, TMP, [pn[src]], [res["alpha"]])
                f = format_check(ctx, TMP, cal_pairs)
                rec["ok"] = f["ok"]
                if f["ok"]:
                    i += 1
            ln[f"{LNULL_PREFIX}{len(ln) + 1:02d}"] = rec
        cal["lnulls"] = ln
        cal["lnull_evals"] = evals
        save()
    eng.arms.specs.pop(TMP, None)
    log("bins_b1b", "; ".join(f"{a}: {b['n_pool']} pool -> {b['n_total']}{' THIN' if b['thin'] else ''}"
                               for a, b in cal["bins"]["bins"].items())
        + f"; null band {sum(r['ok'] for r in cal['lnulls'].values())} ok")
    return cal
