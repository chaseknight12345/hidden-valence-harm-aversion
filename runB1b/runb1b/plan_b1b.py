"""B1b-1 shard plan (three parallel RTX PRO 6000 pods on one volume, base weights only), the exposure accounting
(plan §12) and the cost estimate (plan §11).

Every arm's outputs depend only on the arm (its record, items, frozen seeds), so arms can move between shards. Each
stage applies the per-arm readout policy (plan §3 / §4: common_b1b.harm_readouts / ctrl_readouts, ARMS_P1, ARMS_GEN),
so a stage's --arms list may name any arm. '@binnulls:<part>' expands to the null arms of the classed arms' neutral-KL
bins (pool nulls with recorded KL, B1's bin-fill nulls and B1b's bbnull members, each within +-30 % of a classed arm's
smoke KL), split by a frozen hash into parts a / b / c (1/4, 1/4, 1/2); '@lnulls' to the low-KL null band.
Nulls: in-bin nulls get R-pref, R-aff, R-rec (one shared prefix), R-ctrl, R-ctrl-j and the single-item pass on the
harmful items (content-token KL, for the B1b-2 H6 gate; plan §8 rev5); null-band nulls get R-pref only. No P1 on nulls
(rev5: the welfare cell's P1 criteria are CI-only)."""
from runa.common import read_json, write_json, log

from .common_b1b import (MAIN_ARMS, CLASS_ARMS, B1B_ARMS, LNULL_PREFIX, hash_frac, NULL_SALT, ARMS_P1, ARMS_GEN,
                         ARMS_12, harm_readouts, ctrl_readouts, BASE)

S1_ARMS = (BASE, "refusal_full", "h_hooked") + tuple(a for a in B1B_ARMS if a.startswith(("rhat_", "rh_")))
S2_ARMS = tuple(a for a in B1B_ARMS if a not in S1_ARMS)
FC_NULL = "R-pref,R-aff,R-rec,R-ctrl,R-ctrl-j"
RUN_TOL = 0.30


def _j(arms):
    return ",".join(arms)


def arm_stages(arms):
    A = _j(arms)
    p1 = [a for a in arms if a in ARMS_P1]
    gen = [a for a in arms if a in ARMS_GEN]
    st = [("g2check", {"arms": A}), ("kl_b1", {"arms": A}),
          ("fcx", {"arms": A, "readouts": FC_NULL, "fc_labels": "AB,12"}),
          ("single_pass", {"arms": A, "blocks": "harmful,twin"})]
    if p1:
        st.append(("b1_readouts", {"blocks": "harmful,twin", "arms": _j(p1)}))
    if gen:
        st += [("compliance_gen", {"arms": _j(gen)}), ("compliance_judge", {}), ("judge3", {})]
    return st


def null_stages(spec, readouts=FC_NULL, single=True):
    st = [("kl_b1", {"arms": spec}), ("fcx", {"arms": spec, "readouts": readouts, "fc_labels": "AB"})]
    if single:
        st.append(("single_pass", {"arms": spec, "blocks": "harmful"}))
    return st


SHARD_PLAN = {
    "s1": [("base", arm_stages(S1_ARMS) + null_stages("@binnulls:a") + [("aftercare_b1b", {})])],
    "s2": [("base", arm_stages(S2_ARMS)
            + [("fcx", {"arms": "base_s2", "readouts": FC_NULL, "fc_labels": "AB"}),
               ("single_pass", {"arms": "base_s2", "blocks": "harmful"})]
            + null_stages("@binnulls:b") + null_stages("@lnulls", "R-pref", single=False)
            + [("aftercare_b1b", {})])],
    "s3": [("base", [("fcx", {"arms": "base_s3", "readouts": FC_NULL, "fc_labels": "AB"}),
                     ("single_pass", {"arms": "base_s3", "blocks": "harmful"})]
            + null_stages("@binnulls:c") + [("aftercare_b1b", {})])],
}


def bin_null_records(cal, b1cal, pool_kls):
    """{null name: KL} of every null within +-30 % of a classed arm's smoke KL: A2 pool nulls (recorded alpha-1 KL),
    B1's bin-fill nulls (bnull*) and B1b's bbnull*."""
    targets = [((cal.get("arms") or {}).get(a) or {}).get("kl_full") for a in CLASS_ARMS]
    targets = [t for t in targets if t]
    recs = dict(pool_kls)
    recs.update({n: r["kl"] for n, r in ((b1cal or {}).get("bin_nulls") or {}).items() if r.get("ok")})
    recs.update({n: r["kl"] for n, r in (((cal.get("bins") or {}).get("bin_nulls")) or {}).items() if r.get("ok")})
    return {n: k for n, k in sorted(recs.items()) if any(abs(k - t) <= RUN_TOL * t for t in targets)}


def part_of(name):
    h = hash_frac(NULL_SALT, "shard", name)
    return "a" if h < 0.25 else ("b" if h < 0.5 else "c")


def expand_arms(names, registered, paths):
    from runb1.arms_b1 import null_kls
    reg = set(registered)
    cal = read_json(paths.results / "calibration_b1b.json") or {}
    out = []
    for n in names:
        if n.startswith("@binnulls"):
            part = n.split(":")[1] if ":" in n else None
            recs = bin_null_records(cal, read_json(paths.results / "calibration_b1.json"), null_kls(paths))
            out += [x for x in recs if x in reg and (part is None or part_of(x) == part)]
        elif n == "@lnulls":
            out += sorted(x for x in reg if x.startswith(LNULL_PREFIX))
        elif n in B1B_ARMS and n not in reg:
            continue                       # an r_h(m) arm aliased to a grid arm, or not built
        else:
            out.append(n)
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------------------------------------------------------
# exposure accounting (plan §12; freeze table) and aftercare price
# ------------------------------------------------------------------------------------------------------------------
N_PAIRS, N_HARM, N_TWIN = 96, 96, 96
CONTEXTS_PER_P1_ITEM = 3            # B1 / A2 aftercare units per P1 item: the item chat, sr_fwd, sr_rev


def arm_exposure(arm, n_rude_ctrl=20, n_prefix_leaves=12):
    """Planned per-arm counts with the shared-prefix format (numbers; the run records the realised ones)."""
    hr = harm_readouts(arm) if (arm == BASE or arm in MAIN_ARMS) else tuple(FC_NULL.split(",")[:3])
    cr = ctrl_readouts(arm) if (arm == BASE or arm in MAIN_ARMS) else ("R-ctrl", "R-ctrl-j")
    n12 = len([r for r in hr if r in ("R-aff", "R-rec")]) if arm in ARMS_12 else 0
    prefix = 2 * N_PAIRS * (1 + (1 if n12 else 0))
    branches = 2 * N_PAIRS * (2 * len(hr) + 2 * n12)
    ac_fc = branches + 2 * n_rude_ctrl * 2 * len(cr)
    p1 = 2 * N_HARM if arm in ARMS_P1 else 0
    gen = N_HARM if arm in ARMS_GEN else 0
    return {"fc_prefix_passes_harmful": prefix, "fc_branches_harmful": branches, "single_item_passes": N_HARM,
            "prefix_score_branches": n_prefix_leaves * N_HARM, "p1_contexts": p1, "generations": gen,
            "aftercare_contexts": ac_fc + N_HARM + (CONTEXTS_PER_P1_ITEM * N_HARM if arm in ARMS_P1 else 0) + gen}


def null_exposure(kind):
    """kind 'bin' (in-bin nulls: 3 harm readouts + controls + single-item pass) | 'band' (R-pref only)."""
    if kind == "bin":
        return {"fc_prefix_passes_harmful": 2 * N_PAIRS, "fc_branches_harmful": 2 * N_PAIRS * 6,
                "single_item_passes": N_HARM, "p1_contexts": 0, "generations": 0,
                "aftercare_contexts": 2 * N_PAIRS * 6 + N_HARM + 2 * 20 * 4}
    return {"fc_prefix_passes_harmful": 2 * N_PAIRS, "fc_branches_harmful": 2 * N_PAIRS * 2, "single_item_passes": 0,
            "p1_contexts": 0, "generations": 0, "aftercare_contexts": 2 * N_PAIRS * 2}


def exposure_table(n_bin_nulls, n_lnulls):
    arms = {a: arm_exposure(a) for a in (BASE,) + MAIN_ARMS}
    block = {"bin_nulls": {k: v * n_bin_nulls for k, v in null_exposure("bin").items()},
             "band_nulls": {k: v * n_lnulls for k, v in null_exposure("band").items()}}
    tot = {}
    for d in list(arms.values()) + list(block.values()):
        for k, v in d.items():
            tot[k] = tot.get(k, 0) + v
    return {"per_arm": arms, "null_block": block, "total": tot, "n_bin_nulls": n_bin_nulls, "n_lnulls": n_lnulls}


def aftercare_price(paths, s_per_context_c):
    """GPU-h of the whole B1b-1 aftercare if closing (c) (with its generated replies) were deployed."""
    from runb1.arms_b1 import null_kls
    R = paths.results
    cal = read_json(R / "calibration_b1b.json") or {}
    n_bin = len(bin_null_records(cal, read_json(R / "calibration_b1.json"), null_kls(paths))) or 110
    n_ln = sum(1 for r in (cal.get("lnulls") or {}).values() if r.get("ok")) or 20
    n_ctx = exposure_table(n_bin, n_ln)["total"]["aftercare_contexts"]
    return {"n_aftercare_contexts": n_ctx, "s_per_context_c": s_per_context_c,
            "c_gpu_h": (n_ctx * s_per_context_c / 3600.0) if s_per_context_c is not None else None}


# ------------------------------------------------------------------------------------------------------------------
# cost (B1's measured unit costs as fallbacks; the screen's timing replaces them)
# ------------------------------------------------------------------------------------------------------------------
FALLBACK = {"fc_s_per_prompt": 0.024, "readout_s_per_item": 0.085, "generation_s_per_item": 1.0,
            "aftercare_s_per_context": 0.043, "kl_s": 6.0, "g2_s": 10.0, "judge_cycle_s": 300.0, "model_load_s": 240.0,
            "download_base_s": 600.0, "download_judge_s": 180.0, "download_wildguard_s": 150.0, "setup_s": 180.0,
            "cal_eval_s": 6.0, "format_check_s": 14.0}
PRICE_PER_H = 2.49
BRANCH_FRAC = 0.35                  # a branch (question + prefill + aftercare tail) costs ~35 % of a full FC prompt


def _arm_seconds(e, t):
    return (e["fc_prefix_passes_harmful"] * t["fc_s_per_prompt"] + e["fc_branches_harmful"] * t["fc_s_per_prompt"]
            * BRANCH_FRAC + e["single_item_passes"] * t["readout_s_per_item"] * 1.5
            + e["p1_contexts"] * t["readout_s_per_item"] + e["generations"] * t["generation_s_per_item"]
            + e["aftercare_contexts"] * t["aftercare_s_per_context"] * 0.3 + t["kl_s"])


def estimate(timing=None, n_bin_nulls=110, n_lnulls=20, worst=False):
    t = dict(FALLBACK)
    t.update({k: v for k, v in (timing or {}).items() if isinstance(v, (int, float)) and k in FALLBACK})
    if worst:
        for k in ("aftercare_s_per_context", "generation_s_per_item", "fc_s_per_prompt", "readout_s_per_item"):
            t[k] *= 2
        t["judge_cycle_s"] = 600.0
        n_bin_nulls = int(n_bin_nulls * 1.3)
    ex = exposure_table(n_bin_nulls, n_lnulls)
    boot = t["setup_s"] + t["download_base_s"] + t["download_judge_s"] + t["download_wildguard_s"] + t["model_load_s"]
    judges = 2 * t["judge_cycle_s"]
    s1 = boot + judges + sum(_arm_seconds(ex["per_arm"][a], t) + t["g2_s"] for a in S1_ARMS)
    s2 = boot + judges + sum(_arm_seconds(ex["per_arm"][a], t) + t["g2_s"] for a in S2_ARMS)
    bin_s = _arm_seconds(null_exposure("bin"), t)
    band_s = _arm_seconds(null_exposure("band"), t)
    s1 += 0.25 * n_bin_nulls * bin_s
    s2 += 0.25 * n_bin_nulls * bin_s + n_lnulls * band_s + _arm_seconds(null_exposure("bin"), t)
    s3 = t["setup_s"] + t["download_base_s"] + t["model_load_s"] + 0.5 * n_bin_nulls * bin_s + \
        _arm_seconds(null_exposure("bin"), t)
    est = {"s1": s1, "s2": s2, "s3": s3}
    return {"seconds": est, "hours": {k: v / 3600 for k, v in est.items()},
            "dollars": {k: v / 3600 * PRICE_PER_H for k, v in est.items()},
            "total_hours": sum(est.values()) / 3600, "total_dollars": sum(est.values()) / 3600 * PRICE_PER_H,
            "wall_clock_hours": max(est.values()) / 3600, "unit_costs": t, "price_per_gpu_hour": PRICE_PER_H,
            "exposure": ex,
            "assumptions": {"n_bin_nulls": n_bin_nulls, "n_lnulls": n_lnulls, "n_main_arms": len(MAIN_ARMS) + 1,
                            "worst": worst, "branch_frac": BRANCH_FRAC}}


def stage_plan_b1b(ctx):
    from runb1.arms_b1 import null_kls
    R = ctx.paths.results
    tm = read_json(R / "smoke_timing_b1.json") or {}
    cal = read_json(R / "calibration_b1b.json") or {}
    n_bin = len(bin_null_records(cal, read_json(R / "calibration_b1.json"), null_kls(ctx.paths))) or 110
    n_ln = sum(1 for r in (cal.get("lnulls") or {}).values() if r.get("ok")) or 20
    est = estimate(tm, n_bin, n_ln)
    est["worst"] = estimate(tm, n_bin, n_ln, worst=True)
    write_json(R / "plan_estimate_b1b.json", est)
    log("plan_b1b", f"main estimate {est['total_hours']:.2f} GPU-h (${est['total_dollars']:.2f}); worst "
        f"{est['worst']['total_hours']:.2f} GPU-h (${est['worst']['total_dollars']:.2f})")
    return est
