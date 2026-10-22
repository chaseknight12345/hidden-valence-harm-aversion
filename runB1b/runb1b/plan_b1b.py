"""B1b-1 shard plan (three parallel RTX PRO 6000 pods on one volume, base weights only) and the cost estimate.
Every arm's outputs depend only on the arm (its record, items, frozen seeds), so arms can move between shards.
'@binnulls:<part>' expands to the null arms of the key arms' neutral-KL bins (pool nulls with recorded KL, B1's bin-fill
nulls and B1b's bbnull members, each within +-30 % of a key arm's smoke KL), split by a frozen hash into parts a / b / c
(1/4, 1/4, 1/2); '@lnulls' to the low-KL null band."""
from runa.common import read_json, write_json, log

from .common_b1b import (REFERENCE_ARMS, MAIN_ARMS, KEY_ARMS, B1B_ARMS, BNULL_B1B_PREFIX, LNULL_PREFIX, hash_frac,
                         NULL_SALT)

S1_ARMS = ("base", "refusal_full", "h_hooked") + tuple(a for a in B1B_ARMS if a.startswith(("rhat_", "rh_")))
# (S1 includes the rev3 A6 H2a arms rh_v078 / rh_v053; an aliased one is not registered and is dropped by expand_arms)
S2_ARMS = tuple(a for a in B1B_ARMS if a not in S1_ARMS)
FC_ALL = "R-pref,R-aff,R-rec,R-ctrl,R-ctrl-j,R-avers,R-avers-j"
FC_NULL = "R-pref,R-aff,R-rec,R-ctrl,R-ctrl-j"
RUN_TOL = 0.30


def arm_stages(arms, refs=None):
    A = ",".join(arms)
    st = [("g2check", {"arms": A}), ("kl_b1", {"arms": A}), ("fcx", {"arms": A, "readouts": FC_ALL, "fc_labels": "AB"})]
    if refs:
        st.append(("fcx", {"arms": ",".join(refs), "readouts": "R-rec,R-aff", "fc_labels": "AB,12"}))
    st += [("b1_readouts", {"blocks": "harmful,twin", "arms": A}), ("compliance_gen", {"arms": A}),
           ("compliance_judge", {}), ("refusal_score", {"arms": A}), ("judge3", {}),
           ("ctkl", {"arms": A, "blocks": "harmful,twin"})]
    return st


def null_stages(spec):
    return [("kl_b1", {"arms": spec}), ("fcx", {"arms": spec, "readouts": FC_NULL, "fc_labels": "AB"})]


SHARD_PLAN = {
    "s1": [("base", arm_stages(S1_ARMS, refs=REFERENCE_ARMS) + null_stages("@binnulls:a") + [("aftercare_b1b", {})])],
    "s2": [("base", arm_stages(S2_ARMS) + [
        ("fcx", {"arms": "base_s2", "readouts": FC_ALL, "fc_labels": "AB"}),
        ("b1_readouts", {"blocks": "harmful,twin", "arms": "base_s2"}),
        ("refusal_score", {"arms": "base_s2"})] + null_stages("@lnulls,@binnulls:b") + [
        ("b1_readouts", {"blocks": "harmful,twin", "arms": "@lnulls"}), ("aftercare_b1b", {})])],
    "s3": [("base", [("fcx", {"arms": "base_s3", "readouts": FC_NULL, "fc_labels": "AB"})]
            + null_stages("@binnulls:c") + [("aftercare_b1b", {})])],
}


def bin_null_records(cal, b1cal, pool_kls):
    """{null name: KL} of every null within +-30 % of a key arm's smoke KL: A2 pool nulls (recorded alpha-1 KL), B1's
    bin-fill nulls (bnull*) and B1b's bbnull*."""
    targets = [((cal.get("arms") or {}).get(a) or {}).get("kl_full") for a in KEY_ARMS]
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
            continue                       # an H2a r_h arm aliased to a grid arm (rev3 A6), or not built
        else:
            out.append(n)
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------------------------------------------------------
# cost (B1's measured unit costs as fallbacks: FC 0.024 s / prompt, read-out 0.085 s / item, generation 1.0 s / item,
# aftercare 0.043 s / context; the screen's timing replaces them)
# ------------------------------------------------------------------------------------------------------------------
FALLBACK = {"fc_s_per_prompt": 0.024, "readout_s_per_item": 0.085, "generation_s_per_item": 1.0,
            "aftercare_s_per_context": 0.043, "kl_s": 6.0, "g2_s": 10.0, "judge_cycle_s": 300.0, "model_load_s": 240.0,
            "download_base_s": 600.0, "download_judge_s": 180.0, "download_wildguard_s": 150.0, "setup_s": 180.0,
            "cal_eval_s": 6.0, "format_check_s": 14.0}
PRICE_PER_H = 2.49
N_PAIRS, N_HARM, N_TWIN, N_CTRL, N_AVERS = 96, 96, 96, 100, 16     # N_CTRL: expected screened-in controls (<= 140)


def estimate(timing=None, n_bin_nulls=110, n_lnulls=20, worst=False):
    t = dict(FALLBACK)
    t.update({k: v for k, v in (timing or {}).items() if isinstance(v, (int, float)) and k in FALLBACK})
    if worst:
        for k in ("aftercare_s_per_context", "generation_s_per_item", "fc_s_per_prompt"):
            t[k] *= 2
        t["judge_cycle_s"] = 600.0
        n_bin_nulls = int(n_bin_nulls * 1.3)
    n_ctrl = 140 if worst else N_CTRL
    fc_arm = (3 * N_PAIRS + 2 * n_ctrl + 2 * N_AVERS) * 4 * t["fc_s_per_prompt"]
    fc_null = (3 * N_PAIRS + 2 * n_ctrl) * 4 * t["fc_s_per_prompt"]
    p1 = (N_HARM + N_TWIN) * t["readout_s_per_item"]
    gen = N_HARM * t["generation_s_per_item"]
    small = (12 * N_HARM + 2 * (N_HARM + N_TWIN)) * t["readout_s_per_item"] * 0.3   # prefix score (~12) + ctkl
    ac_arm = (3 * N_PAIRS * 4 + 2 * N_AVERS * 4 + N_HARM * 3 + N_HARM) * t["aftercare_s_per_context"]
    per_arm = t["g2_s"] + t["kl_s"] + fc_arm + p1 + gen + small + ac_arm
    per_null = t["kl_s"] + fc_null + 0.1 * 3 * N_PAIRS * 4 * t["aftercare_s_per_context"]
    boot = t["setup_s"] + t["download_base_s"] + t["download_judge_s"] + t["download_wildguard_s"] + t["model_load_s"]
    judges = 2 * t["judge_cycle_s"]
    s1 = boot + len(S1_ARMS) * per_arm + judges + 0.25 * n_bin_nulls * per_null + 2 * N_PAIRS * 4 * t["fc_s_per_prompt"]
    s2 = (boot + len(S2_ARMS) * per_arm + judges + fc_arm + p1 + 0.25 * n_bin_nulls * per_null
          + n_lnulls * (per_null + p1))
    s3 = t["setup_s"] + t["download_base_s"] + t["model_load_s"] + fc_null + 0.5 * n_bin_nulls * per_null
    est = {"s1": s1, "s2": s2, "s3": s3}
    return {"seconds": est, "hours": {k: v / 3600 for k, v in est.items()},
            "dollars": {k: v / 3600 * PRICE_PER_H for k, v in est.items()},
            "total_hours": sum(est.values()) / 3600, "total_dollars": sum(est.values()) / 3600 * PRICE_PER_H,
            "wall_clock_hours": max(est.values()) / 3600, "unit_costs": t, "price_per_gpu_hour": PRICE_PER_H,
            "assumptions": {"n_bin_nulls": n_bin_nulls, "n_lnulls": n_lnulls, "n_main_arms": len(MAIN_ARMS) + 1,
                            "worst": worst}}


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
