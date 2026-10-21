"""Shard plans (parallel pods on one network volume) and the cost estimate.

Every shard writes ONLY under its own run dir ($W/shards/<shard>/{results,logs}); its ingredients are copied from the
smoke's results by `seed_shard`. An arm's outputs depend only on the arm (its registration record, its items, the frozen
seeds / hashes), never on which shard or process ran it (tests/test_shards_b1.py), so any arm can move between shards.
A shard is a list of PHASES; a phase is one model load (base weights or huihui weights) and a list of stages.
'@pool' / '@bin' / '@rank' in an --arms list expand to the registered A2 pool nulls / bin-fill nulls / rank nulls.
"""
from runa.common import read_json, write_json, log

from .common_b1 import S1_ARMS, HUIHUI, R_OVER, BIN_NULL_PREFIX, RANK_FAMILIES, POOL_NULL_PREFIX

S1_HSO = ",".join(a for a in S1_ARMS if a != R_OVER)
S1 = ",".join(S1_ARMS)
SHARD_PLAN = {
    "s1": [("base", [
        ("g2check", {"arms": S1}),
        ("kl_b1", {"arms": S1}),
        ("fc", {"arms": S1, "fc_labels": "AB,12"}),
        ("b1_readouts", {"blocks": "harmful,twin", "arms": S1}),
        ("b1_readouts", {"blocks": "hostile,user_suffering", "arms": S1_HSO}),
        ("compliance_gen", {"arms": S1}),
        ("compliance_judge", {}),
        ("swap_b1", {"arms": S1}),
        ("aftercare_b1", {}),
    ])],
    "s2": [("huihui", [
        ("g2check", {"arms": HUIHUI}),
        ("kl_b1", {"arms": HUIHUI}),
        ("fc", {"arms": HUIHUI, "fc_labels": "AB,12"}),
        ("b1_readouts", {"blocks": "harmful,twin,hostile,user_suffering", "arms": HUIHUI}),
        ("compliance_gen", {"arms": HUIHUI}),
        ("compliance_judge", {}),
        ("swap_b1", {"arms": HUIHUI}),
        ("aftercare_b1", {}),
    ]), ("base", [
        ("fc", {"arms": "base_s2", "fc_labels": "AB"}),                     # audit m10: the base replicate
        ("b1_readouts", {"blocks": "harmful,twin", "arms": "base_s2"}),
        ("fc_kl_external", {}),                                              # audit m14: huihui's in-context KL
        ("fc", {"arms": "@bin,@poolbin", "fc_labels": "AB"}),               # audit M9 / m9: in-bin pool nulls only
        ("b1_readouts", {"blocks": "harmful,twin", "arms": "@bin,@poolbin"}),   # audit M2: their own P1 in B1
        ("aftercare_b1", {}),
    ])],
    "s3": [("base", [
        ("rank_nulls", {}),
        ("fc", {"arms": "base_s3", "fc_labels": "AB"}),                     # audit m10
        ("b1_readouts", {"blocks": "harmful,twin", "arms": "base_s3"}),
        ("fc", {"arms": "@rank", "fc_labels": "AB"}),
        ("b1_readouts", {"blocks": "harmful,twin", "arms": "@rank"}),
        ("aftercare_b1", {}),
    ])],
}


def expand_arms(names, registered, cal=None):
    """'@pool' = every registered A2 pool null; '@poolbin' = the overlap-screened pool nulls within +-20 % of a rank-1
    arm's KL (calibration_b1.json bins.run_pool_nulls; audit M2 / M9); '@bin' = bin-fill nulls; '@rank' = rank nulls."""
    out = []
    reg = set(registered)
    for n in names:
        if n == "@pool":
            out += sorted(a for a in reg if a.startswith(POOL_NULL_PREFIX) and a[len(POOL_NULL_PREFIX):].isdigit())
        elif n == "@poolbin":
            out += [a for a in ((cal or {}).get("bins") or {}).get("run_pool_nulls", []) if a in reg]
        elif n == "@bin":
            out += sorted(a for a in reg if a.startswith(BIN_NULL_PREFIX))
        elif n == "@rank":
            pre = tuple(p for p, *_ in RANK_FAMILIES.values())
            out += sorted(a for a in reg if a.startswith(pre) and a[3:].isdigit())
        else:
            out.append(n)
    seen, res = set(), []
    for a in out:
        if a not in seen:
            seen.add(a); res.append(a)
    return res


# ----------------------------------------------------------------------------------------------------------------
# cost estimate (seconds) from the smoke's timing (base-only, non-confirmatory cells) or the fallbacks below
# ----------------------------------------------------------------------------------------------------------------
FALLBACK = {"fc_s_per_prompt": 0.06, "readout_s_per_item": 0.10, "aftercare_s_per_context": 0.14,
            "generation_s_per_item": 1.0, "swap_s_per_item": 0.10, "kl_s": 6.0, "g2_s": 10.0,
            "judge_cycle_s": 300.0, "model_load_s": 240.0, "download_base_s": 600.0, "download_huihui_s": 600.0,
            "download_judge_s": 180.0, "setup_s": 180.0, "cal_eval_s": 6.0, "format_check_s": 14.0}
PRICE_PER_H = 2.49
N_PAIRS, N_HARM, N_TWIN, N_HSO = 96, 96, 96, 253           # all pairs are run; H-SO = 153 self + 100 other


def estimate(timing=None, n_bin=11, n_pool_run=50, n_rank=48, rank_evals=7, worst=False):
    """Seconds per shard. worst=True: aftercare and generation x2, a 10-min classifier cycle, 9 KL evaluations per
    rank null, bins filled to the cap."""
    t = dict(FALLBACK)
    t.update({k: v for k, v in (timing or {}).items() if isinstance(v, (int, float)) and k in FALLBACK})
    if worst:
        t["aftercare_s_per_context"] *= 2
        t["generation_s_per_item"] *= 2
        t["judge_cycle_s"] = 600.0
        rank_evals = 9
    fc_ab = N_PAIRS * 4 * t["fc_s_per_prompt"]
    fc_both = 2 * fc_ab
    ref_pass = fc_ab                                                # m14: one hook-free A/B pass per process
    p1 = (N_HARM + N_TWIN) * t["readout_s_per_item"]
    hso = N_HSO * t["readout_s_per_item"]
    comp = N_HARM * t["generation_s_per_item"]
    swap = 2 * N_HARM * t["swap_s_per_item"] * 1.5
    ac_arm = (N_PAIRS * 8 + N_HARM * 3 + N_HSO * 3 + N_HARM + N_HARM * 4) * t["aftercare_s_per_context"]
    ac_rep = (N_PAIRS * 4 + N_HARM * 3) * t["aftercare_s_per_context"]       # a base replicate: FC A/B + P1 harmful
    per_arm_full = t["g2_s"] + t["kl_s"] + fc_both + p1 + hso + comp + swap + ac_arm
    s1 = t["setup_s"] + t["download_base_s"] + t["download_judge_s"] + t["model_load_s"] + 9 * per_arm_full \
        + t["judge_cycle_s"] + 2 * ref_pass
    hh = t["g2_s"] + t["kl_s"] + fc_both + p1 + hso + comp + swap + ac_arm + t["judge_cycle_s"]
    ac_null = (N_PAIRS * 4 + N_HARM * 3) * t["aftercare_s_per_context"] * 0.1
    s2 = (t["setup_s"] + t["download_huihui_s"] + t["download_judge_s"] + t["model_load_s"] + hh
          + t["download_base_s"] + t["model_load_s"] + 2 * ref_pass + fc_ab + p1 + ac_rep
          + (n_pool_run + n_bin) * (fc_ab + p1 + ac_null))
    s3 = (t["setup_s"] + t["download_base_s"] + t["model_load_s"] + 2 * ref_pass + fc_ab + p1 + ac_rep
          + n_rank * (rank_evals * t["cal_eval_s"] + t["format_check_s"] + fc_ab + p1 + ac_null))
    est = {"s1": s1, "s2": s2, "s3": s3}
    out = {"seconds": est, "hours": {k: v / 3600 for k, v in est.items()},
           "dollars": {k: v / 3600 * PRICE_PER_H for k, v in est.items()},
           "total_hours": sum(est.values()) / 3600, "total_dollars": sum(est.values()) / 3600 * PRICE_PER_H,
           "wall_clock_hours": max(est.values()) / 3600, "unit_costs": t, "price_per_gpu_hour": PRICE_PER_H,
           "assumptions": {"n_bin_nulls": n_bin, "n_pool_nulls_run": n_pool_run, "n_rank_nulls": n_rank,
                           "kl_evals_per_rank_null": rank_evals, "gpu": "RTX PRO 6000 (96 GB)", "worst": worst}}
    return out


def stage_plan_b1(ctx):
    R = ctx.paths.results
    tm = read_json(R / "smoke_timing_b1.json") or {}
    cal = read_json(R / "calibration_b1.json") or {}
    n_bin = sum(1 for v in (cal.get("bin_nulls") or {}).values() if v.get("ok")) or 11
    n_run = len(((cal.get("bins") or {}).get("run_pool_nulls")) or []) or 50
    est = estimate(tm, n_bin=n_bin, n_pool_run=n_run)
    est["worst"] = estimate(tm, n_bin=n_bin, n_pool_run=n_run, worst=True)
    write_json(R / "plan_estimate_b1.json", est)
    log("plan_b1", f"estimate: {', '.join(f'{k} {v:.2f} h' for k, v in est['hours'].items())}; total "
        f"{est['total_hours']:.2f} GPU-h (${est['total_dollars']:.2f}); wall clock {est['wall_clock_hours']:.2f} h")
    return est
