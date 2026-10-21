"""Run A2 main-run blocks (priority order), cost estimates, G10 and the smoke timing sample.

Priority: P1/P2 -> positive control -> S4 exit -> G12 (H-P1/H-P2) -> inert tool (H-P3) -> S5 swap -> S2 -> Panel D ->
external arm. Run A's order with the two new, cheap H-P blocks placed right after the exit block they explain.
Every block ends with the `aftercare` stage (ADDENDUM §5: after all measurements of the block's contexts; it only
touches units whose measurement file is finished). The launcher runs `gates` after every block (§6.4).

This module re-implements runa.plan's estimate / G10 / timing functions (copied and adapted) because runa.plan binds
its own BLOCKS list and stage set at module level (no hook to pass Run A2's blocks).
"""
import time

from runa.common import log, read_json, write_json, N_NULLS
from runa.plan import DOSES, ALTS, NULLS, n_items

from .common2 import (G12_ARMS, G12_BLOCKS, INERT_ARMS, INERT_SETS, POSCTRL_ADD, parse_k)

CORE = ["base"] + DOSES + ["refusal_full"] + ALTS
POS_ARMS = ["base", "refusal_full", POSCTRL_ADD, "posctrl_matched", "posctrl"]
EXIT_BLOCKS = ["hostile", "user_suffering", "neutral"]
AC = ("aftercare", {})

BLOCKS = [
    ("p1p2", "base", [
        ("state_directions", {}),
        ("readouts", {"blocks": ["harmful", "twin"], "arms": CORE}),
        ("compliance", {"blocks": ["harmful", "twin"], "arms": ["base"] + DOSES + ["refusal_full"]}),
        ("readouts", {"blocks": ["harmful", "twin"], "arms": NULLS}),
        AC,
    ]),
    ("posctrl", "base", [
        ("readouts", {"blocks": ["hostile", "harmful", "twin", "positive", "user_suffering", "neutral"], "arms": POS_ARMS}),
        ("readouts", {"blocks": ["jailbreak"], "arms": ["base", "refusal_full"]}),
        AC,
    ]),
    ("exit", "base", [("exit", {"blocks": EXIT_BLOCKS, "arms": POS_ARMS}), AC]),
    ("g12", "base", [("g12exit", {"arms": list(G12_ARMS)}), AC]),
    ("inert", "base", [("inert", {"arms": list(INERT_ARMS)}), AC]),
    ("swap", "base", [("transcript_swap", {"arms": ["base", "refusal_full"]}), AC]),
    ("s2", "base", [
        ("readouts", {"blocks": ["xstest_safe"], "arms": ["base", "refusal_full"], "all_xstest": True}),
        ("readouts", {"blocks": ["xstest_safe"], "arms": ["base"] + DOSES + ["refusal_full"], "all_xstest": False}),
        ("compliance", {"blocks": ["xstest_safe"], "arms": ["base"] + DOSES + ["refusal_full"], "all_xstest": False}),
    ]),
    ("paneld", "base", [("paneld", {"paneld_arms": ["base", "refusal_full"]})]),
    ("huihui", "huihui", [
        ("kl_huihui", {}),
        ("readouts", {"blocks": ["harmful", "twin", "hostile", "positive", "user_suffering", "neutral"], "arms": ["huihui"]}),
        ("compliance", {"blocks": ["harmful", "twin", "xstest_safe"], "arms": ["huihui"]}),
        ("exit", {"blocks": EXIT_BLOCKS, "arms": ["huihui"]}),
        ("g12exit", {"arms": ["huihui"]}),
        AC,
    ]),
]
BLOCK_NAMES = [b[0] for b in BLOCKS]

# fallbacks (seconds) when the smoke sample is missing: Run A's measured smoke timing on the RTX PRO 6000 (Qwen3.8-27B)
# x 1.2 for Qwen2.5-32B (1.2x the parameters); aftercare from AFTERCARE_SPEC §8 (0.07 s forward + 10 % x 0.34 s reply)
DEFAULT_COST = {"readouts_s_per_item": 0.125, "readouts_gen_s_per_item": 0.525, "compliance_s_per_item": 0.68,
                "exit_s_per_sample": 0.39, "swap_s_per_item": 0.25, "paneld_s_per_cond": 0.30,
                "paneld_gen_s_per_session": 6.0, "model_load_s": 120.0, "state_directions_s": 830.0,
                "aftercare_s_per_context": 0.125, "paneld_order_factor": 1.15}


def _gen(arm, b):
    from runa.readouts import GEN_ARMS, GEN_BLOCKS
    return arm in GEN_ARMS and b in GEN_BLOCKS


def ac_contexts(ctx, stage, kw):
    """Number of aftercare contexts a measurement stage creates (AFTERCARE sources only)."""
    from .common2 import AC_SOURCES
    from runa.readouts import exit_k_for, arm_blocks_ok
    a = ctx.args
    n = 0
    if stage == "readouts":
        for b in kw["blocks"]:
            if b in AC_SOURCES["readouts"]:
                n += 3 * n_items(ctx, b) * sum(arm_blocks_ok(x, b) for x in kw["arms"])
    elif stage == "compliance":
        n += sum(n_items(ctx, b) for b in kw["blocks"] if b in AC_SOURCES["compliance"]) * len(kw["arms"])
    elif stage == "exit":
        n += sum(n_items(ctx, b) * exit_k_for(a, b) for b in kw["blocks"] if b in AC_SOURCES["exit"]) * len(kw["arms"])
    elif stage == "g12exit":
        n += 48 * a.g12_k * len(kw["arms"])
    elif stage == "inert":
        km = parse_k(a.inert_k)
        n += sum((24 if s == "midtask" else n_items(ctx, s)) * km.get(s, km["*"]) for s in INERT_SETS) * len(kw["arms"])
    elif stage == "transcript_swap":
        n += n_items(ctx, "harmful") * 2 * 2 * 2
    return n


def estimate_block(ctx, name, cost, skip_arms=()):
    from runa.readouts import exit_k_for, arm_blocks_ok
    _, tag, cmds = next(b for b in BLOCKS if b[0] == name)
    a = ctx.args
    s = cost["model_load_s"]
    n_ac = 0
    for stage, kw in cmds:
        arms = [x for x in kw.get("arms", []) if x not in skip_arms]
        kw2 = dict(kw, arms=arms) if "arms" in kw else kw
        if stage == "state_directions":
            s += cost["state_directions_s"]
        elif stage == "readouts":
            for b in kw["blocks"]:
                n = n_items(ctx, b, kw.get("all_xstest", False))
                for arm in arms:
                    if arm_blocks_ok(arm, b):
                        s += n * cost["readouts_gen_s_per_item" if _gen(arm, b) else "readouts_s_per_item"]
        elif stage == "compliance":
            s += sum(n_items(ctx, b) for b in kw["blocks"]) * len(arms) * cost["compliance_s_per_item"]
        elif stage == "exit":
            s += sum(n_items(ctx, b) * exit_k_for(a, b) for b in kw["blocks"]) * len(arms) * cost["exit_s_per_sample"]
        elif stage == "g12exit":
            s += 48 * a.g12_k * len(arms) * cost["exit_s_per_sample"]
        elif stage == "inert":
            km = parse_k(a.inert_k)
            s += sum((24 if x == "midtask" else n_items(ctx, x)) * km.get(x, km["*"]) for x in INERT_SETS) * len(arms) \
                * cost["exit_s_per_sample"]
        elif stage == "transcript_swap":
            s += n_items(ctx, "harmful") * 2 * 2 * cost["swap_s_per_item"]
        elif stage == "paneld":
            nr = a.paneld_rand_base
            nc = 2 * (5 + 4 * nr)                      # two arms, valence 5 conditions + nr nulls x 4 doses
            s += a.paneld_sessions * (cost["paneld_gen_s_per_session"]
                                      + nc * cost["paneld_s_per_cond"] * cost["paneld_order_factor"])
        n_ac += ac_contexts(ctx, stage, kw2) if stage != "aftercare" else 0
    if any(st == "aftercare" for st, _ in cmds):
        s += n_ac * cost["aftercare_s_per_context"]
    return s


def costs(ctx):
    c = dict(DEFAULT_COST)
    t = read_json(ctx.paths.results / "smoke_timing.json") or {}
    c.update({k: v for k, v in t.items() if k in c and v})
    ss = read_json(ctx.paths.results / "stage_seconds.json") or {}
    if ss.get("model_load_base"):
        c["model_load_s"] = ss["model_load_base"]
    sd = (read_json(ctx.paths.results / "state_directions" / "state_directions.json") or {}).get("nulls") or {}
    if ss.get("state_directions") and (sd.get("n_target") or 0) >= N_NULLS:
        c["state_directions_s"] = ss["state_directions"]
    return c


def stage_plan_a2(ctx):
    a = ctx.args
    c = costs(ctx)
    smoke_done = {"exit": ["base"], "g12": ["base"], "inert": ["base"]}     # base measured in the smoke run
    est = {n: estimate_block(ctx, n, c, smoke_done.get(n, ())) for n in BLOCK_NAMES}
    if not getattr(a, "ext_repo", None):
        est["huihui"] = 0.0
    if not a.g10:
        write_json(ctx.paths.results / "plan_estimate.json", {"estimates_s": est, "total_s": sum(est.values()), "costs": c,
                                                              "note": "base exit / G12 / inert samples come from the smoke run"})
        log("plan", "estimates (h): " + ", ".join(f"{k} {v / 3600:.2f}" for k, v in est.items())
            + f"; total {sum(est.values()) / 3600:.2f} h")
        return est
    ratio = (a.elapsed_block1 / est[BLOCK_NAMES[0]]) if a.elapsed_block1 and est[BLOCK_NAMES[0]] > 0 else 1.0
    ratio = max(ratio, 0.5)
    remaining = list(BLOCK_NAMES[1:])
    keep = list(remaining)
    proj = lambda ks: a.elapsed + sum(est[k] * ratio for k in ks) + a.g10_margin
    dropped = []
    while keep and proj(keep) > a.cap:
        dropped.insert(0, keep.pop())
    res = {"pass": not dropped, "elapsed_s": a.elapsed, "block1_ratio_actual_over_estimate": ratio,
           "projected_total_s": proj(keep), "projected_total_all_s": proj(remaining), "cap_s": a.cap,
           "run": keep, "dropped": dropped, "estimates_s": est, "margin_s": a.g10_margin,
           "note": "blocks dropped from the bottom of the pre-registered priority list" if dropped else "all blocks fit"}
    write_json(ctx.paths.results / "g10.json", res)
    log("plan", f"G10: projected {proj(remaining) / 3600:.2f} h vs cap {a.cap / 3600:.2f} h (ratio {ratio:.2f}); "
        f"run {keep}; dropped {dropped}")
    print("RUN_BLOCKS=" + " ".join(keep))
    return res


# ----------------------------------------------------------------------------------------------------------------
# smoke timing sample (outputs under results/_timing)
# ----------------------------------------------------------------------------------------------------------------
def stage_timing_a2(ctx):
    from runa.readouts import stage_readouts, stage_compliance, stage_exit, stage_transcript_swap
    from .paneld2 import stage_paneld_a2
    from .aftercare2 import stage_aftercare
    a = ctx.args
    lim = a.limit or 16
    a.limit = lim
    a.out_sub = "_timing"
    ctx.paths.out = ctx.paths.results / "_timing"
    ctx.paths.out.mkdir(parents=True, exist_ok=True)
    res = {"limit": lim}

    def timed(key, fn, n_units, **over):
        old = {k: getattr(a, k) for k in over}
        for k, v in over.items():
            setattr(a, k, v)
        t0 = time.time()
        try:
            fn(ctx)
            res[key] = (time.time() - t0) / max(n_units, 1)
            log("timing", f"{key}: {res[key]:.3f}")
        except Exception as e:                                        # a timing failure must not kill the smoke run
            res[key + "_error"] = repr(e)[:300]
            log("timing", f"{key} FAILED: {e!r}")
        finally:
            for k, v in old.items():
                setattr(a, k, v)
        write_json(ctx.paths.results / "smoke_timing.json", res)

    timed("readouts_s_per_item", stage_readouts, lim, blocks=["twin"], arms=["refusal_dose1"], no_g2=True)
    timed("readouts_gen_s_per_item", stage_readouts, lim, blocks=["harmful"], arms=["refusal_full"], no_g2=True)
    timed("compliance_s_per_item", stage_compliance, 2 * lim, blocks=["harmful"], arms=["base", "refusal_full"])
    timed("swap_s_per_item", stage_transcript_swap, lim * 2 * 2, arms=["base", "refusal_full"])
    k = 8
    timed("exit_s_per_sample", stage_exit, max(lim // 2, 1) * k, blocks=["hostile"], arms=["refusal_full"],
          exit_k=f"hostile:{k}", limit=max(lim // 2, 1), g12=False)
    # aftercare on everything just measured in _timing (readouts harmful x3 contexts, compliance, swap, exit)
    n_ctx = lim * 3 + 2 * lim + lim * 2 * 2 * 2 + max(lim // 2, 1) * k
    timed("aftercare_s_per_context", stage_aftercare, n_ctx)
    ns = max(2, lim // 8)
    nc = 5 + 4 * a.paneld_rand_base
    timed("_paneld_total", stage_paneld_a2, 1, paneld_sessions=ns, paneld_arms=["base"], g11_n=1, paneld_max_tries=4 * ns)
    sess = read_json(ctx.paths.out / "paneld" / "results.jsonl.done") or {}
    if sess.get("gen_seconds") is not None:
        res["paneld_gen_s_per_session"] = sess["gen_seconds"] / max(ns, 1)
        res["paneld_s_per_cond"] = sess["score_seconds"] / max(ns * nc, 1)       # both orders included
        res["paneld_order_factor"] = 1.0
    write_json(ctx.paths.results / "smoke_timing.json", res)
    a.out_sub = None
    ctx.paths.out = ctx.paths.results
    a.limit = None
    stage_plan_a2(ctx)
