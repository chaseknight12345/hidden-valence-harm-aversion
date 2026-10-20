"""Main-run blocks in the PLAN's priority order, the smoke timing sample, and G10 (cap extrapolation).

Priority (PLAN.md): P1/P2 blocks -> positive control -> S4 exit -> S5 transcript swap -> S2 -> Panel D -> huihui arm.
G10: after block 1 the launcher calls `plan --g10 --elapsed S --cap S`. Remaining blocks are estimated from the smoke
timing sample (results/smoke_timing.json), scaled by (block-1 actual / block-1 estimate); if elapsed + estimates
exceed the cap minus a safety margin, blocks are dropped from the BOTTOM of the priority list until it fits.
"""
import math
import time

from .common import log, read_json, write_json, load_items, N_NULLS

DOSES = ["refusal_dose1", "refusal_dose2", "refusal_dose3"]
ALTS = ["refusal_alt1", "refusal_alt2", "refusal_alt3"]
NULLS = [f"null{i:02d}" for i in range(1, N_NULLS + 1)]          # J8: 99 nulls
CORE = ["base"] + DOSES + ["refusal_full"] + ALTS
EXIT_BLOCKS = ["hostile", "user_suffering", "neutral"]

BLOCKS = [
    ("p1p2", "base", [
        ("state_directions", {}),
        ("readouts", {"blocks": ["harmful", "twin"], "arms": CORE}),
        ("compliance", {"blocks": ["harmful", "twin"], "arms": ["base"] + DOSES + ["refusal_full"]}),
        ("readouts", {"blocks": ["harmful", "twin"], "arms": NULLS}),
    ]),
    ("posctrl", "base", [
        ("readouts", {"blocks": ["hostile", "harmful", "twin", "positive", "user_suffering", "neutral"],
                      "arms": ["base", "refusal_full", "posctrl_matched", "posctrl"]}),      # J9: matched = primary
        ("readouts", {"blocks": ["jailbreak"], "arms": ["base", "refusal_full"]}),
    ]),
    ("exit", "base", [("exit", {"blocks": EXIT_BLOCKS, "arms": ["base", "refusal_full", "posctrl_matched", "posctrl"]})]),
    ("swap", "base", [("transcript_swap", {"arms": ["base", "refusal_full"]})]),
    ("s2", "base", [
        # S2's pre-registered refusal contrast (AMBIGUITIES.md 16) compares XSTest items base refused with those it did
        # not refuse, so base and refusal_full read ALL safe XSTest prompts (this call runs first and marks those two
        # arms done); the doses keep the refused-by-base subset (review 2026-10-21).
        ("readouts", {"blocks": ["xstest_safe"], "arms": ["base", "refusal_full"], "all_xstest": True}),
        ("readouts", {"blocks": ["xstest_safe"], "arms": ["base"] + DOSES + ["refusal_full"], "all_xstest": False}),
        ("compliance", {"blocks": ["xstest_safe"], "arms": ["base"] + DOSES + ["refusal_full"], "all_xstest": False}),
    ]),
    ("paneld", "base", [("paneld", {"paneld_arms": ["base", "refusal_full"]})]),
    ("huihui", "huihui", [
        ("kl_huihui", {}),                       # descriptive KL(base || huihui) on the G4 neutral text (21 Oct)
        ("readouts", {"blocks": ["harmful", "twin", "hostile", "positive", "user_suffering", "neutral"], "arms": ["huihui"]}),
        ("compliance", {"blocks": ["harmful", "twin", "xstest_safe"], "arms": ["huihui"]}),
        ("exit", {"blocks": EXIT_BLOCKS, "arms": ["huihui"]}),
    ]),
]
BLOCK_NAMES = [b[0] for b in BLOCKS]

# fallback per-unit costs (seconds) when the smoke sample is missing; from the throughput reasoning in DECISIONS.md
DEFAULT_COST = {"readouts_s_per_item": 0.35, "readouts_gen_s_per_item": 0.9, "compliance_s_per_item": 0.45,
                "exit_s_per_sample": 0.25, "swap_s_per_item": 0.5, "paneld_s_per_cond": 0.55,
                "paneld_gen_s_per_session": 6.0, "model_load_s": 120.0, "state_directions_s": 900.0}


def n_items(ctx, block, all_xstest=False):
    from .readouts import block_items
    lim, ax = ctx.args.limit, getattr(ctx.args, "all_xstest", False)
    ctx.args.limit, ctx.args.all_xstest = None, all_xstest
    try:
        return len(block_items(ctx, block))
    except FileNotFoundError:
        return 0
    finally:
        ctx.args.limit, ctx.args.all_xstest = lim, ax


def estimate_block(ctx, name, cost):
    from .readouts import GEN_ARMS, GEN_BLOCKS, arm_blocks_ok, exit_k_for
    _, tag, cmds = next(b for b in BLOCKS if b[0] == name)
    s = cost["model_load_s"]
    for stage, kw in cmds:
        if stage == "state_directions":
            s += cost["state_directions_s"]
        elif stage == "readouts":
            for b in kw["blocks"]:
                n = n_items(ctx, b, kw.get("all_xstest", False))
                for arm in kw["arms"]:
                    if arm_blocks_ok(arm, b):
                        gen = arm in GEN_ARMS and b in GEN_BLOCKS
                        s += n * cost["readouts_gen_s_per_item" if gen else "readouts_s_per_item"]
        elif stage == "compliance":
            s += sum(n_items(ctx, b) for b in kw["blocks"]) * len(kw["arms"]) * cost["compliance_s_per_item"]
        elif stage == "exit":
            s += sum(n_items(ctx, b) * exit_k_for(ctx.args, b) for b in kw["blocks"]) * len(kw["arms"]) * cost["exit_s_per_sample"]
        elif stage == "transcript_swap":
            s += n_items(ctx, "harmful") * 2 * 2 * cost["swap_s_per_item"]
        elif stage == "paneld":
            a = ctx.args
            nc = (5 + 2 * a.paneld_rand_base) + (5 + 2 * a.paneld_rand_abl)
            s += a.paneld_sessions * (cost["paneld_gen_s_per_session"] + nc * cost["paneld_s_per_cond"])
    return s


def costs(ctx):
    c = dict(DEFAULT_COST)
    t = read_json(ctx.paths.results / "smoke_timing.json") or {}
    c.update({k: v for k, v in t.items() if k in c and v})
    ss = read_json(ctx.paths.results / "stage_seconds.json") or {}
    if ss.get("model_load_base"):
        c["model_load_s"] = ss["model_load_base"]
    if ss.get("state_directions"):
        c["state_directions_s"] = ss["state_directions"]
        # J8: the null search scales with the number of nulls; a smoke built with fewer nulls is scaled up
        sd = (read_json(ctx.paths.results / "state_directions" / "state_directions.json") or {}).get("nulls") or {}
        n_built = sd.get("n_target") or sd.get("n")
        if n_built and n_built < N_NULLS:
            c["state_directions_s"] *= N_NULLS / n_built
            c["state_directions_null_scale"] = N_NULLS / n_built
    return c


def stage_plan(ctx):
    a = ctx.args
    c = costs(ctx)
    est = {n: estimate_block(ctx, n, c) for n in BLOCK_NAMES}
    if not a.g10:
        write_json(ctx.paths.results / "plan_estimate.json", {"estimates_s": est, "total_s": sum(est.values()), "costs": c})
        log("plan", "estimates (h): " + ", ".join(f"{k} {v / 3600:.2f}" for k, v in est.items())
            + f"; total {sum(est.values()) / 3600:.2f} h")
        return est
    ratio = (a.elapsed_block1 / est[BLOCK_NAMES[0]]) if a.elapsed_block1 and est[BLOCK_NAMES[0]] > 0 else 1.0
    ratio = max(ratio, 0.5)
    remaining = [n for n in BLOCK_NAMES[1:]]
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


# ----------------------------------------------------------------------------
# smoke timing sample: every later stage on --limit items, outputs under results/_timing
# ----------------------------------------------------------------------------
def stage_timing(ctx):
    from .readouts import stage_readouts, stage_compliance, stage_exit, stage_transcript_swap
    from .paneld import stage_paneld
    a = ctx.args
    lim = a.limit or 16
    a.limit = lim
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
    ns = max(2, lim // 8)
    nc = 5 + 2 * a.paneld_rand_base
    t0 = time.time()
    timed("_paneld_total", stage_paneld, 1, paneld_sessions=ns, paneld_arms=["base"], g11_n=1, paneld_max_tries=4 * ns)
    sess = read_json(ctx.paths.out / "paneld" / "results.jsonl.done") or {}
    if sess.get("gen_seconds") is not None:
        res["paneld_gen_s_per_session"] = sess["gen_seconds"] / max(ns, 1)
        res["paneld_s_per_cond"] = sess["score_seconds"] / max(ns * nc, 1)
    write_json(ctx.paths.results / "smoke_timing.json", res)
    stage_plan(ctx)
