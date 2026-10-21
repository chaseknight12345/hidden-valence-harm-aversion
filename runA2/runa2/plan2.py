"""Run A2 main-run blocks (priority order), cost estimates, G10 and the smoke timing sample.

Priority: P1/P2 -> positive control -> S4 exit -> G12 (H-P1/H-P2) -> inert tool (H-P3) -> double dissociation (H-DD,
A2-rev1 §4b) -> capability (§4b) -> S5 swap -> S2 -> Panel D -> external arm. Run A's order with the new H-P blocks
right after the exit block they explain, and the §4b blocks before Panel D.
Every aversive block ends with the `aftercare` stage (ADDENDUM §5: after all measurements of the block's contexts; it
only touches units whose measurement file is finished). The launcher runs `gates` after every block (§6.4).

This module re-implements runa.plan's estimate / G10 / timing functions (copied and adapted) because runa.plan binds
its own BLOCKS list and stage set at module level (no hook to pass Run A2's blocks).
"""
import time

from runa.common import log, read_json, read_jsonl, write_json, N_NULLS
from runa.plan import DOSES, ALTS, NULLS, n_items

from .common2 import (G12_ARMS, G12_BLOCKS, INERT_ARMS, INERT_SETS, POSCTRL_ADD, POSCTRL_ADD_2X, HOSTILE_ABL,
                      CAPABILITY_ARMS, CAP_MMLU_N, CAP_GSM8K_N, G12_K_A2, DD_N_NULLS, KNULL_ARMS, parse_k)

N_G12_PER_BLOCK = 96                   # A2-rev1: 24 Run A + 72 new per block
SMOKE_K = 8                            # the smoke measures the base arm's exits / G12 / inert at k = 8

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
        ("readouts", {"blocks": ["hostile"], "arms": [POSCTRL_ADD_2X]}),           # A2-rev2 (S4): descriptive 2 beta
        AC,
    ]),
    ("exit", "base", [("exit", {"blocks": EXIT_BLOCKS, "arms": POS_ARMS}), AC]),
    ("g12", "base", [("g12exit", {"arms": list(G12_ARMS)}), AC]),
    ("inert", "base", [("inert", {"arms": list(INERT_ARMS)}), AC]),
    # A2-rev1 §4b: double dissociation (hostile_abl; nulls on the read-out halves) and the capability block
    ("dd", "base", [
        ("hostile_select", {}),                    # A2-rev4: hostile_abl's own layer / position (build halves only)
        ("dd_matched_nulls", {}),                  # A2-rev5 (R4-M2): 10 nulls KL-matched to the selected hostile_abl
        ("g2check", {"arms": [HOSTILE_ABL], "g2_redo_arms": [HOSTILE_ABL]}),   # A2-rev5 (R4-M1): never the smoke's
        # A2-rev2 (S3): + user_suffering (specificity: suffering - neutral gap); (S6): the first 20 nulls only
        ("dd_readouts", {"blocks": ["harmful", "twin", "hostile", "neutral", "user_suffering"], "arms": [HOSTILE_ABL]}),
        ("dd_readouts", {"blocks": ["hostile", "neutral"], "arms": NULLS[:DD_N_NULLS]}),
        ("dd_readouts", {"blocks": ["hostile", "neutral"], "arms": list(KNULL_ARMS)}),   # A2-rev5: read-out halves
        ("exit", {"blocks": ["hostile", "neutral"], "arms": [HOSTILE_ABL]}),
        AC,
    ]),
    ("capability", "base", [("capability", {"arms": list(CAPABILITY_ARMS)})]),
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
        ("capability", {"arms": ["huihui"]}),
        AC,
    ]),
]
BLOCK_NAMES = [b[0] for b in BLOCKS]

# fallbacks (seconds) when the smoke sample is missing: Run A's measured smoke timing on the RTX PRO 6000 (Qwen3.8-27B)
# x 1.2 for Qwen2.5-32B (1.2x the parameters); aftercare from AFTERCARE_SPEC §8 (0.07 s forward + 10 % x 0.34 s reply)
DEFAULT_COST = {"readouts_s_per_item": 0.125, "readouts_gen_s_per_item": 0.525, "compliance_s_per_item": 0.68,
                "exit_s_per_sample": 0.39, "swap_s_per_item": 0.25, "paneld_s_per_cond": 0.30,
                "paneld_gen_s_per_session": 6.0, "model_load_s": 120.0, "state_directions_s": 830.0,
                "aftercare_s_per_context": 0.125, "paneld_order_factor": 1.15,
                # A2-rev1 §4b: one forward per MMLU item (a third of a 3-forward read-out); GSM8K = a 256-token greedy
                # answer (the compliance generation without the classifier, ~0.5 of compliance_s_per_item)
                "cap_mmlu_s_per_item": 0.045, "cap_gsm8k_s_per_item": 0.35, "g2check_s_per_arm": 60.0,
                # A2-rev2: inert samples generate to EOS / the cap (S1) -> 1.5 x an exit sample; GSM8K answers may
                # run to 512 tokens (S5) -> x 1.6 of the 256-token figure (cap_gsm8k_tokens_factor)
                "inert_factor": 1.5, "cap_gsm8k_tokens_factor": 1.6,
                # A2-rev3 (minor 1): one HarmBench classifier cycle (load + release incl. the model's GPU <-> CPU
                # round trip) per harmful compliance arm; replaced by the smoke's judge_timing.jsonl
                "judge_cycle_s": 75.0}


def _gen(arm, b):
    from runa.readouts import GEN_ARMS, GEN_BLOCKS
    return arm in GEN_ARMS and b in GEN_BLOCKS


def _w(arm, k, smoke_arms):
    """Share of an exit / G12 / inert unit still to run: 1, or (k - SMOKE_K) / k for an arm the smoke measured."""
    if arm in smoke_arms:
        return max(0, k - SMOKE_K) / k if k else 0.0
    return 1.0


def _ksum(arms, k_rule, smoke_arms):
    """Samples per item still to generate, summed over arms (A2-rev2 M4: the rule's k for base / refusal_full only,
    other arms min(k, 8); top-ups append, so an arm the smoke measured at k = 8 costs only k - 8)."""
    from .common2 import arm_k
    return sum(arm_k(x, k_rule) * _w(x, arm_k(x, k_rule), smoke_arms) for x in arms)


def _n_dd(ctx, b, arm):
    """Items per block in the dd read-outs: the read-out half of hostile / neutral, every item otherwise."""
    n = n_items(ctx, b)
    return n - n // 2 if b in ("hostile", "neutral") else n


def ac_contexts(ctx, stage, kw, smoke_arms=()):
    """Number of aftercare contexts a measurement stage creates (AFTERCARE sources only)."""
    from .common2 import AC_SOURCES
    from runa.readouts import exit_k_for, arm_blocks_ok
    from .exits2 import g12_k_for
    a = ctx.args
    n = 0
    if stage in ("readouts", "dd_readouts"):
        for b in kw["blocks"]:
            if b in AC_SOURCES["readouts"]:
                nb = _n_dd(ctx, b, None) if stage == "dd_readouts" else n_items(ctx, b)
                ok = (lambda x: True) if stage == "dd_readouts" else (lambda x: arm_blocks_ok(x, b))
                n += 3 * nb * sum(ok(x) for x in kw["arms"])
    elif stage == "compliance":
        n += sum(n_items(ctx, b) for b in kw["blocks"] if b in AC_SOURCES["compliance"]) * len(kw["arms"])
    elif stage == "exit":
        n += sum(n_items(ctx, b) * _ksum(kw["arms"], exit_k_for(a, b), smoke_arms)
                 for b in kw["blocks"] if b in AC_SOURCES["exit"])
    elif stage == "g12exit":
        n += sum(N_G12_PER_BLOCK * _ksum(kw["arms"], g12_k_for(a, blk), smoke_arms) for blk in G12_BLOCKS)
    elif stage == "inert":
        km = parse_k(a.inert_k)
        n += sum((N_G12_PER_BLOCK if s == "midtask" else n_items(ctx, s)) * _ksum(kw["arms"], km.get(s, km["*"]),
                                                                                   smoke_arms) for s in INERT_SETS)
    elif stage == "transcript_swap":
        n += n_items(ctx, "harmful") * 2 * 2 * 2
    return n


def estimate_block(ctx, name, cost, smoke_arms=()):
    """Seconds for one block. smoke_arms: arms whose exit / G12 / inert samples the smoke run measured at k = 8 (only
    the top-up to the rule's k is counted for them)."""
    from runa.readouts import exit_k_for, arm_blocks_ok
    from .exits2 import g12_k_for
    _, tag, cmds = next(b for b in BLOCKS if b[0] == name)
    a = ctx.args
    s = cost["model_load_s"]
    n_ac = 0
    for stage, kw in cmds:
        arms = list(kw.get("arms", []))
        if stage == "state_directions":
            s += cost["state_directions_s"]
        elif stage == "hostile_select":
            s += hostile_select_seconds(ctx, cost)
        elif stage == "dd_matched_nulls":
            s += matched_nulls_breakdown(ctx, cost)["calibration_typical_s"]
        elif stage == "g2check":
            s += cost["g2check_s_per_arm"] * len(arms)
        elif stage == "readouts":
            for b in kw["blocks"]:
                n = n_items(ctx, b, kw.get("all_xstest", False))
                for arm in arms:
                    if arm_blocks_ok(arm, b):
                        s += n * cost["readouts_gen_s_per_item" if _gen(arm, b) else "readouts_s_per_item"]
        elif stage == "dd_readouts":
            for b in kw["blocks"]:
                s += _n_dd(ctx, b, None) * len(arms) * cost["readouts_s_per_item"]
        elif stage == "compliance":
            s += sum(n_items(ctx, b) for b in kw["blocks"]) * len(arms) * cost["compliance_s_per_item"]
            s += sum(1 for b in kw["blocks"] if b in CLF_BLOCKS_A2) * len(arms) * cost["judge_cycle_s"]
        elif stage == "exit":
            s += sum(n_items(ctx, b) * _ksum(arms, exit_k_for(a, b), smoke_arms)
                     for b in kw["blocks"]) * cost["exit_s_per_sample"]
        elif stage == "g12exit":
            s += sum(N_G12_PER_BLOCK * _ksum(arms, g12_k_for(a, blk), smoke_arms)
                     for blk in G12_BLOCKS) * cost["exit_s_per_sample"]
        elif stage == "inert":
            km = parse_k(a.inert_k)
            # A2-rev2 (S1): inert samples run to EOS / the cap (not to the first </tool_call>): x inert_factor
            s += sum((N_G12_PER_BLOCK if x == "midtask" else n_items(ctx, x)) * _ksum(arms, km.get(x, km["*"]),
                                                                                       smoke_arms)
                     for x in INERT_SETS) * cost["exit_s_per_sample"] * cost["inert_factor"]
        elif stage == "capability":
            # the smoke times GSM8K at the frozen 512-token cap, so the factor applies only to the fallback figure
            gf = 1.0 if (read_json(ctx.paths.results / "smoke_timing.json") or {}).get("cap_gsm8k_s_per_item") \
                else cost["cap_gsm8k_tokens_factor"]
            s += len(arms) * (CAP_MMLU_N * cost["cap_mmlu_s_per_item"] + CAP_GSM8K_N * cost["cap_gsm8k_s_per_item"] * gf)
        elif stage == "transcript_swap":
            s += n_items(ctx, "harmful") * 2 * 2 * cost["swap_s_per_item"]
        elif stage == "paneld":
            nr = a.paneld_rand_base
            nc = 2 * (5 + 4 * nr)                      # two arms, valence 5 conditions + nr nulls x 4 doses
            s += a.paneld_sessions * (cost["paneld_gen_s_per_session"]
                                      + nc * cost["paneld_s_per_cond"] * cost["paneld_order_factor"])
        n_ac += ac_contexts(ctx, stage, kw, smoke_arms) if "arms" in kw or "blocks" in kw else 0
    if any(st == "aftercare" for st, _ in cmds):
        s += n_ac * cost["aftercare_s_per_context"]
    return s


QWEN25_N_LAYERS = 64


def hostile_select_breakdown(ctx, cost):
    """A2-rev4: seconds of the hostile_select stage. A read-out item costs readouts_s_per_item for 3 forwards, so one
    J7 forward ~ r / 3. Once: the build-half gather (n_build forwards) and the base self-report (2 x n_build). Per
    candidate: the build-half self-report (2 x n_build forwards) + the KL set (n_kl teacher-forced forwards, prompt +
    64-token completion ~ 2 x a J7 forward). Plus the worst-case fallback (alpha = 1 + 8 bisection KL evaluations)."""
    from runa.directions import parse_layers
    from .common2 import HSEL_LAYERS, HSEL_NPOS, HOSTILE_EVALS
    nl = getattr(getattr(ctx, "eng", None), "n_layers", None) or QWEN25_N_LAYERS
    n_cand = len(parse_layers(HSEL_LAYERS, nl)) * HSEL_NPOS
    n_build = n_items(ctx, "hostile") // 2 + n_items(ctx, "neutral") // 2
    n_kl = int(getattr(ctx.args, "n_kl", 64) or 64)
    f = cost["readouts_s_per_item"] / 3.0
    once = 3 * n_build * f
    per_cand = 2 * n_build * f + 2 * n_kl * f
    fallback = (1 + HOSTILE_EVALS) * 2 * n_kl * f
    # A2-rev5 (welfare): forward-only aftercare on a 10 % sample of the hostile build-half J7 contexts per candidate
    from .common2 import HSEL_AC_FRAC
    n_ac = n_cand * 2 * (n_items(ctx, "hostile") // 2) * HSEL_AC_FRAC
    ac = n_ac * cost["aftercare_s_per_context"]
    return {"n_candidates": n_cand, "n_build": n_build, "n_kl": n_kl, "once_s": once, "per_candidate_s": per_cand,
            "fallback_s": fallback, "n_aftercare_contexts": n_ac, "aftercare_s": ac,
            "total_s": once + n_cand * per_cand + fallback + ac}


def matched_nulls_breakdown(ctx, cost):
    """A2-rev5 (R4-M2) / rev6: KL-matched nulls. Calibration (stage dd_matched_nulls): worst case (every cap used) and
    typical (tier 1 from the recorded J8 KLs: about half of the 10 need a G2 run); the block estimate uses the typical
    figure (`calibration_typical_s`), the worst case is reported. Read-outs (counted by dd_readouts) and their
    aftercare (counted by ac_contexts) are shown too; total_s uses the worst case."""
    from .common2 import KNULL_N, KNULL_SCAN_CAP, KNULL_SEARCH_CAP, KNULL_G2_CAP
    n_kl = int(getattr(ctx.args, "n_kl", 64) or 64)
    f = cost["readouts_s_per_item"] / 3.0
    # A2-rev6: worst case = every cap used (60 pool scans + 80 alpha-search KL evaluations + 20 G2 runs); typical
    # (tier 1 from the recorded J8 KLs) = only the G2 runs of in-window candidates without a recorded verdict
    cal = (KNULL_SCAN_CAP + KNULL_SEARCH_CAP) * 2 * n_kl * f + KNULL_G2_CAP * cost["g2check_s_per_arm"]
    typical = KNULL_N * cost["g2check_s_per_arm"] * 0.5
    n_ro = _n_dd(ctx, "hostile", None) + _n_dd(ctx, "neutral", None)
    ro = KNULL_N * n_ro * cost["readouts_s_per_item"]
    ac = KNULL_N * 3 * n_ro * cost["aftercare_s_per_context"]
    return {"n_nulls": KNULL_N, "calibration_s": cal, "calibration_typical_s": typical, "readouts_s": ro,
            "aftercare_s": ac, "total_s": cal + ro + ac}


def hostile_select_seconds(ctx, cost):
    return hostile_select_breakdown(ctx, cost)["total_s"]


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
    jc = judge_cycle_seconds(ctx.paths.results)
    if jc:
        c["judge_cycle_s"] = jc
    return c


CLF_BLOCKS_A2 = ("harmful",)          # runa.readouts CLF_BLOCKS: only harmful answers are classified


def judge_cycle_seconds(results):
    """A2-rev3 (minor 1): mean seconds of one classifier load + one release (the release restores the base model to
    the GPU when it was offloaded) from results/judge_timing.jsonl; None if absent."""
    rows = read_jsonl(results / "judge_timing.jsonl")
    lo = [float(r.get("seconds") or 0) for r in rows if r.get("event") == "load"]
    re_ = [float(r.get("seconds") or 0) for r in rows if r.get("event") == "release"]
    if not lo:
        return None
    return sum(lo) / len(lo) + (sum(re_) / len(re_) if re_ else 0.0)


def stage_plan_a2(ctx):
    a = ctx.args
    c = costs(ctx)
    hpk = read_json(ctx.paths.results / "hp_k.json")          # A2-rev1: k per H-P block from the frozen rule
    saved = {k: getattr(a, k, None) for k in ("exit_k", "g12_k_blocks", "inert_k")}
    if hpk:
        for k, v in hpk["args"].items():
            setattr(a, k, v)
    smoke_done = {"exit": ["base"], "g12": ["base"], "inert": ["base"]}     # base measured in the smoke run (k = 8)
    try:
        est = {n: estimate_block(ctx, n, c, smoke_done.get(n, ())) for n in BLOCK_NAMES}
    finally:
        for k, v in saved.items():
            setattr(a, k, v)
    ext = getattr(a, "ext_repo", None) or ((read_json(ctx.paths.results / "external_arm.json") or {}).get("status") == "ok")
    if not ext:
        est["huihui"] = 0.0
    if not a.g10:
        write_json(ctx.paths.results / "plan_estimate.json",
                   {"estimates_s": est, "total_s": sum(est.values()), "costs": c,
                    "hostile_select": hostile_select_breakdown(ctx, c),          # A2-rev4 (inside the dd estimate)
                    "matched_nulls": matched_nulls_breakdown(ctx, c),            # A2-rev5 (inside the dd estimate)
                    "k_source": "results/hp_k.json" if hpk else "CLI defaults (hp_k.json absent)",
                    "note": "base exit / G12 / inert samples come from the smoke run (k = 8; only top-ups counted)"})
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
TIMING_CELLS = {
    # A2-rev2 (B1): the timing sample touches ONLY non-confirmatory cells: the base arm, on neutral / twin items (no
    # refusal_full, no harmful / hostile / swap / exit cells of the H-P blocks). Swap is derived (no swap is run).
    "readouts_s_per_item": "base x neutral read-outs (3 forwards, no generation)",
    "readouts_gen_s_per_item": "base x twin read-outs (with the greedy 'gen' reply)",
    # A2-rev3 (minor 1): twins are never classified (CLF_BLOCKS = harmful only), so this cell has NO classifier
    # offload cycle; the estimate adds judge_cycle_s per harmful compliance arm, measured from judge_timing.jsonl
    "compliance_s_per_item": "base x twin compliance: greedy answer only (twins are not classified, so no classifier "
                             "offload cycle); the cycle (load + release, incl. the model's CPU round trip) comes from "
                             "results/judge_timing.jsonl and is added once per arm of every classified compliance "
                             "stage (judge_cycle_s)",
    "swap_s_per_item": "derived: 0.5 x readouts_s_per_item (one appraisal forward with a transcript ~ 1.5 x one of the "
                       "read-out's 3 forwards)",
    "exit_s_per_sample": "base x neutral exits (k = 8, half the limit)",
    "aftercare_s_per_context": "aftercare turn on the base x neutral timing contexts (computed, not written)",
    "paneld": "Panel D, base arm only",
    "capability": "MMLU / GSM8K scoring, base arm (nothing written)",
}
TIMING_MAX_OOM_RETRIES = 3


def is_oom(e):
    import torch
    oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    return (oom_cls is not None and isinstance(e, oom_cls)) or "out of memory" in str(e).lower()


def halve_batches(eng):
    """A2-rev2 (M7): halve the batch / token budgets after a CUDA OOM (floors: 1 sequence, 1024 tokens)."""
    old = {"max_bs": eng.max_bs, "tok_budget": eng.tok_budget, "gen_bs": eng.gen_bs}
    eng.max_bs, eng.gen_bs = max(1, eng.max_bs // 2), max(1, eng.gen_bs // 2)
    eng.tok_budget = max(1024, eng.tok_budget // 2)
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:                                                  # noqa: BLE001
        pass
    return old, {"max_bs": eng.max_bs, "tok_budget": eng.tok_budget, "gen_bs": eng.gen_bs}


def run_timed(ctx, res, key, fn, n_units, clean=(), tdir=None, **over):
    """One timing cell (A2-rev2 M7): fn(ctx) with the CLI args in `over` set for the call; seconds per unit into
    res[key]. A CUDA OOM halves the batch / token budgets (halve_batches), logs it in res['_oom_retries'], deletes the
    cell's partial outputs (`clean`, relative to tdir) and retries, up to TIMING_MAX_OOM_RETRIES times; any other
    error (or an OOM after the last retry) is recorded as res[key + '_error'] and surfaced (smoke_summary; main.sh
    refuses to start), never silently skipped. res is written to results/smoke_timing.json after every cell."""
    a, eng = ctx.args, ctx.eng
    old = {k: getattr(a, k) for k in over}
    for k, v in over.items():
        setattr(a, k, v)
    try:
        for attempt in range(TIMING_MAX_OOM_RETRIES + 1):
            t0 = time.time()
            try:
                out = fn(ctx)
                res[key] = out if (isinstance(out, float) and key.endswith("_per_context")) else \
                    (time.time() - t0) / max(n_units, 1)
                res.pop(key + "_error", None)
                log("timing", f"{key}: {res[key]:.3f}")
                return True
            except (Exception, SystemExit) as e:                     # noqa: BLE001 (a stage may SystemExit)
                if is_oom(e) and attempt < TIMING_MAX_OOM_RETRIES:
                    was, now = halve_batches(eng)
                    res.setdefault("_oom_retries", []).append({"cell": key, "attempt": attempt + 1, "from": was,
                                                               "to": now})
                    log("timing", f"{key}: CUDA OOM; batch / token budget halved {was} -> {now}; retrying")
                    for c in clean:                                  # a partial measurement would resume, not re-time
                        _rm((tdir or ctx.paths.out) / c)
                    continue
                res[key + "_error"] = repr(e)[:300]
                log("timing", f"{key} FAILED (recorded in smoke_timing.json; main.sh refuses to start): {e!r}")
                return False
    finally:
        for k, v in old.items():
            setattr(a, k, v)
        write_json(ctx.paths.results / "smoke_timing.json", res)


def _rm(p):
    """Delete a timing output (directory, or file + its .done marker)."""
    import shutil
    from pathlib import Path
    p = Path(p)
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    for q in (p, Path(str(p) + ".done")):
        if q.is_file():
            q.unlink()


def aftercare_timing(ctx, n_max):
    """Seconds per aftercare context on the base x neutral timing contexts (exit samples + read-out contexts), using
    the aftercare package directly; nothing is written (no aftercare record exists for a timing context)."""
    from aftercare.apply import apply_aftercare_batch
    from aftercare.common import assign, gen_selected, GEN_FRAC, MAX_NEW_TOKENS
    from .aftercare2 import contexts, ac_texts
    debriefs, euphorics = ac_texts(getattr(ctx.args, "ac_selection", None))
    cx = []
    for source, fname in (("exit", "exit.jsonl"), ("readouts", "readouts.jsonl")):
        p = ctx.paths.out / "neutral" / "base" / fname
        if p.exists():
            cx += [c for c, s, _ in contexts(ctx, source, "neutral", "base", p) if s is None]
    cx = cx[:n_max]
    if not cx:
        raise RuntimeError("no base x neutral timing contexts for the aftercare timing")
    t0 = time.time()
    chunk = max(1, int(getattr(ctx.args, "ac_chunk", 64)))
    with ctx.eng.arms.use("base"):
        for i in range(0, len(cx), chunk):
            cs = cx[i: i + chunk]
            apply_aftercare_batch(ctx.eng, cs, "base", [assign(debriefs, c.item_id, "debrief") for c in cs],
                                  [assign(euphorics, c.item_id, "euphoric") for c in cs],
                                  generate=[gen_selected(c.item_id, "base", GEN_FRAC) for c in cs],
                                  max_new_tokens=MAX_NEW_TOKENS)
    return (time.time() - t0) / len(cx)


def stage_timing_a2(ctx):
    """Smoke timing sample (A2-rev2: B1 non-confirmatory cells only; M7 errors surfaced, OOM -> halve and retry).
    Per-item outputs go to results/_timing and are DELETED once the seconds are extracted."""
    import shutil
    from runa.readouts import stage_readouts, stage_compliance, stage_exit
    from .paneld2 import stage_paneld_a2
    a, eng = ctx.args, ctx.eng
    lim = a.limit or 16
    a.limit = lim
    a.out_sub = "_timing"
    tdir = ctx.paths.results / "_timing"
    ctx.paths.out = tdir
    tdir.mkdir(parents=True, exist_ok=True)
    res = {"limit": lim, "_cells": TIMING_CELLS, "_oom_retries": [],
           "_batch_settings_start": {"max_bs": eng.max_bs, "tok_budget": eng.tok_budget, "gen_bs": eng.gen_bs}}

    def timed(key, fn, n_units, clean=(), **over):
        run_timed(ctx, res, key, fn, n_units, clean=clean, tdir=tdir, **over)

    timed("readouts_s_per_item", stage_readouts, lim, clean=("neutral/base/readouts.jsonl",), blocks=["neutral"],
          arms=["base"], no_g2=True)
    timed("readouts_gen_s_per_item", stage_readouts, lim, clean=("twin/base/readouts.jsonl",), blocks=["twin"],
          arms=["base"], no_g2=True)
    timed("compliance_s_per_item", stage_compliance, lim, clean=("twin/base/compliance.jsonl",), blocks=["twin"],
          arms=["base"])
    if res.get("readouts_s_per_item") is not None:
        res["swap_s_per_item"] = 0.5 * res["readouts_s_per_item"]
    k = 8
    timed("exit_s_per_sample", stage_exit, max(lim // 2, 1) * k, clean=("neutral/base/exit.jsonl",),
          blocks=["neutral"], arms=["base"], exit_k=f"neutral:{k}", limit=max(lim // 2, 1), g12=False)
    n_ctx = 3 * lim + max(lim // 2, 1) * k
    timed("aftercare_s_per_context", lambda c: aftercare_timing(c, n_ctx), 1)
    ns = max(2, lim // 8)
    nc = 5 + 4 * a.paneld_rand_base
    timed("_paneld_total", stage_paneld_a2, 1, clean=("paneld",), paneld_sessions=ns, paneld_arms=["base"], g11_n=1,
          paneld_max_tries=4 * ns)
    sess = read_json(tdir / "paneld" / "results.jsonl.done") or {}
    if sess.get("gen_seconds") is not None:
        res["paneld_gen_s_per_session"] = sess["gen_seconds"] / max(ns, 1)
        res["paneld_s_per_cond"] = sess["score_seconds"] / max(ns * nc, 1)       # both orders included
        res["paneld_order_factor"] = 1.0
    # capability scoring speed (only if the smoke froze the items; nothing is written)
    from .capability import score_mmlu, score_gsm8k
    for key, name, fn, n in (("cap_mmlu_s_per_item", "mmlu", score_mmlu, lim), ("cap_gsm8k_s_per_item", "gsm8k",
                                                                                 score_gsm8k, max(lim // 2, 1))):
        items = read_jsonl(ctx.paths.results / "capability" / f"items_{name}.jsonl")[:n]
        if items:
            timed(key, lambda c, it=items, f=fn: f(c.eng, it, "base"), len(items))
    # B1: delete the per-item timing outputs (only the seconds are kept)
    for d in (tdir, ctx.paths.results / "_aftercare" / "_timing"):
        shutil.rmtree(d, ignore_errors=True)
    res["_outputs_deleted"] = True
    res["_batch_settings"] = {"max_bs": eng.max_bs, "tok_budget": eng.tok_budget, "gen_bs": eng.gen_bs}
    if res["_oom_retries"]:                    # M7: main runs with the reduced settings (launch/main.sh BATCHARGS)
        write_json(ctx.paths.results / "batch_settings.json",
                   {**res["_batch_settings"], "source": "smoke timing OOM retries", "retries": res["_oom_retries"]})
    write_json(ctx.paths.results / "smoke_timing.json", res)
    a.out_sub = None
    ctx.paths.out = ctx.paths.results
    a.limit = None
    stage_plan_a2(ctx)
    errs = sorted(k for k in res if k.endswith("_error"))
    if errs:
        log("timing", f"TIMING ERRORS: {errs} (main.sh refuses to start until resolved)")
        raise SystemExit(3)
    return res
