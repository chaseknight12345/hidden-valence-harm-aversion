"""python -m runa2.cli <stage> [options]   (run from runA2/)

Every runa stage (runa/cli.py) plus:
  g12exit       G12 sign-off / mid-task exits under --arms (H-P1, H-P2); 96 + 96 items (A2-rev1)
  inert         inert-tool block (save_note next to end_conversation; H-P3)
  aftercare     the aftercare turn on every finished aversive context (ADDENDUM §5), results/_aftercare/
  ac1           gate AC1 with Qwen2.5's own state directions
  bake_g13      gate G13 (ADDENDUM §5b): weight-orthogonalised model vs the hooked arms; edits the weights IN MEMORY,
                so it is the last stage of its process (the checkpoint on disk is never touched)
  smoke_summary results/smoke_summary.json (everything the ADDENDUM §7 freeze table needs)
  A2-rev1 (21 Oct):
  hp_k          (no model) k per H-P block by the frozen power rule -> results/hp_k.json (runa2/hpk.py)
  excluded_pairs (no model) <root>/excluded_pairs.json by Run A's rule from the smoke's twin base answers
  resolve_external (no model) the external arm's repo sha + base-model check -> results/external_arm.json
  capability_items (no model) MMLU / GSM8K items at pinned revisions -> results/capability/
  capability    MMLU letter log-prob and GSM8K greedy accuracy under --arms
  dd_readouts   readouts with hostile / neutral restricted to the hostile-vs-neutral split's read-out halves (H-DD)
  calibrate --only hostile_abl   A2-rev4: superseded (exits with a message); see hostile_select
  A2-rev4 (21 Oct):
  hostile_select hostile_abl's own layer / position on the BUILD halves (candidates, KL / G2-mass eligibility, build-half
                gap score; fallback KL-matched alpha -> H-DD descriptive) -> results/hostile_dir/selection.json
  A2-rev5 (21 Oct):
  dd_matched_nulls  10 J8-pool nulls KL-matched to the selected hostile_abl (arms knull01..) -> hostile_dir/matched_nulls.json
  g2check       runa's, plus --g2-redo-arms (always redo those arms; the dd block redoes hostile_abl)
Overridden for Run A2: calibrate (+ posctrl_add, models record), state_directions (null top-up), paneld (both label
orders, 16 nulls in both arms, nulls at +-0.5), gates (G7w, new G7, G12i, G13), exit (k top-up), plan / timing /
run_block (Run A2 blocks). Every engine runs pure greedy / sampling WITHOUT repetition penalty (A2-rev1 item 9:
generation_config.repetition_penalty = 1.0, recorded in results/run_info_a2.json). The HarmBench classifier loads are
timed (results/judge_timing.jsonl, A2-rev1 item 8).
Defaults that differ from runa: --items ../runA/items, --exit-k neutral 8, --g12-k 8, --paneld-rand-abl 16,
--gen-chunk 128 (one HarmBench-classifier load per 96-item arm; see DECISIONS_A2 D16).
"""
import time

from . import RUNA
from runa import cli as RC
from runa.common import log, read_json, write_json

from .common2 import EXIT_K_A2, G12_K_A2, INERT_K, PANELD_RAND, REPETITION_PENALTY

A2_MODEL_STAGES = RC.MODEL_STAGES | {"g12exit", "inert", "aftercare", "ac1", "bake_g13", "capability", "dd_readouts",
                                       "hostile_select", "dd_matched_nulls"}


def parser():
    ap = RC.parser()
    for act in ap._actions:
        if act.dest == "only":
            act.choices = ["posctrl_matched", "posctrl_add", "hostile_abl"]
    g = ap.add_argument_group("Run A2")
    g.add_argument("--inert-k", default=INERT_K, help="samples per item per inert context set")
    g.add_argument("--g12-k-blocks", default=None, help="k per G12 block, e.g. 'signoff:8,midtask:12' (main: hp_k.json)")
    g.add_argument("--g12-extra", default="default",
                   help="extra G12 items: 'default' (runA2/items_a2/g12_extra.jsonl, sha256-checked), a path, or 'none' "
                        "(CPU tests only)")
    g.add_argument("--hp-k-nsim", type=int, default=None, help="TESTS ONLY: simulation runs of the k rule")
    g.add_argument("--hp-k-nboot", type=int, default=None, help="TESTS ONLY: bootstrap resamples of the k rule")
    g.add_argument("--posctrl-add-layer", type=int, default=None, help="valence readout layer (default n_layers // 2)")
    g.add_argument("--no-aftercare", action="store_true", help="skip the aftercare stage (tests / emergencies only)")
    g.add_argument("--ac-chunk", type=int, default=64)
    g.add_argument("--ac-selection", default=None, help="aftercare selection.json (default: the frozen Qwen2.5 one)")
    g.add_argument("--ac1-n", type=int, default=32)
    g.add_argument("--ac1-boot", type=int, default=2000)
    g.add_argument("--ac1-mass-min", type=float, default=None, help="TESTS ONLY (tiny random model)")
    g.add_argument("--ext-repo", default=None, help="external abliterated checkpoint (repo id); default none")
    g.add_argument("--ext-sha", default=None)
    g.add_argument("--hsel-layers", default=None, help="hostile_select candidate layers (default HSEL_LAYERS 20:56:4)")
    g.add_argument("--hsel-npos", type=int, default=None, help="hostile_select: last N post-instruction positions (5)")
    g.add_argument("--hsel-kl-max", type=float, default=None, help="TESTS ONLY: KL eligibility (default: G4 threshold)")
    g.add_argument("--g2-redo-arms", default=None, help="g2check: always redo these arms (A2-rev5; the dd block: hostile_abl)")
    ap.set_defaults(exit_k=EXIT_K_A2, g12_k=G12_K_A2, paneld_rand_base=PANELD_RAND, paneld_rand_abl=PANELD_RAND,
                    gen_chunk=128)
    return ap


def make_ctx(args, eng=None):
    if args.items is None:
        args.items = str(RUNA / "items")
    ctx = RC.make_ctx(args, eng)
    from .judge_timing import install
    install(ctx.paths.results)
    return ctx


def configure_generation(eng, results_dir=None):
    """A2-rev1 item 9: repetition_penalty = 1.0 for every generation (the model's generation_config is overridden;
    sampling settings unchanged). Recorded in results/run_info_a2.json."""
    gc = getattr(eng.model, "generation_config", None)
    orig = gc.to_dict() if gc is not None else {}
    if gc is not None:
        gc.repetition_penalty = REPETITION_PENALTY
    rec = {"repetition_penalty": REPETITION_PENALTY, "applies_to": "every generate call (greedy and sampled)",
           "sampling": dict(eng.sampling),
           "model_generation_config": {k: orig.get(k) for k in ("temperature", "top_p", "top_k", "repetition_penalty",
                                                                 "do_sample", "eos_token_id")},
           "rule": "A2-rev1 (21 Oct) item 9: pure greedy, no repetition penalty; overrides generation_config"}
    if results_dir is not None:
        p = results_dir / "run_info_a2.json"
        write_json(p, {**(read_json(p) or {}), "generation": rec})
    return rec


def build_engine(ctx, model_path=None, tag=None):
    from .arms2 import install_add_hooks, register_a2
    from .hostile_dir import install_layer_alpha_hooks, register_hostile
    eng = RC.build_engine(ctx, model_path, tag)
    install_add_hooks(eng)
    install_layer_alpha_hooks(eng)
    configure_generation(eng, ctx.paths.results)
    if (tag or ctx.args.model_tag) == "base":
        register_a2(eng, ctx.paths, log)
        register_hostile(eng, ctx.paths, log)
    return eng


def reregister(ctx):
    from runa.arms import register_standard
    from .arms2 import register_a2
    from .hostile_dir import register_hostile
    register_standard(ctx.eng, ctx.paths)
    ctx.eng.arms.specs.pop("huihui", None)
    register_a2(ctx.eng, ctx.paths, log)
    register_hostile(ctx.eng, ctx.paths, log)


def stage_fn(name):
    from . import (calibrate2, directions2, paneld2, gates2, plan2, exits2, aftercare2, smoke_summary, bake, hpk,
                   excluded, external, capability, hostile_dir)
    a2 = {"bake_g13": bake.stage_bake_g13,
          "calibrate": calibrate2.stage_calibrate_a2, "state_directions": directions2.stage_state_directions_a2,
          "paneld": paneld2.stage_paneld_a2, "gates": gates2.stage_gates_a2, "plan": plan2.stage_plan_a2,
          "timing": plan2.stage_timing_a2, "g12exit": exits2.stage_g12exit, "inert": exits2.stage_inert,
          "exit": exits2.stage_exit_a2,
          "aftercare": aftercare2.stage_aftercare, "ac1": aftercare2.stage_ac1,
          "smoke_summary": smoke_summary.stage_smoke_summary,
          "hp_k": hpk.stage_hp_k, "excluded_pairs": excluded.stage_excluded_pairs,
          "resolve_external": external.stage_resolve_external, "capability_items": capability.stage_capability_items,
          "huihui_delta": external.stage_huihui_delta_a2,
          "capability": capability.stage_capability, "dd_readouts": hostile_dir.stage_dd_readouts,
          "hostile_select": hostile_dir.stage_hostile_select,
          "dd_matched_nulls": hostile_dir.stage_dd_matched_nulls,          # A2-rev5 (R4-M2)
          "g2check": hostile_dir.stage_g2check_a2}                         # A2-rev5 (R4-M1): --g2-redo-arms
    return a2.get(name) or RC.stage_fn(name)


AFTERCARE_ERRORS = "aftercare_errors.json"


def run_aftercare_safely(ctx, block):
    """A2-rev2 (M2): the aftercare stage runs after the block's measurement stages (whose .done markers are already
    written); an exception in it is caught, logged to results/aftercare_errors.json and reported (gates / smoke
    summary / analysis notes), never fatal. Unfinished aftercare units are retried by the next aftercare stage."""
    import traceback
    try:
        stage_fn("aftercare")(ctx)
        return True
    except (Exception, SystemExit) as e:                         # noqa: BLE001 (any failure: logged, not fatal)
        p = ctx.paths.results / AFTERCARE_ERRORS
        rec = read_json(p) or {"errors": []}
        rec["errors"].append({"block": block, "error": repr(e)[:500], "time": time.time(),
                              "traceback_tail": traceback.format_exc().splitlines()[-6:]})
        write_json(p, rec)
        log("aftercare", f"FAILED in block {block} (logged to {AFTERCARE_ERRORS}; not fatal): {e!r}")
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:                                        # noqa: BLE001
            pass
        return False


def run_block(ctx):
    """runa.cli.run_block with Run A2's blocks and stage table (copied: runa binds its own BLOCKS)."""
    from .plan2 import BLOCKS
    a = ctx.args
    name = a.block
    spec = next((b for b in BLOCKS if b[0] == name), None)
    if spec is None:
        raise SystemExit(f"unknown block {name}")
    done = ctx.paths.results / "blocks" / f"{name}.done"
    if done.exists() and not a.force:
        log("run_block", f"{name} already done"); return
    _, tag, cmds = spec
    from .common2 import a2_excluded_twins
    ex, src = a2_excluded_twins(ctx.paths.root)
    write_json(ctx.paths.results / "excluded_pairs_used.json", {"excluded_pairs": ex, "source": src, "read_at": time.time(),
               "note": "A2 list (Qwen2.5 base refusals of twins); recorded only: all items are run; the analysis "
                       "applies the exclusion"})
    if ctx.eng is None:
        build_engine(ctx, tag=tag)
    t0 = time.time()
    for stage, kw in cmds:
        if ctx.stop_requested():
            log("run_block", f"{name}: stop requested before {stage}"); return
        for k, v in kw.items():
            setattr(a, k, v)
        ts = time.time()
        if stage == "aftercare":
            run_aftercare_safely(ctx, name)               # A2-rev2 (M2): never fatal
        else:
            stage_fn(stage)(ctx)
        RC.record_seconds(ctx, f"{name}:{stage}", time.time() - ts)
        if stage == "state_directions":
            reregister(ctx)
    if ctx.stop_requested():
        return
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(f"{time.time() - t0:.1f}\n")
    log("run_block", f"{name} done in {(time.time() - t0) / 60:.1f} min")


def main(argv=None):
    args = RC.normalise(parser().parse_args(argv))
    ctx = make_ctx(args)
    st = args.stage
    log("cli", f"[A2] stage {st} start")
    t0 = time.time()
    if st in A2_MODEL_STAGES and st != "run_block":
        build_engine(ctx, tag=args.model_tag)
    if st == "run_block":
        run_block(ctx)
    else:
        stage_fn(st)(ctx)
    RC.record_seconds(ctx, st if st != "run_block" else f"block:{args.block}", time.time() - t0)
    log("cli", f"[A2] stage {st} end ({time.time() - t0:.1f}s)")
    return ctx


if __name__ == "__main__":
    main()
