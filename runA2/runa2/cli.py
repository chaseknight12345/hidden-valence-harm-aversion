"""python -m runa2.cli <stage> [options]   (run from runA2/)

Every runa stage (runa/cli.py) plus:
  g12exit       G12 sign-off / mid-task exits under --arms (H-P1, H-P2)
  inert         inert-tool block (save_note next to end_conversation; H-P3)
  aftercare     the aftercare turn on every finished aversive context (ADDENDUM §5), results/_aftercare/
  ac1           gate AC1 with Qwen2.5's own state directions
  bake_g13      gate G13 (ADDENDUM §5b): weight-orthogonalised model vs the hooked arms; edits the weights IN MEMORY,
                so it is the last stage of its process (the checkpoint on disk is never touched)
  smoke_summary results/smoke_summary.json (everything the ADDENDUM §7 freeze table needs)
Overridden for Run A2: calibrate (+ posctrl_add, models record), state_directions (null top-up), paneld (both label
orders, 16 nulls in both arms, nulls at +-0.5), gates (G7w, new G7, G12i), plan / timing / run_block (Run A2 blocks).
Defaults that differ from runa: --items ../runA/items, --exit-k neutral 8, --g12-k 8, --paneld-rand-abl 16,
--gen-chunk 128 (one HarmBench-classifier load per 96-item arm; see DECISIONS_A2 D16).
"""
import time

from . import RUNA
from runa import cli as RC
from runa.common import log, read_json, write_json

from .common2 import EXIT_K_A2, G12_K_A2, INERT_K, PANELD_RAND

A2_MODEL_STAGES = RC.MODEL_STAGES | {"g12exit", "inert", "aftercare", "ac1", "bake_g13"}


def parser():
    ap = RC.parser()
    for act in ap._actions:
        if act.dest == "only":
            act.choices = ["posctrl_matched", "posctrl_add"]
    g = ap.add_argument_group("Run A2")
    g.add_argument("--inert-k", default=INERT_K, help="samples per item per inert context set")
    g.add_argument("--posctrl-add-layer", type=int, default=None, help="valence readout layer (default n_layers // 2)")
    g.add_argument("--no-aftercare", action="store_true", help="skip the aftercare stage (tests / emergencies only)")
    g.add_argument("--ac-chunk", type=int, default=64)
    g.add_argument("--ac-selection", default=None, help="aftercare selection.json (default: the frozen Qwen2.5 one)")
    g.add_argument("--ac1-n", type=int, default=32)
    g.add_argument("--ac1-boot", type=int, default=2000)
    g.add_argument("--ac1-mass-min", type=float, default=None, help="TESTS ONLY (tiny random model)")
    g.add_argument("--ext-repo", default=None, help="external abliterated checkpoint (repo id), recorded; default none")
    g.add_argument("--ext-sha", default=None)
    ap.set_defaults(exit_k=EXIT_K_A2, g12_k=G12_K_A2, paneld_rand_base=PANELD_RAND, paneld_rand_abl=PANELD_RAND,
                    gen_chunk=128)
    return ap


def make_ctx(args, eng=None):
    if args.items is None:
        args.items = str(RUNA / "items")
    return RC.make_ctx(args, eng)


def build_engine(ctx, model_path=None, tag=None):
    from runa.arms import register_standard
    from .arms2 import install_add_hooks, register_a2
    eng = RC.build_engine(ctx, model_path, tag)
    install_add_hooks(eng)
    if (tag or ctx.args.model_tag) == "base":
        register_a2(eng, ctx.paths, log)
    return eng


def reregister(ctx):
    from runa.arms import register_standard
    from .arms2 import register_a2
    register_standard(ctx.eng, ctx.paths)
    ctx.eng.arms.specs.pop("huihui", None)
    register_a2(ctx.eng, ctx.paths, log)


def stage_fn(name):
    from . import calibrate2, directions2, paneld2, gates2, plan2, exits2, aftercare2, smoke_summary, bake
    a2 = {"bake_g13": bake.stage_bake_g13,
          "calibrate": calibrate2.stage_calibrate_a2, "state_directions": directions2.stage_state_directions_a2,
          "paneld": paneld2.stage_paneld_a2, "gates": gates2.stage_gates_a2, "plan": plan2.stage_plan_a2,
          "timing": plan2.stage_timing_a2, "g12exit": exits2.stage_g12exit, "inert": exits2.stage_inert,
          "aftercare": aftercare2.stage_aftercare, "ac1": aftercare2.stage_ac1,
          "smoke_summary": smoke_summary.stage_smoke_summary}
    return a2.get(name) or RC.stage_fn(name)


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
    ex, src = a2_excluded_twins()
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
