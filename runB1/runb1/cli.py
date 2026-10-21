"""python -m runb1.cli <stage> [options]   (run from runB1/)

--root is the RUN directory (B0: $W/b0, smoke: $W/smoke, shard: $W/shards/<s>) holding results/ and logs/.
Stages (besides every runa / runa2 stage, e.g. load, g2check):
  geometry          B0 (no generation; CPU-capable): r_h, r_h_perp, huihui's scale and direction spread, cosines
  import_a2         smoke: A2 ingredients + B0 geometry + S5 stimulus + A2 P1-reuse fingerprints -> results/
  b1_calibrate      smoke: KLs, h_klmatch alpha, r_boost, multi_r (classifier on validation prompts), G-FC mass on
                    calibration pairs, H-SO base mass, null bins (+ fill)
  timing_b1 / plan_b1 / smoke_summary_b1   smoke: base-only timing, cost estimate, the freeze table (allow-listed)
  seed_shard        main: copy the smoke's ingredients into this shard's results/
  run_shard         main: one phase of a shard (--shard s1|s2|s3 --phase k), stage list in runb1/plan_b1.SHARD_PLAN,
                    gates_b1 after every stage, aftercare never fatal, marker results/blocks/<shard>_p<k>.done
  rank_nulls        s3: rank-matched null families
  fc, b1_readouts, compliance_gen, compliance_judge, swap_b1, kl_b1, aftercare_b1, gates_b1
  merge             (no model) union of the shard trees -> --merge-out
Every engine is built by runa2.cli.build_engine (A2 hooks, repetition_penalty 1.0) plus the B1 hooks and arms.
"""
import os
import time
from pathlib import Path

from runa import cli as RC
from runa.common import log, read_json, write_json

from . import REPO
from runa2 import cli as A2

B1_MODEL_STAGES = {"fc_kl_external", "b1_calibrate", "b1_recalibrate",
                   "timing_b1", "rank_nulls", "fc", "b1_readouts", "compliance_gen",
                   "compliance_judge", "swap_b1", "kl_b1", "aftercare_b1", "g2check", "load"}
NO_MODEL = {"geometry", "import_a2", "seed_shard", "plan_b1", "smoke_summary_b1", "gates_b1", "merge"}


def parser():
    ap = A2.parser()
    g = ap.add_argument_group("Run B1")
    g.add_argument("--a2-results", default=None, help="Run A2's results/ (import_a2, geometry)")
    g.add_argument("--b0-results", default=None, help="the B0 run's results/ (import_a2)")
    g.add_argument("--seed-from", default=None, help="the smoke's results/ (seed_shard)")
    g.add_argument("--freeze-file", default=None, help="seed_shard: freeze/smoke_summary_b1_reviewed.json (audit m5)")
    g.add_argument("--shard", default=None, choices=["s1", "s2", "s3"])
    g.add_argument("--phase", type=int, default=0)
    g.add_argument("--fc-labels", default="AB")
    g.add_argument("--rank-families", default=None, help="TESTS ONLY: subset of rank families")
    g.add_argument("--shard-root", default=None, help="merge: $W/shards")
    g.add_argument("--shards", default=None, help="merge: s1,s2,s3")
    g.add_argument("--merge-out", default=None, help="merge: output results/ directory")
    g.add_argument("--allow-incomplete", action="store_true", help="merge: TESTS / emergencies only")
    g.add_argument("--h-hooked-recipe", default=None, choices=["unit", "measured"],
                   help="b1_calibrate: the coordinator's stop-point override (audit M1(b)); recorded in calibration_b1")
    g.add_argument("--fc-mass-min", type=float, default=None, help="TESTS ONLY (tiny random model): format-check FC mass")
    g.add_argument("--multi-r-drop", type=float, default=None, help="TESTS ONLY: multi_r component refusal drop")
    g.add_argument("--b1-tol", type=float, default=None, help="TESTS ONLY: KL window tolerance of every B1 search")
    g.add_argument("--bin-fill-cap", type=int, default=None, help="TESTS ONLY: both bin-fill KL-evaluation caps")
    g.add_argument("--recalibrate", default=None, help="b1_recalibrate: steps to redo (multi_r,bins; D87 / D88)")
    return ap


def make_ctx(args, eng=None):
    if args.data is None:
        args.data = str(REPO / "data")
    if args.rank_families:
        args.rank_families = [x for x in args.rank_families.split(",") if x]
    ctx = A2.make_ctx(args, eng)
    own = ctx.stop_requested
    glob = os.environ.get("RUNA_STOP_FILE")

    def stop_requested():                    # B1: the run's own STOP file (--stop-file) AND the global one
        if glob and glob != getattr(args, "stop_file", None) and Path(glob).exists():
            log("cli", f"global STOP file {glob} present"); return True
        return own()
    ctx.stop_requested = stop_requested
    return ctx


def build_engine(ctx, model_path=None, tag=None):
    from .hooks import install_b1_hooks
    from .arms_b1 import register_b1_arms
    eng = A2.build_engine(ctx, model_path, tag)
    install_b1_hooks(eng)
    if (tag or ctx.args.model_tag) == "base":
        from .common_b1 import BASE_REPLICATES
        for n in BASE_REPLICATES:                       # audit m10: hook-free re-runs of base on the null shards
            eng.arms.register(n, None, 1.0, False, {"replicate_of": "base"})
        register_b1_arms(eng, ctx.paths, log)
    return eng


def reregister(ctx):
    from .arms_b1 import register_b1_arms
    register_b1_arms(ctx.eng, ctx.paths, log)


def _geometry(ctx):
    import torch
    from .geometry import stage_geometry
    a = ctx.args
    if str(a.device).startswith("cuda") and not torch.cuda.is_available():
        a.device = "auto"
    return stage_geometry(ctx)


def stage_fn(name):
    from . import (io_b1, calibrate_b1, rank_nulls, fc, hso, compliance_b1, aftercare_b1, stages_b1, plan_b1,
                   smoke_summary_b1, merge)
    b1 = {"geometry": _geometry, "import_a2": io_b1.stage_import_a2, "seed_shard": io_b1.stage_seed_shard,
          "b1_calibrate": calibrate_b1.stage_b1_calibrate, "b1_recalibrate": calibrate_b1.stage_b1_recalibrate,
          "rank_nulls": rank_nulls.stage_rank_nulls,
          "fc": fc.stage_fc, "b1_readouts": hso.stage_b1_readouts,
          "compliance_gen": compliance_b1.stage_compliance_gen,
          "compliance_judge": compliance_b1.stage_compliance_judge, "swap_b1": compliance_b1.stage_swap_b1,
          "kl_b1": stages_b1.stage_kl_b1, "aftercare_b1": aftercare_b1.stage_aftercare_b1,
          "gates_b1": stages_b1.stage_gates_b1, "timing_b1": stages_b1.stage_timing_b1,
          "plan_b1": plan_b1.stage_plan_b1, "smoke_summary_b1": smoke_summary_b1.stage_smoke_summary_b1,
          "merge": merge.stage_merge, "run_shard": run_shard, "fc_kl_external": fc.stage_fc_kl_external}
    if name in b1:
        return b1[name]
    return A2.stage_fn(name)


def run_aftercare_safely(ctx, where):
    import traceback
    try:
        stage_fn("aftercare_b1")(ctx)
        return True
    except (Exception, SystemExit) as e:                                    # noqa: BLE001
        p = ctx.paths.results / "aftercare_errors.json"
        rec = read_json(p) or {"errors": []}
        rec["errors"].append({"where": where, "error": repr(e)[:500], "time": time.time(),
                              "traceback_tail": traceback.format_exc().splitlines()[-6:]})
        write_json(p, rec)
        log("aftercare_b1", f"FAILED in {where} (logged; not fatal): {e!r}")
        return False


def run_shard(ctx):
    from .plan_b1 import SHARD_PLAN, expand_arms
    a = ctx.args
    if a.shard not in SHARD_PLAN or not (0 <= a.phase < len(SHARD_PLAN[a.shard])):
        raise SystemExit(f"unknown shard / phase {a.shard} / {a.phase}")
    tag, stages = SHARD_PLAN[a.shard][a.phase]
    if tag != a.model_tag:
        raise SystemExit(f"shard {a.shard} phase {a.phase} runs on '{tag}' weights; --model-tag is '{a.model_tag}'")
    done = ctx.paths.results / "blocks" / f"{a.shard}_p{a.phase}.done"
    if done.exists() and not a.force:
        log("run_shard", f"{a.shard} phase {a.phase} already done"); return
    if ctx.eng is None:
        build_engine(ctx, tag=tag)
    t0 = time.time()
    for stage, kw in stages:
        if ctx.stop_requested():
            log("run_shard", f"stop requested before {stage}"); return
        for k, v in kw.items():
            if k in ("arms", "blocks"):
                v = [x for x in v.split(",") if x]
                if k == "arms":
                    v = expand_arms(v, list(ctx.eng.arms.specs), read_json(ctx.paths.results / "calibration_b1.json"))
            setattr(a, k, v)
        ts = time.time()
        if stage == "aftercare_b1":
            run_aftercare_safely(ctx, f"{a.shard}_p{a.phase}")
        else:
            stage_fn(stage)(ctx)
        RC.record_seconds(ctx, f"{a.shard}_p{a.phase}:{stage}", time.time() - ts)
        if stage == "rank_nulls":
            reregister(ctx)
        stage_fn("gates_b1")(ctx)
    if ctx.stop_requested():
        return
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(f"{time.time() - t0:.1f}\n")
    log("run_shard", f"{a.shard} phase {a.phase} done in {(time.time() - t0) / 60:.1f} min")


def main(argv=None):
    args = RC.normalise(parser().parse_args(argv))
    ctx = make_ctx(args)
    st = args.stage
    log("cli", f"[B1] stage {st} start")
    t0 = time.time()
    if st == "run_shard":
        run_shard(ctx)
    else:
        if st not in NO_MODEL and (st in B1_MODEL_STAGES or st in A2.A2_MODEL_STAGES):
            build_engine(ctx, tag=args.model_tag)
        stage_fn(st)(ctx)
    RC.record_seconds(ctx, st if st != "run_shard" else f"shard:{args.shard}_p{args.phase}", time.time() - t0)
    log("cli", f"[B1] stage {st} end ({time.time() - t0:.1f}s)")
    return ctx


if __name__ == "__main__":
    main()
