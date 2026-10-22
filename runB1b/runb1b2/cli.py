"""python -m runb1b2.cli <stage> [options]   (run from runB1b/)

--root is the RUN directory (screen: $W/b2/screen, shard: $W/b2/shards/<s>) holding results/ and logs/.
B1b-2-0 screen stages (base weights; one pod): import_b1b2 (no model; --b1b1-screen, --b1b1-merged), probe_b2,
  h6_build, h6_match, h4_pilot, raff_ctrl, ac_lexical, plan_b2 (no model), screen_summary_b2 (no model).
B1b-2 main stages: seed_shard_b2, run_shard_b2 (--shard s1|s2|s3 --phase 0), probe_pass, decod_b2, h6_single,
  fcx_b2, gates_b2, merge_b2, manifest_check_b2; plus every runb1b / runb1 / runa2 / runa stage (kl_b1, load, ...).
Engines: runb1b.cli.build_engine (every A2 / B1 / B1b arm and null, incl. B1b-1's in-bin nulls) plus the matched H6
nulls (runb1b2.arms2).
"""
import time

from runa import cli as RC
from runa.common import log

from runb1b import cli as B1B

B2_MODEL_STAGES = {"probe_b2", "h6_build", "h6_match", "h4_pilot", "raff_ctrl", "ac_lexical", "probe_pass",
                   "h6_single", "fcx_b2", "kl_b1"}
NO_MODEL = {"import_b1b2", "check_b1b1", "plan_b2", "screen_summary_b2", "seed_shard_b2", "gates_b2", "merge_b2",
            "manifest_check_b2", "decod_b2", "check_code_b2"}


def parser():
    ap = B1B.parser()
    g = ap.add_argument_group("Run B1b-2")
    g.add_argument("--b1b1-screen", default=None, help="import_b1b2: B1b-1's screen results/")
    g.add_argument("--b1b1-merged", default=None, help="import_b1b2: B1b-1's merged results/")
    g.add_argument("--b1b1-freeze-file", default=None,
                   help="import_b1b2: B1b-1's reviewed screen summary (default runB1b/freeze/...; TESTS: the tiny one)")
    return ap


def make_ctx(args, eng=None):
    return B1B.make_ctx(args, eng)


def build_engine(ctx, model_path=None, tag=None):
    from .arms2 import register_h6_nulls
    eng = B1B.build_engine(ctx, model_path, tag)
    register_h6_nulls(eng, ctx.paths, log)
    return eng


def stage_fn(name):
    from . import io2, screen2, passes, plan2, shards2, summary2
    b2 = {"import_b1b2": io2.stage_import_b1b2, "seed_shard_b2": io2.stage_seed_shard_b2,
          "probe_b2": screen2.stage_probe_b2, "h6_build": screen2.stage_h6_build, "h6_match": screen2.stage_h6_match,
          "h4_pilot": screen2.stage_h4_pilot, "raff_ctrl": screen2.stage_raff_ctrl,
          "ac_lexical": screen2.stage_ac_lexical, "plan_b2": plan2.stage_plan_b2,
          "screen_summary_b2": summary2.stage_screen_summary_b2, "probe_pass": passes.stage_probe_pass,
          "decod_b2": passes.stage_decod_b2, "h6_single": passes.stage_h6_single, "fcx_b2": passes.stage_fcx_b2,
          "gates_b2": shards2.stage_gates_b2, "run_shard_b2": shards2.run_shard_b2, "merge_b2": shards2.stage_merge_b2,
          "manifest_check_b2": plan2.stage_manifest_check_b2, "check_b1b1": io2.stage_check_b1b1,
          "check_code_b2": summary2.stage_check_code_b2}
    if name in b2:
        return b2[name]
    return B1B.stage_fn(name)


def main(argv=None):
    args = RC.normalise(parser().parse_args(argv))
    ctx = make_ctx(args)
    st = args.stage
    log("cli", f"[B1b-2] stage {st} start")
    t0 = time.time()
    if st == "run_shard_b2":
        stage_fn(st)(ctx)
    else:
        if st not in NO_MODEL and (st in B2_MODEL_STAGES or st in B1B.B1B_MODEL_STAGES or st in B1B.B1.B1_MODEL_STAGES
                                   or st in B1B.B1.A2.A2_MODEL_STAGES):
            build_engine(ctx, tag=args.model_tag)
        stage_fn(st)(ctx)
    RC.record_seconds(ctx, st if st != "run_shard_b2" else f"shard:{args.shard}_p{args.phase}", time.time() - t0)
    log("cli", f"[B1b-2] stage {st} end ({time.time() - t0:.1f}s)")
    return ctx


if __name__ == "__main__":
    main()
