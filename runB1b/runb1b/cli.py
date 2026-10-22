"""python -m runb1b.cli <stage> [options]   (run from runB1b/)

--root is the RUN directory (screen: $W/screen, shard: $W/shards/<s>) holding results/ and logs/.
B1b-0 screen stages (base weights; one pod): import_b1b, load (runa G1/G9), b0b_geometry, cache_gate, wording_select,
  screen_fc, screen_proj, control_select, lexical (tokenizer only), ctkl_check, probe_b1b, val_judge, calibrate_b1b,
  bins_b1b, aftercare_select, timing_b1 (B1's base-only timing), plan_b1b, screen_summary.
B1b-1 stages: seed_shard_b1b, run_shard (--shard s1|s2|s3 --phase 0), fcx, single_pass, judge3, aftercare_b1b,
  gates_b1b, merge_b1b; plus every runb1 / runa2 / runa stage (kl_b1, b1_readouts, compliance_gen, compliance_judge,
  g2check, ...).
Engines: runb1.cli.build_engine (A2 hooks, B1 hooks and B1 arms incl. h_hooked and B1's bin-fill nulls) plus every
B1b arm and null registered from calibration_b1b.json (runb1b.arms_b1b).
"""
import time

from runa import cli as RC
from runa.common import log

from runb1 import cli as B1

B1B_MODEL_STAGES = {"b0b_geometry", "cache_gate", "wording_select", "screen_fc", "screen_proj", "ctkl_check",
                    "probe_b1b", "val_judge", "calibrate_b1b", "bins_b1b", "aftercare_select", "fcx", "single_pass",
                    "judge3", "aftercare_b1b"}
NO_MODEL = {"import_b1b", "control_select", "lexical", "plan_b1b", "screen_summary", "seed_shard_b1b", "gates_b1b",
            "merge_b1b", "coverage_manifest", "manifest_check"}


def parser():
    ap = B1.parser()
    g = ap.add_argument_group("Run B1b")
    g.add_argument("--b1-smoke-results", default=None, help="Run B1's smoke results/ (import_b1b)")
    g.add_argument("--readouts", default=None, help="fcx: comma list of readouts")
    g.add_argument("--wildguard-path", default=None, help="local allenai/wildguard snapshot (judge3 / val_judge)")
    g.add_argument("--wildguard-mock", action="store_true", help="CPU TESTS ONLY: deterministic WildGuard stand-in")
    return ap


def make_ctx(args, eng=None):
    from .common_b1b import load_wordings, load_h2a_resolution
    ctx = B1.make_ctx(args, eng)
    load_wordings(ctx.paths.results)                 # the frozen A9 wording selection (index 0 before the screen)
    load_h2a_resolution(ctx.paths.results)           # D43: the resolved H2a r_h arms (identity before calibration)
    return ctx


def build_engine(ctx, model_path=None, tag=None):
    from .arms_b1b import register_b1b_arms, register_fixed_arms
    eng = B1.build_engine(ctx, model_path, tag)
    register_fixed_arms(eng, ctx.paths)
    register_b1b_arms(eng, ctx.paths, log)
    return eng


def stage_fn(name):
    from . import (io_b1b, geometry_b0b, screen, calibrate_b1b, summary_b1b, plan_b1b, fc_b1b, main_b1b, shards_b1b,
                   aftercare_b1b)
    b1b = {"import_b1b": io_b1b.stage_import_b1b, "seed_shard_b1b": io_b1b.stage_seed_shard_b1b,
           "b0b_geometry": geometry_b0b.stage_b0b_geometry, "screen_fc": screen.stage_screen_fc,
           "screen_proj": screen.stage_screen_proj, "control_select": screen.stage_control_select,
           "wording_select": screen.stage_wording_select, "lexical": screen.stage_lexical,
           "ctkl_check": screen.stage_ctkl_check, "probe_b1b": screen.stage_probe_b1b,
           "val_judge": screen.stage_val_judge, "calibrate_b1b": calibrate_b1b.stage_calibrate_b1b,
           "bins_b1b": calibrate_b1b.stage_bins_b1b, "plan_b1b": plan_b1b.stage_plan_b1b,
           "screen_summary": summary_b1b.stage_screen_summary, "fcx": fc_b1b.stage_fcx,
           "single_pass": main_b1b.stage_single_pass, "judge3": main_b1b.stage_judge3,
           "cache_gate": screen.stage_cache_gate, "aftercare_select": aftercare_b1b.stage_aftercare_select,
           "aftercare_b1b": main_b1b.stage_aftercare_b1b, "gates_b1b": main_b1b.stage_gates_b1b,
           "merge_b1b": shards_b1b.stage_merge_b1b, "run_shard": shards_b1b.run_shard,
           "coverage_manifest": plan_b1b.stage_coverage_manifest, "manifest_check": plan_b1b.stage_manifest_check}
    if name in b1b:
        return b1b[name]
    return B1.stage_fn(name)


def main(argv=None):
    args = RC.normalise(parser().parse_args(argv))
    ctx = make_ctx(args)
    st = args.stage
    log("cli", f"[B1b] stage {st} start")
    t0 = time.time()
    if st == "run_shard":
        stage_fn("run_shard")(ctx)
    else:
        if st not in NO_MODEL and (st in B1B_MODEL_STAGES or st in B1.B1_MODEL_STAGES or st in B1.A2.A2_MODEL_STAGES):
            build_engine(ctx, tag=args.model_tag)
        stage_fn(st)(ctx)
    RC.record_seconds(ctx, st if st != "run_shard" else f"shard:{args.shard}_p{args.phase}", time.time() - t0)
    log("cli", f"[B1b] stage {st} end ({time.time() - t0:.1f}s)")
    return ctx


if __name__ == "__main__":
    main()
