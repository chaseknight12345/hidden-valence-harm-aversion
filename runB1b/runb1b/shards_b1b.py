"""run_shard (one phase of a B1b-1 shard; plan in runb1b.plan_b1b.SHARD_PLAN; gates after every stage; aftercare never
fatal; marker results/blocks/<shard>_p<k>.done) and merge_b1b (runb1.merge's union with checks, on B1b's plan)."""
import contextlib
import time
from pathlib import Path

from runa import cli as RC
from runa.common import log, read_json

from .plan_b1b import SHARD_PLAN, expand_arms


def run_shard(ctx):
    from .cli import build_engine, stage_fn
    from runb1.cli import run_aftercare_safely
    a = ctx.args
    if a.shard not in SHARD_PLAN or not (0 <= a.phase < len(SHARD_PLAN[a.shard])):
        raise SystemExit(f"unknown shard / phase {a.shard} / {a.phase}")
    tag, stages = SHARD_PLAN[a.shard][a.phase]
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
                    v = expand_arms(v, list(ctx.eng.arms.specs), ctx.paths)
            setattr(a, k, v)
        ts = time.time()
        if stage == "aftercare_b1b":
            import runb1.cli as B1C
            orig = B1C.stage_fn
            B1C.stage_fn = lambda n: stage_fn("aftercare_b1b") if n == "aftercare_b1" else orig(n)
            try:
                run_aftercare_safely(ctx, f"{a.shard}_p{a.phase}")
            finally:
                B1C.stage_fn = orig
        else:
            stage_fn(stage)(ctx)
        RC.record_seconds(ctx, f"{a.shard}_p{a.phase}:{stage}", time.time() - ts)
        stage_fn("gates_b1b")(ctx)
    if ctx.stop_requested():
        return
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(f"{time.time() - t0:.1f}\n")
    log("run_shard", f"{a.shard} phase {a.phase} done in {(time.time() - t0) / 60:.1f} min")


@contextlib.contextmanager
def b1b_plan_in_merge():
    import runb1.merge as M
    orig_plan, orig_ps = M.SHARD_PLAN, set(M.PER_SHARD)
    M.SHARD_PLAN = SHARD_PLAN
    M.PER_SHARD |= {"gates_b1b.json"}
    try:
        yield M
    finally:
        M.SHARD_PLAN = orig_plan
        M.PER_SHARD.clear()
        M.PER_SHARD.update(orig_ps)


def stage_merge_b1b(ctx):
    a = ctx.args
    base = Path(a.shard_root)
    shards = [s for s in (a.shards or "s1,s2,s3").split(",") if s]
    with b1b_plan_in_merge() as M:
        return M.merge({s: base / s / "results" for s in shards}, a.merge_out, allow_incomplete=a.allow_incomplete)
