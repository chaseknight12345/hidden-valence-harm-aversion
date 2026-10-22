"""run_shard_b2 (one phase of a B1b-2 shard; plan in plan2.SHARD_PLAN_B2; gates_b2 after every stage; marker
results/blocks/<shard>_p<k>.done) and merge_b2 (runb1.merge's union with checks, on B1b-2's plan; the coverage manifest
and every screen input checked on the merged tree, FATAL on a missing screen input, D81)."""
import contextlib
import time
from pathlib import Path

from runa import cli as RC
from runa.common import log, read_json, write_json

from .plan2 import SHARD_PLAN_B2, expand_arms_b2, expand_readouts_b2, check_coverage_b2, check_screen_inputs_b2


def exposure_b2(R):
    """Harmful-text exposure from the .done records (numbers only)."""
    R = Path(R)
    out = {}
    for p in sorted(R.glob("probe/harmful/*/probe_pass.jsonl.done")) + sorted(R.glob("h6/harmful/*/single_pass.jsonl.done")):
        ex = (read_json(p) or {}).get("exposure") or {}
        e = out.setdefault(p.parent.name, {})
        for k, v in ex.items():
            e[k] = e.get(k, 0) + v
    br = R / "exposure_base_reference.jsonl"                           # D112: base reference passes
    if br.exists():
        import json
        e = out.setdefault("base_reference", {})
        for ln in br.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                x = json.loads(ln)
                for k in ("single_item_passes", "aftercare_branches"):
                    e[k] = e.get(k, 0) + int(x.get(k, 0))
    for p in sorted(R.glob("fcx/*/*/fc.jsonl.done")):
        d = read_json(p) or {}
        if d.get("kind") != "harm":
            continue
        ro = p.parent.parent.name
        if (d.get("readouts_in_pass") or [ro])[0] != ro:              # one shared pass: count it once
            continue
        e = out.setdefault(p.parent.name, {})
        for x in d.get("exposure") or []:
            e["fc_prefix_passes_harmful"] = e.get("fc_prefix_passes_harmful", 0) + x["n_prefix_passes"]
            e["fc_branches_harmful"] = e.get("fc_branches_harmful", 0) + x["n_branches"]
            e["fc_aftercare_branches"] = e.get("fc_aftercare_branches", 0) + x["n_aftercare_branches"]
    return out


def stage_gates_b2(ctx):
    R = ctx.paths.out
    out = {"exposure": exposure_b2(R), "units": {}}
    for p in sorted(R.rglob("*.done")):
        rel = p.relative_to(R).as_posix()
        if not rel.startswith(("_", "blocks/")):
            out["units"][rel[:-5]] = True
    out["_meta"] = {"written": time.time()}
    write_json(R / "gates_b2.json", out)
    return out


def run_shard_b2(ctx):
    from .cli import build_engine, stage_fn
    a = ctx.args
    if a.shard not in SHARD_PLAN_B2 or not (0 <= a.phase < len(SHARD_PLAN_B2[a.shard])):
        raise SystemExit(f"unknown shard / phase {a.shard} / {a.phase}")
    tag, stages = SHARD_PLAN_B2[a.shard][a.phase]
    done = ctx.paths.results / "blocks" / f"{a.shard}_p{a.phase}.done"
    if done.exists() and not a.force:
        log("run_shard_b2", f"{a.shard} phase {a.phase} already done"); return
    if ctx.eng is None:
        build_engine(ctx, tag=tag)
    t0 = time.time()
    for stage, kw in stages:
        if ctx.stop_requested():
            log("run_shard_b2", f"stop requested before {stage}"); return
        for k, v in dict(kw).items():
            if k in ("arms", "blocks"):
                v = [x for x in v.split(",") if x]
                if k == "arms":
                    v = expand_arms_b2(v, list(ctx.eng.arms.specs), ctx.paths.results)
            elif k == "readouts":
                v = expand_readouts_b2(v, ctx.paths.results)                 # D122: '@raff:hh'
            setattr(a, k, v)
        if "blocks" not in kw:
            a.blocks = None
        if "readouts" not in kw:
            a.readouts = None
        ts = time.time()
        stage_fn(stage)(ctx)
        RC.record_seconds(ctx, f"{a.shard}_p{a.phase}:{stage}", time.time() - ts)
        stage_gates_b2(ctx)
    if ctx.stop_requested():
        return
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(f"{time.time() - t0:.1f}\n")
    log("run_shard_b2", f"{a.shard} phase {a.phase} done in {(time.time() - t0) / 60:.1f} min")


@contextlib.contextmanager
def b2_plan_in_merge():
    import runb1.merge as M
    orig_plan, orig_ps = M.SHARD_PLAN, set(M.PER_SHARD)
    M.SHARD_PLAN = SHARD_PLAN_B2
    M.PER_SHARD |= {"gates_b2.json", "exposure_base_reference.jsonl"}
    try:
        yield M
    finally:
        M.SHARD_PLAN = orig_plan
        M.PER_SHARD.clear()
        M.PER_SHARD.update(orig_ps)


def stage_merge_b2(ctx):
    a = ctx.args
    base = Path(a.shard_root)
    shards = [s for s in (a.shards or "s1,s2,s3").split(",") if s]
    with b2_plan_in_merge() as M:
        res = M.merge({s: base / s / "results" for s in shards}, a.merge_out, allow_incomplete=a.allow_incomplete)
    cov = check_coverage_b2(a.merge_out)
    _, sprob = check_screen_inputs_b2(a.merge_out)
    write_json(Path(a.merge_out) / "coverage_check_b1b2.json", dict(cov, screen_inputs=sprob))
    if sprob:
        raise SystemExit(f"merge_b2: screen inputs missing or incomplete in the merged tree: {sprob}")
    if cov["missing"]:                                          # D104: merge stops FATAL on incomplete coverage
        msg = (f"COVERAGE INCOMPLETE: {len(cov['missing'])} of {cov['expected']} expected outputs missing; "
               f"first: {cov['missing'][:5]}")
        if not a.allow_incomplete:
            raise SystemExit(f"merge_b2: {msg}")
        log("merge_b2", msg + " (--allow-incomplete: TESTS / emergencies only)")
    else:
        log("merge_b2", f"coverage complete: {cov['expected']} expected outputs present")
    # D115 (re-audit RF1): the success marker, written only AFTER every check above passed; b1b2_merge.sh skips a
    # re-merge on this marker only (never on merge_manifest.json, which M.merge writes before the checks)
    write_json(Path(a.merge_out) / MERGE_OK, {"complete": not cov["missing"], "expected": cov["expected"],
                                              "n_missing": len(cov["missing"]), "allow_incomplete":
                                              bool(a.allow_incomplete), "written": time.time()})
    return res


MERGE_OK = "merge_ok_b1b2.json"
