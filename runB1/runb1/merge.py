"""Stage `merge` (no model; one pod after every shard finished): the union of the shards' results/ trees ->
<out>/results, with checks.
  * every phase of every shard has its block marker (results/blocks/<shard>_p<k>.done), else refuse;
  * the ingredient files (seed_manifest) must be byte-identical across shards;
  * any other file present in two shards must be byte-identical (an arm measured twice is a planning error), except
    the per-shard bookkeeping files PER_SHARD, which are kept as <name>.<shard><ext> (g2_precheck.json additionally as
    the per-arm union, refusing an arm whose two entries differ);
  * <out>/results/merge_manifest.json lists every file with its shard and sha256.
"""
import json
import shutil
from pathlib import Path

from runa.common import log, read_json, write_json, sha256_file

from .plan_b1 import SHARD_PLAN

PER_SHARD = {"g2_precheck.json", "stage_seconds.json", "gates_b1.json", "run_info_a2.json", "judge_timing.jsonl",
             "aftercare_errors.json", "excluded_pairs_used.json", "seed_manifest.json", "_aftercare/run_info_b1.json",
             "judge_model.txt"}


def shard_complete(R, shard):
    return all((Path(R) / "blocks" / f"{shard}_p{k}.done").exists() for k in range(len(SHARD_PLAN[shard])))


def merge(shard_roots, out_results, allow_incomplete=False):
    out_results = Path(out_results)
    if out_results.exists() and any(out_results.iterdir()):
        raise SystemExit(f"{out_results} is not empty (merge writes a fresh tree)")
    out_results.mkdir(parents=True, exist_ok=True)
    seen, man, per_shard, g2u, problems = {}, {}, {}, {}, []
    for shard, R in shard_roots.items():
        R = Path(R)
        if not shard_complete(R, shard) and not allow_incomplete:
            raise SystemExit(f"shard {shard} is incomplete ({R}/blocks/{shard}_p*.done missing)")
        for p in sorted(R.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(R).as_posix()
            if rel in PER_SHARD:
                stem, dot, ext = rel.rpartition(".")
                tgt = f"{stem}.{shard}.{ext}" if dot else f"{rel}.{shard}"
                d = out_results / tgt
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, d)
                per_shard.setdefault(rel, {})[shard] = tgt
                if rel == "g2_precheck.json":
                    for arm, v in (read_json(p) or {}).items():
                        if arm in g2u and json.dumps(g2u[arm][1], sort_keys=True) != json.dumps(v, sort_keys=True):
                            problems.append(f"g2_precheck.json: arm {arm} differs between {g2u[arm][0]} and {shard}")
                        g2u.setdefault(arm, (shard, v))
                continue
            h = sha256_file(p)
            if rel in seen:
                if seen[rel][1] != h:
                    problems.append(f"{rel}: differs between {seen[rel][0]} and {shard}")
                continue
            seen[rel] = (shard, h)
            d = out_results / rel
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, d)
            man[rel] = {"shard": shard, "sha256": h}
    if problems:
        raise SystemExit("merge conflicts:\n" + "\n".join(problems[:50]))
    write_json(out_results / "g2_precheck.json", {a: v for a, (_, v) in sorted(g2u.items())})
    write_json(out_results / "merge_manifest.json", {"shards": {k: str(v) for k, v in shard_roots.items()},
                                                     "files": man, "per_shard": per_shard,
                                                     "complete": {s: shard_complete(r, s) for s, r in shard_roots.items()}})
    log("merge", f"{len(man)} files from {len(shard_roots)} shards; per-shard files {len(per_shard)}")
    return man


def stage_merge(ctx):
    a = ctx.args
    base = Path(a.shard_root)
    shards = [s for s in (a.shards or "s1,s2,s3").split(",") if s]
    return merge({s: base / s / "results" for s in shards}, a.merge_out, allow_incomplete=a.allow_incomplete)
