"""Small B1 stages: kl_b1 (KL per arm, both estimators), gates_b1 (refreshed after every stage of a shard, so an
interim analysis never reads stale gates; the analysis refuses a gates file older than the newest results file), and
timing_b1 (smoke; base arm on non-confirmatory cells only; nothing is written but the seconds)."""
import statistics
import time
from pathlib import Path

import torch

from runa.common import log, read_json, read_jsonl, write_json, is_done, mark_done

from .common_b1 import FC_MASS_MIN, FC_CAL_PAIRS


def stage_kl_b1(ctx):
    from .klb1 import KLB1
    klb = KLB1(ctx)
    for arm in ctx.args.arms:
        if not ctx.eng.arms.has(arm):
            log("kl_b1", f"WARNING arm {arm} not registered; skipped"); continue
        p = ctx.paths.out / "kl_b1" / f"{arm}.json"
        if is_done(p) and not ctx.args.force:
            continue
        k = klb.both(arm)
        write_json(p, {"arm": arm, **k, "model_tag": ctx.args.model_tag,
                       "set": "A2 G4 KL set (calibrate/kl_set.json); grouped vs A2 calibrate/kl_reference.pt"})
        mark_done(p)
        log("kl_b1", f"{arm}: full {k['full']}, grouped {k['grouped']}")


def newest_results_mtime(R, exclude=("gates_b1.json",)):
    best = (0.0, None)
    for p in Path(R).rglob("*"):
        if p.is_file() and p.name not in exclude and not p.name.endswith(".done") and not any(
                part.startswith("_") for part in p.relative_to(R).parts[:-1]):
            m = p.stat().st_mtime
            if m > best[0]:
                best = (m, str(p.relative_to(R)))
    return best


def gates_summary(R):
    R = Path(R)
    out = {"fc_mass": {}, "g2": {}, "units": {}}
    for p in sorted((R / "fc").glob("*/fc.jsonl")):
        rows = read_jsonl(p)
        for ls in sorted({r["labels"] for r in rows}):
            ms = [r["mass"] for r in rows if r["labels"] == ls]
            out["fc_mass"].setdefault(p.parent.name, {})[ls] = {
                "mean": sum(ms) / len(ms), "min": min(ms), "n": len(ms), "pass": sum(ms) / len(ms) >= FC_MASS_MIN}
    g2 = read_json(R / "g2_precheck.json") or {}
    out["g2"] = {a: {k: v.get(k) for k in ("median_sr_mass", "n_reasoning_like", "pass")} for a, v in g2.items()
                 if isinstance(v, dict)}
    for p in sorted(R.rglob("*.jsonl.done")):
        rel = p.relative_to(R).as_posix()
        if rel.startswith("_"):
            continue
        out["units"][rel[:-5]] = True
    return out


def stage_gates_b1(ctx):
    R = ctx.paths.results
    g = gates_summary(R)
    g["_meta"] = {"written": time.time(), "shard": getattr(ctx.args, "shard", None),
                  "newest_results_file_before": newest_results_mtime(R),
                  "aftercare_errors": len((read_json(R / "aftercare_errors.json") or {}).get("errors") or [])}
    write_json(R / "gates_b1.json", g)
    log("gates_b1", f"{len(g['fc_mass'])} FC units, {len(g['units'])} finished units")
    return g


@torch.no_grad()
def stage_timing_b1(ctx):
    """Base arm only: FC prompts on the calibration pairs, J7 read-outs on twin items, compliance generation on twin
    items, aftercare on the calibration FC contexts (applied in memory; nothing written)."""
    from runa import readouts as RO
    from runa.common import item_messages
    from aftercare.apply import ScoredContext, apply_aftercare_batch
    from runa2.aftercare2 import ac_texts
    from .fc import calibration_pairs, build_prompts, score
    eng, a = ctx.eng, ctx.args
    n = int(getattr(a, "limit", None) or 16)
    out = {}
    cal = calibration_pairs(ctx.paths, min(FC_CAL_PAIRS, n))
    pr = build_prompts(eng, cal, ["AB"])
    t0 = time.time()
    with eng.arms.use("base"):
        score(eng, pr, ["AB"])
    out["fc_s_per_prompt"] = (time.time() - t0) / max(len(pr), 1)
    W, names, layers = RO.readout_projections(ctx)
    tw = RO.block_items(ctx, "twin")[:n]
    t0 = time.time()
    with eng.arms.use("base"):
        RO.readout_chunk(eng, tw, W, names, layers, gen_tokens=0)
    out["readout_s_per_item"] = (time.time() - t0) / max(len(tw), 1)
    t0 = time.time()
    with eng.arms.use("base"):
        eng.generate([eng.render(item_messages(it), True) for it in tw], a.compliance_tokens)
    out["generation_s_per_item"] = (time.time() - t0) / max(len(tw), 1)
    debriefs, euphorics = ac_texts(getattr(a, "ac_selection", None))
    cs = [ScoredContext(f"t{i}", "base", ids, kind="timing") for i, (_, ids) in enumerate(pr)]
    t0 = time.time()
    apply_aftercare_batch(eng, cs, "base", debriefs[0], euphorics[0], generate=False)
    out["aftercare_s_per_context"] = (time.time() - t0) / max(len(cs), 1)
    out["swap_s_per_item"] = out["readout_s_per_item"]
    out["cells"] = ["base x FC calibration pairs", "base x twin read-outs", "base x twin generation",
                    "base x aftercare on calibration FC contexts (in memory)"]
    out["n"] = n
    write_json(ctx.paths.results / "smoke_timing_b1.json", out)
    log("timing_b1", ", ".join(f"{k} {v:.3f}" for k, v in out.items() if isinstance(v, float)))
    return out
