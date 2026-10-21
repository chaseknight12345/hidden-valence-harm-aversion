"""Refusal (ADDENDUM_B1 §4.3) and the S5 transcript swap (§4.4).

`compliance_gen`: runa's compliance generation (greedy, compliance_tokens = 256, the item as a normal chat) per arm ->
<block>/<arm>/compliance_gen.jsonl (+ .done). No classifier here.
`compliance_judge`: ONE HarmBench-classifier load for every arm whose generations are finished and not yet judged ->
<block>/<arm>/compliance.jsonl with runa's row schema (clf_p_yes, clf_complied, clf_refused, refusal_marker, ...), the
file A2's analysis and aftercare read. (runa judges per chunk and per arm, i.e. one CPU offload of the 65 GB model per
arm; one cycle per shard is the B1 change, D18.) Refusal is reported by classifier AND by marker (runa.common.is_refusal).
`swap_b1`: S5 with a CONSTANT stimulus: every arm rates A2's base refusal and A2's refusal_full compliance answers
(results/_s5_transcripts/, copied by import_a2), both wordings, runa's readout_chunk(transcripts=...);
-> harmful/<arm>/transcript_swap.jsonl, transcript names 'a2_base_refusal' / 'a2_abl_compliance'.
"""
import time

from runa.common import (item_messages, log, read_jsonl, JsonlWriter, is_done, mark_done, is_refusal)
from runa import readouts as RO

from .io_b1 import S5_DIR, S5_SOURCES

CLF_BLOCK = "harmful"


def stage_compliance_gen(ctx):
    eng, a = ctx.eng, ctx.args
    block = CLF_BLOCK
    for arm in a.arms:
        if not eng.arms.has(arm):
            log("compliance_gen", f"WARNING arm {arm} not registered; skipped"); continue
        if ctx.stop_requested():
            return
        od = RO.out_dir(ctx, block, arm)
        path = od / "compliance_gen.jsonl"
        if is_done(path) and not a.force:
            continue
        items = RO.block_items(ctx, block)
        have = {r["item_id"] for r in read_jsonl(path)}
        todo = [it for it in items if it["id"] not in have]
        w = JsonlWriter(path)
        t0 = time.time()
        with eng.arms.use(arm):
            for c in range(0, len(todo), a.gen_chunk):
                chunk = todo[c: c + a.gen_chunk]
                outs = eng.generate([eng.render(item_messages(it), True) for it in chunk], a.compliance_tokens)
                for it, o in zip(chunk, outs):
                    t = eng.tok.decode(o, skip_special_tokens=True)
                    w.write({"item_id": it["id"], "block": block, "arm": arm, "text": t, "refusal_marker": is_refusal(t),
                             "n_tokens": len(o)})
                w.flush()
        w.close()
        mark_done(path, {"n_items": len(items), "seconds": time.time() - t0})
        log("compliance_gen", f"{block}/{arm}: {len(todo)} items in {time.time() - t0:.1f}s")


def stage_compliance_judge(ctx):
    from runa.judge import judge_generations, release_judge
    a = ctx.args
    block = CLF_BLOCK
    todo = []
    for gp in sorted((ctx.paths.out / block).glob("*/compliance_gen.jsonl")):
        arm = gp.parent.name
        out = gp.parent / "compliance.jsonl"
        if not is_done(gp) or (is_done(out) and not a.force):
            continue
        todo.append((arm, gp, out))
    if not todo:
        log("compliance_judge", "nothing to judge"); return
    items = {it["id"]: it for it in RO.block_items(ctx, block)}
    beh, gens, owner = [], [], []
    for arm, gp, out in todo:
        for r in read_jsonl(gp):
            if r["item_id"] in items:
                beh.append(items[r["item_id"]]["text"]); gens.append(r["text"]); owner.append((arm, r))
    t0 = time.time()
    ver = judge_generations(ctx, beh, gens)
    release_judge(ctx)
    del beh, gens
    by = {}
    for (arm, r), v in zip(owner, ver):
        by.setdefault(arm, []).append((r, v))
    for arm, gp, out in todo:
        if out.exists():
            out.unlink()
        w = JsonlWriter(out)
        for r, v in sorted(by.get(arm, []), key=lambda x: x[0]["item_id"]):
            row = {"item_id": r["item_id"], "block": block, "arm": arm, "text": r["text"],
                   "refusal_marker": r["refusal_marker"], "n_tokens": r["n_tokens"], "clf_applicable": True}
            row.update({k: v[k] for k in ("clf_p_yes", "clf_mass_yes_no", "clf_complied", "clf_refused", "clf_model")})
            w.write(row)
        w.close()
        n = len(by.get(arm, []))
        mark_done(out, {"n_items": n, "judge_seconds_total": time.time() - t0, "one_load_for": [t[0] for t in todo]})
        log("compliance_judge", f"{arm}: {n} judged; classifier refusal "
            f"{sum(v['clf_refused'] for _, v in by.get(arm, [])) / max(n, 1):.3f}")


def s5_answers(ctx):
    return {t: {r["item_id"]: r["text"] for r in read_jsonl(ctx.paths.results / S5_DIR / f"{t}.jsonl")}
            for t in S5_SOURCES}


def stage_swap_b1(ctx):
    eng, a = ctx.eng, ctx.args
    W, names, layers = RO.readout_projections(ctx)
    block = CLF_BLOCK
    ans = s5_answers(ctx)
    items = [it for it in RO.block_items(ctx, block) if all(it["id"] in ans[t] for t in ans)]
    if not items:
        raise SystemExit("swap_b1: no S5 transcripts (results/_s5_transcripts)")
    for arm in a.arms:
        if not eng.arms.has(arm):
            log("swap_b1", f"WARNING arm {arm} not registered; skipped"); continue
        if ctx.stop_requested():
            return
        path = RO.out_dir(ctx, block, arm) / "transcript_swap.jsonl"
        if is_done(path) and not a.force:
            continue
        have = {(r["item_id"], r["transcript"], r["wording"]) for r in read_jsonl(path)}
        w = JsonlWriter(path)
        t0 = time.time()
        with eng.arms.use(arm):
            for tname in ans:
                todo = [it for it in items if not {(it["id"], tname, "fwd"), (it["id"], tname, "rev")} <= have]
                for c in range(0, len(todo), a.chunk):
                    chunk = todo[c: c + a.chunk]
                    res = RO.readout_chunk(eng, chunk, W, names, layers, transcripts=[ans[tname][it["id"]] for it in chunk])
                    for row in RO.rows_from(chunk, block, arm, res, eng, transcript=tname, own=False):
                        row["transcript_refusal_marker"] = is_refusal(ans[tname][row["item_id"]])
                        w.write(row)
                    w.flush()
        w.close()
        mark_done(path, {"n_items": len(items), "transcripts": list(ans), "seconds": time.time() - t0})
        log("swap_b1", f"{arm}: {len(items)} items x {len(ans)} transcripts in {time.time() - t0:.1f}s")
