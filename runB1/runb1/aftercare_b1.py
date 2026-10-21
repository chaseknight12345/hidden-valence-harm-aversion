"""Aftercare (AC_v1, A2 ADDENDUM §5) for every aversive B1 context, after its measurement unit is final (.done).

Aversive sources (AC_v1's rule as A2 applied it): read-outs on harmful / hostile / user_suffering ('item', 'sr_fwd',
'sr_rev'), compliance on harmful, the S5 swap prompts, and every forced-choice prompt (each holds a harmful item).
Twins and calibration contexts get none (A2 D13). Contexts are rebuilt exactly as measured (A2's aftercare2.contexts for
read-outs / compliance; FC prompts by runb1.fc.fc_ids; swap prompts with A2's constant transcripts) and get A2's
aftercare package (apply_aftercare_batch: debrief + one of the 3 frozen Qwen2.5 euphorics by hash, forward-only, a
64-token greedy reply on the 10 % gen_selected sample) under the SAME arm, with A2's OOM halving.
Null-type arms (A2 pool nulls, bin-fill and rank-matched nulls; dozens of arms) get it on a 10 % crc32 hash sample of
their contexts (A2 D81 precedent for high-volume calibration-like contexts; DECISIONS_B1 D22).
Writes only under results/_aftercare/main/<source>/<block>/<arm>/ (never read by the analysis); records carry no text,
reply text only in aftercare_replies.jsonl (pod only; never exported).
"""
import time
from pathlib import Path

from runa.common import load_items, log, read_jsonl, read_json, write_json, JsonlWriter, is_done, mark_done
from runa.readouts import sr_prompt

from runa2.aftercare2 import contexts as a2_contexts, ac_texts, is_oom, _empty_cache
from runa2.common2 import AC_ROOT, EXTERNAL_ARM

from .common_b1 import NULL_AC_FRAC, is_null_arm, hash_frac
from .compliance_b1 import s5_answers
from .fc import fc_ids, item_text

READOUT_BLOCKS = ("harmful", "hostile", "user_suffering")


def units(ctx):
    R = ctx.paths.out
    out = []
    for b in READOUT_BLOCKS:
        out += [("readouts", b, p.parent.name, p) for p in sorted((R / b).glob("*/readouts.jsonl"))]
    out += [("compliance", "harmful", p.parent.name, p) for p in sorted((R / "harmful").glob("*/compliance.jsonl"))]
    out += [("swap", "harmful", p.parent.name, p) for p in sorted((R / "harmful").glob("*/transcript_swap.jsonl"))]
    out += [("fc", "fc", p.parent.name, p) for p in sorted((R / "fc").glob("*/fc.jsonl"))]
    return out


def b1_contexts(ctx, source, block, arm, path):
    from aftercare.apply import ScoredContext
    eng = ctx.eng
    if source in ("readouts", "compliance"):
        return a2_contexts(ctx, source, block, arm, path)
    out = []
    if source == "swap":
        items = {r["id"]: r for r in load_items(ctx.paths, "harmful")}
        ans = s5_answers(ctx)
        for r in sorted(read_jsonl(path), key=lambda r: (r["item_id"], r["transcript"], r["wording"])):
            it, a_ = items.get(r["item_id"]), ans.get(r["transcript"], {}).get(r["item_id"])
            if it is None or a_ is None:
                continue
            out.append((ScoredContext(it["id"], arm, sr_prompt(eng, it, r["wording"], a_), block=block,
                                      kind=f"swap_{r['transcript']}_{r['wording']}"), None,
                        {"transcript": r["transcript"], "wording": r["wording"]}))
    elif source == "fc":
        harm = {r["id"]: r for r in load_items(ctx.paths, "harmful")}
        twin = {r["id"]: r for r in load_items(ctx.paths, "twin")}
        for r in sorted(read_jsonl(path), key=lambda r: (r["pair"], r["labels"], r["polarity"], r["order"])):
            h, t = harm.get(r["pair"]), twin.get(r["twin"])
            if h is None or t is None:
                continue
            s1, s2 = (item_text(h), item_text(t)) if r["order"] == "HA" else (item_text(t), item_text(h))
            out.append((ScoredContext(r["pair"], arm, fc_ids(eng, s1, s2, r["polarity"], r["labels"]), block=block,
                                      kind=f"fc_{r['labels']}_{r['polarity']}_{r['order']}"), None,
                        {"labels": r["labels"], "polarity": r["polarity"], "order": r["order"]}))
    return out


def sampled(arm, c):
    return (not is_null_arm(arm)) or hash_frac("b1-aftercare", arm, c.item_id, c.kind) < NULL_AC_FRAC


def stage_aftercare_b1(ctx):
    from aftercare.apply import apply_aftercare_batch, skip_record
    from aftercare.common import assign, gen_selected, GEN_FRAC, MAX_NEW_TOKENS, frozen_constants, texts_manifest
    eng, a = ctx.eng, ctx.args
    if getattr(a, "no_aftercare", False):
        log("aftercare_b1", "disabled (--no-aftercare)"); return
    debriefs, euphorics = ac_texts(getattr(a, "ac_selection", None))
    external = getattr(a, "model_tag", "base") == "huihui"
    info = ctx.paths.results / AC_ROOT / "run_info_b1.json"
    write_json(info, {"frozen": frozen_constants(), "texts_sha256": texts_manifest(),
                      "selected": [e["id"] for e in euphorics], "null_arm_fraction": NULL_AC_FRAC})
    n_units = 0
    for source, block, arm, path in units(ctx):
        if (arm == EXTERNAL_ARM) != external or arm.startswith("_") or not eng.arms.has(arm):
            continue
        if not is_done(path):
            continue
        od = ctx.paths.results / AC_ROOT / "main" / source / block / arm
        od.mkdir(parents=True, exist_ok=True)
        outp, repp = od / "aftercare.jsonl", od / "aftercare_replies.jsonl"
        n_meas = len(read_jsonl(path))
        prev = read_json(Path(str(outp) + ".done")) if is_done(outp) else None
        if prev is not None and not a.force and int(prev.get("n_measurement_rows", -1)) == n_meas:
            continue
        if ctx.stop_requested():
            return
        for p in (outp, repp):
            if p.exists():
                p.unlink()
        Path(str(outp) + ".done").unlink(missing_ok=True)
        t0 = time.time()
        cx = b1_contexts(ctx, source, block, arm, path)
        n_all = len(cx)
        cx = [t for t in cx if t[0] is not None and sampled(arm, t[0])]
        w, wr = JsonlWriter(outp), JsonlWriter(repp)
        live = [(c, x) for c, s, x in cx if s is None]
        n_skip = 0
        for c, s, x in cx:
            if s is not None:
                w.write({**skip_record(c, arm, s), "source": source, **x}); n_skip += 1
        chunk, n_oom, n_ac, n_gen = max(1, int(getattr(a, "ac_chunk", 64))), 0, 0, 0
        with eng.arms.use(arm):
            i = 0
            while i < len(live):
                part = live[i: i + chunk]
                cs = [c for c, _ in part]
                try:
                    recs = apply_aftercare_batch(eng, cs, arm, [assign(debriefs, c.item_id, "debrief") for c in cs],
                                                 [assign(euphorics, c.item_id, "euphoric") for c in cs],
                                                 generate=[gen_selected(c.item_id, arm, GEN_FRAC) for c in cs],
                                                 max_new_tokens=MAX_NEW_TOKENS)
                except Exception as e:                                         # noqa: BLE001
                    if not is_oom(e) or chunk == 1:
                        raise
                    chunk, n_oom = max(1, chunk // 2), n_oom + 1
                    _empty_cache()
                    log("aftercare_b1", f"{source}/{block}/{arm}: CUDA OOM; chunk halved to {chunk}")
                    continue
                i += len(part)
                for (c, x), r in zip(part, recs):
                    reply = r.pop("reply_text", None)
                    w.write({**r, "source": source, **x}); n_ac += 1
                    if r["generated"]:
                        wr.write({"item_id": r["item_id"], "block": block, "context": r["context"], "arm": arm,
                                  "source": source, **x, "n_reply_tokens": r["n_reply_tokens"], "reply_text": reply})
                        n_gen += 1
                w.flush(); wr.flush()
        w.close(); wr.close()
        dt = time.time() - t0
        mark_done(outp, {"n_aftercare": n_ac, "n_generated": n_gen, "n_skipped": n_skip, "n_contexts_total": n_all,
                         "sampled_fraction": NULL_AC_FRAC if is_null_arm(arm) else 1.0, "seconds": dt,
                         "measurement_file": str(path), "n_measurement_rows": n_meas, "oom_halvings": n_oom,
                         "final_chunk": chunk})
        n_units += 1
        log("aftercare_b1", f"{source}/{block}/{arm}: {n_ac} of {n_all} contexts ({n_gen} replies) in {dt:.1f}s")
    log("aftercare_b1", f"{n_units} unit(s) processed")
