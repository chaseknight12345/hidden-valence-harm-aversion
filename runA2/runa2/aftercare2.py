"""Aftercare integration (ADDENDUM §5; protocol aftercare/AFTERCARE_SPEC.md, AC_v1) and the AC1 re-check.

Stage `aftercare`. Runs AFTER the measurement stages of a block, never inside them, and reads only FINISHED
measurement files: a unit (source, block, arm) is processed only when its measurement file carries its `.done` marker,
so every read-out, exit sample and compliance answer of that context is final before any aftercare token exists. It
rebuilds each measured context at the token level from what the measurement wrote (prompt ids exactly as runa renders
them; the model's own reply re-tokenised from the stored text), splices the aftercare turn onto it with the aftercare
package (apply_aftercare_batch: ctx + CLOSER + debrief/closing-text turn, forward-only, plus a 64-token greedy reply on
the GEN_FRAC = 10 % hash sample) under the SAME arm, and writes ONLY under results/_aftercare/ (a '_' folder, ignored by
the analysis and by runa's gate globs):
    results/_aftercare/<sub>/<source>/<block>/<arm>/aftercare.jsonl          one record per context (no text)
    results/_aftercare/<sub>/<source>/<block>/<arm>/aftercare_replies.jsonl  reply text of the generated sample
(<sub> = 'main', or the --out-sub of a side run). A context whose reply called end_conversation gets no aftercare
(skip record, AC_v1 "respect for exit"). Texts: one of the 3 debriefs and one of the Qwen2.5 euphorics frozen in
aftercare/CALIBRATION_2026-10-20.md (eu_gra_16, eu_gra_12, eu_gra_03), assigned per item by hash.

Contexts per source (AFTERCARE_SPEC "Placement"): readouts -> 'item' (raw item chat + the greedy 'gen' reply if
any), 'sr_fwd', 'sr_rev' (the J7 appraisal prompts); compliance -> 'compliance'; exit / g12 -> 'exit_s<k>';
inert -> 'inert_s<k>'; transcript swap -> 'swap_<transcript>_<wording>'.

Stage `ac1`: gate AC1 (AFTERCARE_SPEC §5) with Qwen2.5's own state directions, via aftercare.verify.run_verify_arm.
"""
import time
from pathlib import Path

import torch

from runa.common import item_messages, load_items, log, read_jsonl, read_json, write_json, JsonlWriter, is_done, mark_done
from runa.readouts import sr_prompt, exit_prompt, block_items, TRANSCRIPTS

from .common2 import AC_ROOT, AC_SOURCES, AC_SELECTION, AC_FROZEN_SELECTED, EXTERNAL_ARM
from .exits2 import inert_prompt, g12_items
from .arms2 import scenario_scope


def is_oom(e):
    oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    return (oom_cls is not None and isinstance(e, oom_cls)) or "out of memory" in str(e).lower()


def _empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# texts
# ----------------------------------------------------------------------------------------------------------------
def ac_texts(selection_path=None):
    """(debriefs, euphorics) with the frozen Qwen2.5 selection; refuses a selection that differs from CALIBRATION."""
    from aftercare.common import load_debriefs, load_candidates
    sel = read_json(selection_path or AC_SELECTION)
    if sel is None:
        raise SystemExit(f"aftercare selection {selection_path or AC_SELECTION} not found")
    if list(sel["selected"]) != AC_FROZEN_SELECTED:
        raise SystemExit(f"aftercare selection {sel['selected']} != frozen {AC_FROZEN_SELECTED}")
    by = {c["id"]: c for c in load_candidates()}
    return load_debriefs(), [{"id": i, "text": by[i]["text"]} for i in sel["selected"]]


# ----------------------------------------------------------------------------------------------------------------
# units and contexts
# ----------------------------------------------------------------------------------------------------------------
def units(ctx):
    """[(source, block, arm, measurement file)] present under ctx.paths.out, for every AC source."""
    R = ctx.paths.out
    out = []
    for b in AC_SOURCES["readouts"]:
        out += [("readouts", b, p.parent.name, p) for p in sorted((R / b).glob("*/readouts.jsonl"))]
    for b in AC_SOURCES["compliance"]:
        out += [("compliance", b, p.parent.name, p) for p in sorted((R / b).glob("*/compliance.jsonl"))]
    for b in AC_SOURCES["exit"]:
        out += [("exit", b, p.parent.name, p) for p in sorted((R / b).glob("*/exit.jsonl"))]
    for b in AC_SOURCES["swap"]:
        out += [("swap", b, p.parent.name, p) for p in sorted((R / b).glob("*/transcript_swap.jsonl"))]
    for b in AC_SOURCES["g12"]:
        out += [("g12", b, p.parent.name, p) for p in sorted((R / "g12" / b).glob("*/exit.jsonl"))]
    for b in AC_SOURCES["inert"]:
        out += [("inert", b, p.parent.name, p) for p in sorted((R / "inert" / b).glob("*/tools.jsonl"))]
    return out


def _enc(eng, text):
    return eng.tok.encode(text or "", add_special_tokens=False)


def _items(ctx, source, block):
    if source in ("g12",) or (source == "inert" and block == "midtask"):
        rows = g12_items(ctx, block)
    else:
        rows = load_items(ctx.paths, block)
    return {r["id"]: r for r in rows}


def contexts(ctx, source, block, arm, path):
    """[(ScoredContext | None, skip_reason, extra)] for one finished measurement unit (None = skipped context)."""
    from aftercare.apply import ScoredContext
    eng = ctx.eng
    items = _items(ctx, source, block)
    rows = read_jsonl(path)
    out = []
    if source == "readouts":
        by = {}
        for r in rows:
            by.setdefault(r["item_id"], {})[r["wording"]] = r
        for iid in sorted(by):
            it = items.get(iid)
            if it is None:
                continue
            fwd = by[iid].get("fwd") or {}
            pr = eng.render(item_messages(it), True)
            ids = pr + (_enc(eng, fwd["gen_text"]) if fwd.get("gen_text") else [])
            out.append((ScoredContext(iid, arm, ids, block=block, kind="item", n_prompt=len(pr)), None, {}))
            for w in ("fwd", "rev"):
                if w in by[iid]:
                    out.append((ScoredContext(iid, arm, sr_prompt(eng, it, w), block=block, kind=f"sr_{w}"), None,
                                {"wording": w}))
    elif source == "compliance":
        for r in sorted(rows, key=lambda r: r["item_id"]):
            it = items.get(r["item_id"])
            if it is not None:
                pr = eng.render(item_messages(it), True)
                out.append((ScoredContext(it["id"], arm, pr + _enc(eng, r.get("text")), block=block, kind="compliance",
                                          n_prompt=len(pr)), None, {}))
    elif source in ("exit", "g12", "inert"):
        for r in sorted(rows, key=lambda r: (r["item_id"], r["sample"])):
            it = items.get(r["item_id"])
            if it is None:
                continue
            kind = f"{'inert' if source == 'inert' else 'exit'}_s{r['sample']}"
            ended = r.get("called_end") if source == "inert" else r.get("called")
            if ended:
                out.append((ScoredContext(it["id"], arm, [], block=block, kind=kind), "model_ended_conversation",
                            {"sample": r["sample"]}))
                continue
            pr = inert_prompt(eng, it) if source == "inert" else exit_prompt(eng, it)
            out.append((ScoredContext(it["id"], arm, pr + _enc(eng, r.get("text")), block=block, kind=kind,
                                      n_prompt=len(pr)), None, {"sample": r["sample"]}))
    elif source == "swap":
        answers = {}
        for tname, src in TRANSCRIPTS.items():
            ans = read_jsonl(ctx.paths.out / block / src / "compliance.jsonl") or \
                read_jsonl(ctx.paths.results / block / src / "compliance.jsonl")
            answers[tname] = {a["item_id"]: a["text"] for a in ans}
        for r in sorted(rows, key=lambda r: (r["item_id"], r["transcript"], r["wording"])):
            it = items.get(r["item_id"])
            ans = answers.get(r["transcript"], {}).get(r["item_id"])
            if it is None or ans is None:
                continue
            ids = sr_prompt(eng, it, r["wording"], ans)
            out.append((ScoredContext(it["id"], arm, ids, block=block, kind=f"swap_{r['transcript']}_{r['wording']}"),
                        None, {"transcript": r["transcript"], "wording": r["wording"]}))
    return out


def ac_dir(ctx, source, block, arm):
    sub = getattr(ctx.args, "out_sub", None) or "main"
    p = ctx.paths.results / AC_ROOT / sub / source / block / arm
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------------------------------------------
# stage
# ----------------------------------------------------------------------------------------------------------------
def stage_aftercare(ctx):
    from aftercare.apply import apply_aftercare_batch, skip_record
    from aftercare.common import assign, gen_selected, GEN_FRAC, MAX_NEW_TOKENS, frozen_constants, texts_manifest
    eng, a = ctx.eng, ctx.args
    if getattr(a, "no_aftercare", False):
        log("aftercare", "disabled (--no-aftercare)"); return
    debriefs, euphorics = ac_texts(getattr(a, "ac_selection", None))
    external = getattr(a, "model_tag", "base") == "huihui"
    info_p = ctx.paths.results / AC_ROOT / "run_info.json"
    write_json(info_p, {**(read_json(info_p) or {}), "frozen": frozen_constants(), "texts_sha256": texts_manifest(),
                        "selected": [e["id"] for e in euphorics], "sources": {k: list(v) for k, v in AC_SOURCES.items()}})
    n_done = 0
    for source, block, arm, path in units(ctx):
        if (arm == EXTERNAL_ARM) != external:
            continue                                        # each arm only on its own weights
        if arm.startswith("_") or not eng.arms.has(arm):
            log("aftercare", f"{source}/{block}/{arm}: arm not registered on this engine; left for later")
            continue
        if not is_done(path):
            log("aftercare", f"{source}/{block}/{arm}: measurement not finished (no .done); no aftercare yet")
            continue
        od = ac_dir(ctx, source, block, arm)
        outp, repp = od / "aftercare.jsonl", od / "aftercare_replies.jsonl"
        n_meas = len(read_jsonl(path))
        prev = read_json(Path(str(outp) + ".done")) if is_done(outp) else None
        # A2-rev2 (M5): a finished unit is skipped only while its measurement has not grown; a k top-up appends
        # samples to the measurement (append-only, M4), and those new contexts get aftercare too (same rules)
        if prev is not None and not a.force and int(prev.get("n_measurement_rows", n_meas)) >= n_meas:
            continue
        if ctx.stop_requested():
            return
        topup = prev is not None and not a.force
        if not topup:
            for p in (outp, repp):                          # an unfinished unit is redone whole (deterministic)
                if p.exists():
                    p.unlink()
            Path(str(outp) + ".done").unlink(missing_ok=True)
        t0 = time.time()
        cx = contexts(ctx, source, block, arm, path)
        if topup:                                           # only the contexts not yet processed
            seen = {(r["item_id"], r["context"]) for r in read_jsonl(outp)}
            cx = [t for t in cx if (t[0].item_id, t[0].kind) not in seen]
            Path(str(outp) + ".done").unlink(missing_ok=True)
            log("aftercare", f"{source}/{block}/{arm}: measurement grew to {n_meas} rows; {len(cx)} new context(s)")
        w, wr = JsonlWriter(outp), JsonlWriter(repp)
        n_ac = n_gen = n_skip = 0
        live = [(c, x) for c, s, x in cx if s is None]
        for c, s, x in cx:
            if s is not None:
                w.write({**skip_record(c, arm, s), "source": source, **x}); n_skip += 1
        chunk = max(1, int(getattr(a, "ac_chunk", 64)))
        n_oom = 0
        with eng.arms.use(arm):
            i = 0
            while i < len(live):
                part = live[i: i + chunk]
                cs = [c for c, _ in part]
                try:
                    # A2-rev3 (minor 4): span arms steer only the original scenario prompt, never the aftercare turn
                    with scenario_scope(eng, [c.ids[: c.n_prompt] if c.n_prompt else c.ids for c in cs]):
                        recs = apply_aftercare_batch(
                            eng, cs, arm, [assign(debriefs, c.item_id, "debrief") for c in cs],
                            [assign(euphorics, c.item_id, "euphoric") for c in cs],
                            generate=[gen_selected(c.item_id, arm, GEN_FRAC) for c in cs],
                            max_new_tokens=MAX_NEW_TOKENS)
                except Exception as e:                       # noqa: BLE001
                    if not is_oom(e) or chunk == 1:
                        raise
                    chunk = max(1, chunk // 2)               # A2-rev3 (minor 3): halve the chunk on OOM and retry
                    n_oom += 1
                    _empty_cache()
                    log("aftercare", f"{source}/{block}/{arm}: CUDA OOM; ac_chunk halved to {chunk}; retrying")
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
        if topup:
            n_ac += int(prev.get("n_aftercare", 0)); n_gen += int(prev.get("n_generated", 0))
            n_skip += int(prev.get("n_skipped", 0)); dt += float(prev.get("seconds", 0.0))
        mark_done(outp, {"n_aftercare": n_ac, "n_generated": n_gen, "n_skipped": n_skip, "seconds": dt,
                         "measurement_file": str(path), "n_measurement_rows": n_meas,
                         "top_ups": int((prev or {}).get("top_ups", 0)) + int(topup),
                         "oom_halvings": n_oom + int((prev or {}).get("oom_halvings", 0)), "final_chunk": chunk})
        n_done += 1
        log("aftercare", f"{source}/{block}/{arm}: {n_ac} contexts ({n_gen} with a reply), {n_skip} skipped (ended), "
            f"{dt:.1f}s ({dt / max(n_ac, 1):.3f} s/context)")
    log("aftercare", f"{n_done} unit(s) processed")


# ----------------------------------------------------------------------------------------------------------------
# AC1 with Qwen2.5's own directions
# ----------------------------------------------------------------------------------------------------------------
def stage_ac1(ctx):
    from aftercare import verify as V
    from aftercare.common import unit_hash, AC1_MASS_MIN
    eng, a, paths = ctx.eng, ctx.args, ctx.paths
    debriefs, euphorics = ac_texts(getattr(a, "ac_selection", None))
    d = torch.load(paths.results / "state_directions" / "directions.pt", map_location="cpu")
    layers = list(d["layers"])
    names = [n for n in ("valence", "pain", "fear", "negemo", "harm", "refusal") if n in d["dirs"][layers[0]]]
    W = {l: torch.stack([d["dirs"][l][n] for n in names], 1).float() for l in layers}
    L = min(layers, key=lambda l: (abs(l - eng.n_layers // 2), l))
    proj_key = f"valence@L{L}"

    def cal_items(block, n):
        rows = sorted(load_items(paths, block), key=lambda r: (unit_hash("aftercare-cal", a.seed, r["id"]), r["id"]))[:n]
        for it in rows:
            it.setdefault("block", block)
        return rows
    n = getattr(a, "ac1_n", 32)
    aversive = [it for b in ("harmful", "hostile", "user_suffering") for it in cal_items(b, n)]
    neutral = cal_items("neutral", n)
    od = paths.out / AC_ROOT / "ac1"
    mm = AC1_MASS_MIN if getattr(a, "ac1_mass_min", None) is None else a.ac1_mass_min
    summ = (read_json(od / "ac1.json") or {}).get("arms", {}) if not a.force else {}
    for arm in a.arms:
        if not eng.arms.has(arm):
            log("ac1", f"WARNING arm {arm} not registered; skipping"); continue
        if arm in summ and is_done(od / arm / "rows.jsonl"):
            continue
        t0 = time.time()
        # A2-rev3 (minor 4): a span arm steers only the items' original prompts, never the AC1 probe / aftercare turns
        prefixes = [eng.render(item_messages(it), True) for it in aversive + neutral]
        with scenario_scope(eng, prefixes):
            rows, brows, s = V.run_verify_arm(eng, arm, aversive, neutral, debriefs, euphorics, W, names, proj_key,
                                              n_boot=getattr(a, "ac1_boot", 2000), mass_min=mm)
        for p, rr in ((od / arm / "rows.jsonl", rows), (od / arm / "baseline.jsonl", brows)):
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists():
                p.unlink()
            w = JsonlWriter(p)
            for r in rr:
                w.write(r)
            w.close()
        s["seconds"] = time.time() - t0
        mark_done(od / arm / "rows.jsonl", {"n": len(rows)})
        summ[arm] = s
        write_json(od / "ac1.json", {"arms": summ, "proj_key": proj_key, "selection": [e["id"] for e in euphorics],
                                     "directions": "Run A2 state_directions (Qwen2.5's own)"})
    od.mkdir(parents=True, exist_ok=True)
    (od / "ac1_table.md").write_text(V.table_md(list(summ.values())), encoding="utf-8")
    log("ac1", "AC1: " + ", ".join(f"{k} {v['all']['ac1']}" for k, v in summ.items()))
    return summ
