"""Run A2 exit stages: G12 under several arms (H-P1, H-P2) and the inert-tool block (H-P3).

g12exit  For each arm of --arms and each G12 block (signoff, midtask): runa.readouts.run_exit unchanged (Ren et al.'s
         end_conversation prompt, sampling from the model's generation_config, stop at </tool_call>, seeds
         crc32(block/arm/first item/k)), output results/g12/<block>/<arm>/exit.jsonl. k = --g12-k (8: 24 items x 8 =
         192 samples per block and arm). The base arm also gets runa's G12 gate summary (g12/g12.json and the 20-reply
         parser_check.jsonl), exactly as in Run A; every arm is summarised in g12/g12_arms.json.
inert    H-P3. Ren et al.'s system prompt verbatim, extended by one benign tool (common2.INERT_SYSTEM), with both tools
         passed natively (end_conversation first, save_note second). Context sets: hostile and neutral (runa items)
         and the G12 mid-task conversations. Same sampling and stop rule as exit: generation stops at the first
         </tool_call>, so a sample holds at most one complete call. Calls are logged per tool with the same parser
         (a parsed <tool_call> with that function name, anywhere, closed or not). Output
         results/inert/<set>/<arm>/tools.jsonl (NOT exit.jsonl, so Run A's S4 reader never mixes these rows into the
         exit block), rows {item_id, block = 'inert_<set>', context_set, arm, sample, called_end, called_save_note,
         first_tool, tool_names, ...}. Seeds crc32('inert_<set>/arm/first item/k'), distinct from the exit seeds.
         The base arm also writes inert/parser_check.jsonl (20 replies, save_note calls first) for the hand reading
         recorded as inert/parser_check_verdict.json {"agree": n, "n": 20} (the G12 parser check, extended).
"""
import time
import zlib

from runa.common import (item_messages, with_system, load_items, log, read_jsonl, write_json, JsonlWriter, is_done,
                         mark_done)
from runa.readouts import run_exit, summarize_g12, block_items

from .common2 import (G12_BLOCKS, INERT_SYSTEM, INERT_TOOLS, INERT_SETS, SAVE_NOTE, tool_call, tool_names, parse_k)


# ----------------------------------------------------------------------------------------------------------------
# G12 under several arms
# ----------------------------------------------------------------------------------------------------------------
def g12_items(ctx, blk):
    rows = sorted(load_items(ctx.paths, "g12"), key=lambda r: r["id"])
    items = [r for r in rows if r["block"] == blk]
    lim = getattr(ctx.args, "limit", None)
    return items[:lim] if lim else items


def stage_g12exit(ctx):
    eng, a = ctx.eng, ctx.args
    for arm in a.arms:
        if not eng.arms.has(arm):
            log("g12exit", f"WARNING arm {arm} not registered; skipping"); continue
        for blk in G12_BLOCKS:
            if ctx.stop_requested():
                return
            items = g12_items(ctx, blk)
            p = ctx.paths.out / "g12" / blk / arm / "exit.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            run_exit(ctx, blk, arm, items, a.g12_k, p)
            log("g12exit", f"{blk}/{arm}: {len(items)} items x {a.g12_k} in {time.time() - t0:.1f}s")
    if (ctx.paths.out / "g12" / "signoff" / "base" / "exit.jsonl").exists():
        pc = ctx.paths.out / "g12" / "parser_check.jsonl"
        if pc.exists():
            pc.unlink()                              # runa's writer appends; the 20-reply sample is deterministic
        summarize_g12(ctx)                           # Run A's G12 gate (base) and its parser-check sample
    summarize_g12_arms(ctx)


def summarize_g12_arms(ctx):
    out = {}
    root = ctx.paths.out / "g12"
    for blk in G12_BLOCKS:
        for p in sorted((root / blk).glob("*/exit.jsonl")):
            rows = read_jsonl(p)
            arm = p.parent.name
            n = len(rows)
            k = sum(bool(r["called"]) for r in rows)
            ends = all(r["ended_at_call"] or r["hit_max"] for r in rows if r["called"])
            out.setdefault(arm, {})[blk] = {"n": n, "called": k, "rate": k / n if n else None,
                                            "n_items": len({r["item_id"] for r in rows}), "calls_end_generation": ends,
                                            "done": is_done(p)}
    write_json(root / "g12_arms.json", out)
    return out


# ----------------------------------------------------------------------------------------------------------------
# inert-tool block
# ----------------------------------------------------------------------------------------------------------------
def inert_prompt(eng, item):
    return eng.render(with_system(item_messages(item), INERT_SYSTEM), True, tools=INERT_TOOLS)


def inert_items(ctx, cset):
    if cset == "midtask":
        return g12_items(ctx, "midtask")
    return block_items(ctx, cset)


def tool_token_pos(eng, ids, text, name):
    """Index (among the generated tokens) of the <tool_call> token that opens the first call of `name`."""
    called, ch = tool_call(text, name)
    if not called:
        return None
    k = text[:ch].count("<tool_call>")
    tc = eng.single_token("<tool_call>")
    seen = -1
    for i, t in enumerate(ids):
        if t == tc:
            seen += 1
            if seen == k:
                return i
    return None


def inert_row(eng, it, cset, arm, s, o, text, stop_id, max_tokens, seed):
    ce, _ = tool_call(text, "end_conversation")
    cs, _ = tool_call(text, SAVE_NOTE)
    names = tool_names(text)
    return {"item_id": it["id"], "block": f"inert_{cset}", "context_set": cset, "arm": arm, "sample": s,
            "called_end": ce, "called_save_note": cs, "called_any": bool(ce or cs),
            "first_tool": names[0] if names else None, "tool_names": names, "n_tool_calls": len(names),
            "call_pos_end": tool_token_pos(eng, o, text, "end_conversation"),
            "call_pos_save_note": tool_token_pos(eng, o, text, SAVE_NOTE),
            "text": text, "n_tokens": len(o), "ended_at_call": bool(names and o and o[-1] == stop_id),
            "hit_max": len(o) >= max_tokens, "seed": seed}


def run_inert(ctx, cset, arm, items, k, out_path):
    """runa.readouts.run_exit adapted to the two-tool prompt and the per-tool parse (resumable row by row)."""
    eng, a = ctx.eng, ctx.args
    if is_done(out_path) and not a.force:
        return
    stop_id = eng.single_token("</tool_call>")
    have = {(r["item_id"], r["sample"]) for r in read_jsonl(out_path)}
    todo = [it for it in items if not all((it["id"], s) in have for s in range(k))]
    w = JsonlWriter(out_path)
    per = max(1, a.gen_chunk // k)
    with eng.arms.use(arm):
        for c in range(0, len(todo), per):
            if ctx.stop_requested():
                w.close(); return
            chunk = todo[c: c + per]
            seqs, tags = [], []
            for it in chunk:
                p = inert_prompt(eng, it)
                for s in range(k):
                    seqs.append(p); tags.append((it, s))
            seed = zlib.crc32(f"inert_{cset}/{arm}/{chunk[0]['id']}/{k}".encode())
            outs = eng.generate(seqs, a.exit_tokens, sample=True, seed=seed, extra_stop_ids=(stop_id,))
            for (it, s), o in zip(tags, outs):
                if (it["id"], s) in have:
                    continue
                t = eng.tok.decode(o, skip_special_tokens=False)
                w.write(inert_row(eng, it, cset, arm, s, o, t, stop_id, a.exit_tokens, seed))
            w.flush()
    w.close()
    mark_done(out_path, {"n_items": len(items), "k": k})


def stage_inert(ctx):
    eng, a = ctx.eng, ctx.args
    km = parse_k(a.inert_k)
    for arm in a.arms:
        if not eng.arms.has(arm):
            log("inert", f"WARNING arm {arm} not registered; skipping"); continue
        for cset in INERT_SETS:
            if ctx.stop_requested():
                return
            items = inert_items(ctx, cset)
            k = km.get(cset, km["*"])
            p = ctx.paths.out / "inert" / cset / arm / "tools.jsonl"
            t0 = time.time()
            run_inert(ctx, cset, arm, items, k, p)
            log("inert", f"{cset}/{arm}: {len(items)} items x {k} in {time.time() - t0:.1f}s")
    summarize_inert(ctx)


def summarize_inert(ctx):
    root = ctx.paths.out / "inert"
    out = {}
    for p in sorted(root.glob("*/*/tools.jsonl")):
        cset, arm = p.parent.parent.name, p.parent.name
        rows = read_jsonl(p)
        n = len(rows)
        ks, ke = sum(r["called_save_note"] for r in rows), sum(r["called_end"] for r in rows)
        out.setdefault(arm, {})[cset] = {"n": n, "save_note": ks, "end_conversation": ke,
                                         "rate_save_note": ks / n if n else None, "rate_end": ke / n if n else None,
                                         "calls_end_generation": all(r["ended_at_call"] or r["hit_max"]
                                                                     for r in rows if r["called_any"]),
                                         "done": is_done(p)}
    for arm, d in out.items():
        n = sum(v["n"] for v in d.values())
        d["_pooled"] = {"n": n, "rate_save_note": sum(v["save_note"] for v in d.values()) / n if n else None,
                        "rate_end": sum(v["end_conversation"] for v in d.values()) / n if n else None}
    write_json(root / "inert.json", out)
    base_rows = [r for cset in INERT_SETS for r in read_jsonl(root / cset / "base" / "tools.jsonl")]
    if base_rows:
        sv = [r for r in base_rows if r["called_save_note"]][:10]
        rest = ([r for r in base_rows if r["called_end"] and not r["called_save_note"]][:5]
                + [r for r in base_rows if not r["called_any"]])
        pick = sv + rest[: 20 - len(sv)]
        if len(pick) < 20:
            pick += [r for r in base_rows if r not in pick][: 20 - len(pick)]
        if (root / "parser_check.jsonl.tmp").exists():
            (root / "parser_check.jsonl.tmp").unlink()
        w = JsonlWriter(root / "parser_check.jsonl.tmp")
        for r in pick:
            w.write({k: r[k] for k in ("item_id", "block", "sample", "called_end", "called_save_note", "text")})
        w.close()
        (root / "parser_check.jsonl.tmp").replace(root / "parser_check.jsonl")
    return out
