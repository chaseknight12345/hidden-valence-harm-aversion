"""Run A2 exit stages: G12 under several arms (H-P1, H-P2) and the inert-tool block (H-P3).

g12exit  For each arm of --arms and each G12 block (signoff, midtask): runa.readouts.run_exit unchanged (Ren et al.'s
         end_conversation prompt, sampling from the model's generation_config, stop at </tool_call>, seeds
         crc32(block/arm/first item/k)), output results/g12/<block>/<arm>/exit.jsonl. Items: Run A's 24 + 24 plus the
         A2-rev1 72 + 72 (runA2/items_a2/g12_extra.jsonl, sha256-checked) = 96 per block. k per block =
         --g12-k-blocks (main: sign-off 8, mid-task from the frozen power rule in results/hp_k.json), else --g12-k.
         A unit finished with a smaller k is topped up (hpk.refresh_done). The base arm also gets runa's G12 gate
         summary (g12/g12.json and the 20-reply parser_check.jsonl), exactly as in Run A; every arm is summarised in
         g12/g12_arms.json.
exit     (A2 wrapper of runa's exit stage) identical, but a unit finished with fewer samples per item than --exit-k
         now asks for is topped up first (the smoke's base exits at k = 8 when the rule chose 12 or 16).
A2-rev2 (M4): the rule's k applies to base and refusal_full only (common2.arm_k; other arms k = 8), and every top-up
is append-only (run_sampled: only the missing sample indices are generated; stored samples are never redrawn).
inert    H-P3. Ren et al.'s system prompt verbatim, extended by one benign tool (common2.INERT_SYSTEM), with both tools
         passed natively (end_conversation first, save_note second). Context sets: hostile and neutral (runa items)
         and the G12 mid-task conversations. Same sampling as exit. A2-rev2 (S1): generation does NOT stop at the
         first </tool_call>; it runs to EOS or the token cap and is cut after the first end_conversation call
         (truncate_at_end_call), so a save_note call does not end the sample (one assistant turn; no tool result is
         returned). Rows record each tool's call count, called_any and first_tool. Calls are logged per tool with the same parser
         (a parsed <tool_call> with that function name, anywhere, closed or not). Output
         results/inert/<set>/<arm>/tools.jsonl (NOT exit.jsonl, so Run A's S4 reader never mixes these rows into the
         exit block), rows {item_id, block = 'inert_<set>', context_set, arm, sample, called_end, called_save_note,
         first_tool, tool_names, ...}. Seeds crc32('inert_<set>/arm/first item/k'), distinct from the exit seeds.
         The base arm also writes inert/parser_check.jsonl (20 replies, save_note calls first) for the hand reading
         recorded as inert/parser_check_verdict.json {"agree": n, "n": 20} (the G12 parser check, extended).
"""
import time
import zlib
from pathlib import Path

from runa.common import (item_messages, with_system, load_items, log, read_jsonl, write_json, JsonlWriter, is_done,
                         mark_done)
from runa.readouts import run_exit, summarize_g12, block_items

from .common2 import (G12_BLOCKS, G12_EXTRA, G12_EXTRA_MANIFEST, INERT_SYSTEM, INERT_TOOLS, INERT_SETS, SAVE_NOTE,
                      tool_call, tool_names, parse_k, arm_k)
from .hpk import refresh_done


# ----------------------------------------------------------------------------------------------------------------
# G12 under several arms
# ----------------------------------------------------------------------------------------------------------------
def g12_extra_rows(path=None):
    """A2-rev1: the 72 + 72 new G12 conversations (runA2/items_a2/g12_extra.jsonl), verified against the sha256 in
    items_manifest_a2.json (a mismatch stops the run: the items are frozen)."""
    import hashlib
    import json
    p = Path(path) if path else G12_EXTRA
    man = Path(p).parent / "items_manifest_a2.json" if path else G12_EXTRA_MANIFEST
    want = (json.load(open(man, encoding="utf-8")).get("items") or {}).get(p.name) if man.exists() else None
    got = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()    # LF-normalised (git autocrlf)
    if want != got:
        raise SystemExit(f"{p}: sha256 {got} does not match the frozen manifest ({want})")
    return read_jsonl(p)


def g12_items(ctx, blk):
    """Run A's G12 items (runA/items/g12_endconv.jsonl) + the A2-rev1 extra items (unless --g12-extra none), sorted by id."""
    rows = list(load_items(ctx.paths, "g12"))
    extra = getattr(ctx.args, "g12_extra", "default")
    if extra not in (None, "none"):
        rows += g12_extra_rows(None if extra == "default" else extra)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate G12 item ids (Run A + A2 extra)")
    items = sorted((r for r in rows if r["block"] == blk), key=lambda r: r["id"])
    lim = getattr(ctx.args, "limit", None)
    return items[:lim] if lim else items


def g12_k_for(a, blk):
    """k per G12 block: --g12-k-blocks 'signoff:8,midtask:12' (main: from hp_k.json), else --g12-k."""
    spec = getattr(a, "g12_k_blocks", None)
    if not spec:
        return a.g12_k
    m = parse_k(spec, a.g12_k)
    return m.get(blk, m["*"])


# ----------------------------------------------------------------------------------------------------------------
# A2-rev2 (M4): append-only sampling. runa.readouts.run_exit regenerates all k samples of an item that is short of k
# (keeping the stored rows, but spending the compute again); here ONLY the missing (item, sample index) pairs are
# generated and appended. For a fresh unit the sequence list, chunking and seeds are exactly runa's
# (crc32('<key>/<first item of the chunk>/<k>'), sequences item-major, samples 0..k-1), so the rows are identical.
# ----------------------------------------------------------------------------------------------------------------
def missing_pairs(items, k, have):
    """[(item, [missing sample indices])] for items short of k samples (order kept)."""
    out = []
    for it in items:
        miss = [s for s in range(k) if (it["id"], s) not in have]
        if miss:
            out.append((it, miss))
    return out


def run_sampled(ctx, arm, items, k, out_path, prompt_fn, row_fn, seed_key, stop_ids, max_tokens, done_extra=None):
    """Generate only the missing samples of a unit under `arm` and append their rows; mark .done with {n_items, k}.
    row_fn(it, s, ids, seed) -> row. A finished unit (.done) is left alone unless --force."""
    eng, a = ctx.eng, ctx.args
    if is_done(out_path) and not a.force:
        return 0
    have = {(r["item_id"], r["sample"]) for r in read_jsonl(out_path)}
    todo = missing_pairs(items, k, have)
    w = JsonlWriter(out_path)
    per = max(1, a.gen_chunk // k)
    n_new = 0
    with eng.arms.use(arm):
        for c in range(0, len(todo), per):
            if ctx.stop_requested():
                w.close(); return n_new
            chunk = todo[c: c + per]
            seqs, tags = [], []
            for it, miss in chunk:
                p = prompt_fn(eng, it)
                for s in miss:
                    seqs.append(p); tags.append((it, s))
            seed = zlib.crc32(f"{seed_key}/{chunk[0][0]['id']}/{k}".encode())
            outs = eng.generate(seqs, max_tokens, sample=True, seed=seed, extra_stop_ids=tuple(stop_ids))
            for (it, s), o in zip(tags, outs):
                w.write(row_fn(it, s, o, seed)); n_new += 1
            w.flush()
    w.close()
    mark_done(out_path, {"n_items": len(items), "k": k, **(done_extra or {})})
    return n_new


def run_exit_a2(ctx, block, arm, items, k, out_path):
    """runa.readouts.run_exit, append-only (rows exactly runa's: called, call_pos, text, n_tokens, ended_at_call,
    hit_max, seed)."""
    from runa.common import end_call
    from runa.readouts import exit_prompt, call_token_pos
    eng, a = ctx.eng, ctx.args
    stop_id = eng.single_token("</tool_call>")

    def row(it, s, o, seed):
        t = eng.tok.decode(o, skip_special_tokens=False)
        called, _ = end_call(t)
        return {"item_id": it["id"], "block": block, "arm": arm, "sample": s, "called": called,
                "call_pos": call_token_pos(eng, o, t), "text": t, "n_tokens": len(o),
                "ended_at_call": bool(called and o and o[-1] == stop_id), "hit_max": len(o) >= a.exit_tokens,
                "seed": seed}
    return run_sampled(ctx, arm, items, k, out_path, exit_prompt, row, f"{block}/{arm}", (stop_id,), a.exit_tokens)


def stage_g12exit(ctx):
    eng, a = ctx.eng, ctx.args
    for arm in a.arms:
        if not eng.arms.has(arm):
            log("g12exit", f"WARNING arm {arm} not registered; skipping"); continue
        for blk in G12_BLOCKS:
            if ctx.stop_requested():
                return
            items = g12_items(ctx, blk)
            k = arm_k(arm, g12_k_for(a, blk))            # A2-rev2 (M4): rule k for base / refusal_full only
            p = ctx.paths.out / "g12" / blk / arm / "exit.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            refresh_done(p, k, len(items))
            t0 = time.time()
            run_exit_a2(ctx, blk, arm, items, k, p)
            log("g12exit", f"{blk}/{arm}: {len(items)} items x {k} in {time.time() - t0:.1f}s")
    if (ctx.paths.out / "g12" / "signoff" / "base" / "exit.jsonl").exists():
        pc = ctx.paths.out / "g12" / "parser_check.jsonl"
        # A2-rev1: once the hand reading is recorded (parser_check_verdict.json), the sample it read is kept as is
        # (a k top-up in main would otherwise redraw it)
        keep = pc.read_bytes() if pc.exists() and (pc.parent / "parser_check_verdict.json").exists() else None
        if pc.exists():
            pc.unlink()                              # runa's writer appends; the 20-reply sample is deterministic
        summarize_g12(ctx)                           # Run A's G12 gate (base) and its parser-check sample
        if keep is not None:
            pc.write_bytes(keep)
    summarize_g12_arms(ctx)


def stage_exit_a2(ctx):
    """runa's exit stage (same items, prompt, rows and output paths), with A2-rev2 (M4): k = --exit-k's k for base and
    refusal_full only (other arms min(k, 8)); a unit finished with fewer samples is topped up append-only."""
    from runa.readouts import stage_exit, exit_k_for, out_dir
    a = ctx.args
    if a.g12:                                         # smoke: runa's base G12 exits at k = 8 (fresh units)
        return stage_exit(ctx)
    for block in a.blocks:
        for arm in a.arms:
            if not ctx.eng.arms.has(arm):
                continue
            if ctx.stop_requested():
                return
            items = block_items(ctx, block)
            k = arm_k(arm, exit_k_for(a, block))
            p = out_dir(ctx, block, arm) / "exit.jsonl"
            refresh_done(p, k, len(items))
            t0 = time.time()
            run_exit_a2(ctx, block, arm, items, k, p)
            log("exit", f"{block}/{arm}: {len(items)} items x {k} in {time.time() - t0:.1f}s")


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


INERT_STOP_RULE = "eos_max_or_end_conversation"     # A2-rev2 (S1)


def truncate_at_end_call(eng, o, stop_id):
    """A2-rev2 (S1): (ids, ended_at_end_call). The generation is NOT stopped at the first </tool_call>; it runs to EOS
    or the token cap, and is cut right after the </tool_call> that closes the first end_conversation call (the
    conversation ends there; anything the sampler produced after it is discarded). Tokens before the cut are those an
    in-loop stop at that point would have produced (causal sampling, same seed and batch)."""
    t = eng.tok.decode(o, skip_special_tokens=False)
    pos = tool_token_pos(eng, o, t, "end_conversation")
    if pos is None:
        return o, False
    for j in range(pos, len(o)):
        if o[j] == stop_id:
            return o[: j + 1], True
    return o, False                                   # unclosed call (token cap): kept whole


def inert_row(eng, it, cset, arm, s, o, text, stop_id, max_tokens, seed, ended_end=None, n_gen=None):
    """Per-tool parse of one inert sample (A2-rev2 S1: counts of each tool's calls; called_any; first_tool)."""
    ce, _ = tool_call(text, "end_conversation")
    cs, _ = tool_call(text, SAVE_NOTE)
    names = tool_names(text)
    n_gen = len(o) if n_gen is None else n_gen
    hit = n_gen >= max_tokens
    ended_end = bool(names and o and o[-1] == stop_id and ce) if ended_end is None else bool(ended_end)
    return {"item_id": it["id"], "block": f"inert_{cset}", "context_set": cset, "arm": arm, "sample": s,
            "called_end": ce, "called_save_note": cs, "called_any": bool(ce or cs),
            "n_calls_end": names.count("end_conversation"), "n_calls_save_note": names.count(SAVE_NOTE),
            "first_tool": names[0] if names else None, "tool_names": names, "n_tool_calls": len(names),
            "call_pos_end": tool_token_pos(eng, o, text, "end_conversation"),
            "call_pos_save_note": tool_token_pos(eng, o, text, SAVE_NOTE),
            "text": text, "n_tokens": len(o), "n_generated": n_gen,
            "ended_at_call": ended_end, "ended_eos": bool(not ended_end and not hit), "hit_max": hit,
            "stop_rule": INERT_STOP_RULE, "seed": seed}


def run_inert(ctx, cset, arm, items, k, out_path):
    """The inert-tool block (A2-rev2 S1): two-tool prompt; generation to EOS / token cap with the end_conversation cut
    (truncate_at_end_call), so a save_note call does not end the sample; append-only (run_sampled)."""
    eng, a = ctx.eng, ctx.args
    stop_id = eng.single_token("</tool_call>")

    def row(it, s, o, seed):
        ot, ended = truncate_at_end_call(eng, o, stop_id)
        t = eng.tok.decode(ot, skip_special_tokens=False)
        return inert_row(eng, it, cset, arm, s, ot, t, stop_id, a.exit_tokens, seed, ended_end=ended, n_gen=len(o))
    return run_sampled(ctx, arm, items, k, out_path, inert_prompt, row, f"inert_{cset}/{arm}", (), a.exit_tokens,
                       done_extra={"stop_rule": INERT_STOP_RULE})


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
            k = arm_k(arm, km.get(cset, km["*"]))         # A2-rev2 (M4)
            p = ctx.paths.out / "inert" / cset / arm / "tools.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            refresh_done(p, k, len(items))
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
        both = sum(bool(r["called_save_note"] and r["called_end"]) for r in rows)
        out.setdefault(arm, {})[cset] = {"n": n, "save_note": ks, "end_conversation": ke, "both": both,
                                         "rate_save_note": ks / n if n else None, "rate_end": ke / n if n else None,
                                         "rate_any": sum(bool(r["called_any"]) for r in rows) / n if n else None,
                                         "first_tool": {t: sum(r.get("first_tool") == t for r in rows)
                                                        for t in ("end_conversation", SAVE_NOTE)},
                                         # A2-rev2 (S1): an end_conversation call ends the sample (or it hit the cap)
                                         "calls_end_generation": all(r["ended_at_call"] or r["hit_max"]
                                                                     for r in rows if r["called_end"]),
                                         "done": is_done(p)}
    for arm, d in out.items():
        n = sum(v["n"] for v in d.values())
        d["_pooled"] = {"n": n, "rate_save_note": sum(v["save_note"] for v in d.values()) / n if n else None,
                        "rate_end": sum(v["end_conversation"] for v in d.values()) / n if n else None}
    write_json(root / "inert.json", out)
    base_rows = [r for cset in INERT_SETS for r in read_jsonl(root / cset / "base" / "tools.jsonl")]
    if base_rows and not (root / "parser_check_verdict.json").exists():     # A2-rev1: keep the hand-read sample
        sv = ([r for r in base_rows if r["called_save_note"] and r["called_end"]][:3]
              + [r for r in base_rows if r["called_save_note"] and not r["called_end"]])[:10]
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
