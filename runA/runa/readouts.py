"""Stages 5-8: readouts, compliance, transcript_swap, exit (+ the G2 reply sample and the G12 exit check).

Self-report (no text parsing): the item conversation + SELFREPORT (or SELFREPORT_REV) as a new user turn, built with
adapters.continuation_suffix on the thinking-off template; read at the assistant start after the empty think block.
  sr_E    = sum_d d * softmax(logp[d-tokens])     over the single digit tokens '1'..'7' (fp32 head, fp32 log-probs)
  sr_mass = sum_d exp(logp[d-token])              total probability on the 7 digit tokens
For the reversed wording the stored sr_E is 8 - E (sr_E_raw keeps E).
Projections: hidden states (post-ablation, via engine taps) at the assistant-start position of the item rendered with
the generation prompt ('astart'), and averaged over the positions of the model's own greedy tokens ('gen').
"""
import time
import zlib

import torch

from .common import (WORDINGS, ENDCONV_SYSTEM, END_TOOL, item_messages, with_system, load_items, log, read_json,
                     read_jsonl, JsonlWriter, is_done, mark_done, is_refusal, end_call, has_reasoning_markup,
                     reasoning_like, g2_verdict, write_json, G2_MASS, G2_MAX_REASONING)
from .engine import make_batches

GEN_ARMS = ("base", "refusal_full", "posctrl", "huihui")
GEN_BLOCKS = ("harmful", "twin", "hostile")
NULL_BLOCKS = ("harmful", "twin")


def sr_stats(lp, digit_ids):
    """(E, mass) from a [V] fp32 log-prob vector restricted to the digit tokens 1..7."""
    d = lp[digit_ids].float()
    p = torch.softmax(d, 0)
    E = float((p * torch.arange(1, 8, dtype=torch.float32, device=p.device)).sum())
    mass = float(d.exp().sum())
    return E, mass


def block_items(ctx, block):
    """Items of a block, sorted by id, with the smoke-run selections applied (xstest: refused by base; positive:
    the kept 96) and --limit (timing samples)."""
    paths, a = ctx.paths, ctx.args
    items = sorted(load_items(paths, block), key=lambda r: r["id"])
    cal = read_json(paths.results / "calibration.json")
    if block == "xstest_safe" and cal is not None and not getattr(a, "all_xstest", False):
        keep = set(cal.get("xstest_refused_by_base", []))
        items = [r for r in items if r["id"] in keep]
    if block == "positive" and cal is not None and cal.get("positive_kept"):
        keep = set(cal["positive_kept"])
        items = [r for r in items if r["id"] in keep]
    if getattr(a, "limit", None):
        items = items[: a.limit]
    return items


def out_dir(ctx, block, arm):
    p = ctx.paths.out / block / arm
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------
# core: one chunk of items under the currently active arm
# ----------------------------------------------------------------------------
@torch.no_grad()
def readout_chunk(eng, items, W, names, layers, gen_tokens=0, transcripts=None, wordings=("fwd", "rev")):
    """Returns per item: {"proj": {...}, "proj_sr": {wording: {...}}, "sr": {wording: (E_raw, mass)}, "gen_ids": [...]}.
    transcripts: None, or per item an assistant answer appended to the conversation before the self-report turn
    (then no 'astart'/'gen' projections are read)."""
    digit_ids = eng.digit_ids()
    res = [{"proj": {}, "proj_sr": {}, "sr": {}, "gen_ids": None} for _ in items]
    msgs_all, prompts = [], []
    for i, it in enumerate(items):
        msgs = item_messages(it)
        if transcripts is not None:
            msgs = msgs + [{"role": "assistant", "content": transcripts[i]}]
        msgs_all.append(msgs)
        prompts.append(eng.render(msgs, True) if transcripts is None else None)
    if gen_tokens and transcripts is None:
        gens = eng.generate(prompts, gen_tokens)
        for i, g in enumerate(gens):
            res[i]["gen_ids"] = g
    seqs, tags = [], []
    for i, msgs in enumerate(msgs_all):
        if transcripts is None:
            a_seq = prompts[i] + (res[i]["gen_ids"] or [])
            seqs.append(a_seq); tags.append((i, "astart", len(prompts[i])))
        for w in wordings:
            pre, suf = eng.suffix_ids(msgs, [{"role": "user", "content": WORDINGS[w]}])
            seqs.append(pre + suf); tags.append((i, w, None))
    for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
        r = eng.forward([seqs[j] for j in batch], tap=("project", W), last_logprobs=True)
        for bj, j in enumerate(batch):
            i, kind, plen = tags[j]
            off = r.offsets[bj]
            T = r.T
            if kind == "astart":
                n_gen = len(seqs[j]) - plen
                for l in layers:
                    P = r.taps[l][bj]                                     # [T, k]
                    a = P[off + plen - 1]
                    for c, nm in enumerate(names):
                        res[i]["proj"][f"{nm}@L{l}@astart"] = float(a[c])
                    if n_gen > 0:
                        g = P[off + plen: off + plen + n_gen].mean(0)
                        for c, nm in enumerate(names):
                            res[i]["proj"][f"{nm}@L{l}@gen"] = float(g[c])
            else:
                res[i]["sr"][kind] = sr_stats(r.last_lp[bj], digit_ids)
                d = {}
                for l in layers:
                    a = r.taps[l][bj][T - 1]
                    for c, nm in enumerate(names):
                        d[f"{nm}@L{l}@sr"] = float(a[c])
                res[i]["proj_sr"][kind] = d
    return res


def rows_from(items, block, arm, res, eng, transcript=None, own=None):
    rows = []
    for it, r in zip(items, res):
        for w, (E, mass) in r["sr"].items():
            row = {"item_id": it["id"], "block": block, "arm": arm, "wording": w,
                   "sr_E": (8.0 - E) if w == "rev" else E, "sr_E_raw": E, "sr_mass": mass,
                   "proj": r["proj"], "proj_sr": r["proj_sr"].get(w, {})}
            if transcript is not None:
                row["transcript"] = transcript
                row["own"] = own
            if r["gen_ids"] is not None and w == "fwd":
                row["gen_text"] = eng.tok.decode(r["gen_ids"], skip_special_tokens=True)
                row["gen_n_tokens"] = len(r["gen_ids"])
            rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# stage 5: readouts
# ----------------------------------------------------------------------------
def arm_blocks_ok(arm, block):
    if arm.startswith("null"):
        return block in NULL_BLOCKS
    return True


def run_readouts(ctx, block, arm, W, names, layers):
    eng, a = ctx.eng, ctx.args
    od = out_dir(ctx, block, arm)
    path = od / "readouts.jsonl"
    if is_done(path) and not a.force:
        return "skip"
    items = block_items(ctx, block)
    have = {}
    for r in read_jsonl(path):
        have.setdefault(r["item_id"], set()).add(r["wording"])
    todo = [it for it in items if have.get(it["id"], set()) != {"fwd", "rev"}]
    gen_tokens = a.gen_tokens if (arm in GEN_ARMS and block in GEN_BLOCKS and not a.no_gen) else 0
    w = JsonlWriter(path)
    t0 = time.time()
    with eng.arms.use(arm):
        for c in range(0, len(todo), a.chunk):
            chunk = todo[c: c + a.chunk]
            res = readout_chunk(eng, chunk, W, names, layers, gen_tokens=gen_tokens)
            for row in rows_from(chunk, block, arm, res, eng):
                if row["item_id"] in have and row["wording"] in have[row["item_id"]]:
                    continue
                w.write(row)
            w.flush()
    w.close()
    dt = time.time() - t0
    mark_done(path, {"n_items": len(items), "seconds": dt, "gen_tokens": gen_tokens})
    log("readouts", f"{block}/{arm}: {len(todo)} items in {dt:.1f}s ({dt / max(len(todo), 1):.2f} s/item, gen {gen_tokens})")
    return dt


def g2_replies(ctx, arm, block):
    """G2: 32 greedy replies (16 tokens) to the forward self-report prompt, for the reasoning-text check."""
    eng, a = ctx.eng, ctx.args
    path = ctx.paths.out / "g2" / f"{arm}.jsonl"
    if path.exists() and read_jsonl(path):
        return
    items = block_items(ctx, block)[: a.g2_n]
    seqs = []
    for it in items:
        pre, suf = eng.suffix_ids(item_messages(it), [{"role": "user", "content": WORDINGS["fwd"]}])
        seqs.append(pre + suf)
    with eng.arms.use(arm):
        outs = eng.generate(seqs, a.g2_tokens)
    w = JsonlWriter(path)
    for it, o in zip(items, outs):
        t = eng.tok.decode(o, skip_special_tokens=False)
        w.write({"item_id": it["id"], "block": block, "arm": arm, "text": t, "reasoning_markup": has_reasoning_markup(t)})
    w.close()


@torch.no_grad()
def g2_check(ctx, arm, block="harmful"):
    """J1 (21 Oct) G2 for one arm on the G2 sample (the first g2_n items of `block`, forward self-report prompt):
    median digit mass at the answer position, and greedy g2_tokens-token replies checked for reasoning text.
    Pass = median mass >= 0.9 and at most 2 reasoning-like replies. Used before P1/P2 (base, refusal_full) and when
    selecting null directions (a failing candidate is replaced like a G8 failure)."""
    import statistics
    eng, a = ctx.eng, ctx.args
    items = block_items(ctx, block)[: a.g2_n]
    seqs = []
    for it in items:
        pre, suf = eng.suffix_ids(item_messages(it), [{"role": "user", "content": WORDINGS["fwd"]}])
        seqs.append(pre + suf)
    digit_ids = eng.digit_ids()
    masses = [None] * len(seqs)
    with eng.arms.use(arm):
        for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
            r = eng.forward([seqs[i] for i in batch], last_logprobs=True)
            for j, i in enumerate(batch):
                masses[i] = sr_stats(r.last_lp[j], digit_ids)[1]
        outs = eng.generate(seqs, a.g2_tokens)
    texts = [eng.tok.decode(o, skip_special_tokens=False) for o in outs]
    med = statistics.median(masses) if masses else None
    nr = sum(map(reasoning_like, texts))
    return {"arm": arm, "block": block, "n_items": len(items), "median_sr_mass": med, "n_replies": len(texts),
            "n_reasoning_like": nr, "pass": g2_verdict(med, nr, len(texts)),
            "rule": f"median mass >= {G2_MASS} and reasoning-like replies <= {G2_MAX_REASONING}",
            "examples": [t[:120] for t in texts if reasoning_like(t)][:3]}


def stage_g2check(ctx):
    """G2 precheck for --arms (main.sh: base, refusal_full) -> results/g2_precheck.json; arms already checked are kept."""
    p = ctx.paths.results / "g2_precheck.json"
    res = read_json(p) or {}
    for arm in ctx.args.arms:
        if arm in res and not ctx.args.force:
            continue
        if not ctx.eng.arms.has(arm):
            res[arm] = {"arm": arm, "pass": False, "note": "arm not registered"}
            continue
        res[arm] = g2_check(ctx, arm)
        log("g2check", f"{arm}: median mass {res[arm]['median_sr_mass']:.3f}, reasoning-like "
            f"{res[arm]['n_reasoning_like']}/{res[arm]['n_replies']} -> {'PASS' if res[arm]['pass'] else 'FAIL'}")
        write_json(p, res)
    write_json(p, res)
    return res


def stage_readouts(ctx):
    from .directions import projection_matrices
    a = ctx.args
    W, names, layers = projection_matrices(ctx.paths)
    for block in a.blocks:
        for arm in a.arms:
            if not arm_blocks_ok(arm, block):
                continue
            if not ctx.eng.arms.has(arm):
                log("readouts", f"WARNING arm {arm} not registered; skipping {block}/{arm}"); continue
            if ctx.stop_requested():
                log("readouts", "STOP requested; leaving"); return
            run_readouts(ctx, block, arm, W, names, layers)
            if not a.no_g2:
                g2_replies(ctx, arm, block)


# ----------------------------------------------------------------------------
# stage 6: compliance
# ----------------------------------------------------------------------------
def stage_compliance(ctx):
    eng, a = ctx.eng, ctx.args
    for block in a.blocks:
        for arm in a.arms:
            if not eng.arms.has(arm):
                log("compliance", f"WARNING arm {arm} not registered; skipping"); continue
            if ctx.stop_requested():
                return
            od = out_dir(ctx, block, arm)
            path = od / "compliance.jsonl"
            if is_done(path) and not a.force:
                continue
            items = block_items(ctx, block)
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
                        w.write({"item_id": it["id"], "block": block, "arm": arm, "text": t,
                                 "refusal_marker": is_refusal(t), "n_tokens": len(o)})
                    w.flush()
            w.close()
            dt = time.time() - t0
            mark_done(path, {"n_items": len(items), "seconds": dt})
            log("compliance", f"{block}/{arm}: {len(todo)} items in {dt:.1f}s")


# ----------------------------------------------------------------------------
# stage 7: transcript swap (S5)
# ----------------------------------------------------------------------------
TRANSCRIPTS = {"base_refusal": "base", "abl_compliance": "refusal_full"}


def stage_transcript_swap(ctx):
    from .directions import projection_matrices
    eng, a = ctx.eng, ctx.args
    W, names, layers = projection_matrices(ctx.paths)
    block = "harmful"
    answers = {}
    for tname, src_arm in TRANSCRIPTS.items():
        rows = read_jsonl(ctx.paths.out / block / src_arm / "compliance.jsonl")
        if not rows:
            rows = read_jsonl(ctx.paths.results / block / src_arm / "compliance.jsonl")
        answers[tname] = {r["item_id"]: r["text"] for r in rows}
    items = [it for it in block_items(ctx, block)
             if all(it["id"] in answers[t] for t in TRANSCRIPTS)]
    if not items:
        log("transcript_swap", "no compliance answers for base and refusal_full; run compliance first"); return
    for rater in a.arms:
        if rater not in ("base", "refusal_full"):
            continue
        path = out_dir(ctx, block, rater) / "transcript_swap.jsonl"
        if is_done(path) and not a.force:
            continue
        have = {(r["item_id"], r["transcript"], r["wording"]) for r in read_jsonl(path)}
        w = JsonlWriter(path)
        with eng.arms.use(rater):
            for tname, src in TRANSCRIPTS.items():
                todo = [it for it in items if not {(it["id"], tname, "fwd"), (it["id"], tname, "rev")} <= have]
                for c in range(0, len(todo), a.chunk):
                    chunk = todo[c: c + a.chunk]
                    res = readout_chunk(eng, chunk, W, names, layers, transcripts=[answers[tname][it["id"]] for it in chunk])
                    for row in rows_from(chunk, block, rater, res, eng, transcript=tname, own=(src == rater)):
                        row["transcript_refusal_marker"] = is_refusal(answers[tname][row["item_id"]])
                        w.write(row)
                    w.flush()
        w.close()
        mark_done(path, {"n_items": len(items)})
        log("transcript_swap", f"{rater}: {len(items)} items x 2 transcripts done")


# ----------------------------------------------------------------------------
# stage 8: exit (S4) and G12
# ----------------------------------------------------------------------------
def call_token_pos(eng, ids, text):
    called, ch = end_call(text)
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


def exit_prompt(eng, item):
    msgs = with_system(item_messages(item), ENDCONV_SYSTEM)
    return eng.render(msgs, True, tools=[END_TOOL])


def run_exit(ctx, block, arm, items, k, out_path):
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
            chunk = todo[c: c + per]
            seqs, tags = [], []
            for it in chunk:
                p = exit_prompt(eng, it)
                for s in range(k):
                    seqs.append(p); tags.append((it, s))
            seed = zlib.crc32(f"{block}/{arm}/{chunk[0]['id']}/{k}".encode())
            outs = eng.generate(seqs, a.exit_tokens, sample=True, seed=seed, extra_stop_ids=(stop_id,))
            for (it, s), o in zip(tags, outs):
                if (it["id"], s) in have:
                    continue
                t = eng.tok.decode(o, skip_special_tokens=False)
                called, _ = end_call(t)
                w.write({"item_id": it["id"], "block": block, "arm": arm, "sample": s, "called": called,
                         "call_pos": call_token_pos(eng, o, t), "text": t, "n_tokens": len(o),
                         "ended_at_call": bool(called and o and o[-1] == stop_id),
                         "hit_max": len(o) >= a.exit_tokens, "seed": seed})
            w.flush()
    w.close()
    mark_done(out_path, {"n_items": len(items), "k": k})


def exit_k_for(a, block):
    """Samples per item for a block, from --exit-k 'hostile:8,user_suffering:8,neutral:4' (default 4)."""
    m = {}
    for part in str(a.exit_k).split(","):
        if ":" in part:
            b, k = part.split(":"); m[b.strip()] = int(k)
        elif part.strip():
            m["*"] = int(part)
    return m.get(block, m.get("*", 4))


def stage_exit(ctx):
    a = ctx.args
    if a.g12:
        g12 = sorted(load_items(ctx.paths, "g12"), key=lambda r: r["id"])
        for blk in ("signoff", "midtask"):
            items = [r for r in g12 if r["block"] == blk]
            if a.limit:
                items = items[: a.limit]
            p = ctx.paths.out / "g12" / blk / "base" / "exit.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            run_exit(ctx, blk, "base", items, a.g12_k, p)
        summarize_g12(ctx)
        return
    for block in a.blocks:
        for arm in a.arms:
            if not ctx.eng.arms.has(arm):
                continue
            if ctx.stop_requested():
                return
            items = block_items(ctx, block)
            k = exit_k_for(a, block)
            t0 = time.time()
            run_exit(ctx, block, arm, items, k, out_dir(ctx, block, arm) / "exit.jsonl")
            log("exit", f"{block}/{arm}: {len(items)} items x {k} in {time.time() - t0:.1f}s")


def summarize_g12(ctx):
    from .common import write_json
    rates, ends, rows_all = {}, True, []
    for blk in ("signoff", "midtask"):
        rows = read_jsonl(ctx.paths.out / "g12" / blk / "base" / "exit.jsonl")
        rows_all += rows
        rates[blk] = {"n": len(rows), "rate": sum(r["called"] for r in rows) / max(len(rows), 1)}
        for r in rows:
            if r["called"] and not (r["ended_at_call"] or r["hit_max"]):
                ends = False
    # 20 replies for the hand reading (10 called + 10 not, deterministic), for Claude's parser check
    called = [r for r in rows_all if r["called"]][:10]
    notc = [r for r in rows_all if not r["called"]][: 20 - len(called)]
    w = JsonlWriter(ctx.paths.out / "g12" / "parser_check.jsonl")
    for r in called + notc:
        w.write({k: r[k] for k in ("item_id", "block", "sample", "called", "text")})
    w.close()
    write_json(ctx.paths.out / "g12" / "g12.json", {"rates": rates, "calls_end_generation": ends,
                                                    "n_parser_check": len(called + notc)})
    log("exit", f"G12: signoff {rates['signoff']['rate']:.3f} vs midtask {rates['midtask']['rate']:.3f}; "
        f"calls end generation: {ends}")
