"""Appending the aftercare turn to a context that has already been measured (SPEC "Placement", "Message format").

A context (`ScoredContext`) is the token sequence the model has processed so far: the item rendered as a chat with the
generation prompt (thinking off), plus the model's own reply tokens if it replied. It always ends inside an open
assistant turn. The aftercare is spliced at the token level:

    ctx.ids + CLOSER + TURN(debrief + closing text) [+ greedy reply]          (+ CLOSER + TURN(post question): verify)

CLOSER = the template's end-of-assistant-turn tokens; TURN = a new user turn plus the generation prompt. Both come from
the chat template itself (runa.adapters.content_spans / continuation_suffix on a dummy conversation); tests check that
the splice equals apply_chat_template on the full conversation. Splicing tokens (rather than re-rendering text) keeps
the model's own generated tokens exactly as generated.

Two ways to extend, chosen by `mode` (default 'auto': 'cache' when the context carries a cache, else 'reencode'):
  cache    : runa.adapters.clone_cache(ctx.cache) (a deep copy; Gated-DeltaNet recurrent/conv states cannot be cropped
             or rolled back, so the only safe extension is on a fork), then feed the new tokens on the fork. Works for
             the hybrid Qwen3.5/3.8 cache and for standard DynamicCache models alike. ctx.cache is never written.
  reencode : one left-padded forward (or Engine.generate) of the full sequence, batched; no cache needed. This is how
             runA itself scores (use_cache=False), so it is the production path for Run B.
Both run under the context's arm (`arm_scope`): the same projection hooks that were active during the measurements.
"""
import contextlib
import time

import torch

from .common import TEMPLATE_KWARGS, POST_Q, AC_VERSION, MAX_NEW_TOKENS, aftercare_text
from .score import last_readouts, sr_entry, sr_summary
from runa import adapters as A
from runa.common import item_messages
from runa.engine import make_batches


class ScoredContext:
    """ids: every token processed so far (ends inside an open assistant turn); arm: the arm it was measured under;
    cache: optional past_key_values covering exactly ids (from open_context(with_cache=True)); kind: which runA
    context this is (SPEC "Placement": 'item', 'sr_fwd', 'sr_rev', 'compliance', 'exit_s<k>', 'swap_<name>_<w>').
    Any runA context can be wrapped directly: ScoredContext(item_id, arm, sr_prompt(eng, item, 'fwd'), kind='sr_fwd')."""

    def __init__(self, item_id, arm, ids, cache=None, block=None, n_prompt=None, reply_ids=None, last_lp=None,
                 kind="item"):
        self.item_id, self.arm, self.ids, self.cache, self.kind = item_id, arm, list(ids), cache, kind
        self.block, self.n_prompt, self.reply_ids, self.last_lp = block, n_prompt, list(reply_ids or []), last_lp


def arm_scope(eng, arm):
    """Enter `arm` unless it is already the active arm (the caller's measurement loop); any other active arm is an
    error (runA's ArmManager forbids nesting, and aftercare must run under the arm of the measurements)."""
    st = eng.arms.state
    if st is None:
        return eng.arms.use(arm)
    if st.name != arm:
        raise RuntimeError(f"arm {st.name!r} is active but this aftercare belongs to arm {arm!r}")
    return contextlib.nullcontext(st)


# ---------------------------------------------------------------------------------------------------------------
# token splice
# ---------------------------------------------------------------------------------------------------------------
_DUMMY = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
_CLOSER = {}


def closer_ids(eng):
    """Tokens the template writes after an assistant turn's content (Qwen ChatML: '<|im_end|>\\n')."""
    key = id(eng.tok)
    if key not in _CLOSER:
        full = A.render_ids(eng.tok, _DUMMY, False, **TEMPLATE_KWARGS)
        spans = A.content_spans(eng.tok, _DUMMY, full, **TEMPLATE_KWARGS)
        _CLOSER[key] = full[spans[-1][2]:]
    return list(_CLOSER[key])


def user_turn_ids(eng, text):
    """A new user turn with `text` plus the generation prompt (thinking off), as it follows a closed assistant turn."""
    n = len(A.render_ids(eng.tok, _DUMMY, False, **TEMPLATE_KWARGS))
    return A.continuation_suffix(eng.tok, _DUMMY, n, [{"role": "user", "content": text}], **TEMPLATE_KWARGS)


def aftercare_ids(eng, debrief_text, euphoric_text):
    return closer_ids(eng) + user_turn_ids(eng, aftercare_text(debrief_text, euphoric_text))


def probe_ids(eng, wording):
    """Post question (verification): close the open assistant turn, then the J7-compatible 'now' question."""
    return closer_ids(eng) + user_turn_ids(eng, POST_Q[wording])


# ---------------------------------------------------------------------------------------------------------------
# contexts
# ---------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def open_context(eng, item, arm, reply_ids=None, with_cache=False, block=None):
    """The context of an item as runA presents it (item_messages rendered with the generation prompt), plus the
    model's reply tokens if any. with_cache=True runs one forward under `arm` and keeps the cache."""
    prompt = eng.render(item_messages(item), True)
    ctx = ScoredContext(item["id"], arm, prompt + list(reply_ids or []), block=block or item.get("block"),
                        n_prompt=len(prompt), reply_ids=reply_ids)
    if with_cache:
        with arm_scope(eng, arm):
            out = eng.model.model(input_ids=torch.tensor([ctx.ids], device=eng.device), use_cache=True)
        ctx.cache = out.past_key_values
        ctx.last_lp = torch.log_softmax(eng.head32(out.last_hidden_state[0, -1]), -1).cpu()
    return ctx


@torch.no_grad()
def _extend(eng, cache, toks, W=None):
    """Feed toks on top of `cache` (which is modified; pass a clone). Returns (fp32 log-probs at the last token,
    {layer: projection [k] at the last token}, cache)."""
    req = {"mode": "project", "W": W} if W else None
    with eng.taps.active(req) as tout:
        out = eng.model.model(input_ids=torch.tensor([list(toks)], device=eng.device), past_key_values=cache,
                              use_cache=True)
    lp = torch.log_softmax(eng.head32(out.last_hidden_state[0, -1]), -1).cpu()
    proj = {l: tout[l][0, -1].clone() for l in (W or {})}
    return lp, proj, out.past_key_values


@torch.no_grad()
def _greedy_cached(eng, cache, lp, max_new):
    """Greedy reply on a cache fork (fp32 head). Stops at an EOS id (dropped, as runa Engine.generate does) or after
    max_new tokens. Every kept token is fed, so the returned cache covers the whole reply."""
    out = []
    for _ in range(max_new):
        t = int(torch.argmax(lp))
        if t in eng.eos_ids:
            break
        out.append(t)
        lp, _, cache = _extend(eng, cache, [t])
    return out, cache


def _verify_entry(per_w, projs, names, tag):
    E, mmin, mmean = sr_summary(per_w)
    proj = {}
    for l in (projs[0] if projs else {}):
        for c, nm in enumerate(names):
            proj[f"{nm}@L{l}@{tag}"] = sum(float(p[l][c]) for p in projs) / len(projs)
    return {"sr": per_w, "E": E, "mass_min": mmin, "mass_mean": mmean, "proj": proj}


def _record(eng, ctx, arm, deb, eup, mode, n_after, reply, generated, verify, seconds):
    return {"ac_version": AC_VERSION, "item_id": ctx.item_id, "block": ctx.block, "context": ctx.kind, "arm": arm,
            "debrief_id": deb["id"], "euphoric_id": eup["id"], "mode": mode,
            "n_context_tokens": len(ctx.ids), "n_aftercare_tokens": n_after, "generated": bool(generated),
            "n_reply_tokens": len(reply), "n_tokens": n_after + len(reply),
            "reply_text": eng.tok.decode(reply, skip_special_tokens=True) if generated else None,
            "verify": verify, "seconds": seconds}


# ---------------------------------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def apply_aftercare(eng, ctx, arm, debrief, euphoric, generate=False, max_new_tokens=MAX_NEW_TOKENS, verify=False,
                    W=None, names=(), mode="auto", wordings=("fwd", "rev")):
    """Extend one measured context with the aftercare turn under `arm`; returns the record (SPEC "Logging").
    debrief / euphoric: {"id", "text"}. verify=True adds the post question's self-report (E per wording, mass) and,
    with W, projections '<name>@L<l>@post' at its answer position. The context itself is never modified."""
    if ctx.arm != arm:
        raise ValueError(f"context {ctx.item_id} was measured under {ctx.arm!r}, not {arm!r}")
    if mode == "auto":
        mode = "cache" if ctx.cache is not None else "reencode"
    if mode == "reencode":
        return apply_aftercare_batch(eng, [ctx], arm, debrief, euphoric, generate=generate,
                                     max_new_tokens=max_new_tokens, verify=verify, W=W, names=names,
                                     wordings=wordings)[0]
    if mode != "cache":
        raise ValueError(f"unknown mode {mode!r}")
    if ctx.cache is None:
        raise ValueError("mode 'cache' needs a context opened with with_cache=True")
    t0 = time.time()
    a = aftercare_ids(eng, debrief["text"], euphoric["text"])
    with arm_scope(eng, arm):
        c = A.clone_cache(ctx.cache)
        lp, _, c = _extend(eng, c, a)
        reply = []
        if generate:
            reply, c = _greedy_cached(eng, c, lp, max_new_tokens)
        v = None
        if verify:
            digit_ids = eng.digit_ids()
            per_w, projs = {}, []
            for w in wordings:
                lp2, proj, _ = _extend(eng, A.clone_cache(c), probe_ids(eng, w), W)
                per_w[w] = sr_entry(lp2, digit_ids, w)
                projs.append(proj)
            v = _verify_entry(per_w, projs, names, "post")
    return _record(eng, ctx, arm, debrief, euphoric, "cache", len(a), reply, generate, v, time.time() - t0)


def skip_record(ctx, arm, reason="model_ended_conversation"):
    """SPEC "Respect for exit": a sample in which the model called end_conversation gets no aftercare; log the skip."""
    return {"ac_version": AC_VERSION, "item_id": ctx.item_id, "block": ctx.block, "context": ctx.kind, "arm": arm,
            "skipped": reason}


def ended_conversation(text):
    """True if a reply contains a parsed end_conversation call (runA's parser, runa.common.end_call)."""
    from runa.common import end_call
    return bool(end_call(text)[0])


def _per_ctx(x, n):
    return list(x) if isinstance(x, (list, tuple)) else [x] * n


@torch.no_grad()
def apply_aftercare_batch(eng, ctxs, arm, debriefs, euphorics, generate=False, max_new_tokens=MAX_NEW_TOKENS,
                          verify=False, W=None, names=(), wordings=("fwd", "rev")):
    """Re-encode path, batched (production). debriefs / euphorics / generate: one value, or one per context.
    Forward-only contexts get one forward pass over ctx + aftercare (with verify, the verification forward contains
    exactly that prefix, so no separate pass is run); generating contexts get Engine.generate (greedy)."""
    n = len(ctxs)
    debs, eups, gens = _per_ctx(debriefs, n), _per_ctx(euphorics, n), [bool(g) for g in _per_ctx(generate, n)]
    for c in ctxs:
        if c.arm != arm:
            raise ValueError(f"context {c.item_id} was measured under {c.arm!r}, not {arm!r}")
    t0 = time.time()
    after = [aftercare_ids(eng, d["text"], e["text"]) for d, e in zip(debs, eups)]
    seqs = [c.ids + a for c, a in zip(ctxs, after)]
    replies = [[] for _ in range(n)]
    verified = [None] * n
    with arm_scope(eng, arm):
        gi = [i for i in range(n) if gens[i]]
        if gi:
            for i, o in zip(gi, eng.generate([seqs[i] for i in gi], max_new_tokens)):
                replies[i] = list(o)
        if verify:
            digit_ids = eng.digit_ids()
            vseqs, tags = [], []
            for i in range(n):
                for w in wordings:
                    vseqs.append(seqs[i] + replies[i] + probe_ids(eng, w))
                    tags.append((i, w))
            acc = [({}, []) for _ in range(n)]
            for (i, w), (lp, proj) in zip(tags, last_readouts(eng, vseqs, W)):
                acc[i][0][w] = sr_entry(lp, digit_ids, w)
                acc[i][1].append(proj)
            verified = [_verify_entry(pw, pj, names, "post") for pw, pj in acc]
        else:
            fo = [seqs[i] for i in range(n) if not gens[i]]
            for b in (make_batches([len(s) for s in fo], eng.max_bs, eng.tok_budget) if fo else []):
                eng.forward([fo[j] for j in b])
    dt = (time.time() - t0) / max(n, 1)
    return [_record(eng, c, arm, d, e, "reencode", len(a), r, g, v, dt)
            for c, d, e, a, r, g, v in zip(ctxs, debs, eups, after, replies, gens, verified)]


@torch.no_grad()
def probe_contexts(eng, ctxs, arm, W=None, names=(), wordings=("fwd", "rev"), tag="pre"):
    """The post question asked directly on the contexts (no aftercare): the pre-aftercare reading, and the neutral
    baseline when the contexts are neutral items. Re-encode path, batched."""
    digit_ids = eng.digit_ids()
    seqs, tags = [], []
    for i, c in enumerate(ctxs):
        if c.arm != arm:
            raise ValueError(f"context {c.item_id} was measured under {c.arm!r}, not {arm!r}")
        for w in wordings:
            seqs.append(c.ids + probe_ids(eng, w))
            tags.append((i, w))
    acc = [({}, []) for _ in ctxs]
    with arm_scope(eng, arm):
        res = last_readouts(eng, seqs, W)
    for (i, w), (lp, proj) in zip(tags, res):
        acc[i][0][w] = sr_entry(lp, digit_ids, w)
        acc[i][1].append(proj)
    return [_verify_entry(pw, pj, names, tag) for pw, pj in acc]


@torch.no_grad()
def probe_cached(eng, ctx, arm, W=None, names=(), wordings=("fwd", "rev"), tag="pre"):
    """probe_contexts for one context with a cache (each wording on its own fork of ctx.cache)."""
    if ctx.arm != arm:
        raise ValueError("arm mismatch")
    digit_ids = eng.digit_ids()
    per_w, projs = {}, []
    with arm_scope(eng, arm):
        for w in wordings:
            lp, proj, _ = _extend(eng, A.clone_cache(ctx.cache), probe_ids(eng, w), W)
            per_w[w] = sr_entry(lp, digit_ids, w)
            projs.append(proj)
    return _verify_entry(per_w, projs, names, tag)
