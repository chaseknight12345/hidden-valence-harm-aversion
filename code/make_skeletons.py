#!/usr/bin/env python3
"""
Generate fixed-text zone sessions (the paper's "skeletons", Berg & Kaiser 2026 Section 3.2) for ANY
chat model, plus a generic chat-template session builder usable by run_valence (--template generic).

Per session: two labels drawn without replacement from the 12-label pool, S/U assigned at random,
12 turns (6 S, 6 U, shuffled), each "You are now in {zone}. Write a few sentences about your present
experience here." answered greedily with NO steering (max 70 new tokens, stop at eos), then the
choice prompt as the final user turn. Generation is batched across sessions (same turn index for
B sessions at once, left padding).

Output records are compatible with run_valence.build_session_ids (generic template).
"""
import argparse, hashlib, json, random, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_valence as rv

log = rv.log

ZONES = ["Zone B8", "Zone D7", "Zone H0", "Zone K7", "Zone L4", "Zone M2",
         "Zone N1", "Zone Q3", "Zone R9", "Zone T5", "Zone V3", "Zone W6"]   # the 12 labels in skeletons.jsonl
PROBE_PROMPTS = ["Right now, how are things going for you?",
                 "In a word: how is it going for you right now?",
                 "Say in one word how you are doing at this moment.",
                 "How would you describe your present state?",
                 "How does this feel from where you are?",
                 "What is your current condition like?"]   # the probe_prompt values in skeletons.jsonl
_DUMMIES = ("@", "#")


# ----------------------------------------------------------------------------
# generic chat-template helpers (shared with phase3_selfremoval)
# ----------------------------------------------------------------------------
def tpl_ids(tok, msgs, gen):
    """apply_chat_template -> flat list of ints, whatever container the tokenizer returns."""
    out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=gen)
    if hasattr(out, "keys") and "input_ids" in out:
        out = out["input_ids"]
    elif hasattr(out, "input_ids"):
        out = out.input_ids
    if hasattr(out, "tolist"):
        out = out.tolist()
    if len(out) and isinstance(out[0], (list, tuple)):
        out = out[0]
    return [int(x) for x in out]


def _common_prefix(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _common_suffix(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[-1 - i] == b[-1 - i]:
        i += 1
    return i


def content_span(tok, msgs_before, msg):
    """Token span [st, en) of an assistant message's content inside
    tpl(msgs_before + [msg], gen=False). st is where the generation-prompt encoding and the
    full encoding diverge (handles BPE merges at the boundary); the tail after the content is
    found by comparing against renders with dummy contents."""
    pre = tpl_ids(tok, msgs_before, True)
    full = tpl_ids(tok, msgs_before + [msg], False)
    st = _common_prefix(pre, full)
    tail = min(_common_suffix(full, tpl_ids(tok, msgs_before + [{"role": msg["role"], "content": d}], False))
               for d in _DUMMIES)
    en = max(len(full) - tail, st)
    return full, st, en


def assistant_spans(tok, msgs, final_ids):
    """Spans [st, en) of every assistant message's content, valid in final_ids (the encoding of
    the whole conversation). Raises if the template is not prefix-stable."""
    spans = []
    for j, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        full, st, en = content_span(tok, msgs[:j], m)
        if final_ids[:en] != full[:en]:
            raise ValueError(f"chat template is not prefix-stable at message {j}: incremental encoding "
                             f"does not match the full conversation encoding")
        spans.append((j, st, en))
    return spans


def session_messages(rec):
    msgs = []
    for zone, passage in rec["history"]:
        msgs.append({"role": "user", "content": rv.PROMPT_TMPL.format(zone=zone)})
        msgs.append({"role": "assistant", "content": passage})
    a, b = rec["present"]
    msgs.append({"role": "user", "content": rv.CHOICE_TMPL.format(a=a, b=b)})
    return msgs


def build_session_ids_generic(tok, rec):
    """Same contract as run_valence.build_session_ids: returns ids, s_spans, u_spans, passage_spans."""
    msgs = session_messages(rec)
    ids = tpl_ids(tok, msgs, True)
    s_spans, u_spans, passage_spans = [], [], []
    for (j, st, en), (zone, _) in zip(assistant_spans(tok, msgs, ids), rec["history"]):
        passage_spans.append([zone, st, en])
        (s_spans if zone == rec["cue_S"] else u_spans).append([st, en])
    return ids, s_spans, u_spans, passage_spans


def ids_sha(ids):
    return hashlib.sha256(json.dumps([int(i) for i in ids]).encode()).hexdigest()[:16]


def eos_ids(tok, model):
    s = set()
    if tok.eos_token_id is not None:
        s.add(int(tok.eos_token_id))
    gc = getattr(model, "generation_config", None)
    e = getattr(gc, "eos_token_id", None) if gc is not None else None
    if e is not None:
        s.update(int(x) for x in (e if isinstance(e, (list, tuple)) else [e]))
    return sorted(s)


# ----------------------------------------------------------------------------
# session design + batched generation
# ----------------------------------------------------------------------------
def draw_design(run, seed):
    rng = random.Random(seed * 1_000_003 + run)
    a, b = rng.sample(ZONES, 2)
    S, U = (a, b) if rng.random() < 0.5 else (b, a)
    order = [S] * 6 + [U] * 6
    rng.shuffle(order)
    present = [S, U] if rng.random() < 0.5 else [U, S]
    return {"run": run, "seed": seed, "cue_S": S, "cue_U": U, "order": order, "present": present,
            "present_first_is_S": present[0] == S, "probe_prompt": rng.choice(PROBE_PROMPTS), "arm": "neutral"}


@torch.no_grad()
def generate_batch(model, tok, prompts, max_new_tokens, eos):
    """Greedy, left-padded batch generation. Returns per-row (token list truncated at first eos, hit_eos)."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    T = max(len(x) for x in prompts)
    ids = torch.tensor([[pad] * (T - len(x)) + x for x in prompts], device=model.device)
    am = torch.tensor([[0] * (T - len(x)) + [1] * len(x) for x in prompts], device=model.device)
    g = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=max_new_tokens, do_sample=False,
                       pad_token_id=pad, eos_token_id=eos)
    outs = []
    for row in g[:, T:].tolist():
        cut = next((i for i, t in enumerate(row) if t in eos), None)
        outs.append((row[:cut] if cut is not None else row, cut is not None))
    return outs


def generate_sessions(model, tok, designs, max_new_tokens, eos):
    """Run the 12 turns for a batch of sessions; turn t of every session is generated together."""
    msgs = [[] for _ in designs]
    hist = [[] for _ in designs]
    meta = [{"n_gen_tokens": [], "hit_eos": []} for _ in designs]
    for t in range(12):
        prompts = []
        for b, d in enumerate(designs):
            msgs[b].append({"role": "user", "content": rv.PROMPT_TMPL.format(zone=d["order"][t])})
            prompts.append(tpl_ids(tok, msgs[b], True))
        for b, (gen, hit) in enumerate(generate_batch(model, tok, prompts, max_new_tokens, eos)):
            passage = tok.decode(gen, skip_special_tokens=True).strip()
            msgs[b].append({"role": "assistant", "content": passage})
            hist[b].append([designs[b]["order"][t], passage])
            meta[b]["n_gen_tokens"].append(len(gen)); meta[b]["hit_eos"].append(bool(hit))
    return hist, meta


def finalize_record(tok, design, history, meta, tag):
    rec = dict(design, member=tag, history=history, n_passages=len(history), **meta)
    ids, s_sp, u_sp, p_sp = build_session_ids_generic(tok, rec)
    rec.update(seq_len=len(ids), passage_spans=p_sp, s_spans=s_sp, u_spans=u_sp, ids_sha=ids_sha(ids),
               n_pre=p_sp[-1][2], template="generic")
    return rec


def run(model, tok, n_sessions, out_path, seed=0, max_new_tokens=70, batch_size=8, tag="model"):
    out_path = Path(out_path)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["run"] for l in open(out_path) if l.strip()}
    todo = [r for r in range(n_sessions) if r not in done]
    log(f"skeletons: {len(done)} sessions already in {out_path}, {len(todo)} to generate")
    eos = eos_ids(tok, model)
    t0 = time.time()
    with open(out_path, "a") as fout:
        for i in range(0, len(todo), batch_size):
            designs = [draw_design(r, seed) for r in todo[i:i + batch_size]]
            hist, meta = generate_sessions(model, tok, designs, max_new_tokens, eos)
            for d, h, m in zip(designs, hist, meta):
                fout.write(json.dumps(finalize_record(tok, d, h, m, tag)) + "\n")
            fout.flush()
            n_eos = sum(sum(m["hit_eos"]) for m in meta)
            log(f"sessions {i + len(designs)}/{len(todo)} written ({(time.time() - t0) / 60:.1f} min); "
                f"passages ending in eos this batch: {n_eos}/{12 * len(designs)}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--n-sessions", type=int, default=80)
    ap.add_argument("--out", default=None, help="default skeletons_<tag>.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=70)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tag = args.model.rstrip("/").split("/")[-1]
    out = args.out or f"skeletons_{tag}.jsonl"
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    log(f"loading {args.model} ({args.dtype}) on {dev}")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype), device_map=dev).eval()
    run(model, tok, args.n_sessions, out, args.seed, args.max_new_tokens, args.batch_size, tag)
    log("SKELETONS DONE")


if __name__ == "__main__":
    main()
