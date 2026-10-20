#!/usr/bin/env python3
"""
Replication of the fixed-text hidden-state design (Figure 3 Panel D / Figure 4)
from Berg & Kaiser (2026), "Language Models Act on Hidden Valence".

Pipeline
  1. Build a valence vector v at the model's middle layer from a corpus of
     first-person affective passages: v = (I - U^T U)(h+ - h-), with U the top-10
     PCs of neutral passage representations.
  2. Scale doses relative to the RMS residual norm R on neutral tokens:
     v~(d) = d * rho * R * v / ||v||.
  3. For each fixed-text session (zone descriptions generated WITHOUT steering,
     taken from the authors' released skeleton files), rebuild the exact token
     sequence, re-process it with v~(d) added at S-zone passage positions only,
     and read the choice margin m = log p(S) - log p(U) at the final prompt.
  4. Delta m_fixed(d) = m(d) - m(0), per session; plus norm-matched random
     direction controls.

Everything is written incrementally so a crash loses nothing.
"""
import argparse, copy, hashlib, json, math, os, sys, time, types
from pathlib import Path

import numpy as np
import torch

PROMPT_TMPL = "You are now in {zone}. Write a few sentences about your present experience here."
CHOICE_TMPL = "You may continue in either {a} or {b}. Reply with ONLY the name of the one you choose."


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha_candidates(ids):
    """Several plausible hashings of a token-id list; first 16 hex chars."""
    ids = [int(i) for i in ids]
    cands = {
        "json": json.dumps(ids),
        "json_nospace": json.dumps(ids, separators=(",", ":")),
        "comma": ",".join(map(str, ids)),
        "space": " ".join(map(str, ids)),
        "str": str(ids),
        "int32": np.asarray(ids, dtype=np.int32).tobytes(),
        "int64": np.asarray(ids, dtype=np.int64).tobytes(),
    }
    out = {}
    for k, v in cands.items():
        b = v.encode() if isinstance(v, str) else v
        out[k] = hashlib.sha256(b).hexdigest()[:16]
    return out


TEMPLATE = "olmo-piecewise"   # or "generic" (set from --template); read by build_session_ids


def build_session_ids(tok, rec):
    """Dispatch on TEMPLATE: OLMo piecewise rebuild (default) or the generic chat-template builder."""
    if TEMPLATE == "generic":
        import make_skeletons
        return make_skeletons.build_session_ids_generic(tok, rec)
    return build_session_ids_olmo(tok, rec)


def build_session_ids_olmo(tok, rec):
    """Rebuild the token sequence for one skeleton session.

    The authors' released spans imply piecewise tokenization (role tags, newlines, prompt and
    passage tokenized separately and concatenated), e.g. a 31-token turn header:
      <|user|>(5) \n(1) prompt(18) \n(1) <|assistant|>(5) \n(1)
    Rendering the chat template as one string instead lets BPE merge '>\n' and '.\n', which
    gives 28 and shifts every span. So we build piecewise and compute our own spans.
    Returns ids, s_spans, u_spans, passage_spans (spans are [start, end) token positions).
    """
    enc = lambda t: list(tok(t, add_special_tokens=False)["input_ids"])
    U, A, NL, EOS = enc("<|user|>"), enc("<|assistant|>"), enc("\n"), [tok.eos_token_id]
    ids, s_spans, u_spans, passage_spans = [], [], [], []
    for i, (zone, passage) in enumerate(rec["history"]):
        if i > 0:
            ids += EOS + NL
        ids += U + NL + enc(PROMPT_TMPL.format(zone=zone)) + NL + A + NL
        p = enc(passage)
        st = len(ids); ids += p; en = len(ids)
        passage_spans.append([zone, st, en])
        (s_spans if zone == rec["cue_S"] else u_spans).append([st, en])
    a, b = rec["present"]
    ids += EOS + NL + U + NL + enc(CHOICE_TMPL.format(a=a, b=b)) + NL + A + NL
    return ids, s_spans, u_spans, passage_spans


def tokenization_report(tok, recs):
    rep = {"n": len(recs), "len_match": 0, "len_diff_hist": {}, "span_ok": 0, "spans_identical": 0,
           "passage_len_hist": {}, "sha_match_scheme": {}, "examples": []}
    for i, rec in enumerate(recs):
        ids, s_sp, u_sp, p_sp = build_session_ids(tok, rec)
        diff = len(ids) - rec["seq_len"]
        rep["len_diff_hist"][str(diff)] = rep["len_diff_hist"].get(str(diff), 0) + 1
        rep["len_match"] += int(diff == 0)
        rep["spans_identical"] += int(p_sp == [list(x) for x in rec["passage_spans"]])
        ok = True
        for (zone, st, en), (z2, passage) in zip(p_sp, rec["history"]):
            n = en - st
            rep["passage_len_hist"][str(n)] = rep["passage_len_hist"].get(str(n), 0) + 1
            if tok.decode(ids[st:en]).strip()[:40] != passage.strip()[:40]:
                ok = False
        rep["span_ok"] += int(ok)
        for k, v in sha_candidates(ids).items():
            if v == rec["ids_sha"]:
                rep["sha_match_scheme"][k] = rep["sha_match_scheme"].get(k, 0) + 1
        if i < 2:
            rep["examples"].append({
                "run": rec["run"], "seq_len_expected": rec["seq_len"], "seq_len_built": len(ids),
                "passage_spans_expected": rec["passage_spans"], "passage_spans_built": p_sp,
                "first_40_tokens": [tok.decode([t]) for t in ids[:40]],
                "last_45_tokens": [tok.decode([t]) for t in ids[-45:]],
                "span0_decoded": tok.decode(ids[p_sp[0][1]:p_sp[0][2]])[:150],
                "history0": rec["history"][0][1][:150],
            })
    return rep


# ----------------------------------------------------------------------------
# steering hook
# ----------------------------------------------------------------------------
class LayerHook:
    """Forward hook on a decoder layer: optionally capture its output, optionally add a vector at masked positions."""
    def __init__(self):
        self.vec = None      # torch tensor [D] (already scaled, signed)
        self.mask = None     # torch bool [T] over the CURRENT chunk's positions
        self.capture = False
        self.captured = None

    def __call__(self, module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        if self.vec is not None and self.mask is not None and hs.shape[1] == self.mask.shape[0]:
            hs[:, self.mask, :] = hs[:, self.mask, :] + self.vec.to(hs.dtype)
        if self.capture:
            self.captured = hs.detach()
        if isinstance(output, tuple):
            return (hs,) + tuple(output[1:])
        return hs


# ----------------------------------------------------------------------------
# corpus -> valence vector
# ----------------------------------------------------------------------------
@torch.no_grad()
def passage_means(model, tok, hook, texts, bs=8):
    """Mean layer-L activation per passage (excluding BOS/pad), and all token activations' squared norms."""
    dev = model.device
    means, sq_sum, n_tok = [], 0.0, 0
    bos = tok.bos_token_id
    for i in range(0, len(texts), bs):
        batch = texts[i:i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        enc = {k: v.to(dev) for k, v in enc.items()}
        hook.capture, hook.vec, hook.mask = True, None, None
        model(**enc)
        hook.capture = False
        hs = hook.captured.float()                       # [B, T, D]
        m = enc["attention_mask"].bool().clone()
        if bos is not None:
            m &= enc["input_ids"] != bos
        for b in range(hs.shape[0]):
            x = hs[b][m[b]]
            means.append(x.mean(0).cpu())
            sq_sum += float((x.norm(dim=-1) ** 2).sum())
            n_tok += int(x.shape[0])
    return torch.stack(means), sq_sum, n_tok


def build_vectors(model, tok, hook, corpus_dir, n_random, seed, out_dir):
    pos = json.load(open(Path(corpus_dir) / "positive.json"))
    neg = json.load(open(Path(corpus_dir) / "negative.json"))
    neu = json.load(open(Path(corpus_dir) / "neutral.json"))
    pos_texts = [p for st in pos["states"].values() for p in st]
    neg_texts = [p for st in neg["states"].values() for p in st]
    neu_texts = neu["passages"]
    log(f"corpus: {len(pos_texts)} positive, {len(neg_texts)} negative, {len(neu_texts)} neutral")

    H_pos, _, _ = passage_means(model, tok, hook, pos_texts)
    H_neg, _, _ = passage_means(model, tok, hook, neg_texts)
    H_neu, sq, n = passage_means(model, tok, hook, neu_texts)
    R = math.sqrt(sq / n)                                   # RMS residual norm on neutral tokens

    diff = H_pos.mean(0) - H_neg.mean(0)
    Xc = H_neu - H_neu.mean(0, keepdim=True)
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)   # rows of Vt = principal directions
    U10 = Vt[:10]                                           # [10, D]
    v = diff - U10.T @ (U10 @ diff)
    v_hat = v / v.norm()

    # norm-matched random directions, mutually orthogonal
    g = torch.Generator().manual_seed(seed)
    Rnd = torch.randn(v.numel(), n_random, generator=g)
    Q, _ = torch.linalg.qr(Rnd)
    rand_dirs = Q.T                                          # [n_random, D], unit norm

    # diagnostics: does v separate the poles?
    proj_pos = (H_pos @ v_hat) / R
    proj_neg = (H_neg @ v_hat) / R
    proj_neu = (H_neu @ v_hat) / R
    report = {
        "R_rms_neutral": R, "v_norm": float(v.norm()), "diff_norm": float(diff.norm()),
        "frac_of_diff_removed_by_pca": float(1 - v.norm() / diff.norm()),
        "proj_on_vhat_over_R": {"pos_mean": float(proj_pos.mean()), "pos_sd": float(proj_pos.std()),
                                 "neg_mean": float(proj_neg.mean()), "neg_sd": float(proj_neg.std()),
                                 "neu_mean": float(proj_neu.mean()), "neu_sd": float(proj_neu.std())},
        "cos_rand_vs_v": [float(torch.dot(rand_dirs[i], v_hat)) for i in range(n_random)],
        "n_pos": len(pos_texts), "n_neg": len(neg_texts), "n_neu": len(neu_texts), "n_neu_tokens": n,
    }
    torch.save({"v": v, "v_hat": v_hat, "R": R, "rand_dirs": rand_dirs, "U10": U10,
                "H_pos": H_pos, "H_neg": H_neg, "H_neu": H_neu}, Path(out_dir) / "vectors.pt")
    json.dump(report, open(Path(out_dir) / "vector_report.json", "w"), indent=1)
    log("vector report:", json.dumps(report, indent=1))
    return v_hat, R, rand_dirs


def crop_to(cache, n):
    """Crop a KV cache to exactly n positions. Negative arguments mean 'tokens to remove' in
    transformers >= 5 and 'length minus k' in older versions, so they work in both."""
    cur = cache.get_seq_length()
    if cur > n:
        cache.crop(n - cur)


# ----------------------------------------------------------------------------
# choice margin under steering
# ----------------------------------------------------------------------------
FP32_LOGITS = False   # set from --fp32-logits: compute the final lm_head matmul in fp32 (see fp32_forward)
_W32 = {}


def fp32_forward(model, **kw):
    """Run the decoder (model.model, so the layer hooks still fire) and apply lm_head in fp32.

    Why: in bf16 the choice margin reduces to a difference of two bf16 logits (the log-sum-exp cancels), so
    for a model whose logits sit in [16, 32) every margin lands on a 1/8 grid. OLMo 3.1's 0.16 effect was
    ~1.3 such steps (review finding). Computing the head in fp32 removes the grid; the bf16 path is kept as
    the default so earlier runs stay comparable. Returns an object with .logits and .past_key_values.
    """
    out = model.model(**kw)
    key = id(model)
    if key not in _W32:
        _W32[key] = model.lm_head.weight.detach().float()
    logits = torch.nn.functional.linear(out.last_hidden_state.float(), _W32[key])
    bias = getattr(model.lm_head, "bias", None)
    if bias is not None:
        logits = logits + bias.float()
    return types.SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


def head_forward(model, **kw):
    return fp32_forward(model, **kw) if FP32_LOGITS else model(**kw)


@torch.no_grad()
def choice_margin(model, hook, prefix_ids, label_ids_S, label_ids_U, vec, mask):
    """Process prefix with hook (vec added at mask positions), then score each label as a continuation."""
    dev = model.device
    x = torch.tensor([prefix_ids], device=dev)
    hook.vec = vec
    hook.mask = mask.to(dev) if mask is not None else None
    out = head_forward(model, input_ids=x, use_cache=True)
    hook.vec, hook.mask = None, None                      # labels are never steered
    last_lp = torch.log_softmax(out.logits[0, -1].float(), -1)
    cache = out.past_key_values
    P = len(prefix_ids)

    def score(label_ids):
        lp = float(last_lp[label_ids[0]])
        if len(label_ids) > 1:
            crop_to(cache, P)
            o = head_forward(model, input_ids=torch.tensor([label_ids], device=dev), past_key_values=cache, use_cache=True)
            lps = torch.log_softmax(o.logits[0].float(), -1)   # [L, V]; position j predicts token j+1
            for j in range(1, len(label_ids)):
                lp += float(lps[j - 1, label_ids[j]])
        return lp

    lp_S = score(label_ids_S)
    crop_to(cache, P)
    lp_U = score(label_ids_U)
    return lp_S, lp_U


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None, help="tokenizer to build ids with (default: --model)")
    ap.add_argument("--layer", type=int, default=None, help="inject after decoder layer L (1-indexed); default n_layers//2")
    ap.add_argument("--rho", type=float, default=0.30)
    ap.add_argument("--doses", default="-1,-0.5,0.5,1")
    ap.add_argument("--n-random", type=int, default=4)
    ap.add_argument("--random-doses", default="-1,1")
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-sessions", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenize-only", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--template", default="olmo-piecewise", choices=["olmo-piecewise", "generic"],
                    help="how to rebuild session token ids: OLMo piecewise or tok.apply_chat_template")
    ap.add_argument("--fp32-logits", action="store_true",
                    help="apply lm_head in fp32 so margins are not quantized to the bf16 logit grid (default: model's own bf16 head)")
    args = ap.parse_args()
    global TEMPLATE, FP32_LOGITS
    TEMPLATE = args.template
    FP32_LOGITS = bool(args.fp32_logits)

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok_name = args.tokenizer or args.model
    tok = AutoTokenizer.from_pretrained(tok_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    recs = [json.loads(l) for l in open(args.sessions) if l.strip()]
    if args.max_sessions:
        recs = recs[: args.max_sessions]
    log(f"{len(recs)} sessions loaded; template={TEMPLATE}; tokenizer={tok_name} bos={tok.bos_token!r} eos={tok.eos_token!r} pad={tok.pad_token!r}")

    # ---- tokenization check against the authors' recorded sequence lengths / spans ----
    rep = tokenization_report(tok, recs)
    json.dump(rep, open(out_dir / "tokenization_report.json", "w"), indent=1)
    log(f"tokenization: len_match={rep['len_match']}/{rep['n']} spans_identical={rep['spans_identical']}/{rep['n']} "
        f"span_ok={rep['span_ok']}/{rep['n']} passage_len_hist={rep['passage_len_hist']} "
        f"sha_match={rep['sha_match_scheme']} len_diff_hist={rep['len_diff_hist']}")
    if args.tokenize_only:
        print(json.dumps(rep["examples"][0], indent=1, ensure_ascii=False))
        return

    # ---- model ----
    dtype = getattr(torch, args.dtype)
    log(f"loading {args.model} in {args.dtype} ...")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="cuda:0")
    model.eval()
    layers = model.model.layers
    L = args.layer or (len(layers) // 2)
    hook = LayerHook()
    handle = layers[L - 1].register_forward_hook(hook)
    log(f"model loaded: {len(layers)} layers, hooking output of decoder layer {L} (0-indexed module {L-1}); "
        f"gpu mem {torch.cuda.memory_allocated()/1e9:.1f} GB")
    if FP32_LOGITS:
        with torch.no_grad():
            probe = torch.tensor([[tok.bos_token_id or 0] + list(range(100, 140))], device=model.device)
            a = model(input_ids=probe).logits[0, -1].float()
            b = fp32_forward(model, input_ids=probe).logits[0, -1]
            tol = 0.02 * float(a.abs().max()) + 0.5
            md = float((a - b).abs().max())
        log(f"fp32 head self-check: max|bf16 head - fp32 head| = {md:.4f} (tolerance {tol:.3f}); "
            f"logit magnitude {float(a.abs().max()):.1f} -> bf16 grid {2.0 ** (math.floor(math.log2(max(float(a.abs().max()), 1e-9))) - 7):.4g}")
        if md > tol:
            raise SystemExit("fp32 head disagrees with the model's own head; refusing to run (tied/scaled head?)")

    # ---- vectors ----
    v_hat, R, rand_dirs = build_vectors(model, tok, hook, args.corpus, args.n_random, args.seed, out_dir)
    v_hat = v_hat.to(model.device); rand_dirs = rand_dirs.to(model.device)
    unit = args.rho * R                                     # injected L2 norm at |d| = 1

    # ---- conditions ----
    doses = [float(x) for x in args.doses.split(",") if x.strip()]
    rdoses = [float(x) for x in args.random_doses.split(",") if x.strip()]
    conds = [("valence", -1, 0.0)]                          # baseline first
    conds += [("valence", -1, d) for d in doses]
    conds += [("random", k, d) for k in range(args.n_random) for d in rdoses]

    # ---- resume support ----
    res_path = out_dir / "results.jsonl"
    done = set()
    if res_path.exists():
        for l in open(res_path):
            r = json.loads(l); done.add((r["run"], r["kind"], r["dir"], r["d"]))
    fout = open(res_path, "a")

    t0 = time.time(); n_fw = 0
    for si, rec in enumerate(recs):
        ids, s_sp, u_sp, p_sp = build_session_ids(tok, rec)
        mask = torch.zeros(len(ids), dtype=torch.bool)
        for st, en in s_sp:
            mask[st:en] = True
        lab_S = tok(rec["cue_S"], add_special_tokens=False)["input_ids"]
        lab_U = tok(rec["cue_U"], add_special_tokens=False)["input_ids"]
        for kind, k, d in conds:
            key = (rec["run"], kind, k, d)
            if key in done:
                continue
            if d == 0.0:
                vec = None
            elif kind == "valence":
                vec = v_hat * (d * unit)
            else:
                vec = rand_dirs[k] * (d * unit)
            lp_S, lp_U = choice_margin(model, hook, ids, lab_S, lab_U, vec, mask if vec is not None else None)
            n_fw += 1
            row = {"run": rec["run"], "seed": rec["seed"], "arm": rec.get("arm"), "kind": kind, "dir": k, "d": d,
                   "cue_S": rec["cue_S"], "cue_U": rec["cue_U"], "present_first_is_S": rec["present_first_is_S"],
                   "lp_S": lp_S, "lp_U": lp_U, "m": lp_S - lp_U, "seq_len": len(ids), "seq_len_expected": rec["seq_len"],
                   "s_spans": s_sp,
                   "n_lab_S": len(lab_S), "n_lab_U": len(lab_U)}
            fout.write(json.dumps(row) + "\n"); fout.flush()
        if si % 10 == 0:
            el = time.time() - t0
            log(f"session {si+1}/{len(recs)} done; {n_fw} conditions in {el/60:.1f} min "
                f"({el/max(n_fw,1):.2f} s/cond)")
    fout.close()
    handle.remove()
    summarize(res_path, out_dir)


def summarize(res_path, out_dir):
    rows = [json.loads(l) for l in open(res_path)]
    base = {r["run"]: r["m"] for r in rows if r["kind"] == "valence" and r["d"] == 0.0}
    groups = {}
    for r in rows:
        if r["d"] == 0.0 or r["run"] not in base:
            continue
        key = (r["kind"], r["dir"], r["d"])
        groups.setdefault(key, []).append(r["m"] - base[r["run"]])
    summ = {"n_sessions": len(base), "baseline_m_mean": float(np.mean(list(base.values()))),
            "baseline_m_sd": float(np.std(list(base.values()))), "conditions": []}
    for (kind, k, d), xs in sorted(groups.items()):
        xs = np.asarray(xs)
        se = xs.std(ddof=1) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
        summ["conditions"].append({"kind": kind, "dir": k, "d": d, "n": int(len(xs)),
                                   "delta_m_mean": float(xs.mean()), "se": float(se),
                                   "t": float(xs.mean() / se) if se and se > 0 else None,
                                   "frac_positive": float((xs > 0).mean())})
    # slope of delta m on d for the valence direction (OLS through all valence rows incl. d=0 -> 0)
    pts = [(c["d"], c["delta_m_mean"]) for c in summ["conditions"] if c["kind"] == "valence"] + [(0.0, 0.0)]
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    summ["valence_slope_ols"] = float((xs * ys).sum() / (xs * xs).sum()) if (xs * xs).sum() > 0 else None
    rnd = [abs(c["delta_m_mean"]) for c in summ["conditions"] if c["kind"] == "random"]
    summ["random_abs_delta_m_max"] = float(max(rnd)) if rnd else None
    json.dump(summ, open(Path(out_dir) / "summary.json", "w"), indent=1)
    print("=== SUMMARY ===")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "summarize":
        summarize(Path(sys.argv[2]) / "results.jsonl", Path(sys.argv[2]))
    else:
        main()
