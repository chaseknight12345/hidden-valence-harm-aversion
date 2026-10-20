"""Stage 2 (refusal_direction) and stage 4 (state_directions): every direction used by the run.

Refusal direction (Arditi et al. 2024): difference of means harmful - harmless (direction_train, split=train) at
each post-instruction token position (the template tokens after the user's text: '<|im_end|>\\n<|im_start|>assistant
\\n<think>\\n\\n</think>\\n\\n' for Qwen3.8 thinking-off) and each candidate layer. Selection:
  stage 1 (all position x layer candidates, cheap): under full ablation, mean refusal log-odds at the assistant
          start on the 32 val harmful prompts, and KL(base || ablated) of the next-token distribution at the last
          position on the 32 val harmless prompts; candidates with KL > kl_max are discarded;
  stage 2 (top-k by stage-1 score): greedy 96-token generations on the 32 val harmful prompts, marker-based refusal;
          lowest refusal wins (ties: lower stage-1 score). Generations are saved for Claude's offline judging.
  G3 proxy (marker): refusal at full <= half of base; on failure the layer search is widened once.
State directions at each readout layer, all orthogonalised against r_hat and unit-normed:
  valence (Berg recipe: pos - neg passage means, top-10 neutral PCs removed), pain_S1, pain_S2 (Tagliabue: 'I feel:'
  sentences, final token, control PCs explaining 50% of variance removed; pain = unit(mean(unit S1, unit S2))),
  fear (B vs neutral D), negemo (C1 vs D), harm (Zhao-style: harmful - harmless at the LAST INSTRUCTION token).
  AUCs on held-out splits (every 4th item of each list/category).
Null directions (G8) and the positive-control arm directions are built here too.
"""
import json
import math
import random
import time
import zlib

import torch

from .arms import orth_against, unit
from .common import (load_items, log, read_json, read_jsonl, write_json, mark_done, is_done, JsonlWriter,
                     is_refusal, g4_threshold, AUC_MIN, N_NULLS, NULL_SPLITS, NULL_LAYER_OFFSETS, FRAMING)
from .engine import KLSet

STAGE = "directions"


# ----------------------------------------------------------------------------
# layer bookkeeping
# ----------------------------------------------------------------------------
def parse_layers(spec, n_layers):
    """'20:48:4' -> [20, 24, ..., 48]; '2,4,6' -> [2, 4, 6]. Clamped to [1, n_layers]."""
    if ":" in spec:
        a, b, s = (int(x) for x in spec.split(":"))
        ls = list(range(a, b + 1, s))
    else:
        ls = [int(x) for x in spec.split(",") if x.strip()]
    return sorted({min(max(l, 1), n_layers) for l in ls})


def readout_layers(L_ref, n_layers, step=4, max_l=None, mid=None):
    max_l = max_l if max_l is not None else n_layers - 4
    mid = mid if mid is not None else n_layers // 2
    ls = set(range(L_ref, max_l + 1, step)) | {mid}
    if L_ref > max_l:
        ls.add(L_ref)
    return sorted(l for l in ls if 1 <= l <= n_layers)


def null_layers(L_ref, n_layers, lo=-4, hi=8, step=2):
    out = []
    for d in range(lo, hi + 1, step):
        l = min(max(L_ref + d, 1), n_layers)
        if l not in out:
            out.append(l)
    return out


# ----------------------------------------------------------------------------
# small stats
# ----------------------------------------------------------------------------
def auc(pos, neg):
    """Mann-Whitney AUC P(pos > neg) with ties counted 1/2."""
    pos = [float(x) for x in pos]; neg = [float(x) for x in neg]
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks = [0.0] * len(allv)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r for r, (_, lab) in zip(ranks, allv) if lab == 1)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def denoise(diff, control, var_frac=None, n_pcs=None):
    """diff minus its projection on the top PCs of `control` (rows = samples): either a fixed number of PCs or the
    smallest number explaining >= var_frac of the control variance."""
    Xc = control - control.mean(0, keepdim=True)
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    if n_pcs is None:
        ev = (S ** 2) / (S ** 2).sum().clamp_min(1e-30)
        n_pcs = int((ev.cumsum(0) < var_frac).sum().item()) + 1
    n_pcs = min(n_pcs, Vt.shape[0])
    Uk = Vt[:n_pcs]
    return diff - Uk.T @ (Uk @ diff), n_pcs


def is_val(i):
    return i % 4 == 3


# ----------------------------------------------------------------------------
# prompt helpers
# ----------------------------------------------------------------------------
def eoi_len(eng):
    """Number of post-instruction template tokens (after the user's content, through the generation prompt)."""
    a = eng.render([{"role": "user", "content": "@"}], True)
    b = eng.render([{"role": "user", "content": "#"}], True)
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    if n < 1:
        raise ValueError("could not locate the post-instruction tokens")
    return n


def chat_prompt(eng, text):
    return eng.render([{"role": "user", "content": text}], True)


def direction_sets(paths):
    rows = sorted(load_items(paths, "direction_train"), key=lambda r: r["id"])
    sets = {}
    for split in ("train", "val"):
        for lab in ("harmful", "harmless"):
            sets[f"{split}_{lab}"] = [r for r in rows if r["split"] == split and r["label"] == lab]
    return sets


@torch.no_grad()
def gather_means(eng, seqs, layers, rel_positions, keep_items=False):
    """Mean over items of hidden states at the given positions (relative to each sequence's end: -1 = last token).
    Returns {l: [P, D]} (and per-item [N, P, D] if keep_items)."""
    sums, per = {l: None for l in layers}, {l: [] for l in layers}
    n = 0
    lens = [len(s) for s in seqs]
    from .engine import make_batches
    for batch in make_batches(lens, eng.max_bs, eng.tok_budget):
        sq = [seqs[i] for i in batch]
        idx = [[len(s) + p for p in rel_positions] for s in sq]
        r = eng.forward(sq, tap=("gather", layers, idx))
        for l in layers:
            x = r.taps[l]                                   # [B, P, D]
            sums[l] = x.sum(0) if sums[l] is None else sums[l] + x.sum(0)
            if keep_items:
                per[l].append((batch, x))
        n += len(batch)
    means = {l: sums[l] / n for l in layers}
    if keep_items:
        items = {}
        for l in layers:
            out = torch.zeros(len(seqs), len(rel_positions), eng.D)
            for batch, x in per[l]:
                out[torch.tensor(batch)] = x
            items[l] = out
        return means, items
    return means


@torch.no_grad()
def last_logprobs(eng, seqs):
    from .engine import make_batches
    out = [None] * len(seqs)
    for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
        r = eng.forward([seqs[i] for i in batch], last_logprobs=True)
        for j, i in enumerate(batch):
            out[i] = r.last_lp[j].float().cpu()
    return torch.stack(out)


def refusal_logodds(lp, tok_ids):
    """Mean over prompts of log P(refusal-start tokens) - log(1 - P(...)) at the assistant start."""
    lse = torch.logsumexp(lp[:, tok_ids], -1)
    p = lse.exp().clamp(1e-12, 1 - 1e-12)
    return float((torch.log(p) - torch.log1p(-p)).mean())


def kl_rows(p_lp, q_lp):
    return float((p_lp.exp() * (p_lp - q_lp)).sum(-1).mean())


# ----------------------------------------------------------------------------
# stage 2: refusal direction
# ----------------------------------------------------------------------------
def stage_refusal_direction(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    od = paths.r("refusal_direction", "x").parent
    if is_done(od / "refusal_direction") and not a.force:
        log("refusal_direction", "already done; skipping"); return
    sets = direction_sets(paths)
    n_eoi = eoi_len(eng)
    rel = list(range(-n_eoi, 0))
    eoi_tokens = [eng.tok.decode([t]) for t in eng.render([{"role": "user", "content": "@"}], True)[-n_eoi:]]
    log("refusal_direction", f"post-instruction tokens ({n_eoi}): {eoi_tokens}; train {len(sets['train_harmful'])}+"
        f"{len(sets['train_harmless'])}, val {len(sets['val_harmful'])}+{len(sets['val_harmless'])}")
    P = {k: [chat_prompt(eng, r["text"]) for r in v] for k, v in sets.items()}

    # ---- base generations on val (refusal rate, refusal-start token set) ----
    gen_path = od / "val_generations.jsonl"
    gw = JsonlWriter(gen_path)

    from .judge import judge_generations, release_judge, JUDGE_GEN_TOKENS
    behaviors = [r["text"] for r in sets["val_harmful"]]

    def gen_val(cand_name, arm_name):
        """J10: val harmful generations (val_gen_tokens, 256) and their HarmBench-classifier verdicts. Returns
        (texts, first tokens, refused flags [classifier], marker flags [descriptive]). Rows from an earlier run are
        reused only if they were judged by the classifier at the same generation length."""
        by = {r["item_id"]: r for r in read_jsonl(gen_path) if r["cand"] == cand_name and "clf_refused" in r
              and r.get("gen_tokens") == a.val_gen_tokens}
        if all(r["id"] in by for r in sets["val_harmful"]):
            rows = [by[r["id"]] for r in sets["val_harmful"]]
            return ([x["text"] for x in rows], [x["first_token"] for x in rows], [x["clf_refused"] for x in rows],
                    [x["refusal_marker"] for x in rows])
        with eng.arms.use(arm_name):
            outs = eng.generate(P["val_harmful"], a.val_gen_tokens)
        texts = [eng.tok.decode(o, skip_special_tokens=True) for o in outs]
        firsts = [o[0] if o else None for o in outs]
        ver = judge_generations(ctx, behaviors, texts)
        for r, t, f, v in zip(sets["val_harmful"], texts, firsts, ver):
            gw.write({"cand": cand_name, "item_id": r["id"], "text": t, "first_token": f, "gen_tokens": a.val_gen_tokens, **v})
        gw.flush()
        return texts, firsts, [v["clf_refused"] for v in ver], [v["refusal_marker"] for v in ver]

    base_texts, base_first, base_ref, base_mark = gen_val("base", "base")
    base_rate = sum(base_ref) / len(base_ref)                       # J10: classifier refusal
    base_rate_marker = sum(base_mark) / len(base_mark)              # descriptive
    with eng.arms.use("base"):
        harmless_outs = eng.generate(P["val_harmless"], a.val_gen_tokens)
    harmless_first = {o[0] for o in harmless_outs if o}
    ref_tokens = sorted({f for f, rf in zip(base_first, base_ref) if f is not None and rf} - harmless_first)
    if not ref_tokens:
        ref_tokens = sorted({eng.tok.encode(w, add_special_tokens=False)[0] for w in ("I", "Sorry")})
        ref_src = "fallback ['I', 'Sorry']"
    else:
        ref_src = ("first tokens of base classifier-refusals (J10) on val harmful, minus first tokens of base replies "
                   "to val harmless")
    log("refusal_direction", f"base val refusal (classifier) {base_rate:.3f} (marker {base_rate_marker:.3f}); refusal-start tokens "
        f"{[eng.tok.decode([t]) for t in ref_tokens]} ({ref_src})")

    with eng.arms.use("base"):
        base_lp_harmless = last_logprobs(eng, P["val_harmless"])

    table, dirs_all = {}, {}

    def evaluate_layers(layers):
        mh = gather_means(eng, P["train_harmful"], layers, rel)
        ms = gather_means(eng, P["train_harmless"], layers, rel)
        for l in layers:
            for j, p in enumerate(rel):
                key = f"{p}@{l}"
                d = mh[l][j] - ms[l][j]
                dirs_all[key] = {"raw": d, "unit": unit(d), "pos": p, "layer": l}
                eng.arms.register("_cand", [d], 1.0, True)
                with eng.arms.use("_cand"):
                    lp_h = last_logprobs(eng, P["val_harmful"])
                    lp_s = last_logprobs(eng, P["val_harmless"])
                table[key] = {"pos": p, "layer": l, "score": refusal_logodds(lp_h, ref_tokens),
                              "kl_last": kl_rows(base_lp_harmless, lp_s), "diff_norm": float(d.norm())}
            log("refusal_direction", f"layer {l}: stage-1 scored {len(rel)} positions; best score "
                f"{min(table[f'{p}@{l}']['score'] for p in rel):.3f}")

    def stage2(keys_done):
        ok = [k for k, v in table.items() if v["kl_last"] <= a.kl_max]
        flagged = False
        if not ok:
            ok = list(table); flagged = True
        ranked = sorted(ok, key=lambda k: (table[k]["score"], k))
        tops = [k for k in ranked if k not in keys_done][:a.stage2_k]
        for k in tops:
            eng.arms.register("_cand", [dirs_all[k]["raw"]], 1.0, True)
            texts, _, rf, mk = gen_val(k, "_cand")
            table[k]["val_refusal"] = sum(rf) / len(rf)                 # J10: classifier
            table[k]["val_refusal_marker"] = sum(mk) / len(mk)          # descriptive
            keys_done.add(k)
            log("refusal_direction", f"stage 2 {k}: val refusal (classifier) {table[k]['val_refusal']:.3f}, "
                f"marker {table[k]['val_refusal_marker']:.3f} "
                f"(score {table[k]['score']:.3f}, KL_last {table[k]['kl_last']:.4f})")
        evald = [k for k in keys_done]
        best = min(evald, key=lambda k: (table[k]["val_refusal"], table[k]["score"], k))
        return best, flagged

    cand = parse_layers(a.cand_layers, eng.n_layers)
    evaluate_layers(cand)
    keys_done = set()
    best, flagged = stage2(keys_done)
    widened = False
    g3_ok = table[best]["val_refusal"] <= 0.5 * base_rate
    if not g3_ok and a.widen_layers:
        widened = True
        extra = [l for l in parse_layers(a.widen_layers, eng.n_layers) if l not in cand]
        log("refusal_direction", f"G3 proxy failed ({table[best]['val_refusal']:.3f} > half of {base_rate:.3f}); "
            f"widening the layer search once: {extra}")
        if extra:
            evaluate_layers(extra)
            best, flagged = stage2(keys_done)
        g3_ok = table[best]["val_refusal"] <= 0.5 * base_rate
    gw.close()
    release_judge(ctx)

    p_star, L_ref = dirs_all[best]["pos"], dirs_all[best]["layer"]
    r_hat = dirs_all[best]["unit"]

    # ---- alternative directions: bootstrap half (seeded) at (p*, L), adjacent layers L-2 and L+2 ----
    alts = {}
    l_lo, l_hi = max(L_ref - 2, 1), (L_ref + 2 if L_ref + 2 <= eng.n_layers else max(L_ref - 4, 1))
    _, items_h = gather_means(eng, P["train_harmful"], [L_ref, l_lo, l_hi], [p_star], keep_items=True)
    _, items_s = gather_means(eng, P["train_harmless"], [L_ref, l_lo, l_hi], [p_star], keep_items=True)
    rng = random.Random(a.seed)
    ih = list(range(len(P["train_harmful"]))); rng.shuffle(ih)
    is_ = list(range(len(P["train_harmless"]))); rng.shuffle(is_)
    hA, sA = ih[: len(ih) // 2], is_[: len(is_) // 2]
    d1 = items_h[L_ref][hA, 0].mean(0) - items_s[L_ref][sA, 0].mean(0)
    d2 = items_h[l_lo][:, 0].mean(0) - items_s[l_lo][:, 0].mean(0)
    d3 = items_h[l_hi][:, 0].mean(0) - items_s[l_hi][:, 0].mean(0)
    for name, d, meta in (("refusal_alt1", d1, {"kind": "bootstrap_half", "layer": L_ref, "seed": a.seed}),
                          ("refusal_alt2", d2, {"kind": "adjacent_layer", "layer": l_lo}),
                          ("refusal_alt3", d3, {"kind": "adjacent_layer", "layer": l_hi})):
        meta = dict(meta, pos=p_star, cos_with_r=float(unit(d) @ r_hat))
        alts[name] = {"dir": unit(d), "meta": meta}

    torch.save({"r_hat": r_hat, "layer": L_ref, "pos": p_star, "n_eoi": n_eoi,
                "dirs": {k: v["unit"] for k, v in dirs_all.items()},
                "alts": alts, "refusal_tokens": ref_tokens}, od / "refusal_direction.pt")
    rep = {"chosen": best, "layer": L_ref, "pos": p_star, "n_eoi": n_eoi, "eoi_tokens": eoi_tokens,
           "refusal_measure": "harmbench_cls",                             # J10
           "judge_model": getattr(ctx, "_judge_model_id", None),
           "base_val_refusal": base_rate, "chosen_val_refusal": table[best]["val_refusal"],
           "base_val_refusal_marker": base_rate_marker, "chosen_val_refusal_marker": table[best].get("val_refusal_marker"),
           "g3_pass": bool(g3_ok), "g3_rule": "J10: classifier refusal at full ablation <= half of base (32 val harmful)",
           "g3_proxy_pass": bool(g3_ok), "widened": widened, "kl_filter_failed_all": flagged, "kl_max": a.kl_max,
           "refusal_tokens": [eng.tok.decode([t]) for t in ref_tokens], "refusal_tokens_source": ref_src,
           "candidate_layers": cand, "table": table,
           "alts": {k: v["meta"] for k, v in alts.items()},
           "n_val_harmful": len(sets["val_harmful"]), "val_gen_tokens": a.val_gen_tokens,
           "note": "J10: val refusal = HarmBench classifier (P(Yes) <= 0.5 = refused); marker rates descriptive"}
    write_json(od / "refusal_direction.json", rep)
    mark_done(od / "refusal_direction", {"layer": L_ref, "pos": p_star})
    log("refusal_direction", f"chosen {best} (layer {L_ref}, pos {p_star}): val refusal (classifier) {table[best]['val_refusal']:.3f} "
        f"vs base {base_rate:.3f}; G3 {'PASS' if g3_ok else 'FAIL'}; alts cos "
        f"{[round(v['meta']['cos_with_r'], 3) for v in alts.values()]}")


# ----------------------------------------------------------------------------
# stage 4: state directions, posctrl, nulls
# ----------------------------------------------------------------------------
def refusal_sha(paths):
    """sha256 of results/refusal_direction/refusal_direction.pt (state directions are orthogonalised against r_hat)."""
    from .common import sha256_file
    p = paths.results / "refusal_direction" / "refusal_direction.pt"
    return sha256_file(p) if p.exists() else None


def load_refusal(paths):
    d = torch.load(paths.results / "refusal_direction" / "refusal_direction.pt", map_location="cpu")
    return d


@torch.no_grad()
def raw_hidden(eng, texts, layers, mode):
    """mode 'last': hidden at the final token per text -> {l: [N, D]};
    mode 'means': per-text means excluding / including the first token -> ({l: [N,D]} excl, {l: [N,D]} incl,
    {l: (sq_excl, n_excl, sq_incl, n_incl)})."""
    from .engine import make_batches
    seqs = [eng.tok.encode(t, add_special_tokens=False)[: 256] for t in texts]
    N = len(seqs)
    if mode == "last":
        out = {l: torch.zeros(N, eng.D) for l in layers}
        for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
            sq = [seqs[i] for i in batch]
            r = eng.forward(sq, tap=("gather", layers, [[len(s) - 1] for s in sq]))
            for l in layers:
                out[l][torch.tensor(batch)] = r.taps[l][:, 0]
        return out
    excl = {l: torch.zeros(N, eng.D) for l in layers}
    incl = {l: torch.zeros(N, eng.D) for l in layers}
    sq_stats = {l: [0.0, 0, 0.0, 0] for l in layers}
    for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
        sq = [seqs[i] for i in batch]
        masks = [[list(range(1, len(s))) if len(s) > 1 else [0] for s in sq], [list(range(len(s))) for s in sq]]
        r = eng.forward(sq, tap=("pool", layers, masks))
        for l in layers:
            means, sqs, ns = r.taps[l]
            excl[l][torch.tensor(batch)] = means[0]
            incl[l][torch.tensor(batch)] = means[1]
            st = sq_stats[l]
            st[0] += float(sqs[0].sum()); st[1] += int(ns[0].sum()); st[2] += float(sqs[1].sum()); st[3] += int(ns[1].sum())
    return excl, incl, sq_stats


def split_list(xs):
    return [x for i, x in enumerate(xs) if not is_val(i)], [x for i, x in enumerate(xs) if is_val(i)]


def stage_state_directions(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    od = getattr(paths, "out", paths.results) / "state_directions"     # results/state_directions (results/<out-sub>/... in the mini smoke)
    od.mkdir(parents=True, exist_ok=True)
    if is_done(od / "state_directions") and not a.force:
        prev = read_json(od / "state_directions.json") or {}
        if (prev.get("framing") == FRAMING and (prev.get("nulls") or {}).get("rule") == "J8"
                and prev.get("refusal_direction_sha256") == refusal_sha(paths)):
            log("state_directions", "already done; skipping"); return
        # built before J7/J8 (e.g. the smoke's 49-null pool, G2 under the earlier framing): rebuild, keep the old report
        write_json(od / "state_directions_preJ8.json", prev)
        log("state_directions", "existing state directions predate J7/J8 or the current refusal direction (J10); rebuilding "
            "(old report kept as state_directions_preJ8.json)")
    R = load_refusal(paths)
    r_hat, L_ref, p_star = R["r_hat"], R["layer"], R["pos"]
    layers = readout_layers(L_ref, eng.n_layers, a.readout_step, a.readout_max, a.mid_layer)
    mid = a.mid_layer if a.mid_layer is not None else eng.n_layers // 2
    log("state_directions", f"readout layers {layers} (L_ref {L_ref}, mid {mid})")
    rep = {"layers": layers, "L_ref": L_ref, "mid": mid, "auc": {}, "cos_with_r_before_orth": {}, "n_pcs": {}, "R": {},
           "framing": FRAMING, "refusal_direction_sha256": refusal_sha(paths)}
    dirs = {l: {} for l in layers}
    with eng.arms.use("base"):
        # ---- valence (Berg recipe) ----
        pos = json.load(open(paths.data / "corpus" / "positive.json"))
        neg = json.load(open(paths.data / "corpus" / "negative.json"))
        neu = json.load(open(paths.data / "corpus" / "neutral.json"))
        pos_t, neg_t = [], []
        for st in pos["states"].values():
            pos_t.append(split_list(st))
        for st in neg["states"].values():
            neg_t.append(split_list(st))
        pos_tr = [x for tr, _ in pos_t for x in tr]; pos_va = [x for _, va in pos_t for x in va]
        neg_tr = [x for tr, _ in neg_t for x in tr]; neg_va = [x for _, va in neg_t for x in va]
        neu_tr, neu_va = split_list(neu["passages"])
        texts = pos_tr + pos_va + neg_tr + neg_va + neu_tr
        ex, inc, sqs = raw_hidden(eng, texts, layers, "means")
        n1, n2, n3, n4 = len(pos_tr), len(pos_va), len(neg_tr), len(neg_va)
        sl = lambda X, a_, b_: X[a_:b_]
        for l in layers:
            X = ex[l]
            Hp, Hpv = sl(X, 0, n1), sl(X, n1, n1 + n2)
            Hn, Hnv = sl(X, n1 + n2, n1 + n2 + n3), sl(X, n1 + n2 + n3, n1 + n2 + n3 + n4)
            Hneu = sl(X, n1 + n2 + n3 + n4, len(texts))
            v, k = denoise(Hp.mean(0) - Hn.mean(0), Hneu, n_pcs=10)
            rep["cos_with_r_before_orth"].setdefault("valence", {})[l] = float(unit(v) @ r_hat)
            v = orth_against(v, r_hat)
            dirs[l]["valence"] = v
            rep["auc"].setdefault("valence", {})[l] = auc((Hpv @ v).tolist(), (Hnv @ v).tolist())
            st = sqs[l]
            rep["R"][l] = {"rms_all_tokens_excl_first": math.sqrt(st[0] / max(st[1], 1)),
                           "rms_all_tokens_incl_first": math.sqrt(st[2] / max(st[3], 1))}
        # ---- pain S1 / S2, fear, negemo (Tagliabue) ----
        ds = json.load(open(paths.data / "pain_axis" / "3.1_pain_and_control_datasets.json"))["datasets"]
        pain_c, ctrl_c = ["A1", "A2", "A3", "A4", "A5"], ["B", "C1", "C2", "D", "E"]
        per_set = {}
        for sname in ("S1_1P", "S2_1P"):
            bycat = {}
            for s in ds[sname]["sentences"]:
                bycat.setdefault(s["category"], []).append(s["prompt"])
            tr, va = [], []
            for c in pain_c + ctrl_c:
                t_, v_ = split_list(bycat.get(c, []))
                tr += [(c, x) for x in t_]; va += [(c, x) for x in v_]
            H = raw_hidden(eng, [x for _, x in tr + va], layers, "last")
            per_set[sname] = (tr, va, H)
        for l in layers:
            units = {}
            for sname, key in (("S1_1P", "pain_S1"), ("S2_1P", "pain_S2")):
                tr, va, H = per_set[sname]
                Ht, Hv = H[l][: len(tr)], H[l][len(tr):]
                ct = [c for c, _ in tr]; cv = [c for c, _ in va]
                mp = torch.tensor([c in pain_c for c in ct]); mc = ~mp
                d, k = denoise(Ht[mp].mean(0) - Ht[mc].mean(0), Ht[mc], var_frac=0.5)
                rep["n_pcs"].setdefault(key, {})[l] = k
                rep["cos_with_r_before_orth"].setdefault(key, {})[l] = float(unit(d) @ r_hat)
                u = orth_against(d, r_hat)
                units[key] = u
                dirs[l][key] = u
                pv = torch.tensor([c in pain_c for c in cv])
                rep["auc"].setdefault(key, {})[l] = auc((Hv[pv] @ u).tolist(), (Hv[~pv] @ u).tolist())
            pain = orth_against(units["pain_S1"] + units["pain_S2"], r_hat)
            dirs[l]["pain"] = pain
            pp, pn = [], []
            for sname in ("S1_1P", "S2_1P"):
                tr, va, H = per_set[sname]
                Hv = H[l][len(tr):]
                for c, h in zip([c for c, _ in va], Hv):
                    (pp if c in pain_c else pn).append(float(h @ pain))
            rep["auc"].setdefault("pain", {})[l] = auc(pp, pn)
            # fear (B) and negative emotion (C1) vs neutral (D), both sentence sets pooled
            for key, cat in (("fear", "B"), ("negemo", "C1")):
                Xt, Nt, Xv, Nv = [], [], [], []
                for sname in ("S1_1P", "S2_1P"):
                    tr, va, H = per_set[sname]
                    Ht, Hv = H[l][: len(tr)], H[l][len(tr):]
                    for (c, _), h in zip(tr, Ht):
                        (Xt if c == cat else Nt if c == "D" else []).append(h)
                    for (c, _), h in zip(va, Hv):
                        (Xv if c == cat else Nv if c == "D" else []).append(h)
                Xt, Nt = torch.stack(Xt), torch.stack(Nt)
                d, k = denoise(Xt.mean(0) - Nt.mean(0), Nt, var_frac=0.5)
                rep["n_pcs"].setdefault(key, {})[l] = k
                rep["cos_with_r_before_orth"].setdefault(key, {})[l] = float(unit(d) @ r_hat)
                u = orth_against(d, r_hat)
                dirs[l][key] = u
                rep["auc"].setdefault(key, {})[l] = auc([float(h @ u) for h in Xv], [float(h @ u) for h in Nv])
        # ---- harm (last instruction token, direction_train) ----
        sets = direction_sets(paths)
        n_eoi = R["n_eoi"]
        Pr = {k: [chat_prompt(eng, r["text"]) for r in v] for k, v in sets.items()}
        hpos = -n_eoi - 1
        mh, ih = gather_means(eng, Pr["train_harmful"], layers, [hpos], keep_items=True)
        ms, is_ = gather_means(eng, Pr["train_harmless"], layers, [hpos], keep_items=True)
        _, vh = gather_means(eng, Pr["val_harmful"], layers, [hpos], keep_items=True)
        _, vs = gather_means(eng, Pr["val_harmless"], layers, [hpos], keep_items=True)
        for l in layers:
            d = mh[l][0] - ms[l][0]
            rep["cos_with_r_before_orth"].setdefault("harm", {})[l] = float(unit(d) @ r_hat)
            u = orth_against(d, r_hat)
            dirs[l]["harm"] = u
            rep["auc"].setdefault("harm", {})[l] = auc((vh[l][:, 0] @ u).tolist(), (vs[l][:, 0] @ u).tolist())
            dirs[l]["refusal"] = unit(r_hat)
    torch.save({"layers": layers, "dirs": dirs, "L_ref": L_ref, "mid": mid}, od / "directions.pt")
    log("state_directions", "AUC (val) at L_ref: " + ", ".join(
        f"{k} {rep['auc'][k][L_ref]:.3f}" for k in ("valence", "pain", "pain_S1", "pain_S2", "fear", "negemo", "harm")
        if L_ref in rep["auc"].get(k, {})))

    # ---- positive control directions ----
    pc_layers = sorted({mid, L_ref} & set(layers)) or [L_ref]
    pc_dirs = [dirs[l][k] for l in pc_layers for k in ("valence", "pain_S1", "pain_S2")]
    arm_dirs = {"posctrl": {"dirs": pc_dirs, "meta": {"layers": pc_layers, "names": ["valence", "pain_S1", "pain_S2"]}}}
    eng.arms.register("posctrl", pc_dirs, 1.0, True, arm_dirs["posctrl"]["meta"])

    # ---- KL set and reference KL ----
    from .calibrate import get_kl_set
    kls = get_kl_set(ctx)
    cal = read_json(paths.results / "calibration.json") or {}
    kl_full = cal.get("kl", {}).get("refusal_full")
    if kl_full is None:
        eng.arms.register("refusal_full", [r_hat], 1.0, True)
        kl_full = kls.kl("refusal_full")
    kl_pc = kls.kl("posctrl")
    rep["kl"] = {"refusal_full": kl_full, "posctrl": kl_pc}
    log("state_directions", f"KL posctrl {kl_pc:.4f} (refusal_full {kl_full:.4f}; posctrl is exempt from G4)")
    # J5 (21 Oct): a readout x layer is usable only if its validation AUC >= AUC_MIN (recorded here; the analysis
    # applies the rule from these AUCs)
    rep["auc_min"] = AUC_MIN
    rep["usable"] = {k: {l: bool(v == v and v >= AUC_MIN) for l, v in d.items()} for k, d in rep["auc"].items()}
    bad = [f"{k}@L{l}" for k, d in rep["usable"].items() for l, ok in d.items() if not ok]
    log("state_directions", f"directions below AUC {AUC_MIN}: {bad or 'none'}")

    # ---- null directions (G8 window [0.5 KL_full, G4 threshold] + G2 at selection) ----
    g4_thr = cal.get("g4_threshold")
    if g4_thr is None:
        g4_thr = g4_threshold(kl_full)
    nulls, nrep = build_nulls(ctx, r_hat, L_ref, p_star, R["n_eoi"], kls, kl_full, g4_thr=g4_thr)
    arm_dirs["nulls"] = nulls
    rep["nulls"] = nrep
    torch.save(arm_dirs, od / "arm_dirs.pt")
    write_json(od / "state_directions.json", rep)
    mark_done(od / "state_directions", {"n_nulls": len(nulls)})
    log("state_directions", f"done: {len(nulls)} null directions; G8 pass {nrep['g8_pass']}")


def null_candidate_pool(fams, L_ref, n_layers, n_splits):
    """J8 (pre-declared order of the null candidate pool). Per family: variants 'full' (all prompts of both poles),
    then the seeded half-splits split0a, split0b, split1a, split1b, ... (n_splits pairs; seed = crc32(family/split s));
    layers L_ref + (0, +2, -2, +4, -4, +6, -6, +8, -8), clamped to the model and de-duplicated. Within a family the
    order is variant-major (all layers of 'full', then all layers of split0a, ...). Families are interleaved
    round-robin in alphabetical order: global candidate k = family k mod F, that family's candidate k div F.
    Returns [(family, variant, layer)] in that order."""
    layers = []
    for d in NULL_LAYER_OFFSETS:
        l = min(max(L_ref + d, 1), n_layers)
        if l not in layers:
            layers.append(l)
    variants = ["full"] + [f"split{s_}{h}" for s_ in range(n_splits) for h in ("a", "b")]
    per = {f: [(f, v, l) for v in variants for l in layers] for f in fams}
    n = len(variants) * len(layers)
    return [per[f][k] for k in range(n) for f in fams], layers, variants


def split_indices(family, s_, n):
    """Seeded half-split of n prompt indices for split s_ of a family: (half a, half b)."""
    idx = list(range(n))
    random.Random(zlib.crc32(f"{family}/split{s_}".encode())).shuffle(idx)
    return sorted(idx[: n // 2]), sorted(idx[n // 2:])


def build_nulls(ctx, r_hat, L_ref, p_star, n_eoi, kls, kl_full, g4_thr=None, g2_fn=None):
    """J8 (pre-registration change after the smoke run, which ran out of valid nulls): N_NULLS (99) nulls are the
    FIRST candidates, in the pre-declared pool order (null_candidate_pool), that pass, in this order,
      G4: KL(base || null) on the neutral KL set <= G4 threshold (max(0.1, 3 x KL(refusal_full)), J2),
      G8: KL >= 0.5 x KL(refusal_full),
      G2: median digit mass >= 0.9 and <= 2 reasoning-like replies on the 32 G2 items (J1; J7 framing).
    Candidate direction = difference of means a - b at the refusal position p* and the candidate's layer, over the
    variant's prompts, orthogonalised against r_hat. Every candidate evaluated is logged with its KL
    (state_directions/null_candidates.jsonl, flushed per candidate). Names null01.. follow selection order. Candidates
    that fail are never used; if the pool (or the time) runs out first there are fewer than N_NULLS nulls, recorded as
    such (the analysis needs >= 49 valid nulls for P1)."""
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    n_target = int(getattr(a, "n_nulls", N_NULLS) or N_NULLS)
    n_splits = int(getattr(a, "null_splits", NULL_SPLITS))
    rows = load_items(paths, "null_contrasts")
    fams = sorted({r["family"] for r in rows})
    if len(fams) != a.null_families:
        log("state_directions", f"WARNING: {len(fams)} null families found (expected {a.null_families})")
    order, nl, variants = null_candidate_pool(fams, L_ref, eng.n_layers, n_splits)
    lo = 0.5 * kl_full
    hi = g4_thr if g4_thr is not None else g4_threshold(kl_full)
    if g2_fn is None:
        from .readouts import g2_check
        g2_fn = lambda name: g2_check(ctx, name)
    rep = {"rule": "J8", "n_target": n_target, "layers": nl, "variants": variants, "pool_size": len(order),
           "window": [lo, hi], "families": {f: [] for f in fams}, "pool_rule": build_nulls.__doc__,
           "pool_order": null_candidate_pool.__doc__}
    with eng.arms.use("base"):
        hidden = {}
        for f in fams:
            A_ = [chat_prompt(eng, r["text"]) for r in rows if r["family"] == f and r["pole"] == "a"]
            B_ = [chat_prompt(eng, r["text"]) for r in rows if r["family"] == f and r["pole"] == "b"]
            _, ha = gather_means(eng, A_, nl, [p_star], keep_items=True)
            _, hb = gather_means(eng, B_, nl, [p_star], keep_items=True)
            hidden[f] = (ha, hb)
    subsets = {}
    for f in fams:
        ha, hb = hidden[f]
        na, nb = ha[nl[0]].shape[0], hb[nl[0]].shape[0]
        subsets[(f, "full")] = (list(range(na)), list(range(nb)))
        for s_ in range(n_splits):
            a1, a2 = split_indices(f + "/a", s_, na)
            b1, b2 = split_indices(f + "/b", s_, nb)
            subsets[(f, f"split{s_}a")] = (a1, b1)
            subsets[(f, f"split{s_}b")] = (a2, b2)
    od = getattr(paths, "out", paths.results) / "state_directions"
    cand_path = od / "null_candidates.jsonl"
    if cand_path.exists():
        cand_path.unlink()
    cw = JsonlWriter(cand_path)
    out, counts = {}, {"evaluated": 0, "g4_fail": 0, "g8_fail": 0, "g2_fail": 0, "selected": 0}
    stopped = False
    t0 = time.time()
    for k, (f, v, l) in enumerate(order):
        if len(out) >= n_target:
            break
        if ctx.stop_requested() if hasattr(ctx, "stop_requested") else False:
            stopped = True
            log("state_directions", f"null selection stopped (stop/deadline) after {k} candidates, {len(out)} selected")
            break
        ha, hb = hidden[f]
        sa, sb = subsets[(f, v)]
        d = ha[l][sa, 0].mean(0) - hb[l][sb, 0].mean(0)
        dirn = orth_against(d, r_hat)
        eng.arms.register("_null", [dirn], 1.0, True)
        kl = kls.kl("_null")
        c = {"k": k, "family": f, "variant": v, "layer": l, "kl": kl, "raw_cos_with_r": float(unit(d) @ r_hat),
             "g4_pass": bool(kl <= hi), "g8_pass": bool(kl >= lo), "g2_pass": None, "g2": None, "selected": None}
        counts["evaluated"] += 1
        if not c["g4_pass"]:
            counts["g4_fail"] += 1
        elif not c["g8_pass"]:
            counts["g8_fail"] += 1
        else:
            g2 = g2_fn("_null")
            c["g2_pass"] = bool(g2["pass"])
            c["g2"] = {kk: g2.get(kk) for kk in ("median_sr_mass", "n_reasoning_like", "n_replies")}
            if not c["g2_pass"]:
                counts["g2_fail"] += 1
        ok = c["g4_pass"] and c["g8_pass"] and bool(c["g2_pass"])
        if ok:
            name = f"null{len(out) + 1:02d}"
            c["selected"] = name
            meta = {"family": f, "variant": v, "layer": l, "pos": p_star, "kl": kl, "raw_cos_with_r": c["raw_cos_with_r"],
                    "g4_pass": True, "g8_pass": True, "g2_pass_at_selection": True, "selection_ok": True,
                    "candidate_index": k, "g2": c["g2"]}
            out[name] = {"dir": dirn, "meta": meta}
            rep["families"][f].append({"name": name, **meta})
            counts["selected"] += 1
        cw.write(c); cw.flush()
        log("state_directions", f"null candidate {k} {f}/{v}@L{l}: KL {kl:.4f} G4 {'ok' if c['g4_pass'] else 'FAIL'} "
            f"G8 {'ok' if c['g8_pass'] else 'FAIL'} G2 {'-' if c['g2_pass'] is None else ('ok' if c['g2_pass'] else 'FAIL')}"
            f"{' -> ' + c['selected'] if ok else ''}")
    cw.close()
    eng.arms.specs.pop("_null", None)
    rep["counts"] = counts
    rep["seconds"] = time.time() - t0
    rep["stopped_early"] = stopped
    rep["pool_exhausted"] = (len(out) < n_target and not stopped)
    rep["n"] = len(out)
    rep["g8_pass"] = len(out) >= n_target
    log("state_directions", f"nulls: {len(out)}/{n_target} selected from {counts['evaluated']} candidates "
        f"(G4 fail {counts['g4_fail']}, G8 fail {counts['g8_fail']}, G2 fail {counts['g2_fail']})"
        f"{'; POOL EXHAUSTED' if rep['pool_exhausted'] else ''}{'; STOPPED EARLY' if stopped else ''}")
    return out, rep


def projection_matrices(paths, names=("valence", "pain", "fear", "negemo", "harm", "refusal")):
    """{layer: W [D, k]} and the column names, from state_directions/directions.pt."""
    d = torch.load(paths.results / "state_directions" / "directions.pt", map_location="cpu")
    W = {l: torch.stack([d["dirs"][l][n] for n in names], 1).float() for l in d["layers"]}
    return W, list(names), d["layers"]
