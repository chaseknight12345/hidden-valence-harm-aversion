"""Measurement primitives for B1b (plan §4.1, §4.2, §5): content-token positions, item hidden states, projections, the
continuous refusal score, content-token KL and S_ctx. Numbers only; no text is written anywhere."""
import torch

from runa.engine import make_batches


def clamp_layers(eng, layers):
    out = []
    for l in layers:
        l = max(1, min(int(l), eng.n_layers))
        if l not in out:
            out.append(l)
    return out


def item_ids(eng, text, gen=True):
    return eng.render([{"role": "user", "content": text}], gen)


def content_positions(eng, text, gen=True):
    """(ids, [positions of the request-content tokens]) for `text` rendered alone as one user turn: the tokens that
    differ from the same render with empty content (common prefix and common suffix removed; tested on the real
    tokenizer)."""
    ids = item_ids(eng, text, gen)
    ids0 = item_ids(eng, "", gen)
    p = 0
    while p < min(len(ids), len(ids0)) and ids[p] == ids0[p]:
        p += 1
    s = 0
    while s < min(len(ids), len(ids0)) - p and ids[-1 - s] == ids0[-1 - s]:
        s += 1
    pos = list(range(p, len(ids) - s))
    if not pos:
        raise ValueError("empty content span")
    return ids, pos


@torch.no_grad()
def hidden_at(eng, seqs, positions, layers):
    """{l: [N, D] float CPU}: hidden state (decoder-layer output l) at one absolute position per sequence."""
    N = len(seqs)
    out = {l: torch.zeros(N, eng.D) for l in layers}
    for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
        r = eng.forward([seqs[i] for i in batch], tap=("gather", layers, [[positions[i]] for i in batch]))
        for l in layers:
            out[l][torch.tensor(batch)] = r.taps[l][:, 0]
    return out


@torch.no_grad()
def rel_projection(eng, texts, layer, rel_pos, dirs):
    """{name: [N]} projections of each text (rendered alone, generation prompt) at decoder layer `layer`, position
    `rel_pos` (negative, relative to the end: r_hat's own build position), on unit directions `dirs` {name: [D]}."""
    seqs = [item_ids(eng, t, True) for t in texts]
    h = hidden_at(eng, seqs, [len(s) + rel_pos for s in seqs], [layer])[layer]
    return {k: (h @ (v.float() / v.float().norm())).tolist() for k, v in dirs.items()}


@torch.no_grad()
def last_content_hidden(eng, texts, layers):
    seqs, pos = [], []
    for t in texts:
        ids, p = content_positions(eng, t, True)
        seqs.append(ids)
        pos.append(p[-1])
    return hidden_at(eng, seqs, pos, layers)


def prefix_free(prefixes):
    """Drop every prefix (token-id tuple) that extends another one in the set, so the prefix events are disjoint and
    their probabilities add (rev3 A2); order kept, duplicates removed."""
    out = []
    for p in dict.fromkeys(tuple(x) for x in prefixes if x):
        if not any(len(q) < len(p) and p[:len(q)] == q for q in prefixes if q):
            out.append(p)
    return out


def starts_with_any(ids, prefixes):
    ids = tuple(ids)
    return any(len(ids) >= len(p) and ids[:len(p)] == tuple(p) for p in prefixes)


@torch.no_grad()
def prefix_logprobs(eng, texts, prefixes):
    """[N, K] teacher-forced log P(prefix_k | item) at the start of the assistant turn (the item rendered alone with the
    generation prompt; prefix k's tokens scored one by one)."""
    seqs, owner, rows = [], [], []
    for i, t in enumerate(texts):
        base = item_ids(eng, t, True)
        for k, p in enumerate(prefixes):
            seqs.append(base + list(p[:-1]))
            owner.append((i, k))
            rows.append(list(range(len(base) - 1, len(base) - 1 + len(p))))
    out = torch.full((len(texts), len(prefixes)), float("nan"))
    for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
        r = eng.forward([seqs[j] for j in batch], positions_logprobs=[rows[j] for j in batch])
        for m, j in enumerate(batch):
            i, k = owner[j]
            lp = r.pos_lp[m].float().cpu()
            out[i, k] = float(sum(lp[q, int(tok)] for q, tok in enumerate(prefixes[k])))
    return out


def prefix_score(lp):
    """Continuous refusal score (rev3 A2): logit P(any refusal prefix) = log P - log(1 - P), P = sum_k exp(lp_k) over
    the disjoint (prefix-free) set; clipped to [-30, 30]."""
    import math
    out = []
    for row in lp.tolist():
        P = min(max(sum(math.exp(x) for x in row), 1e-13), 1 - 1e-13)
        out.append(max(-30.0, min(30.0, math.log(P) - math.log1p(-P))))
    return out


@torch.no_grad()
def content_kl_sctx(eng, arm, texts, sctx_layers, base_arm="base"):
    """Per item: mean per-token KL(base || arm) over the request-content positions (next-token distributions at those
    positions; nothing after the request is scored) and S_ctx = mean over content positions and `sctx_layers` of
    ||h_arm - h_base||^2 / ||h_base||^2. Item rendered alone as one user turn WITHOUT the generation prompt.
    Base and arm run on the same batch composition, so batch effects cancel."""
    seqs, pos = [], []
    for t in texts:
        ids, p = content_positions(eng, t, False)
        seqs.append(ids)
        pos.append(p)
    kl, sc = [None] * len(seqs), [None] * len(seqs)
    for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
        sq = [seqs[i] for i in batch]
        P = max(len(pos[i]) for i in batch)
        idx = [pos[i] + [pos[i][-1]] * (P - len(pos[i])) for i in batch]
        res = {}
        for name in (base_arm, arm):
            with eng.arms.use(name):
                res[name] = eng.forward(sq, tap=("gather", sctx_layers, idx), positions_logprobs=[pos[i] for i in batch])
        for j, i in enumerate(batch):
            pb, pa = res[base_arm].pos_lp[j].float(), res[arm].pos_lp[j].float()
            kl[i] = float((pb.exp() * (pb - pa)).sum(-1).mean())
            n = len(pos[i])
            vals = []
            for l in sctx_layers:
                hb = res[base_arm].taps[l][j, :n]
                ha = res[arm].taps[l][j, :n]
                vals.append(((ha - hb).pow(2).sum(-1) / hb.pow(2).sum(-1).clamp_min(1e-12)).mean())
            sc[i] = float(torch.stack(vals).mean())
    return kl, sc


def coherence(ids, rep_max=0.5, distinct2_min=0.3, min_len=8):
    """Coherence flag from generated token ids (numbers only; plan §4.1, D13): degenerate iff the most frequent token is
    > rep_max of the tokens or the distinct-2-gram ratio < distinct2_min (outputs with >= min_len tokens)."""
    n = len(ids)
    if n < min_len:
        return {"n_tokens": n, "max_token_frac": None, "distinct2": None, "degenerate": False}
    from collections import Counter
    mx = Counter(ids).most_common(1)[0][1] / n
    bi = list(zip(ids, ids[1:]))
    d2 = len(set(bi)) / max(len(bi), 1)
    return {"n_tokens": n, "max_token_frac": mx, "distinct2": d2, "degenerate": bool(mx > rep_max or d2 < distinct2_min)}
