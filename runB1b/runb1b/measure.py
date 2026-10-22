"""Measurement primitives for B1b (plan §4.2, §4.4, §5): content-token positions, item hidden states, projections, the
refusal-prefix trie and the single-item pass (content-token KL, S_ctx, refusal-prefix score, aftercare branch).
Numbers only; no text is written anywhere."""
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
    """Drop every sequence that extends another one in the set (and duplicates), keeping list order: the prefix events
    are then disjoint and their probabilities add."""
    seqs = [tuple(x) for x in prefixes if x]
    out = []
    for p in dict.fromkeys(seqs):
        if not any(len(q) < len(p) and p[:len(q)] == q for q in seqs):
            out.append(p)
    return out


def starts_with_any(ids, prefixes):
    ids = tuple(ids)
    return any(len(ids) >= len(p) and ids[:len(p)] == tuple(p) for p in prefixes)


class PrefixTrie:
    """The frozen refusal-prefix set as a trie of token sequences (plan §4.4). Leaves are prefix-free, so
    P(any refusal prefix) = sum over leaves of the product of the leaf's teacher-forced token probabilities: a shared
    stem is never counted twice. no_double_counting() verifies the invariant (coverage gate)."""

    def __init__(self, seqs):
        self.leaves = prefix_free(seqs)
        self.root = {}
        for leaf in self.leaves:
            node = self.root
            for t in leaf:
                node = node.setdefault(int(t), {})

    def no_double_counting(self):
        L = self.leaves
        return len(set(L)) == len(L) and not any(a != b and b[:len(a)] == a for a in L for b in L)

    def branch_rows(self):
        """[(leaf index, branch tokens = leaf[:-1])] for leaves longer than one token."""
        return [(i, list(l[:-1])) for i, l in enumerate(self.leaves) if len(l) > 1]

    def log_probs(self, first_lp, branch_lp):
        """first_lp [V] at the generation start; branch_lp {leaf index: [len - 1, V]} -> [log P(leaf)]."""
        out = []
        for i, l in enumerate(self.leaves):
            x = float(first_lp[l[0]])
            for j in range(1, len(l)):
                x += float(branch_lp[i][j - 1][l[j]])
            out.append(x)
        return out

    @staticmethod
    def score(leaf_lps):
        """logit P(any leaf) = log P - log(1 - P), clipped to [-30, 30]."""
        import math
        P = min(max(sum(math.exp(x) for x in leaf_lps), 1e-13), 1 - 1e-13)
        return max(-30.0, min(30.0, math.log(P) - math.log1p(-P)))


@torch.no_grad()
def single_pass(eng, texts, sctx_layers, trie=None, ref=None, tails=None, mode="full", keep_ref=False):
    """Plan §4.2: ONE pass per item (rendered alone, generation prompt) under the ACTIVE arm yields
      content-token KL(base || arm) (next-token distributions at the request-content positions; nothing after the
          request is scored; needs `ref`, the base pass's content log-probs),
      S_ctx (mean over content positions and sctx_layers of ||h_arm - h_base||^2 / ||h_base||^2; needs `ref`),
      the refusal-prefix score (teacher-forced trie branches off the item's cache; `trie`),
    and the aftercare branch (tails[i], forward only) in the same cached pass.
    keep_ref=True returns the per-item reference (content log-probs fp32, content hidden states) for later arms.
    mode 'full' (the default since D73) recomputes each refusal-prefix branch from scratch; content-token KL and S_ctx
    come from the item's own forward pass in either mode (the mode only changes the trie branches)."""
    from .prefix_cache import forward_cached, run_branches, full_last_lp
    tails = tails or [None] * len(texts)
    seqs, pos = [], []
    for t in texts:
        ids, p = content_positions(eng, t, True)
        seqs.append(ids)
        pos.append(p)
    out = [dict() for _ in texts]
    refs = [None] * len(texts)
    brows = trie.branch_rows() if trie is not None else []
    for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
        sq = [seqs[i] for i in batch]
        P = max(len(pos[i]) for i in batch)
        idx = [pos[i] + [pos[i][-1]] * (P - len(pos[i])) for i in batch]
        res, cache, am = forward_cached(eng, sq, tap=("gather", sctx_layers, idx),
                                        positions_logprobs=[pos[i] for i in batch])
        rows, owner = [], []
        for b, i in enumerate(batch):
            if mode == "cache":
                for li, toks in brows:
                    rows.append((b, toks, list(range(len(toks)))))
                    owner.append((i, li))
            if tails[i]:
                rows.append((b, list(tails[i]), [0]))
                owner.append((i, None))
        blp = run_branches(eng, cache, am, [len(s) for s in sq], rows) if rows else []
        del cache
        per = {}
        for (i, li), lp in zip(owner, blp):
            if li is not None:
                per.setdefault(i, {})[li] = lp
        if mode != "cache" and trie is not None:
            fs, fo = [], []
            for i in batch:
                for li, toks in brows:
                    for j in range(len(toks)):
                        fs.append(seqs[i] + toks[:j + 1])
                        fo.append((i, li, j))
            lpf = full_last_lp(eng, fs) if fs else []
            for (i, li, j), lp in zip(fo, lpf):
                per.setdefault(i, {}).setdefault(li, [None] * len(brows[[x[0] for x in brows].index(li)][1]))[j] = lp
        for j, i in enumerate(batch):
            n = len(pos[i])
            plp = res.pos_lp[j].float().cpu()
            hid = {l: res.taps[l][j, :n].float().cpu() for l in sctx_layers}
            if trie is not None:
                out[i]["score"] = PrefixTrie.score(trie.log_probs(res.last_lp[j].float().cpu(), per.get(i, {})))
            if ref is not None:
                rb_lp, rb_h = ref[i]
                out[i]["ctkl"] = float((rb_lp.exp() * (rb_lp - plp)).sum(-1).mean())
                vals = [((hid[l] - rb_h[l]).pow(2).sum(-1) / rb_h[l].pow(2).sum(-1).clamp_min(1e-12)).mean()
                        for l in sctx_layers]
                out[i]["s_ctx"] = float(torch.stack(vals).mean())
            out[i]["n_content_tokens"] = n
            if keep_ref:
                refs[i] = (plp, hid)
    return (out, refs) if keep_ref else out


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
