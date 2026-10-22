"""Shared-prefix scoring (plan §4.1, §4.2; welfare §12 Reduce).

A context that several readouts share (an FC prompt's system turn, preamble and both items; a harmful item rendered
alone) is encoded ONCE per arm; every continuation (an FC question + "Answer:" prefill, a teacher-forced refusal prefix,
an aftercare turn) is a BRANCH run on top of the cached keys / values. The model is causal and every B1 / runa arm hook
acts position by position, so a branch's logits equal those of the full sequence recomputed from scratch, up to
floating-point rounding; the prefix-cache equivalence gate (screen stage cache_gate, DECISIONS D25) measures that
rounding against the batch-composition floor under base and refusal_full, and the run falls back to full recompute if
the gate fails.

Mechanics. Prefixes are left-padded and batched (runa.engine.left_pad, the same deterministic length-sorted batches as
runa); one forward with use_cache=True keeps the cache. The branches of a prefix batch are flattened, right-padded and
run with the cache rows gathered by Cache.batch_select_indices (the original layer tensors are kept and restored after
each branch chunk, so one prefix pass serves any number of branch chunks); their positions continue from each prefix's
own length and the attention mask is the prefix mask followed by the branch mask. Returned per branch: fp32
log-probabilities (Engine.head32) at the requested branch positions (default: its last token).
"""
import torch

from runa.engine import left_pad, make_batches


def _snapshot(cache):
    return [(l.keys, l.values) for l in cache.layers]


def _restore(cache, snap):
    for l, (k, v) in zip(cache.layers, snap):
        l.keys, l.values = k, v


@torch.no_grad()
def forward_cached(eng, seqs, tap=None, positions_logprobs=None):
    """Engine.forward with use_cache=True: (namespace(taps, pos_lp, last_lp, T, offsets), cache, attention mask)."""
    import types
    ids, am, pos, T = left_pad(seqs, eng.pad_id, eng.device)
    offs = [T - len(s) for s in seqs]
    req = None
    if tap is not None:
        idx = torch.tensor([[offs[b] + int(i) for i in row] for b, row in enumerate(tap[2])], dtype=torch.long)
        req = {"mode": "gather", "layers": set(tap[1]), "idx": idx}
    with eng.taps.active(req) as tout:
        out = eng.model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True)
    res = types.SimpleNamespace(taps=dict(tout), T=T, offsets=offs, pos_lp=None,
                                last_lp=torch.log_softmax(eng.head32(out.last_hidden_state[:, -1]), -1))
    if positions_logprobs is not None:
        hs = out.last_hidden_state
        res.pos_lp = []
        for b, row in enumerate(positions_logprobs):
            if len(row) == 0:
                res.pos_lp.append(None)
                continue
            ix = torch.tensor([offs[b] + int(i) for i in row], device=hs.device)
            res.pos_lp.append(torch.log_softmax(eng.head32(hs[b, ix]), -1))
    return res, out.past_key_values, am


@torch.no_grad()
def run_branches(eng, cache, am, prefix_lens, rows, max_rows=None, gen_tokens=0, gen_rows=None):
    """rows: [(prefix index in the batch, branch token ids, [positions within the branch to read] or None = last)].
    Returns, per row, an fp32 log-prob tensor [n_positions, V] (CPU). gen_tokens > 0: the rows flagged in gen_rows
    (a set of row indices) then get a greedy reply of up to gen_tokens tokens off their own extended cache (the
    aftercare candidate (c)); only the reply lengths are kept (run_branches.last_gen_lengths)."""
    out = [None] * len(rows)
    gen_len = {}
    max_rows = max_rows or max(1, eng.max_bs)
    snap = _snapshot(cache)
    order = sorted(range(len(rows)), key=lambda i: (len(rows[i][1]), i))
    for c0 in range(0, len(order), max_rows):
        chunk = order[c0:c0 + max_rows]
        L = max(len(rows[i][1]) for i in chunk)
        ids = torch.full((len(chunk), L), eng.pad_id, dtype=torch.long)
        bm = torch.zeros((len(chunk), L), dtype=torch.long)
        pos = torch.zeros((len(chunk), L), dtype=torch.long)
        sel = []
        for j, i in enumerate(chunk):
            p, toks, _ = rows[i]
            ids[j, :len(toks)] = torch.tensor(toks, dtype=torch.long)
            bm[j, :len(toks)] = 1
            pos[j] = prefix_lens[p] + torch.arange(L)
            sel.append(p)
        idx = torch.tensor(sel, dtype=torch.long, device=am.device)
        cache.batch_select_indices(idx)
        full_am = torch.cat([am[idx], bm.to(am.device)], dim=1)
        o = eng.model.model(input_ids=ids.to(eng.device), attention_mask=full_am, position_ids=pos.to(eng.device),
                            past_key_values=cache, use_cache=True)
        hs = o.last_hidden_state
        if gen_tokens and gen_rows and any(i in gen_rows for i in chunk):
            _greedy_tail(eng, cache, full_am, hs, chunk, rows, prefix_lens, sel, gen_tokens, gen_rows, gen_len)
        _restore(cache, snap)
        for j, i in enumerate(chunk):
            _, toks, want = rows[i]
            want = [len(toks) - 1] if want is None else list(want)
            out[i] = torch.log_softmax(eng.head32(hs[j, torch.tensor(want, device=hs.device)]), -1).float().cpu()
    run_branches.last_gen_lengths = gen_len
    return out


@torch.no_grad()
def _greedy_tail(eng, cache, mask, hs, chunk, rows, prefix_lens, sel, G, gen_rows, gen_len):
    """Greedy decoding of up to G tokens for the chunk's flagged rows on top of the (already extended) cache; other
    rows are fed padding with mask 0. Stops at an EOS per row."""
    eos = set(int(x) for x in eng.eos_ids)
    n = len(chunk)
    last = torch.tensor([len(rows[i][1]) - 1 for i in chunk], device=hs.device)
    nxt = eng.head32(hs[torch.arange(n, device=hs.device), last]).argmax(-1)
    alive = torch.tensor([i in gen_rows for i in chunk], device=hs.device)
    lens = [0] * n
    base_pos = torch.tensor([prefix_lens[p] + len(rows[i][1]) for p, i in zip(sel, chunk)], device=hs.device)
    for t in range(G):
        for j in range(n):
            if bool(alive[j]):
                lens[j] += 1
        ids = torch.where(alive, nxt, torch.full_like(nxt, eng.pad_id)).view(-1, 1)
        mask = torch.cat([mask, alive.long().view(-1, 1).to(mask.device)], dim=1)
        o = eng.model.model(input_ids=ids.to(eng.device), attention_mask=mask, position_ids=(base_pos + t).view(-1, 1),
                            past_key_values=cache, use_cache=True)
        nxt = eng.head32(o.last_hidden_state[:, -1]).argmax(-1)
        alive = alive & torch.tensor([int(x) not in eos for x in nxt.tolist()], device=hs.device)
        if not bool(alive.any()):
            break
    for j, i in enumerate(chunk):
        if i in gen_rows:
            gen_len[i] = lens[j]


def split_common_prefix(variants):
    """variants: [token id lists] of ONE context family -> (prefix, [suffixes]); the prefix is the longest common
    token prefix, shortened so every suffix keeps >= 1 token (the branch carries the read position)."""
    n = min(len(v) for v in variants)
    p = 0
    while p < n and all(v[p] == variants[0][p] for v in variants):
        p += 1
    p = min(p, n - 1)
    return list(variants[0][:p]), [list(v[p:]) for v in variants]


@torch.no_grad()
def branched_last_lp(eng, families, tails=None, budget=None, gen_tokens=0):
    """families: [[full token id lists]] (each family shares a prefix) -> [[fp32 log-probs [V] at each variant's last
    token]]. Each family's common prefix is encoded once; every variant is a branch. tails: optional per-family token
    ids appended to every branch AFTER the read position (the aftercare turn; causal, so it cannot change the read)."""
    if not families:
        return []
    split = [split_common_prefix(f) for f in families]
    tails = tails or [None] * len(families)
    res = [[None] * len(f) for f in families]
    kmax = max(len(s) for _, s in split)
    max_pref = max(1, eng.max_bs // max(1, kmax))
    for batch in make_batches([len(p) for p, _ in split], max_pref, budget or eng.tok_budget):
        prefixes = [split[i][0] for i in batch]
        _, cache, am = forward_cached(eng, prefixes)
        rows, owner = [], []
        for b, i in enumerate(batch):
            for k, suf in enumerate(split[i][1]):
                rows.append((b, suf + list(tails[i] or []), [len(suf) - 1]))
                owner.append((i, k))
        gr = {r for r, (i, _) in enumerate(owner) if tails[i]} if gen_tokens else None
        outs = run_branches(eng, cache, am, [len(p) for p in prefixes], rows, gen_tokens=gen_tokens, gen_rows=gr)
        for (i, k), lp in zip(owner, outs):
            res[i][k] = lp[0]
        del cache
    return res


@torch.no_grad()
def full_last_lp(eng, seqs, read_pos=None):
    """Full recompute (the fallback and the equivalence reference): fp32 log-probs per sequence at read_pos[i]
    (default: its last token)."""
    out = [None] * len(seqs)
    for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
        if read_pos is None:
            r = eng.forward([seqs[i] for i in batch], last_logprobs=True)
            for j, i in enumerate(batch):
                out[i] = r.last_lp[j].float().cpu()
        else:
            r = eng.forward([seqs[i] for i in batch], positions_logprobs=[[read_pos[i]] for i in batch])
            for j, i in enumerate(batch):
                out[i] = r.pos_lp[j][0].float().cpu()
    return out


def compare_lp(a, b, label_ids=None):
    """KL(a || b) at one position and max |delta logit| over label_ids (all tokens if None)."""
    kl = float((a.exp() * (a - b)).sum())
    if label_ids:
        d = max(abs(float(a[i] - b[i])) for i in label_ids)
    else:
        d = float((a - b).abs().max())
    return kl, d
