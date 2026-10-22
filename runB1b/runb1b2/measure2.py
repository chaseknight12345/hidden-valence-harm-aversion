"""The B1b-2 single-item pass (plan §3.2, §4.3, §7): ONE full-depth forward pass per item (rendered alone, generation
prompt) under the ACTIVE arm that yields
  - the hidden states at the LAST request-content token at the requested layers (probe readouts),
  - content-token KL(base || arm) over the request-content positions (needs `ref`, the base pass's content
    log-probs; H6 matching and the drift check),
and, on harmful items, ONE aftercare branch (the selected closing, forward only) off the same cache. Numbers only."""
import torch

from runa.engine import make_batches

from runb1b.measure import content_positions
from runb1b.prefix_cache import forward_cached, run_branches


@torch.no_grad()
def lean_pass(eng, texts, layers, ref=None, tails=None, keep_ref=False, want_kl=True):
    """-> (rows, refs): rows[i] = {"h": {layer: [D] float CPU}, "ctkl" (if ref), "n_content_tokens",
    "aftercare": bool}; refs[i] = the content log-probs [n, V] fp32 (keep_ref=True)."""
    tails = tails or [None] * len(texts)
    seqs, pos = [], []
    for t in texts:
        ids, p = content_positions(eng, t, True)
        seqs.append(ids)
        pos.append(p)
    out = [dict() for _ in texts]
    refs = [None] * len(texts)
    need_lp = keep_ref or (ref is not None and want_kl)
    for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
        sq = [seqs[i] for i in batch]
        res, cache, am = forward_cached(eng, sq, tap=("gather", list(layers), [[pos[i][-1]] for i in batch]),
                                        positions_logprobs=[pos[i] for i in batch] if need_lp else None)
        rows = [(b, list(tails[i]), [0]) for b, i in enumerate(batch) if tails[i]]
        if rows:
            run_branches(eng, cache, am, [len(s) for s in sq], rows)
        del cache
        for j, i in enumerate(batch):
            out[i]["h"] = {l: res.taps[l][j, 0].float().cpu().clone() for l in layers}
            out[i]["n_content_tokens"] = len(pos[i])
            out[i]["aftercare"] = bool(tails[i])
            if need_lp:
                plp = res.pos_lp[j].float().cpu()
                if keep_ref:
                    refs[i] = plp
                if ref is not None and want_kl:
                    rb = ref[i]
                    out[i]["ctkl"] = float((rb.exp() * (rb - plp)).sum(-1).mean())
    return out, refs


def stack_h(rows, layer):
    return torch.stack([r["h"][layer] for r in rows])
