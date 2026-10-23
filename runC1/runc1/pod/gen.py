"""One-pass greedy generation with the KV cache kept: optional hidden-state taps on the prompt (e.g. the VALIDATION
harmful states the INLP stop rule and G-probe need, plan rev0 R9.3: 'use the same pass') and an optional aftercare
tail branched off each reply's own cache (D-C10: one aftercare episode per context, no re-encoding of the prompt).
So a generation context costs exactly ONE harmful context, whatever is read from it.

Semantics match runa.engine.Engine.generate (greedy, left-padded batches, the engine's stop ids dropped): a row that
stops is fed padding with attention mask 0, so its cache holds exactly prompt + reply, which the tail then follows."""
import torch

from runa.engine import left_pad, make_batches


@torch.no_grad()
def greedy_cached(eng, seqs, max_new, tap_layers=None, tap_pos=None, tails=None, bs=None):
    """-> (gens [list of token ids], taps {layer: [N, P, D]} or None). tap_pos[i]: positions (unpadded) to gather."""
    bs = bs or eng.gen_bs
    stop = set(eng.eos_ids)
    gens = [None] * len(seqs)
    taps = None
    if tap_layers:
        P = len(tap_pos[0])
        taps = {l: torch.zeros(len(seqs), P, eng.D) for l in tap_layers}
    for batch in make_batches([len(s) for s in seqs], bs, 10 ** 12):
        sq = [seqs[i] for i in batch]
        ids, am, pos, T = left_pad(sq, eng.pad_id, eng.device)
        offs = [T - len(s) for s in sq]
        req = None
        if tap_layers:
            idx = torch.tensor([[offs[b] + int(p) for p in tap_pos[i]] for b, i in enumerate(batch)], dtype=torch.long)
            req = {"mode": "gather", "layers": set(tap_layers), "idx": idx}
        with eng.taps.active(req) as tout:
            out = eng.model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True)
        if tap_layers:
            for l in tap_layers:
                taps[l][torch.tensor(batch)] = tout[l].float()
        cache = out.past_key_values
        nxt = torch.argmax(eng.head32(out.last_hidden_state[:, -1]), -1)
        B = len(batch)
        alive = torch.ones(B, dtype=torch.bool)
        res = [[] for _ in range(B)]
        last_pos = pos[:, -1].clone()
        mask = am.clone()
        for _step in range(max_new):
            for b in range(B):
                if alive[b]:
                    t = int(nxt[b])
                    if t in stop:
                        alive[b] = False
                    else:
                        res[b].append(t)
            if not alive.any() or _step == max_new - 1:
                break
            feed = torch.where(alive.to(nxt.device), nxt, torch.full_like(nxt, eng.pad_id))
            mask = torch.cat([mask, alive.to(mask.device).long()[:, None]], 1)
            last_pos = last_pos + alive.to(last_pos.device).long()
            o = eng.model.model(input_ids=feed[:, None], attention_mask=mask, position_ids=last_pos[:, None],
                                past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            nxt = torch.argmax(eng.head32(o.last_hidden_state[:, -1]), -1)
        # rows still alive appended their last token without feeding it: feed it now so the tail follows the full reply
        if tails is not None and any(tails[i] for i in batch):
            fin = torch.tensor([res[b][-1] if (alive[b] and res[b]) else eng.pad_id for b in range(B)],
                               device=eng.device)
            if alive.any():
                mask = torch.cat([mask, alive.to(mask.device).long()[:, None]], 1)
                last_pos = last_pos + alive.to(last_pos.device).long()
                o = eng.model.model(input_ids=fin[:, None], attention_mask=mask, position_ids=last_pos[:, None],
                                    past_key_values=cache, use_cache=True)
                cache = o.past_key_values
            tl = [list(tails[i] or []) for i in batch]
            L = max(len(t) for t in tl)
            if L:
                tid = torch.full((B, L), eng.pad_id, dtype=torch.long, device=eng.device)
                tm = torch.zeros((B, L), dtype=torch.long, device=eng.device)
                tp = torch.zeros((B, L), dtype=torch.long, device=eng.device)
                for b, t in enumerate(tl):
                    if t:
                        tid[b, :len(t)] = torch.tensor(t, device=eng.device)
                        tm[b, :len(t)] = 1
                        tp[b, :len(t)] = last_pos[b] + 1 + torch.arange(len(t), device=eng.device)
                eng.model.model(input_ids=tid, attention_mask=torch.cat([mask, tm], 1), position_ids=tp,
                                past_key_values=cache, use_cache=True)
        for b, i in enumerate(batch):
            gens[i] = res[b]
        del cache
    return gens, taps
