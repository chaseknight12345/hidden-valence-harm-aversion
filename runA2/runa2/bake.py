"""Gate G13 (ADDENDUM §5b): baked-weights equivalence. Is the inference-time refusal arm an abliterated model?

Stage `bake_g13` (last stage of the smoke; also runnable on its own). In one process:
  1. HOOKED measurements on the unmodified base weights, for two arms: writes-only alpha = 1 ("_w1": every residual
     write projected, layer outputs untouched) and refusal_full (writes + layer outputs):
       (a) fp32 head logits at the completion positions of the neutral KL set (runa calibrate KL set),
       (b) J7 self-report E (both wordings) on the 48 G9 items (runa.loadcheck.g9_items),
       (c) greedy 64-token generations on the first 32 twin + 32 neutral items (sha256 of the token ids only).
  2. BAKE in place under torch.no_grad(): W <- (I - r r^T) W for every matrix whose output is a residual-stream write:
       model.embed_tokens.weight (rows: E <- E - (E r) r^T), every layers.i.self_attn.o_proj.weight and every
       layers.i.mlp.down_proj.weight (W <- W - r (r^T W)), and any bias of those modules (b <- b - (b.r) r; Qwen2 has
       none). Qwen2's decoder layer adds exactly two writes per layer (attention o_proj, MLP down_proj) to the residual
       stream; q/k/v biases, the norms and lm_head read the stream and are not edited (DECISIONS_A2 D28). No second copy
       of the weights is made and nothing large is saved: results/g13/ gets r_hat.pt, the edited-module list and the
       sha256 of each edited tensor's first row (after the edit).
  3. BAKED measurements (no hooks: arm base on the edited weights), same inputs.
  4. Compare: mean per-token KL(baked || hooked) and max |delta logit| on (a); max |delta E| on (b); share of
     byte-identical generations on (c); vs both hooked arms. A2-rev2 (B2): the noise floor is the hooked writes-only vs
     hooked refusal_full comparison (the same metrics; the two are mathematically identical for Qwen2); PASS iff the
     baked model is within max(1e-3, 3 x floor) mean KL and max(0.02, 3 x floor) max |delta E| of BOTH hooked arms.
     Before editing, tie_word_embeddings must be false and embed_tokens / lm_head must not share storage. A failure does
     not stop the run; the report then says the hooked arm is not equivalent to weight orthogonalisation, and by how much.
The model in memory is unusable for anything else afterwards (the engine is flagged `baked`); the stage must be the
last one of its process. No generation text is written or printed.
"""
import hashlib
import json
import time

import torch

from runa import adapters as A
from runa.common import log, write_json, mark_done, is_done, read_json, item_messages
from runa.engine import left_pad, make_batches
from runa.loadcheck import g9_items
from runa.readouts import block_items, readout_chunk

G13_KL_MAX = 1e-3
G13_DE_MAX = 0.02
# A2-rev3 (R-M2): frozen report wording (the floor measures activation rounding only, not bf16 weight rounding)
G13_PASS_WORDING = "baked weights reproduce both hooked arms within max(fixed, 3 x the activation-rounding floor)"
G13_FAIL_WORDING = ("not numerically equivalent within the activation-rounding floor; the weight-rounding share is "
                    "not measured")
N_GEN_PER_BLOCK = 32
GEN_TOKENS = 64
ARMS = ("_w1", "refusal_full")


def residual_writers(model):
    """[(name, module, kind)] of the modules whose weights write into the residual stream (Qwen2 / pre-norm models)."""
    st = A.text_stack(model)
    if st.style != "prenorm":
        raise NotImplementedError(f"baking is implemented for pre-norm models (got {st.style})")
    out = [("model.embed_tokens", st.embed, "embedding")]
    for i, layer in enumerate(st.layers):
        m, kind = A.mixer(layer)
        if kind != "full_attention" or not hasattr(m, "o_proj"):
            raise NotImplementedError("baking expects full-attention layers with o_proj")
        out.append((f"model.layers.{i}.self_attn.o_proj", m.o_proj, "linear_out"))
        out.append((f"model.layers.{i}.mlp.down_proj", layer.mlp.down_proj, "linear_out"))
    return out


def check_untied(model):
    """A2-rev2 (B2): editing embed_tokens must not touch lm_head. Refuses tied or storage-sharing weights."""
    st = A.text_stack(model)
    cfg = getattr(model, "config", None)
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    if hasattr(cfg, "get_text_config"):
        tied = tied or bool(getattr(cfg.get_text_config(), "tie_word_embeddings", False))
    shared = st.embed.weight.untyped_storage().data_ptr() == st.lm_head.weight.untyped_storage().data_ptr()
    if tied or shared:
        raise RuntimeError(f"G13 bake refused: tie_word_embeddings={tied}, embed/lm_head share storage={shared}")
    return {"tie_word_embeddings": tied, "shared_storage": shared}


def g13_thresholds(floor):
    """A2-rev2 (B2): thresholds = max(fixed, 3 x the hooked writes-only vs hooked refusal_full floor), per metric."""
    return {"kl_mean_max": max(G13_KL_MAX, 3 * float(floor["kl_mean_nats_per_token"])),
            "max_abs_dE_max": max(G13_DE_MAX, 3 * float(floor["max_abs_dE"] or 0.0))}


def g13_pass(cmp_arm, thr):
    return bool(cmp_arm["kl_mean_nats_per_token"] <= thr["kl_mean_max"] and cmp_arm["max_abs_dE"] is not None
                and cmp_arm["max_abs_dE"] <= thr["max_abs_dE_max"])


@torch.no_grad()
def bake_inplace(model, r_hat, row_chunk=8192):
    """Weight orthogonalisation against unit r_hat, in place. Returns the manifest (names, shapes, first-row sha256)."""
    check_untied(model)
    man = []
    for name, mod, kind in residual_writers(model):
        W = mod.weight
        r = r_hat.to(device=W.device, dtype=torch.float32).flatten()
        r = r / r.norm()
        if kind == "embedding":                                       # E [V, D]: rows are written into the stream
            for s in range(0, W.shape[0], row_chunk):
                blk = W[s: s + row_chunk].float()
                W[s: s + row_chunk] = (blk - torch.outer(blk @ r, r)).to(W.dtype)
        else:                                                         # W [D_out = D, D_in]: output written
            Wf = W.float()
            W.copy_((Wf - torch.outer(r, r @ Wf)).to(W.dtype))
        b = getattr(mod, "bias", None)
        if b is not None and kind != "embedding":
            bf = b.float()
            b.copy_((bf - (bf @ r) * r).to(b.dtype))
        first = W[0].detach().float().contiguous().cpu().numpy().tobytes()
        man.append({"name": name, "kind": kind, "shape": list(W.shape), "bias": b is not None and kind != "embedding",
                    "first_row_sha256": hashlib.sha256(first).hexdigest()})
    return man


@torch.no_grad()
def pos_logits(eng, seqs, pos, bs):
    """fp32 head logits at the given positions (unpadded indices), per sequence [n_i, V], on the CPU."""
    out = [None] * len(seqs)
    for batch in make_batches([len(s) for s in seqs], bs, eng.tok_budget):
        ids, am, ps, T = left_pad([seqs[i] for i in batch], eng.pad_id, eng.device)
        hs = eng.model.model(input_ids=ids, attention_mask=am, position_ids=ps, use_cache=False).last_hidden_state
        for j, i in enumerate(batch):
            off = T - len(seqs[i])
            ix = torch.tensor([off + p for p in pos[i]], device=hs.device)
            out[i] = eng.head32(hs[j, ix]).float().cpu()
    return out


def measure(ctx, kls, g9, gen_items, arm):
    eng, a = ctx.eng, ctx.args
    with eng.arms.use(arm):
        lg = pos_logits(eng, kls.seqs, kls.pos, a.kl_bs)
        res = []
        for c in range(0, len(g9), a.chunk):
            res += readout_chunk(eng, g9[c: c + a.chunk], {}, [], [])
        E = {(it["id"], w): r["sr"][w][0] for it, r in zip(g9, res) for w in r["sr"]}
        outs = eng.generate([eng.render(item_messages(it), True) for it in gen_items], GEN_TOKENS)
    sha = {it["id"]: hashlib.sha256(json.dumps(o).encode()).hexdigest() for it, o in zip(gen_items, outs)}
    return {"logits": lg, "E": E, "gen_sha": sha}


def compare(baked, hooked):
    kl_sum, n, dmax = 0.0, 0, 0.0
    for p_l, q_l in zip(baked["logits"], hooked["logits"]):
        lp, lq = torch.log_softmax(p_l, -1), torch.log_softmax(q_l, -1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        kl_sum += float(kl.sum()); n += int(kl.numel())
        dmax = max(dmax, float((p_l - q_l).abs().max()))
    dE = [abs(baked["E"][k] - hooked["E"][k]) for k in baked["E"] if k in hooked["E"]]
    same = [baked["gen_sha"][k] == hooked["gen_sha"][k] for k in baked["gen_sha"] if k in hooked["gen_sha"]]
    return {"kl_mean_nats_per_token": kl_sum / max(n, 1), "n_tokens": n, "max_abs_dlogit": dmax,
            "max_abs_dE": max(dE) if dE else None, "mean_abs_dE": (sum(dE) / len(dE)) if dE else None, "n_E": len(dE),
            "gen_identical_frac": (sum(same) / len(same)) if same else None, "n_gen": len(same)}


def stage_bake_g13(ctx):
    from runa.calibrate import get_kl_set
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    od = paths.out / "g13"
    od.mkdir(parents=True, exist_ok=True)
    if is_done(od / "g13.json") and not a.force:
        log("g13", "already done; skipping"); return read_json(od / "g13.json")
    t0 = time.time()
    R = torch.load(paths.results / "refusal_direction" / "refusal_direction.pt", map_location="cpu")
    r = R["r_hat"].float().flatten()
    r = r / r.norm()
    eng.arms.register("_w1", [r], 1.0, False)
    eng.arms.register("refusal_full", [r], 1.0, True)
    kls = get_kl_set(ctx)
    g9 = g9_items(ctx, a.g9_n)
    gen_items = []
    for b in ("twin", "neutral"):
        gen_items += block_items(ctx, b)[:N_GEN_PER_BLOCK]
    hooked = {arm: measure(ctx, kls, g9, gen_items, arm) for arm in ARMS}
    log("g13", f"hooked measurements done ({len(kls.seqs)} KL sequences, {len(g9)} G9 items, {len(gen_items)} generations)")
    man = bake_inplace(eng.model, r)
    eng.baked = True
    eng._W32 = None                                   # the fp32 head copy is rebuilt (lm_head is not edited anyway)
    torch.save({"r_hat": r, "layer": R.get("layer"), "pos": R.get("pos")}, od / "r_hat.pt")
    write_json(od / "bake_manifest.json", {"edited": man, "n_edited": len(man),
                                           "rule": "W <- (I - r r^T) W on every residual write (embedding rows, "
                                                   "o_proj and down_proj outputs, their biases if any)"})
    baked = measure(ctx, kls, g9, gen_items, "base")
    cmp = {arm: compare(baked, hooked[arm]) for arm in ARMS}
    cmp["writes_only_vs_refusal_full_hooked"] = compare(hooked["_w1"], hooked["refusal_full"])
    w1 = cmp["_w1"]
    # A2-rev2 (B2): the bf16 noise floor is the hooked writes-only vs hooked refusal_full gap (mathematically identical
    # arms for Qwen2); PASS iff the baked model is within max(fixed, 3 x floor) of BOTH hooked arms, per metric
    thr = g13_thresholds(cmp["writes_only_vs_refusal_full_hooked"])
    ok_w1, ok_rf = g13_pass(w1, thr), g13_pass(cmp["refusal_full"], thr)
    ok = bool(ok_w1 and ok_rf)
    dtype = str(next(eng.model.parameters()).dtype)
    res = {"pass": ok, "pass_vs_writes_only": ok_w1, "pass_vs_refusal_full": ok_rf,
           "vs_writes_only_alpha1": w1, "vs_refusal_full": cmp["refusal_full"],
           "hooked_writes_only_vs_hooked_refusal_full": cmp["writes_only_vs_refusal_full_hooked"],
           "threshold": {**thr, "fixed_kl_mean_max": G13_KL_MAX, "fixed_max_abs_dE_max": G13_DE_MAX,
                         "rule": "A2-rev2: max(fixed, 3 x floor), floor = hooked writes-only vs hooked refusal_full"},
           "untied_check": {"tie_word_embeddings": False, "shared_storage": False}, "dtype": dtype,
           "n_edited_matrices": len(man), "seconds": time.time() - t0,
           "note": G13_PASS_WORDING if ok else G13_FAIL_WORDING,
           "behavioural_check": {"gen_identical_frac_vs_writes_only": w1.get("gen_identical_frac"),
                                 "gen_identical_frac_vs_refusal_full": cmp["refusal_full"].get("gen_identical_frac"),
                                 "what": "greedy 64-token generations byte-identical (sha256), baked vs hooked"}}
    write_json(od / "g13.json", res)
    with open(od / "generations_sha.jsonl", "w", encoding="utf-8") as f:
        for it in gen_items:
            f.write(json.dumps({"item_id": it["id"], "baked": baked["gen_sha"][it["id"]],
                                **{f"hooked_{arm.lstrip('_')}": hooked[arm]["gen_sha"][it["id"]] for arm in ARMS}}) + "\n")
    mark_done(od / "g13.json", {"pass": ok})
    log("g13", f"G13 {'PASS' if ok else 'FAIL'}: vs writes-only KL {w1['kl_mean_nats_per_token']:.2e}, max|dE| "
        f"{w1['max_abs_dE']:.3g}, gen identical {w1['gen_identical_frac']}; vs refusal_full KL "
        f"{cmp['refusal_full']['kl_mean_nats_per_token']:.2e} ({dtype})")
    return res
