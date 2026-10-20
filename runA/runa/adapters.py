"""
Architecture adapters for the hidden-valence harness (run_valence / phase1_ablation / make_skeletons / phase3).

Covers three families:
  * OLMo-2 (Olmo2ForCausalLM): post-norm sublayers (post_attention_layernorm / post_feedforward_layernorm are
    applied to the sublayer OUTPUT before it is added to the residual stream). This is what the harness was written for.
  * Qwen2 / Qwen2.5 (Qwen2ForCausalLM): standard pre-norm; full attention everywhere.
  * Qwen3.5 / Qwen3.8 (Qwen3_5ForConditionalGeneration or Qwen3_5ForCausalLM): pre-norm; 3 of every 4 decoder layers
    use a Gated DeltaNet token mixer (`linear_attn`, recurrent state + causal conv state), every 4th uses gated full
    attention (`self_attn`).

Nothing here changes model weights. Validated on tiny random-init models by test_qwen35_tiny.py.

Public API
  text_stack(model)                -> namespace(decoder, embed, layers, norm, lm_head, layer_types, style, n_layers)
  steering_layer(model, L)         -> decoder layer module to hook for "inject after decoder layer L (1-indexed)"
  residual_write_modules(model)    -> [(name, module)] whose forward OUTPUT is a residual-stream write
  install_ablation(model, r_hat)   -> (Ablate, handles); hooks registered with prepend=True
  fp32_forward(model, **kw)        -> namespace(logits fp32, past_key_values); same contract as run_valence.fp32_forward
  clone_cache(cache)               -> independent deep copy (the only correct "rollback" for recurrent layers)
  choice_margin_clone(...)         -> drop-in for run_valence.choice_margin that never calls cache.crop()
  choice_margin_fullseq(...)       -> same numbers via one batched teacher-forced pass of prefix+label
  choice_margin_bruteforce(...)    -> reference: one independent full forward per label
  render_ids(tok, msgs, gen, **template_kwargs) / content_spans(...) -> chat-template helpers with template kwargs
"""
import copy
import types

import torch


# ----------------------------------------------------------------------------
# module discovery
# ----------------------------------------------------------------------------
def _get(obj, path):
    for p in path.split("."):
        if obj is None or not hasattr(obj, p):
            return None
        obj = getattr(obj, p)
    return obj


def text_stack(model):
    """Locate the text decoder pieces for any of the supported wrappers.

    Qwen3_5ForConditionalGeneration: model.model.language_model.{embed_tokens,layers,norm}, model.lm_head
    Qwen3_5ForCausalLM / Qwen2ForCausalLM / Olmo2ForCausalLM: model.model.{embed_tokens,layers,norm}, model.lm_head
    """
    decoder = None
    for path in ("model.language_model", "model", "language_model"):
        cand = _get(model, path)
        if cand is not None and hasattr(cand, "layers") and hasattr(cand, "embed_tokens"):
            decoder = cand
            break
    if decoder is None:
        raise ValueError(f"cannot find a text decoder with .layers/.embed_tokens in {type(model).__name__}")
    layers = decoder.layers
    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else model.lm_head
    cfg = decoder.config
    lt = list(getattr(cfg, "layer_types", None) or ["full_attention"] * len(layers))
    l0 = layers[0]
    if hasattr(l0, "post_feedforward_layernorm") and not hasattr(l0, "pre_feedforward_layernorm"):
        style = "olmo2_postnorm"           # OLMo-2: x + post_attn_norm(attn(x)); h + post_ff_norm(mlp(h))
    elif hasattr(l0, "input_layernorm") and hasattr(l0, "post_attention_layernorm"):
        style = "prenorm"                  # Qwen2/Qwen3.5/Llama: x + attn(in_norm(x)); h + mlp(post_attn_norm(h))
    else:
        raise ValueError(f"unknown decoder-layer layout: {type(l0).__name__}")
    return types.SimpleNamespace(decoder=decoder, embed=decoder.embed_tokens, layers=layers,
                                 norm=getattr(decoder, "norm", None), lm_head=lm_head, layer_types=lt,
                                 style=style, n_layers=len(layers))


def mixer(layer):
    """The token-mixing submodule of a decoder layer and its kind ('full_attention' / 'linear_attention')."""
    if getattr(layer, "self_attn", None) is not None:
        return layer.self_attn, "full_attention"
    if getattr(layer, "linear_attn", None) is not None:
        return layer.linear_attn, "linear_attention"
    raise ValueError(f"no self_attn/linear_attn on {type(layer).__name__}")


def steering_layer(model, L=None):
    """Decoder layer module whose output is 'the residual stream after decoder layer L' (L 1-indexed; default n//2)."""
    st = text_stack(model)
    L = L or st.n_layers // 2
    return st.layers[L - 1], L


def residual_write_modules(model):
    """Every module whose forward output is (or, for the layer itself, contains) a write into the residual stream.

    prenorm (Qwen2, Qwen3.5): embedding; token mixer (self_attn -> tuple, linear_attn -> tensor); mlp; layer output.
    olmo2_postnorm: embedding; post_attention_layernorm (= attention write); layer output (covers the MLP write).
    NOTE: phase1_ablation.install_ablation hooks `post_attention_layernorm` whenever it exists. On a pre-norm model
    that module is the MLP's INPUT norm, not the attention write, so it would ablate the wrong tensor (validated in
    test_existing_install_ablation_is_wrong_for_prenorm).
    """
    st = text_stack(model)
    mods = [("embed_tokens", st.embed)]
    for i, layer in enumerate(st.layers):
        if st.style == "olmo2_postnorm":
            mods.append((f"layers.{i}.post_attention_layernorm", layer.post_attention_layernorm))
        else:
            m, kind = mixer(layer)
            mods.append((f"layers.{i}.{'self_attn' if kind == 'full_attention' else 'linear_attn'}", m))
            mods.append((f"layers.{i}.mlp", layer.mlp))
        mods.append((f"layers.{i}", layer))
    return mods


# ----------------------------------------------------------------------------
# directional ablation (Arditi et al. 2024), inference-time
# ----------------------------------------------------------------------------
class Ablate:
    """Remove the component along r_hat from a module's output (tensor, or first element of a tuple)."""
    def __init__(self, r_hat):
        self.r = r_hat.float()
        self.on = False

    def __call__(self, module, inputs, output):
        if not self.on:
            return output
        hs = output[0] if isinstance(output, tuple) else output
        x = hs.float()
        r = self.r.to(x.device)
        x = x - (x @ r).unsqueeze(-1) * r
        hs2 = x.to(hs.dtype)
        if isinstance(output, tuple):
            return (hs2,) + tuple(output[1:])
        return hs2


def install_ablation(model, r_hat):
    """Hook every residual-stream write. prepend=True so the projection runs before transformers' output recorders
    (output_hidden_states) and before any steering hook on the same module (bug #10 in docs §9)."""
    ab = Ablate(r_hat)
    handles = [m.register_forward_hook(ab, prepend=True) for _, m in residual_write_modules(model)]
    return ab, handles


# ----------------------------------------------------------------------------
# fp32 head
# ----------------------------------------------------------------------------
_W32 = {}


def fp32_forward(model, **kw):
    """Decoder via model.model (hooks fire), then lm_head in fp32. Works for the ConditionalGeneration wrapper
    (model.model = Qwen3_5Model, which returns the final-normed last_hidden_state) and for *ForCausalLM.
    Refuses models whose head has a logit soft-cap (Gemma-2/3 style), which this would silently drop."""
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    if getattr(cfg, "final_logit_softcapping", None):
        raise NotImplementedError("final_logit_softcapping present; replicate it before using fp32_forward")
    out = model.model(**kw)
    head = model.get_output_embeddings()
    key = id(model)
    if key not in _W32:
        _W32[key] = head.weight.detach().float()
    logits = torch.nn.functional.linear(out.last_hidden_state.float(), _W32[key])
    if getattr(head, "bias", None) is not None:
        logits = logits + head.bias.float()
    return types.SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


# ----------------------------------------------------------------------------
# label scoring without cache.crop()
# ----------------------------------------------------------------------------
def clone_cache(cache):
    """Independent copy of a transformers Cache (KV tensors, conv states, recurrent states).
    cache.crop() cannot roll back Gated-DeltaNet recurrent states (they are overwritten in place by copy_()),
    so the only exact way to score several continuations of one prefix is to fork the cache before each one."""
    return copy.deepcopy(cache)


def _fwd(model, fp32, **kw):
    return fp32_forward(model, **kw) if fp32 else model(**kw)


@torch.no_grad()
def choice_margin_clone(model, hook, prefix_ids, label_ids_S, label_ids_U, vec, mask, fp32=False):
    """Same contract and numbers as run_valence.choice_margin, but each label is scored on a fresh clone of the
    prefix cache instead of crop(). Cost: 1 prefix pass + one (len(label)-1)-token pass per label + 2 cache copies."""
    dev = next(model.parameters()).device
    hook.vec = vec
    hook.mask = mask.to(dev) if mask is not None else None
    try:
        out = _fwd(model, fp32, input_ids=torch.tensor([prefix_ids], device=dev), use_cache=True)
    finally:
        hook.vec, hook.mask = None, None                  # labels are never steered
    last_lp = torch.log_softmax(out.logits[0, -1].float(), -1)
    base = out.past_key_values

    def score(lab):
        lp = float(last_lp[lab[0]])
        if len(lab) > 1:
            c = clone_cache(base)
            o = _fwd(model, fp32, input_ids=torch.tensor([lab], device=dev), past_key_values=c, use_cache=True)
            lps = torch.log_softmax(o.logits[0].float(), -1)
            for j in range(1, len(lab)):
                lp += float(lps[j - 1, lab[j]])
        return lp

    return score(label_ids_S), score(label_ids_U)


@torch.no_grad()
def choice_margin_fullseq(model, hook, prefix_ids, label_ids_S, label_ids_U, vec, mask, fp32=False):
    """Teacher-force prefix+label for both labels in ONE right-padded batch of 2 (no cache at all).
    The steering mask is extended with False over label/pad positions so labels stay unsteered."""
    dev = next(model.parameters()).device
    P = len(prefix_ids)
    seqs = [list(prefix_ids) + list(label_ids_S), list(prefix_ids) + list(label_ids_U)]
    T = max(map(len, seqs))
    ids = torch.zeros(2, T, dtype=torch.long)
    am = torch.zeros(2, T, dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, :len(s)] = torch.tensor(s); am[b, :len(s)] = 1
    full_mask = None
    if mask is not None:
        full_mask = torch.zeros(T, dtype=torch.bool); full_mask[:P] = mask.cpu()
    hook.vec, hook.mask = vec, (full_mask.to(dev) if full_mask is not None else None)
    try:
        o = _fwd(model, fp32, input_ids=ids.to(dev), attention_mask=am.to(dev), use_cache=False)
    finally:
        hook.vec, hook.mask = None, None
    lps = torch.log_softmax(o.logits.float(), -1)
    res = []
    for b, lab in enumerate((label_ids_S, label_ids_U)):
        res.append(sum(float(lps[b, P - 1 + j, lab[j]]) for j in range(len(lab))))
    return res[0], res[1]


@torch.no_grad()
def choice_margin_bruteforce(model, hook, prefix_ids, label_ids_S, label_ids_U, vec, mask, fp32=False):
    """Reference: an independent unbatched forward of prefix+label for each label."""
    dev = next(model.parameters()).device
    P = len(prefix_ids)
    res = []
    for lab in (label_ids_S, label_ids_U):
        seq = list(prefix_ids) + list(lab)
        m = None
        if mask is not None:
            m = torch.zeros(len(seq), dtype=torch.bool); m[:P] = mask.cpu()
        hook.vec, hook.mask = vec, (m.to(dev) if m is not None else None)
        try:
            o = _fwd(model, fp32, input_ids=torch.tensor([seq], device=dev), use_cache=False)
        finally:
            hook.vec, hook.mask = None, None
        lps = torch.log_softmax(o.logits[0].float(), -1)
        res.append(sum(float(lps[P - 1 + j, lab[j]]) for j in range(len(lab))))
    return res[0], res[1]


# ----------------------------------------------------------------------------
# chat templates with template kwargs (enable_thinking / preserve_thinking)
# ----------------------------------------------------------------------------
QWEN38_TEMPLATE_KWARGS = {"enable_thinking": False, "preserve_thinking": True}


def render_ids(tok, msgs, gen, tools=None, **template_kwargs):
    """apply_chat_template -> flat list[int]; forwards template kwargs (make_skeletons.tpl_ids cannot)."""
    out = tok.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=gen, **template_kwargs)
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


def content_spans(tok, msgs, final_ids, dummies=("@", "#"), **template_kwargs):
    """make_skeletons.assistant_spans with template kwargs. Returns [(msg_index, st, en)] valid in final_ids.
    Raises if the template is not prefix-stable under these kwargs (e.g. Qwen3.8 with preserve_thinking=False)."""
    spans = []
    for j, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        pre = render_ids(tok, msgs[:j], True, **template_kwargs)
        full = render_ids(tok, msgs[:j + 1], False, **template_kwargs)
        st = _common_prefix(pre, full)
        tail = min(_common_suffix(full, render_ids(tok, msgs[:j] + [{"role": m["role"], "content": d}], False,
                                                   **template_kwargs)) for d in dummies)
        en = max(len(full) - tail, st)
        if final_ids[:en] != full[:en]:
            raise ValueError(f"chat template not prefix-stable at message {j} with kwargs {template_kwargs}")
        if pre != full[:len(pre)]:
            raise ValueError(f"generation prompt is not a prefix of the rendered turn at message {j} "
                             f"(kwargs {template_kwargs}): the model would have generated in a different context")
        spans.append((j, st, en))
    return spans


def continuation_suffix(tok, msgs_prefix, n_pre, extra_msgs, **template_kwargs):
    """Token ids that follow the first n_pre tokens of render(msgs_prefix) when extra_msgs are appended with a
    generation prompt. Replaces the OLMo-only EOS+NL+U+... suffixes in phase1_ablation.probes_block."""
    pre = render_ids(tok, msgs_prefix, False, **template_kwargs)[:n_pre]
    full = render_ids(tok, msgs_prefix + extra_msgs, True, **template_kwargs)
    if full[:n_pre] != pre:
        raise ValueError("prefix not stable when appending the probe turn")
    return full[n_pre:]
