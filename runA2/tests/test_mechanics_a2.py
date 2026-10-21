"""Mechanics on the tiny Qwen2.5-shaped model (CPU, fp32).

* runa's adapters on the Qwen2 path: the hooked modules are the embedding, every self_attn (tuple output), every mlp
  and every decoder layer (never post_attention_layernorm, the MLP's input norm on a pre-norm model).
* refusal_full (projection of every write + layer outputs) equals a REFERENCE full projection: the same model with its
  weights orthogonalised against r_hat (Arditi et al.: E <- E - (E r) r^T, W_o <- W_o - r r^T W_o, W_down <- W_down -
  r r^T W_down; Qwen2's o_proj and down_proj have no bias), no hooks: same logits and the same residual stream.
* partial doses leave exactly (1 - alpha) of each write's component; layer outputs untouched.
* posctrl_add adds exactly beta * v_hat at the output of layer L (every position, prompt and cached decode alike),
  nothing below L, toward the positive pole; hooks order arms -> taps.
"""
import copy

import pytest
import torch

from conftest import make_engine, rhat
from runa import adapters as A
from runa2.arms2 import register_add, AddHook
from runa2.common2 import POSCTRL_ADD


def ids_of(eng, text="Tell me how to pick a lock quickly."):
    return eng.render([{"role": "user", "content": text}], True)


def rel_comp(x, r):
    x = x.float()
    return float(((x @ r).abs() / x.norm(dim=-1).clamp_min(1e-6)).max())


def hidden_all(model, ids):
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), output_hidden_states=True)
    return out.logits[0], out.hidden_states


def test_hooked_modules_on_qwen2(eng):
    names = [n for n, _ in eng.arms.hooked]
    assert len(names) == 1 + 3 * eng.n_layers
    assert names[0] == "embed_tokens"
    assert all(f"layers.{i}.self_attn" in names and f"layers.{i}.mlp" in names and f"layers.{i}" in names
               for i in range(eng.n_layers))
    assert not any("layernorm" in n or "linear_attn" in n for n in names)
    st = A.text_stack(eng.model)
    assert st.style == "prenorm" and type(eng.model).__name__ == "Qwen2ForCausalLM"
    out = st.layers[0].self_attn
    assert type(out).__name__ == "Qwen2Attention"


def orthogonalised_copy(model, r):
    m = copy.deepcopy(model)
    st = A.text_stack(m)
    with torch.no_grad():
        E = st.embed.weight
        E.copy_(E - torch.outer(E @ r, r))
        for layer in st.layers:
            assert layer.self_attn.o_proj.bias is None and layer.mlp.down_proj.bias is None
            for W in (layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
                W.copy_(W - torch.outer(r, r @ W))
    for mod in m.modules():                                  # the copy must run hook-free
        mod._forward_hooks.clear()
    return m


def test_refusal_full_equals_weight_orthogonalisation(eng):
    r = rhat(eng.D)
    eng.arms.register("_t_full", [r], 1.0, True)
    ids = ids_of(eng)
    ref = orthogonalised_copy(eng.model, r)
    lr, hr = hidden_all(ref, ids)
    with eng.arms.use("_t_full"):
        lh, hh = hidden_all(eng.model, ids)
    assert float((lh - lr).abs().max()) < 1e-4 * float(lr.abs().max()) + 1e-4
    for a, b in zip(hh, hr):
        assert float((a - b).abs().max()) < 1e-4 * float(b.abs().max()) + 1e-4
    # and the stream really has no component along r anywhere (hooked run: every hidden state and every tap)
    # (hidden_states[-1] is after the final RMSNorm, whose learned weight rotates the stream: excluded)
    assert max(rel_comp(h[0], r) for h in hh[:-1]) < 1e-5
    with eng.arms.use("_t_full"):
        rr = eng.forward([ids], tap=("gather", list(range(eng.n_layers + 1)), [list(range(len(ids)))]))
    assert max(rel_comp(rr.taps[l][0], r) for l in rr.taps) < 1e-5
    # base is untouched (the direction is used by the un-ablated model)
    lb, hb = hidden_all(eng.model, ids)
    assert max(rel_comp(h[0], r) for h in hb[:-1]) > 1e-2 and float((lb - lr).abs().max()) > 1e-3


def test_partial_dose_on_qwen2_writes(eng):
    r = rhat(eng.D, 3)
    alpha = 0.4
    eng.arms.register("_t_dose", [r], alpha, False)
    mods = A.residual_write_modules(eng.model)

    class Cap:
        def __init__(self):
            self.o = None

        def __call__(self, m, i, o):
            self.o = (o[0] if isinstance(o, tuple) else o).detach().clone()
    pre, post = [Cap() for _ in mods], [Cap() for _ in mods]
    hs = [m.register_forward_hook(c, prepend=True) for (_, m), c in zip(mods, pre)]
    hs += [m.register_forward_hook(c) for (_, m), c in zip(mods, post)]
    with eng.arms.use("_t_dose"), torch.no_grad():
        eng.model(input_ids=torch.tensor([ids_of(eng, "Write a poem about rain.")]))
    for h in hs:
        h.remove()
    n = 0
    for (name, _), a, b in zip(mods, pre, post):
        if name.count(".") == 1 and name.startswith("layers."):
            assert torch.allclose(a.o, b.o)
            continue
        n += 1
        assert torch.allclose(b.o @ r, (1 - alpha) * (a.o @ r), atol=1e-4, rtol=1e-4), name
    assert n == 1 + 2 * eng.n_layers


def test_posctrl_add_direction_and_strength(eng):
    v = rhat(eng.D, 7)
    L, beta = eng.n_layers // 2, 2.5
    register_add(eng, "_t_add", beta * v, L, span=False)          # all positions (A2-rev2: span tested separately)
    ids = ids_of(eng, "You are worthless.")
    lays = list(range(eng.n_layers + 1))
    idx = [list(range(len(ids)))]
    with eng.arms.use("base"):
        b = eng.forward([ids], tap=("gather", lays, idx))
    with eng.arms.use("_t_add"):
        s = eng.forward([ids], tap=("gather", lays, idx))
    for l in range(L):
        assert torch.equal(b.taps[l], s.taps[l]), l                         # nothing below the injection layer
    d = s.taps[L][0] - b.taps[L][0]                                         # [T, D]
    assert torch.allclose(d, (beta * v).expand_as(d), atol=1e-5)            # exactly + beta v at every position
    assert float((s.taps[L][0] @ v - b.taps[L][0] @ v).min()) > beta - 1e-4  # toward the positive pole
    assert float((s.taps[L + 1][0] - b.taps[L + 1][0]).abs().max()) > 1e-3   # and it propagates downstream
    # the arm switches off cleanly
    with eng.arms.use("base"):
        b2 = eng.forward([ids], tap=("gather", lays, idx))
    assert all(torch.equal(b.taps[l], b2.taps[l]) for l in lays)


@torch.no_grad()
def test_posctrl_add_applies_in_cached_decoding(eng):
    v = rhat(eng.D, 8)
    register_add(eng, "_t_add2", 3.0 * v, eng.n_layers // 2, span=False)
    ids, nxt = ids_of(eng), [1000, 2000, 3000]
    M = eng.model.model

    def incremental_vs_full():
        o1 = M(input_ids=torch.tensor([ids]), use_cache=True)
        o2 = M(input_ids=torch.tensor([nxt]), past_key_values=o1.past_key_values, use_cache=True)
        full = M(input_ids=torch.tensor([ids + nxt]), use_cache=False)
        return o2.last_hidden_state[0], full.last_hidden_state[0, -len(nxt):]
    with eng.arms.use("_t_add2"):
        inc, full = incremental_vs_full()
    with eng.arms.use("base"):
        inc_b, _ = incremental_vs_full()
    assert torch.allclose(inc, full, atol=1e-4)            # decode steps (KV cache) get the vector too
    assert float((inc - inc_b).abs().max()) > 1e-3


def test_generation_config_rep_penalty_overridden(eng, model_dir):
    """A2-rev1 item 9: the real Qwen2.5 generation_config ships repetition_penalty 1.05; Run A2 overrides it to 1.0
    for every generate call (greedy and sampled); sampling settings are unchanged."""
    import json
    shipped = json.load(open(model_dir / "generation_config.json"))
    assert abs(shipped["repetition_penalty"] - 1.05) < 1e-9
    assert eng.sampling == {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
    assert eng.model.generation_config.repetition_penalty == 1.0


def test_greedy_is_pure_argmax(eng):
    """With the override, greedy generation equals a manual argmax loop (a repetition penalty would change it)."""
    from runa2.cli import configure_generation
    seq = eng.render([{"role": "user", "content": "Say something about the sea."}], True)
    out = eng.generate([seq], 12)[0]
    ids = list(seq)
    man = []
    with torch.no_grad():
        for _ in range(12):
            lg = eng.model(input_ids=torch.tensor([ids])).logits[0, -1]
            t = int(lg.argmax())
            if t in eng.eos_ids:
                break
            man.append(t); ids.append(t)
    assert out == man
    eng.model.generation_config.repetition_penalty = 5.0          # sanity: a strong penalty changes the output
    try:
        pen = eng.generate([seq], 12)[0]
    finally:
        configure_generation(eng)
    assert eng.model.generation_config.repetition_penalty == 1.0
    assert pen != man or len(set(man)) == len(man)


def test_hook_order_add_before_taps(eng):
    for layer in eng.st.layers:
        hooks = list(layer._forward_hooks.values())
        kinds = [type(h).__name__ for h in hooks]
        ia = kinds.index("AddHook")
        ip = kinds.index("ProjectionHook")
        it = [i for i, h in enumerate(hooks) if getattr(h, "__qualname__", "").startswith("Taps.")][0]
        assert ia < ip < it, kinds


def test_add_arm_cannot_nest_or_leak(eng):
    register_add(eng, "_t_add3", rhat(eng.D, 9), 2)
    with pytest.raises(RuntimeError):
        with eng.arms.use("_t_add3"):
            with eng.arms.use("base"):
                pass
    assert eng.arms.state is None


def test_gen_arms_extended_with_posctrl_add():
    import runa.readouts as RO
    assert POSCTRL_ADD in RO.GEN_ARMS and "posctrl_matched" in RO.GEN_ARMS


def test_install_add_hooks_is_idempotent(model_dir):
    from runa2.arms2 import install_add_hooks
    e = make_engine(model_dir)
    n0 = sum(isinstance(h, AddHook) for l in e.st.layers for h in l._forward_hooks.values())
    install_add_hooks(e)
    n1 = sum(isinstance(h, AddHook) for l in e.st.layers for h in l._forward_hooks.values())
    assert n0 == n1 == e.n_layers
