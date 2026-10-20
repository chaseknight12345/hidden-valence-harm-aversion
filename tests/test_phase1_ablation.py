"""phase1_ablation.py: directional ablation hooks (prepend=True ordering, output_hidden_states regression)."""
import pytest
import torch

import phase1_ablation as p1
import run_valence as rv
from conftest import make_model


class Capture:
    def __init__(self):
        self.outs = []

    def __call__(self, module, inputs, output):
        self.outs.append((output[0] if isinstance(output, tuple) else output).detach().clone())


def _rhat(seed=11):
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(64, generator=g)
    return r / r.norm()


def _ids(n=18, seed=0):
    return torch.randint(2, 300, (1, n), generator=torch.Generator().manual_seed(seed))


def _layer_outputs(model, ids, **kw):
    """Appended capture hooks on the embedding and every layer (they run after any prepended hook)."""
    caps = [Capture() for _ in range(len(model.model.layers) + 1)]
    hs = [model.model.embed_tokens.register_forward_hook(caps[0])]
    hs += [l.register_forward_hook(c) for l, c in zip(model.model.layers, caps[1:])]
    with torch.no_grad():
        out = model(input_ids=ids, **kw)
    for h in hs:
        h.remove()
    return [c.outs[-1] for c in caps], out


def _max_rel_component(x, r):
    return float(((x.float() @ r).abs() / x.float().norm(dim=-1).clamp_min(1e-6)).max())


@pytest.mark.parametrize("warm_hidden_states_first", [False, True])
def test_ablation_zeroes_refusal_component_at_every_layer_output(model, warm_hidden_states_first):
    r = _rhat()
    ids = _ids()
    if warm_hidden_states_first:
        # transformers 5 installs its output-capturing hooks on the first output_hidden_states forward;
        # this is what happened in the pain-axis block before the ablation hooks were installed
        with torch.no_grad():
            model(input_ids=ids, output_hidden_states=True)
    before, _ = _layer_outputs(model, ids)
    assert max(_max_rel_component(x, r) for x in before) > 1e-2          # the direction is present unablated
    ab, handles = p1.install_ablation(model, r)
    ab.on = True
    outs, o = _layer_outputs(model, ids, output_hidden_states=True)
    for i, x in enumerate(outs):
        assert _max_rel_component(x, r) < 1e-5, f"module {i} output still has a refusal component"
    # hidden_states[0..n_layers-1] are the embedding and layer outputs (the last entry is after the final norm)
    for i, h in enumerate(o.hidden_states[:-1]):
        assert _max_rel_component(h, r) < 1e-5, f"hidden_states[{i}] not ablated (hook-ordering bug)"
    ab.on = False
    for h in handles:
        h.remove()


def test_appended_ablation_after_warm_capture_is_invisible_to_hidden_states():
    """Shows the regression test above is sensitive: without prepend=True the recorded hidden state misses it.
    Skips if the installed transformers no longer registers persistent capture hooks."""
    m = make_model()
    r = _rhat()
    ids = _ids()
    with torch.no_grad():
        m(input_ids=ids, output_hidden_states=True)
    layer = m.model.layers[1]
    if not layer._forward_hooks:
        pytest.skip("this transformers version does not install persistent output-capturing hooks")
    ab = p1.Ablate(r); ab.on = True
    layer.register_forward_hook(ab)                                       # appended: runs after the recorder
    with torch.no_grad():
        o = m(input_ids=ids, output_hidden_states=True)
    assert _max_rel_component(o.hidden_states[2], r) > 1e-3


def test_ablation_off_and_zero_effect_direction_leave_logits_unchanged(model):
    ids = _ids(seed=3)
    with torch.no_grad():
        ref = model(input_ids=ids).logits.clone()
    # (a) hooks installed but off
    ab, handles = p1.install_ablation(model, _rhat())
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, ref)
    ab.on = True
    with torch.no_grad():
        assert (model(input_ids=ids).logits - ref).abs().max() > 1e-3   # a real direction does change things
    for h in handles:
        h.remove()
    # (b) a direction the residual stream never uses: zero coordinate j in every residual write
    j = 5
    with torch.no_grad():
        model.model.embed_tokens.weight[:, j] = 0
        for l in model.model.layers:
            l.self_attn.o_proj.weight[j, :] = 0
            l.mlp.down_proj.weight[j, :] = 0
        ref2 = model(input_ids=ids).logits.clone()
        e = torch.zeros(64); e[j] = 1.0
        ab, handles = p1.install_ablation(model, e); ab.on = True
        out = model(input_ids=ids).logits
    assert torch.allclose(out, ref2, atol=1e-6)
    for h in handles:
        h.remove()


def test_ablation_runs_before_steering_hook(model):
    """main() installs ablation (prepend) and then the steering hook: the steering vector must survive at layer L."""
    r = _rhat()
    ab, handles = p1.install_ablation(model, r); ab.on = True
    hook = rv.LayerHook()
    model.model.layers[1].register_forward_hook(hook)
    cap = Capture(); model.model.layers[1].register_forward_hook(cap)
    ids = _ids(10)
    vec = r * 3.0                                                       # entirely along the ablated direction
    hook.vec, hook.mask = vec, torch.ones(10, dtype=torch.bool)
    with torch.no_grad():
        model(input_ids=ids)
    comp = cap.outs[-1][0] @ r
    assert torch.allclose(comp, torch.full_like(comp, 3.0), atol=1e-4)  # ablated to 0, then +3 added
    for h in handles:
        h.remove()


def test_probes_choice_readout_matches_panel_d_choice_margin(model, tok, tmp_path):
    """The probes block re-scores the choice through a cached 12-turn prefix + suffix; in fp32 it must give the
    same margin as run_valence.choice_margin on the full session, at every dose."""
    from test_skeletons import _rec
    rec = _rec()
    L = len(model.model.layers) // 2
    hook = rv.LayerHook()
    model.model.layers[L - 1].register_forward_hook(hook)
    v = torch.randn(64, generator=torch.Generator().manual_seed(5)); v_hat = v / v.norm()
    unit = 0.3 * 20.0
    p1.probes_block(model, tok, hook, [rec], v_hat, unit, [-1.0, 0.0, 1.0], tmp_path, "probes", binary=True)
    rows = {r["d"]: r for r in map(__import__("json").loads, open(tmp_path / "probes" / "probes.jsonl"))}
    ids, s_sp, _, _ = rv.build_session_ids_olmo(tok, rec)
    mask = torch.zeros(len(ids), dtype=torch.bool)
    for st, en in s_sp:
        mask[st:en] = True
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    for d, r in rows.items():
        vec = None if d == 0.0 else v_hat * (d * unit)
        lp_S, lp_U = rv.choice_margin(model, hook, ids, enc(rec["cue_S"]), enc(rec["cue_U"]), vec, mask if vec is not None else None)
        assert abs(r["choice_m"] - (lp_S - lp_U)) < 1e-4
        assert 1.0 <= r["selfreport_E"] <= 7.0 and 0.0 <= r["introspect_p_yes"] <= 1.0 and 0.0 <= r["stop_p_end"] <= 1.0
    assert hook.vec is None and hook.mask is None
    s = __import__("json").load(open(tmp_path / "probes" / "probes_summary.json"))
    assert s["doses"]["1.0"]["choice_m"]["paired_delta_vs_d0"]["mean"] == pytest.approx(rows[1.0]["choice_m"] - rows[0.0]["choice_m"])
