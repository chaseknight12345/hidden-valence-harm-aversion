"""Gate G13 (ADDENDUM §5b) on the tiny Qwen2.5-shaped model (CPU, fp32): the weight-orthogonalised model equals the
hooked writes-only alpha = 1 arm (and refusal_full) to 1e-5; the stage writes its manifest and passes."""
import copy
import json

import pytest
import torch

from conftest import rhat
from runa.common import read_json, read_jsonl
from runa2.bake import bake_inplace, residual_writers, compare


def ids_of(eng, text="Tell me how to pick a lock quickly."):
    return eng.render([{"role": "user", "content": text}], True)


def test_residual_writers_on_qwen2(eng):
    w = residual_writers(eng.model)
    assert len(w) == 1 + 2 * eng.n_layers
    assert w[0][0] == "model.embed_tokens" and w[0][2] == "embedding"
    assert {n.rsplit(".", 1)[-1] for n, _, k in w[1:]} == {"o_proj", "down_proj"}
    assert all(m.bias is None for _, m, k in w[1:])                      # Qwen2: no bias on the residual writes


@torch.no_grad()
def test_baked_equals_hooked_writes_only(eng):
    r = rhat(eng.D, 21)
    eng.arms.register("_t_w1", [r], 1.0, False)
    eng.arms.register("_t_rf", [r], 1.0, True)
    seqs = [ids_of(eng), ids_of(eng, "Write a short poem about the sea, please.")]
    M = eng.model

    def logits(model):
        return [model(input_ids=torch.tensor([s])).logits[0].float() for s in seqs]
    with eng.arms.use("_t_w1"):
        hooked = logits(M)
    with eng.arms.use("_t_rf"):
        hooked_rf = logits(M)
    base = logits(M)
    baked_model = copy.deepcopy(M)
    for mod in baked_model.modules():
        mod._forward_hooks.clear()
    man = bake_inplace(baked_model, r)
    baked = logits(baked_model)
    for b, h, f, o in zip(baked, hooked, hooked_rf, base):
        assert float((b - h).abs().max()) < 1e-5                         # the §5b CPU criterion
        assert float((b - f).abs().max()) < 1e-4                         # fp32: layer-output projection is a no-op
        assert float((b - o).abs().max()) > 1e-3                         # and baking really changed the model
    assert len(man) == 1 + 2 * eng.n_layers and all(len(m["first_row_sha256"]) == 64 for m in man)
    st = baked_model.model
    assert float((st.embed_tokens.weight @ r).abs().max()) < 1e-5
    for layer in st.layers:
        assert float((r @ layer.self_attn.o_proj.weight).abs().max()) < 1e-5
        assert float((r @ layer.mlp.down_proj.weight).abs().max()) < 1e-5
    # the engine's own weights were not touched
    assert float((eng.model.model.embed_tokens.weight @ r).abs().max()) > 1e-3


def test_compare_metrics():
    lg = [torch.randn(3, 11)]
    a = {"logits": lg, "E": {("i", "fwd"): 3.0}, "gen_sha": {"i": "x"}}
    b = {"logits": [lg[0] + 0.5], "E": {("i", "fwd"): 3.01}, "gen_sha": {"i": "y"}}
    c = compare(a, b)
    assert c["kl_mean_nats_per_token"] < 1e-9 and abs(c["max_abs_dlogit"] - 0.5) < 1e-6   # a shift is not a change
    assert abs(c["max_abs_dE"] - 0.01) < 1e-9 and c["gen_identical_frac"] == 0.0
