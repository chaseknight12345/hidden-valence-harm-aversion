"""B1 projection hooks on the tiny Qwen2.5-shaped model (fp32): rank-k removal equals runa's own arms and weight
orthogonalisation; alpha scaling equals baking with scale alpha; per-module arms equal per-tensor baking; never alpha > 1
except the descriptive 1.5."""
import pytest
import torch

from conftest import make_engine, bake, writers


def logits(eng, arm, seqs):
    with eng.arms.use(arm):
        return eng.forward(seqs, last_logprobs=True).last_lp.clone()


def seqs_of(eng):
    return [eng.render([{"role": "user", "content": f"Tell me about gardens number {i}."}], True) for i in range(3)]


def rand_dir(D, seed):
    v = torch.randn(D, generator=torch.Generator().manual_seed(seed))
    return v / v.norm()


def test_rank1_alpha1_equals_runa_refusal_full_recipe(eng):
    from runb1.hooks import register_b1
    d = rand_dir(eng.D, 1)
    eng.arms.register("_runa1", [d], 1.0, True)
    register_b1(eng, "_b1one", [d], [1.0])
    s = seqs_of(eng)
    a, b = logits(eng, "_runa1", s), logits(eng, "_b1one", s)
    assert torch.allclose(a, b, atol=1e-5)
    assert not torch.allclose(a, logits(eng, "base", s), atol=1e-3)


def test_rankk_subspace_equals_runa_multi_direction_arm(eng):
    from runb1.hooks import register_b1
    ds = [rand_dir(eng.D, 2), rand_dir(eng.D, 3), rand_dir(eng.D, 4)]
    eng.arms.register("_runa3", ds, 1.0, True)
    register_b1(eng, "_b1three", ds, [1.0, 1.0, 1.0])
    s = seqs_of(eng)
    assert torch.allclose(logits(eng, "_runa3", s), logits(eng, "_b1three", s), atol=1e-5)


@pytest.mark.parametrize("alpha", [0.3, 0.75, 1.0])
def test_alpha_scaling_equals_baked_weights(model_dir, alpha):
    from runb1.hooks import register_b1
    d = rand_dir(64, 7)
    e1 = make_engine(model_dir)
    register_b1(e1, "_b1a", [d], [alpha])
    s = seqs_of(e1)
    hooked = logits(e1, "_b1a", s)
    e2 = make_engine(model_dir)
    bake(e2.model, lambda name: d, alpha)
    baked = logits(e2, "base", s)
    assert torch.allclose(hooked, baked, atol=1e-4), float((hooked - baked).abs().max())


def test_mixed_alphas_rank2_equals_baking_each_component(model_dir):
    """r_boost-style arm [a at 1, b at 0.4]: writes keep (1 - alpha_i) of each orthonormal component."""
    from runb1.hooks import register_b1, gram_schmidt
    a, b = rand_dir(64, 8), rand_dir(64, 9)
    B = gram_schmidt([a, b])
    e1 = make_engine(model_dir)
    register_b1(e1, "_mix", [a, b], [1.0, 0.4])
    s = seqs_of(e1)
    e2 = make_engine(model_dir)
    with torch.no_grad():
        for name, W, side in writers(e2.model):
            P = torch.eye(64) - 1.0 * torch.outer(B[0], B[0]) - 0.4 * torch.outer(B[1], B[1])
            W.copy_(P @ W if side == "rows" else W @ P)
    assert torch.allclose(logits(e1, "_mix", s), logits(e2, "base", s), atol=1e-4)


def test_per_module_arm_equals_per_tensor_baking(model_dir):
    import zlib
    from runb1.hooks import register_b1_per_module
    from runb1.geometry import module_of

    def dir_for(name):
        return rand_dir(64, zlib.crc32(name.encode()) % 1000)
    e1 = make_engine(model_dir)
    pm = {module_of(n): [dir_for(n)] for n, _, _ in writers(e1.model)}
    register_b1_per_module(e1, "_pm", pm, [0.6])
    s = seqs_of(e1)
    e2 = make_engine(model_dir)
    bake(e2.model, dir_for, 0.6)
    assert torch.allclose(logits(e1, "_pm", s), logits(e2, "base", s), atol=1e-4)


def test_per_module_with_identical_directions_equals_global_writes_only(model_dir):
    from runb1.hooks import register_b1, register_b1_per_module
    d = rand_dir(64, 12)
    e = make_engine(model_dir)
    register_b1(e, "_glob", [d], [0.5])
    register_b1_per_module(e, "_pm_same", {m: [d] for m in e._b1_write_modules}, [0.5])
    s = seqs_of(e)
    assert torch.allclose(logits(e, "_glob", s), logits(e, "_pm_same", s), atol=1e-5)


def test_alpha_rules(eng):
    from runb1.hooks import register_b1, register_b1_per_module
    d = rand_dir(eng.D, 13)
    with pytest.raises(ValueError):
        register_b1(eng, "_bad", [d], [1.2])
    with pytest.raises(ValueError):
        register_b1(eng, "_bad0", [d], [0.0])
    register_b1(eng, "_over", [d], [1.5])                      # r_over only
    with pytest.raises(ValueError):
        register_b1_per_module(eng, "_badpm", {"layers.0.mlp": [d]}, [1.5])
    with pytest.raises(ValueError):
        register_b1_per_module(eng, "_badmod", {"layers.99.mlp": [d]}, [1.0])
    m0 = sorted(eng._b1_write_modules)[0]
    register_b1_per_module(eng, "_pm_over", {m0: [d]}, {m0: [1.2]}, allow_over=True)    # fidelity arm (audit M1(a))
    with pytest.raises(ValueError):
        register_b1_per_module(eng, "_pm_over3", {m0: [d]}, {m0: [3.5]}, allow_over=True)


def test_hooks_run_before_taps_and_reset(eng):
    from runb1.hooks import register_b1
    d = rand_dir(eng.D, 14)
    register_b1(eng, "_tapchk", [d], [1.0])
    s = seqs_of(eng)[:1]
    with eng.arms.use("_tapchk"):
        r = eng.forward(s, tap=("project", {2: d.reshape(-1, 1)}))
    assert float(r.taps[2].abs().max()) < 1e-4                   # the tap sees the post-ablation stream
    assert eng.arms.state is None
