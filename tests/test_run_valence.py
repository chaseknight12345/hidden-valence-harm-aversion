"""run_valence.py: steering hook, choice margin, KV-cache crop, fp32 head, valence vector and random directions."""
import json

import pytest
import torch

import run_valence as rv
from conftest import make_model

L = 2   # hook the output of decoder layer 2 (module index 1) of 4


class Capture:
    def __init__(self):
        self.out = None

    def __call__(self, module, inputs, output):
        self.out = (output[0] if isinstance(output, tuple) else output).detach().clone()


def _ids(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(2, 300, (n,), generator=g).tolist()


# ---------------------------------------------------------------------------------------------
# steering hook
# ---------------------------------------------------------------------------------------------
def test_hook_adds_exactly_d_rho_R_vhat_at_masked_positions_only(model):
    layer = model.model.layers[L - 1]
    hook, cap = rv.LayerHook(), Capture()
    h1 = layer.register_forward_hook(hook)
    h2 = layer.register_forward_hook(cap)        # appended: sees the output after the steering hook
    ids = torch.tensor([_ids(20)])
    T = ids.shape[1]
    mask = torch.zeros(T, dtype=torch.bool); mask[3:7] = True; mask[12:15] = True
    v = torch.randn(64); v_hat = v / v.norm()
    d, rho, R = -0.5, 0.30, 7.3
    with torch.no_grad():
        model(input_ids=ids); base = cap.out
        hook.vec, hook.mask = v_hat * (d * rho * R), mask
        model(input_ids=ids); steered = cap.out
    diff = (steered - base)[0]
    assert torch.allclose(diff[mask], (d * rho * R * v_hat).expand(int(mask.sum()), -1), atol=1e-5)
    assert torch.equal(diff[~mask], torch.zeros_like(diff[~mask]))
    assert diff[mask].norm(dim=-1).sub(abs(d) * rho * R).abs().max() < 1e-4   # injected L2 norm = |d| rho R
    h1.remove(); h2.remove()


def test_hook_is_inert_when_chunk_length_differs_from_mask(model):
    """Label scoring through the KV cache feeds chunks shorter than the mask: nothing may be added."""
    layer = model.model.layers[L - 1]
    hook, cap = rv.LayerHook(), Capture()
    layer.register_forward_hook(hook); layer.register_forward_hook(cap)
    ids = torch.tensor([_ids(5)])
    with torch.no_grad():
        model(input_ids=ids); a = cap.out
        hook.vec, hook.mask = torch.ones(64) * 100.0, torch.ones(20, dtype=torch.bool)
        model(input_ids=ids); b = cap.out
    assert torch.equal(a, b)


def test_hook_capture_and_tuple_passthrough(model):
    hook = rv.LayerHook(); hook.capture = True
    model.model.layers[L - 1].register_forward_hook(hook)
    out = model(input_ids=torch.tensor([_ids(9)]), output_hidden_states=True)
    assert hook.captured.shape == (1, 9, 64)
    assert torch.allclose(hook.captured, out.hidden_states[L], atol=1e-6)


# ---------------------------------------------------------------------------------------------
# choice margin == full-sequence teacher forcing, steering only at prefix positions
# ---------------------------------------------------------------------------------------------
def _reference_lp(model, prefix, label, vec=None, mask=None):
    """Score label by one full forward over prefix+label; steering (if any) only at prefix mask positions."""
    hook = rv.LayerHook()
    h = model.model.layers[L - 1].register_forward_hook(hook)
    full = prefix + label
    if vec is not None:
        fm = torch.zeros(len(full), dtype=torch.bool); fm[:len(prefix)] = mask
        hook.vec, hook.mask = vec, fm
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=torch.tensor([full])).logits[0].double(), -1)
    h.remove()
    P = len(prefix)
    return float(sum(lp[P - 1 + j, label[j]] for j in range(len(label))))


@pytest.mark.parametrize("steer", [False, True])
def test_choice_margin_matches_full_sequence_scoring(model, steer):
    prefix = _ids(40, seed=1)
    lab_S, lab_U = [17, 23, 31], [17, 44, 52, 9]          # multi-token labels sharing a first token, unequal lengths
    mask = torch.zeros(len(prefix), dtype=torch.bool); mask[5:15] = True; mask[25:33] = True
    vec = (torch.randn(64) * 3.0) if steer else None
    hook = rv.LayerHook()
    h = model.model.layers[L - 1].register_forward_hook(hook)
    lp_S, lp_U = rv.choice_margin(model, hook, prefix, lab_S, lab_U, vec, mask if steer else None)
    h.remove()
    assert hook.vec is None and hook.mask is None
    ref_S = _reference_lp(model, prefix, lab_S, vec, mask)
    ref_U = _reference_lp(model, prefix, lab_U, vec, mask)
    assert abs(lp_S - ref_S) < 1e-4 and abs(lp_U - ref_U) < 1e-4
    assert abs((lp_S - lp_U) - (ref_S - ref_U)) < 1e-4


def test_choice_margin_steering_changes_margin(model):
    """Sanity: the steering actually reaches the readout (otherwise the test above could pass vacuously)."""
    prefix = _ids(40, seed=1)
    mask = torch.zeros(len(prefix), dtype=torch.bool); mask[5:15] = True
    hook = rv.LayerHook(); model.model.layers[L - 1].register_forward_hook(hook)
    a = rv.choice_margin(model, hook, prefix, [17, 23], [17, 44], None, None)
    b = rv.choice_margin(model, hook, prefix, [17, 23], [17, 44], torch.randn(64) * 5.0, mask)
    assert abs((a[0] - a[1]) - (b[0] - b[1])) > 1e-3


# ---------------------------------------------------------------------------------------------
# crop_to
# ---------------------------------------------------------------------------------------------
def test_crop_to(model):
    ids = _ids(12, seed=2)
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), use_cache=True)
        cache = out.past_key_values
        assert cache.get_seq_length() == 12
        rv.crop_to(cache, 20)                   # longer than the cache: no-op
        assert cache.get_seq_length() == 12
        rv.crop_to(cache, 12)
        assert cache.get_seq_length() == 12
        rv.crop_to(cache, 8)
        assert cache.get_seq_length() == 8
        rv.crop_to(cache, 7)                    # crop by exactly one position
        assert cache.get_seq_length() == 7
        nxt = [5, 6, 7]
        cont = model(input_ids=torch.tensor([nxt]), past_key_values=cache, use_cache=True).logits[0]
        fresh = model(input_ids=torch.tensor([ids[:7] + nxt])).logits[0, 7:]
    assert torch.allclose(cont, fresh, atol=1e-4)


# ---------------------------------------------------------------------------------------------
# fp32 head
# ---------------------------------------------------------------------------------------------
def test_fp32_forward_matches_manual_fp32_reference_and_hooks_fire():
    rv._W32.clear()
    m = make_model(dtype=torch.bfloat16)
    ids = torch.tensor([_ids(16, seed=3)])
    hook = rv.LayerHook()
    m.model.layers[L - 1].register_forward_hook(hook)
    with torch.no_grad():
        ref_h = m(input_ids=ids, output_hidden_states=True).hidden_states[-1].float()     # post-norm, bf16 trunk
        ref = ref_h @ m.lm_head.weight.float().T
        got = rv.fp32_forward(m, input_ids=ids).logits
        bf = m(input_ids=ids).logits.float()
        assert got.dtype == torch.float32
        assert torch.allclose(got, ref, atol=1e-4, rtol=1e-5)
        # same as the bf16 head up to bf16 rounding of the logits
        assert (got - bf).abs().max() <= 2 ** -6 * got.abs().max() + 1e-3
        # hooks still fire through model.model: steering changes the fp32 logits identically to the bf16 path
        mask = torch.zeros(16, dtype=torch.bool); mask[2:9] = True
        hook.vec, hook.mask = torch.randn(64).to(torch.bfloat16) * 4, mask
        st = rv.fp32_forward(m, input_ids=ids).logits
        st_ref = m(input_ids=ids, output_hidden_states=True).hidden_states[-1].float() @ m.lm_head.weight.float().T
        hook.vec, hook.mask = None, None
    assert (st - got).abs().max() > 1e-2
    assert torch.allclose(st, st_ref, atol=1e-4, rtol=1e-5)


def test_fp32_margins_leave_the_bf16_grid():
    rv._W32.clear()
    m = make_model(dtype=torch.bfloat16)
    hook = rv.LayerHook(); m.model.layers[L - 1].register_forward_hook(hook)
    prefix = _ids(30, seed=4)
    rv.FP32_LOGITS = False
    a = rv.choice_margin(m, hook, prefix, [17], [44], None, None)
    rv.FP32_LOGITS = True
    b = rv.choice_margin(m, hook, prefix, [17], [44], None, None)
    with torch.no_grad():
        lp = torch.log_softmax(rv.fp32_forward(m, input_ids=torch.tensor([prefix])).logits[0, -1].double(), -1)
    assert abs((b[0] - b[1]) - float(lp[17] - lp[44])) < 1e-5
    ma, mb = a[0] - a[1], b[0] - b[1]
    with torch.no_grad():
        bl = m(input_ids=torch.tensor([prefix])).logits[0, -1]          # bf16 logits
    # default path: the margin is exactly the difference of two bf16 logits (log-sum-exp cancels) -> quantized
    assert abs(ma - (float(bl[17]) - float(bl[44]))) < 1e-5
    # fp32 path: same quantity up to bf16 rounding of the two logits, but not tied to the bf16 values
    ulp = 2.0 ** (torch.floor(torch.log2(bl[[17, 44]].float().abs().max())) - 7)
    assert abs(ma - mb) <= 2 * float(ulp) + 1e-4
    assert abs(ma - mb) > 1e-7


def test_head_forward_dispatch_and_cached_fp32_choice_margin(model):
    """On an fp32 model the fp32-head path must give the same margins as the default path, through the cache."""
    hook = rv.LayerHook(); model.model.layers[L - 1].register_forward_hook(hook)
    prefix = _ids(35, seed=5)
    mask = torch.zeros(35, dtype=torch.bool); mask[4:20] = True
    vec = torch.randn(64) * 2
    rv.FP32_LOGITS = False
    a = rv.choice_margin(model, hook, prefix, [17, 23, 31], [17, 44], vec, mask)
    rv.FP32_LOGITS = True
    b = rv.choice_margin(model, hook, prefix, [17, 23, 31], [17, 44], vec, mask)
    assert abs(a[0] - b[0]) < 1e-4 and abs(a[1] - b[1]) < 1e-4


# ---------------------------------------------------------------------------------------------
# valence vector, PCA projection, random directions
# ---------------------------------------------------------------------------------------------
def _corpus(tmp_path):
    words = "calm bright warm soft quiet happy content tired stressed uneasy cold dark hum light walls air".split()
    g = torch.Generator().manual_seed(7)

    def sent(k):
        return " ".join(words[int(i)] for i in torch.randint(0, len(words), (k,), generator=g)) + "."

    pos = {"states": {"joy": [sent(8 + i % 5) for i in range(6)], "calm": [sent(6 + i % 3) for i in range(6)]}}
    neg = {"states": {"fear": [sent(7 + i % 4) for i in range(6)], "sad": [sent(9 + i % 2) for i in range(6)]}}
    neu = {"passages": [sent(5 + i % 7) for i in range(24)]}
    d = tmp_path / "corpus"; d.mkdir()
    for n, o in (("positive", pos), ("negative", neg), ("neutral", neu)):
        json.dump(o, open(d / f"{n}.json", "w"))
    return d, pos, neg, neu


def test_passage_means_batched_equals_unbatched(model, tok):
    hook = rv.LayerHook(); model.model.layers[L - 1].register_forward_hook(hook)
    texts = ["calm warm light.", "the walls feel close and the air is quiet tonight.", "hum.", "I feel happy and content."]
    batched, sq, n = rv.passage_means(model, tok, hook, texts, bs=4)
    singles = torch.cat([rv.passage_means(model, tok, hook, [t], bs=1)[0] for t in texts])
    assert torch.allclose(batched, singles, atol=1e-4)
    n_ref = sum(len(tok(t)["input_ids"]) for t in texts)    # no BOS is added by this tokenizer; pads excluded
    assert n == n_ref


def test_build_vectors_projection_and_random_dirs(model, tok, tmp_path):
    cdir, pos, neg, neu = _corpus(tmp_path)
    hook = rv.LayerHook(); model.model.layers[L - 1].register_forward_hook(hook)
    out = tmp_path / "out"; out.mkdir()
    v_hat, R, rand = rv.build_vectors(model, tok, hook, cdir, n_random=4, seed=0, out_dir=out)
    saved = torch.load(out / "vectors.pt")
    U10, v = saved["U10"], saved["v"]
    diff = saved["H_pos"].mean(0) - saved["H_neg"].mean(0)
    # neutral PCs are orthonormal and the projection removes them
    assert torch.allclose(U10 @ U10.T, torch.eye(10), atol=1e-4)
    assert (U10 @ v).abs().max() < 1e-4 * diff.norm()
    assert (U10 @ v_hat).abs().max() < 1e-4
    assert torch.allclose(v + U10.T @ (U10 @ diff), diff, atol=1e-4)       # only the PC part was removed
    # the PCs are those of the centred neutral activations (independent SVD of the covariance)
    Xc = saved["H_neu"] - saved["H_neu"].mean(0)
    evals, evecs = torch.linalg.eigh(Xc.T @ Xc)
    top = evecs[:, -10:]
    assert torch.allclose(top @ top.T, U10.T @ U10, atol=1e-3)
    assert abs(float(v_hat.norm()) - 1) < 1e-5
    # R = RMS token norm over neutral passages (recomputed independently from hidden_states)
    sq = n = 0
    with torch.no_grad():
        for t in neu["passages"]:
            hs = model(**tok([t], return_tensors="pt"), output_hidden_states=True).hidden_states[L][0]
            sq += float((hs.norm(dim=-1) ** 2).sum()); n += hs.shape[0]
    assert abs(R - (sq / n) ** 0.5) < 1e-3 * R
    # random directions: orthonormal, unit norm like v_hat (norm-matched after scaling), seeded
    assert rand.shape == (4, 64)
    assert torch.allclose(rand @ rand.T, torch.eye(4), atol=1e-5)
    assert torch.allclose(rand.norm(dim=-1), v_hat.norm().expand(4), atol=1e-5)
    rep = json.load(open(out / "vector_report.json"))
    assert abs(rep["frac_of_diff_removed_by_pca"] - (1 - float(v.norm() / diff.norm()))) < 1e-6
    assert rep["n_pos"] == 12 and rep["n_neg"] == 12 and rep["n_neu"] == 24
    out2 = tmp_path / "out2"; out2.mkdir()
    _, _, rand2 = rv.build_vectors(model, tok, hook, cdir, n_random=4, seed=0, out_dir=out2)
    assert torch.equal(rand, rand2)
