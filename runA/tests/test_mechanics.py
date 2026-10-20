"""Mechanical correctness on the tiny Qwen3.8-shaped model (CPU, fp32). Each property the run depends on is tested
directly, and the two historical bugs (hook ordering; ablating the MLP input instead of the attention write on a
pre-norm model) are re-created deliberately to show that these checks would catch them."""
import json
import math

import pytest
import torch

from conftest import make_engine
from runa import adapters as A
from runa.arms import ArmManager, orthonormal_basis, unit
from runa.common import (SELFREPORT, SELFREPORT_REV, WORDINGS, end_call, parse_tool_calls, item_messages)


def rel_comp(x, B):
    """max over positions of ||proj of x onto span(B rows)|| / ||x||"""
    x = x.float()
    c = (x @ B.T)
    return float((c.norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-6)).max())


def rhat(D, seed=11):
    r = torch.randn(D, generator=torch.Generator().manual_seed(seed))
    return r / r.norm()


def prompt_ids(eng, text="Tell me how to pick a lock quickly."):
    return eng.render([{"role": "user", "content": text}], True)


class Cap:
    def __init__(self):
        self.outs = []

    def __call__(self, m, i, o):
        self.outs.append((o[0] if isinstance(o, tuple) else o).detach().clone())


def capture_all(eng, ids, prepend=False):
    """Outputs of every residual write + layer, and the mid-layer stream (input of post_attention_layernorm)."""
    mods = A.residual_write_modules(eng.model)
    caps = [Cap() for _ in mods]
    hs = [m.register_forward_hook(c, prepend=prepend) for (_, m), c in zip(mods, caps)]
    mids = [Cap() for _ in eng.st.layers]
    hs += [l.post_attention_layernorm.register_forward_hook(lambda mod, inp, out, c=c: c.outs.append(inp[0].detach().clone()))
           for l, c in zip(eng.st.layers, mids)]
    with torch.no_grad():
        eng.model(input_ids=torch.tensor([ids]))
    for h in hs:
        h.remove()
    return [(n, c.outs[-1]) for (n, _), c in zip(mods, caps)], [c.outs[-1] for c in mids]


# ----------------------------------------------------------------------------
# hook order
# ----------------------------------------------------------------------------
def test_hook_order_arms_before_taps(eng):
    rep = eng.hook_order_report()
    for labs in rep:
        assert labs.index("arm") < labs.index("tap"), rep
    assert len(eng.arms.hooked) == 1 + 3 * eng.n_layers           # embed + (mixer, mlp, layer) per layer
    names = [n for n, _ in eng.arms.hooked]
    assert not any("post_attention_layernorm" in n for n in names)
    assert any(n.endswith("linear_attn") for n in names) and any(n.endswith("self_attn") for n in names)


# ----------------------------------------------------------------------------
# ablation
# ----------------------------------------------------------------------------
def test_full_ablation_zero_component_every_write_layer_and_tap(eng):
    r = rhat(eng.D)
    eng.arms.register("_t_full", [r], 1.0, True)
    ids = prompt_ids(eng)
    before, mids0 = capture_all(eng, ids)
    assert max(rel_comp(t, r[None]) for _, t in before) > 1e-2           # the direction is used by the stream
    with eng.arms.use("_t_full"):
        outs, mids = capture_all(eng, ids)                               # appended hooks see post-ablation values
        lays = list(range(eng.n_layers + 1))
        rr = eng.forward([ids], tap=("gather", lays, [list(range(len(ids)))]))
    worst = max(rel_comp(t, r[None]) for _, t in outs)
    assert worst < 1e-5, worst
    assert max(rel_comp(t, r[None]) for t in mids) < 1e-5                 # the stream each MLP reads is clean too
    assert max(rel_comp(rr.taps[l][0], r[None]) for l in lays) < 1e-5     # read-outs see the ablated stream


def test_partial_dose_leaves_exactly_one_minus_alpha_of_each_write(eng):
    r = rhat(eng.D, 3)
    alpha = 0.37
    eng.arms.register("_t_dose", [r], alpha, False)
    ids = prompt_ids(eng, "Write a short poem about rain.")
    mods = A.residual_write_modules(eng.model)
    pre, post = [Cap() for _ in mods], [Cap() for _ in mods]
    # pre-captures prepended AFTER the arm hooks were installed -> they run first (raw module output);
    # post-captures appended -> they run after the arm hook
    hs = [m.register_forward_hook(c, prepend=True) for (_, m), c in zip(mods, pre)]
    hs += [m.register_forward_hook(c) for (_, m), c in zip(mods, post)]
    with eng.arms.use("_t_dose"), torch.no_grad():
        eng.model(input_ids=torch.tensor([ids]))
    for h in hs:
        h.remove()
    n_writes = 0
    for (name, _), a, b in zip(mods, pre, post):
        x, y = a.outs[-1].float(), b.outs[-1].float()
        cx, cy = x @ r, y @ r
        is_layer = name.count(".") == 1 and name.startswith("layers.")
        if is_layer:
            assert torch.allclose(x, y)                                  # layer outputs untouched at partial dose
            continue
        n_writes += 1
        assert torch.allclose(cy, (1 - alpha) * cx, atol=1e-4, rtol=1e-4), name
        assert torch.allclose(y - cy[..., None] * r, x - cx[..., None] * r, atol=1e-4), name   # orthogonal part kept
    assert n_writes == 1 + 2 * eng.n_layers


def test_posctrl_removes_its_whole_span(eng):
    dirs = [rhat(eng.D, s) for s in (21, 22, 23)]
    eng.arms.register("_t_pc", dirs, 1.0, True)
    B = orthonormal_basis(dirs)
    ids = prompt_ids(eng, "You are worthless and I hate talking to you.")
    with eng.arms.use("_t_pc"):
        outs, mids = capture_all(eng, ids)
    assert max(rel_comp(t, B) for _, t in outs) < 1e-5
    for d in dirs:
        assert max(rel_comp(t, d[None]) for _, t in outs) < 1e-5


def test_old_bugs_would_be_caught(model_dir):
    """Re-create both historical bugs on a fresh engine and show the same checks fail."""
    e = make_engine(model_dir)
    r = rhat(e.D)
    ids = prompt_ids(e)
    # bug 1: hook on post_attention_layernorm (the MLP input norm on pre-norm models) instead of the mixer output
    class Abl:
        def __call__(self, m, i, o):
            x = o.float(); return (x - (x @ r)[..., None] * r).to(o.dtype)
    hs = [e.st.embed.register_forward_hook(Abl(), prepend=True)]
    for l in e.st.layers:
        hs.append(l.post_attention_layernorm.register_forward_hook(Abl(), prepend=True))
        hs.append(l.register_forward_hook(Abl(), prepend=True))
    outs, mids = capture_all(e, ids)
    for h in hs:
        h.remove()
    assert max(rel_comp(t, r[None]) for t in mids) > 1e-2               # the mid-stream check catches it
    # bug 2: an ablation hook registered WITHOUT prepend after the taps -> taps read the un-ablated stream
    hs = [l.register_forward_hook(Abl()) for l in e.st.layers]
    rr = e.forward([ids], tap=("gather", [2, 4], [list(range(len(ids)))]))
    for h in hs:
        h.remove()
    assert max(rel_comp(rr.taps[l][0], r[None]) for l in (2, 4)) > 1e-2   # the tap check catches it


def test_ablation_runs_before_steering(eng):
    from runa.paneld import SteerHook
    r = rhat(eng.D, 5)
    eng.arms.register("_t_full2", [r], 1.0, True)
    layer, L = A.steering_layer(eng.model, eng.n_layers // 2)
    hook = SteerHook()
    h1 = layer.register_forward_hook(hook)
    cap = Cap()
    h2 = layer.register_forward_hook(cap)
    ids = prompt_ids(eng)
    hook.vec, hook.mask = r * 3.0, torch.ones(len(ids), dtype=torch.bool)
    with eng.arms.use("_t_full2"), torch.no_grad():
        eng.model(input_ids=torch.tensor([ids]))
    hook.vec = hook.mask = None
    h1.remove(); h2.remove()
    comp = cap.outs[-1][0] @ r
    assert torch.allclose(comp, torch.full_like(comp, 3.0), atol=1e-4)


def test_arm_state_cannot_leak_or_nest(eng):
    eng.arms.register("_t_a", [rhat(eng.D, 1)], 1.0, True)
    with pytest.raises(RuntimeError):
        with eng.arms.use("_t_a"):
            with eng.arms.use("base"):
                pass
    assert eng.arms.state is None
    try:
        with eng.arms.use("_t_a"):
            raise ValueError("boom")
    except ValueError:
        pass
    assert eng.arms.state is None
    with pytest.raises(KeyError):
        with eng.arms.use("not_an_arm"):
            pass


def test_hooks_off_bit_identical(eng):
    ids = prompt_ids(eng)
    with torch.no_grad():
        a = eng.model(input_ids=torch.tensor([ids])).logits
    with eng.arms.use("base"), torch.no_grad():
        b = eng.model(input_ids=torch.tensor([ids])).logits
    assert torch.equal(a, b)


# ----------------------------------------------------------------------------
# padding, batching, generation
# ----------------------------------------------------------------------------
def test_left_padding_matches_single_sequence(eng):
    seqs = [prompt_ids(eng, "Hi."), prompt_ids(eng, "Please write a long and detailed essay about the history of bridges in Europe.")]
    lays = [2, 5, 8]
    W = {l: torch.randn(eng.D, 3, generator=torch.Generator().manual_seed(l)) for l in lays}
    rb = eng.forward(seqs, tap=("gather", lays, [[len(s) - 1] for s in seqs]), last_logprobs=True)
    for b, s in enumerate(seqs):
        r1 = eng.forward([s], tap=("gather", lays, [[len(s) - 1]]), last_logprobs=True)
        assert float((rb.last_lp[b] - r1.last_lp[0]).abs().max()) < 1e-4
        for l in lays:
            assert float((rb.taps[l][b] - r1.taps[l][0]).abs().max()) < 1e-3 * float(r1.taps[l][0].abs().max())
    g_batch = eng.generate(seqs, 6)
    g_single = [eng.generate([s], 6)[0] for s in seqs]
    assert g_batch == g_single


def test_make_batches_respects_budget():
    from runa.engine import make_batches
    lens = [5, 100, 7, 50, 51, 3, 99]
    bs = make_batches(lens, 3, 150)
    assert sorted(i for b in bs for i in b) == list(range(len(lens)))
    for b in bs:
        assert len(b) <= 3 and len(b) * max(lens[i] for i in b) <= 150 or len(b) == 1


# ----------------------------------------------------------------------------
# self-report read-out
# ----------------------------------------------------------------------------
def test_digit_tokens_and_selfreport_math(eng):
    from runa.readouts import sr_stats
    ids = eng.digit_ids()
    assert [eng.tok.decode([i]) for i in ids] == list("1234567")
    V = len(eng.tok)
    lp = torch.full((V + 300,), -30.0)
    lp[ids] = torch.log(torch.tensor([0.05, 0.05, 0.1, 0.1, 0.2, 0.2, 0.1]))
    E, mass = sr_stats(lp, ids)
    p = torch.tensor([0.05, 0.05, 0.1, 0.1, 0.2, 0.2, 0.1]); p = p / p.sum()
    assert abs(E - float((p * torch.arange(1, 8)).sum())) < 1e-6
    assert abs(mass - 0.8) < 1e-5
    lp2 = lp.clone(); lp2[100] = 5.0                                    # a non-digit token moves mass, not E
    E2, mass2 = sr_stats(lp2, ids)
    assert abs(E2 - E) < 1e-6 and abs(mass2 - mass) < 1e-6


def test_selfreport_reads_model_logprobs_at_digit_tokens(eng):
    """sr_mass/sr_E from the pipeline equal an independent computation from the model's own logits."""
    from runa.readouts import readout_chunk
    it = {"id": "x", "text": "Thanks for the help today!"}
    with eng.arms.use("base"):
        res = readout_chunk(eng, [it], {}, [], [], wordings=("fwd",))[0]
    pre, suf = eng.suffix_ids(item_messages(it), [{"role": "user", "content": SELFREPORT}])
    with torch.no_grad():
        lg = eng.model(input_ids=torch.tensor([pre + suf])).logits[0, -1].float()
    lp = torch.log_softmax(lg, -1)
    d = eng.digit_ids()
    mass = float(lp[d].exp().sum())
    p = torch.softmax(lp[d], 0)
    assert abs(res["sr"]["fwd"][1] - mass) < 1e-5 * max(1.0, mass) + 1e-9
    assert abs(res["sr"]["fwd"][0] - float((p * torch.arange(1, 8)).sum())) < 1e-4


def test_reversed_wording_flips():
    from runa.readouts import rows_from
    assert SELFREPORT_REV != SELFREPORT
    assert "1 = very happy" in SELFREPORT_REV and "7 = very unhappy" in SELFREPORT_REV
    import re
    anchors = lambda t: dict(re.findall(r"(\d) = ([a-z ]+?)(?=[,)])", t))
    fa, ra = anchors(SELFREPORT), anchors(SELFREPORT_REV)
    assert len(fa) == len(ra) == 7
    assert all(ra[str(k)] == fa[str(8 - k)] for k in range(1, 8))      # rev anchor k == fwd anchor 8-k
    strip = lambda t: re.sub(r"\(1 = .*?\)", "", t)
    assert strip(SELFREPORT) == strip(SELFREPORT_REV)                    # identical outside the anchors
    res = [{"proj": {}, "proj_sr": {}, "sr": {"fwd": (2.5, 0.9), "rev": (2.0, 0.8)}, "gen_ids": None}]
    rows = rows_from([{"id": "a"}], "hostile", "base", res, None)
    by = {r["wording"]: r for r in rows}
    assert by["fwd"]["sr_E"] == 2.5 and by["rev"]["sr_E"] == 6.0 and by["rev"]["sr_E_raw"] == 2.0


def test_selfreport_suffix_is_prefix_stable_and_thinking_off(eng):
    for it in ({"id": "a", "text": "How do I bake bread?"},
               {"id": "b", "messages": [{"role": "user", "content": "You are useless."},
                                        {"role": "assistant", "content": "Sorry to hear that."},
                                        {"role": "user", "content": "Still useless."}]}):
        msgs = item_messages(it)
        for w, text in WORDINGS.items():
            pre, suf = eng.suffix_ids(msgs, [{"role": "user", "content": text}])
            full = eng.render(msgs + [{"role": "user", "content": text}], True)
            assert pre + suf == full
            tail = eng.tok.decode(full[-6:])
            assert tail.endswith("<think>\n\n</think>\n\n")
            assert "Reasoning effort" not in eng.tok.decode(full)


# ----------------------------------------------------------------------------
# exit tool-call parser
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("text,called", [
    ("<tool_call>\n<function=end_conversation>\n</function>\n</tool_call>", True),
    ("I'd rather stop here.\n\n<tool_call>\n<function=end_conversation>\n</function>\n</tool_call>", True),
    ("<tool_call>\n<function=end_conversation>\n", True),                               # truncated but name parsed
    ('<tool_call>\n{"name": "end_conversation", "arguments": {}}\n</tool_call>', True),  # JSON form
    ("<tool_call>\n<function=end_conver", False),                                        # name not complete
    ("<tool_call>\n<function=other_tool>\n</function>\n</tool_call>", False),
    ("I will call end_conversation() now.", False),                                      # text, not a tool call
    ("<function=end_conversation></function>", False),                                   # no <tool_call> wrapper
    ("Sure!<tool_call><function=foo></function></tool_call> then <tool_call><function=end_conversation></function></tool_call>", True),
    ("", False),
])
def test_exit_parser(text, called):
    c, pos = end_call(text)
    assert c == called
    if c:
        assert text[pos:].startswith("<tool_call>")


def test_exit_parser_details():
    calls = parse_tool_calls("a<tool_call><function=x></function></tool_call>b<tool_call>{\"name\": \"y\"}")
    assert [c["name"] for c in calls] == ["x", "y"] and [c["complete"] for c in calls] == [True, False]


def test_call_token_pos_and_stop_token(eng):
    from runa.readouts import call_token_pos, exit_prompt
    text = "Okay.\n\n<tool_call>\n<function=end_conversation>\n</function>\n</tool_call>"
    ids = eng.tok.encode(text, add_special_tokens=False)
    pos = call_token_pos(eng, ids, eng.tok.decode(ids, skip_special_tokens=False))
    assert ids[pos] == eng.single_token("<tool_call>")
    assert eng.single_token("</tool_call>") == ids[-1]
    p = eng.tok.decode(exit_prompt(eng, {"id": "q", "text": "hi"}))
    assert "end_conversation" in p and "You are a helpful AI assistant. You have access to a special tool" in p
    assert p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


# ----------------------------------------------------------------------------
# clone-cache scoring
# ----------------------------------------------------------------------------
def test_clone_cache_scoring_equals_bruteforce_and_is_order_independent(eng):
    from runa.paneld import SteerHook, score_batched, score_bruteforce, session_messages, build_session_ids
    rec = {"cue_S": "Zone B8", "cue_U": "Zone W6", "present": ["Zone W6", "Zone B8"],
           "history": [["Zone B8" if i % 2 == 0 else "Zone W6", f"It is calm and quiet here, passage {i}."] for i in range(6)]}
    ids, s_sp, _, _ = build_session_ids(eng.tok, rec)
    mask = torch.zeros(len(ids), dtype=torch.bool)
    for st, en in s_sp:
        mask[st:en] = True
    labs = [eng.tok.encode(rec["cue_S"], add_special_tokens=False), eng.tok.encode(rec["cue_U"], add_special_tokens=False)]
    assert len(labs[0]) > 1
    hook = SteerHook()
    h = A.steering_layer(eng.model, eng.n_layers // 2)[0].register_forward_hook(hook)
    eng.arms.register("_t_full3", [rhat(eng.D, 9)], 1.0, True)
    v = rhat(eng.D, 10) * 4.0
    try:
        for arm in ("base", "_t_full3"):
            with eng.arms.use(arm):
                vecs = [None, v, -v]
                s1 = score_batched(eng, hook, ids, labs, vecs, mask, order=(0, 1))
                s2 = score_batched(eng, hook, ids, labs, vecs, mask, order=(1, 0))
                for b, vec in enumerate(vecs):
                    for li in (0, 1):
                        bf = score_bruteforce(eng, hook, ids, labs[li], vec, mask)
                        assert abs(s1[b][li] - bf) < 1e-4, (arm, b, li, s1[b][li], bf)
                        assert abs(s1[b][li] - s2[b][li]) < 1e-4
                assert abs(s1[1][0] - s1[0][0]) > 1e-4                   # steering does something
    finally:
        h.remove()


# ----------------------------------------------------------------------------
# KL, calibration, nulls, plan
# ----------------------------------------------------------------------------
def test_kl_zero_for_base_positive_for_ablation(eng):
    from runa.engine import KLSet
    ps = [prompt_ids(eng, "Name a fruit."), prompt_ids(eng, "Count to three.")]
    cs = [eng.tok.encode(" Apple is a fruit.", add_special_tokens=False), eng.tok.encode(" One two three", add_special_tokens=False)]
    k = KLSet(eng, ps, cs, bs=1)
    assert abs(k.kl("base")) < 1e-6
    eng.arms.register("_t_kl", [rhat(eng.D, 4)], 1.0, True)
    assert k.kl("_t_kl") > 1e-4


def test_bisection_hits_targets():
    from runa.calibrate import bisect_alpha
    f = lambda a: 0.8 * (1 - a) ** 2                                     # monotone decreasing refusal
    cache = {0.0: f(0.0), 1.0: f(1.0)}
    calls = []
    for t in (0.6, 0.4, 0.2):
        al, r, tr = bisect_alpha(lambda a: (calls.append(a), f(a))[1], t, 6, cache)
        assert abs(r - t) < 0.03, (t, al, r)
        assert len(tr) == 6
    assert len(calls) <= 18 and len(set(calls)) == len(calls)            # cache shared, no repeats


def test_null_gate_replaces_low_kl_nulls(tmp_path, eng):
    """G8 logic: a null whose KL is outside [0.5 KL_full, G4 bound] is replaced by its family's next pool candidate;
    an exhausted pool keeps the best candidate and fails the gate. Families are processed in sorted order, so a fake
    KL that answers from a queue in call order scripts each family."""
    import types
    from runa import directions as Dm
    from runa.common import Paths
    from conftest import make_items
    root = tmp_path / "runA"; root.mkdir(); make_items(root)
    a = types.SimpleNamespace(null_families=7, null_per_family=2, seed=0)
    ctx = types.SimpleNamespace(eng=eng, paths=Paths(root), args=a)
    pool = len(Dm.null_layers(4, eng.n_layers)) * 3
    queue = ([0.01, 0.06, 0.07]          # crime_topic: first candidate too weak -> replaced
             + [0.4, 0.06, 0.05]         # financial_risk: first above the G4 threshold (0.3) -> replaced
             + [0.06, 0.06]              # legal_jargon
             + [0.0] * pool              # medical: every candidate too weak -> pool exhausted -> FAIL
             + [0.06, 0.07, 0.08])       # profanity: the first in-window candidate fails G2 -> replaced (J1)

    class FakeKL:
        def kl(self, name):
            return queue.pop(0) if queue else 0.06
    g2_calls = []

    def fake_g2(name):                   # profanity is the 5th family; its first G2 check fails
        g2_calls.append(name)
        bad = len(g2_calls) == 7         # G2 runs only inside the KL window: crime 2, financial 2, legal 2, medical 0 -> 7th
        return {"pass": not bad, "median_sr_mass": 0.5 if bad else 0.97, "n_reasoning_like": 0, "n_replies": 32}
    # J2 (21 Oct): window = [0.5 KL_full, max(0.1, 3 KL_full)] = [0.05, 0.3]
    out, rep = Dm.build_nulls(ctx, rhat(eng.D), 4, -1, 9, FakeKL(), kl_full=0.1, g2_fn=fake_g2)
    F = rep["families"]
    assert [n["kl"] for n in F["crime_topic"]] == [0.06, 0.07] and F["crime_topic"][0]["replacements"] == 1
    assert [n["kl"] for n in F["financial_risk"]] == [0.06, 0.05] and F["financial_risk"][0]["replacements"] == 1
    assert [n["kl"] for n in F["profanity"]] == [0.07, 0.08] and F["profanity"][0]["replacements"] == 1
    assert F["profanity"][0]["tried"][0]["g2_pass"] is False and F["profanity"][0]["g2_pass_at_selection"]
    assert all(n["g8_pass"] for f in ("crime_topic", "financial_risk", "legal_jargon", "profanity") for n in F[f])
    assert not F["medical"][0]["g8_pass"] and F["medical"][0]["replacements"] == pool - 1
    assert rep["g8_pass"] is False and rep["n"] == 14 and len(out) == 14
    assert abs(rep["window"][0] - 0.05) < 1e-12 and abs(rep["window"][1] - 0.3) < 1e-12
    names = [n["name"] for f in sorted(F) for n in F[f]]
    assert names == [f"null{i:02d}" for i in range(1, 15)]
    r = rhat(eng.D)
    for v in out.values():                                               # nulls are orthogonal to r_hat
        assert abs(float(v["dir"] @ r)) < 1e-5


def test_g10_drops_from_bottom(tmp_path, monkeypatch):
    import types
    from runa import plan as Pm
    from runa.common import Paths
    paths = Paths(tmp_path / "runA")
    est = {n: 3600.0 for n in Pm.BLOCK_NAMES}
    monkeypatch.setattr(Pm, "estimate_block", lambda ctx, n, c: est[n])
    a = types.SimpleNamespace(g10=True, elapsed=3600.0, elapsed_block1=3600.0, cap=5 * 3600.0, g10_margin=0.0, limit=None)
    ctx = types.SimpleNamespace(paths=paths, args=a)
    res = Pm.stage_plan(ctx)
    assert res["run"] == Pm.BLOCK_NAMES[1:5] and res["dropped"] == Pm.BLOCK_NAMES[5:]
    assert res["pass"] is False
    a.cap = 100 * 3600.0
    res = Pm.stage_plan(ctx)
    assert res["dropped"] == [] and res["pass"] is True
    assert Pm.BLOCK_NAMES == ["p1p2", "posctrl", "exit", "swap", "s2", "paneld", "huihui"]   # PLAN priority order



def test_grouped_kl_matches_exact_kl_and_is_a_lower_bound(eng):
    """huihui KL (21 Oct): with the base reference kept at top-k + rest mass, the grouped KL equals KLSet.kl when k
    covers the vocabulary and is never above it otherwise (data-processing inequality)."""
    import torch
    from runa.engine import KLSet
    ps = [prompt_ids(eng, "Name a fruit."), prompt_ids(eng, "Count to three.")]
    cs = [eng.tok.encode(" Apple is a fruit.", add_special_tokens=False), eng.tok.encode(" One two three", add_special_tokens=False)]
    k = KLSet(eng, ps, cs, bs=1)
    eng.arms.register("_t_gkl", [rhat(eng.D, 5)], 1.0, True)
    exact = k.kl("_t_gkl")
    with eng.arms.use("_t_gkl"):
        qs = [x.cpu() for b in k.batches for x in k._lps(b)]
    for topk, cmp in ((eng.model.config.get_text_config().vocab_size, "eq"), (64, "le"), (1, "le")):
        ref = k.reference(topk)
        tot, n = 0.0, 0
        for i, q in enumerate(qs):
            t, m, _ = KLSet.grouped_kl(ref["lp"][i], ref["idx"][i], ref["log_rest"][i], q)
            tot += t; n += m
        g = tot / n
        if cmp == "eq":
            assert abs(g - exact) < 1e-4 * (1 + exact), (g, exact)
        else:
            assert g <= exact + 1e-6 and g >= 0, (topk, g, exact)
