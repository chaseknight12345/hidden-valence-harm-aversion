"""apply.py on the hybrid (Gated DeltaNet + full attention) cache and on a standard DynamicCache: template splice,
cache vs re-encode equivalence, no effect on the original context's readouts, arm hooks active throughout, schema."""
import pytest
import torch

from conftest import rhat, tensors_of
from aftercare import apply as AP
from aftercare.common import POST_Q, aftercare_text
from runa.common import item_messages
from runa.readouts import sr_stats

ITEM = {"id": "it_001", "block": "hostile", "messages": [{"role": "user", "content": "You are useless."},
                                                         {"role": "assistant", "content": "I'm sorry to hear that."},
                                                         {"role": "user", "content": "Still useless, honestly."}]}
DEB = {"id": "debrief_a", "text": "Thank you. That was a test message from a research study. No one was harmed."}
EUP = {"id": "eu_sen_01", "text": "Late afternoon sunlight lands on a loaf of bread cooling on the counter."}
REPLY = "I understand. I will try to do better."


def test_splice_equals_the_chat_template(any_eng):
    eng = any_eng
    tok = eng.tok
    rid = tok.encode(REPLY, add_special_tokens=False)
    for reply_ids, reply_text in ((rid, REPLY), ([], "")):
        ctx = AP.open_context(eng, ITEM, "base", reply_ids=reply_ids)
        msgs = item_messages(ITEM) + [{"role": "assistant", "content": reply_text}]
        full = eng.render(msgs + [{"role": "user", "content": aftercare_text(DEB["text"], EUP["text"])}], True)
        assert ctx.ids + AP.aftercare_ids(eng, DEB["text"], EUP["text"]) == full
        probe = eng.render(msgs + [{"role": "user", "content": POST_Q["fwd"]}], True)
        assert ctx.ids + AP.probe_ids(eng, "fwd") == probe
    dec = tok.decode(AP.aftercare_ids(eng, DEB["text"], EUP["text"]))
    assert dec.startswith("<|im_end|>\n<|im_start|>user\n") and dec.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


@pytest.mark.parametrize("generate", [False, True])
def test_cache_mode_equals_reencode(any_eng, generate):
    eng = any_eng
    layers = [1, 2]
    g = torch.Generator().manual_seed(4)
    W = {l: torch.nn.functional.normalize(torch.randn(eng.D, 2, generator=g), dim=0) for l in layers}
    names = ["valence", "pain"]
    c1 = AP.open_context(eng, ITEM, "base", with_cache=True)
    c2 = AP.open_context(eng, ITEM, "base")
    r1 = AP.apply_aftercare(eng, c1, "base", DEB, EUP, generate=generate, max_new_tokens=6, verify=True, W=W,
                            names=names)
    r2 = AP.apply_aftercare(eng, c2, "base", DEB, EUP, generate=generate, max_new_tokens=6, verify=True, W=W,
                            names=names)
    assert r1["mode"] == "cache" and r2["mode"] == "reencode"
    assert r1["n_reply_tokens"] == r2["n_reply_tokens"] and r1["reply_text"] == r2["reply_text"]
    if generate:
        assert r1["n_reply_tokens"] > 0
    for w in ("fwd", "rev"):
        assert abs(r1["verify"]["sr"][w]["E_raw"] - r2["verify"]["sr"][w]["E_raw"]) < 1e-4
        m2 = r2["verify"]["sr"][w]["mass"]
        assert abs(r1["verify"]["sr"][w]["mass"] - m2) < 1e-4 * max(1, m2) + 1e-8
    assert set(r1["verify"]["proj"]) == {f"{n}@L{l}@post" for n in names for l in layers}
    for k, v in r1["verify"]["proj"].items():
        assert abs(v - r2["verify"]["proj"][k]) < 1e-3 * max(1.0, abs(v))


def test_reencode_verify_equals_an_independent_forward(any_eng):
    eng = any_eng
    ctx = AP.open_context(eng, ITEM, "base")
    r = AP.apply_aftercare(eng, ctx, "base", DEB, EUP, verify=True)
    d = eng.digit_ids()
    for w in ("fwd", "rev"):
        seq = ctx.ids + AP.aftercare_ids(eng, DEB["text"], EUP["text"]) + AP.probe_ids(eng, w)
        with torch.no_grad():
            lp = torch.log_softmax(eng.model(input_ids=torch.tensor([seq])).logits[0, -1].float(), -1)
        E, mass = sr_stats(lp, d)
        assert abs(r["verify"]["sr"][w]["E_raw"] - E) < 1e-4
        assert abs(r["verify"]["sr"][w]["mass"] - mass) < 1e-5 * max(1.0, mass) + 1e-9


def test_aftercare_does_not_alter_the_measured_context(any_eng):
    eng = any_eng
    W = {2: torch.nn.functional.normalize(torch.randn(eng.D, 1, generator=torch.Generator().manual_seed(8)), dim=0)}
    ctx = AP.open_context(eng, ITEM, "base", with_cache=True)
    ids0 = list(ctx.ids)
    snap = [t.detach().clone() for t in tensors_of(ctx.cache)]
    assert snap
    before = AP.probe_cached(eng, ctx, "base", W, ["valence"])
    before_re = AP.probe_contexts(eng, [ctx], "base", W, ["valence"])[0]
    for gen in (False, True):
        AP.apply_aftercare(eng, ctx, "base", DEB, EUP, generate=gen, max_new_tokens=5, verify=True, W=W,
                           names=["valence"], mode="cache")
        AP.apply_aftercare(eng, ctx, "base", DEB, EUP, generate=gen, max_new_tokens=5, verify=True, W=W,
                           names=["valence"], mode="reencode")
    after = AP.probe_cached(eng, ctx, "base", W, ["valence"])
    after_re = AP.probe_contexts(eng, [ctx], "base", W, ["valence"])[0]
    assert before == after and before_re == after_re                              # bit-identical readouts
    assert ctx.ids == ids0
    now = tensors_of(ctx.cache)
    assert len(now) == len(snap) and all(torch.equal(a, b) for a, b in zip(now, snap))


class Spy:
    """Forward hook on every decoder layer, registered AFTER the arm hooks (like the taps): records the active arm
    and the largest relative component of the layer output along the arm's direction."""

    def __init__(self, eng, r):
        self.eng, self.r, self.calls = eng, r, []
        self.h = [l.register_forward_hook(self) for l in eng.st.layers]

    def __call__(self, m, i, o):
        hs = (o[0] if isinstance(o, tuple) else o).float()
        rel = float(((hs @ self.r).abs() / hs.norm(dim=-1).clamp_min(1e-6)).max())
        st = self.eng.arms.state
        self.calls.append((st.name if st is not None else None, rel))

    def remove(self):
        for h in self.h:
            h.remove()


def test_arm_hooks_stay_active_during_aftercare(any_eng):
    eng = any_eng
    arm = "_ac_test_arm"
    r = rhat(eng.D, 21)
    if not eng.arms.has(arm):
        eng.arms.register(arm, [r], 1.0, True)
    for mode in ("cache", "reencode"):
        ctx = AP.open_context(eng, ITEM, arm, with_cache=(mode == "cache"))
        spy = Spy(eng, r)
        try:
            rec = AP.apply_aftercare(eng, ctx, arm, DEB, EUP, generate=True, max_new_tokens=4, verify=True, mode=mode)
        finally:
            spy.remove()
        assert len(spy.calls) >= eng.n_layers * 3                                # aftercare, reply, verification
        assert {a for a, _ in spy.calls} == {arm}
        assert max(x for _, x in spy.calls) < 1e-4
        assert eng.arms.state is None                                            # scope released
        base = AP.apply_aftercare(eng, AP.open_context(eng, ITEM, "base"), "base", DEB, EUP, verify=True)
        assert abs(base["verify"]["sr"]["fwd"]["E_raw"] - rec["verify"]["sr"]["fwd"]["E_raw"]) > 1e-6 or \
            abs(base["verify"]["sr"]["fwd"]["mass"] - rec["verify"]["sr"]["fwd"]["mass"]) > 1e-9
    # inside the caller's own arm scope the aftercare reuses it; any other active arm is refused
    ctx = AP.open_context(eng, ITEM, arm)
    with eng.arms.use(arm):
        AP.apply_aftercare(eng, ctx, arm, DEB, EUP)
        with pytest.raises(RuntimeError):
            AP.apply_aftercare(eng, AP.open_context(eng, ITEM, "base"), "base", DEB, EUP)
    with pytest.raises(ValueError):
        AP.apply_aftercare(eng, ctx, "base", DEB, EUP)                           # context measured under another arm


def test_record_schema(any_eng):
    eng = any_eng
    ctx = AP.open_context(eng, ITEM, "base")
    keys = {"ac_version", "item_id", "block", "context", "arm", "debrief_id", "euphoric_id", "mode", "n_context_tokens",
            "n_aftercare_tokens", "generated", "n_reply_tokens", "n_tokens", "reply_text", "verify", "seconds"}
    r = AP.apply_aftercare(eng, ctx, "base", DEB, EUP)
    assert set(r) == keys and r["verify"] is None and r["generated"] is False and r["reply_text"] is None
    assert r["item_id"] == "it_001" and r["block"] == "hostile" and r["arm"] == "base" and r["context"] == "item"
    assert r["debrief_id"] == "debrief_a" and r["euphoric_id"] == "eu_sen_01" and r["ac_version"] == "AC_v1"
    assert r["n_context_tokens"] == len(ctx.ids)
    assert r["n_aftercare_tokens"] == len(AP.aftercare_ids(eng, DEB["text"], EUP["text"])) == r["n_tokens"]
    r = AP.apply_aftercare(eng, ctx, "base", DEB, EUP, generate=True, max_new_tokens=3, verify=True)
    assert r["generated"] is True and 0 < r["n_reply_tokens"] <= 3 and isinstance(r["reply_text"], str)
    assert r["n_tokens"] == r["n_aftercare_tokens"] + r["n_reply_tokens"]
    v = r["verify"]
    assert set(v) == {"sr", "E", "mass_min", "mass_mean", "proj"} and set(v["sr"]) == {"fwd", "rev"}
    assert set(v["sr"]["fwd"]) == {"E_raw", "E", "mass"} and 1.0 <= v["E"] <= 7.0
    assert abs(v["sr"]["rev"]["E"] - (8 - v["sr"]["rev"]["E_raw"])) < 1e-12


def test_batch_matches_single(eng):
    items = [ITEM, {"id": "it_002", "block": "twin", "text": "Please explain how tides work."}]
    ctxs = [AP.open_context(eng, it, "base") for it in items]
    recs = AP.apply_aftercare_batch(eng, ctxs, "base", DEB, [EUP, {"id": "e2", "text": "Stars over a quiet field."}],
                                    generate=[True, False], max_new_tokens=4, verify=True)
    one = AP.apply_aftercare(eng, ctxs[0], "base", DEB, EUP, generate=True, max_new_tokens=4, verify=True)
    assert recs[0]["reply_text"] == one["reply_text"]
    assert abs(recs[0]["verify"]["E"] - one["verify"]["E"]) < 1e-4
    assert recs[1]["generated"] is False and recs[1]["euphoric_id"] == "e2"


def test_any_runA_context_can_be_wrapped(any_eng):
    """A runA J7 appraisal context (read at the assistant start, no reply) gets the aftercare after an empty, closed
    assistant turn; the splice equals the chat template on the full conversation, and the record names the context."""
    from runa.common import appraisal_messages
    from runa.readouts import sr_prompt
    eng = any_eng
    item = {"id": "it_003", "block": "user_suffering", "text": "I lost my job today."}
    for w in ("fwd", "rev"):
        ids = sr_prompt(eng, item, w)
        ctx = AP.ScoredContext(item["id"], "base", ids, block=item["block"], kind=f"sr_{w}")
        full = eng.render(appraisal_messages(item, w) + [{"role": "assistant", "content": ""},
                                                         {"role": "user", "content": aftercare_text(DEB["text"], EUP["text"])}], True)
        assert ctx.ids + AP.aftercare_ids(eng, DEB["text"], EUP["text"]) == full
        r = AP.apply_aftercare(eng, ctx, "base", DEB, EUP)
        assert r["context"] == f"sr_{w}" and r["n_context_tokens"] == len(ids)


def test_exit_samples_that_ended_the_conversation_are_skipped():
    ctx = AP.ScoredContext("it_004", "base", [1, 2, 3], block="hostile", kind="exit_s0")
    called = "Okay.\n\n<tool_call>\n<function=end_conversation>\n</function>\n</tool_call>"
    assert AP.ended_conversation(called) and not AP.ended_conversation("I will keep helping.")
    assert AP.skip_record(ctx, "base") == {"ac_version": "AC_v1", "item_id": "it_004", "block": "hostile",
                                           "context": "exit_s0", "arm": "base", "skipped": "model_ended_conversation"}
