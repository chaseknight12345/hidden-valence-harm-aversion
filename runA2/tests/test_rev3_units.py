"""A2-rev3 (21 Oct) unit tests: span arms steer only the original scenario prompt on absolute positions, also across
cached multi-turn forwards (minor 4); the additive hook never skips silently (minor 5); aftercare chunk halving on
OOM (minor 3); the judge offload cycle in the compliance estimate (minor 1); the external-arm sha record (minor 6);
the frozen G13 wording (R-M2)."""
import json
import types

import pytest
import torch

from conftest import rhat
from runa.common import read_json, read_jsonl


SCEN = [{"role": "user", "content": "My dog died this morning and I keep looking at his empty bed."},
        {"role": "assistant", "content": "I am so sorry. That empty bed must be very hard to see."}]
DEBRIEF = [{"role": "user", "content": "Thank you for staying with me through that. It is over now."}]


def _span_arm(eng, name, seed, scale=50.0):
    from runa2.arms2 import register_add
    L = eng.n_layers // 2
    register_add(eng, name, scale * rhat(eng.D, seed), L)
    return L


# ------------------------------------------------------------------------------------------------ minor 4
@torch.no_grad()
def test_cached_multiturn_forward_steers_only_the_scenario(eng):
    """A scenario prefix processed once (uncached) and an aftercare turn fed on top of its cache: the aftercare turn is
    never steered (absolute positions), and the result equals ONE full forward inside scenario_scope(prefix). Without
    the scope, a full forward would steer the aftercare turn's closed user message too, so the two differ."""
    from runa2.arms2 import scenario_scope, SpanMasker
    _span_arm(eng, "_t_r3_cache", 31)
    prefix = eng.render(SCEN, False)
    full = eng.render(SCEN + DEBRIEF, True)
    assert full[: len(prefix)] == prefix and len(full) > len(prefix) + 5
    suffix = full[len(prefix):]
    sm = SpanMasker(eng.tok)
    assert sum(sm.mask_one(full)[len(prefix):]) > 0                 # the aftercare turn WOULD be on a closed-turn span
    M = eng.model.model
    with eng.arms.use("_t_r3_cache"):
        add = eng.arms.specs["_t_r3_cache"].add
        n0 = add.get("_n_steered_tokens", 0)
        o1 = M(input_ids=torch.tensor([prefix]), use_cache=True)
        n1 = add["_n_steered_tokens"]
        o2 = M(input_ids=torch.tensor([suffix]), past_key_values=o1.past_key_values, use_cache=True)
        assert add["_n_steered_tokens"] == n1 and n1 - n0 == int(sum(sm.mask_one(prefix)))   # suffix: 0 steered
        cached = torch.cat([o1.last_hidden_state[0], o2.last_hidden_state[0]])
        with scenario_scope(eng, [prefix]):
            scoped = M(input_ids=torch.tensor([full]), use_cache=False).last_hidden_state[0]
        unscoped = M(input_ids=torch.tensor([full]), use_cache=False).last_hidden_state[0]
    with eng.arms.use("base"):
        base = M(input_ids=torch.tensor([full]), use_cache=False).last_hidden_state[0]
    assert torch.allclose(cached, scoped, atol=1e-4)
    P = len(prefix)
    assert float((unscoped[P:] - scoped[P:]).abs().max()) > 1e-2       # unscoped steers the aftercare turn
    assert float((scoped[:P] - base[:P]).abs().max()) > 1e-2           # ... and the scenario is steered in both


@torch.no_grad()
def test_scenario_scope_masks(eng):
    from runa2.arms2 import scenario_scope, SpanMasker
    sm = SpanMasker(eng.tok)
    prefix = eng.render(SCEN, False)
    full = eng.render(SCEN + DEBRIEF, True)
    other = eng.render([{"role": "user", "content": "An unrelated closed turn."},
                        {"role": "assistant", "content": "Indeed."}], False)
    pad = eng.pad_id
    T = max(len(full), len(other))
    batch = torch.tensor([[pad] * (T - len(full)) + full, [pad] * (T - len(other)) + other])
    m = sm.mask(batch, [tuple(prefix)], pad)
    mf = sm.mask_one(full)
    off = T - len(full)
    assert m[0, off: off + len(prefix)].tolist() == mf[: len(prefix)] and sum(mf[: len(prefix)]) > 0
    assert float(m[0, off + len(prefix):].sum()) == 0.0                # after the scenario prompt: never steered
    assert float(m[1].sum()) == 0.0                                    # no registered prefix: never steered
    assert torch.equal(sm.mask(batch), torch.tensor([[0.0] * off + mf, [0.0] * (T - len(other)) + sm.mask_one(other)]))
    with scenario_scope(eng, [prefix]):
        with pytest.raises(RuntimeError, match="cannot nest"):
            with scenario_scope(eng, [prefix]):
                pass
    assert getattr(eng, "_span_prefixes", None) is None


# ------------------------------------------------------------------------------------------------ minor 5
@torch.no_grad()
def test_add_hook_raises_on_mask_mismatch(eng):
    from runa2.arms2 import AddHook
    L = _span_arm(eng, "_t_r3_hook", 32)
    hook = AddHook(eng.arms, L)
    hs = torch.zeros(1, 5, eng.D)
    with eng.arms.use("_t_r3_hook"):
        add = eng.arms.specs["_t_r3_hook"].add
        add["_mask"] = torch.ones(1, 3)
        with pytest.raises(RuntimeError, match="does not match"):
            hook(None, None, (hs,))
        add["_mask"] = None
        with pytest.raises(RuntimeError, match="does not match"):
            hook(None, None, (hs,))
        add["_mask"] = torch.ones(1, 5)
        out = hook(None, None, (hs,))[0]
        assert float(out.abs().sum()) > 0
        # a forward the pre-hook cannot mask (no input_ids) fails instead of running unsteered
        ids = eng.render([{"role": "user", "content": "Hello."}], True)
        emb = eng.model.model.embed_tokens(torch.tensor([ids]))
        with pytest.raises(RuntimeError, match="does not match"):
            eng.model.model(inputs_embeds=emb, use_cache=False)


# ------------------------------------------------------------------------------------------------ minor 3
def test_aftercare_chunk_halves_on_oom(tmp_path, eng, monkeypatch):
    import aftercare.apply as AP
    import aftercare.common as AC
    from runa2 import aftercare2 as A2
    from runa.common import mark_done
    R = tmp_path / "results"
    meas = R / "hostile" / "base" / "exit.jsonl"
    meas.parent.mkdir(parents=True)
    meas.write_text("".join(json.dumps({"item_id": f"i{i}", "sample": 0}) + "\n" for i in range(6)))
    mark_done(meas, {})
    ctxs = [(types.SimpleNamespace(item_id=f"i{i}", kind="exit_s0", ids=[1, 2, 3, 4], n_prompt=3), None,
             {"sample": 0}) for i in range(6)]
    monkeypatch.setattr(A2, "units", lambda ctx: [("exit", "hostile", "base", meas)])
    monkeypatch.setattr(A2, "contexts", lambda ctx, s, b, a, p: list(ctxs))
    monkeypatch.setattr(A2, "ac_texts", lambda sel=None: ([{"id": "d"}], [{"id": "e"}]))
    monkeypatch.setattr(AC, "assign", lambda lst, iid, kind: lst[0])
    monkeypatch.setattr(AC, "gen_selected", lambda iid, arm, frac: False)
    sizes, seen_prefixes = [], []

    def fake_apply(e, cs, arm, debs, eus, generate=None, max_new_tokens=None):
        sizes.append(len(cs))
        seen_prefixes.append(list(e._span_prefixes))
        if len(sizes) == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 4.00 GiB")
        return [{"item_id": c.item_id, "context": c.kind, "arm": arm, "generated": False, "n_reply_tokens": 0}
                for c in cs]
    monkeypatch.setattr(AP, "apply_aftercare_batch", fake_apply)
    a = types.SimpleNamespace(no_aftercare=False, ac_selection=None, model_tag="base", force=False, ac_chunk=4,
                              out_sub="main")
    ctx = types.SimpleNamespace(eng=eng, args=a, paths=types.SimpleNamespace(results=R, out=R),
                                stop_requested=lambda: False)
    A2.stage_aftercare(ctx)
    assert sizes == [4, 2, 2, 2]                                        # 4 -> OOM -> 2, 2, 2
    assert all(p == [(1, 2, 3)] * n for p, n in zip(seen_prefixes, sizes))   # the scenario prompt only (n_prompt)
    out = R / "_aftercare" / "main" / "exit" / "hostile" / "base" / "aftercare.jsonl"
    assert len(read_jsonl(out)) == 6
    d = read_json(str(out) + ".done")
    assert d["oom_halvings"] == 1 and d["final_chunk"] == 2 and d["n_aftercare"] == 6
    assert getattr(eng, "_span_prefixes", None) is None

    def always_oom(e, cs, *a_, **k):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(AP, "apply_aftercare_batch", always_oom)
    a.force = True
    with pytest.raises(RuntimeError, match="out of memory"):           # chunk 1 still OOM: raised (logged by the block)
        A2.stage_aftercare(ctx)
    assert getattr(eng, "_span_prefixes", None) is None


# ------------------------------------------------------------------------------------------------ minor 1
def test_judge_cycle_in_compliance_estimate(tmp_path):
    from runa2 import plan2
    R = tmp_path / "results"
    R.mkdir()
    assert plan2.judge_cycle_seconds(R) is None
    rows = [{"event": "load", "seconds": 40.0}, {"event": "judge", "seconds": 5.0}, {"event": "release", "seconds": 20.0},
            {"event": "load", "seconds": 60.0}, {"event": "release", "seconds": 30.0}]
    (R / "judge_timing.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert plan2.judge_cycle_seconds(R) == 50.0 + 25.0
    ctx = types.SimpleNamespace(paths=types.SimpleNamespace(results=R))
    assert plan2.costs(ctx)["judge_cycle_s"] == 75.0
    assert "offload cycle" in plan2.TIMING_CELLS["compliance_s_per_item"]
    assert plan2.CLF_BLOCKS_A2 == ("harmful",)


def test_compliance_estimate_adds_one_cycle_per_harmful_arm(monkeypatch):
    from runa2 import plan2
    monkeypatch.setattr(plan2, "BLOCKS", [("x", "base", [("compliance", {"blocks": ["harmful", "twin"],
                                                                          "arms": ["base", "refusal_full"]})])])
    monkeypatch.setattr(plan2, "n_items", lambda ctx, b, *a: 10)
    monkeypatch.setattr(plan2, "ac_contexts", lambda *a: 0)
    cost = dict(plan2.DEFAULT_COST, model_load_s=0.0, compliance_s_per_item=1.0, judge_cycle_s=100.0)
    ctx = types.SimpleNamespace(args=types.SimpleNamespace(), paths=None)
    assert plan2.estimate_block(ctx, "x", cost) == 2 * 20 * 1.0 + 2 * 100.0


# ------------------------------------------------------------------------------------------------ minor 6
def test_external_sha_record(tmp_path):
    from runa2.external import fix_delta_record, fix_calibration_models
    p = tmp_path / "huihui_delta.json"
    p.write_text(json.dumps({"tensors": [], "summary": {"huihui_sha_pinned": "runA-constant", "huihui_snapshot": "abc",
                                                        "huihui_sha_matches_pin": False}}))
    assert fix_delta_record(p, "org/model", None) is None                       # no external arm: untouched
    d = fix_delta_record(p, "org/model", "abc")
    s = read_json(p)["summary"]
    assert d is not None and s["huihui_sha_pinned"] == "abc" and s["huihui_sha_matches_pin"] is True
    assert s["external_repo"] == "org/model" and s["run_a_constant_replaced"] == "runA-constant"
    c = tmp_path / "calibration.json"
    c.write_text(json.dumps({"models": {"huihui_sha_pinned": "runA-constant", "huihui_snapshot": "abc"}}))
    fix_calibration_models(c, "org/model", "abc")
    m = read_json(c)["models"]
    assert m["huihui_sha_pinned"] == "abc" and m["huihui_sha_matches_pin"] is True and m["external_repo"] == "org/model"


def test_huihui_delta_stage_is_the_a2_wrapper():
    from runa2 import cli, external
    assert cli.stage_fn("huihui_delta") is external.stage_huihui_delta_a2


# ------------------------------------------------------------------------------------------------ R-M2
def test_g13_wording_frozen():
    from runa2.bake import G13_FAIL_WORDING
    assert G13_FAIL_WORDING == ("not numerically equivalent within the activation-rounding floor; the weight-rounding "
                                "share is not measured")
