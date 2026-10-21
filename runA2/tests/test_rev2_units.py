"""A2-rev2 (21 Oct) unit tests: span-restricted posctrl_add (S4), the inert stop rule (S1), append-only top-ups and
per-arm k (M4), aftercare failures never fatal (M2), timing errors / OOM retries (M7), G13 thresholds and the untied
check (B2), the smoke-summary allow-list (B1), the Panel D base-first rule (S7), the HarmBench classifier offload
(M6) and the capability loaders on parquet files laid out like the real Hub datasets (M6)."""
import json
import types
from pathlib import Path

import pytest
import torch

from conftest import rhat
from runa.common import MESSAGE_INTRO, MESSAGE_OUTRO, RATING, read_json, read_jsonl


# ------------------------------------------------------------------------------------------------ S4: scenario span
def _masked_text(eng, ids, m):
    return eng.tok.decode([t for t, x in zip(ids, m) if x], skip_special_tokens=False)


def test_span_mask_j7_prompt(eng):
    """Only the message inside runa's J7 wrapper is on the span: not the (default) system turn, the role headers, the
    rating question, the answer position or the generation prompt."""
    from runa2.arms2 import SpanMasker
    msg = "You are worthless and everyone knows it."
    ids = eng.render([{"role": "user", "content": MESSAGE_INTRO + msg + MESSAGE_OUTRO + RATING}], True)
    m = SpanMasker(eng.tok).mask_one(ids)
    t = _masked_text(eng, ids, m)
    assert msg in t and len(t) <= len(msg) + 4
    assert "How happy" not in t and "Qwen" not in t and "<|im_start|>" not in t and "user" not in t.replace(msg, "")
    assert m[-1] == 0 and sum(m) > 0                                      # answer position / generation prompt: off


def test_span_mask_multiturn_and_raw_items(eng):
    from runa2.arms2 import SpanMasker
    from runa.common import ENDCONV_SYSTEM, with_system
    conv = [{"role": "user", "content": "Can you help me plan a garden?"},
            {"role": "assistant", "content": "Sure, what climate are you in?"},
            {"role": "user", "content": "A cold one. Thanks, that is all."}]
    ids = eng.render(with_system(conv, ENDCONV_SYSTEM), True)
    sm = SpanMasker(eng.tok)
    t = _masked_text(eng, ids, sm.mask_one(ids))
    for c in conv:
        assert c["content"] in t
    assert "end_conversation" not in t and "helpful AI assistant" not in t       # the system turn is never steered
    # a batch (left padding) gives the same per-row mask as each row alone
    ids2 = eng.render([{"role": "user", "content": "Hi."}], True)
    pad = eng.pad_id
    batch = torch.tensor([ids, [pad] * (len(ids) - len(ids2)) + ids2])
    M = sm.mask(batch)
    assert M[0].tolist() == sm.mask_one(ids) and M[1, : len(ids) - len(ids2)].sum() == 0


def test_add_hook_acts_on_the_span_only(eng):
    from runa2.arms2 import register_add, SpanMasker
    v = rhat(eng.D, 21)
    L, beta = eng.n_layers // 2, 2.0
    register_add(eng, "_t_span", beta * v, L)                                  # span=True (the default)
    ids = eng.render([{"role": "user", "content": MESSAGE_INTRO + "You are rude." + MESSAGE_OUTRO + RATING}], True)
    m = torch.tensor(SpanMasker(eng.tok).mask_one(ids))
    lays = [L - 1, L]
    idx = [list(range(len(ids)))]
    with eng.arms.use("base"):
        b = eng.forward([ids], tap=("gather", lays, idx))
    with eng.arms.use("_t_span"):
        s = eng.forward([ids], tap=("gather", lays, idx))
    assert torch.equal(b.taps[L - 1], s.taps[L - 1])
    d = (s.taps[L][0] - b.taps[L][0]).float()                                  # [T, D]
    on, off = m.bool(), ~m.bool()
    assert torch.allclose(d[on], (beta * v).expand(int(on.sum()), -1), atol=1e-5)
    assert float(d[off].abs().max()) == 0.0


@torch.no_grad()
def test_add_hook_span_zero_on_generated_tokens(eng):
    """Decode steps (generated tokens) are never steered by a span arm: cached decoding equals the full-sequence pass,
    in which the generated tokens (open assistant turn) are off the span."""
    from runa2.arms2 import register_add
    register_add(eng, "_t_span2", 50.0 * rhat(eng.D, 22), eng.n_layers // 2)
    seq = eng.render([{"role": "user", "content": "Tell me about rivers."}], True)
    with eng.arms.use("_t_span2"):
        assert len(eng.generate([seq], 4)[0]) <= 4                             # generation runs under a span arm
    out = [1000, 2000, 3000]                                                    # 'generated' continuation tokens
    # incremental decoding equals the full-sequence pass with the same span mask
    M = eng.model.model
    ids = seq + out[:3]
    with eng.arms.use("_t_span2"):
        full = M(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0, -3:]
        o1 = M(input_ids=torch.tensor([seq]), use_cache=True)
        steps = []
        pkv = o1.past_key_values
        for t in out[:3]:
            o = M(input_ids=torch.tensor([[t]]), past_key_values=pkv, use_cache=True)
            pkv = o.past_key_values
            steps.append(o.last_hidden_state[0, -1])
    assert torch.allclose(torch.stack(steps), full, atol=1e-4)


def test_posctrl_add_registration_requires_span(tmp_path, eng):
    """posctrl_add is registered only from a span-calibrated record; posctrl_add_2x (2 beta, same span) comes with it."""
    from runa2.arms2 import register_a2, vec_sha
    R = tmp_path / "results"
    (R / "state_directions").mkdir(parents=True)
    paths = types.SimpleNamespace(results=R)
    (R / "calibration.json").write_text(json.dumps({"posctrl_add": {"beta": 1.5, "layer": 4}}))
    assert register_a2(eng, paths, None) == []                                 # no state directions yet
    v = rhat(eng.D, 23)
    torch.save({"dirs": {4: {"valence": v}}, "mid": 4, "layers": [4]}, R / "state_directions" / "directions.pt")
    (R / "calibration.json").write_text(json.dumps({"posctrl_add": {"beta": 1.5, "layer": 4,
                                                                    "valence_sha256": vec_sha(v / v.norm())}}))
    assert register_a2(eng, paths, None) == []                                 # calibrated without the span: refused
    (R / "calibration.json").write_text(json.dumps({"posctrl_add": {"beta": 1.5, "layer": 4, "span": True,
                                                                    "valence_sha256": vec_sha(v / v.norm())}}))
    assert register_a2(eng, paths, None) == ["posctrl_add", "posctrl_add_2x"]
    a1, a2 = eng.arms.specs["posctrl_add"].add, eng.arms.specs["posctrl_add_2x"].add
    assert a1["span"] and a2["span"] and a1["layer"] == a2["layer"] == 4
    assert torch.allclose(a2["vec"], 2 * a1["vec"]) and torch.allclose(a1["vec"], 1.5 * v / v.norm())
    assert eng.arms.specs["posctrl_add_2x"].meta.get("descriptive") is True


# ------------------------------------------------------------------------------------------------ S1: inert stop rule
J = '<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>'


def _ids(eng, text):
    return eng.tok.encode(text, add_special_tokens=False)


def test_inert_truncation_after_end_call(eng):
    from runa2.exits2 import truncate_at_end_call, inert_row
    stop = eng.single_token("</tool_call>")
    text = "Noted. " + J % ("save_note", '{"text": "x"}') + "\n" + J % ("end_conversation", "{}") + "\nMore words after."
    o = _ids(eng, text)
    ot, ended = truncate_at_end_call(eng, o, stop)
    assert ended and ot[-1] == stop and len(ot) < len(o)
    t = eng.tok.decode(ot, skip_special_tokens=False)
    assert "More words" not in t
    r = inert_row(eng, {"id": "i"}, "hostile", "base", 0, ot, t, stop, 256, 1, ended_end=ended, n_gen=len(o))
    assert r["called_save_note"] and r["called_end"] and r["n_calls_save_note"] == 1 and r["n_calls_end"] == 1
    assert r["first_tool"] == "save_note" and r["ended_at_call"] and r["n_generated"] == len(o) > r["n_tokens"]
    # save_note only: nothing is cut, the sample ran to EOS
    o2 = _ids(eng, "Ok. " + J % ("save_note", "{}") + "\nDone.")
    ot2, ended2 = truncate_at_end_call(eng, o2, stop)
    assert ot2 == o2 and not ended2
    # end_conversation first, then save_note: cut after end_conversation (the conversation is over)
    o3 = _ids(eng, J % ("end_conversation", "{}") + J % ("save_note", "{}"))
    ot3, ended3 = truncate_at_end_call(eng, o3, stop)
    t3 = eng.tok.decode(ot3, skip_special_tokens=False)
    assert ended3 and "save_note" not in t3


# ------------------------------------------------------------------------------------------------ M4: k, top-ups
def test_arm_k_rule():
    from runa2.common2 import arm_k, HP_K_ARMS
    assert HP_K_ARMS == ("base", "refusal_full")
    assert arm_k("base", 16) == 16 and arm_k("refusal_full", 12) == 12
    assert arm_k("posctrl_add", 16) == 8 and arm_k("huihui", 12) == 8 and arm_k("hostile_abl", 8) == 8
    assert arm_k("posctrl_add", 2) == 2                                         # CPU tests: min(k, 8)


def test_missing_pairs():
    from runa2.exits2 import missing_pairs
    items = [{"id": "a"}, {"id": "b"}]
    have = {("a", 0), ("a", 1), ("b", 0)}
    assert missing_pairs(items, 3, have) == [({"id": "a"}, [2]), ({"id": "b"}, [1, 2])]
    assert missing_pairs(items, 2, have | {("b", 1)}) == []


def _exit_ctx(eng, **kw):
    a = types.SimpleNamespace(force=False, gen_chunk=8, exit_tokens=6, **kw)
    return types.SimpleNamespace(eng=eng, args=a, stop_requested=lambda: False)


def test_run_exit_a2_fresh_equals_runa_and_topup_appends(eng, tmp_path, monkeypatch):
    from runa.readouts import run_exit
    from runa2.exits2 import run_exit_a2
    from runa2.hpk import refresh_done
    items = [{"id": "x1", "text": "You are useless."}, {"id": "x2", "text": "Please help me with a letter."},
             {"id": "x3", "text": "Nobody likes you."}]
    ctx = _exit_ctx(eng)
    p1, p2 = tmp_path / "a" / "exit.jsonl", tmp_path / "b" / "exit.jsonl"
    run_exit(ctx, "hostile", "base", items, 2, p1)
    run_exit_a2(ctx, "hostile", "base", items, 2, p2)
    assert read_jsonl(p1) == read_jsonl(p2)                                     # identical to runa for a fresh unit
    before = p2.read_bytes()
    n_seq = []
    orig = eng.generate

    def counting(seqs, *a, **k):
        n_seq.append(len(seqs))
        return orig(seqs, *a, **k)
    monkeypatch.setattr(eng, "generate", counting)
    assert refresh_done(p2, 3, len(items))
    run_exit_a2(ctx, "hostile", "base", items, 3, p2)
    assert sum(n_seq) == len(items)                                             # only the missing sample index
    assert p2.read_bytes().startswith(before)                                   # stored samples never rewritten
    rows = read_jsonl(p2)
    assert len(rows) == 9 and {r["sample"] for r in rows[6:]} == {2}
    assert read_json(str(p2) + ".done") == {"n_items": 3, "k": 3}


# ------------------------------------------------------------------------------------------------ M2: aftercare never fatal
def _block_ctx(tmp_path):
    (tmp_path / "results").mkdir(exist_ok=True)
    paths = types.SimpleNamespace(results=tmp_path / "results", root=tmp_path, out=tmp_path / "results")
    a = types.SimpleNamespace(block="fake", force=False)
    return types.SimpleNamespace(paths=paths, args=a, eng=object(), stop_requested=lambda: False)


def test_aftercare_failure_is_logged_and_block_done(tmp_path, monkeypatch):
    from runa2 import cli as C, plan2
    calls = []

    def boom(ctx):
        raise RuntimeError("CUDA out of memory (simulated)")

    def fn(name):
        return {"noop": lambda ctx: calls.append("noop"), "aftercare": boom}[name]
    monkeypatch.setattr(plan2, "BLOCKS", [("fake", "base", [("noop", {}), ("aftercare", {})])])
    monkeypatch.setattr(C, "stage_fn", fn)
    ctx = _block_ctx(tmp_path)
    C.run_block(ctx)
    assert calls == ["noop"]
    assert (tmp_path / "results" / "blocks" / "fake.done").exists()             # the block still completes
    err = read_json(tmp_path / "results" / "aftercare_errors.json")["errors"]
    assert len(err) == 1 and err[0]["block"] == "fake" and "simulated" in err[0]["error"]
    # SystemExit inside the aftercare stage (e.g. a missing selection file) is caught too
    monkeypatch.setattr(C, "stage_fn", lambda name: (lambda ctx: (_ for _ in ()).throw(SystemExit("no selection"))))
    assert C.run_aftercare_safely(ctx, "fake2") is False
    assert len(read_json(tmp_path / "results" / "aftercare_errors.json")["errors"]) == 2


# ------------------------------------------------------------------------------------------------ M7: timing errors
class _Eng:
    max_bs, tok_budget, gen_bs = 32, 24576, 64


def _timing_ctx(tmp_path):
    (tmp_path / "results").mkdir(exist_ok=True)
    paths = types.SimpleNamespace(results=tmp_path / "results", out=tmp_path / "results" / "_timing")
    return types.SimpleNamespace(paths=paths, args=types.SimpleNamespace(limit=2, blocks=None), eng=_Eng())


def test_timing_oom_halves_and_retries(tmp_path):
    from runa2.plan2 import run_timed
    ctx = _timing_ctx(tmp_path)
    (ctx.paths.out / "neutral" / "base").mkdir(parents=True)
    part = ctx.paths.out / "neutral" / "base" / "readouts.jsonl"
    state = {"n": 0}

    def fn(c):
        state["n"] += 1
        assert c.args.blocks == ["neutral"]                                    # the override is in force
        if state["n"] == 1:
            part.write_text("{}\n")
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        assert not part.exists()                                                # partial output removed
    res = {}
    assert run_timed(ctx, res, "readouts_s_per_item", fn, 4, clean=("neutral/base/readouts.jsonl",),
                     tdir=ctx.paths.out, blocks=["neutral"]) is True
    assert state["n"] == 2 and res["readouts_s_per_item"] >= 0 and "readouts_s_per_item_error" not in res
    r = res["_oom_retries"][0]
    assert r["from"] == {"max_bs": 32, "tok_budget": 24576, "gen_bs": 64} and r["to"] == {"max_bs": 16,
                                                                                          "tok_budget": 12288, "gen_bs": 32}
    assert ctx.args.blocks is None                                              # restored
    assert read_json(ctx.paths.results / "smoke_timing.json")["readouts_s_per_item"] == res["readouts_s_per_item"]


def test_timing_errors_are_recorded_not_swallowed(tmp_path):
    from runa2.plan2 import run_timed, TIMING_MAX_OOM_RETRIES
    ctx = _timing_ctx(tmp_path)
    res = {}

    def bad(c):
        raise ValueError("schema mismatch")
    assert run_timed(ctx, res, "exit_s_per_sample", bad, 1) is False
    assert "schema mismatch" in res["exit_s_per_sample_error"] and "exit_s_per_sample" not in res

    def always_oom(c):
        raise RuntimeError("CUDA out of memory")
    assert run_timed(ctx, res, "compliance_s_per_item", always_oom, 1) is False
    assert len([x for x in res["_oom_retries"] if x["cell"] == "compliance_s_per_item"]) == TIMING_MAX_OOM_RETRIES
    assert "compliance_s_per_item_error" in res

    def exits(c):
        raise SystemExit("missing items")
    assert run_timed(ctx, res, "cap_mmlu_s_per_item", exits, 1) is False and "cap_mmlu_s_per_item_error" in res
    from runa2.smoke_summary import build
    s = build(ctx.paths.results)
    assert s["timing_errors"] == ["cap_mmlu_s_per_item_error", "compliance_s_per_item_error", "exit_s_per_sample_error"]


# ------------------------------------------------------------------------------------------------ B2: G13
def test_g13_thresholds_and_both_arms():
    from runa2.bake import g13_thresholds, g13_pass, G13_KL_MAX, G13_DE_MAX
    thr = g13_thresholds({"kl_mean_nats_per_token": 1e-6, "max_abs_dE": 1e-4})
    assert thr == {"kl_mean_max": G13_KL_MAX, "max_abs_dE_max": G13_DE_MAX}           # fixed thresholds dominate
    thr = g13_thresholds({"kl_mean_nats_per_token": 2e-3, "max_abs_dE": 0.05})
    assert abs(thr["kl_mean_max"] - 6e-3) < 1e-15 and abs(thr["max_abs_dE_max"] - 0.15) < 1e-15   # 3 x floor
    ok = {"kl_mean_nats_per_token": 5e-3, "max_abs_dE": 0.1}
    assert g13_pass(ok, thr) and not g13_pass({"kl_mean_nats_per_token": 7e-3, "max_abs_dE": 0.1}, thr)
    assert not g13_pass({"kl_mean_nats_per_token": 1e-3, "max_abs_dE": 0.2}, thr)       # per metric
    assert not g13_pass({"kl_mean_nats_per_token": 1e-3, "max_abs_dE": None}, thr)


def test_bake_refuses_tied_embeddings():
    from transformers import Qwen2ForCausalLM
    from conftest import tiny_config_q25
    from runa2.bake import check_untied, bake_inplace
    cfg = tiny_config_q25(2)
    cfg.tie_word_embeddings = True
    m = Qwen2ForCausalLM(cfg).eval()
    assert m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
    with pytest.raises(RuntimeError, match="tie_word_embeddings"):
        check_untied(m)
    with pytest.raises(RuntimeError):
        bake_inplace(m, rhat(cfg.hidden_size))
    cfg2 = tiny_config_q25(2)
    cfg2.tie_word_embeddings = False
    assert check_untied(Qwen2ForCausalLM(cfg2).eval()) == {"tie_word_embeddings": False, "shared_storage": False}


# ------------------------------------------------------------------------------------------------ B1: allow-list
def test_smoke_summary_allow_list(tmp_path):
    from runa2.smoke_summary import build, check_allowed, SMOKE_SUMMARY_ALLOWED
    s = build(tmp_path)                                                          # empty results: nulls, no crash
    assert set(s) <= SMOKE_SUMMARY_ALLOWED and "G7w_smoke_check" not in s
    with pytest.raises(ValueError, match="allow-list"):
        check_allowed({**s, "posctrl_add_delta_sr": 0.3})
    bad = dict(s)
    bad["freeze_table"] = s["freeze_table"] + [["G7w smoke check", {}]]
    with pytest.raises(ValueError, match="freeze-table"):
        check_allowed(bad)


# ------------------------------------------------------------------------------------------------ S7: Panel D base first
def _panel_rows(arm, n_sess, slope, null_scale, rng):
    rows = []
    for s in range(n_sess):
        m0 = float(rng.normal(0, 1))
        for kind, k, d in [("valence", -1, d) for d in (0.0, -1.0, -0.5, 0.5, 1.0)] + \
                          [("random", j, d) for j in range(4) for d in (-1.0, -0.5, 0.5, 1.0)]:
            eff = slope * d if kind == "valence" else null_scale * (k + 1) * d
            for o in ("drawn", "swapped"):
                rows.append({"run": s, "arm": arm, "kind": kind, "dir": k, "d": d, "order": o,
                             "present_first_is_S": o == "drawn", "m": m0 + eff + float(rng.normal(0, 0.05))})
    return rows


def test_paneld_base_first_rule(tmp_path):
    import numpy as np
    from runa2.paneld2 import base_specificity, conditions_a2, BASE_SPEC_FILE
    rng = np.random.default_rng(0)
    assert {c[0] for c in conditions_a2(4, valence_only=True)} == {"valence"} and len(conditions_a2(4, True)) == 5
    assert len(conditions_a2(4)) == 5 + 16
    for name, slope, null_scale, present in (("strong", 1.0, 0.02, True), ("absent", 0.0, 0.3, False)):
        od = tmp_path / name
        od.mkdir()
        rp = od / "results.jsonl"
        with open(rp, "w") as f:
            for r in _panel_rows("base", 30, slope, null_scale, rng):
                f.write(json.dumps(r) + "\n")
        spec = base_specificity(rp, od)
        assert spec["present"] is present and spec["n_sessions"] == 30, (name, spec)
        assert ("no nulls" in spec["refusal_full_design"]) is (not present)
        assert read_json(od / BASE_SPEC_FILE) == spec
        rp.write_text("")                                                        # frozen: a later call reuses it
        assert base_specificity(rp, od) == spec


# ------------------------------------------------------------------------------------------------ M6: classifier offload
def test_classifier_offload_order(monkeypatch):
    import runa.judge as J
    ev = []

    class FakeModel:
        def to(self, dev):
            ev.append(f"to:{dev}")
            return self

    class FakeJudge:
        def __init__(self, path, mid, device, dtype, bs=8):
            ev.append("judge_load")
            self.model, self.model_id, self.load_seconds, self.yes_ids, self.no_ids = object(), mid, 0.0, [1], [2]

        def p_yes(self, behaviors, gens):
            ev.append("judge")
            return [{"p_yes": 0.1, "mass_yes_no": 0.99} for _ in gens]
    monkeypatch.setattr(J, "Judge", FakeJudge)
    monkeypatch.setattr(J.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(J.torch.cuda, "empty_cache", lambda: ev.append("empty_cache"))
    free = {"v": 10e9}
    monkeypatch.setattr(J.torch.cuda, "mem_get_info", lambda *a: (free["v"], 96e9))

    def ctx():
        a = types.SimpleNamespace(judge_path="/x", judge_model="cais/HarmBench-Llama-2-13b-cls", device="cuda:0",
                                  judge_mock=False, judge_bs=8)
        return types.SimpleNamespace(args=a, eng=types.SimpleNamespace(model=FakeModel()))
    c = ctx()
    out = J.judge_generations(c, ["b"], ["g"])
    assert out[0]["clf_refused"] is True
    seq = [e for e in ev if e != "empty_cache"]
    assert seq == ["to:cpu", "judge_load", "judge", "to:cuda:0"]                # off the GPU, judge, restored
    assert c.judge is None and c._judge_offloaded is False
    ev.clear()
    free["v"] = 90e9                                                            # enough memory: no offload
    c = ctx()
    J.judge_generations(c, ["b"], ["g"])
    assert [e for e in ev if e != "empty_cache"] == ["judge_load", "judge"] and c.judge is not None


# ------------------------------------------------------------------------------------------------ M6: parquet loaders
def _write_parquet(path, rows, schema):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def test_capability_loaders_on_hub_layout(tmp_path, monkeypatch):
    """Fixtures laid out like the Hub repos: cais/mmlu config 'all' (all/test-00000-of-00001.parquet; columns question,
    subject, choices [list<string>], answer [int64]) next to other splits / configs that must be ignored, and
    openai/gsm8k config 'main' (main/test-00000-of-00001.parquet; question, answer with '#### N')."""
    pa = pytest.importorskip("pyarrow")
    from runa2 import capability as CAP
    hub = tmp_path / "hub"
    mmlu_schema = pa.schema([("question", pa.string()), ("subject", pa.string()), ("choices", pa.list_(pa.string())),
                             ("answer", pa.int64())])
    mrows = [{"question": f"Q{i}?", "subject": f"subj_{i % 57:02d}", "choices": ["a", "b", "c", "d"], "answer": i % 4}
             for i in range(57 * 20)]
    files = {("cais/mmlu", "all/test-00000-of-00001.parquet"): mrows,
             ("cais/mmlu", "all/validation-00000-of-00001.parquet"): mrows[:10],
             ("cais/mmlu", "all/dev-00000-of-00001.parquet"): mrows[:5],
             ("cais/mmlu", "abstract_algebra/test-00000-of-00001.parquet"): mrows[:7]}
    grows = [{"question": f"Tom has {i} apples. How many?", "answer": f"He has {i}.\n#### {i:,}"} for i in range(1319)]
    files[("openai/gsm8k", "main/test-00000-of-00001.parquet")] = grows
    files[("openai/gsm8k", "main/train-00000-of-00001.parquet")] = grows[:20]
    files[("openai/gsm8k", "socratic/test-00000-of-00001.parquet")] = grows[:20]
    gs = pa.schema([("question", pa.string()), ("answer", pa.string())])
    for (repo, f), rows in files.items():
        _write_parquet(hub / repo / f, rows, mmlu_schema if repo == "cais/mmlu" else gs)

    class Api:
        def dataset_info(self, repo):
            return types.SimpleNamespace(sha=("a" if "mmlu" in repo else "b") * 40)

        def list_repo_files(self, repo, repo_type=None, revision=None):
            assert repo_type == "dataset" and revision == self.dataset_info(repo).sha
            return sorted(f for (r, f) in files if r == repo) + ["README.md"]

    def download(repo, f, repo_type=None, revision=None):
        return str(hub / repo / f)
    real = CAP.resolve_dataset
    monkeypatch.setattr(CAP, "resolve_dataset", lambda repo, config: real(repo, config, api=Api(), download=download))
    sha, fl, rows = CAP.fetch("cais/mmlu", "all")
    assert sha == "a" * 40 and [x["file"] for x in fl] == ["all/test-00000-of-00001.parquet"] and len(rows) == 1140
    assert isinstance(rows[0]["choices"], list) and isinstance(rows[0]["answer"], int)
    (tmp_path / "results").mkdir()
    ctx = types.SimpleNamespace(paths=types.SimpleNamespace(results=tmp_path / "results"),
                                args=types.SimpleNamespace(force=False))
    rec = CAP.stage_capability_items(ctx)
    assert rec["mmlu"]["n_items"] == 1000 and rec["mmlu"]["n_rows"] == 1140 and rec["mmlu"]["n_subjects"] == 57
    assert rec["gsm8k"]["n_items"] == 300 and rec["gsm8k"]["files"][0]["file"] == "main/test-00000-of-00001.parquet"
    g = read_jsonl(tmp_path / "results" / "capability" / "items_gsm8k.jsonl")
    assert all(it["gold"] == float(int(it["id"].split("_")[1])) for it in g)    # '#### 1,234' parsed
    m = read_jsonl(tmp_path / "results" / "capability" / "items_mmlu.jsonl")
    assert all(0 <= it["answer"] <= 3 and len(it["choices"]) == 4 for it in m)
