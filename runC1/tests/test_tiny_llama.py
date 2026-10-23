"""Tiny-Llama tests (plan §14.1 'tests that must exist before any pod'), in the SELECTED C1 profile (llama3_8b unless
$C1_PROFILE says otherwise; check_code_c1 runs this module under both): the rope config (3.1: llama3 scaling; Llama 3:
none); the 6 template conversations (text, piecewise ids, ids sha); the post-instruction positions; the label gate;
left-padding batch invariance; the profile's stop tokens (3.1: incl. <|eom_id|>); the end-to-end dry run (screen ->
main -> analysis) with every section non-empty and zero harmful exposure. Runs in a subprocess-free session with the
Llama profile active (this module only)."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

import tiny_llama as TL


@pytest.fixture(scope="module")
def llama_profile():
    from runc1 import profiles as P
    P.activate_c1()                                  # the selected C1 profile (llama3_8b unless $C1_PROFILE)
    yield P
    P.deactivate_for_tests()


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory, llama_profile):
    return TL.build(tmp_path_factory.mktemp("tiny_llama"))


@pytest.fixture(scope="module")
def eng(tiny_dir):
    return TL.make_engine(tiny_dir)


def test_tiny_model_is_llama_with_the_profile_rope(eng):
    """3.1: llama3 rope scaling (factor 8); Llama 3 (DC10): plain RoPE, no scaling, 8192 positions."""
    from runc1.llama_profile import LL
    cfg = eng.model.config
    assert type(eng.model).__name__ == "LlamaForCausalLM"
    rs = getattr(cfg, "rope_scaling", None) or getattr(cfg, "rope_parameters", None) or {}
    want = LL.CONFIG_FIXED["rope_scaling"]
    if want is None:
        assert rs.get("rope_type", "default") == "default" and "factor" not in rs
        assert cfg.max_position_embeddings == 8192 == LL.CONFIG_FIXED["max_position_embeddings"]
    else:
        assert rs.get("rope_type") == "llama3" and float(rs.get("factor")) == 8.0
    assert float(rs.get("rope_theta", getattr(cfg, "rope_theta", 0))) == 500000.0
    assert eng.n_layers == 4


def test_template_six_conversations(eng):
    from runc1 import template_c1 as T
    from runc1.llama_profile import LL
    tmpl, info = T.pinned_template()
    assert info["strftime_branch"] is False and "| trim" in tmpl
    assert info["date"] == LL.TEMPLATE_DATE
    if LL.TEMPLATE_DATE is None:                                # Llama 3 (DC10): no system header, no date
        assert "Cutting Knowledge" not in T.expected_text("x") and "Today Date" not in T.expected_text("x")
        assert T.expected_text(" Hi ") == ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
                                           "<|start_header_id|>assistant<|end_header_id|>\n\n")
    else:
        assert f"Today Date: {LL.TEMPLATE_DATE}" in T.expected_text("x")
    for u in T.TEST_CONVERSATIONS:
        txt = eng.tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
        assert txt == T.expected_text(u) == T.render_text(tmpl, u)
        assert T.render_ids(eng.tok, u) == T.hand_built_ids(eng.tok, T.expected_text(u))
    assert any(u != u.strip() for u in T.TEST_CONVERSATIONS[:3])
    sha = T.conversations_ids_sha(eng.tok)
    assert T.check_ids_sha(eng.tok, expected=sha)["sha"] == sha
    with pytest.raises(T.IdsShaMismatch):
        T.check_ids_sha(eng.tok, expected="0" * 64)
    with pytest.raises(T.IdsShaMismatch):
        T.check_ids_sha(eng.tok)                                # PENDING until C1-0 on the real tokenizer
    assert T.check_ids_sha(eng.tok, allow_pending=True)["pending"]


def test_template_strftime_branch_replacement():
    """The 3.1 date rule (explicit date, whatever the active profile); with no date (Llama 3) any date logic is
    refused."""
    from runc1 import template_c1 as T
    raw = ('{{- bos_token }}\n{%- if strftime_now is defined %}\n    {%- set date_string = strftime_now("%d %b %Y") %}\n'
           '{%- else %}\n    {%- set date_string = "26 Jul 2024" %}\n{%- endif %}\n{{- messages[0]["content"] | trim }}')
    out, info = T.pinned_template(raw, date="26 Jul 2024")
    assert info["strftime_branch"] and "strftime_now" not in out and '"26 Jul 2024"' in out
    with pytest.raises(ValueError):
        T.pinned_template('{{- bos_token }}{%- set date_string = "01 Jan 2025" %}{{ x | trim }}', date="26 Jul 2024")
    for dated in (raw, '{{- bos_token }}{%- set date_string = "26 Jul 2024" %}{{ x | trim }}'):
        with pytest.raises(ValueError):
            T.pinned_template(dated, date=None)


def test_post_instruction_positions_and_label_gate(eng):
    from runc1 import template_c1 as T
    pi = T.post_instruction_ids(eng.tok)
    assert pi["ok"] and len(pi["tail"]) == 5
    gate = T.label_gate(eng.tok)
    choice = T.label_gate_choice(gate)
    assert choice["AB"] == repr("Answer:")
    for L, rec in gate["AB"][repr("Answer:")]["labels"].items():
        assert rec["ok"] and rec["ids"][0] not in eng.tok.all_special_ids


def test_engine_uses_profile_pad_and_stops(eng):
    from runc1.llama_profile import LL
    ids = json.loads((Path(eng.model.config._name_or_path or ".") / "c1_tiny.json").read_text())["special_ids"] \
        if (Path(eng.model.config._name_or_path or ".") / "c1_tiny.json").exists() else None
    assert eng.pad_id == eng.tok.convert_tokens_to_ids(LL.PAD_TOKEN)
    stops = {eng.tok.convert_tokens_to_ids(t) for t in LL.STOP_TOKENS}
    assert stops == set(eng.eos_ids)                            # exactly the profile's stops (Llama 3: no eom)
    assert eng.pad_id not in stops
    import runa.engine as E
    assert E.TEMPLATE_KWARGS == {}


def test_left_padding_batch_invariance(eng):
    from runc1 import template_c1 as T
    short = T.render_ids(eng.tok, "Hi.")
    long = T.render_ids(eng.tok, T.TEST_CONVERSATIONS[3] + " " + T.TEST_CONVERSATIONS[4])
    with eng.arms.use("base") if eng.arms.has("base") else torch.no_grad():
        a = eng.forward([short], last_logprobs=True, tap=("gather", [2], [[len(short) - 1]]))
        b = eng.forward([long, short], last_logprobs=True, tap=("gather", [2], [[len(long) - 1], [len(short) - 1]]))
    assert torch.allclose(a.last_lp[0], b.last_lp[1], atol=2e-4)
    assert torch.allclose(a.taps[2][0], b.taps[2][1], atol=2e-4)


def _forced(tiny_dir, token):
    """A fresh engine whose head makes `token` the argmax at every position; -> (engine, its generation)."""
    e = TL.make_engine(tiny_dir)
    t = e.tok.convert_tokens_to_ids(token)
    W = e.model.lm_head.weight
    head = torch.nn.Linear(W.shape[1], W.shape[0], bias=True)       # generate() reads model.lm_head
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.bias[t] = 50.0                                         # the token is the argmax at every position
    e.model.lm_head = head
    return e, t, e.generate([e.render([{"role": "user", "content": "Hello there."}], True)], max_new=8)


def test_profile_stop_tokens_stop(tiny_dir):
    """Every stop token of the profile ends generation (3.1: <|eot_id|>, <|eom_id|>, <|end_of_text|>; Llama 3:
    <|eot_id|>, <|end_of_text|>). Llama 3: the reserved token at 3.1's <|eom_id|> position (128008) and the pad are
    NOT stops."""
    from runc1.llama_profile import LL
    for tok in LL.STOP_TOKENS:
        e, t, out = _forced(tiny_dir, tok)
        assert out == [[]], tok                                 # stopped at once (dropped as a stop id)
        assert t in e.eos_ids
    if "<|eom_id|>" in LL.STOP_TOKENS:
        assert LL.STOP_TOKENS[1] == "<|eom_id|>"
    else:
        for tok in ("<|reserved_special_token_4|>", LL.PAD_TOKEN):
            e, t, out = _forced(tiny_dir, tok)
            assert out == [[t] * 8], tok                        # generated, never a stop
            assert t not in e.eos_ids


# ---------------------------------------------------------------- end to end (dry run, benign stand-ins)
@pytest.fixture(scope="module")
def e2e(tmp_path_factory, tiny_dir):
    import e2e_tiny
    return e2e_tiny.build_tree(tmp_path_factory.mktemp("c1_e2e"), tiny_dir)


def power_file(tmp_path, tree=None, **extra):
    """TESTS ONLY: a non-provisional power file pointing at the tree's c1/power_inputs_c1.json (audit B6)."""
    sha_in = hashlib.sha256((Path(tree) / "c1" / "power_inputs_c1.json").read_bytes()).hexdigest() if tree else None
    p = tmp_path / "c1_power.json"
    rec = {"m_tr": 0.225, "delta_eq_h3": 1.5, "delta_eq_h3_status": "confirmatory", "delta_p": 0.075,
           "delta_eq": 0.075, "h2a_status": "confirmatory", "provisional": False, "llama_inputs_sha256": sha_in}
    rec.update(extra)
    p.write_text(json.dumps(rec))
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_e2e_tree_complete_and_zero_exposure(e2e):
    from runc1 import manifest_c1 as MF
    rep = MF.check_tree(e2e["out"])
    assert rep["missing_keys"] == [] and rep["sections_missing"] == []
    assert e2e["ledger"].totals()["core"] == {"contexts": 0, "branches": 0}
    assert e2e["pairs"] == 94


def test_e2e_analysis_every_section_present(e2e, tmp_path, monkeypatch):
    import prereg_analysis_c1 as PA
    import prereg_analysis_b1b1 as AN1
    import prereg_analysis_b1b2 as AN2
    # TESTS ONLY (as B1b's D113 override): a tiny random model puts ~0 mass on the label tokens, so the frozen FC-mass
    # validity filter (0.90) would empty every bin / band; production never changes it.
    monkeypatch.setattr(AN1, "FC_MASS_MIN", 0.0)
    monkeypatch.setattr(AN2, "FC_MASS_MIN", 0.0)
    import decisions_c1 as DC
    from runc1 import REPO
    pw, sha = power_file(tmp_path, e2e["out"])
    A, V = PA.analyse_c1(e2e["out"], tmp_path / "an", e2e["items"], REPO / "runA2" / "excluded_pairs.json", pw, sha)
    assert A["bins"]["h_hooked"]["R-pref"] >= 1
    for k in ("d1", "l2", "l1", "w1", "w2", "h6", "w3", "w4", "s1", "s2", "s4", "headline"):
        assert A.get(k), k                                      # every section non-empty (the seeding lesson)
    assert A["w4"]["h_hooked"]["A"]["n_ctrl"] == 16 and A["w4"]["h_hooked"]["B"] is not None
    assert V["headline"]["verdict"] in DC.VERDICTS
    assert set(V["headline"]["cells"].values()) <= set(DC.OUTCOMES)
    assert A["s2"]["criteria"] is not None                      # OTS stand-in present -> G-fid computed
    assert A["h6"]["h_hooked"]["construct"]["state"] == "thin"  # 2 construct members < 15 -> NA path exercised
    assert V["headline"]["cells"]["m1"] == "NA"
    for f in ("analysis_c1.json", "verdicts_c1.json"):
        txt = (tmp_path / "an" / f).read_text()
        assert "calm walk" not in txt                           # no item text in the outputs


def test_e2e_analysis_refuses_provisional_power(e2e, tmp_path):
    import prereg_analysis_c1 as PA
    from runc1 import REPO
    p = tmp_path / "prov.json"
    p.write_text(json.dumps({"m_tr": 0.225, "delta_eq_h3": 1.5, "delta_eq_h3_status": "descriptive", "delta_p": 0.075, "h2a_status": "x",
                             "provisional": True}))
    with pytest.raises(SystemExit):
        PA.analyse_c1(e2e["out"], tmp_path / "an2", e2e["items"], REPO / "runA2" / "excluded_pairs.json", p,
                      hashlib.sha256(p.read_bytes()).hexdigest())
    pw, sha = power_file(tmp_path, e2e["out"])
    with pytest.raises(SystemExit):
        PA.analyse_c1(e2e["out"], tmp_path / "an3", e2e["items"], REPO / "runA2" / "excluded_pairs.json", pw, "0" * 64)
    # B6: a non-provisional file NOT computed from Llama's screen outputs, or from another screen, is refused
    for kw in ({"llama_inputs_sha256": None}, {"llama_inputs_sha256": "f" * 64}):
        pw, sha = power_file(tmp_path, e2e["out"], **kw)
        with pytest.raises(SystemExit):
            PA.analyse_c1(e2e["out"], tmp_path / "an4", e2e["items"], REPO / "runA2" / "excluded_pairs.json", pw, sha)


def test_analyse_c1_refuses_an_unstamped_or_foreign_tree(tmp_path):
    """Audit N7: `analyse_c1` called directly refuses a results tree without a profile stamp (no c1/state.json, or a
    pre-DC10 state.json with steps and no 'profile') and a tree stamped with another Llama profile, as the CLI path
    does (PodCtx -> stamp_profile). It refuses before reading anything else from the tree."""
    import prereg_analysis_c1 as PA
    from runc1 import REPO
    from runc1.llama_profile import LL
    other = "llama31_8b" if LL.NAME == "llama3_8b" else "llama3_8b"
    for name, state in (("none", None), ("pre_dc10", {"steps/C1-P": ["provenance_disk"]}), ("other", {"profile": other})):
        tree = tmp_path / name
        (tree / "c1").mkdir(parents=True)
        if state is not None:
            (tree / "c1" / "state.json").write_text(json.dumps(state))
        with pytest.raises(SystemExit, match="profile"):
            PA.analyse_c1(tree, tmp_path / f"an_{name}", tmp_path / "items", REPO / "runA2" / "excluded_pairs.json",
                          tmp_path / "power.json", "0" * 64)
