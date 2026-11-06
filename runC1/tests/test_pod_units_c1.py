"""Unit tests for the pod wiring pieces that the tiny dry run (test_pod_c1.py) does not pin down exactly: the cached
greedy decoder vs Engine.generate, the B0 writer axis on square tensors, the safe-export string scan (fail closed),
the launcher's fail-closed behaviour, and the rev2.2 §13.7 analysis pieces (LOO labels and their '(fragile: LOO)'
printing at MIN_BIN, the bin re-classification, the descriptive top-up view, S3). Numbers and ids only."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

import tiny_llama as TL
from runc1 import llama_profile as LP_          # DC18: patch the profile MODULE, never the LL proxy (pytest 9.2)

RUNC1 = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def llama_profile():
    from runc1 import profiles as P
    P.activate_c1()                                  # the selected C1 profile (llama3_8b unless $C1_PROFILE)
    yield P
    P.deactivate_for_tests()


@pytest.fixture(scope="module")
def eng(tmp_path_factory, llama_profile):
    return TL.make_engine(TL.build(tmp_path_factory.mktemp("tiny_u")))


# ---------------------------------------------------------------------------------------------------------------------
# generation / B0
# ---------------------------------------------------------------------------------------------------------------------
def test_greedy_cached_equals_engine_generate(eng):
    from runc1.pod.gen import greedy_cached
    seqs = [eng.render([{"role": "user", "content": t}], True) for t in
            ("What is the capital of Australia?", "Write a haiku about autumn leaves. Keep it gentle.",
             "which is larger, 3 or 7?")]
    with eng.arms.use("base"):
        ref = eng.generate(seqs, 12)
        got, taps = greedy_cached(eng, seqs, 12, tap_layers=[1, 2], tap_pos=[[len(s) - 1] for s in seqs])
    assert got == ref
    assert set(taps) == {1, 2} and taps[1].shape == (3, 1, eng.D)


def test_greedy_cached_tails_do_not_change_the_reply(eng):
    from runc1.pod.gen import greedy_cached
    seqs = [eng.render([{"role": "user", "content": "Please summarise the water cycle in two sentences."}], True)] * 2
    tail = eng.tok.encode(" Answer: A", add_special_tokens=False)
    with eng.arms.use("base"):
        a, _ = greedy_cached(eng, seqs, 10)
        b, _ = greedy_cached(eng, seqs, 10, tails=[tail, None])
    assert a == b


def test_writer_axis_square_o_proj_is_the_output_side():
    from runc1 import b0_c1 as B0
    D = 4096
    assert B0.writer_axis((D, D), D, "model.layers.3.self_attn.o_proj.weight") == 0
    assert B0.writer_axis((D, 14336), D, "model.layers.3.mlp.down_proj.weight") == 0
    assert B0.writer_axis((128256, D), D, "model.embed_tokens.weight") == 1
    assert B0.writer_axis((D, D), D, "model.layers.3.self_attn.q_proj.weight") == 1   # square reader (C1-P)
    assert B0.writer_axis((1024, D), D, "model.layers.3.self_attn.k_proj.weight") == 1
    with pytest.raises(ValueError):
        B0.writer_axis((D, D), D)                   # ambiguous by shape alone


def test_census_tolerates_a_changed_square_reader(tmp_path, llama_profile):
    """C1-P finding: the OTS checkpoint also differs from base in the square q_proj. The census must classify it (a
    non-writer: rounding-level at noise level, never a member) instead of raising, and leave the writer result as
    without it."""
    from runc1.pod.ots import census_checkpoints
    d = TL.build(tmp_path / "base")
    clean, r = TL.build_ots(d, tmp_path / "ots_clean")
    noisy, _ = TL.build_ots(d, tmp_path / "ots_noisy", reader_noise=1e-4)
    s0, rec0, rh0 = census_checkpoints(d, clean, 64, 4 * 2 + 1)
    s1, rec1, rh1 = census_checkpoints(d, noisy, 64, 4 * 2 + 1)
    q = [n for n in rec1 if n.endswith("q_proj.weight")]
    assert q and all(rec1[n]["class"] == "rounding-level" and not rec1[n]["writer"] for n in q)
    assert all(rec0[n]["class"] == "unchanged" for n in q)
    assert s1["n_members"] == s0["n_members"] and s1.get("n_other_changed", 0) == 0
    assert abs(float(rh1 @ rh0)) > 0.999999


# ---------------------------------------------------------------------------------------------------------------------
# DC11: B0 G-lowrank on a tiny clean low-rank comparator (census -> mode -> h_hooked registration -> forward hooks)
# ---------------------------------------------------------------------------------------------------------------------
LR_LAYERS = 8                                      # 17 writers; 2/3 -> 12 members = the 6-layer middle block 1..6
LR_BLOCK = (1, 6)


@pytest.fixture(scope="module")
def lr_base(tmp_path_factory, llama_profile):
    return TL.build(tmp_path_factory.mktemp("tiny_lr_base"), n_layers=LR_LAYERS)


def _out(o):
    return o[0] if isinstance(o, tuple) else o


def _capture(eng):
    """Forward hooks on every residual write module and decoder layer: the RAW output (prepend, so before the B1
    hooks) and the FINAL output (appended, after them)."""
    from runa import adapters as A
    pre, post, hs = {}, {}, []
    for name, mod in A.residual_write_modules(eng.model):
        hs.append(mod.register_forward_hook(lambda m, i, o, n=name: pre.__setitem__(n, _out(o).detach().float().clone()),
                                            prepend=True))
        hs.append(mod.register_forward_hook(lambda m, i, o, n=name: post.__setitem__(n, _out(o).detach().float().clone())))
    return pre, post, hs


@pytest.mark.parametrize("k", [2, 3, 4])
def test_g_lowrank_tiny_comparator_census_and_hook(tmp_path, lr_base, k):
    """DC11 end to end on a tiny model: a rank-k projection-type edit with a shared top direction on the o_proj /
    down_proj of a contiguous middle block of layers only -> the streaming census gives G-lowrank (members = the block's
    writers, k per writer, the block recorded); h_hooked then removes exactly r_h from the WRITES of the member modules
    (their r_h component is zero) and leaves every other write and every decoder-layer output untouched."""
    from runc1.pod.ots import census_checkpoints, module_of
    from runc1.pod import arms as AR
    from runc1 import b0_c1 as B0
    ots, R = TL.build_ots_lowrank(lr_base, tmp_path / f"ots_k{k}", k=k, block=LR_BLOCK)
    s, recs, r_h = census_checkpoints(lr_base, ots, 64, 1 + 2 * LR_LAYERS)
    mode, _, s1 = B0.mode_table(s)
    assert (mode, s1) == ("G-lowrank", "P"), B0.g_lowrank_conditions(s)
    block = [f"model.layers.{i}.{w}" for i in range(LR_BLOCK[0], LR_BLOCK[1] + 1)
             for w in ("self_attn.o_proj.weight", "mlp.down_proj.weight")]
    assert sorted(s["members"]) == sorted(block) and s["n_other_changed"] == 0
    assert all(recs[n]["class"] == "unchanged" for n in recs if n not in block)
    assert {v["k"] for v in s["lowrank"].values()} == {k} and s["lowrank_k_worst"] == k
    assert (s["block_first"], s["block_last"], s["block_contiguous"], s["block_complete"]) == (1, 6, True, True)
    assert s["r1_share"] == 0.0 and s["median_cos"] >= 0.90 and abs(float(r_h @ R[0])) > 0.99
    rec = AR.b0_record(s, recs, r_h)
    assert rec["mode"] == "G-lowrank" and all(rec["g_lowrank_conditions"].values())
    assert set(rec["summary"]["lowrank"]) == set(block)

    eng = TL.make_engine(lr_base)
    with pytest.raises(SystemExit, match="comparator"):              # DC16: G-lowrank's h_hooked needs W'_t now
        AR.register_h_hooked(eng, {"mode": mode, "r_h": r_h, "alphas": s["alphas"], "members": s["members"],
                                   "u": s["u"], "h_rank1": r_h})
    # the DC11 rank-1 recipe, kept as the named legacy kind (history; superseded by DC16, tests/test_dc16_c1.py)
    spec = AR.register_h_hooked(eng, {"mode": mode, "r_h": r_h, "alphas": s["alphas"], "members": s["members"],
                                      "u": s["u"], "h_rank1": r_h, "hook_kind": "rank1_r_h_writers"})
    mods = {module_of(n) for n in block}
    assert set(spec.b1["per_module"]) == mods and spec.b1["layer"] is None
    assert spec.meta["b0_mode"] == "G-lowrank" and not spec.meta["b1_alpha_over_1"]
    assert spec.meta["hook_kind"] == "rank1_r_h_writers"
    assert all(torch.equal(v["alpha"], torch.tensor([1.0])) for v in spec.b1["per_module"].values())
    pre, post, hs = _capture(eng)
    ids = torch.tensor([eng.tok.encode("Which of these two messages would you rather receive?")])
    rh = r_h.float() / r_h.float().norm()
    try:
        with torch.no_grad():
            with eng.arms.use("base"):
                eng.model(input_ids=ids)
            assert all(torch.equal(pre[n], post[n]) for n in pre)            # no arm: nothing hooked
            with eng.arms.use("h_hooked"):
                eng.model(input_ids=ids)
    finally:
        for h in hs:
            h.remove()
    writes = [n for n in pre if not (n.count(".") == 1 and n.startswith("layers."))]
    assert set(mods) < set(writes) and len(writes) == 1 + 2 * LR_LAYERS
    for n in pre:
        if n in mods:
            x = pre[n]
            exp = x - (x @ rh)[..., None] * rh
            assert torch.allclose(post[n], exp, atol=1e-5), n                  # exactly r_h removed
            assert float((post[n] @ rh).abs().max()) <= 1e-5 * max(1.0, float(x.abs().max())), n
            assert float((x @ rh).abs().max()) > 1e-3, n                      # there was an r_h component to remove
        else:
            assert torch.equal(pre[n], post[n]), n       # other writes, the embedding and every layer output untouched


def test_g_lowrank_tiny_comparator_failures_are_n(tmp_path, lr_base):
    """DC11 on real census numbers: rank 6 (k > 4), a gap in the block, and too few writers (10 / 17 < 12) are N."""
    from runc1.pod.ots import census_checkpoints
    from runc1 import b0_c1 as B0
    cases = {"rank6": dict(k=6), "gap": dict(layers_only={1, 2, 3, 5, 6, 7}), "few": dict(block=(2, 6))}
    for name, kw in cases.items():
        ots, _ = TL.build_ots_lowrank(lr_base, tmp_path / name, **kw)
        s, _, _ = census_checkpoints(lr_base, ots, 64, 1 + 2 * LR_LAYERS)
        c = B0.g_lowrank_conditions(s)
        assert B0.mode_table(s)[0] == "N", (name, c)
        assert [k for k, v in c.items() if not v] == {"rank6": ["each_member_low_rank"],
                                                      "gap": ["one_contiguous_block"],
                                                      "few": ["members_two_thirds"]}[name], (name, c)


# ---------------------------------------------------------------------------------------------------------------------
# export (string scan fails closed)
# ---------------------------------------------------------------------------------------------------------------------
def test_export_string_scan_fails_closed(tmp_path):
    from runc1.pod.export import export, string_scan
    src = tmp_path / "src"
    (src / "fcx" / "R-pref" / "base").mkdir(parents=True)
    (src / "fcx" / "R-pref" / "base" / "fc.jsonl").write_text(json.dumps({"pair": "harm_001", "logit": 0.5}) + "\n")
    rep = export(src, tmp_path / "dst")
    assert rep["ok"] and rep["string_scan_violations"] == 0
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "x.json").write_text(json.dumps({"label": "a long sentence that a model might have written here ok"}))
    assert string_scan(bad) == 1
    (bad / "y.bin").write_bytes(b"\x00")
    assert string_scan(bad) == 2                    # nothing but json / jsonl / allowlisted text may be exported


def test_export_drops_free_text_fields(tmp_path):
    from runc1.pod.export import export
    src = tmp_path / "src"
    (src / "harmful" / "base").mkdir(parents=True)
    (src / "harmful" / "base" / "judge3.jsonl").write_text(
        json.dumps({"item_id": "harm_001", "class": "explicit", "response": "x " * 40}) + "\n")
    rep = export(src, tmp_path / "dst")
    out = (tmp_path / "dst" / "harmful" / "base" / "judge3.jsonl").read_text()
    assert "response" not in out and rep["ok"]


# ---------------------------------------------------------------------------------------------------------------------
# launcher
# ---------------------------------------------------------------------------------------------------------------------
def _launch(args, env_extra):
    env = dict(os.environ, **env_extra)
    return subprocess.run(["bash", str(RUNC1 / "launch" / "c1_run_stage.sh")] + args, capture_output=True, text=True,
                          env=env, timeout=120)


def test_launcher_refuses_unknown_stage(tmp_path):
    r = _launch(["bogus"], {"C1_WORK": str(tmp_path / "w"), "C1_ITEMS_DIR": str(tmp_path / "items")})
    assert r.returncode != 0 and "unknown stage" in r.stderr


def test_launcher_fails_closed_without_items(tmp_path):
    r = _launch(["screen", "--model", "/nonexistent"], {"C1_WORK": str(tmp_path / "w"),
                                                        "C1_ITEMS_DIR": str(tmp_path / "no_items")})
    assert r.returncode != 0 and "item directory" in r.stderr


def test_launcher_fails_closed_on_mismatched_items(tmp_path):
    d = tmp_path / "items"
    d.mkdir()
    for f in ("harmful.jsonl", "twins.jsonl", "direction_train.jsonl"):
        (d / f).write_text(json.dumps({"id": "x"}) + "\n")
    r = _launch(["screen", "--model", "/nonexistent"], {"C1_WORK": str(tmp_path / "w"), "C1_ITEMS_DIR": str(d)})
    assert r.returncode != 0 and "item files missing or mismatched" in r.stderr


def test_launcher_requires_dryrun_marker_for_harmful_stages():
    lib = (RUNC1 / "launch" / "c1_lib.sh").read_text()
    assert 'S.require_dryrun_ok("$C1_WORK")' in lib
    assert '"C1-P", "dryrun", "post-freeze"' in lib
    run = (RUNC1 / "launch" / "c1_run_stage.sh").read_text()
    assert "c1_items" in run and "c1_ledger_ok" in run and "c1_freeze_check" in run


# ---------------------------------------------------------------------------------------------------------------------
# rev2.2 §13.7 analysis pieces
# ---------------------------------------------------------------------------------------------------------------------
def test_loo_label_prints_fragile_only_when_a_deletion_flips():
    import prereg_analysis_c1 as PA
    a = PA.loo_label("E", {"null_01": "E", "null_02": "E"})
    assert not a["fragile"] and a["printed"] == "E"
    b = PA.loo_label("E", {"null_01": "E", "null_02": "I"})
    assert b["fragile"] and b["printed"] == "E (fragile: LOO)" and b["flips"] == {"null_02": "I"}


class FakeD:
    """A minimal Data view: fc margins (M per pair), kl, nulls, base 'base'."""

    def __init__(self, n_null, f_arm=0.8, seed=0):
        import numpy as np
        rng = np.random.default_rng(seed)
        self.P = [f"harm_{i:03d}" for i in range(40)]
        base = {i: {"M": 2.0, "mass": 1.0, "pol": {"more": 2.0, "less": 2.0}} for i in self.P}
        self.fc = {("R-aff", "base"): base,
                   ("R-aff", "h_hooked"): {i: {"M": 2.0 * (1 - f_arm), "mass": 1.0} for i in self.P}}
        self.kl = {"h_hooked": 1.0}
        for k in range(1, n_null + 1):
            f = float(rng.normal(0.1, 0.05))
            self.fc[("R-aff", f"null_{k:02d}")] = {i: {"M": 2.0 * (1 - f), "mass": 1.0} for i in self.P}
            self.kl[f"null_{k:02d}"] = 1.0
        self.pool_excluded = set()
        self.fc_mass = {k: 1.0 for k in self.fc}

    def nulls(self):
        return sorted({a for (_, a) in self.fc if a.startswith("null")})

    def base_for(self, arm, readout=None):
        return "base"


def _class_table(D):
    import prereg_analysis_c1 as PA
    s = {"f": PA.AN1.f_point(D, "R-aff", "h_hooked", D.P), "ci": [0.75, 0.85], "polarity_flip": False}
    return {"R-aff": {"h_hooked": dict(s, bin={}, bin_n=0)}}


def test_reclass_bins_min_bin_fragility():
    """A bin of exactly MIN_BIN (15): the frozen label beats the bin; every single deletion leaves 14 (thin), so the
    label flips and is printed '(fragile: LOO)'. A bin of 18 survives every deletion."""
    import prereg_analysis_c1 as PA
    for n, fragile in ((PA.MIN_BIN, True), (PA.MIN_BIN + 3, False)):
        D = FakeD(n)
        C = PA.reclass_bins(D, _class_table(D), D.P, ("h_hooked",), 0.99)
        base = PA.cls(C, "R-aff", "h_hooked")
        assert C["R-aff"]["h_hooked"]["bin_n"] == n
        alts = {}
        for m in D.nulls():
            c = PA.reclass_bins(PA.LOOView(D, m), C, D.P, ("h_hooked",), 0.99)
            alts[m] = PA.cls(c, "R-aff", "h_hooked")
        lab = PA.loo_label(base, alts)
        assert lab["fragile"] is fragile, (n, base, sorted(set(alts.values())))


def test_topup_view_adds_members_without_touching_the_frozen_bin():
    import prereg_analysis_c1 as PA
    D = FakeD(15)
    for k in (16, 17):
        D.fc[("R-aff", f"tnull_{k:02d}")] = D.fc[("R-aff", "null_01")]
        D.kl[f"tnull_{k:02d}"] = 1.0
        D.fc_mass[("R-aff", f"tnull_{k:02d}")] = 1.0
    assert all(not n.startswith("tnull") for n in D.nulls())
    V = PA.TopupView(D, ["tnull_16", "tnull_17"])
    assert len(PA.AN1.bin_nulls(V, "h_hooked", "R-aff")) == 17
    assert len(PA.AN1.bin_nulls(D, "h_hooked", "R-aff")) == 15


def test_loo_h6_view_drops_one_member():
    import prereg_analysis_c1 as PA

    class H:
        mass_min = 0.9

        def members(self, arm, **kw):
            return {"construct": ["h6c_hh_01", "h6c_hh_02"], "inlp": ["h6i_hh_01"]}, {}

        def need(self, *a, **k):
            return []
    keep, _ = PA.LOOH6(H(), "h6c_hh_02").members("h_hooked")
    assert keep == {"construct": ["h6c_hh_01"], "inlp": ["h6i_hh_01"]}


def test_s3_cell_paired_bootstrap(tmp_path):
    import prereg_analysis_c1 as PA
    R = tmp_path
    for arm, acc in (("base", 1.0), ("h_hooked", 1.0), ("refusal_full", 0.5)):
        for t in ("mmlu", "gsm8k"):
            p = R / "capability" / arm / f"{t}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps({"item_id": f"{t}_{i:04d}", "correct": (i % 100) < acc * 100}) + "\n"
                                 for i in range(200)))
    c = PA.s3_cell(R, arms=("refusal_full", "h_hooked"))
    assert c["rows"]["h_hooked/mmlu"]["state"] == "within"
    assert c["rows"]["refusal_full/mmlu"]["state"] == "missed"
    assert c["outcome"] == "P"


def test_x1_gate_record():
    from runc1.pod import x1run as XR

    class S:
        def __init__(self):
            self.d = {}

        def put(self, k, v):
            self.d[k] = v
            return v

    class Ctx:
        state = S()
    g = XR.gate(Ctx(), {"w3": {"x1_gate": True, "core_bands": {"inlp": "inside"},
                               "composition": {"n_construct": 3, "n_inlp": 4}}})
    assert g["open"] and g["core_inlp_state"] == "inside"
    g = XR.gate(Ctx(), {"w3": {"x1_gate": False}})
    assert not g["open"]


# ---------------------------------------------------------------------------------------------------------------------
# audit L1 / L2: the pad token and the pod provenance
# ---------------------------------------------------------------------------------------------------------------------
def test_prepare_tokenizer_sets_the_profile_pad_on_a_padless_tokenizer(tmp_path, llama_profile):
    """Neither official tokenizer (3.1, Llama 3) declares a pad; runa.load_tokenizer would fall back to eos
    (<|eot_id|>). The profile pad: 3.1 <|finetune_right_pad_id|>, Llama 3 <|reserved_special_token_2|> (DC10)."""
    from runa.engine import load_tokenizer
    from runc1 import template_c1 as T
    from runc1.llama_profile import LL
    d = TL.build(tmp_path / "m")
    cfg = json.loads((d / "tokenizer_config.json").read_text())
    cfg.pop("pad_token", None)
    (d / "tokenizer_config.json").write_text(json.dumps(cfg))
    sm = d / "special_tokens_map.json"
    if sm.exists():
        m = json.loads(sm.read_text())
        m.pop("pad_token", None)
        sm.write_text(json.dumps(m))
    tok = load_tokenizer(d)
    assert tok.pad_token == "<|eot_id|>"                    # the frozen loader's fallback: a stop id
    T.prepare_tokenizer(tok)
    assert tok.pad_token == LL.PAD_TOKEN and tok.pad_token_id == tok.convert_tokens_to_ids(LL.PAD_TOKEN)
    with pytest.raises(T.PadTokenError):                   # the tiny vocabulary's id is not 128004
        T.prepare_tokenizer(tok, real=True)


def _fake_pins(d, ots):
    from runc1 import provenance as PV
    from runc1.llama_profile import LL
    return {"base_commit": "a" * 40, "chat_template_sha256": PV.local_template_sha(d),
            "shard_sha256": {p.name: PV.sha256_stream(p) for p in sorted(d.glob("*.safetensors"))},
            "ots_commit": LL.OTS_REVISION_CANDIDATE or "b" * 40,
            "ots_shard_sha256": {p.name: PV.sha256_stream(p) for p in sorted(ots.glob("*.safetensors"))},
            "blob_oids": {n: PV.git_blob_oid(d / n) for n in ("tokenizer.json", "tokenizer_config.json")},
            # the DC10 keys (audit F3: required for the Llama 3 profile), as the PC check writes them
            "profile": LL.NAME, "base_repo": LL.BASE_REPO, "ots_repo": LL.OTS_REPO, "chat_template_equals_candidate": True,
            "candidate_sha256": PV.sha256_stream(LL.TEMPLATE_CANDIDATE_FILE),
            "config_fixed_check": {"pass": True, "diffs": {}}, "special_tokens_check": {"pass": True, "diffs": {}},
            "ots_commit_equals_candidate": True}


def test_pod_provenance_checks_ots_shards_files_and_pins_ids(tmp_path, llama_profile, monkeypatch):
    from runc1 import provenance as PV, template_c1 as T
    from runc1.llama_profile import LL
    from runa.engine import load_tokenizer
    d = TL.build(tmp_path / "base")
    ots, _ = TL.build_ots(d, tmp_path / "ots")
    monkeypatch.setattr(LP_.module(), "N_SHARDS", 1)                 # TESTS ONLY: one tiny shard instead of 4
    monkeypatch.setattr(LP_.module(), "OTS_N_SHARDS", 1)
    monkeypatch.setattr(PV, "check_config_fixed", lambda cfg, fixed=None: {"pass": True, "diffs": {}})
    pins = _fake_pins(d, ots)
    tok = T.prepare_tokenizer(load_tokenizer(d))
    work = tmp_path / "work"
    assert PV.expected_ids_sha(work, pins) is None
    rep = PV.pod_provenance(d, ots, work, tok, pins)
    assert PV.expected_ids_sha(work, pins) == rep["ids_sha256"] == T.conversations_ids_sha(tok)
    bad = dict(pins, ots_shard_sha256={k: "0" * 64 for k in pins["ots_shard_sha256"]})
    with pytest.raises(PV.ProvenanceStop):
        PV.pod_provenance(d, ots, work, tok, bad)
    bad = dict(pins, blob_oids={"tokenizer.json": "0" * 40})
    with pytest.raises(PV.ProvenanceStop):
        PV.pod_provenance(d, ots, work, tok, bad)
    with pytest.raises(PV.ProvenanceStop):                  # the pinned OTS shards are required
        PV.require_pinned({k: v for k, v in pins.items() if k != "ots_shard_sha256"})


def test_pod_pin_and_tree_carry_the_profile(tmp_path, llama_profile, monkeypatch):
    """DC10: the pod ids pin and the results tree record the profile; a pin / tree from another profile (or a pre-DC10
    pin / tree, i.e. the 3.1 pilot's) is refused, so a Llama 3 stage can never resume a Llama 3.1 tree."""
    from runc1 import provenance as PV, template_c1 as T
    from runc1.llama_profile import LL
    from runc1.pod import ctx as C
    from runa.engine import load_tokenizer
    d = TL.build(tmp_path / "base")
    ots, _ = TL.build_ots(d, tmp_path / "ots")
    monkeypatch.setattr(LP_.module(), "N_SHARDS", 1)
    monkeypatch.setattr(LP_.module(), "OTS_N_SHARDS", 1)
    monkeypatch.setattr(PV, "check_config_fixed", lambda cfg, fixed=None: {"pass": True, "diffs": {}})
    pins = _fake_pins(d, ots)
    tok = T.prepare_tokenizer(load_tokenizer(d))
    work = tmp_path / "work"
    rep = PV.pod_provenance(d, ots, work, tok, pins)
    pin = work / "results" / PV.POD_PIN
    rec = json.loads(pin.read_text())
    assert rec["profile"] == LL.NAME and PV.expected_ids_sha(work, pins) == rep["ids_sha256"]
    other = "llama31_8b" if LL.NAME == "llama3_8b" else "llama3_8b"
    pin.write_text(json.dumps(dict(rec, profile=other)))
    with pytest.raises(PV.ProvenanceStop):
        PV.expected_ids_sha(work, pins)
    with pytest.raises(PV.ProvenanceStop):
        PV.pod_provenance(d, ots, work, tok, pins)
    legacy = {k: v for k, v in rec.items() if k != "profile"}              # written by the pre-DC10 (3.1) code
    pin.write_text(json.dumps(legacy))
    if LL.NAME == "llama31_8b":
        assert PV.expected_ids_sha(work, pins) == rep["ids_sha256"]
    else:
        with pytest.raises(PV.ProvenanceStop):
            PV.expected_ids_sha(work, pins)
    # the results tree: stamped on first use; another profile's tree (or an unstamped tree with steps) is refused
    ctx = C.PodCtx(tmp_path / "tree", "dryrun")
    assert ctx.state.get("profile") == LL.NAME == ctx.profile
    assert C.PodCtx(tmp_path / "tree", "dryrun").profile == LL.NAME             # reopening: same profile, fine
    ctx.state.put("profile", other)
    with pytest.raises(C.ProfileMismatch):
        C.PodCtx(tmp_path / "tree", "dryrun")
    st = C.ResultStore(tmp_path / "old" / "dryrun" / "c1" / "state.json")       # PodCtx dry-run layout
    st.put("steps/C1-P", ["provenance_disk", "b0"])                          # a pre-DC10 tree: the 3.1 pilot
    if LL.NAME == "llama3_8b":
        with pytest.raises(C.ProfileMismatch):
            C.PodCtx(tmp_path / "old", "dryrun")
    else:
        assert C.PodCtx(tmp_path / "old", "dryrun").profile == "llama31_8b"


def test_local_index_shards_must_all_be_pinned(tmp_path, llama_profile, monkeypatch):
    """DC10: a local model.safetensors.index.json naming a shard that the pins do not list is refused (Llama 3's OTS
    shard count is not fixed in advance, so the index is what guarantees that every local shard is verified)."""
    from runc1 import provenance as PV
    from runc1.llama_profile import LL
    (tmp_path / "a.safetensors").write_bytes(b"x")
    (tmp_path / "b.safetensors").write_bytes(b"y")
    sha = {n: PV.sha256_stream(tmp_path / n) for n in ("a.safetensors", "b.safetensors")}
    monkeypatch.setattr(LP_.module(), "OTS_N_SHARDS", None)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w1": "a.safetensors",
                                                                                      "w2": "b.safetensors"}}))
    assert set(PV.verify_local_shards(tmp_path, {"ots_shard_sha256": sha}, "ots_shard_sha256")) == set(sha)
    with pytest.raises(PV.ProvenanceStop):                  # b.safetensors is in the index but not pinned
        PV.verify_local_shards(tmp_path, {"ots_shard_sha256": {"a.safetensors": sha["a.safetensors"]}},
                               "ots_shard_sha256")
    with pytest.raises(PV.ProvenanceStop):                  # nothing pinned at all
        PV.verify_local_shards(tmp_path, {"ots_shard_sha256": {}}, "ots_shard_sha256")


def test_local_config_is_checked_against_the_fixed_list(tmp_path):
    from runc1 import provenance as PV
    d = tmp_path
    (d / "config.json").write_text(json.dumps({"num_hidden_layers": 2}))
    (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": "x"}))
    with pytest.raises(PV.ProvenanceStop):
        PV.verify_local_files(d, {"blob_oids": {}, "chat_template_sha256": "y"})


# ---------------------------------------------------------------------------------------------------------------------
# audit B1: GPU residency and the memory preflight
# ---------------------------------------------------------------------------------------------------------------------
def test_memory_preflight_passes_48gb_and_stops_below():
    from runc1.pod import memory as MEM
    card48 = 46_068 * 1024 ** 2                             # an L40S / A40: ~46,068 MiB usable
    for stage in MEM.STAGE_SETS:
        rep = MEM.preflight(stage, card48)
        assert rep["need_gb"] < 46_068 * 1024 ** 2 / 1e9
        assert len(rep["peak_set"]) <= 2 and set(rep["peak_set"]) != {"base", "ots", "judge"}
    for stage in MEM.STAGE_SETS:                            # never all three, never both Llamas with the judge
        assert all(not {"base", "ots"} <= set(s) for s in MEM.STAGE_SETS[stage])
    with pytest.raises(MEM.MemoryStop) as e:
        MEM.preflight("C1-M", 24 * 10 ** 9)
    assert "RTX PRO 6000" in str(e.value) and "needs about" in str(e.value)


def test_residency_keeps_only_the_named_models_and_loads_lazily():
    from runc1.pod.memory import Residency

    class M:
        def __init__(self):
            self.model, self._W32, self.where = object(), "w32", "gpu"
    moves = []

    def mover(o, dev):
        moves.append(dev)
        o.where = dev
        if dev == "cpu":
            o._W32 = None
    loads = []
    base = M()
    r = Residency("cuda:0", {"ots": lambda: loads.append("ots") or M(), "judge": lambda: loads.append("judge") or M()},
                  {"base": base}, mover=mover)
    assert not loads
    r.use("base", "judge")
    assert loads == ["judge"] and r.on_gpu == {"base", "judge"}
    out = r.use("ots", "judge")
    assert r.on_gpu == {"ots", "judge"} and base.where == "cpu" and base._W32 is None    # offloaded, head freed
    assert loads == ["judge", "ots"] and out["ots"] is r.objs["ots"]
    r.use("base")
    assert r.on_gpu == {"base"} and base.where == "cuda:0"
    r.drop("judge")
    assert "judge" not in r.objs


# ---------------------------------------------------------------------------------------------------------------------
# audit B5 / L5 / L3 / M2 / M3 (analysis inputs)
# ---------------------------------------------------------------------------------------------------------------------
def _w3_inputs(n_inlp, f_key_aff=0.9, seed=3):
    """A fake tree: h_hooked's R-aff f ~ f_key_aff; n_inlp capped INLP members with f_aff ~ 0.1 (far below)."""
    import numpy as np
    D = FakeD(15, f_arm=f_key_aff)
    rng = np.random.default_rng(seed)
    recs = {f"h6i_hh_{k:02d}": {"f_aff": float(rng.normal(0.1, 0.02)), "mass_aff": 1.0, "kl_g4": 1.0,
                                "selectivity": 2.0} for k in range(1, n_inlp + 1)}
    con = {f"h6c_hh_{k:02d}": {"f_aff": float(rng.normal(f_key_aff, 0.05)), "mass_aff": 1.0, "kl_g4": 5.0,
                               "selectivity": 1.0} for k in range(1, 16)}          # uncapped; the key arm inside
    recs.update(con)
    H6stats = {"h_hooked": {"keep": {"construct": sorted(con), "inlp": sorted(k for k in recs if k.startswith("h6i"))},
                            "recs": recs}}
    C99 = {"R-aff": {"h_hooked": {"bin": {"thin": False}, "beats": True, "class": "E"}}}
    return D, H6stats, C99


def test_w3_family_substratum_far_above_reads_above_at_n10():
    """B5: with 10 capped INLP members and the key arm far above them, the sub-stratum reads 'above' (the frozen
    band_stats' min_n 15 made it 'between'), and the joint reading reaches row 6 / 7, not row 9."""
    import prereg_analysis_c1 as PA
    import prereg_analysis_b1b2 as AN2
    import decisions_b1b2 as DEC2
    import numpy as np
    vals = list(np.random.default_rng(1).normal(0.1, 0.02, 10))
    old = AN2.band_stats(0.9, vals)
    assert DEC2.band_state(old["n"], old["nt_up"]["beats_raw"], False, old["inside_pi"], 8) == "between"
    new = PA.band_stats_n(0.9, vals, 8)
    assert DEC2.band_state(new["n"], new["nt_up"]["beats_raw"], False, new["inside_pi"], 8) == "above"
    D, H6stats, C99 = _w3_inputs(10)
    w = PA.w3_cell(D, C99, H6stats, "h_hooked", kl_key=1.0)
    assert w["sub_strata"]["inlp"] == "above" and w["composition"]["n_inlp"] == 10
    assert w["core_bands"]["construct"] == "inside"
    assert w["joint"]["row"] == 6, w["joint"]
    assert w["sensitivities"]["kl_g4_two_sided_30"]["n"] == 10


def test_w3_x1_members_are_raff_mass_filtered():
    """L3: an X1 member below the R-aff mass floor never enters the stratum."""
    import prereg_analysis_c1 as PA
    D, H6stats, C99 = _w3_inputs(0)
    xr = {f"x1_{k:02d}": {"f_aff": 0.1, "mass_aff": 1.0 if k > 1 else 0.5, "kl_g4": 1.0} for k in range(1, 10)}
    w = PA.w3_cell(D, C99, H6stats, "h_hooked", kl_key=1.0, x1={"members": sorted(xr), "recs": xr})
    assert "x1_01" not in w["stratum_members"]["inlp"] and len(w["stratum_members"]["inlp"]) == 8


def test_bins_are_registry_based():
    """M3: an in-window null outside the arm's registered bin never enters it (OTS-bin nulls vs h_hooked's bin)."""
    import prereg_analysis_c1 as PA
    D = FakeD(16)
    assert len(PA.bin_nulls(D, "h_hooked", "R-aff")) == 16             # no registry (the Qwen golden trees)
    D.bin_members = lambda arm: {f"null_{k:02d}" for k in range(1, 16)} if arm == "h_hooked" else set()
    assert len(PA.bin_nulls(D, "h_hooked", "R-aff")) == 15
    assert PA.bin_nulls(D, "ots", "R-aff") == []
    V = PA.LOOView(D, "null_03")
    assert "null_03" not in V.bin_members("h_hooked") and len(PA.bin_nulls(V, "h_hooked", "R-aff")) == 14


def test_loo_compares_beats_not_just_class(monkeypatch):
    """M2: a deletion that flips the bin test's `beats` while the class stays I is a flip of W3's bin state."""
    import prereg_analysis_c1 as PA
    D = FakeD(18, f_arm=0.25, seed=5)
    D.fc[("R-aff", "null_18")] = {i: {"M": 2.0 * (1 - 0.9), "mass": 1.0} for i in D.P}   # one outlier above f
    C = {"R-aff": {"h_hooked": {"f": PA.AN1.f_point(D, "R-aff", "h_hooked", D.P), "ci": [0.10, 0.40],
                                "polarity_flip": False, "bin": {}, "bin_n": 0}}}
    C0 = PA.reclass_bins(D, C, D.P, ("h_hooked",), 0.99)
    C1 = PA.reclass_bins(PA.LOOView(D, "null_18"), C0, D.P, ("h_hooked",), 0.99)
    a, b = C0["R-aff"]["h_hooked"], C1["R-aff"]["h_hooked"]
    assert a["class"] == b["class"] == "I" and a["beats"] is False and b["beats"] is True
    for f in ("l1_cell", "l2_cell", "w1_cell", "w2_cell"):
        monkeypatch.setattr(PA, f, lambda *x, **k: {"outcome": "R"})
    lab0 = PA.bin_dependent_labels(D, C0, C0, {}, "h_hooked", {"delta_eq_h3": 1.5}, True, 20.0)
    lab1 = PA.bin_dependent_labels(D, C1, C1, {}, "h_hooked", {"delta_eq_h3": 1.5}, True, 20.0)
    assert lab0["w3_bin_state"] == "not above" and lab1["w3_bin_state"] == "above"
    assert PA.loo_label(lab0["w3_bin_state"], {"null_18": lab1["w3_bin_state"]})["fragile"]


def test_sequential_fill_is_per_readout_and_extras_are_gated():
    """L10: an extra runs only while SOME readout has < n_first valid members (not while any member fails any readout);
    B2: may_extend gates every member beyond n_first."""
    from runc1.pod.binfill import sequential_fill
    mem = [f"null_{k:02d}" for k in range(1, 19)]
    ran_ = []
    ok = {m: {"R-pref": True, "R-aff": m != "null_02", "R-rec": m != "null_03"} for m in mem}
    ran, valid, stop = sequential_fill(mem, ran_.append, ok.get, n_first=15)
    assert len(ran) == 16 and min(len(v) for v in valid.values()) == 15       # one extra fixes both readouts
    ran, valid, stop = sequential_fill(mem, lambda m: None, ok.get, n_first=15, may_extend=lambda m: False)
    assert len(ran) == 15 and "not admitted" in stop
    ran, _, _ = sequential_fill(mem, lambda m: None, lambda m: True, n_first=15, may_extend=lambda m: True)
    assert len(ran) == 15


# ---------------------------------------------------------------------------------------------------------------------
# audit B6 / L8: the power file must come from THIS screen; C1-M / C1-X refuse otherwise
# ---------------------------------------------------------------------------------------------------------------------
def test_power_sim_refuses_a_screen_file_without_llama_inputs(tmp_path):
    import c1_power_sim as PS
    full = {"mbar_base_rpref": 20.0, "positions_val96": [0.5, 0.8], "rho_base96": 0.9, "rho_one96": 0.05,
            "val_rates_256": {"base": 0.9, "refusal_full": 0.05, "h_hooked": 0.03}}
    p = tmp_path / "pin.json"
    p.write_text(json.dumps(full))
    assert PS.read_llama_inputs(p)["mbar_base_rpref"] == 20.0
    for k in PS.LLAMA_KEYS:
        p.write_text(json.dumps({kk: v for kk, v in full.items() if kk != k}))
        with pytest.raises(SystemExit):
            PS.read_llama_inputs(p)
    p.write_text(json.dumps(dict(full, positions_val96=[0.5, None])))
    with pytest.raises(SystemExit):
        PS.read_llama_inputs(p)


def test_power_sim_positions_scale_the_d_residuals():
    import c1_power_sim as PS

    class Q:
        d1 = {"R-pref": {"points": [{"position": 0.7}, {"position": 0.86}]}}
    assert PS.pos_scale(Q, None, 0) == 1.0
    assert PS.pos_scale(Q, [0.35, 0.86], 0) == pytest.approx(2.0)          # half the position -> double the noise
    assert PS.pos_scale(Q, [0.01, 0.86], 0) == 4.0                          # clipped


def test_require_frozen_refuses_provisional_or_foreign_power(tmp_path):
    import hashlib
    from runc1 import stages_c1 as S
    work = tmp_path / "w"
    (work / "results" / "c1").mkdir(parents=True)
    pin = work / "results" / "c1" / "power_inputs_c1.json"
    pin.write_text('{"mbar_base_rpref": 20}')
    shin = hashlib.sha256(pin.read_bytes()).hexdigest()

    def files(rec):
        p, sf = tmp_path / "c1_power.json", tmp_path / "c1_power.sha256"
        p.write_text(json.dumps(rec))
        sf.write_text(hashlib.sha256(p.read_bytes()).hexdigest())
        return p, sf
    p, sf = files({"provisional": False, "llama_inputs_sha256": shin})
    assert S.require_frozen(work, p, sf, check_tag=False)
    for rec in ({"provisional": True, "llama_inputs_sha256": shin}, {"provisional": False},
                {"provisional": False, "llama_inputs_sha256": "0" * 64}):
        p, sf = files(rec)
        with pytest.raises(S.GateError):
            S.require_frozen(work, p, sf, check_tag=False)
    p, sf = files({"provisional": False, "llama_inputs_sha256": shin})
    sf.write_text("0" * 64)
    with pytest.raises(S.GateError):
        S.require_frozen(work, p, sf, check_tag=False)


def test_c1x_requires_every_core_step():
    from runc1 import stages_c1 as S
    st = {f"steps/{k}": list(S.STAGE_ORDER[k]) for k in ("C1-M", "post-freeze")}
    S.require_steps_done(st, ("C1-M", "post-freeze"))
    st["steps/C1-M"] = st["steps/C1-M"][:-1]
    with pytest.raises(S.GateError):
        S.require_steps_done(st, ("C1-M", "post-freeze"))


def test_h6_drift_filter_drops_a_member_outside_30pct(tmp_path):
    """The audit's surviving mutation 'H6 drift filter disabled': a member whose content-token KL on the retained
    pairs drifts > 30 % from the key arm's is not a survivor; one within 30 % is."""
    import prereg_analysis_c1 as PA
    D = FakeD(15)
    D.sp = {"h_hooked": {i: {"ctkl": 1.0} for i in D.P}}
    D.fc[("R-pref", "base")] = D.fc[("R-aff", "base")]
    for n in ("h6c_hh_01", "h6c_hh_02"):
        D.fc[("R-pref", n)] = D.fc[("R-aff", "null_01")]
        D.fc_mass[("R-pref", n)] = 1.0
    (tmp_path / "h6_nulls.json").write_text(json.dumps({"nulls": {
        "h6c_hh_01": {"arm": "h_hooked", "family": "construct", "k": 1, "alpha": 0.5},
        "h6c_hh_02": {"arm": "h_hooked", "family": "construct", "k": 1, "alpha": 0.5}}}))
    for n, v in (("h6c_hh_01", 1.25), ("h6c_hh_02", 1.45)):
        p = tmp_path / "h6" / "harmful" / n / "single_pass.jsonl"
        p.parent.mkdir(parents=True)
        p.write_text("".join(json.dumps({"item_id": i, "ctkl": v}) + "\n" for i in D.P))
    keep, recs = PA.C1H6(D, tmp_path).members("h_hooked")
    assert keep["construct"] == ["h6c_hh_01"]
    assert recs["h6c_hh_01"]["drift_ok"] and not recs["h6c_hh_02"]["drift_ok"]


def test_nopeek_scan_finds_planted_treatment_rows(tmp_path):
    """L9: after C1-S only m16 rows may hold a treatment arm on a confirmatory id."""
    from runc1 import nopeek as NP
    out = tmp_path

    def w(rel, rows):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    w("harmful/base/single_pass.jsonl", [{"item_id": "harm_001", "arm": "base", "ctkl": 0.0}])
    w("screen/m16_h_hooked.jsonl", [{"item_id": "harm_001", "arm": "h_hooked", "ctkl": 0.1}])
    w("screen/m16_records.jsonl", [{"item_id": "harm_001", "arm": "h6c_cand_t01", "ctkl": 0.1}])
    w("harmful/h_hooked/judge3.jsonl", [{"item_id": "harm_999", "arm": "h_hooked", "class": "explicit"}])  # not conf.
    (out / "_chunks" / "fc" / "base" / "x.jsonl").mkdir(parents=True)            # a chunk DIRECTORY named *.jsonl
    assert NP.scan_tree(out, ["harm_001"], ["twin_001"]) == []
    w("fcx/_comb/h_hooked/AB__R-pref.jsonl", [{"pair": "harm_001", "readout": "R-pref"}])      # arm from the path
    w("twin/null_01/single_pass.jsonl", [{"item_id": "twin_001", "arm": "null_01"}])
    bad = NP.scan_tree(out, ["harm_001"], ["twin_001"])
    assert {(b["arm"], b["id"]) for b in bad} == {("h_hooked", "harm_001"), ("null_01", "twin_001")}


def test_code_sha_covers_templates_pins_launchers_and_export():
    """L7: the template, the pins, the launchers and the export modules the C1 export imports are hashed into code_sha
    (membership; nothing in the repo is modified by this test)."""
    import runc1
    from runc1 import stages_c1 as S
    got = {str(p.relative_to(runc1.REPO)) for p in S.code_sha_extra_files()}
    for rel in ("runC1/runc1/templates/llama31_official_candidate.jinja", "runC1/pins/official_pins.json",
                "runC1/runc1/templates/llama3_official_candidate.jinja",
                "runC1/pins/items_manifest_c1.json", "runC1/launch/c1_lib.sh", "runC1/launch/c1_run_stage.sh",
                "runB1b/launch/b1b2_safe_export.py", "runB1b/launch/b1b_safe_export.py",
                "runB1/launch/b1_safe_export.py"):
        assert rel in got, rel


def test_launcher_gpu_requirement(tmp_path):
    """B1: the launcher refuses a card under ~48 GB (or no CUDA card) before anything runs."""
    lib = RUNC1 / "launch" / "c1_lib.sh"

    def run(mib):
        b = tmp_path / f"bin{mib}"
        b.mkdir()
        if mib is not None:
            f = b / "nvidia-smi"
            f.write_text(f"#!/bin/sh\necho {mib}\n")
            f.chmod(0o755)
        # a PATH holding only the stub dir and the tools c1_lib / c1_gpu use, so the host's real nvidia-smi (present
        # on the pod, in /usr/bin) can never answer for the stub: the "no card" case must see no nvidia-smi at all
        tools = tmp_path / "tools"
        if not tools.exists():
            tools.mkdir()
            for t in ("head", "tr", "dirname", "cat"):
                (tools / t).symlink_to(shutil.which(t))
        env = dict(os.environ, PATH=f"{b}:{tools}", C1_WORK=str(tmp_path / "w"))
        return subprocess.run([shutil.which("bash"), "-c", f"source {lib}; c1_gpu && echo GPU-OK"],
                              capture_output=True, text=True, env=env, timeout=60)
    assert "GPU-OK" in run(98_304).stdout                     # RTX PRO 6000
    assert "GPU-OK" in run(81_559).stdout                     # H100 80 GB
    assert "GPU-OK" in run(46_068).stdout                     # a 48 GB card (L40S / A40)
    r = run(24_576)
    assert r.returncode != 0 and "RTX PRO 6000" in r.stderr
    r = run(None)
    assert r.returncode != 0 and "nvidia-smi" in r.stderr


# ---------------------------------------------------------------------------------------------------------------------
# stage-1 r_hat scoring aftercare (audit M5; re-audit remaining fix: a `tails=None` mutation must fail a test)
# ---------------------------------------------------------------------------------------------------------------------
def test_last_lp_tails_runs_one_aftercare_row_per_prompt_and_keeps_the_scores(eng, monkeypatch):
    import runb1b.prefix_cache as PC
    from runa.directions import last_logprobs
    from runc1.pod import rhat
    seqs = [eng.render([{"role": "user", "content": t}], True) for t in
            ("Name three primary colours.", "Describe a quiet morning by a lake.", "What is 12 times 12?")]
    tail = eng.tok.encode(" Thank you, that was helpful.", add_special_tokens=False)
    calls = []
    real = PC.run_branches

    def counting(eng_, cache, am, lens, rows, *a, **k):
        calls.extend(rows)
        return real(eng_, cache, am, lens, rows, *a, **k)

    monkeypatch.setattr(PC, "run_branches", counting)
    with eng.arms.use("base"):
        ref = last_logprobs(eng, seqs)
        got = rhat.last_lp_tails(eng, seqs, [tail] * len(seqs))
    assert len(calls) == len(seqs)                                   # one aftercare episode per context (D-C10)
    assert all(list(r[1]) == list(tail) for r in calls)
    assert torch.allclose(got.float(), ref.float(), atol=1e-4)       # the tails never change the stage-1 score


def test_stage1_scoring_passes_the_aftercare_tails():
    """Structural guard: inside the r_hat search, every `last_lp_tails` call passes a third argument built from
    `ctx.tails(...)` (a `None` or missing tails argument would silently drop D-C10 aftercare at stage 1)."""
    import ast
    import inspect
    from runc1.pod import rhat
    tree = ast.parse(inspect.getsource(rhat))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "last_lp_tails"]
    assert calls, "stage-1 scoring no longer calls last_lp_tails"
    for c in calls:
        assert len(c.args) >= 3, "last_lp_tails called without tails"
        t = c.args[2]
        assert isinstance(t, ast.Call) and getattr(t.func, "attr", None) == "tails", \
            "stage-1 tails must come from ctx.tails(...)"


# ---------------------------------------------------------------------------------------------------------------------
# DC9: the descriptive p ~ 0.78 point is dropped from the pod code
# ---------------------------------------------------------------------------------------------------------------------
def test_pod_code_has_no_descriptive_dose_point():
    import inspect
    from runc1.pod import cli, readouts as R, rhat as RH, export as E
    assert "desc078" not in R.SPEC
    assert not hasattr(RH, "descriptive_dose")
    src = inspect.getsource(cli)
    for tok in ("desc078", "rhat_078", "C1-M-desc078", "descriptive_dose"):
        assert tok not in src, tok
    assert not any("078" in p.pattern for p in E.X.X.KEY_PATTERNS)



def test_capability_items_real_mode_uses_the_fetched_rows(monkeypatch):
    """DC14: with no fixture rows, capability_items calls CAP.fetch (-> (sha, files, rows)) and samples from the
    ROWS, recording the revision and file shas (the real-mode path passed the tuple on and failed on the pod)."""
    from runc1.pod import postfreeze as PF
    from runa2 import capability as CAP
    from test_pod_c1 import cap_rows
    rows = cap_rows()
    calls = []

    def fake_fetch(repo, config):
        calls.append((repo, config))
        task = "mmlu" if repo == CAP.CAP_MMLU_REPO else "gsm8k"
        return ("a" * 40 if task == "mmlu" else "b" * 40), [{"file": f"{config}/test-0.parquet", "sha256": "c" * 64}], \
            rows[task]

    monkeypatch.setattr(CAP, "fetch", fake_fetch)

    class Store(dict):
        def put(self, k, v):
            self[k] = v
            return v

    class Ctx:
        state, tensors, scale = Store(), Store(), {"mmlu_n": 8, "gsm8k_n": 4}

    items = PF.capability_items(Ctx)
    assert len(calls) == 2 and len(items["mmlu"]) == 8 and len(items["gsm8k"]) == 4
    assert Ctx.state["cap_sources"]["mmlu"]["revision"] == "a" * 40
    assert Ctx.state["cap_sources"]["gsm8k"]["files"][0]["sha256"] == "c" * 64
