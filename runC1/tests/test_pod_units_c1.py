"""Unit tests for the pod wiring pieces that the tiny dry run (test_pod_c1.py) does not pin down exactly: the cached
greedy decoder vs Engine.generate, the B0 writer axis on square tensors, the safe-export string scan (fail closed),
the launcher's fail-closed behaviour, and the rev2.2 §13.7 analysis pieces (LOO labels and their '(fragile: LOO)'
printing at MIN_BIN, the bin re-classification, the descriptive top-up view, S3). Numbers and ids only."""
import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

import tiny_llama as TL

RUNC1 = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def llama_profile():
    from runc1 import profiles as P
    P.activate("llama31_8b")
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
    with pytest.raises(ValueError):
        B0.writer_axis((D, D), D)                   # ambiguous by shape alone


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
