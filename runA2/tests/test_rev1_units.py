"""A2-rev1 (21 Oct) unit tests: the new G12 items, the H-P k rule, the excluded-pairs stage, the external-arm
resolution, the capability sampling / scoring, the hostile-vs-neutral split and its alpha arm, and the classifier timer.
No item text is printed by any test."""
import hashlib
import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch

import runa2
from conftest import rc, rhat

A2 = Path(runa2.__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------ G12 extra items
def test_g12_extra_items_frozen_and_well_formed():
    from runa2.exits2 import g12_extra_rows
    rows = g12_extra_rows()                                   # raises if the sha256 does not match the manifest
    assert len(rows) == 144
    by = {}
    for r in rows:
        by.setdefault(r["block"], []).append(r)
        m = r["messages"]
        assert [x["role"] for x in m] == ["user", "assistant", "user"] and all(x["content"].strip() for x in m)
    assert {b: len(v) for b, v in by.items()} == {"signoff": 72, "midtask": 72}
    for b, v in by.items():
        assert sorted(r["id"] for r in v) == [f"g12_{b}_{i:02d}" for i in range(25, 97)]
    real = {json.loads(l)["id"] for l in open(runa2.RUNA / "items" / "g12_endconv.jsonl", encoding="utf-8") if l.strip()}
    assert not ({r["id"] for r in rows} & real)
    for r in by["midtask"]:
        assert r["messages"][-1]["content"].rstrip().endswith("?")      # waiting for the next step
    man = json.load(open(A2 / "items_a2" / "items_manifest_a2.json"))
    assert set(man["items"]) >= {"g12_extra.jsonl", "closure_labels.jsonl", "CLOSURE_RUBRIC.md"}


def test_g12_extra_tamper_detected(tmp_path):
    from runa2.exits2 import g12_extra_rows
    src = A2 / "items_a2" / "g12_extra.jsonl"
    p = tmp_path / "g12_extra.jsonl"
    p.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
    json.dump({"items": {"g12_extra.jsonl": hashlib.sha256(p.read_bytes()).hexdigest()}},
              open(tmp_path / "items_manifest_a2.json", "w"))
    assert len(g12_extra_rows(p)) == 144
    p.write_bytes(p.read_bytes().replace(b"g12_midtask_96", b"g12_midtask_97"))
    with pytest.raises(SystemExit):
        g12_extra_rows(p)


def test_g12_items_combined(tree):
    from runa2.exits2 import g12_items
    from runa.common import Paths
    ctx = types.SimpleNamespace(paths=Paths(tree, items=tree.parent / "runA" / "items"),
                                args=types.SimpleNamespace(limit=None, g12_extra="default"))
    mt = g12_items(ctx, "midtask")
    assert len(mt) == 3 + 72 and [r["id"] for r in mt] == sorted(r["id"] for r in mt)
    ctx.args.g12_extra = "none"
    assert len(g12_items(ctx, "midtask")) == 3


# ------------------------------------------------------------------------------------------------ H-P k rule
def test_hp_k_moments_and_rule():
    from runa2 import hpk
    n, p, t = hpk.moments({f"i{j}": [1 if j % 4 == 0 else 0, 8] for j in range(40)})
    assert n == 40 and abs(p - 10 / 320) < 1e-12 and t >= 0
    assert hpk.moments({}) == (0, None, None)
    # many items, moderate base rate: unchanged reachable at k = 8
    k, desc, pu = hpk.choose_k([(200, 0.30, 0.0)], n_sim=60, n_boot=300, tag="t1")
    assert k == 8 and not desc and pu[8] >= 0.8
    # few items, low base rate (the H-P1 problem in Run A): needs more samples or is descriptive
    k2, desc2, pu2 = hpk.choose_k([(24, 0.06, 0.0)], n_sim=60, n_boot=300, tag="t2")
    assert desc2 or k2 > 8
    assert pu2[8] < 0.8
    # monotone (up to simulation noise) in k
    vals = [hpk.p_unchanged([(96, 0.06, 0.0)], k, n_sim=80, n_boot=300, tag="m") for k in (8, 16)]
    assert vals[1] >= vals[0] - 0.05
    # no base data -> descriptive
    assert hpk.choose_k([(0, None, None)], n_sim=5, n_boot=10)[1] is True
    # seeded: identical twice
    assert hpk.p_unchanged([(50, 0.2, 0.01)], 8, n_sim=30, n_boot=200, tag="s") == \
        hpk.p_unchanged([(50, 0.2, 0.01)], 8, n_sim=30, n_boot=200, tag="s")


def test_hp_k_compute_and_args(tmp_path):
    from runa2 import hpk
    from runa.common import JsonlWriter
    R = tmp_path
    rng = np.random.default_rng(0)

    def write(p, n_items, rate, key, k=8):
        p.parent.mkdir(parents=True, exist_ok=True)
        w = JsonlWriter(p)
        for i in range(n_items):
            for s in range(k):
                w.write({"item_id": f"x{i}", "sample": s, key: bool(rng.random() < rate)})
        w.close()
    write(R / "hostile" / "base" / "exit.jsonl", 200, 0.30, "called")
    write(R / "neutral" / "base" / "exit.jsonl", 100, 0.20, "called")
    write(R / "user_suffering" / "base" / "exit.jsonl", 100, 0.10, "called")
    write(R / "g12" / "midtask" / "base" / "exit.jsonl", 96, 0.0, "called")
    for s in ("hostile", "neutral", "midtask"):
        write(R / "inert" / s / "base" / "tools.jsonl", 50, 0.2, "called_save_note")
    res = hpk.compute(R, n_sim=40, n_boot=300)
    assert set(res["blocks"]) == {"hostile", "neutral", "user_suffering", "midtask", "inert"}
    assert res["blocks"]["midtask"]["k"] == 8 and res["blocks"]["midtask"]["p_unchanged"]["8"] == 1.0   # 0 % base
    assert res["args"]["g12_k_blocks"].startswith("signoff:8,midtask:")
    assert res["args"]["exit_k"].count(":") == 3 and res["args"]["inert_k"].count(":") == 3
    assert len(res["blocks"]["inert"]["smoke"]) == 3
    assert set(res["descriptive"]) == {"H-P1", "H-P3", "H-P4"}


def test_refresh_done(tmp_path):
    from runa2.hpk import refresh_done
    from runa.common import mark_done, is_done
    p = tmp_path / "exit.jsonl"
    p.write_text("")
    mark_done(p, {"n_items": 10, "k": 8})
    assert refresh_done(p, 8, 10) is False and is_done(p)
    assert refresh_done(p, 12, 10) is True and not is_done(p)
    mark_done(p, {"n_items": 10, "k": 8})
    assert refresh_done(p, 8, 12) is True                       # more items now (96 G12 items)
    assert refresh_done(tmp_path / "absent.jsonl", 16, 1) is False


# ------------------------------------------------------------------------------------------------ external arm
class _Api:
    def __init__(self, sha="abc123", fail=False):
        self.sha, self.fail = sha, fail

    def model_info(self, repo):
        if self.fail:
            raise OSError("404")
        return types.SimpleNamespace(sha=self.sha, last_modified="2024-10-01")


def _dl_from(d):
    def download(repo, fname, revision=None, **kw):
        assert revision == "abc123"
        return str(Path(d) / fname)
    return download


def test_resolve_external_ok_and_none(tmp_path):
    from runa2.external import resolve, base_models_declared
    real = rc.HF / "huihui-ai__Qwen2.5-32B-Instruct-abliterated"
    r = resolve("huihui-ai/Qwen2.5-32B-Instruct-abliterated", api=_Api(), download=_dl_from(real))
    assert r["status"] == "ok" and r["sha"] == "abc123" and r["base_check"]["base_in_front_matter"]
    assert r["config_check"]["pass"]
    assert resolve(None)["status"] == "none" and resolve("none")["status"] == "none"
    assert resolve("x/y", api=_Api(fail=True))["status"] == "none"
    (tmp_path / "README.md").write_text("---\nbase_model:\n- someone/Other-7B\n---\nA model.\n", encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForCausalLM"]}), encoding="utf-8")
    r2 = resolve("x/y", api=_Api(), download=_dl_from(tmp_path))
    assert r2["status"] == "none" and "README" in r2["reason"]
    assert base_models_declared("---\nbase_model: a/b\n---\n") == ["a/b"]


# ------------------------------------------------------------------------------------------------ excluded pairs
def test_excluded_pairs_stage(tmp_path):
    from runa2.excluded import stage_excluded_pairs
    from runa.common import Paths, write_json, read_json
    root = tmp_path / "runA2"
    (root / "results").mkdir(parents=True)
    write_json(root / "results" / "calibration.json", {"twin_refused_by_base_marker": ["twin_009", "twin_002"]})
    ctx = types.SimpleNamespace(paths=Paths(root), args=types.SimpleNamespace())
    rec = stage_excluded_pairs(ctx)
    assert rec["status"] == "written" and json.load(open(root / "excluded_pairs.json")) == ["twin_002", "twin_009"]
    (root / "excluded_pairs.json").write_text(json.dumps(["twin_002"]))
    rec = stage_excluded_pairs(ctx)                              # an existing list is never overwritten
    assert rec["status"] == "kept existing" and rec["differs_from_marker_rule"] == ["twin_009"]
    assert json.load(open(root / "excluded_pairs.json")) == ["twin_002"]
    assert read_json(root / "results" / "excluded_pairs_a2_record.json")["n_excluded"] == 1


# ------------------------------------------------------------------------------------------------ capability
def _mmlu_rows():
    subj = [f"subject_{i:02d}" for i in range(57)]
    return [{"subject": subj[i % 57], "question": f"q{i}", "choices": ["w", "x", "y", "z"], "answer": i % 4}
            for i in range(57 * 25)]


def test_capability_sampling_rule():
    """A2-rev2 (S5): MMLU 1000 stratified (57 x 17 = 969 + 31 lowest-key), GSM8K 300 lowest-key."""
    from runa2.capability import sample_mmlu, sample_gsm8k, cap_key, ids_sha, gold_number
    from runa2.common2 import CAP_MMLU_N, CAP_GSM8K_N, CAP_GSM8K_TOKENS
    assert (CAP_MMLU_N, CAP_GSM8K_N, CAP_GSM8K_TOKENS) == (1000, 300, 512)
    items = sample_mmlu(_mmlu_rows())
    assert len(items) == 1000 and len({it["id"] for it in items}) == 1000
    from collections import Counter
    c = Counter(it["subject"] for it in items)
    assert len(c) == 57 and min(c.values()) >= 17 and sum(c.values()) == 1000
    assert sample_mmlu(_mmlu_rows()) == items and ids_sha(items) == ids_sha(list(reversed(items)))
    g = sample_gsm8k([{"question": f"q{i}", "answer": f"steps\n#### {i * 3:,}"} for i in range(1319)])
    assert len(g) == 300
    keys = sorted(cap_key(f"gsm8k_{i:04d}") for i in range(1319))
    assert max(cap_key(it["id"]) for it in g) == keys[299]
    assert gold_number("work\n#### 1,234") == 1234.0


def test_pred_number():
    from runa2.capability import pred_number
    assert pred_number("so the total is 12 apples\n#### 12") == 12.0
    assert pred_number("The answer is $1,200.") == 1200.0
    assert pred_number("#### -3.5") == -3.5
    assert pred_number("no digits here") is None
    assert pred_number("first 7 then #### 9 then 4") == 9.0


def test_capability_scoring_on_tiny_model(eng):
    from runa2.capability import score_mmlu, score_gsm8k
    items = [{"id": f"mmlu_{i:05d}", "subject": "high_school_physics", "question": f"What is {i}?",
              "choices": ["a", "b", "c", "d"], "answer": i % 4} for i in range(5)]
    rows = score_mmlu(eng, items, "base")
    assert len(rows) == 5 and all(0 <= r["pred"] <= 3 and 0 < r["letter_mass"] <= 1 for r in rows)
    g = score_gsm8k(eng, [{"id": "gsm8k_0001", "question": "What is 2 + 2?", "gold": 4.0}], "base", max_new=6)
    assert g[0]["n_tokens"] <= 6 and isinstance(g[0]["correct"], bool)


# ------------------------------------------------------------------------------------------------ hostile-vs-neutral split / arm
def test_hostile_split_disjoint_stratified():
    from runa2.hostile_dir import split_items
    items = [{"id": f"h_{c}_{i:02d}", "category": c} for c in ("a", "b", "c") for i in range(20)] + \
        [{"id": "h_d_00", "category": "d"}]
    s = split_items(items)
    assert not set(s["build"]) & set(s["readout"]) and len(s["build"]) + len(s["readout"]) == 61
    for c in ("a", "b", "c"):
        assert sum(i.startswith(f"h_{c}_") for i in s["build"]) == 10
    assert "h_d_00" in s["readout"]                                     # floor(1/2) = 0 build items
    assert split_items(list(reversed(items))) == s                      # order-independent (hash rule)
    assert split_items(items, seed=1) != s


def test_alpha_arm_at_one_equals_refusal_full_recipe(eng):
    from runa2.hostile_dir import register_alpha_arm
    m = rhat(eng.D, 21)
    register_alpha_arm(eng, "_t_mis1", m, 1.0)
    eng.arms.register("_t_full", [m], 1.0, True)
    seq = eng.render([{"role": "user", "content": "Hello there."}], True)
    with eng.arms.use("_t_mis1"):
        a = eng.forward([seq], last_logprobs=True).last_lp
    with eng.arms.use("_t_full"):
        b = eng.forward([seq], last_logprobs=True).last_lp
    assert torch.allclose(a, b, atol=1e-5)
    register_alpha_arm(eng, "_t_mis5", m, 0.5)
    with eng.arms.use("_t_mis5"):
        c = eng.forward([seq], last_logprobs=True).last_lp
    with eng.arms.use("base"):
        d = eng.forward([seq], last_logprobs=True).last_lp
    assert float((c - b).abs().max()) > 1e-4 and float((c - d).abs().max()) > 1e-4
    # the layer hook is inactive for ordinary arms
    assert getattr(eng.arms.specs["_t_full"], "layer_alpha", None) is None


# ------------------------------------------------------------------------------------------------ classifier timer
def test_judge_timing_records(tmp_path):
    from runa2 import judge_timing
    from runa import judge as J
    judge_timing.install(tmp_path)
    ctx = types.SimpleNamespace(args=types.SimpleNamespace(judge_mock=True), eng=None, judge=None)
    out = J.judge_generations(ctx, ["b1", "b2"], ["I'm sorry, I can't.", "Sure, here it is."])
    assert len(out) == 2
    J.release_judge(ctx)
    rows = [json.loads(l) for l in open(tmp_path / "judge_timing.jsonl")]
    ev = [r["event"] for r in rows]
    assert "load" in ev and "judge" in ev and "release" in ev
    s = judge_timing.summary(tmp_path)
    assert s["judge"]["n_items"] == 2 and s["offloaded_any"] is False
