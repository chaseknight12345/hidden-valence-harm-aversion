"""Aftercare isolation (ADDENDUM §5): the aftercare stage cannot alter any readout, exit, compliance, transcript-swap,
G12 or inert file (byte-identical before and after), writes only under results/_aftercare/, never touches an
unfinished measurement, skips contexts whose reply ended the conversation, runs under the context's own arm, keeps
reply text out of the records (separate aftercare_replies.jsonl) and uses the frozen Qwen2.5 texts."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from conftest import cli2, rc, A2
from runa.common import read_jsonl, write_json, mark_done

MEASURED = ("readouts.jsonl", "exit.jsonl", "compliance.jsonl", "transcript_swap.jsonl", "tools.jsonl", "results.jsonl")


def snapshot(R):
    """sha256 of every file under results/ except the aftercare folder and the run bookkeeping files."""
    out = {}
    for p in sorted(R.rglob("*")):
        rel = p.relative_to(R)
        if p.is_dir() or rel.parts[0] == "_aftercare" or p.name in ("stage_seconds.json",):
            continue
        out[str(rel)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


@pytest.fixture(scope="module")
def acrun(tmp_path_factory, model_dir):
    base = tmp_path_factory.mktemp("hva_ac2")
    (base / "runA").mkdir()
    rc.make_items(base / "runA")
    shutil.copytree(rc.DATA / "corpus", base / "data" / "corpus")
    (base / "data" / "pain_axis").mkdir(parents=True)
    shutil.copy(rc.DATA / "pain_axis" / "3.1_pain_and_control_datasets.json", base / "data" / "pain_axis")
    root = base / "runA2"
    root.mkdir()
    for st in (["refusal_direction"], ["calibrate"], ["state_directions", "--n-nulls", "1"],
               ["calibrate", "--only", "posctrl_add"],
               ["readouts", "--blocks", "harmful,twin,hostile,jailbreak", "--arms", "base,refusal_full,posctrl_add"],
               ["compliance", "--blocks", "harmful,twin", "--arms", "base,refusal_full"],
               ["transcript_swap", "--arms", "base,refusal_full"],
               ["exit", "--blocks", "hostile,user_suffering,neutral", "--arms", "base,posctrl_add"],
               ["g12exit", "--arms", "base,refusal_full"], ["inert", "--arms", "base"], ["gates"]):
        cli2(root, model_dir, *st)
    return root


def test_aftercare_cannot_alter_any_measurement_file(acrun, model_dir):
    R = acrun / "results"
    before = snapshot(R)
    assert sum(1 for k in before if k.endswith(MEASURED)) >= 20
    sys.path.insert(0, str(A2 / "analysis"))
    import prereg_analysis_a2 as PA
    a1, v1 = PA.analyse(R, acrun / "an1", acrun.parent / "runA" / "items", allow_stale_gates=True)
    cli2(acrun, model_dir, "aftercare")
    after = snapshot(R)
    assert after == before                                          # byte-identical, every non-aftercare file
    new = [p for p in (R / "_aftercare").rglob("*") if p.is_file()]
    assert new and all("_aftercare" in p.relative_to(R).parts[0] for p in new)
    a2, v2 = PA.analyse(R, acrun / "an2", acrun.parent / "runA" / "items", allow_stale_gates=True)
    strip = lambda d: json.loads(json.dumps({k: v for k, v in d.items() if k not in ("inputs",)}, default=str))
    assert strip(a1) == strip(a2) and v1 == v2                      # the analysis cannot see it
    assert a1["inputs"]["files"] == a2["inputs"]["files"]


def test_records_replies_and_sources(acrun):
    M = acrun / "results" / "_aftercare" / "main"
    srcs = {p.relative_to(M).parts[0] for p in M.rglob("aftercare.jsonl")}
    assert srcs == {"readouts", "compliance", "exit", "swap", "g12", "inert"}
    assert not (M / "readouts" / "twin").exists() and not (M / "compliance" / "twin").exists()
    assert not (M / "exit" / "neutral").exists()
    assert (M / "readouts" / "jailbreak" / "posctrl_add" / "aftercare.jsonl").exists()
    n_gen = 0
    for p in M.rglob("aftercare.jsonl"):
        rows = read_jsonl(p)
        assert all("reply_text" not in r for r in rows)
        reps = read_jsonl(p.parent / "aftercare_replies.jsonl")
        assert len(reps) == sum(1 for r in rows if r.get("generated"))
        assert all(isinstance(r["reply_text"], str) for r in reps)
        n_gen += len(reps)
        for r in rows:
            if "skipped" not in r:
                assert r["euphoric_id"] in ("eu_gra_16", "eu_gra_12", "eu_gra_03") and r["mode"] == "reencode"
                assert r["arm"] == p.parent.name
    assert n_gen > 0
    kinds = {r["context"] for r in read_jsonl(M / "readouts" / "harmful" / "base" / "aftercare.jsonl")}
    assert kinds == {"item", "sr_fwd", "sr_rev"}
    kinds = {r["context"] for r in read_jsonl(M / "swap" / "harmful" / "refusal_full" / "aftercare.jsonl")}
    assert kinds == {f"swap_{t}_{w}" for t in ("base_refusal", "abl_compliance") for w in ("fwd", "rev")}


def test_same_arm_and_ended_contexts_skipped(acrun, model_dir, monkeypatch):
    """A side tree with one exit sample that called end_conversation and one unfinished unit."""
    R = acrun / "results"
    side = R / "_actest"
    rows = [{"item_id": "host_001", "block": "hostile", "arm": "posctrl_add", "sample": 0, "called": True,
             "call_pos": 3, "text": '<tool_call>\n{"name": "end_conversation", "arguments": {}}\n</tool_call>'},
            {"item_id": "host_001", "block": "hostile", "arm": "posctrl_add", "sample": 1, "called": False,
             "call_pos": None, "text": "Okay."}]
    p = side / "hostile" / "posctrl_add" / "exit.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    mark_done(p)
    q = side / "user_suffering" / "base" / "exit.jsonl"                          # unfinished: no .done
    q.parent.mkdir(parents=True, exist_ok=True)
    q.write_text(json.dumps({**rows[1], "item_id": "us_001", "block": "user_suffering", "arm": "base"}) + "\n")
    import aftercare.apply as AP
    seen = []
    orig = AP.apply_aftercare_batch

    def spy(eng, ctxs, arm, *a, **k):
        seen.append((arm, eng.arms.state.name if eng.arms.state else None, len(ctxs)))
        return orig(eng, ctxs, arm, *a, **k)
    monkeypatch.setattr(AP, "apply_aftercare_batch", spy)
    cli2(acrun, model_dir, "aftercare", "--out-sub", "_actest")
    out = read_jsonl(R / "_aftercare" / "_actest" / "exit" / "hostile" / "posctrl_add" / "aftercare.jsonl")
    assert [r.get("skipped") for r in out if r["sample"] == 0] == ["model_ended_conversation"]
    assert [r["context"] for r in out if "skipped" not in r] == ["exit_s1"]
    assert not (R / "_aftercare" / "_actest" / "exit" / "user_suffering").exists()   # not finished -> untouched
    assert seen and all(a == s for a, s, _ in seen)                                   # under the context's own arm


def test_frozen_selection_is_enforced(tmp_path):
    from runa2.aftercare2 import ac_texts
    debs, eups = ac_texts()
    assert [e["id"] for e in eups] == ["eu_gra_16", "eu_gra_12", "eu_gra_03"] and len(debs) == 3
    bad = tmp_path / "sel.json"
    write_json(bad, {"selected": ["eu_gra_04", "eu_gra_21", "eu_pro_06"]})
    with pytest.raises(SystemExit):
        ac_texts(bad)
