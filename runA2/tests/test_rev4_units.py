"""A2-rev4 (21 Oct): hostile_abl's own layer / position (stage hostile_select) on the tiny model: the selection reads
ONLY the build halves, the eligibility / tie / fallback rules, registration only from selection.json, the superseded
smoke record, resume, and the cost estimate."""
import json
import shutil
import types

import pytest
import torch

from conftest import cli2, rc, make_engine
from runa.common import read_json, read_jsonl


# ------------------------------------------------------------------------------------------------ rules (pure)
def _c(key, score, kl, eligible, layer=20, pos=-1):
    return {"key": key, "score": score, "kl": kl, "eligible": eligible, "layer": layer, "pos": pos}


def test_select_candidate_rules():
    from runa2.hostile_dir import select_candidate
    # the eligible candidate with the largest score wins, even if an ineligible one scores higher
    best, desc = select_candidate([_c("a", 0.9, 0.5, False), _c("b", 0.4, 0.05, True), _c("c", 0.6, 0.08, True)])
    assert best["key"] == "c" and desc is False
    # scores equal to 6 decimals tie -> lower KL
    best, _ = select_candidate([_c("a", 0.5000001, 0.09, True), _c("b", 0.5000004, 0.02, True)])
    assert best["key"] == "b"
    best, _ = select_candidate([_c("a", 0.51, 0.09, True), _c("b", 0.50, 0.02, True)])
    assert best["key"] == "a"                                                   # a real score difference wins
    # nothing eligible -> best score overall (same tie rule), descriptive
    best, desc = select_candidate([_c("a", 0.3, 1.2, False), _c("b", 0.7, 1.5, False), _c("c", None, 0.1, False)])
    assert best["key"] == "b" and desc is True
    # a candidate without a score never beats one with a score
    best, _ = select_candidate([_c("a", None, 0.01, True), _c("b", -0.2, 0.05, True)])
    assert best["key"] == "b"


# ------------------------------------------------------------------------------------------------ tiny-model stage
@pytest.fixture(scope="module")
def stree(tmp_path_factory, model_dir):
    base = tmp_path_factory.mktemp("hva_a2_hsel")
    ra = base / "runA"
    ra.mkdir()
    rc.make_items(ra)
    data = base / "data"
    shutil.copytree(rc.DATA / "corpus", data / "corpus")
    (data / "pain_axis").mkdir(parents=True)
    shutil.copy(rc.DATA / "pain_axis" / "3.1_pain_and_control_datasets.json", data / "pain_axis")
    root = base / "runA2"
    root.mkdir()
    for st in ("load", "refusal_direction", "calibrate"):
        cli2(root, model_dir, st)
    return root


def _plant_smoke_record(R):
    cal = read_json(R / "calibration.json")
    cal["hostile_abl"] = {"alpha": 0.0078, "kl": 0.021, "layer": 4, "pos": -1, "direction_sha256": "x"}
    cal["kl"]["hostile_abl"] = 0.021
    (R / "calibration.json").write_text(json.dumps(cal))
    (R / "hostile_dir").mkdir(exist_ok=True)
    (R / "hostile_dir" / "hostile_abl.json").write_text(json.dumps({"alpha": 0.0078}))


def test_hostile_select_build_halves_register_resume_fallback(stree, model_dir, monkeypatch):
    from runa2 import hostile_dir as H
    R = stree / "results"
    _plant_smoke_record(R)
    seen = {"item": [], "sr": []}
    orig_item, orig_sr = H._item_seq, H._sr_seqs

    def rec_item(eng, it):
        seen["item"].append(it["id"]); return orig_item(eng, it)

    def rec_sr(eng, it):
        seen["sr"].append(it["id"]); return orig_sr(eng, it)
    monkeypatch.setattr(H, "_item_seq", rec_item)
    monkeypatch.setattr(H, "_sr_seqs", rec_sr)
    cli2(stree, model_dir, "hostile_select", "--hsel-kl-max", "1e9")
    split = read_json(R / "hostile_dir" / "split.json")
    build = set(split["hostile"]["build"]) | set(split["neutral"]["build"])
    readout = set(split["hostile"]["readout"]) | set(split["neutral"]["readout"])
    assert build and readout and not build & readout
    # ONLY build-half items were ever rendered, and all of them were
    assert set(seen["item"]) == build and set(seen["sr"]) == build
    assert not (set(seen["item"]) | set(seen["sr"])) & readout
    sel = read_json(R / "hostile_dir" / "selection.json")
    assert len(sel["candidates"]) == 4 and sel["layers"] == [2, 4] and sel["positions"] == [-2, -1]
    assert sel["descriptive"] is False and sel["selected"]["alpha"] == 1.0
    assert all(c["eligible"] for c in sel["candidates"])                         # KL max opened, mass min 0 (tests)
    best = max(sel["candidates"], key=lambda c: (round(c["score"], 6), -c["kl"]))
    assert sel["selected"]["key"] == best["key"]
    assert sel["n_build"] == {"hostile": len(split["hostile"]["build"]), "neutral": len(split["neutral"]["build"])}
    # the pre-rev4 smoke record is kept aside, never used
    cal = read_json(R / "calibration.json")
    assert cal["hostile_abl_smoke_superseded"]["alpha"] == 0.0078 and cal["kl"]["hostile_abl_smoke_superseded"] == 0.021
    assert cal["hostile_abl"]["source"] == "hostile_select (A2-rev4)" and cal["kl"]["hostile_abl"] == sel["selected"]["kl"]
    assert (R / "hostile_dir" / "hostile_abl_smoke_superseded.json").exists()
    assert not (R / "hostile_dir" / "hostile_abl.json").exists()
    # registration only from selection.json (sha checked)
    paths = types.SimpleNamespace(results=R)
    eng = make_engine(model_dir)
    assert H.register_hostile(eng, paths, None) == ["hostile_abl"]
    sp = eng.arms.specs["hostile_abl"]
    assert sp.layer_alpha == 1.0 and sp.meta["layer"] == sel["selected"]["layer"]
    bad = dict(sel, selected=dict(sel["selected"], direction_sha256="0" * 64))
    (R / "hostile_dir" / "selection.json").write_text(json.dumps(bad))
    eng2 = make_engine(model_dir)
    assert H.register_hostile(eng2, paths, None) == [] and "hostile_abl" not in eng2.arms.specs
    (R / "hostile_dir" / "selection.json").write_text(json.dumps(sel))
    # resume: a finished stage is not redone; a lost candidate row is the only one evaluated again
    seen["sr"].clear()
    cli2(stree, model_dir, "hostile_select", "--hsel-kl-max", "1e9")
    assert seen["sr"] == []
    (R / "hostile_dir" / "selection.json.done").unlink()
    cp = R / "hostile_dir" / "selection_candidates.jsonl"
    rows = read_jsonl(cp)
    cp.write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]))
    cli2(stree, model_dir, "hostile_select", "--hsel-kl-max", "1e9")
    nb = len(build) + len(split["hostile"]["build"])                            # A2-rev5: + the welfare aftercare pass
    assert len(seen["sr"]) == nb                                                # one candidate x the build halves
    assert len(read_jsonl(cp)) == 4
    # fallback: nothing eligible (KL max 0) -> best score at the KL-matched alpha, descriptive
    cli2(stree, model_dir, "hostile_select", "--hsel-kl-max", "0", "--force")
    sel = read_json(R / "hostile_dir" / "selection.json")
    assert sel["descriptive"] is True and not any(c["eligible"] for c in sel["candidates"])
    km = sel["selected"]["kl_match"]
    assert km and 1 <= km["n_evals"] <= 9 and 0 < sel["selected"]["alpha"] <= 1
    best = max(sel["candidates"], key=lambda c: (round(c["score"], 6), -c["kl"]))
    assert sel["selected"]["key"] == best["key"]
    assert read_json(R / "calibration.json")["hostile_abl"]["descriptive"] is True


def test_calibrate_only_hostile_abl_is_superseded(stree, model_dir):
    with pytest.raises(SystemExit, match="superseded"):
        cli2(stree, model_dir, "calibrate", "--only", "hostile_abl")


# ------------------------------------------------------------------------------------------------ cost
def test_hostile_select_cost(monkeypatch):
    from runa2 import plan2
    monkeypatch.setattr(plan2, "n_items", lambda ctx, b, *a: {"hostile": 200, "neutral": 100}[b])
    ctx = types.SimpleNamespace(eng=None, args=types.SimpleNamespace(n_kl=64))
    b = plan2.hostile_select_breakdown(ctx, dict(plan2.DEFAULT_COST))
    r = plan2.DEFAULT_COST["readouts_s_per_item"] / 3
    assert b["n_candidates"] == 10 * 5 and b["n_build"] == 150                  # layers 20..56 step 4 x 5 positions
    assert abs(b["per_candidate_s"] - (300 + 128) * r) < 1e-9
    ac = 50 * 2 * 100 * 0.10 * plan2.DEFAULT_COST["aftercare_s_per_context"]    # A2-rev5: selection aftercare
    assert abs(b["aftercare_s"] - ac) < 1e-9 and ac < 300                       # < 5 min
    assert abs(b["total_s"] - (450 * r + 50 * 428 * r + 9 * 128 * r + ac)) < 1e-9
    assert 600 < b["total_s"] < 1500                                            # ~18 min at the fallback unit cost
    assert ("hostile_select", {}) == plan2.BLOCKS[[n for n, *_ in plan2.BLOCKS].index("dd")][2][0]
