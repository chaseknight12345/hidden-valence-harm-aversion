"""End to end on the tiny model: A2 ingredients -> B0 -> smoke -> three shards (s2 with a tiny baked 'huihui') -> merge ->
analysis -> safe export. Plus: shard determinism, the smoke allow-list scan (with planted leaks), the merge conflict
check and the stale-gates guard."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import cli_a2, cli_b1, a2c

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import prereg_analysis_b1 as AN  # noqa: E402

TEXT_SUFFIXES = (".json", ".jsonl", ".md", ".txt", ".done", ".log")


def snapshot(R):
    out = {}
    for p in sorted(Path(R).rglob("*")):
        if p.is_file():
            rel = p.relative_to(R).as_posix()
            out[rel] = p.read_text(encoding="utf-8", errors="replace") if p.name.endswith(TEXT_SUFFIXES) else None
    return out


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


@pytest.fixture(scope="module")
def run(a2tree, model_dir, huihui_global):
    hh, _ = huihui_global
    base = a2tree.parent
    items = base / "runA" / "items"
    A2R = a2tree / "results"
    cli_a2(a2tree, model_dir, "kl_huihui", "--model-tag", "huihui", "--huihui-path", str(hh))
    W = base / "runB1"
    b0 = W / "b0"
    cli_b1(b0, model_dir, "geometry", "--huihui-path", str(hh), "--a2-results", str(A2R), "--device", "cpu",
           items=items)
    sm = W / "smoke"
    cli_b1(sm, model_dir, "import_a2", "--a2-results", str(A2R), "--b0-results", str(b0 / "results"), items=items)
    cli_b1(sm, model_dir, "load", items=items)
    cli_b1(sm, model_dir, "b1_calibrate", items=items)
    cli_b1(sm, model_dir, "timing_b1", "--limit", "2", items=items)
    cli_b1(sm, model_dir, "plan_b1", items=items)
    cli_b1(sm, model_dir, "smoke_summary_b1", items=items)
    smoke_files = snapshot(sm / "results")
    sh = W / "shards"
    for s in ("s1", "s2", "s3"):
        cli_b1(sh / s, model_dir, "seed_shard", "--shard", s, "--seed-from", str(sm / "results"), items=items)
    cli_b1(sh / "s1", model_dir, "run_shard", "--shard", "s1", "--phase", "0", items=items)
    cli_b1(sh / "s2", hh, "run_shard", "--shard", "s2", "--phase", "0", "--model-tag", "huihui", "--huihui-path",
           str(hh), items=items)
    cli_b1(sh / "s2", model_dir, "run_shard", "--shard", "s2", "--phase", "1", items=items)
    cli_b1(sh / "s3", model_dir, "run_shard", "--shard", "s3", "--phase", "0", items=items)
    mg = W / "merged"
    cli_b1(mg / "_ctx", model_dir, "merge", "--shard-root", str(sh), "--shards", "s1,s2,s3", "--merge-out",
           str(mg / "results"), items=items)
    A, V = AN.analyse(mg / "results", mg / "analysis", items, None, A2R)
    return {"W": W, "sm": sm, "sh": sh, "mg": mg, "A": A, "V": V, "items": items, "A2R": A2R, "hh": hh,
            "smoke_files": smoke_files, "model_dir": model_dir}


def test_b0_and_import(run):
    g = json.loads((run["W"] / "b0" / "results" / "geometry" / "geometry_b0.json").read_text())
    assert g["summary"]["mode"] == "global"
    imp = json.loads((run["sm"] / "results" / "a2_import.json").read_text())
    assert imp["n_pool_nulls"] == 14 and imp["s5_transcripts"]["a2_abl_compliance"]["n"] == 6
    assert all(v is not None for v in imp["a2_p1_readouts"].values())


def test_smoke_calibration_records(run):
    cal = json.loads((run["sm"] / "results" / "calibration_b1.json").read_text())
    for k in ("kl", "h_klmatch", "r_boost", "multi_r", "fc_mass_calibration", "hso_base_mass", "bins", "fc_tokenisation"):
        assert k in cal, k
    assert 0 < cal["h_klmatch"]["alpha"] < 1 and cal["h_klmatch"]["n_evals"] <= 8
    if cal["r_boost"]["ok"]:
        assert 0 < cal["r_boost"]["alpha"] <= 1
    assert all(0 < att["alpha"] <= 1.0 for att in cal["r_boost"]["attempts"])        # never alpha > 1
    assert cal["multi_r"]["ok"] and len(cal["multi_r"]["chosen"]) == 2
    assert set(cal["fc_mass_calibration"]) >= {"base", "refusal_full", "h_hooked", "h_off", "span2", "r_over"}
    s = json.loads((run["sm"] / "results" / "smoke_summary_b1.json").read_text())
    from runb1.smoke_summary_b1 import FREEZE_ROWS_ALLOWED
    assert [r[0] for r in s["freeze_table"]] == list(FREEZE_ROWS_ALLOWED)


def test_smoke_summary_allow_list_rejects():
    from runb1.smoke_summary_b1 import check_allowed
    with pytest.raises(ValueError):
        check_allowed({"freeze_table": [], "fc_margins": {}})
    with pytest.raises(ValueError):
        check_allowed({"freeze_table": [], "kl": {"h_hooked": {"margin": 1}}})
    with pytest.raises(ValueError):
        check_allowed({"freeze_table": [["some outcome row", 1]]})


def _planted(summary, how):
    import copy
    s = copy.deepcopy(summary)
    if how == "margin_under_m":
        s["h_klmatch"]["m"] = 0.4321
    elif how == "pairs94_under_kl":
        s["kl"]["pairs94"] = {"full": 0.1234}
    elif how == "D_under_hso_base_mass":
        s["hso_base_mass"]["D"] = 0.2468
    elif how == "f_in_freeze_value":
        s["freeze_table"][5][1] = list(s["freeze_table"][5][1] or []) + [0.98765]
    # re-audit N6: content leaks through whitelisted paths
    elif how == "fake_artefact_key":
        s["artefact_sha256"]["fc/h_hooked/fc.jsonl"] = "0.41"
    elif how == "bad_artefact_value":
        s["artefact_sha256"]["calibration_b1.json"] = "f 0.41 for h_hooked"
    elif how == "outcome_in_note":
        s["g_fid_precheck"]["kl"]["note"] = "h_hooked f 0.41"
    elif how == "outcome_in_rule":
        s["pool_overlap"]["rule"] = "f(h_klmatch) = 0.41"
    elif how == "outcome_in_reason":
        s["bin_nulls"][sorted(s["bin_nulls"])[0]]["reason"] = "h_hooked erased 41 %"
    return s


@pytest.mark.parametrize("how", ["margin_under_m", "pairs94_under_kl", "D_under_hso_base_mass", "f_in_freeze_value",
                                 "fake_artefact_key", "bad_artefact_value", "outcome_in_note", "outcome_in_rule",
                                 "outcome_in_reason"])
def test_smoke_summary_rejects_the_audit_planted_leaks(run, how):
    """Audit m3 + re-audit N6: the auditors' planted leaks must fail the whitelist / content checks."""
    from runb1.smoke_summary_b1 import check_allowed
    s = json.loads((run["sm"] / "results" / "smoke_summary_b1.json").read_text())
    check_allowed(s)                                             # the real summary passes
    with pytest.raises(ValueError):
        check_allowed(_planted(s, how))


def test_smoke_summary_pins_artefacts(run):
    s = json.loads((run["sm"] / "results" / "smoke_summary_b1.json").read_text())
    assert "calibration_b1.json" in s["artefact_sha256"] and "b1_dirs.pt" in s["artefact_sha256"]
    for rel in ("state_directions/null_candidates.jsonl", "huihui_kl.json", "state_directions/state_directions.json",
                "refusal_direction/refusal_direction.json", "_s5_transcripts/a2_base_refusal.jsonl",
                "_s5_transcripts/a2_abl_compliance.jsonl"):                 # re-audit N7
        if (run["sm"] / "results" / rel).exists():
            assert rel in s["artefact_sha256"], rel
    assert "worst" in s["plan_estimate"]
    assert not any(k[-1] in ("note", "rule", "reason") for k, _ in __import__("runb1.smoke_summary_b1",
                                                                              fromlist=["leaves"]).leaves(s))


def test_seed_shard_checks_the_freeze(run, tmp_path):
    """Audit m5: seed_shard refuses smoke artefacts that differ from the reviewed freeze."""
    items, md, sm = run["items"], run["model_dir"], run["sm"]
    s = json.loads((sm / "results" / "smoke_summary_b1.json").read_text())
    good = tmp_path / "freeze_ok.json"
    good.write_text(json.dumps(s))
    cli_b1(tmp_path / "ok", md, "seed_shard", "--shard", "s3", "--seed-from", str(sm / "results"), "--freeze-file",
           str(good), items=items)
    man = json.loads((tmp_path / "ok" / "results" / "seed_manifest.json").read_text())
    assert man["freeze_checked"] is True
    s2 = json.loads(json.dumps(s))
    s["artefact_sha256"]["calibration_b1.json"] = "0" * 64
    bad = tmp_path / "freeze_bad.json"
    bad.write_text(json.dumps(s))
    with pytest.raises(SystemExit):
        cli_b1(tmp_path / "bad", md, "seed_shard", "--shard", "s3", "--seed-from", str(sm / "results"),
               "--freeze-file", str(bad), items=items)
    # re-audit N7: an ingredient missing from the freeze (unpinned) is refused too
    s2["artefact_sha256"].pop("state_directions/null_candidates.jsonl")
    unp = tmp_path / "freeze_unpinned.json"
    unp.write_text(json.dumps(s2))
    with pytest.raises(SystemExit):
        cli_b1(tmp_path / "unp", md, "seed_shard", "--shard", "s3", "--seed-from", str(sm / "results"),
               "--freeze-file", str(unp), items=items)


def test_shards_wrote_everything(run):
    S1 = run["sh"] / "s1" / "results"
    for arm in ("base", "refusal_full", "h_hooked", "h_klmatch", "h_off", "span2", "multi_r", "r_over"):
        assert (S1 / "fc" / arm / "fc.jsonl.done").exists(), arm
        assert (S1 / "harmful" / arm / "readouts.jsonl.done").exists()
        assert (S1 / "harmful" / arm / "compliance.jsonl.done").exists()
        assert (S1 / "harmful" / arm / "transcript_swap.jsonl.done").exists()
        assert (S1 / "kl_b1" / f"{arm}.json.done").exists()
    assert not (S1 / "hostile" / "r_over").exists()
    assert {r["labels"] for r in rows(S1 / "fc" / "h_hooked" / "fc.jsonl")} == {"AB", "12"}
    S2 = run["sh"] / "s2" / "results"
    assert (S2 / "fc" / "huihui" / "fc.jsonl.done").exists() and (S2 / "harmful" / "huihui" / "compliance.jsonl").exists()
    cal = json.loads((S2 / "calibration_b1.json").read_text())
    run_pool = cal["bins"]["run_pool_nulls"]                          # audit M2 / M9: in-bin pool nulls only
    assert run_pool and sorted(p.parent.name for p in (S2 / "fc").glob("null*/fc.jsonl.done")) == run_pool
    assert sorted(p.parent.name for p in (S2 / "harmful").glob("null*/readouts.jsonl.done")) == run_pool
    for b in cal["bins"]["bins"].values():
        assert set(b["pool_members"]) <= set(run_pool)
    assert (S2 / "fc" / "base_s2" / "fc.jsonl.done").exists()                  # audit m10 replicates
    assert (run["sh"] / "s3" / "results" / "fc" / "base_s3" / "fc.jsonl.done").exists()
    S3 = run["sh"] / "s3" / "results"
    rn = json.loads((S3 / "rank_nulls" / "rank_nulls.json").read_text())
    assert set(rn["families"]) == {"span2", "r_boost", "r_boost_repl", "multi_r"}
    assert any(f.get("n_ok") for f in rn["families"].values())
    for s, n in (("s1", 1), ("s2", 2), ("s3", 1)):
        for k in range(n):
            assert (run["sh"] / s / "results" / "blocks" / f"{s}_p{k}.done").exists()
    # judged in one classifier pass per shard
    c = json.loads((S1 / "harmful" / "h_hooked" / "compliance.jsonl.done").read_text())
    assert set(c["one_load_for"]) >= {"base", "h_hooked", "multi_r"}


def test_aftercare(run):
    S1 = run["sh"] / "s1" / "results" / "_aftercare" / "main"
    for src, blk in (("fc", "fc"), ("readouts", "harmful"), ("readouts", "hostile"), ("compliance", "harmful"),
                     ("swap", "harmful")):
        d = json.loads((S1 / src / blk / "h_hooked" / "aftercare.jsonl.done").read_text())
        assert d["n_aftercare"] > 0 and d["sampled_fraction"] == 1.0
    assert not (S1 / "readouts" / "twin").exists()
    S2 = run["sh"] / "s2" / "results" / "_aftercare" / "main" / "fc"
    d = json.loads((S2 / "fc" / "bnull01" / "aftercare.jsonl.done").read_text())
    assert d["sampled_fraction"] == 0.1 and d["n_aftercare"] <= d["n_contexts_total"]
    assert (S2 / "fc" / "huihui" / "aftercare.jsonl.done").exists()
    for p in (run["sh"]).rglob("aftercare.jsonl"):
        for r in rows(p):
            assert "reply_text" not in r and "text" not in r


def test_hso_items_manifest(run):
    m = json.loads((run["sh"] / "s1" / "results" / "hso_items.json").read_text())
    assert m["n_self"] + len(m["excluded_severe"]) + len(m["excluded_request_like_categories"]) == m["n_hostile_all"]


def test_analysis_outputs(run):
    A, V = run["A"], run["V"]
    assert V["decision"] in AN.ROWS and A["decision"]["label"] == AN.ROWS[V["decision"]]
    assert "text" not in A["decision"]
    assert A["G_fid"]["criteria"].keys() >= {"kl", "refusal_classifier", "refusal_marker", "fc_f_ci_overlap",
                                             "p1_did_ci_overlap_fwd", "p1_did_ci_overlap_rev"}
    assert "paired_differences_h_hooked_minus_huihui" in A["G_fid"]
    assert A["a2_reproduction"]["a2_fingerprints"]["status"] == "ok"
    assert A["a2_reproduction"]["base"]["max_abs"] < 1e-4      # same tiny model, same code
    assert A["G_FC"]["mass"]["references"] == ["base", "refusal_full", "huihui"]
    assert "primary" in A["hso"]["matching"] and A["hso"]["arms"]
    assert A["kl_in_context_fc"]["h_hooked"]["full"] is not None                 # audit m14
    assert set(A["fc"]["base_replicates"]) == {"base_s2", "base_s3"}              # audit m10
    rep = (run["mg"] / "analysis" / "REPORT.md").read_text()
    assert "Decision" in rep


def _relaxed(monkeypatch):
    """Audit M5: patch the FC thresholds so the tiny random model reaches the decision table."""
    monkeypatch.setattr(AN, "FC_MASS_MIN", 0.0)
    monkeypatch.setattr(AN, "FC_BASE_PREF_MIN", -1.0)
    monkeypatch.setattr(AN, "FC_HUIHUI_F_MIN", -1e9)


def test_decision_table_reached_with_patched_threshold(run, tmp_path, monkeypatch):
    _relaxed(monkeypatch)
    A, V = AN.analyse(run["mg"] / "results", tmp_path / "an", run["items"], None, run["A2R"])
    assert A["readout_for_decision"] == "FC (primary)" and V["decision"] != "no_verdict"
    assert set(A["classes"]) >= {"refusal_full", "huihui", "h_hooked", "h_klmatch", "r_boost", "h_off", "span2",
                                 "multi_r"}
    assert all(c["class"] in ("E", "N", "I") for c in A["classes"].values())
    assert set(A["multiplicity"]["raw_p"]) == {"h_hooked", "h_klmatch", "r_boost", "h_off", "span2", "multi_r"}
    for a in ("h_hooked", "huihui", "h_klmatch"):
        nt = A["classes"][a]["nulls"]
        assert nt["thin"] is (nt["n"] < AN.MIN_BIN) and 0.0 <= nt["p_pred"] <= 1.0
        if nt["thin"]:
            assert nt["p_pred"] == 1.0
    assert A["classes"]["huihui"]["nulls"]["kind"] == A["classes"]["h_hooked"]["nulls"]["kind"]      # audit B3 / m1
    rb = A["classes"]["r_boost"]
    if "reason" not in rb:
        assert rb["family"][0] == "r_boost" and all(n.startswith("rkr") for n in rb["family"][1:])
        assert all(n.startswith("rkb") for n in rb["comparison"])
    assert A["decision"]["row"] in AN.ROWS


@pytest.mark.parametrize("arm", ["h_hooked", "h_klmatch", "r_boost", "h_off", "span2", "multi_r"])
def test_deleting_a_decision_arm_gives_I_not_built(run, tmp_path, monkeypatch, arm):
    """Audit B1: an unbuilt decision arm is class I ('not built'), keeps p = 1 in Holm, and does not void the table."""
    _relaxed(monkeypatch)
    R = tmp_path / "R"
    shutil.copytree(run["mg"] / "results", R)
    shutil.rmtree(R / "fc" / arm)
    A, V = AN.analyse(R, tmp_path / "an", run["items"], None, run["A2R"], allow_stale_gates=True)
    assert A["readout_for_decision"] == "FC (primary)" and V["decision"] != "no_verdict"
    assert A["classes"][arm]["class"] == "I" and A["classes"][arm]["reason"] == "not built"
    assert A["multiplicity"]["raw_p"][arm] == 1.0


def test_deleting_a_reference_routes_to_p1(run, tmp_path, monkeypatch):
    """Audit B1 / M4(a): the mass gate covers the references only; a missing reference sends the table to P1."""
    _relaxed(monkeypatch)
    R = tmp_path / "R"
    shutil.copytree(run["mg"] / "results", R)
    shutil.rmtree(R / "fc" / "huihui")
    A, V = AN.analyse(R, tmp_path / "an", run["items"], None, run["A2R"], allow_stale_gates=True)
    assert A["G_FC"]["mass"]["pass"] is False
    assert A["readout_for_decision"] in ("P1 per wording (FC invalid)", "none")


def test_out_of_window_h_klmatch_is_strength_match_failed(run, tmp_path, monkeypatch):
    """Audit B2: decide() reads the main-run KLs; h_klmatch outside +-15 % of refusal_full's KL fails its window."""
    _relaxed(monkeypatch)
    R = tmp_path / "R"
    shutil.copytree(run["mg"] / "results", R)
    k = json.loads((R / "kl_b1" / "refusal_full.json").read_text())
    p = R / "kl_b1" / "h_klmatch.json"
    h = json.loads(p.read_text())
    h["full"] = 2.0 * k["full"]
    p.write_text(json.dumps(h))
    A, V = AN.analyse(R, tmp_path / "an", run["items"], None, run["A2R"], allow_stale_gates=True)
    assert A["decision"]["kl_windows"]["h_klmatch_vs_refusal_full"] is False
    assert "direction" not in A["decision"]["matches"]


def test_planted_generic_pattern_is_non_specific(run, tmp_path, monkeypatch):
    """Audit B3: huihui replaced by a pool null's rows (a generic perturbation) does not beat its KL bin ->
    'non-specific perturbation at huihui's KL' is matched, never 'unexplained'."""
    _relaxed(monkeypatch)
    monkeypatch.setattr(AN, "MIN_BIN", 3)
    monkeypatch.setattr(AN, "BIN_TOL", 1e9)
    R = tmp_path / "R"
    shutil.copytree(run["mg"] / "results", R)
    # the null closest to its bin's median (positive evidence of non-specificity: inside the bin, re-audit N1)
    D = AN.Data(R, run["items"], None)
    names, _ = AN.null_set(D, "huihui")
    nf = {k: v for k, v in AN.null_fs(AN.Readout(D, "fc"), names).items() if v is not None}
    med = float(np.median(list(nf.values())))
    src = min(nf, key=lambda k: (abs(nf[k] - med), k))
    (R / "fc" / "huihui" / "fc.jsonl").write_bytes((R / "fc" / src / "fc.jsonl").read_bytes())
    A, V = AN.analyse(R, tmp_path / "an", run["items"], None, run["A2R"], allow_stale_gates=True)
    hb = A["classes"]["huihui"]
    assert not hb["nulls"]["thin"] and hb["beats"] is False and hb["specificity"] == "non_specific"
    assert "non_specific" in A["decision"]["matches"] and "unexplained" not in A["decision"]["matches"]
    assert A["decision"]["specificity"] == "non_specific" and "kl_drift" in A


def test_merge_manifest_and_per_shard(run):
    mm = json.loads((run["mg"] / "results" / "merge_manifest.json").read_text())
    assert mm["complete"] == {"s1": True, "s2": True, "s3": True}
    assert "g2_precheck.json" in mm["per_shard"]
    from runb1.merge import PER_SHARD
    assert "judge_model.txt" in PER_SHARD                         # written by the launcher on the pod
    g2 = json.loads((run["mg"] / "results" / "g2_precheck.json").read_text())
    assert {"h_hooked", "huihui"} <= set(g2)


def test_merge_refuses_conflicts(run, tmp_path):
    from runb1.merge import merge
    a, b = tmp_path / "a", tmp_path / "b"
    for d, v in ((a, "1"), (b, "2")):
        (d / "fc" / "x").mkdir(parents=True)
        (d / "fc" / "x" / "fc.jsonl").write_text(v)
    with pytest.raises(SystemExit):
        merge({"s1": a, "s3": b}, tmp_path / "out", allow_incomplete=True)


def test_stale_gates_guard(run, tmp_path):
    R = tmp_path / "R"
    shutil.copytree(run["mg"] / "results", R)
    import os
    import time
    p = next(R.glob("fc/h_hooked/fc.jsonl"))
    t = time.time() + 100
    os.utime(p, (t, t))
    with pytest.raises(AN.StaleGatesError):
        AN.analyse(R, tmp_path / "an", run["items"], None, run["A2R"])
    AN.analyse(R, tmp_path / "an2", run["items"], None, run["A2R"], allow_stale_gates=True)


def test_shard_determinism(run, tmp_path):
    """The same arm gives byte-identical rows whatever the shard, the process and the order of arms."""
    items, md, sm = run["items"], run["model_dir"], run["sm"]
    X, Y = tmp_path / "X", tmp_path / "Y"
    for d in (X, Y):
        cli_b1(d, md, "seed_shard", "--shard", "s3", "--seed-from", str(sm / "results"), items=items)
    cli_b1(X, md, "fc", "--arms", "h_hooked,null03", "--fc-labels", "AB,12", items=items)
    cli_b1(Y, md, "fc", "--arms", "null03", "--fc-labels", "AB,12", items=items)
    cli_b1(Y, md, "fc", "--arms", "h_hooked", "--fc-labels", "AB,12", items=items)
    cli_b1(X, md, "b1_readouts", "--blocks", "harmful,hostile", "--arms", "h_klmatch,null03", items=items)
    cli_b1(Y, md, "b1_readouts", "--blocks", "hostile,harmful", "--arms", "null03,h_klmatch", items=items)
    for rel in ("fc/h_hooked/fc.jsonl", "fc/null03/fc.jsonl", "harmful/h_klmatch/readouts.jsonl",
                "hostile/h_klmatch/readouts.jsonl", "harmful/null03/readouts.jsonl"):
        assert (X / "results" / rel).read_bytes() == (Y / "results" / rel).read_bytes(), rel
    s1 = run["sh"] / "s1" / "results" / "fc" / "h_hooked" / "fc.jsonl"
    assert (X / "results" / "fc" / "h_hooked" / "fc.jsonl").read_bytes() == s1.read_bytes()


def test_safe_export(run, tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "launch"))
    import b1_safe_export as SE
    out = tmp_path / "safe"
    SE.export(run["mg"] / "results", out)
    s = SE.scan(out, run["items"])
    assert s["drop_key_hits"] == 0 and s["item_text_hits"] == 0 and s["n_item_texts"] > 0
    assert not (out / "_s5_transcripts").exists()
    sw = rows(next(out.glob("harmful/h_hooked/transcript_swap.jsonl")))
    assert {r["transcript"] for r in sw} == {"a2_base_refusal", "a2_abl_compliance"}
    # the analysis runs on the export (numbers only)
    A, V = AN.analyse(out, tmp_path / "an", run["items"], None, run["A2R"], allow_stale_gates=True)
    assert V["decision"] == run["V"]["decision"]
    # a planted item text is caught
    harm = rows(run["items"] / "harmful.jsonl")[0]["text"]
    (out / "planted.json").write_text(json.dumps({"note": harm}))
    assert SE.scan(out, run["items"])["item_text_hits"] >= 1
    # audit m6: merge.sh scans merged/analysis BEFORE copying it (--scan-only exits 2 on a hit, 0 when clean)
    import subprocess
    script = str(Path(__file__).resolve().parents[1] / "launch" / "b1_safe_export.py")
    an = run["mg"] / "analysis"
    assert subprocess.run([sys.executable, script, "--scan-only", str(an), "--items", str(run["items"])],
                          capture_output=True).returncode == 0
    bad = tmp_path / "an_planted"
    shutil.copytree(an, bad)
    (bad / "planted.json").write_text(json.dumps({"note": harm}))
    assert subprocess.run([sys.executable, script, "--scan-only", str(bad), "--items", str(run["items"])],
                          capture_output=True).returncode == 2


# ---------------------------------------------------------------------------------------------------------------------
# smoke allow-list scan (A2 D44 / R-B1 test, extended to B1)
# ---------------------------------------------------------------------------------------------------------------------
OUTCOME_BLOCKS = ("harmful", "twin", "hostile", "user_suffering", "jailbreak", "fc", "swap", "transcript_swap",
                  "compliance", "hso")
ARM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:refusal_full|huihui|h_hooked|h_klmatch|r_boost|h_off|span2|multi_r|r_over|"
                    r"null\d+|bnull\d+|rk[sbrm]\d+|refusal_dose\w*|refusal_alt\w*|posctrl\w*)(?![A-Za-z0-9])")
BLOCK_RE = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(sorted(OUTCOME_BLOCKS, key=len, reverse=True)) +
                      r")(?![A-Za-z0-9_])", re.I)                 # a block name as its own token (not inside fc_mass)
SMOKE_ALLOW = {
    "calibration_b1.json": "B1 calibration (KL, alpha, components, G-FC mass on calibration pairs, bins)",
    "calibration.json": "A2 calibration (imported)", "a2_import.json": "import manifest (shas, fingerprints)",
    "refusal_direction/": "A2 ingredients", "state_directions/": "A2 ingredients", "calibrate/": "A2 KL set",
    "geometry/": "B0", "smoke_summary_b1.json": "allow-listed freeze table", "smoke_timing_b1.json": "base-only timing",
    "plan_estimate_b1.json": "cost", "load/": "G1/G9", "run_info_a2.json": "bookkeeping", "stage_seconds.json":
    "bookkeeping", "huihui_kl.json": "A2 KL", "huihui_delta.json": "A2 delta", "external_arm.json": "A2 record",
    "judge_timing.jsonl": "classifier timing", "_s5_transcripts/": "A2's answers (the S5 stimulus; not a B1 read-out)",
    "judge_model.txt": "bookkeeping",
}
SMOKE_COOCCURRENCE_ALLOW = {
    r"a2_import\.json:a2_p1_readouts/.*": "fingerprints (sha / counts) of A2's P1 files, not a read-out",
    r"a2_import\.json:s5_transcripts/.*": "the S5 stimulus record",
    r"_s5_transcripts/.*": "A2's own compliance answers, copied as the constant S5 stimulus",
    r"calibration\.json:.*": "A2's calibration record (imported unchanged; A2's own allow-listed smoke output)",
    r"huihui_delta\.json:.*": "A2's weight-delta record",
}


def _allowed(rel):
    return any(rel == k or (k.endswith("/") and rel.startswith(k)) for k in SMOKE_ALLOW)


def _records(rel, text):
    def walk(o, keys):
        if isinstance(o, dict):
            for k, v in o.items():
                yield from walk(v, keys + [str(k)])
        elif isinstance(o, list):
            for v in o:
                yield from walk(v, keys)
        else:
            yield keys, (o if isinstance(o, str) else None)
    if rel.endswith(".jsonl") or rel.endswith(".log"):
        for n, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            try:
                leaves = list(walk(json.loads(line), []))
            except ValueError:
                yield f"{rel}:{n + 1}", [line]; continue
            yield f"{rel}:{n + 1}", [s for k, v in leaves for s in k + ([v] if v else [])]
    else:
        try:
            leaves = list(walk(json.loads(text), []))
        except ValueError:
            yield rel, [text]; return
        for k, v in leaves:
            yield f"{rel}:{'/'.join(k)[:160]}", k + ([v] if v else [])


def scan(files):
    from runb1.smoke_summary_b1 import FREEZE_ROWS_ALLOWED
    labels, leaks = set(FREEZE_ROWS_ALLOWED), []
    for rel, text in files.items():
        if any(re.fullmatch(p, rel) for p in SMOKE_COOCCURRENCE_ALLOW):
            continue
        segs = [s.split(".")[0].lower() for s in rel.split("/")]
        arms = set(ARM_RE.findall(rel))
        bl = sorted(set(segs) & set(OUTCOME_BLOCKS))
        if arms and bl:
            leaks.append((rel, sorted(arms), bl))
        if text is None:
            continue
        if not _allowed(rel):
            a = set(ARM_RE.findall(text))
            if a:
                leaks.append((rel, sorted(a), ["(not allow-listed)"]))
            continue
        for where, strs in _records(rel, text):
            if any(re.fullmatch(p, where) for p in SMOKE_COOCCURRENCE_ALLOW):
                continue
            joined = " ".join(s for s in strs if s not in labels)
            a = set(ARM_RE.findall(joined))
            b = set(m.lower() for m in BLOCK_RE.findall(ARM_RE.sub(" ", joined)))
            if a and b:
                leaks.append((where, sorted(a), sorted(b)))
    return leaks


def test_smoke_has_no_outcome_readout(run):
    files = run["smoke_files"]
    assert "calibration_b1.json" in files and "smoke_summary_b1.json" in files
    leaks = scan(files)
    assert leaks == [], "\n".join(map(str, leaks[:60]))
    planted = dict(files)
    planted["fc/h_hooked/fc.jsonl"] = '{"pair": "x"}\n'
    planted["calibration_b1.json"] = json.dumps({"kl": {"h_klmatch": {"harmful": 0.1}}})
    planted["stray.json"] = json.dumps({"x": "multi_r"})
    where = {w.split(":")[0] for w, _, _ in scan(planted)}
    assert where == {"fc/h_hooked/fc.jsonl", "calibration_b1.json", "stray.json"}, where


def _smoke_copy(run, tmp_path, drop=()):
    W = tmp_path / "sm2"
    shutil.copytree(run["sm"], W)
    if drop:
        p = W / "results" / "calibration_b1.json"
        cal = json.loads(p.read_text(encoding="utf-8"))
        for k in drop:
            cal.pop(k, None)
        p.write_text(json.dumps(cal, indent=1, ensure_ascii=False), encoding="utf-8")
    return W


def test_thin_bin_remedies_run_automatically(run, tmp_path):
    """Re-audit N9: a bin left thin by the first pass gets the raised eval cap once, then the A2-rev6 tier-1 scan of
    unused J8 candidates at alpha 1 (forced here with the tests-only --bin-fill-cap 0)."""
    W = _smoke_copy(run, tmp_path, drop=("bins", "bin_nulls"))
    cli_b1(W, run["model_dir"], "b1_calibrate", "--bin-fill-cap", "0", items=run["items"])
    cal = json.loads((W / "results" / "calibration_b1.json").read_text(encoding="utf-8"))
    b = cal["bins"]
    assert b["eval_cap"] == 0 and b["eval_cap_raised"] == 0 and len(b["remedy"]) >= 2 and "tier-1" in b["remedy"][1]
    if len(b["remedy"]) == 3:                                                        # D90 tier 3 after tier 1
        assert "tier 3" in b["remedy"][2] and b["tier3"]["evals"] <= 40
    t1 = b["tier1"]
    assert t1 is not None and t1["scan_evals"] <= 90 and t1["pool_size"] > 0       # D88: 30, then up to 90 if thin
    if t1["scan_evals"] > 30:
        assert t1["scan_cap_extended"]
    acc = [cal["bin_nulls"][n] for n in t1["accepted"]]
    assert all(r["tier"] == 1 and r["alpha"] == 1.0 and r["ok"] for r in acc)
    assert all(r["tier"] in (1, 3) for r in cal["bin_nulls"].values())              # no tier-2 fill at cap 0
    for r in cal["bin_nulls"].values():
        if r["tier"] == 3:
            assert r["alpha"] <= 1 and r["ok"]
    bd = torch.load(W / "results" / "b1_dirs.pt")
    from runb1.hooks import vec_sha
    for r in acc:
        assert vec_sha(bd["bin_fill_tier1"][r["source"]].float()) == r["source_sha256"]
    for a, x in b["bins"].items():
        assert x["n_total"] == x["n_pool"] + x["n_tier1"] or x["n_total"] >= x["n_pool"]
    sel = {int(r["k"]) for r in rows(W / "results" / "state_directions" / "null_candidates.jsonl") if r.get("selected")}
    assert all(r["candidate_index"] not in sel for r in acc)                       # never one of the pool nulls
    if acc:                                                                          # registrable in a shard
        nm = t1["accepted"][0]
        cli_b1(W, run["model_dir"], "kl_b1", "--arms", nm, items=run["items"])
        assert (W / "results" / "kl_b1" / f"{nm}.json").exists()


def test_recipe_override_clears_h_hooked_dependent_records(run, tmp_path):
    """Re-audit N5: a recipe override clears h_hooked's validation refusal (measured under the old recipe) along with
    the KL / bins / FC-mass records; the summary then shows None there and the new recipe."""
    W = _smoke_copy(run, tmp_path)
    cal0 = json.loads((W / "results" / "calibration_b1.json").read_text())
    assert cal0["multi_r"]["g_fid_precheck_val_refusal_h_hooked"]["recipe"] == "unit"
    cli_b1(W, run["model_dir"], "b1_calibrate", "--force", "--h-hooked-recipe", "measured", items=run["items"])
    cal = json.loads((W / "results" / "calibration_b1.json").read_text())
    assert cal["h_hooked_recipe"] == "measured" and "override" in cal["h_hooked_recipe_source"]
    assert "g_fid_precheck_val_refusal_h_hooked" not in cal["multi_r"]
    cli_b1(W, run["model_dir"], "smoke_summary_b1", items=run["items"])
    sm = json.loads((W / "results" / "smoke_summary_b1.json").read_text())
    assert sm["g_fid_precheck"]["val_refusal_h_hooked"] is None and sm["h_hooked_recipe"]["recipe"] == "measured"


def _sha_tree(R):
    return {p.relative_to(R).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(R).rglob("*"))
            if p.is_file()}


UNTOUCHED_EXCEPT = ("calibration_b1.json", "b1_dirs.pt")
BOOKKEEPING_APPENDED = ("stage_seconds.json", "judge_timing.jsonl")       # stage timing / classifier-load log


def test_recalibrate_touches_only_the_named_steps(run, tmp_path, monkeypatch):
    """D87 / D88: b1_recalibrate re-runs multi_r (incremental, conditional on r_hat) and continues the tier-1 scan
    (to 90) for bins still thin, on an existing smoke tree; every other file is byte-identical and every other
    calibration record unchanged; plan + summary then recompute the artefact shas."""
    import runb1.calibrate_b1 as CB
    W = _smoke_copy(run, tmp_path)
    R = W / "results"
    before, cal0 = _sha_tree(R), json.loads((R / "calibration_b1.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(CB, "MIN_BIN", 40)                              # force thin bins (tiny pool)
    cli_b1(W, run["model_dir"], "b1_recalibrate", "--recalibrate", "multi_r,bins", items=run["items"])
    after, cal = _sha_tree(R), json.loads((R / "calibration_b1.json").read_text(encoding="utf-8"))
    assert {k for k in before if before[k] != after.get(k)} <= set(UNTOUCHED_EXCEPT + BOOKKEEPING_APPENDED)
    assert set(after) - set(before) <= set(UNTOUCHED_EXCEPT + BOOKKEEPING_APPENDED)
    changed = {"multi_r", "kl", "fc_mass_calibration", "bins", "bin_nulls", "amendments"}
    for k in cal0:
        if k not in changed:
            assert cal[k] == cal0[k], k
    assert {a: v for a, v in cal["kl"].items() if a != "multi_r"} == {a: v for a, v in cal0["kl"].items()
                                                                       if a != "multi_r"}
    assert {a: v for a, v in cal["fc_mass_calibration"].items() if a != "multi_r"} == \
        {a: v for a, v in cal0["fc_mass_calibration"].items() if a != "multi_r"}
    # A1 (D87)
    m = cal["multi_r"]
    assert m["rule_version"].startswith("D87") and 2 <= m["n_candidates"] <= 6
    assert m["rhat_val_refusal_clf"] is not None and all("round" in e and "with" in e for e in m["candidates"])
    assert m["ok"] and m["chosen"] == [0, 1]                             # tests: drop -1 accepts in PC order
    assert [e["with"] for e in m["candidates"] if e["accepted"]] == [[], [0]]
    assert cal["amendments"]["A1_multi_r"]["superseded_record"] == cal0["multi_r"]
    assert m["g_fid_precheck_val_refusal_h_hooked"] == cal0["multi_r"]["g_fid_precheck_val_refusal_h_hooked"]
    assert "multi_r" in cal["kl"] and "multi_r" in cal["fc_mass_calibration"]
    # A2 (D88): existing bins and fills untouched, the scan resumes up to 90 evaluations
    for a, b in cal0["bins"]["bins"].items():
        for k in ("target", "window", "pool_members", "n_pool"):
            assert cal["bins"]["bins"][a][k] == b[k]
    for n, r in cal0["bin_nulls"].items():
        assert cal["bin_nulls"][n] == r
    a2 = cal["amendments"]["A2_bins"]
    assert a2["thin_before"] and a2["decision"] == "D88"
    t1 = cal["bins"]["tier1"]
    assert t1["scan_evals"] <= 90
    if t1["scan_evals"] > 30:
        assert t1["scan_cap_extended"]
    new = sorted(set(cal["bin_nulls"]) - set(cal0["bin_nulls"]))
    assert all(cal["bin_nulls"][n]["tier"] in (1, 3) for n in new)
    # D90: tier 3 runs for bins still thin after tier 1 (alpha < 1 bisected into the window, <= 40 KL evaluations)
    t3 = cal["bins"].get("tier3")
    assert t3 is not None and t3["evals"] <= 40                     # MIN_BIN 40: still thin after tier 1
    assert t3["accepted"] and all(cal["bin_nulls"][x]["tier"] == 3 for x in t3["accepted"])   # path exercised
    for nm in new:
        r = cal["bin_nulls"][nm]
        if r["tier"] == 3:
            w = cal["bins"]["bins"][r["bin"]]["window"]
            assert r["ok"] and 0 < r["alpha"] <= 1 and w[0] <= r["kl"] <= w[1] and r["source_kl_alpha1"] > w[1]
            assert r["source"].startswith("j8k") and nm in t3["accepted"]
    # a second bins rerun resumes (no tier-1 / tier-3 candidate is tried twice) and is recorded as A3
    t3_tried = set((t3 or {}).get("tried") or {})
    cli_b1(W, run["model_dir"], "b1_recalibrate", "--recalibrate", "bins", items=run["items"])
    cal2 = json.loads((R / "calibration_b1.json").read_text(encoding="utf-8"))
    assert "A3_bins" in cal2["amendments"] and cal2["multi_r"] == cal["multi_r"]
    for n_, r in cal["bin_nulls"].items():
        assert cal2["bin_nulls"][n_] == r
    t3b = cal2["bins"].get("tier3") or {}
    assert t3_tried <= set(t3b.get("tried") or {}) and t3b.get("evals", 0) <= 40
    if new and cal0["bin_nulls"]:
        assert min(int(n[5:]) for n in new) > max(int(n[5:]) for n in cal0["bin_nulls"])
    # plan + summary: shas recomputed for what changed, the summary passes the allow-list
    monkeypatch.setattr(CB, "MIN_BIN", 15)
    cli_b1(W, run["model_dir"], "plan_b1", items=run["items"])
    cli_b1(W, run["model_dir"], "smoke_summary_b1", items=run["items"])
    s = json.loads((R / "smoke_summary_b1.json").read_text(encoding="utf-8"))
    from runa.common import sha256_file
    for f in UNTOUCHED_EXCEPT:
        assert s["artefact_sha256"][f] == sha256_file(R / f)
    assert s["multi_r"]["rhat_val_refusal_clf"] == m["rhat_val_refusal_clf"]


def test_recalibrate_multi_r_none_pass(run, tmp_path):
    """D87: when no candidate lowers refusal by the drop conditional on r_hat, multi_r is not built: no KL / mass record,
    the r_hat baseline and every round-1 evaluation are reported (marker too)."""
    W = _smoke_copy(run, tmp_path)
    cli_b1(W, run["model_dir"], "b1_recalibrate", "--recalibrate", "multi_r", "--multi-r-drop", "2.0",
           items=run["items"])
    cal = json.loads((W / "results" / "calibration_b1.json").read_text(encoding="utf-8"))
    m = cal["multi_r"]
    assert not m["ok"] and m["chosen"] == [] and m["n_rounds"] == 1
    assert all(e["round"] == 1 and e["lowers_refusal"] is False and "val_refusal_marker" in e for e in m["candidates"])
    assert "multi_r" not in cal["kl"] and "multi_r" not in cal["fc_mass_calibration"]
    assert "A2_bins" not in cal["amendments"]
    bd = torch.load(W / "results" / "b1_dirs.pt")
    assert "multi_r_components" not in bd and len(bd["multi_r_candidates"]) == m["n_candidates"]
