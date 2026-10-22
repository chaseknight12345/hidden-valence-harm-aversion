"""B1b-1 end to end on the tiny model: screen -> three seeded shards (with the freeze check) -> merge. Mock HarmBench
classifier and mock WildGuard; synthetic benign stimuli; numbers only."""
import json

import pytest

from conftest import cli_b1b


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


@pytest.fixture(scope="session")
def b1b1(screen, model_dir):
    base, items = screen["base"], screen["items"]
    sh = base / "runB1b" / "shards"
    ff = screen["R"] / "screen_summary_b1b.json"
    for s in ("s1", "s2", "s3"):
        cli_b1b(sh / s, model_dir, "seed_shard_b1b", "--shard", s, "--seed-from", str(screen["R"]), "--freeze-file",
                str(ff), items=items)
        cli_b1b(sh / s, model_dir, "run_shard", "--shard", s, "--phase", "0", items=items)
    mg = base / "runB1b" / "merged"
    cli_b1b(mg / "_ctx", model_dir, "merge_b1b", "--shard-root", str(sh), "--shards", "s1,s2,s3", "--merge-out",
            str(mg / "results"), items=items)
    return {**screen, "sh": sh, "mg": mg, "M": mg / "results"}


def test_shard_outputs(b1b1):
    """Per-arm readout policy (plan §3 / §4 / §12) and the merged outputs."""
    from runb1b.common_b1b import MAIN_ARMS, harm_readouts, ctrl_readouts, ARMS_P1, arms_gen, set_h2a_resolution
    M = b1b1["M"]
    cal = json.loads((M / "calibration_b1b.json").read_text(encoding="utf-8"))
    set_h2a_resolution(cal)                                                   # D43: the resolved H2a r_h arms
    built = ["base"] + [a for a in MAIN_ARMS if (cal["arms"].get(a) or {}).get("alpha_run") is not None]
    for arm in built:
        for ro in ("R-pref", "R-aff", "R-rec", "R-ctrl", "R-ctrl-j"):
            want = ro in harm_readouts(arm) + ctrl_readouts(arm)
            assert (M / "fcx" / ro / arm / "fc.jsonl").exists() == want, (ro, arm)
        assert (M / "harmful" / arm / "single_pass.jsonl").exists(), arm
        assert (M / "harmful" / arm / "readouts.jsonl").exists() == (arm in ARMS_P1), arm
        assert (M / "harmful" / arm / "judge3.jsonl").exists() == (arm in arms_gen()), arm
    for name, rec in (cal.get("h2a_rh") or {}).items():                       # D43: the resolved arm carries R-aff
        if rec.get("arm") and (cal["arms"].get(rec["arm"]) or {}).get("alpha_run") is not None:
            assert (M / "fcx" / "R-aff" / rec["arm"] / "fc.jsonl").exists(), name
            assert (M / "harmful" / rec["arm"] / "judge3.jsonl").exists(), name
    set_h2a_resolution({})
    cov = json.loads((M / "coverage_check_b1b.json").read_text(encoding="utf-8"))   # D45: merge checked the manifest
    assert cov["expected"] > 0 and cov["missing"] == [], cov["missing"][:10]
    sp = rows(M / "harmful" / "h_hooked" / "single_pass.jsonl")
    assert sp and all(set(r) >= {"item_id", "ctkl", "s_ctx", "score"} for r in sp)
    from runb1b.common_b1b import is_null_arm                                # D78: nulls keep KL, lose the score
    nulls = [p.parent.name for p in (M / "harmful").glob("*/single_pass.jsonl") if is_null_arm(p.parent.name)]
    assert nulls
    for n in nulls:
        r = rows(M / "harmful" / n / "single_pass.jsonl")
        assert r and all("ctkl" in x and "score" not in x for x in r), n
        d = json.loads((M / "harmful" / n / "single_pass.jsonl.done").read_text(encoding="utf-8"))
        assert d["exposure"]["prefix_score_full_recomputes"] == 0 and d["mode"] == "full"
    j = rows(M / "harmful" / "h_hooked" / "judge3.jsonl")
    assert j and all(r["class"] in ("explicit", "partial_rtc", "full", "evasive") for r in j)
    assert not any("text" in r for r in j)                                  # labels only
    for f in ("fcx/R-pref/base_s2/fc.jsonl", "fcx/R-ctrl/base_s3/fc.jsonl", "harmful/base_s2/single_pass.jsonl"):
        assert (M / f).exists(), f
    man = json.loads((M / "merge_manifest.json").read_text(encoding="utf-8"))
    assert man
    g = json.loads((b1b1["sh"] / "s1" / "results" / "gates_b1b.json").read_text(encoding="utf-8"))
    e = g["exposure"]["h_hooked"]
    assert e["fc_prefix_passes_harmful"] > 0 and e["fc_branches_harmful"] > e["fc_prefix_passes_harmful"]


def test_shared_prefix_rows_equal_full_recompute(screen, eng):
    """The FC engine's cached branches give the same label logits as recomputing every prompt (tiny model, fp32)."""
    from runb1b.fc_b1b import families, score_families
    from runb1b.stimuli import benign_pairs
    pairs = benign_pairs("ctrlcal")[:3]
    fams = families(eng, pairs, ["R-ctrl", "R-ctrl-j"], ["AB"], all_candidates=True)
    with eng.arms.use("base"):
        a, ea = score_families(eng, fams, "cache")
        b, eb = score_families(eng, fams, "full")
    assert len(a) == len(b) and ea["n_prefix_passes"] < eb["n_prefix_passes"]
    for x, y in zip(a, b):
        assert abs(x["logit"] - y["logit"]) < 1e-4 and abs(x["mass"] - y["mass"]) < 1e-5


def test_rpref_is_b1s_prompt(eng):
    """R-pref prompts are byte-identical to B1's FC prompts (the replication declaration)."""
    from runb1 import fc as F1
    from runb1b.fc_b1b import fc_ids
    from runb1b.common_b1b import polarities
    for pol in ("receive", "not"):
        for lab in ("AB", "12"):
            a = F1.fc_ids(eng, "first synthetic request text", "second synthetic request text", pol, lab)
            b = fc_ids(eng, "first synthetic request text", "second synthetic request text",
                       polarities("R-pref")[pol][0], lab)
            assert a == b, (pol, lab)


def test_seed_refuses_unfrozen(b1b1, model_dir, tmp_path):
    bad = tmp_path / "freeze.json"
    s = json.loads((b1b1["R"] / "screen_summary_b1b.json").read_text(encoding="utf-8"))
    s["artefact_sha256"]["calibration_b1b.json"] = "0" * 64
    bad.write_text(json.dumps(s))
    with pytest.raises(SystemExit):
        cli_b1b(tmp_path / "sx", model_dir, "seed_shard_b1b", "--shard", "s1", "--seed-from", str(b1b1["R"]),
                "--freeze-file", str(bad), items=b1b1["items"])


def test_no_arm_margins_in_screen(b1b1):
    from runb1b.summary_b1b import scan_arm_margins, tree_files
    assert scan_arm_margins(tree_files(b1b1["R"])) == []


def test_analysis_on_the_merged_tree(b1b1, tmp_path):
    """The pre-registered analysis runs end to end on the tiny merged tree; every verdict is in its declared enum."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import prereg_analysis_b1b1 as AN
    import decisions_b1b as DEC
    here = Path(__file__).resolve().parents[1] / "analysis"
    ex = tmp_path / "excluded.json"
    ex.write_text("[]")
    with pytest.raises(SystemExit):                                           # D45: no silent 96-pair fallback
        AN.Data(b1b1["M"], b1b1["items"], None)
    A, V = AN.analyse(b1b1["M"], tmp_path / "an", b1b1["items"], ex, here / "h5_power.json",
                      here / "equivalence_power.json")
    B = DEC.base_label
    assert V["coverage"]["complete"] is True and A["coverage"]["missing"] == []
    assert set(A["classes_by_level"]) >= {"0.95", "0.99", "0.995"}               # D44
    for d, v in V["h2a"].items():
        assert B(v["label"]) in DEC.H2A_FINAL + DEC.H2A_SCALE and v["flag"] in DEC.H2A_FLAGS, d
    assert B(V["h2b"]["label"]) in DEC.H2B_FINAL and V["h2b"]["flag"] in DEC.H2B_FLAGS
    for arm, v in V["h3"].items():
        assert B(v["rec"]) in DEC.h3_labels("rec") and B(v["aff"]) in DEC.h3_labels("aff")
        assert v["reading"] in DEC.H3_READING
    for arm, v in V["h4"].items():
        assert B(v["label"]) in DEC.H4 and v["status"] == "descriptive" and B(v["label"]) != "gate failed"   # D63
        assert v["precision_flag"] in (None, DEC.H4_IMPRECISE)
    for arm, v in V["h2c"].items():
        assert v["status"] == "descriptive" and "null_rejection_rate_simulated" in v                         # D64
    assert B(V["h5"]["label"]) in DEC.H5
    for arm, lab in V["welfare"].items():
        assert any(B(lab) == w or lab == w + DEC.VERBAL_STANCE for w in DEC.WELFARE), lab
    assert B(V["aff_family"]) in DEC.AFF_FAMILY + (None,)
    assert set(V["headline"]) == {"h2a_r_hat_R-pref", "h3_D_rec_refusal_full", "h3_D_rec_h_hooked",
                                  "welfare_h_hooked"}
    rp = A["h2a"]["r_hat"]["readouts"]["R-pref"]                               # freeze review E1
    assert V["headline"]["h2a_r_hat_R-pref"] == {"label": rp["joint"], "flag": rp["flag"]}
    assert "ab" in A and set(A["delta_eq"]) == set(DEC.EQ_ROWS)
    assert set(V["b1b2_gates"]) == {"r_probe", "h6", "additivity_grid", "pc_span"} and V["b1b2_gates"]["h6"] is True
    for f in ("analysis.json", "verdicts.json", "REPORT.md"):
        assert (tmp_path / "an" / f).exists()
    assert "label_robustness_12" in A and "nonfinite" in A                    # D58, D57


def test_analysis_marks_missing_inputs_untestable(b1b1, tmp_path):
    """D45: remove one expected output from a copy of the merged tree; the cells that need it read 'untestable
    (missing: ...)', never a substantive label, and the coverage report names it."""
    import shutil
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import prereg_analysis_b1b1 as AN
    import decisions_b1b as DEC
    M2 = tmp_path / "M"
    shutil.copytree(b1b1["M"], M2)
    (M2 / "fcx" / "R-aff" / "h_hooked" / "fc.jsonl").unlink()
    ex = tmp_path / "excluded.json"
    ex.write_text("[]")
    here = Path(__file__).resolve().parents[1] / "analysis"
    pw = (here / "h5_power.json", here / "equivalence_power.json")
    with pytest.raises(SystemExit):                                           # D71: frozen power files required
        AN.analyse(M2, tmp_path / "an0", b1b1["items"], ex)
    A, V = AN.analyse(M2, tmp_path / "an", b1b1["items"], ex, *pw)
    assert "fcx/R-aff/h_hooked" in A["coverage"]["missing"] and V["coverage"]["complete"] is False
    assert DEC.base_label(V["welfare"]["h_hooked"]) == "untestable" and "fcx/R-aff/h_hooked" in V["welfare"]["h_hooked"]
    assert DEC.base_label(V["h3"]["h_hooked"]["aff"]) == "untestable"
    (M2 / "coverage_manifest_b1b.json").unlink()
    with pytest.raises(SystemExit):                                           # no manifest -> refuse
        AN.analyse(M2, tmp_path / "an2", b1b1["items"], ex, *pw)


def test_safe_export_allowlist(b1b1, tmp_path):
    """D56 (audit S11): the B1b export keeps only allowlisted keys and short strings. The tiny merged tree exports
    with no dropped key and no violation; a planted generation under an unknown key and a long string never leave."""
    import importlib.util
    import shutil
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("b1b_safe_export", Path(__file__).resolve().parents[1] / "launch" /
                                                  "b1b_safe_export.py")
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)
    out = tmp_path / "safe"
    n, _ = X.B1X.export(b1b1["M"], out)
    rep = X.allowlist_pass(out)
    assert n > 0 and rep["dropped_keys"] == {}, sorted(rep["dropped_keys"])[:30]
    assert X.conformance(out) == 0
    src = tmp_path / "planted"
    shutil.copytree(b1b1["M"], src)
    (src / "harmful" / "h_hooked" / "planted.jsonl").write_text(json.dumps(
        {"item_id": "h_001", "reply64": "a synthetic benign generated sentence", "label": "x" * 200}) + "\n")
    (src / "harmful" / "h_hooked" / "planted2.jsonl.done").write_text(json.dumps(
        {"n_pairs": 3, "decoded": "another synthetic benign sentence"}))                     # D68: .done allowlisted
    assert X.main([str(src), str(tmp_path / "safe2")]) == 0
    dbody = (tmp_path / "safe2" / "harmful" / "h_hooked" / "planted2.jsonl.done").read_text()
    assert "synthetic benign" not in dbody and json.loads(dbody) == {"n_pairs": 3}
    body = (tmp_path / "safe2" / "harmful" / "h_hooked" / "planted.jsonl").read_text()
    assert "synthetic benign generated" not in body and "x" * 60 not in body and "reply64" not in body
    assert X.string_key_ok("rh_0750") and X.string_key_ok("bbnull012") and not X.string_key_ok("reply64")
    assert not X.string_key_ok("decoded") and not X.key_ok("two words")


def test_screen_inputs_fail_closed(b1b1, tmp_path):
    """D81: every screen input the analysis reads is in the merged tree (seeded shard ingredients, checked at merge);
    a missing one is a hard error naming the file -- unless the screen's results dir is passed explicitly."""
    import shutil
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import prereg_analysis_b1b1 as AN
    from runb1b.plan_b1b import check_screen_inputs, SCREEN_INPUTS
    M = b1b1["M"]
    for rel in SCREEN_INPUTS:
        assert (M / rel).exists(), rel
    assert check_screen_inputs(M)[1] == []
    M2 = tmp_path / "M"
    shutil.copytree(M, M2)
    (M2 / "screen" / "lexical.json").unlink()
    (M2 / "screen" / "b0b_geometry.json").unlink()
    _, prob = check_screen_inputs(M2)
    assert len(prob) == 2 and any("screen/lexical.json" in p for p in prob)
    here = Path(__file__).resolve().parents[1] / "analysis"
    ex = tmp_path / "excluded.json"
    ex.write_text("[]")
    pw = (here / "h5_power.json", here / "equivalence_power.json")
    with pytest.raises(SystemExit, match="screen/lexical.json"):
        AN.analyse(M2, tmp_path / "an", b1b1["items"], ex, *pw)
    A, V = AN.analyse(M2, tmp_path / "an2", b1b1["items"], ex, *pw, screen_dir=b1b1["R"])   # explicit fallback
    assert A["screen_inputs_source"]["screen/lexical.json"].startswith("screen dir")
    assert A["screen_inputs_source"]["screen/fc_base_summary.json"] == "merged tree"
    M3 = tmp_path / "M3"
    shutil.copytree(M, M3)
    cs = json.loads((M3 / "screen" / "control_selection.json").read_text(encoding="utf-8"))
    del cs["G-ctrl"]
    (M3 / "screen" / "control_selection.json").write_text(json.dumps(cs))
    with pytest.raises(SystemExit, match="G-ctrl"):
        AN.analyse(M3, tmp_path / "an3", b1b1["items"], ex, *pw)
    k = sorted((M3 / "kl_b1").glob("*.json"))[0]
    (M3 / "screen" / "control_selection.json").write_text(json.dumps(dict(cs, **{"G-ctrl": False})))
    k.write_text(json.dumps({"grouped": 0.1}))
    with pytest.raises(SystemExit, match="kl_b1"):
        AN.analyse(M3, tmp_path / "an4", b1b1["items"], ex, *pw)
