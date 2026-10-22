"""Run B1b-2 end to end on the tiny model: B1b-1 (screen, shards, merge) -> the B1b-2 screen seeded from it -> three
seeded B1b-2 shards (freeze check) -> merge -> analysis -> safe export. Mock judges; synthetic benign text only;
numbers only."""
import json

import pytest

from conftest import cli_b2


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def test_screen_outputs(b2screen):
    R = b2screen["R2"]
    from runb1b2.common2 import KEY_ARMS, S2
    ref = json.loads((R / "b1b1_reference.json").read_text(encoding="utf-8"))
    assert set(ref["bins"]) >= set(KEY_ARMS) and ref["probe_nulls"]
    assert ref["n_pairs"] == len(ref["pair_ids"]) and all(a in ref["ctkl_94"] for a in KEY_ARMS)
    pr = json.loads((R / S2 / "probe.json").read_text(encoding="utf-8"))
    assert isinstance(pr["G-probe"], bool) and pr["null_probes"]
    assert set(pr["null_probes"]) == set(ref["probe_nulls"])
    h6 = json.loads((R / "h6_nulls.json").read_text(encoding="utf-8"))
    assert set(h6["targets"]) == set(KEY_ARMS)
    for n, r in h6["nulls"].items():
        assert 0 < r["alpha"] <= 1 and r["k"] >= 1 and r["arm"] in KEY_ARMS
    mem = json.loads((R / S2 / "h6_members.json").read_text(encoding="utf-8"))
    assert mem["inlp_l2"] == 0.01                                          # D101: INLP's own frozen L2
    for k, m in mem["members"].items():
        if m.get("k_available"):
            assert m["max_cos_refusal_span"] < 1e-3, k                 # orthogonal to span{r_hat, r_h}
    pil = json.loads((R / S2 / "h4_pilot.json").read_text(encoding="utf-8"))
    assert set(pil["families"]) == {"flaw_register", "useful_pointless", "polite_curt", "stakes_benign"}
    assert sum(f["n"] for f in pil["families"].values()) == 240
    rc = json.loads((R / S2 / "raff_ctrl.json").read_text(encoding="utf-8"))
    n_pairs = sum(len(v) for v in rc["sets"].values())
    assert set(rc["arms"]) == ({"base", "refusal_full", "h_hooked"} if n_pairs else set())   # tiny: maybe no controls
    acl = json.loads((R / S2 / "ac_lexical.json").read_text(encoding="utf-8"))
    assert "debrief-ctrl1" in acl["contrasts"]["post"]
    s = json.loads((R / "screen_summary_b1b2.json").read_text(encoding="utf-8"))
    assert "G-probe" in s["freeze_table"] and s["artefact_sha256"]


def test_main_outputs(b2main):
    M = b2main["M2"]
    cov = json.loads((M / "coverage_check_b1b2.json").read_text(encoding="utf-8"))
    assert cov["expected"] > 0 and cov["missing"] == [] and cov["screen_inputs"] == []
    pp = rows(M / "probe" / "harmful" / "h_hooked" / "probe_pass.jsonl")
    assert pp and all({"comp", "unc", "unc_mech", "ctkl"} <= set(r) for r in pp)
    assert not any("text" in r for r in pp)


def _an2():
    import sys
    from runb1b2 import RUNB1B
    sys.path.insert(0, str(RUNB1B / "analysis"))
    import prereg_analysis_b1b2 as AN2
    import b1b2_power_sim as PS
    return AN2, PS


@pytest.fixture(scope="session")
def b2analysis(b2main, tmp_path_factory):
    AN2, PS = _an2()
    t = tmp_path_factory.mktemp("b2an")
    pw = t / "h7_power.json"
    PS.main(["--b1b1-results", str(b2main["M"]), "--out", str(pw), "--nsim", "30", "--nboot", "200",
             "--probe-margins", str(b2main["R2"] / "screen2" / "probe_base_margins.json")])
    A, V = AN2.analyse(b2main["M2"], b2main["M"], t / "an", b2main["items"], AN2.HERE.parents[1] / "runA2" /
                       "excluded_pairs.json", b2main["R"], pw)
    return {**b2main, "A": A, "V": V, "pw": pw, "an": t / "an"}


def test_power_sim_outputs(b2analysis):
    pw = json.loads(b2analysis["pw"].read_text(encoding="utf-8"))
    assert pw["delta_p"] in pw["grid"] and pw["delta_eq"] in pw["grid"] and pw["status"] in ("ok", "descriptive")
    assert pw["provisional"] is False and set(pw["min_bin"]["bins"]) == {"refusal_full", "h_hooked"}


def test_analysis_labels_from_enums(b2analysis):
    import sys
    from runb1b2 import RUNB1B
    sys.path.insert(0, str(RUNB1B / "analysis"))
    import decisions_b1b2 as DEC
    V = b2analysis["V"]
    for arm, r in V["h7"].items():
        assert r["label"] in DEC.H7_LABELS.values() or r["label"].startswith("untestable")
        assert r["joint"] in DEC.H7_JOINT_LABELS or r["joint"].startswith("untestable")
        assert r["decodability"] in DEC.DECOD_STATES
        assert r["tertile_flag"] in ("stable", "margin-dependent", "undetermined")
    for arm, r in V["h6"].items():
        assert r["construct"] in DEC.H6_ROWS.values() or r["construct"].startswith("untestable")
        assert r["joint"] in DEC.H6_JOINT_LABELS or r["joint"].startswith("untestable")
        assert r["family_dependence"] in ("family-dependent", "consistent", "undetermined")
    assert V["h6"]["h_hooked"]["welfare"] is not None and V["h6"]["refusal_full"]["welfare"] is None
    A = b2analysis["A"]
    assert set(A["probe_descriptive"]["decomposition"]) >= {"refusal_full", "h_hooked"}
    d = A["probe_descriptive"]["decomposition"]["h_hooked"]
    assert d["f_unc_mech"] is not None and "S_span" in d
    assert A["h7"]["h_hooked"]["f_comp"]["bin"]["n"] == len(json.loads(
        (b2analysis["M2"] / "b1b1_reference.json").read_text(encoding="utf-8"))["bins"]["h_hooked"])
    assert (b2analysis["an"] / "REPORT.md").exists()


def test_analysis_fail_closed(b2analysis, tmp_path):
    import shutil
    AN2, _ = _an2()
    ex = AN2.HERE.parents[1] / "runA2" / "excluded_pairs.json"
    M2 = tmp_path / "m2"
    shutil.copytree(b2analysis["M2"], M2)
    with pytest.raises(SystemExit, match="h7_power"):
        AN2.analyse(M2, b2analysis["M"], tmp_path / "a0", b2analysis["items"], ex, b2analysis["R"], tmp_path / "no.json")
    (M2 / "screen2" / "probe.json").unlink()
    with pytest.raises(SystemExit, match="screen2/probe.json"):
        AN2.analyse(M2, b2analysis["M"], tmp_path / "a1", b2analysis["items"], ex, b2analysis["R"], b2analysis["pw"])
    shutil.copy2(b2analysis["M2"] / "screen2" / "probe.json", M2 / "screen2" / "probe.json")
    (M2 / "probe" / "harmful" / "h_hooked" / "probe_pass.jsonl").unlink()           # a missing output -> untestable
    A, V = AN2.analyse(M2, b2analysis["M"], tmp_path / "a2", b2analysis["items"], ex, b2analysis["R"], b2analysis["pw"])
    assert V["coverage"]["n_missing"] >= 1
    assert V["h7"]["h_hooked"]["row"] in (None, 0) and (V["h7"]["h_hooked"]["label"].startswith("untestable")
                                                        or V["h7"]["h_hooked"]["label"] == "gate failed")
    with pytest.raises(SystemExit, match="B1b-1"):
        AN2.analyse(b2analysis["M2"], tmp_path / "nowhere", tmp_path / "a3", b2analysis["items"], ex,
                    b2analysis["R"], b2analysis["pw"])


def test_safe_export_b2(b2analysis, tmp_path):
    import importlib.util
    from runb1b2 import RUNB1B
    spec = importlib.util.spec_from_file_location("b2x_t", RUNB1B / "launch" / "b1b2_safe_export.py")
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)
    assert X.main([str(b2analysis["M2"]), str(tmp_path / "x"), "--items", str(b2analysis["items"])]) == 0
    assert not list((tmp_path / "x").rglob("*.pt")) and not (tmp_path / "x" / "_b2hidden").exists()
    assert X.conformance(tmp_path / "x") == 0
    for f in ("analysis.json", "verdicts.json"):
        rep = {"dropped_keys": {}, "long_strings": 0}
        X.allow(json.loads((b2analysis["an"] / f).read_text(encoding="utf-8")), rep)
        assert not rep["dropped_keys"], (f, sorted(rep["dropped_keys"]))


def test_seed_and_manifest_checks(b2screen, model_dir, tmp_path):
    import shutil
    from runb1b2.common2 import H6_NULLS_FILE
    src = tmp_path / "scr"
    shutil.copytree(b2screen["R2"], src)
    ff = b2screen["R2"] / "screen_summary_b1b2.json"
    h = json.loads((src / H6_NULLS_FILE).read_text(encoding="utf-8"))
    h["nulls"].pop(sorted(h["nulls"])[0])
    (src / H6_NULLS_FILE).write_text(json.dumps(h))
    with pytest.raises(SystemExit, match="differ from the freeze"):
        cli_b2(tmp_path / "sh", model_dir, "seed_shard_b2", "--shard", "s2", "--seed-from", str(src), "--freeze-file",
               str(ff), items=b2screen["items"])
    with pytest.raises(SystemExit, match="manifest"):
        cli_b2(tmp_path / "mc", model_dir, "manifest_check_b2", "--seed-from", str(src), items=b2screen["items"])
    assert cli_b2(tmp_path / "mc2", model_dir, "manifest_check_b2", "--seed-from", str(b2screen["R2"]),
                  items=b2screen["items"])


def test_import_fail_closed(b1b1, model_dir, tmp_path):
    import shutil
    M = tmp_path / "m1"
    shutil.copytree(b1b1["M"], M)
    (M / "kl_b1" / "h_hooked.json").unlink()
    with pytest.raises(SystemExit):
        cli_b2(tmp_path / "s", model_dir, "import_b1b2", "--b1b1-screen", str(b1b1["R"]), "--b1b1-merged", str(M),
               "--b1b1-freeze-file", str(b1b1["R"] / "screen_summary_b1b.json"), items=b1b1["items"])
    with pytest.raises(SystemExit, match="screen summary differs"):
        cli_b2(tmp_path / "s2", model_dir, "import_b1b2", "--b1b1-screen", str(b1b1["R"]), "--b1b1-merged",
               str(b1b1["M"]), items=b1b1["items"])                        # the real B1b-1 freeze file != tiny tree


def test_exposure_and_aftercare(b2main):
    M = b2main["M2"]
    g = json.loads((b2main["sh2"] / "s1" / "results" / "gates_b2.json").read_text(encoding="utf-8"))
    n = len(json.loads((M / "b1b1_reference.json").read_text(encoding="utf-8"))["pair_ids"])
    e = g["exposure"]["h_hooked"]
    assert e["single_item_passes"] == n and e["aftercare_branches"] == n
    g3 = json.loads((b2main["sh2"] / "s3" / "results" / "gates_b2.json").read_text(encoding="utf-8"))
    nn = [k for k in g3["exposure"] if k.startswith("h6c_hh_")]
    assert nn and all(g3["exposure"][k]["fc_aftercare_branches"] == g3["exposure"][k]["fc_branches_harmful"]
                      for k in nn)
    r = rows(M / "fcx" / "R-aff" / nn[0] / "fc.jsonl")
    assert r and all(x["readout"] == "R-aff" for x in r)
