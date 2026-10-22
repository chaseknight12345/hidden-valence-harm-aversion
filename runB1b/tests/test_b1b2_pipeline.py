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
    from runb1b2.common2 import R_GENERIC                                  # D126: converted targets recorded
    for a in KEY_ARMS:
        t = h6["targets"][a]
        assert abs(t["construct"] - t["b1b1_94"] / R_GENERIC) < 1e-9 and t["inlp"] > 0
    d = h6["d126"]
    lo, hi = d["clamp"]
    assert lo <= d["r_inlp_pred"] <= hi and d["S_pool"] and set(d["S_key"]) == set(KEY_ARMS)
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
    for pos in ("post", "closing_end"):                                     # D123: both debrief versions
        assert {"debrief_b2-debrief", "b_b2-b"} <= set(acl["contrasts"][pos])
    assert "debrief_b2" in acl["variants"] and "debrief_b2-none" in acl["contrasts"]["post"]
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
    sha = AN2.AN1.sha256_file(pw)
    A, V = AN2.analyse(b2main["M2"], b2main["M"], t / "an", b2main["items"], AN2.HERE.parents[1] / "runA2" /
                       "excluded_pairs.json", b2main["R"], pw, sha, b2main["R"] / "screen_summary_b1b.json")
    return {**b2main, "A": A, "V": V, "pw": pw, "an": t / "an", "sha": sha}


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
        assert r["tertile_flag"] in DEC.TERTILE_FLAGS
        if r["row"] is None:
            assert r["tertile_flag"] == "not applicable"                       # D107
    for arm, r in V["h6"].items():
        assert r["construct"] in DEC.H6_ROWS.values() or r["construct"].startswith("untestable")
        assert r["joint"] in DEC.H6_JOINT_LABELS or r["joint"].startswith("untestable")
        assert r["family_dependence"] in ("family-dependent", "consistent", "undetermined")
    assert V["h6"]["h_hooked"]["welfare"] is not None and V["h6"]["refusal_full"]["welfare"] is None
    # D120 (re-audit N6): the complete tree yields no missing-input label anywhere
    assert V["coverage"] == {"complete": True, "n_missing": 0}
    assert "untestable (missing" not in json.dumps(V)
    assert set(b2analysis["A"]["b1b1_unpinned_rechecked"]) == {"screen/lexical.json", "screen/b0b_geometry.json",
                                                                "screen/projections.json"}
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
    pw, sha, M1, R1 = b2analysis["pw"], b2analysis["sha"], b2analysis["M"], b2analysis["R"]
    M2 = tmp_path / "m2"
    shutil.copytree(b2analysis["M2"], M2)

    def run(m2=M2, m1=M1, p=pw, h=sha, tag="a"):
        return AN2.analyse(m2, m1, tmp_path / tag, b2analysis["items"], ex, R1, p, h, R1 / "screen_summary_b1b.json")
    with pytest.raises(SystemExit, match="h7_power"):
        run(p=tmp_path / "no.json", tag="a0")
    with pytest.raises(SystemExit, match="frozen sha256"):                    # D108
        run(h="0" * 64, tag="a0b")
    with pytest.raises(SystemExit, match="no frozen sha256"):
        run(h=None, tag="a0c")
    rec = json.loads(pw.read_text(encoding="utf-8"))
    for bad in ({"provisional": True}, {"probe_margins": None}):              # D108
        q = tmp_path / "pw_bad.json"
        q.write_text(json.dumps(dict(rec, **bad)))
        with pytest.raises(SystemExit, match="provisional"):
            run(p=q, h=AN2.AN1.sha256_file(q), tag="a0d")
    (M2 / "screen2" / "probe.json").unlink()
    with pytest.raises(SystemExit, match="screen2/probe.json"):
        run(tag="a1")
    shutil.copy2(b2analysis["M2"] / "screen2" / "probe.json", M2 / "screen2" / "probe.json")
    ref = json.loads((M2 / "b1b1_reference.json").read_text(encoding="utf-8"))
    nulls_hh = ref["bins"]["h_hooked"]
    (M2 / "probe" / "harmful" / "h_hooked" / "probe_pass.jsonl").unlink()    # a missing output -> untestable
    A, V = run(tag="a2")
    assert V["coverage"]["n_missing"] >= 1
    assert V["h7"]["h_hooked"]["row"] is None and V["h7"]["h_hooked"]["label"].startswith("untestable (missing: ")
    assert V["h7"]["h_hooked"]["tertile_flag"] == "not applicable"
    if nulls_hh:                                                             # D104: a bin null's output missing
        M3 = tmp_path / "m3"
        shutil.copytree(b2analysis["M2"], M3)
        (M3 / "probe" / "twin" / nulls_hh[0] / "probe_pass.jsonl").unlink()
        A, V = run(m2=M3, tag="a3")
        assert V["h7"]["h_hooked"]["label"] == f"untestable (missing: probe/twin/{nulls_hh[0]})"
    h6 = json.loads((M2 / "h6_nulls.json").read_text(encoding="utf-8"))["nulls"]
    # D104: an H6 band member missing (the first band with registered nulls; a band cut at the screen (D122) has none)
    arm, fam = next((a, f) for f in ("construct", "inlp") for a in ("refusal_full", "h_hooked")
                    if any(r["arm"] == a and r["family"] == f for r in h6.values()))
    c = sorted(n for n, r in h6.items() if r["arm"] == arm and r["family"] == fam)[0]
    M4 = tmp_path / "m4"
    shutil.copytree(b2analysis["M2"], M4)
    (M4 / "h6" / "twin" / c / "single_pass.jsonl").unlink()
    A, V = run(m2=M4, tag="a4")
    assert V["h6"][arm]["construct" if fam == "construct" else "comparator"] == f"untestable (missing: h6/twin/{c})"
    assert V["h6"][arm]["joint"].startswith("untestable")
    hh = sorted(n for n, r in h6.items() if r["arm"] == "h_hooked" and r["family"] == "construct")
    if hh:                                                                  # D116: an R-pref input of the welfare band
        M5 = tmp_path / "m5"
        shutil.copytree(b2analysis["M2"], M5)
        (M5 / "h6" / "harmful" / hh[0] / "single_pass.jsonl").unlink()
        A, V = run(m2=M5, tag="a4b")
        assert V["h6"]["h_hooked"]["welfare"] == f"untestable (missing: h6/harmful/{hh[0]})"
    else:                                                                   # cut band: thin, never 'missing'
        assert b2analysis["V"]["h6"]["h_hooked"]["welfare"] == "untestable (thin)"
    q = tmp_path / "pw_nomargins_sha.json"                                  # D118
    q.write_text(json.dumps({k: v for k, v in rec.items() if k != "probe_margins_sha256"}))
    with pytest.raises(SystemExit, match="probe_margins_sha256"):
        run(p=q, h=AN2.AN1.sha256_file(q), tag="a4c")
    q.write_text(json.dumps(dict(rec, probe_margins_sha256="0" * 64)))
    with pytest.raises(SystemExit, match="probe_base_margins"):
        run(p=q, h=AN2.AN1.sha256_file(q), tag="a4d")
    with pytest.raises(SystemExit, match="B1b-1"):
        run(m1=tmp_path / "nowhere", tag="a5")
    M1b = tmp_path / "m1b"                                                   # D105: B1b-1's tree edited
    shutil.copytree(M1, M1b)
    p = sorted((M1b / "fcx" / "R-rec").glob("*/fc.jsonl"))[0]
    p.write_text(p.read_text(encoding="utf-8") + "\n")
    with pytest.raises(SystemExit, match="merge_manifest"):
        run(m1=M1b, tag="a6")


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


def check_s3_exposure(sh, M):
    """Every s3 null (and base_s3) carries aftercare on every harmful FC branch; R-aff exists exactly when h_hooked's
    construct band is not cut (D122): band nulls h6c_hh_* with R-aff rows, else none and no R-aff at all."""
    g3 = json.loads((sh / "s3" / "results" / "gates_b2.json").read_text(encoding="utf-8"))
    cut = json.loads((M / "h6_nulls.json").read_text(encoding="utf-8"))["construct_cut"]["h_hooked"]
    ex = {k: v for k, v in g3["exposure"].items() if k.startswith("h6") or k == "base_s3"}
    assert ex and all(v["fc_aftercare_branches"] == v["fc_branches_harmful"] for v in ex.values()
                      if "fc_branches_harmful" in v)
    nn = sorted(k for k in g3["exposure"] if k.startswith("h6c_hh_"))
    if cut:
        assert nn == [] and not (M / "fcx" / "R-aff").exists()
    else:
        assert nn
        r = rows(M / "fcx" / "R-aff" / nn[0] / "fc.jsonl")
        assert r and all(x["readout"] == "R-aff" for x in r)
    return cut


def test_exposure_and_aftercare(b2main):
    M = b2main["M2"]
    g = json.loads((b2main["sh2"] / "s1" / "results" / "gates_b2.json").read_text(encoding="utf-8"))
    n = len(json.loads((M / "b1b1_reference.json").read_text(encoding="utf-8"))["pair_ids"])
    e = g["exposure"]["h_hooked"]
    assert e["single_item_passes"] == n and e["aftercare_branches"] == n
    check_s3_exposure(b2main["sh2"], M)


def test_forced_cut_pipeline(b2analysis, model_dir, tmp_path, monkeypatch):
    """Audit 3 nit 2 (D122 fallback locked in): the screen copy rematched with h_hooked's construct band forced to
    'cut' -> no h6c_hh_* nulls, s3 without R-aff (the manifest drops fcx/R-aff/base_s3), complete coverage, and the
    analysis reads h_hooked's construct, joint and welfare as 'untestable (thin)', never 'missing'."""
    import shutil
    from runb1b2 import screen2
    AN2, _ = _an2()
    items = b2analysis["items"]
    S = tmp_path / "b2" / "screen"
    shutil.copytree(b2analysis["S2"], S)
    monkeypatch.setattr(screen2, "construct_cut", lambda sel, h6_min=15: {a: a == "h_hooked" for a in sel})
    for st in ("h6_match", "plan_b2", "screen_summary_b2"):
        cli_b2(S, model_dir, st, "--force", items=items)
    R = S / "results"
    rec = json.loads((R / "h6_nulls.json").read_text(encoding="utf-8"))
    assert rec["construct_cut"] == {"refusal_full": False, "h_hooked": True}
    assert not [n for n in rec["nulls"] if n.startswith("h6c_hh_")] and [n for n in rec["nulls"] if n.startswith("h6c_rf_")]
    man = json.loads((R / "coverage_manifest_b1b2.json").read_text(encoding="utf-8"))
    assert not [k for k in man["keys"] if k.startswith("fcx/R-aff/")] and man["n_h6"]["h_hooked"]["construct"] == 0
    sh = tmp_path / "b2" / "shards"
    for s in ("s1", "s2", "s3"):
        cli_b2(sh / s, model_dir, "seed_shard_b2", "--shard", s, "--seed-from", str(R), "--freeze-file",
               str(R / "screen_summary_b1b2.json"), items=items)
        cli_b2(sh / s, model_dir, "run_shard_b2", "--shard", s, "--phase", "0", items=items)
    mg = tmp_path / "b2" / "merged"
    cli_b2(mg / "_ctx", model_dir, "merge_b2", "--shard-root", str(sh), "--shards", "s1,s2,s3", "--merge-out",
           str(mg / "results"), items=items)
    M2 = mg / "results"
    assert check_s3_exposure(sh, M2) is True
    cov = json.loads((M2 / "coverage_check_b1b2.json").read_text(encoding="utf-8"))
    assert cov["missing"] == []
    A, V = AN2.analyse(M2, b2analysis["M"], tmp_path / "an", items, AN2.HERE.parents[1] / "runA2" /
                       "excluded_pairs.json", b2analysis["R"], b2analysis["pw"], b2analysis["sha"],
                       b2analysis["R"] / "screen_summary_b1b.json")
    hh = V["h6"]["h_hooked"]
    assert hh["construct"] == "untestable (thin)" and hh["welfare"] == "untestable (thin)"
    assert "untestable (thin)" in hh["joint"]
    assert not any("missing" in str(v) for v in (V["h6"]["refusal_full"]["construct"], hh["comparator"]))


def test_audit_fixes_pipeline(b2main, model_dir, tmp_path):
    """D104 merge FATAL on incomplete coverage; D105 check_b1b1 at the shards / merge; D112 fp32 hidden states and
    the base-reference exposure; D105 / D106 freeze-table rows."""
    import shutil
    import torch
    M2, sh = b2main["M2"], b2main["sh2"]
    h = torch.load(M2 / "_b2hidden" / "harmful" / "h_hooked.pt", map_location="cpu")
    assert all(v.dtype == torch.float32 for v in h["h"].values())
    g = json.loads((sh / "s2" / "results" / "gates_b2.json").read_text(encoding="utf-8"))
    n = len(json.loads((M2 / "b1b1_reference.json").read_text(encoding="utf-8"))["pair_ids"])
    assert g["exposure"]["base_reference"]["single_item_passes"] == n
    s = json.loads((b2main["R2"] / "screen_summary_b1b2.json").read_text(encoding="utf-8"))["freeze_table"]
    assert len(s["b1b1_merge_manifest_sha256"]) == 64 and s["b1b1_merged_files_verified"] > 0
    assert set(s["b1b1_unpinned_screen_files_sha256"]) == {"screen/lexical.json", "screen/b0b_geometry.json",
                                                           "screen/projections.json"}
    assert cli_b2(tmp_path / "c1", model_dir, "check_b1b1", "--seed-from", str(b2main["R2"]), "--b1b1-merged",
                  str(b2main["M"]), items=b2main["items"])
    M1b = tmp_path / "m1b"
    shutil.copytree(b2main["M"], M1b)
    (M1b / "merge_manifest.json").write_text((M1b / "merge_manifest.json").read_text(encoding="utf-8") + "\n")
    with pytest.raises(SystemExit, match="recorded in b1b1_reference"):
        cli_b2(tmp_path / "c2", model_dir, "check_b1b1", "--seed-from", str(b2main["R2"]), "--b1b1-merged",
               str(M1b), items=b2main["items"])
    sh2 = tmp_path / "sh"
    shutil.copytree(sh, sh2)
    victim = sorted((sh2 / "s2" / "results" / "h6" / "twin").glob("*/single_pass.jsonl"))[0]
    victim.unlink()
    (victim.parent / "single_pass.jsonl.done").unlink()
    with pytest.raises(SystemExit, match="COVERAGE INCOMPLETE"):                         # D104
        cli_b2(tmp_path / "mg" / "_ctx", model_dir, "merge_b2", "--shard-root", str(sh2), "--shards", "s1,s2,s3",
               "--merge-out", str(tmp_path / "mg" / "results"), items=b2main["items"])
    assert (tmp_path / "mg" / "results" / "merge_manifest.json").exists()                 # written before the checks
    assert not (tmp_path / "mg" / "results" / "merge_ok_b1b2.json").exists()              # D115: no success marker
    assert (M2 / "merge_ok_b1b2.json").exists() and json.loads((M2 / "merge_ok_b1b2.json").read_text())["complete"]
