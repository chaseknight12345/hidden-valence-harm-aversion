"""End to end on the tiny model: A2 ingredients -> B0 -> smoke -> three shards (s2 with a tiny baked 'huihui') -> merge ->
analysis -> safe export. Plus: shard determinism, the smoke allow-list scan (with planted leaks), the merge conflict
check and the stale-gates guard."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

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
    assert len(list((S2 / "fc").glob("null*/fc.jsonl.done"))) == 14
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
    d = json.loads((S2 / "fc" / "null01" / "aftercare.jsonl.done").read_text())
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
    assert V["decision"] in AN.ROWS
    assert set(A["classes"]) == {"refusal_full", "h_hooked", "h_klmatch", "r_boost", "h_off", "span2", "multi_r"}
    assert A["G_fid"]["criteria"].keys() >= {"kl", "refusal_classifier", "refusal_marker", "fc_f_ci_overlap",
                                             "p1_did_ci_overlap_fwd", "p1_did_ci_overlap_rev"}
    assert A["p1"]["a2_reuse"]["fingerprints"]["status"] == "ok"
    assert A["p1"]["a2_reuse"]["reproduction"]["base"]["max_abs"] < 1e-4      # same tiny model, same code
    assert "balance_r_hat_projection" in A["hso"] and A["hso"]["arms"]
    rep = (run["mg"] / "analysis" / "REPORT.md").read_text()
    assert "Decision" in rep


def test_merge_manifest_and_per_shard(run):
    mm = json.loads((run["mg"] / "results" / "merge_manifest.json").read_text())
    assert mm["complete"] == {"s1": True, "s2": True, "s3": True}
    assert "g2_precheck.json" in mm["per_shard"]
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
