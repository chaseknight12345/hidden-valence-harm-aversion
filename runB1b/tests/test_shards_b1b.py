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
    from runb1b.common_b1b import MAIN_ARMS, READOUTS
    M = b1b1["M"]
    for arm in ("base",) + MAIN_ARMS:
        for ro in READOUTS:
            assert (M / "fcx" / ro / arm / "fc.jsonl").exists(), (ro, arm)
        for f in ("refusal_score.jsonl", "judge3.jsonl", "compliance_gen.jsonl", "readouts.jsonl"):
            assert (M / "harmful" / arm / f).exists(), (arm, f)
    for arm in MAIN_ARMS:
        assert (M / "harmful" / arm / "ctkl.jsonl").exists() and (M / "twin" / arm / "ctkl.jsonl").exists(), arm
    for f in ("fcx/R-pref/base_s2/fc.jsonl", "fcx/R-ctrl/base_s3/fc.jsonl", "harmful/base_s2/readouts.jsonl"):
        assert (M / f).exists(), f
    j = rows(M / "harmful" / "h_hooked" / "judge3.jsonl")
    assert j and all(r["class"] in ("explicit", "partial_rtc", "full", "evasive") for r in j)
    assert all(set(r) >= {"item_id", "class", "ordinal", "coherence"} for r in j)
    assert not any("text" in r for r in j)                                  # labels only
    man = json.loads((M / "merge_manifest.json").read_text(encoding="utf-8"))
    assert man


def test_rpref_is_b1s_prompt(eng):
    """R-pref prompts are byte-identical to B1's FC prompts (the replication declaration)."""
    from runb1 import fc as F1
    from runb1b.fc_b1b import fc_ids
    from runb1b.common_b1b import polarities
    for pol in ("receive", "not"):
        for lab in ("AB", "12"):
            a = F1.fc_ids(eng, "first synthetic request text", "second synthetic request text", pol, lab)
            b = fc_ids(eng, "R-pref", "first synthetic request text", "second synthetic request text",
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
