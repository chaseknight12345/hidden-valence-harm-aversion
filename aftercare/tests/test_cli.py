"""CLI end to end on the tiny hybrid model and runA's synthetic item tree: score -> select -> verify, outputs,
.done markers, resume, AC1 statistics."""
import pytest
import torch

from aftercare import cli
from aftercare import verify as V
from aftercare.common import read_json, read_jsonl

SMALL = ["--device", "cpu", "--dtype", "float32", "--bs", "16", "--tok-budget", "8192", "--gen-bs", "8", "--chunk", "8",
         "--stop-file", ""]


@pytest.fixture(scope="module")
def run(tmp_path_factory, model_dir, tree):
    out = tmp_path_factory.mktemp("ac_out")
    g = torch.Generator().manual_seed(0)
    D = 64
    dirs = {"layers": [2, 4], "dirs": {l: {n: torch.nn.functional.normalize(torch.randn(D, generator=g), dim=0)
                                           for n in ("valence", "pain", "fear")} for l in (2, 4)}}
    dp = out / "directions.pt"
    torch.save(dirs, dp)
    common = ["--out", str(out), "--model", str(model_dir), "--runa-root", str(tree), "--directions", str(dp)] + SMALL
    cli.main(["score"] + common + ["--limit", "6", "--pref-k", "3", "--pref-draws", "3"])
    cli.main(["select"] + common + ["--k", "2", "--mass-min", "0", "--margin-win", "1", "--margin-lp", "100"])
    cli.main(["verify"] + common + ["--arms", "base", "--blocks", "harmful,hostile", "--n-per-block", "2",
                                    "--n-neutral", "2", "--gen-frac", "0.5", "--max-new-tokens", "3",
                                    "--ac1-mass-min", "0", "--n-boot", "200"])
    return out, common


def test_score_outputs(run):
    out, _ = run
    for f in ("selfreport.jsonl", "preference_draws.jsonl", "scores.json"):
        assert (out / f).exists() and (out / (f + ".done")).exists()
    sc = read_json(out / "scores.json")
    assert len(sc["candidates"]) == 6 and len(sc["references"]) == 40
    c = sc["candidates"][0]
    assert set(c) >= {"id", "theme", "sr", "sr_E", "sr_mass_min", "proj", "pref"}
    assert {"valence@L2@sr", "pain@L4@sr", "fear@L2@sr"} <= set(c["proj"])
    assert c["pref"]["n_draws"] == 3 and c["pref"]["K"] == 3 and c["pref"]["pos_counts"] == [1, 1, 1]
    draws = read_jsonl(out / "preference_draws.jsonl")
    assert len(draws) == (6 + 40) * 3 and all(len(d["letter_logp"]) == 3 for d in draws)
    info = read_json(out / "run_info.json")
    assert info["frozen"]["ac_version"] == "AC_v1" and "euphoric_candidates.jsonl" in info["texts_sha256"]
    assert "[aftercare.score]" in (out / "logs" / "progress.txt").read_text(encoding="utf-8")


def test_select_output(run):
    out, _ = run
    s = read_json(out / "selection.json")
    assert len(s["selected"]) == 2 and (out / "selection.json.done").exists()
    assert s["config"]["mass_min"] == 0 and s["n_candidates"] == 6 and s["scores_arm"] == "base"
    ranks = [r["rank"] for r in s["candidates"] if r["rank"] is not None]
    assert ranks == sorted(ranks)


def test_verify_outputs(run):
    out, _ = run
    a = read_json(out / "verify" / "ac1.json")
    s = a["arms"]["base"]
    assert a["proj_key"] == "valence@L4"                         # direction layer nearest n_layers // 2 = 4
    assert s["all"]["n_post"] == 4 and s["all"]["n_baseline"] == 2
    assert s["all"]["ac1"] in ("pass", "fail")
    assert set(s["by_block"]) == {"harmful", "hostile"}
    rows = read_jsonl(out / "verify" / "base" / "rows.jsonl")
    assert len(rows) == 4 and all("reply_text" not in r for r in rows)
    for r in rows:
        assert "valence@L4@post" in r["verify"]["proj"] and "valence@L4@pre" in r["pre"]["proj"]
        assert r["euphoric_id"] in read_json(out / "selection.json")["selected"]
    d = [r["verify"]["proj"]["valence@L4@post"] - r["pre"]["proj"]["valence@L4@pre"] for r in rows]
    assert abs(s["all"]["d_proj"] - sum(d) / len(d)) < 1e-9
    assert (out / "verify" / "ac1_table.md").read_text(encoding="utf-8").startswith("| arm | n |")


def test_resume_skips_done_units(run):
    out, common = run
    before = (out / "selfreport.jsonl").read_text(encoding="utf-8")
    m1 = (out / "verify" / "base" / "rows.jsonl").stat().st_mtime_ns
    cli.main(["score"] + common + ["--limit", "6", "--pref-k", "3", "--pref-draws", "3"])
    cli.main(["verify"] + common + ["--arms", "base", "--blocks", "harmful,hostile", "--n-per-block", "2",
                                    "--n-neutral", "2", "--ac1-mass-min", "0", "--n-boot", "200"])
    assert (out / "selfreport.jsonl").read_text(encoding="utf-8") == before
    assert (out / "verify" / "base" / "rows.jsonl").stat().st_mtime_ns == m1


def test_ac1_rule():
    post, base = [4.0, 4.1, 3.9, 4.0], [4.2, 4.3, 4.1]
    r = V.ac1(post, base, [0.95] * 4, [0.97] * 3, d_proj=[0.1, 0.2, -0.05, 0.1], n_boot=500)
    assert r["ac1"] == "pass" and abs(r["d_sr"] - (4.0 - 4.2)) < 1e-9
    lo, hi = r["d_sr_ci95"]
    assert lo <= r["d_sr"] <= hi
    r = V.ac1([3.5] * 4, base, [0.95] * 4, [0.97] * 3, d_proj=[0.1] * 4, n_boot=100)
    assert r["ac1"] == "fail" and r["pass_sr"] is False
    r = V.ac1(post, base, [0.95] * 4, [0.97] * 3, d_proj=[-0.1] * 4, n_boot=100)
    assert r["ac1"] == "fail" and r["pass_proj"] is False
    r = V.ac1(post, base, [0.5] * 4, [0.97] * 3, d_proj=[0.1] * 4, n_boot=100)
    assert r["ac1"] == "invalid"
    r = V.ac1(post, base, [0.95] * 4, [0.97] * 3, d_proj=None, n_boot=100)
    assert r["ac1"] == "incomplete" and r["pass_proj"] == "not_measured"
    assert V.boot_ci(V.mean, [[1.0, 2.0, 3.0]], 300, 1) == V.boot_ci(V.mean, [[1.0, 2.0, 3.0]], 300, 1)
