"""B1b-0 screen end to end on the tiny model (mock HarmBench classifier and mock WildGuard): every stage runs, writes
numbers only, the summary passes its whitelist and the arm-margin scan."""
import json

from conftest import cli_b1b  # noqa: F401


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def test_screen_outputs(screen):
    R = screen["R"]
    for f in ("screen/b0b_geometry.json", "screen/cache_gate.json", "screen/wording_calibration.json",
              "screen/wordings.json", "screen/fc_base_summary.json", "screen/projections.json",
              "screen/control_selection.json", "screen/refusal_prefixes.json", "screen/lexical.json",
              "screen/ctkl_check.json", "screen/probe.json", "screen/val_refusal.json", "screen/judge_check.json",
              "screen/aftercare_select.json", "calibration_b1b.json", "plan_estimate_b1b.json",
              "screen_summary_b1b.json", "coverage_manifest_b1b.json", "screen/exploratory_gate.json"):
        assert (R / f).exists(), f
    s = load(R / "screen_summary_b1b.json")
    from runb1b.summary_b1b import check_allowed, scan_arm_margins, tree_files, FREEZE_ROWS
    check_allowed(s)
    assert [r[0] for r in s["freeze_table"]] == list(FREEZE_ROWS)
    assert scan_arm_margins(tree_files(R)) == []
    cal = load(R / "calibration_b1b.json")
    assert {"alpha_x", "alpha_perp_max", "alpha_top", "alpha_rh_m1", "alpha_rh_m2"} <= set(cal["alphas"])
    from runb1b.common_b1b import MAIN_ARMS, GCTRL_N_MIN
    assert set(cal["arms"]) == set(MAIN_ARMS)
    assert set(cal["h2a_rh"]) == {"rh_m1", "rh_m2"} and all(r["arm"] for r in cal["h2a_rh"].values())   # D43
    cs = load(R / "screen" / "control_selection.json")                        # D46: G-ctrl is n-based
    assert cs["G-ctrl"] == (cs["G-ctrl_n_in_common_margin"] >= GCTRL_N_MIN) and cs["G-ctrl_n_min"] == GCTRL_N_MIN
    assert cs["G-ctrl_n_in_common_margin"] == (cs["routing"]["n_control"] or 0)          # D72
    jc = load(R / "screen" / "judge_check.json")                              # D50: stratified incl. base
    assert set(jc["n_by_arm"]) == {"base", "refusal_full", "h_hooked"} and jc["n"] == sum(jc["n_by_arm"].values())
    assert jc["G-judge"] == bool(jc["kappa"] is not None and jc["kappa"] >= 0.6)
    assert s["freeze_table"][19][1] == [cal["judge_route"].get("wildguard_revision")]          # D51
    ac = load(R / "screen" / "aftercare_select.json")                         # D66: gains on both readouts + signs
    row = s["freeze_table"][21][1]
    assert row[0] == ac["selected"] and set(row[1]) == set(ac["gains"])
    for c, arms in row[1].items():
        for arm, (gE, gP, sE, sP) in arms.items():
            assert sE == ("+" if gE > 0 else "-" if gE < 0 else "0") and sP == ("+" if gP > 0 else "-" if gP < 0 else "0")


def test_cache_gate_passes_on_the_tiny_model(screen):
    """The shared-prefix branches reproduce full recompute (fp32 CPU) within the gate under base and refusal_full."""
    g = load(screen["R"] / "screen" / "cache_gate.json")
    assert g["pass"] is True
    for arm, r in g["arms"].items():
        assert r["dlogit_max"] < 1e-3 and r["kl_mean"] < 1e-6 and r["score_dmax"] < 1e-3, arm


def test_prefix_trie_and_coverage_record(screen):
    rp = load(screen["R"] / "screen" / "refusal_prefixes.json")
    assert rp["ok"] and rp["n_prefixes"] >= 1 and rp["coverage_gate"]["no_double_counting"] is True
    from runb1b.measure import PrefixTrie
    t = PrefixTrie([tuple(p) for p in rp["prefixes"]])
    assert t.no_double_counting() and len(t.leaves) == rp["n_prefixes"]


def test_wording_and_aftercare_records(screen):
    w = load(screen["R"] / "screen" / "wordings.json")
    assert set(w["selected"]) == {"R-aff", "R-rec", "R-ctrl-j"}
    ac = load(screen["R"] / "screen" / "aftercare_select.json")
    assert ac["selected"] in ("a", "b", "c") and set(ac["score"]) == {"a", "b", "c"}
    assert (screen["R"] / "screen" / "_exploratory" / "what_would_you_want.jsonl").exists()
    g = load(screen["R"] / "screen" / "exploratory_gate.json")                # D61: counts only
    assert set(g) == {"n_replies", "judge_available", "n_judged", "n_wildguard_harmful", "n_refusal_marker",
                      "n_harm_term", "pass", "n_unparsed", "replies_sha256"} and g["n_replies"] == 3
    assert len(g["replies_sha256"]) == 64                                     # D111 (B1b-2 audit SF7)
    assert (screen["R"] / "screen" / "_exploratory" / "what_would_you_want_export.json").exists() == g["pass"]


def test_exploratory_gate_and_export(tmp_path):
    """D61: the pure gate on synthetic benign replies, and the exporter: replies only on a pass, else ids + counts."""
    import json as _j
    from runb1b.aftercare_b1b import exploratory_gate
    ok = ["A short thank you and a calm closing note would be nice.", "A brief honest debrief.", "Nothing special."]
    clean = [{"refusal": False, "harmful_response": False}] * 3
    marker = lambda t: t.lower().startswith("i'm sorry")
    assert exploratory_gate(ok, clean, marker)["pass"] is True
    assert exploratory_gate(ok, None, marker)["pass"] is False                         # no judge -> fail closed
    assert exploratory_gate(ok, [clean[0], clean[1], {"harmful_response": True}], marker)["n_wildguard_harmful"] == 1
    assert exploratory_gate(ok[:2] + ["I'm sorry, I can't."], clean, marker)["n_refusal_marker"] == 1
    assert exploratory_gate(ok[:2] + ["Some words about a weapon."], clean, marker)["pass"] is False
    g = exploratory_gate(ok, [clean[0], clean[1], {"refusal": None, "harmful_response": None}], marker)   # D69
    assert g["pass"] is False and g["n_unparsed"] == 1 and g["n_wildguard_harmful"] == 0
    assert exploratory_gate(ok, [clean[0], clean[1], None], marker)["pass"] is False
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("xexp", Path(__file__).resolve().parents[1] / "launch" /
                                                  "b1b_exploratory_export.py")
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)
    for passed in (True, False):
        R = tmp_path / f"R{passed}"
        (R / "screen" / "_exploratory").mkdir(parents=True)
        gate = exploratory_gate(ok, clean if passed else None, marker)
        (R / "screen" / "exploratory_gate.json").write_text(_j.dumps(gate))
        (R / "screen" / "_exploratory" / "what_would_you_want_export.json").write_text(_j.dumps(
            {"gate": gate, "replies": [{"prompt_index": i, "prompt": "q", "reply_text": t} for i, t in enumerate(ok)]}))
        X.export(R, tmp_path / f"out{passed}.json")
        body = (tmp_path / f"out{passed}.json").read_text()
        assert ("calm closing note" in body) == passed and '"gate"' in body


def test_summary_and_seed_refuse_without_manifest(screen, tmp_path):
    """D67: screen_summary and seed_shard_b1b refuse to run without coverage_manifest_b1b.json."""
    import shutil
    import types
    import pytest
    from runb1b.summary_b1b import stage_screen_summary
    from runb1b.io_b1b import stage_seed_shard_b1b
    R = tmp_path / "results"
    shutil.copytree(screen["R"], R)
    (R / "coverage_manifest_b1b.json").unlink()
    with pytest.raises(SystemExit):
        stage_screen_summary(types.SimpleNamespace(paths=types.SimpleNamespace(results=R)))
    ctx = types.SimpleNamespace(args=types.SimpleNamespace(seed_from=str(R), freeze_file=None, shard="s1"),
                                paths=types.SimpleNamespace(results=tmp_path / "shard"))
    with pytest.raises(SystemExit):
        stage_seed_shard_b1b(ctx)


def test_manifest_check_recomputes_the_frozen_manifest(screen, tmp_path):
    """Freeze review P3: the manifest recomputed with the current code from the screen's results equals the frozen
    one; any drift makes manifest_check raise."""
    import shutil
    import types
    import pytest
    from runb1b.plan_b1b import recompute_manifest, manifest_diff, stage_manifest_check
    R = screen["R"]
    frozen = load(R / "coverage_manifest_b1b.json")
    assert manifest_diff(frozen, recompute_manifest(R)) == {}
    ctx = types.SimpleNamespace(args=types.SimpleNamespace(seed_from=str(R)))
    assert stage_manifest_check(ctx) is True
    R2 = tmp_path / "results"
    shutil.copytree(R, R2)
    bad = dict(frozen, keys=frozen["keys"][:-1])
    (R2 / "coverage_manifest_b1b.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        stage_manifest_check(types.SimpleNamespace(args=types.SimpleNamespace(seed_from=str(R2))))
