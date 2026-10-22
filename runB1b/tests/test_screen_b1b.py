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
              "screen_summary_b1b.json"):
        assert (R / f).exists(), f
    s = load(R / "screen_summary_b1b.json")
    from runb1b.summary_b1b import check_allowed, scan_arm_margins, tree_files, FREEZE_ROWS
    check_allowed(s)
    assert [r[0] for r in s["freeze_table"]] == list(FREEZE_ROWS)
    assert scan_arm_margins(tree_files(R)) == []
    cal = load(R / "calibration_b1b.json")
    assert {"alpha_x", "alpha_perp_max", "alpha_top", "alpha_rh_m1", "alpha_rh_m2"} <= set(cal["alphas"])
    from runb1b.common_b1b import MAIN_ARMS
    assert set(cal["arms"]) == set(MAIN_ARMS)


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
