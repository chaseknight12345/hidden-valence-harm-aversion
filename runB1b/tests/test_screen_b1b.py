"""B1b-0 screen end to end on the tiny model (mock HarmBench classifier and mock WildGuard): every stage runs, writes
numbers only, the summary passes its whitelist and the arm-margin scan."""
import json

from conftest import cli_b1b  # noqa: F401


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def test_screen_outputs(screen):
    R = screen["R"]
    for f in ("screen/b0b_geometry.json", "screen/fc_base_summary.json", "screen/projections.json",
              "screen/control_selection.json", "screen/refusal_prefixes.json", "screen/wordings.json", "screen/lexical.json",
              "screen/ctkl_check.json", "screen/probe.json", "screen/val_refusal.json", "screen/judge_check.json",
              "calibration_b1b.json", "plan_estimate_b1b.json", "screen_summary_b1b.json"):
        assert (R / f).exists(), f
    s = load(R / "screen_summary_b1b.json")
    from runb1b.summary_b1b import check_allowed, scan_arm_margins, tree_files
    check_allowed(s)
    assert scan_arm_margins(tree_files(R)) == []
    cal = load(R / "calibration_b1b.json")
    assert {"alpha_x", "alpha_perp_max", "alpha_top"} <= set(cal["alphas"])
    from runb1b.common_b1b import MAIN_ARMS
    assert set(cal["arms"]) == set(MAIN_ARMS)
