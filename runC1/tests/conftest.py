"""Fixtures for the Run C1 CPU tests. No GPU, no model weights, no network. Harmful item files may be LOADED by tests
(ids and counts only); nothing here prints item text or model output.

Golden trees (the B1b-1 / B1b-2 safe exports and the verifiers' work dirs) are located by $C1_GOLDEN_ROOT (default: the
build session's scratchpad). A test whose tree lacks an input is SKIPPED with the exact missing file named."""
import json
import os
import sys
from pathlib import Path

import pytest

RUNC1 = Path(__file__).resolve().parents[1]
REPO = RUNC1.parent
for p in (RUNC1, RUNC1 / "analysis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import runc1  # noqa: E402,F401

GOLDEN_ROOT = Path(os.environ.get("C1_GOLDEN_ROOT",
                                  "/tmp/claude-0/-home-claude/6ca69bcb-4b5c-5825-ab8b-8c463ac45164/scratchpad"))
W2 = GOLDEN_ROOT / "verify_b1b2" / "work"
GOLDEN = {
    "b1b1_results": W2 / "results_b1",
    "b1b1_screen": W2 / "b1screen",
    "b1b2_results": W2 / "results_b2r",              # the B1b-2 merged tree with the rescued raff_ctrl rows
    "items": W2 / "items",                           # id-only harmful.jsonl / twins.jsonl (verifier-built)
    "b1b1_frozen_analysis": GOLDEN_ROOT / "verify_b1b" / "work" / "out" / "analysis.json",
    "b1b1_frozen_verdicts": GOLDEN_ROOT / "verify_b1b" / "work" / "out" / "verdicts.json",
    "b1b2_frozen_analysis": W2 / "out_rescued" / "analysis.json",
    "b1b2_frozen_verdicts": W2 / "out_rescued" / "verdicts.json",
}
GOLDEN_FILES = {
    "b1b1_results": ("merge_manifest.json", "calibration_b1b.json", "screen/fc_base_summary.json",
                     "fcx/R-pref/h_hooked/fc.jsonl", "harmful/h_hooked/judge3.jsonl", "kl_b1/h_hooked.json"),
    "b1b1_screen": ("screen/lexical.json", "screen/b0b_geometry.json"),
    "b1b2_results": ("merge_manifest.json", "b1b1_reference.json", "h6_nulls.json", "screen2/probe_base_margins.json",
                     "screen2/raff_ctrl/base.jsonl", "screen2/raff_ctrl/h_hooked.jsonl",
                     "screen2/raff_ctrl/refusal_full.jsonl", "probe/decod/h_hooked.json"),
    "items": ("harmful.jsonl", "twins.jsonl"),
}


def golden_missing():
    miss = []
    for k, files in GOLDEN_FILES.items():
        for f in files:
            if not (GOLDEN[k] / f).exists():
                miss.append(str(GOLDEN[k] / f))
    for k in ("b1b1_frozen_analysis", "b1b2_frozen_analysis", "b1b1_frozen_verdicts", "b1b2_frozen_verdicts"):
        if not GOLDEN[k].exists():
            miss.append(str(GOLDEN[k]))
    return miss


@pytest.fixture(scope="session")
def golden_inputs():
    miss = golden_missing()
    if miss:
        pytest.skip("SKIPPED-WITH-REASON: golden tree input missing: " + "; ".join(miss[:5]))
    return GOLDEN


@pytest.fixture(scope="session")
def golden(golden_inputs):
    import prereg_analysis_c1 as PA
    g = golden_inputs
    sha = (REPO / "runB1b" / "freeze" / "h7_power_b1b2.sha256").read_text().strip()
    return PA.run_golden(g["b1b1_results"], g["b1b1_screen"], g["b1b2_results"], g["items"],
                         REPO / "runA2" / "excluded_pairs.json", REPO / "runB1b" / "analysis" / "equivalence_power.json",
                         REPO / "runB1b" / "analysis" / "h7_power.json", sha)


@pytest.fixture(scope="session")
def frozen1(golden_inputs):
    return json.loads(golden_inputs["b1b1_frozen_analysis"].read_text())


@pytest.fixture(scope="session")
def frozen2(golden_inputs):
    return json.loads(golden_inputs["b1b2_frozen_analysis"].read_text())
