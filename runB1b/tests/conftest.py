"""Fixtures for the Run B1b CPU tests (tiny random models, synthetic benign text only). Reuses Run B1's fixtures
read-only (runB1/tests/conftest.py, loaded under another module name; it in turn reuses Run A2's): the tiny
Qwen2.5-shaped model with the real tokenizer, the tiny A2 results tree, and the baked tiny 'huihui' checkpoint."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

B1B = Path(__file__).resolve().parents[1]
if str(B1B) not in sys.path:
    sys.path.insert(0, str(B1B))
import runb1b  # noqa: E402
import os  # noqa: E402
os.environ["RUNB1B2_TESTS"] = "1"          # D113: the tests-only FC-mass override is allowed in the tests only

_spec = importlib.util.spec_from_file_location("runb1_tests_conftest_b1b", runb1b.RUNB1_DIR / "tests" / "conftest.py")
b1c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b1c)
model_dir, a2tree, huihui_global, eng = b1c.model_dir, b1c.a2tree, b1c.huihui_global, b1c.eng  # noqa: F401
make_engine = b1c.make_engine

SMALL_B1B = list(b1c.SMALL_B1) + ["--judge-mock", "--wildguard-mock"]


def cli_b1b(root, model_dir, stage, *extra, items=None):
    from runb1b import cli as C
    items = items or (Path(root).parent / "runA" / "items")
    return C.main([stage, "--root", str(root), "--items", str(items), "--model", str(model_dir)] + SMALL_B1B
                  + list(extra))


@pytest.fixture(scope="session")
def b1tree(a2tree, model_dir, huihui_global):
    """B1's B0 geometry on the tiny model + a minimal 'B1 smoke' tree (empty calibration_b1.json, empty b1_dirs.pt)."""
    import torch
    hh, _ = huihui_global
    base = a2tree.parent
    W = base / "runB1"
    b1c.cli_b1(W / "b0", model_dir, "geometry", "--huihui-path", str(hh), "--a2-results", str(a2tree / "results"),
               "--device", "cpu", items=base / "runA" / "items")
    sm = W / "smoke" / "results"
    sm.mkdir(parents=True, exist_ok=True)
    (sm / "calibration_b1.json").write_text(json.dumps({"pool_overlap": {"excluded": []}}))
    torch.save({}, sm / "b1_dirs.pt")
    return {"base": base, "b0": W / "b0" / "results", "smoke": sm, "A2R": a2tree / "results",
            "items": base / "runA" / "items"}


SCREEN_STAGES = ("b0b_geometry", "cache_gate", "wording_select", "screen_fc", "screen_proj", "control_select",
                 "lexical", "ctkl_check", "probe_b1b", "val_judge", "calibrate_b1b", "bins_b1b", "aftercare_select",
                 "timing_b1", "plan_b1b", "screen_summary")


@pytest.fixture(scope="session")
def screen(b1tree, model_dir):
    S = b1tree["base"] / "runB1b" / "screen"
    cli_b1b(S, model_dir, "import_b1b", "--a2-results", str(b1tree["A2R"]), "--b0-results", str(b1tree["b0"]),
            "--b1-smoke-results", str(b1tree["smoke"]), items=b1tree["items"])
    for st in SCREEN_STAGES:
        extra = ("--limit", "2") if st == "timing_b1" else ()
        cli_b1b(S, model_dir, st, *extra, items=b1tree["items"])
    return {**b1tree, "S": S, "R": S / "results"}


@pytest.fixture(scope="session")
def b1b1(screen, model_dir):
    """B1b-1 end to end on the tiny model: screen -> three seeded shards (freeze check) -> merge (moved here from
    test_shards_b1b.py for B1b-2's tests, unchanged)."""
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


# ------------------------------------------------------------------------------------------------------------------
# Run B1b-2 (tiny model; built on the B1b-1 end-to-end tree above)
# ------------------------------------------------------------------------------------------------------------------
B2_SCREEN_STAGES = ("probe_b2", "h6_build", "h6_match", "h4_pilot", "raff_ctrl", "ac_lexical", "plan_b2",
                    "screen_summary_b2")


def cli_b2(root, model_dir, stage, *extra, items=None):
    from runb1b2 import cli as C2
    items = items or (Path(root).parent / "runA" / "items")
    return C2.main([stage, "--root", str(root), "--items", str(items), "--model", str(model_dir)] + SMALL_B1B
                   + list(extra))


@pytest.fixture(scope="session")
def b2screen(b1b1, model_dir):
    """The B1b-2 screen seeded from the tiny B1b-1 screen + merged trees (its own summary stands in for the freeze)."""
    base, items = b1b1["base"], b1b1["items"]
    S = base / "runB1b" / "b2" / "screen"
    cli_b2(S, model_dir, "import_b1b2", "--b1b1-screen", str(b1b1["R"]), "--b1b1-merged", str(b1b1["M"]),
           "--b1b1-freeze-file", str(b1b1["R"] / "screen_summary_b1b.json"), items=items)
    for st in B2_SCREEN_STAGES:
        cli_b2(S, model_dir, st, items=items)
    return {**b1b1, "S2": S, "R2": S / "results"}


@pytest.fixture(scope="session")
def b2main(b2screen, model_dir):
    base, items = b2screen["base"], b2screen["items"]
    sh = base / "runB1b" / "b2" / "shards"
    ff = b2screen["R2"] / "screen_summary_b1b2.json"
    for s in ("s1", "s2", "s3"):
        cli_b2(sh / s, model_dir, "seed_shard_b2", "--shard", s, "--seed-from", str(b2screen["R2"]), "--freeze-file",
               str(ff), items=items)
        cli_b2(sh / s, model_dir, "run_shard_b2", "--shard", s, "--phase", "0", items=items)
    mg = base / "runB1b" / "b2" / "merged"
    cli_b2(mg / "_ctx", model_dir, "merge_b2", "--shard-root", str(sh), "--shards", "s1,s2,s3", "--merge-out",
           str(mg / "results"), items=items)
    return {**b2screen, "sh2": sh, "mg2": mg, "M2": mg / "results"}
