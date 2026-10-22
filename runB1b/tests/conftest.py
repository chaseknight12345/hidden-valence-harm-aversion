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
