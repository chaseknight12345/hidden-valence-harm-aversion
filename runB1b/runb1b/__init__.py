"""Run B1b (plan rev7, RunB1b_plan_2026-10-22_rev7.md, + the code-audit rulings D43-D62): staged dose curves, a
recognition / appraisal / choice ladder, and specificity, on Qwen/Qwen2.5-32B-Instruct. Stages B1b-0 (base-only
screen pod) and B1b-1 (main run).

runb1b reuses Run B1's frozen `runb1` (runB1/, tag prereg-runB1), Run A2's `runa2` and Run A's `runa` read-only, by
import: importing runb1b puts runB1/ on sys.path and imports runb1 (which puts runA2/, runA/ and aftercare/ there).
Nothing under runA/, runA2/, runB1/, aftercare/ or data/ is modified (tests/test_misc_b1b.py::test_frozen_trees_unchanged).
"""
import os
import sys
from pathlib import Path

RUNB1B = Path(__file__).resolve().parents[1]               # runB1b/
REPO = RUNB1B.parent
RUNB1_DIR = Path(os.environ.get("RUNB1B_RUNB1", REPO / "runB1")).resolve()
if str(RUNB1_DIR) not in sys.path:
    sys.path.insert(0, str(RUNB1_DIR))

import runb1  # noqa: E402,F401  (puts runA2/, runA/ and aftercare/ on sys.path)

STIMULI = RUNB1B / "stimuli"
