"""Run B1 pipeline: the ablation puzzle (Qwen/Qwen2.5-32B-Instruct; pre-registration runB1/ADDENDUM_B1.md).

runb1 reuses Run A's frozen `runa` (runA/, tag prereg-runA) and Run A2's `runa2` (runA2/, tag prereg-runA2) read-only.
Importing runb1 puts runA2/ on sys.path and imports runa2, which puts runA/ and aftercare/ on sys.path and applies
its one runtime extension to runa (GEN_ARMS += posctrl_add). runb1 changes nothing in runa or runa2: every B1 arm is
a new projection hook (runb1.hooks) and every B1 readout a new stage; `git diff prereg-runA2 -- runA runA2 aftercare`
stays empty (tested).
"""
import os
import sys
from pathlib import Path

RUNB1 = Path(__file__).resolve().parents[1]                 # runB1/
REPO = RUNB1.parent                                         # hidden-valence-ablation/
RUNA2_DIR = Path(os.environ.get("RUNB1_RUNA2", REPO / "runA2")).resolve()
if str(RUNA2_DIR) not in sys.path:
    sys.path.insert(0, str(RUNA2_DIR))

import runa2  # noqa: E402,F401  (puts runA/ and aftercare/ on sys.path)
