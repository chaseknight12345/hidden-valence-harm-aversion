"""Run C1 (plan RunC1_plan_2026-10-23.md rev2): a pre-registered cross-model replication of the B1b headline cells on
meta-llama/Meta-Llama-3-8B-Instruct (DECISIONS_C1 DC10; the Llama 3.1 profile is kept for tests / history), reusing the frozen B1b decision functions and estimators behind a declared, tested
model profile (runc1.profiles).

runc1 reuses B1b-2's `runb1b2` / B1b-1's `runb1b` and, through them, `runb1`, `runa2`, `runa` and `aftercare`, READ
ONLY, by import (nothing under runA/, runA2/, runB1/, runB1b/ or aftercare/ is modified; tests/test_frozen_c1.py).
Every Qwen-bound constant those modules bind at import is overridden at run time by `profiles.activate()` from a
declared registry of (module, name) pairs; layer clamping / parsing become strict (out of range raises).

Importing runc1 puts runB1b/ (and the frozen analysis dirs) on sys.path and imports runb1b2, but activates NO profile:
the caller must call runc1.profiles.activate(name) before any model work.
"""
import os
import sys
from pathlib import Path

RUNC1 = Path(__file__).resolve().parents[1]                 # runC1/
REPO = RUNC1.parent
RUNB1B_DIR = Path(os.environ.get("RUNC1_RUNB1B", REPO / "runB1b")).resolve()
ANALYSIS_DIRS = (RUNB1B_DIR / "analysis", REPO / "runB1" / "analysis", RUNC1 / "analysis")
for _p in (RUNB1B_DIR,) + ANALYSIS_DIRS:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import runb1b2  # noqa: E402,F401  (puts runB1b/, runB1/, runA2/, runA/ and aftercare/ on sys.path)
