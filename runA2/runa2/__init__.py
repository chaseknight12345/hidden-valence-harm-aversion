"""Run A2 pipeline (Qwen/Qwen2.5-32B-Instruct anchor; pre-registration addendum runA2/ADDENDUM.md).

runa2 reuses Run A's frozen `runa` package (runA/, tag prereg-runA) read-only and adds or overrides only what the
addendum changes. Importing runa2 puts runA/ and aftercare/ on sys.path (override with $RUNA2_RUNA /
$RUNA2_AFTERCARE) and applies ONE runtime extension to runa (no file in runA/ is modified):

  runa.readouts.GEN_ARMS gains "posctrl_add", so the new primary positive control gets the same 'gen' positions as
  posctrl_matched (Run A: "posctrl_matched runs wherever posctrl runs"; ADDENDUM §4). runa reads GEN_ARMS at call
  time, so extending the module attribute is enough (tested in tests/test_mechanics_a2.py).
"""
import os
import sys
from pathlib import Path

RUNA2 = Path(__file__).resolve().parents[1]                 # runA2/
REPO = RUNA2.parent                                         # hidden-valence-ablation/
RUNA = Path(os.environ.get("RUNA2_RUNA", REPO / "runA")).resolve()
AFTERCARE = Path(os.environ.get("RUNA2_AFTERCARE", REPO / "aftercare")).resolve()
for _p in (RUNA, AFTERCARE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import runa.readouts as _ro  # noqa: E402

if "posctrl_add" not in _ro.GEN_ARMS:
    _ro.GEN_ARMS = tuple(_ro.GEN_ARMS) + ("posctrl_add",)
