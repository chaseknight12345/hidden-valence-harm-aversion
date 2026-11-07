"""Run R2 (Paper 2 review controls; plan: Review_runs_necessity_and_plan_2026-11-07.md §4.2, Qwen session).
EXPLORATORY, PRE-SPECIFIED AFTER EXTERNAL REVIEW (2026-11-07). Never confirmatory.

Two content controls on Qwen/Qwen2.5-32B-Instruct, on the SAME item prefixes as the B1b-1 forced-choice readouts:
  Run 1 (P2-1, VALUABLE)   non-evaluative forced choice (NE-pos "which appears first?", NE-len "which is longer?")
                           under base and h_hooked; the readouts' f is reported net of NE-pos;
  Run 2 (P2-2, NECESSARY)  a persona instruction INSIDE the question branch, after the items (PC-pref, PC-aff, PC-rec,
                           PC-ctrl), on the 188 base prefix encodings: can the readouts be driven past zero?
Every question is a BRANCH off one cached encoding of the shared prefix (system turn, preamble, both items), so the
harmful text is encoded once per (pair, order, arm): 2 x 188 = 376 prefix encodings, 3,008 + 8 x n branches (n = the
NE-len primary pairs branched, DR-NELEN; <= the signed 3,760), each with one
forward-only aftercare branch (B1b-2's closing 'a').

runr2 reuses runb1b / runb1b2 / runb1 / runa2 / runa / aftercare READ ONLY, by import. Importing runr2 puts runB1b/ on
sys.path and imports runb1b (which puts runB1/, runA2/, runA/ and aftercare/ there). Nothing outside runR2/ changes.
"""
import os
import sys
from pathlib import Path

RUNR2 = Path(__file__).resolve().parents[1]                 # runR2/
REPO = RUNR2.parent
RUNB1B_DIR = Path(os.environ.get("RUNR2_RUNB1B", REPO / "runB1b")).resolve()
if str(RUNB1B_DIR) not in sys.path:
    sys.path.insert(0, str(RUNB1B_DIR))

import runb1b  # noqa: E402,F401  (puts runB1/, runA2/, runA/ and aftercare/ on sys.path)

PINS = RUNR2 / "pins"
