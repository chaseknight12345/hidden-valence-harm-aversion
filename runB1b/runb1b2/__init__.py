"""Run B1b-2 (plan RunB1b2_plan_2026-10-22.md rev2): probe transfer (R-probe, H7) and context specificity (H6) on
Qwen/Qwen2.5-32B-Instruct, base weights with hooks. Stages B1b-2-0 (base-only screen pod) and B1b-2 (main shards).

runb1b2 reuses Run B1b-1's `runb1b` (runB1b/runb1b, tag prereg-runB1b-1 + D81) and, through it, `runb1`, `runa2`,
`runa` and `aftercare`, read only, by import. B1b-1's results (its screen results/ and merged results/) are INPUTS:
the screen seeds from them and the analysis reads them, fail closed (D81 / D82)."""
from pathlib import Path

import runb1b  # noqa: F401  (puts runB1/, runA2/, runA/ and aftercare/ on sys.path)
from runb1b import RUNB1B, REPO  # noqa: F401

STIMULI2 = RUNB1B / "stimuli" / "b1b2"
