"""Run B1 changes nothing that Run A / Run A2 froze: runA/, runA2/, aftercare/ and data/ are identical to tag
prereg-runA2 (git), and runb1 does not monkey-patch runa / runa2 at import time."""
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(shutil.which("git") is None, reason="no git")
def test_frozen_trees_unchanged():
    p = subprocess.run(["git", "diff", "--stat", "prereg-runA2", "--", "runA", "runA2", "aftercare", "data"], cwd=REPO,
                       capture_output=True, text=True)
    if p.returncode != 0 and "unknown revision" in p.stderr:
        pytest.skip("tag prereg-runA2 not available")
    assert p.returncode == 0 and p.stdout.strip() == "", p.stdout[-2000:]


def test_import_does_not_patch_runa():
    import runa.readouts as RO
    import runb1.hso as H
    import runb1.cli  # noqa: F401
    assert RO.block_items is H._orig_block_items                  # patched only inside b1_items()
    with H.b1_items():
        assert RO.block_items is H.hso_items
    assert RO.block_items is H._orig_block_items
