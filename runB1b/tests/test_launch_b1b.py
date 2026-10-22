"""B1b launchers: `bash -n`, DRY RUNS (RUNB1B_DRYRUN=1: no downloads, pip, watchdog or pod stop) of b1b0.sh, shard.sh
(s1, s2, s3) and merge.sh with a stubbed `python -m runb1b.cli` (every other python call goes to the real
interpreter) in a scratch tree: stage order, preconditions (B1 inputs, the freeze files), the HF cache fix and disk
assertion calls, and every stage named in a launcher exists in the CLI. Skipped without bash."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

B1B = Path(__file__).resolve().parents[1]
LAUNCH = B1B / "launch"
sys.path.insert(0, str(B1B.parent / "runA2" / "tests"))
from test_launch_a2 import find_bash, posix, write_stub  # noqa: E402

BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="no bash")

STUB_PY = r'''#!/bin/bash
if [ "$1" = "-m" ] && [ "$2" = "runb1b.cli" ]; then
  echo "$*" >> "$STUB_LOG"
  st=$3; root=""; shard=""; phase=""; prev=""; mout=""
  for a in "$@"; do
    [ "$prev" = "--root" ] && root=$a; [ "$prev" = "--shard" ] && shard=$a; [ "$prev" = "--phase" ] && phase=$a
    [ "$prev" = "--merge-out" ] && mout=$a; prev=$a
  done
  case "$st" in
    screen_summary) echo '{"freeze_table": [["x", 1]]}' > "$root/results/screen_summary_b1b.json" ;;
    seed_shard_b1b) echo '{"judge_route": {"route": "fallback"}}' > "$root/results/calibration_b1b.json" ;;
    run_shard) mkdir -p "$root/results/blocks"; echo 1 > "$root/results/blocks/${shard}_p${phase}.done" ;;
    merge_b1b) mkdir -p "$mout"; echo '{}' > "$mout/merge_manifest.json" ;;
  esac
  exit 0
fi
exec "$REAL_PY" "$@"
'''


def make_w(tmp_path):
    ws = tmp_path / "ws"
    hva = ws / "hva"
    w = hva / "runB1b"
    (w / "launch").mkdir(parents=True)
    a2r = hva / "runA2" / "results"
    (a2r / "calibrate").mkdir(parents=True)
    (a2r / "calibrate" / "kl_reference.pt").write_text("x")
    for f in ("runB1/b0/results/geometry/geometry_b0.json", "runB1/smoke/results/calibration_b1.json",
              "runB1/tok_qwen25/MANIFEST.json"):
        (hva / f).parent.mkdir(parents=True, exist_ok=True)
        (hva / f).write_text("{}")
    stub = tmp_path / "stub"
    stub.mkdir()
    write_stub(stub, "python", STUB_PY)
    write_stub(stub, "curl", '#!/bin/bash\necho 200\n')
    write_stub(stub, "nvidia-smi", '#!/bin/bash\necho GPU\n')
    return ws, w, stub


def run_script(tmp_path, ws, w, stub, script, extra_env=None, timeout=300):
    log = tmp_path / "stub.log"
    env = dict(os.environ, RUNB1B_DRYRUN="1", RUNB1B_WORKSPACE=posix(ws), RUNB1B_W=posix(w),
               RUNB1B_HVA=posix(ws / "hva"), RUNB1B_HF_ROOT=posix(tmp_path / "hf"),
               RUNB1B_JUDGE_ROOT=posix(tmp_path / "j"), RUNB1B_PULL_WAIT_S="0", STUB_LOG=posix(log),
               REAL_PY=posix(sys.executable), PYTHONPATH=str(B1B), MSYS_NO_PATHCONV="1", **(extra_env or {}))
    env.pop("HF_TOKEN", None)
    cmd = f'export PATH="$(cygpath -u "{posix(stub)}" 2>/dev/null || echo "{posix(stub)}"):$PATH"; ' \
          f'cd "{posix(B1B)}" && bash "{posix(LAUNCH / script)}"'
    p = subprocess.run([BASH, "-c", cmd], env=env, capture_output=True, text=True, timeout=timeout)
    lines = log.read_text().splitlines() if log.exists() else []
    if log.exists():
        log.unlink()
    return p, lines


def stages(lines):
    return [ln.split()[2] for ln in lines if ln.startswith("-m runb1b.cli")]


def progress(w, run):
    p = w / run / "logs" / "progress.txt"
    return p.read_text(errors="replace") if p.exists() else ""


@pytest.mark.parametrize("script", ["lib.sh", "b1b0.sh", "shard.sh", "merge.sh"])
def test_bash_syntax(script):
    p = subprocess.run([BASH, "-n", posix(LAUNCH / script)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_every_launcher_stage_exists():
    from runb1b.cli import stage_fn
    names = set()
    for f in ("b1b0.sh", "shard.sh", "merge.sh"):
        t = (LAUNCH / f).read_text()
        names |= set(re.findall(r"\bstage (\w+)", t))
        for m in re.findall(r"for st in ([\w ]+); do", t):
            names |= set(m.split())
    names -= {"at", "st"}
    for n in sorted(names | {"merge_b1b"}):
        assert callable(stage_fn(n)), n


def test_screen_dry_run(tmp_path):
    ws, w, stub = make_w(tmp_path)
    p, lines = run_script(tmp_path, ws, w, stub, "b1b0.sh")
    st = stages(lines)
    assert st == ["import_b1b", "load", "b0b_geometry", "cache_gate", "wording_select", "screen_fc", "screen_proj",
                  "control_select", "lexical", "ctkl_check", "probe_b1b", "val_judge", "calibrate_b1b", "bins_b1b",
                  "aftercare_select", "timing_b1", "plan_b1b", "screen_summary"], (st, p.stdout[-2000:], p.stderr[-2000:])
    prog = progress(w, "screen")
    assert "SCREEN DONE" in prog and "hf_cleanup" in prog and "disk assertion skipped" in prog
    assert "HF_TOKEN not set" in prog or "no WildGuard" in prog
    assert any("--b1-smoke-results" in ln for ln in lines if " import_b1b " in ln)
    assert (w / "screen" / "DONE").exists()
    assert "exploratory export" in prog                                      # D61: attempted (fails closed here)


def test_disk_and_wildguard_pin_wiring():
    """D55: the disk assertion's default is 120 GB and the README asks for a >= 150 GB container disk; D51: shard.sh
    exports the screen's WildGuard revision and setup_wildguard downloads exactly it."""
    lib, sh = (LAUNCH / "lib.sh").read_text(), (LAUNCH / "shard.sh").read_text()
    assert "MIN_FREE_GB=${RUNB1B_MIN_FREE_GB:-120}" in lib and "sha=$WG_PINNED_SHA" in lib
    assert "export WG_PINNED_SHA" in sh and "wildguard_revision" in sh and "no pinned revision" in sh
    assert "containerDiskInGb: 150" in (B1B / "README.md").read_text(encoding="utf-8")


def test_shard_refuses_without_freeze(tmp_path):
    ws, w, stub = make_w(tmp_path)
    (w / "screen" / "results").mkdir(parents=True)
    (w / "screen" / "results" / "screen_summary_b1b.json").write_text("{}")
    p, lines = run_script(tmp_path, ws, w, stub, "shard.sh", {"SHARD": "s1"})
    assert stages(lines) == [] and "FROZEN missing" in progress(w, "shards/s1")


@pytest.mark.parametrize("shard", ["s1", "s2", "s3"])
def test_shard_dry_run(tmp_path, shard):
    ws, w, stub = make_w(tmp_path)
    (w / "screen" / "results").mkdir(parents=True)
    (w / "screen" / "results" / "screen_summary_b1b.json").write_text("{}")
    (w / "freeze").mkdir()
    (w / "freeze" / "FROZEN").write_text("x")
    (w / "freeze" / "screen_summary_b1b_reviewed.json").write_text("{}")
    p, lines = run_script(tmp_path, ws, w, stub, "shard.sh", {"SHARD": shard})
    assert stages(lines) == ["manifest_check", "seed_shard_b1b", "run_shard"], (p.stdout[-2000:], p.stderr[-2000:])
    assert any("--seed-from" in ln for ln in lines if " manifest_check " in ln)
    assert any("--freeze-file" in ln for ln in lines)
    prog = progress(w, f"shards/{shard}")
    assert f"SHARD {shard} DONE" in prog
    assert ("refusal classifier" in prog) == (shard != "s3")


def test_merge_dry_run(tmp_path):
    ws, w, stub = make_w(tmp_path)
    for s in ("s1", "s2", "s3"):
        (w / "shards" / s).mkdir(parents=True)
        (w / "shards" / s / "DONE").write_text("x")
    p, lines = run_script(tmp_path, ws, w, stub, "merge.sh")
    assert stages(lines) == ["manifest_check", "merge_b1b"]
    assert "MERGE DONE" in progress(w, "merged")


def test_shard_refuses_unreviewed_summary_and_manifest_drift(tmp_path):
    """Launch safety: a reviewed summary that differs from the screen's, or a failing manifest_check, ends the shard
    FATAL before seeding or any GPU work."""
    ws, w, stub = make_w(tmp_path)
    (w / "screen" / "results").mkdir(parents=True)
    (w / "screen" / "results" / "screen_summary_b1b.json").write_text("{}")
    (w / "freeze").mkdir()
    (w / "freeze" / "FROZEN").write_text("x")
    (w / "freeze" / "screen_summary_b1b_reviewed.json").write_text('{"other": 1}')
    p, lines = run_script(tmp_path, ws, w, stub, "shard.sh", {"SHARD": "s1"})
    assert stages(lines) == [] and "differs from the screen" in progress(w, "shards/s1")
    (w / "freeze" / "screen_summary_b1b_reviewed.json").write_text("{}")
    bad = STUB_PY.replace('  case "$st" in', '  [ "$st" = "manifest_check" ] && exit 3\n  case "$st" in')
    write_stub(stub, "python", bad)
    p, lines = run_script(tmp_path, ws, w, stub, "shard.sh", {"SHARD": "s1"})
    assert stages(lines) == ["manifest_check"] and "coverage manifest drift" in progress(w, "shards/s1")
