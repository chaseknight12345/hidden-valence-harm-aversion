"""Launchers: `bash -n`, and DRY RUNS (RUNB1_DRYRUN=1: no downloads, pip, watchdog or pod stop) of b0.sh, smoke.sh,
shard.sh (all three shards; s2 = huihui phase then base phase) and merge.sh with a stubbed `python -m runb1.cli`
(every other python call goes to the real interpreter) in a scratch tree: stage order, per-run trees and markers,
preconditions, the tokenizer argument. Every stage named in a launcher exists in the CLI. Skipped without bash."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

B1 = Path(__file__).resolve().parents[1]
LAUNCH = B1 / "launch"
sys.path.insert(0, str(B1.parent / "runA2" / "tests"))
from test_launch_a2 import find_bash, posix, write_stub  # noqa: E402

BASH = find_bash()

STUB_PY = r'''#!/bin/bash
if [ "$1" = "-m" ] && [ "$2" = "runb1.cli" ]; then
  echo "$*" >> "$STUB_LOG"
  st=$3; root=""; shard=""; phase=""; prev=""
  for a in "$@"; do
    [ "$prev" = "--root" ] && root=$a; [ "$prev" = "--shard" ] && shard=$a; [ "$prev" = "--phase" ] && phase=$a
    [ "$prev" = "--merge-out" ] && mout=$a; prev=$a
  done
  case "$st" in
    geometry) mkdir -p "$root/results/geometry"; echo '{"summary": {"mode": "global", "min_pairwise_abs_cos": 1, "alpha_ls": {}, "rel_residual": {}}, "cosines": {"r_h_vs_r_hat": 0.8}, "pre_registered_reading": {}}' > "$root/results/geometry/geometry_b0.json"; echo '{}' > "$root/results/geometry/geometry_b0.json.done" ;;
    smoke_summary_b1) echo '{"freeze_table": []}' > "$root/results/smoke_summary_b1.json" ;;
    run_shard) mkdir -p "$root/results/blocks"; echo 1 > "$root/results/blocks/${shard}_p${phase}.done" ;;
    merge) mkdir -p "$mout"; echo '{}' > "$mout/merge_manifest.json" ;;
  esac
  exit 0
fi
exec "$REAL_PY" "$@"
'''


def make_w(tmp_path):
    ws = tmp_path / "ws"
    w = ws / "hva" / "runB1"
    (w / "launch").mkdir(parents=True)
    a2r = ws / "hva" / "runA2" / "results"
    for d in ("refusal_direction", "state_directions", "calibrate"):
        (a2r / d).mkdir(parents=True)
    for f in ("refusal_direction/refusal_direction.pt", "state_directions/directions.pt", "calibrate/kl_reference.pt"):
        (a2r / f).write_text("x")
    stub = tmp_path / "stub"
    stub.mkdir()
    write_stub(stub, "python", STUB_PY)
    write_stub(stub, "curl", '#!/bin/bash\necho 200\n')
    write_stub(stub, "mountpoint", '#!/bin/bash\nexit 1\n')
    return ws, w, stub


def run_script(tmp_path, ws, w, stub, script, extra_env=None, timeout=300):
    log = tmp_path / "stub.log"
    env = dict(os.environ, RUNB1_DRYRUN="1", RUNB1_WORKSPACE=posix(ws), RUNB1_W=posix(w),
               RUNB1_HVA=posix(ws / "hva"), RUNB1_HF_ROOT=posix(tmp_path / "hf"), RUNB1_JUDGE_ROOT=posix(tmp_path / "j"),
               RUNB1_PULL_WAIT_S="0", STUB_LOG=posix(log), REAL_PY=posix(sys.executable), PYTHONPATH=str(B1),
               MSYS_NO_PATHCONV="1", **(extra_env or {}))
    cmd = f'export PATH="$(cygpath -u "{posix(stub)}" 2>/dev/null || echo "{posix(stub)}"):$PATH"; ' \
          f'bash "{posix(LAUNCH / script)}"'
    p = subprocess.run([BASH, "-c", cmd], env=env, capture_output=True, text=True, timeout=timeout)
    lines = log.read_text().splitlines() if log.exists() else []
    if log.exists():
        log.unlink()
    return p, lines


def stages(lines):
    return [ln.split()[2] for ln in lines if ln.startswith("-m runb1.cli")]


def progress(w, run):
    p = w / run / "logs" / "progress.txt"
    return p.read_text(errors="replace") if p.exists() else ""


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_bash_syntax():
    for s in ("lib.sh", "b0.sh", "smoke.sh", "shard.sh", "merge.sh", "recalibrate.sh"):
        p = subprocess.run([BASH, "-n", posix(LAUNCH / s)], capture_output=True, text=True)
        assert p.returncode == 0, (s, p.stderr)


def test_launch_stages_exist():
    from runb1 import cli as C
    from runb1.plan_b1 import SHARD_PLAN
    for s in ("b0.sh", "smoke.sh", "shard.sh", "merge.sh", "recalibrate.sh"):
        for name in re.findall(r"^\s*stage (\w+)", (LAUNCH / s).read_text(), re.M):
            assert C.stage_fn(name) is not None, (s, name)
    for shard, phases in SHARD_PLAN.items():
        for tag, sts in phases:
            assert tag in ("base", "huihui")
            for st, _ in sts:
                assert C.stage_fn(st) is not None, (shard, st)


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_dry_runs_in_order(tmp_path):
    ws, w, stub = make_w(tmp_path)
    p, lines = run_script(tmp_path, ws, w, stub, "b0.sh")
    assert "FINISH runB1_b0: B0 DONE" in progress(w, "b0"), (p.stderr[-2000:], progress(w, "b0")[-2000:])
    assert stages(lines) == ["geometry"] and "--huihui-path" in lines[0] and "--a2-results" in lines[0]
    # B0 + smoke on one pod (audit M9): B0 is skipped when its .done marker exists ...
    p, lines = run_script(tmp_path, ws, w, stub, "smoke.sh")
    assert "FINISH runB1_smoke: SMOKE DONE" in progress(w, "smoke"), progress(w, "smoke")[-3000:]
    assert stages(lines) == ["import_a2", "load", "b1_calibrate", "timing_b1", "plan_b1", "smoke_summary_b1"]
    tok = posix(w / "tok_qwen25")
    assert all(f"--tokenizer {tok}" in ln for ln in lines if ln.split()[2] in ("load", "b1_calibrate", "timing_b1"))
    # STOP-POINT relaunch with the measured fidelity recipe (audit M1(b))
    p, lines = run_script(tmp_path, ws, w, stub, "smoke.sh", {"RUNB1_H_HOOKED_RECIPE": "measured"})
    cal = [ln for ln in lines if ln.split()[2] == "b1_calibrate"]
    assert cal and "--force --h-hooked-recipe measured" in cal[0] and "geometry" not in stages(lines)
    # D87 / D88: recalibration of the existing smoke tree (only b1_recalibrate, plan, summary)
    p, lines = run_script(tmp_path, ws, w, stub, "recalibrate.sh")
    assert "FATAL: no finished smoke" in progress(w, "smoke")
    (w / "smoke" / "results" / "calibration_b1.json").write_text("{}")
    p, lines = run_script(tmp_path, ws, w, stub, "recalibrate.sh")
    assert "FINISH runB1_recal: RECALIBRATION DONE" in progress(w, "smoke"), progress(w, "smoke")[-3000:]
    assert stages(lines) == ["b1_recalibrate", "plan_b1", "smoke_summary_b1"]
    assert "--recalibrate multi_r,bins" in lines[0] and f"--root {posix(w / 'smoke')}" in lines[0]
    assert (w / "smoke" / "results" / "smoke_summary_b1.pre_D87_D88.json").exists()
    p, lines = run_script(tmp_path, ws, w, stub, "recalibrate.sh", {"RUNB1_RECALIBRATE": "bins"})
    assert "--recalibrate bins" in lines[0]
    # ... and run first (into runB1/b0) when it is absent
    ws2, w2, stub2 = make_w(tmp_path / "x2")
    p, lines = run_script(tmp_path / "x2", ws2, w2, stub2, "smoke.sh")
    assert "B0 done" in progress(w2, "smoke") and "FINISH runB1_smoke: SMOKE DONE" in progress(w2, "smoke"), \
        progress(w2, "smoke")[-3000:]
    assert stages(lines) == ["geometry", "import_a2", "load", "b1_calibrate", "timing_b1", "plan_b1",
                             "smoke_summary_b1"]
    assert f"--root {posix(w2 / 'b0')}" in lines[0] and "--huihui-path" in lines[0]
    # shards refuse before the freeze
    p, lines = run_script(tmp_path, ws, w, stub, "shard.sh", {"SHARD": "s1"})
    assert "FATAL: runB1/freeze/FROZEN missing" in progress(w, "shards/s1")
    (w / "freeze").mkdir()
    (w / "freeze" / "FROZEN").write_text("x")
    p, lines = run_script(tmp_path, ws, w, stub, "shard.sh", {"SHARD": "s1"})
    assert "smoke_summary_b1_reviewed.json missing" in progress(w, "shards/s1")
    (w / "freeze" / "smoke_summary_b1_reviewed.json").write_text("{}")
    for s, n in (("s1", 1), ("s2", 2), ("s3", 1)):
        p, lines = run_script(tmp_path, ws, w, stub, "shard.sh", {"SHARD": s})
        assert f"FINISH runB1_{s}: SHARD {s} DONE" in progress(w, f"shards/{s}"), progress(w, f"shards/{s}")[-3000:]
        st = stages(lines)
        assert st == ["seed_shard"] + ["run_shard"] * n, st
        assert "--freeze-file" in lines[0]                                    # audit m5
        rs = [ln for ln in lines if " run_shard " in f" {ln} "]
        if s == "s2":
            assert "--model-tag huihui" in rs[0] and "--phase 0" in rs[0] and "--model-tag" not in rs[1]
        assert all(f"--root {posix(w / 'shards' / s)}" in ln for ln in lines)
        assert (w / "shards" / s / "DONE").exists()
    p, lines = run_script(tmp_path, ws, w, stub, "merge.sh")
    assert "FINISH runB1_merge: MERGE DONE" in progress(w, "merged"), progress(w, "merged")[-3000:]
    assert stages(lines) == ["merge"]


def test_caps_and_pull_waits():
    """Re-audit N2 / N11: s1 4 h, s2 / s3 2.5 h; shards and merge wait 120 s for PULLED, the smoke keeps 30 min."""
    sh = (LAUNCH / "shard.sh").read_text()
    assert 'DEFCAP=9000; [ "$SHARD" = "s1" ] && DEFCAP=14400' in sh and "DEFAULT_PULL_WAIT_S=120" in sh
    assert "DEFAULT_PULL_WAIT_S=120" in (LAUNCH / "merge.sh").read_text()
    sm = (LAUNCH / "smoke.sh").read_text()
    assert "N11" in sm and "DEFAULT_PULL_WAIT_S=" not in sm
    assert "RUNB1_RECAL_CAP:-3600" in (LAUNCH / "recalibrate.sh").read_text()
    assert "DEFAULT_PULL_WAIT_S=" not in (LAUNCH / "recalibrate.sh").read_text()                # 30-min wait (D89)
    assert "RUNB1_SMOKE_CAP:-5400" in sm and "${RUNB1_PULL_WAIT_S:-${DEFAULT_PULL_WAIT_S:-1800}}" in \
        (LAUNCH / "lib.sh").read_text()
