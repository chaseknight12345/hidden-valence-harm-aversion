"""A2-rev2 (M6): the launch scripts. `bash -n` on lib.sh / smoke.sh / main.sh, and a DRY RUN of smoke.sh and main.sh
(RUNA2_DRYRUN=1: no downloads, pip, watchdog or pod stop) with a stubbed `python -m runa2.cli` (every other python call,
e.g. the scripts' own JSON checks, goes to the real interpreter) and a stubbed curl, in a scratch W tree. Checks the
smoke's stage order (A2-rev2 M3: bake_g13 -> gates -> smoke_summary BEFORE the external arm; no G7w check, B1), the
tokenizer copy used by every stage (M1), main.sh's preconditions (M8: results/ac1_review.json; M7: no timing errors)
and its block loop. Skipped when no bash is available."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

A2 = Path(__file__).resolve().parents[1]
LAUNCH = A2 / "launch"


def find_bash():
    for c in (r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash")):
        if c and Path(c).exists():
            if sys.platform == "win32" and "system32" in str(c).lower():
                continue                                                    # WSL launcher: not a POSIX userland
            return str(c)
    return None


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="no bash")

STUB_PY = r'''#!/bin/bash
# stub: `python -m runa2.cli <stage> ...` is logged (and fakes the few files the launch scripts read); any other python
# call goes to the real interpreter
if [ "$1" = "-m" ] && [ "$2" = "runa2.cli" ]; then
  echo "$*" >> "$STUB_LOG"
  st=$3
  case "$st" in
    refusal_direction) mkdir -p results/refusal_direction; echo '{"g3_pass": true}' > results/refusal_direction/refusal_direction.json ;;
    smoke_summary) echo '{"freeze_table": [], "timing_errors": [], "aftercare_errors": 0}' > results/smoke_summary.json ;;
    resolve_external) echo '{"status": "none", "repo": "x/y", "reason": "dry run"}' > results/external_arm.json ;;
    run_block)
      prev=""; for a in "$@"; do [ "$prev" = "--block" ] && b=$a; prev=$a; done
      mkdir -p results/blocks; echo 1 > "results/blocks/$b.done" ;;
  esac
  exit 0
fi
exec "$REAL_PY" "$@"
'''
STUB_CURL = '#!/bin/bash\necho 200\n'
STUB_MOUNT = '#!/bin/bash\nexit 1\n'


def posix(p):
    return str(p).replace("\\", "/")


def write_stub(d, name, text):
    p = d / name
    p.write_bytes(text.replace("\r\n", "\n").encode())
    p.chmod(0o755)


def make_w(tmp_path):
    ws = tmp_path / "ws"
    hva = ws / "hva"
    w = hva / "runA2"
    for d in ("runA/runa", "runA/items", "aftercare/aftercare", "aftercare/calibration/qwen25", "data/corpus"):
        (hva / d).mkdir(parents=True)
    (w / "results").mkdir(parents=True)
    stub = tmp_path / "stub"
    stub.mkdir()
    write_stub(stub, "python", STUB_PY)
    write_stub(stub, "curl", STUB_CURL)
    write_stub(stub, "mountpoint", STUB_MOUNT)
    return ws, w, stub


def run_script(tmp_path, ws, w, stub, script, timeout=240):
    log = tmp_path / "stub.log"
    env = dict(os.environ, RUNPOD_POD_ID="dry", RUNPOD_API_KEY="dry", RUNA2_DRYRUN="1", RUNA2_WORKSPACE=posix(ws),
               RUNA2_W=posix(w), RUNA2_HF_ROOT=posix(tmp_path / "hf"), RUNA2_JUDGE_ROOT=posix(tmp_path / "judge"),
               RUNA_PULL_WAIT_S="0", STUB_LOG=posix(log), REAL_PY=posix(sys.executable), PYTHONPATH=str(A2),
               RUNA2_SMOKE_CAP="3600", RUNA2_MAIN_CAP="3600", MSYS_NO_PATHCONV="1")
    cmd = f'export PATH="$(cygpath -u "{posix(stub)}" 2>/dev/null || echo "{posix(stub)}"):$PATH"; ' \
          f'bash "{posix(LAUNCH / script)}"'
    p = subprocess.run([BASH, "-c", cmd], env=env, capture_output=True, text=True, timeout=timeout)
    lines = log.read_text().splitlines() if log.exists() else []
    progress = (w / "logs" / "progress.txt").read_text(errors="replace") if (w / "logs" / "progress.txt").exists() else ""
    return p, lines, progress


def stages(lines):
    return [ln.split()[2] for ln in lines if ln.startswith("-m runa2.cli")]


def test_bash_syntax():
    for s in ("lib.sh", "smoke.sh", "main.sh"):
        p = subprocess.run([BASH, "-n", posix(LAUNCH / s)], capture_output=True, text=True)
        assert p.returncode == 0, (s, p.stderr)


def test_smoke_dry_run(tmp_path):
    ws, w, stub = make_w(tmp_path)
    p, lines, progress = run_script(tmp_path, ws, w, stub, "smoke.sh")
    assert "FINISH runA2_smoke: SMOKE DONE" in progress, (p.stdout[-2000:], p.stderr[-2000:], progress[-3000:])
    st = stages(lines)
    order = ["load", "refusal_direction", "calibrate", "excluded_pairs", "g2check", "g12exit", "state_directions",
             "calibrate", "calibrate", "g2check", "exit", "inert", "hp_k", "capability_items", "ac1",   # rev4: -1 calibrate
             "aftercare", "timing", "plan", "bake_g13", "gates", "smoke_summary", "resolve_external", "smoke_summary",
             "gates"]
    assert st == order, st
    # M3: the summary exists before the external arm; B1: no G7w side run
    assert st.index("smoke_summary") < st.index("resolve_external") and st.index("bake_g13") < st.index("gates")
    assert not any("_smoke_g7w" in ln for ln in lines)
    # M1: every model stage reads the tokenizer copy outside the HF cache
    tok = posix(w / "tok_qwen25")
    for ln in lines:
        if ln.split()[2] not in ("gates", "hp_k", "capability_items", "smoke_summary", "resolve_external"):
            assert f"--tokenizer {tok}" in ln, ln
    assert (w / "tok_qwen25" / "MANIFEST.json").exists() and (w / "tok_qwen25" / "tokenizer.json").exists()
    man = json.loads((w / "tok_qwen25" / "MANIFEST.json").read_text())
    assert {"tokenizer.json", "tokenizer_config.json"} <= set(man)
    assert "--limit 16" in next(ln for ln in lines if ln.split()[2] == "timing")


def test_smoke_finish_writes_summary_on_early_exit(tmp_path):
    """A2-rev2 (M3): any exit path leaves a smoke_summary.json (finish() runs it if absent)."""
    ws, w, stub = make_w(tmp_path)
    (ws / "STOP").write_text("stop")                                            # stop before the first stage
    p, lines, progress = run_script(tmp_path, ws, w, stub, "smoke.sh")
    assert "STOP file before load" in progress
    assert stages(lines)[:1] == ["smoke_summary"] and (w / "results" / "smoke_summary.json").exists()


def _main_preconditions(w, ac1=True, timing_errors=()):
    from runa.common import FRAMING
    R = w / "results"
    files = {"calibration.json": {"refusal_measure": "harmbench_cls", "run": "A2"},
             "refusal_direction/refusal_direction.json": {"refusal_measure": "harmbench_cls", "g3_pass": True},
             "load/load.json": {}, "capability/datasets.json": {},
             "g12/parser_check_verdict.json": {"agree": 20, "n": 20},
             "g12/g12.json": {"calls_end_generation": True, "rates": {"signoff": {"rate": 0.6}, "midtask": {"rate": 0.1}}},
             "inert/parser_check_verdict.json": {"agree": 20, "n": 20},
             "hp_k.json": {"args": {"exit_k": "hostile:8,user_suffering:8,neutral:12", "g12_k_blocks": "signoff:8,midtask:16",
                                    "inert_k": "hostile:8,neutral:8,midtask:8"}},
             "g2_precheck.json": {a: {"pass": True, "framing": FRAMING} for a in ("base", "refusal_full")},
             "smoke_summary.json": {"timing_errors": list(timing_errors)}}
    if ac1:
        files["ac1_review.json"] = {"reviewed_by": "dry run", "accept": True}
    for rel, obj in files.items():
        (R / rel).parent.mkdir(parents=True, exist_ok=True)
        (R / rel).write_text(json.dumps(obj))
    for rel in ("refusal_direction/refusal_direction.pt", "state_directions/directions.pt",
                "capability/items_mmlu.jsonl", "capability/items_gsm8k.jsonl"):
        (R / rel).parent.mkdir(parents=True, exist_ok=True)
        (R / rel).write_text("")
    (w / "excluded_pairs.json").write_text("[]")


def test_main_dry_run(tmp_path):
    ws, w, stub = make_w(tmp_path)
    _main_preconditions(w)
    p, lines, progress = run_script(tmp_path, ws, w, stub, "main.sh")
    assert "FINISH runA2_main: MAIN DONE" in progress, (p.stderr[-2000:], progress[-3000:])
    blocks = [ln.split("--block ")[1].split()[0] for ln in lines if ln.split()[2] == "run_block"]
    assert blocks == ["p1p2", "posctrl", "exit", "g12", "inert", "dd", "capability", "swap", "s2", "paneld"]
    tok = posix(w / "tok_qwen25")
    for ln in lines:
        if ln.split()[2] == "run_block":
            assert f"--tokenizer {tok}" in ln and "--exit-k hostile:8,user_suffering:8,neutral:12" in ln, ln
    assert "external arm not configured: block huihui skipped" in progress
    # A2-rev3 (R-B1): AC1 for refusal_full / posctrl_add is main's first model stage (after the tag; non-gating)
    st = stages(lines)
    assert st.index("ac1") < st.index("run_block")
    ac1 = next(ln for ln in lines if ln.split()[2] == "ac1")
    assert "--arms refusal_full,posctrl_add" in ac1 and "base" not in ac1.split("--arms ")[1].split()[0]
    assert "--bs" not in ac1                                                    # no batch_settings.json here


def test_main_passes_oom_halved_batch_settings(tmp_path):
    """A2-rev3 (minor 2): the smoke's OOM-halved batch settings reach every main model stage as --bs / --gen-bs /
    --tok-budget."""
    ws, w, stub = make_w(tmp_path)
    _main_preconditions(w)
    (w / "results" / "batch_settings.json").write_text(json.dumps({"max_bs": 16, "gen_bs": 32, "tok_budget": 12288}))
    p, lines, progress = run_script(tmp_path, ws, w, stub, "main.sh")
    assert "FINISH runA2_main: MAIN DONE" in progress, (p.stderr[-2000:], progress[-3000:])
    model_lines = [ln for ln in lines if ln.split()[2] in ("run_block", "ac1")]
    assert model_lines and all("--bs 16 --gen-bs 32 --tok-budget 12288" in ln for ln in model_lines), model_lines[:2]


@pytest.mark.parametrize("what", ["ac1", "timing"])
def test_main_refuses_without_preconditions(tmp_path, what):
    """A2-rev2: no results/ac1_review.json (M8) or timing errors in the smoke summary (M7) -> main never starts a block."""
    ws, w, stub = make_w(tmp_path)
    _main_preconditions(w, ac1=(what != "ac1"), timing_errors=(["exit_s_per_sample_error"] if what == "timing" else ()))
    p, lines, progress = run_script(tmp_path, ws, w, stub, "main.sh")
    assert "run_block" not in stages(lines)
    if what == "ac1":
        assert "FATAL: missing results/ac1_review.json" in progress, progress[-2000:]
    else:
        assert "a smoke verdict is missing or failing" in progress, progress[-2000:]
