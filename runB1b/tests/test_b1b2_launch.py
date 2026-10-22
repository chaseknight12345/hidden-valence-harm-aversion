"""B1b-2 launchers: `bash -n`, DRY RUNS (RUNB1B_DRYRUN=1: no downloads, pip, watchdog or pod stop) of
b1b2_screen.sh, b1b2_shard.sh (s1, s2, s3) and b1b2_merge.sh with a stubbed `python -m runb1b2.cli` in a scratch tree:
stage order, preconditions (B1b-1's trees, the B1b-2 freeze files), and every stage named in a launcher exists in the
B1b-2 CLI. Skipped without bash."""
import re

import pytest

from test_launch_b1b import BASH, LAUNCH, make_w, run_script, progress, write_stub  # noqa: F401

pytestmark = pytest.mark.skipif(BASH is None, reason="no bash")

STUB_B2 = r'''#!/bin/bash
if [ "$1" = "-m" ] && [ "$2" = "runb1b2.cli" ]; then
  echo "$*" >> "$STUB_LOG"
  st=$3; root=""; shard=""; phase=""; prev=""; mout=""
  for a in "$@"; do
    [ "$prev" = "--root" ] && root=$a; [ "$prev" = "--shard" ] && shard=$a; [ "$prev" = "--phase" ] && phase=$a
    [ "$prev" = "--merge-out" ] && mout=$a; prev=$a
  done
  case "$st" in
    screen_summary_b2) echo '{"freeze_table": {"x": 1}}' > "$root/results/screen_summary_b1b2.json" ;;
    run_shard_b2) mkdir -p "$root/results/blocks"; echo 1 > "$root/results/blocks/${shard}_p${phase}.done" ;;
    merge_b2) mkdir -p "$mout"; echo '{}' > "$mout/merge_manifest.json" ;;
  esac
  exit 0
fi
exec "$REAL_PY" "$@"
'''


def stages2(lines):
    return [ln.split()[2] for ln in lines if ln.startswith("-m runb1b2.cli")]


def make_w2(tmp_path):
    ws, w, stub = make_w(tmp_path)
    write_stub(stub, "python", STUB_B2)
    return ws, w, stub


@pytest.mark.parametrize("script", ["lib_b2.sh", "b1b2_screen.sh", "b1b2_shard.sh", "b1b2_merge.sh"])
def test_bash_syntax_b2(script):
    import subprocess
    from test_launch_b1b import posix
    p = subprocess.run([BASH, "-n", posix(LAUNCH / script)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_every_b2_launcher_stage_exists():
    from runb1b2.cli import stage_fn
    names = set()
    for f in ("b1b2_screen.sh", "b1b2_shard.sh", "b1b2_merge.sh"):
        t = (LAUNCH / f).read_text()
        names |= set(re.findall(r"\bstage (\w+)", t))
        for m in re.findall(r"for st in ([\w ]+); do", t):
            names |= set(m.split())
    names -= {"at", "st"}
    for n in sorted(names | {"merge_b2"}):
        assert callable(stage_fn(n)), n


def test_screen_b2_requires_b1b1_trees(tmp_path):
    ws, w, stub = make_w2(tmp_path)
    p, lines = run_script(tmp_path, ws, w, stub, "b1b2_screen.sh")
    assert stages2(lines) == [] and "B1b-1 screen results not found" in progress(w, "b2/screen")


def test_screen_b2_dry_run(tmp_path):
    ws, w, stub = make_w2(tmp_path)
    for f in ("screen/results/screen_summary_b1b.json", "merged/results/merge_manifest.json",
              "freeze/screen_summary_b1b_reviewed.json"):
        (w / f).parent.mkdir(parents=True, exist_ok=True)
        (w / f).write_text("{}")
    p, lines = run_script(tmp_path, ws, w, stub, "b1b2_screen.sh")
    assert stages2(lines) == ["import_b1b2", "load", "probe_b2", "h6_build", "h6_match", "h4_pilot", "raff_ctrl",
                              "ac_lexical", "plan_b2", "screen_summary_b2"], (p.stdout[-2000:], p.stderr[-2000:])
    imp = [ln for ln in lines if " import_b1b2 " in ln][0]
    assert "--b1b1-screen" in imp and "--b1b1-merged" in imp
    prog = progress(w, "b2/screen")
    assert "SCREEN DONE" in prog and (w / "b2" / "screen" / "DONE").exists()
    assert "refusal classifier" not in prog                         # no judge downloads in B1b-2


def _freeze_files(w, frozen_sha=None):
    import hashlib
    for f in ("b2/screen/results/screen_summary_b1b2.json", "freeze/screen_summary_b1b2_reviewed.json"):
        (w / f).parent.mkdir(parents=True, exist_ok=True)
        (w / f).write_bytes(b"{}")
    sha = frozen_sha or hashlib.sha256(b"{}").hexdigest()
    (w / "freeze" / "FROZEN_B1b2").write_text(f"Run B1b-2 FROZEN\nscreen_summary_b1b2_reviewed.json sha256 {sha}\n")


@pytest.mark.parametrize("shard", ["s1", "s2", "s3"])
def test_shard_b2_dry_run(tmp_path, shard):
    ws, w, stub = make_w2(tmp_path)
    _freeze_files(w)
    p, lines = run_script(tmp_path, ws, w, stub, "b1b2_shard.sh", {"SHARD": shard})
    assert stages2(lines) == ["check_code_b2", "manifest_check_b2", "check_b1b1", "seed_shard_b2", "run_shard_b2"], \
        (p.stdout[-2000:], p.stderr[-2000:])
    assert any("--freeze-file" in ln for ln in lines if " seed_shard_b2 " in ln)
    assert f"SHARD {shard} DONE" in progress(w, f"b2/shards/{shard}")


def test_shard_b2_refuses_without_freeze(tmp_path):
    ws, w, stub = make_w2(tmp_path)
    (w / "b2" / "screen" / "results").mkdir(parents=True)
    (w / "b2" / "screen" / "results" / "screen_summary_b1b2.json").write_text("{}")
    p, lines = run_script(tmp_path, ws, w, stub, "b1b2_shard.sh", {"SHARD": "s1"})
    assert stages2(lines) == [] and "FROZEN_B1b2 missing" in progress(w, "b2/shards/s1")


def test_merge_b2_dry_run(tmp_path):
    ws, w, stub = make_w2(tmp_path)
    for s in ("s1", "s2", "s3"):
        (w / "b2" / "shards" / s).mkdir(parents=True)
        (w / "b2" / "shards" / s / "DONE").write_text("x")
    p, lines = run_script(tmp_path, ws, w, stub, "b1b2_merge.sh")
    # the frozen h7_power.json does not exist before the freeze: the merge refuses (fail closed)
    assert stages2(lines) == [] and "h7_power.json (frozen) missing" in progress(w, "b2/merged")
    (w / "analysis").mkdir()
    (w / "analysis" / "h7_power.json").write_text("{}")
    p, lines = run_script(tmp_path, ws, w, stub, "b1b2_merge.sh")
    assert stages2(lines) == [] and "h7_power_b1b2.sha256" in progress(w, "b2/merged")      # D108
    (w / "freeze").mkdir()
    (w / "freeze" / "h7_power_b1b2.sha256").write_text("ab" * 32 + "\n")
    p, lines = run_script(tmp_path, ws, w, stub, "b1b2_merge.sh")
    assert stages2(lines) == ["manifest_check_b2", "check_b1b1", "merge_b2"], (p.stdout[-2000:], p.stderr[-2000:])
    assert "MERGE DONE" in progress(w, "b2/merged")


def test_shard_b2_refuses_frozen_sha_mismatch(tmp_path):
    """Freeze prep: FROZEN_B1b2 must record the reviewed summary's sha256 (checked before any GPU work)."""
    ws, w, stub = make_w2(tmp_path)
    _freeze_files(w, frozen_sha="0" * 64)
    p, lines = run_script(tmp_path, ws, w, stub, "b1b2_shard.sh", {"SHARD": "s2"})
    assert stages2(lines) == [] and "does not record the reviewed summary" in progress(w, "b2/shards/s2")


def _b1b1_trees(w):
    for f in ("screen/results/screen_summary_b1b.json", "merged/results/merge_manifest.json",
              "freeze/screen_summary_b1b_reviewed.json"):
        (w / f).parent.mkdir(parents=True, exist_ok=True)
        (w / f).write_text("{}")


def test_screen_b2_refuses_non_empty_tree(tmp_path):
    """Audit 3 nit 1: a non-empty b2/screen/results (e.g. the superseded eb55c0b tree) is refused unless --resume."""
    ws, w, stub = make_w2(tmp_path)
    _b1b1_trees(w)
    (w / "b2" / "screen" / "results").mkdir(parents=True)
    (w / "b2" / "screen" / "results" / "b1b1_reference.json").write_text("{}")
    p, lines = run_script(tmp_path, ws, w, stub, "b1b2_screen.sh")
    assert stages2(lines) == [] and "is not empty" in progress(w, "b2/screen")
    p, lines = run_script(tmp_path, ws, w, stub, "b1b2_screen.sh", {"RUNB1B2_SCREEN_RESUME": "1"})
    assert stages2(lines)[0] == "import_b1b2" and "SCREEN DONE" in progress(w, "b2/screen")
