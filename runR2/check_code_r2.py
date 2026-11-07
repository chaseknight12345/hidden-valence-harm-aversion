"""check_code_r2: the single entry point for every R2 CPU test. No GPU, no weights, no network.

    python runR2/check_code_r2.py [--report <json>] [--quick]

Groups run in separate pytest processes, with OMP / MKL / OPENBLAS threads capped at 8 (C1 DC18: on a many-core pod
unbounded BLAS threads made the tiny-model suite take hours) and pytest pinned to 9.1.1 (refused otherwise):
  r2_units    templates, ledger, budget, gates, export, analysis, pins (pure; seconds)
  r2_launch   the bash launcher in dry mode (exit codes, the pod stop on every path, the hard-cap arithmetic)
  r2_tiny     the session mechanics and the end-to-end DRY RUN on a tiny Qwen2 with benign stand-ins   [--quick skips]
Exit status 0 iff no test failed or errored. Prints only test names / counts (never item text or model output).
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

RUNR2 = Path(__file__).resolve().parent
PYTEST_VERSION = "9.1.1"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
THREAD_CAP = 8
GROUPS = [
    ("r2_units", ["tests/test_units_r2.py", "tests/test_ledger_budget_r2.py", "tests/test_export_r2.py",
                  "tests/test_analysis_r2.py"]),
    ("r2_launch", ["tests/test_launch_r2.py"]),
    ("r2_tiny", ["tests/test_session_r2.py", "tests/test_dryrun_e2e_r2.py"]),
]
SLOW = ("r2_tiny",)


def pytest_version():
    r = subprocess.run([sys.executable, "-m", "pytest", "--version"], capture_output=True, text=True)
    m = re.search(r"pytest (\S+)", (r.stdout or "") + (r.stderr or ""))
    return m.group(1) if m else None


def run_group(name, files):
    env = dict(os.environ)
    for k in THREAD_VARS:
        env[k] = str(THREAD_CAP)
    cmd = [sys.executable, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider"] + files
    r = subprocess.run(cmd, cwd=str(RUNR2), capture_output=True, text=True, env=env)
    tail = r.stdout.strip().splitlines()
    summary = tail[-1] if tail else ""
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|error|errors|xfailed|deselected)",
                                                 summary)}
    if "errors" in counts:
        counts["error"] = counts.pop("errors")
    return {"group": name, "returncode": r.returncode, "summary": summary, "counts": counts,
            "failures": [l for l in tail if l.startswith(("FAILED", "ERROR"))],
            "skips": [l for l in tail if l.startswith("SKIPPED")]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    v = pytest_version()
    if v != PYTEST_VERSION:
        print(f"check_code_r2: FAIL: pytest {v} (pinned {PYTEST_VERSION})")
        return 1
    res = []
    for name, files in GROUPS:
        if a.quick and name in SLOW:
            continue
        rec = run_group(name, files)
        res.append(rec)
        print(f"[{name}] {rec['summary']}")
        for line in rec["failures"] + rec["skips"]:
            print("   ", line[:200])
    tot = {}
    for r in res:
        for k, n in r["counts"].items():
            tot[k] = tot.get(k, 0) + n
    ok = bool(res) and all(r["returncode"] == 0 for r in res)
    print(f"check_code_r2: {'PASS' if ok else 'FAIL'} {json.dumps(tot)} (pytest {v}, threads {THREAD_CAP})")
    if a.report:
        Path(a.report).write_text(json.dumps({"pass": ok, "totals": tot, "groups": res, "pytest": v}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
