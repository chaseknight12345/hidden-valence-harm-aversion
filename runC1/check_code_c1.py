"""check_code_c1: the single entry point for every C1 CPU test (plan §14.2 step 3). No GPU, no weights, no network.

    python runC1/check_code_c1.py [--report <json>] [--quick]

Groups run in separate pytest processes (profile activation is process-global):
  1. analysis + golden-tree regressions + decisions + exposure + guards + modules + stages + profile/grep tests
  2. the tiny-Llama tests (template, label gate, padding, eom stop, the dry-run end to end; the pod units)
                                                                                             [--quick skips]
  2b. the pod stage commands' dry run on a tiny Llama + tiny comparator (runc1.pod.cli)     [--quick skips]
  3. the frozen B1b decision-rule tests, unchanged (they must still pass on this tree)
Golden trees: $C1_GOLDEN_ROOT (see tests/conftest.py); missing inputs are SKIPPED-WITH-REASON, never faked.
Exit status 0 iff no test failed or errored. Prints only test names / counts (never item text or model output).
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

RUNC1 = Path(__file__).resolve().parent
REPO = RUNC1.parent

GROUPS = [
    ("c1_core", RUNC1, ["tests/test_golden_regression.py", "tests/test_decisions_c1.py", "tests/test_exposure.py",
                        "tests/test_safety_guards.py", "tests/test_modules_c1.py", "tests/test_stages_c1.py",
                        "tests/test_profile.py"]),
    ("c1_tiny_llama", RUNC1, ["tests/test_tiny_llama.py", "tests/test_pod_units_c1.py",
                              "tests/test_exposure_paths_c1.py"]),
    ("c1_pod_dryrun", RUNC1, ["tests/test_pod_c1.py"]),
    ("frozen_b1b_decisions", REPO / "runB1b", ["tests/test_decisions_b1b.py", "tests/test_b1b2_decisions.py"]),
]


def run_group(name, cwd, files):
    cmd = [sys.executable, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider"] + files
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()
    summary = tail[-1] if tail else ""
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|error|errors|xfailed|deselected)",
                                                 summary)}
    if "errors" in counts:
        counts["error"] = counts.pop("errors")
    skips = [l for l in tail if l.startswith("SKIPPED")]
    return {"group": name, "returncode": r.returncode, "summary": summary, "counts": counts, "skips": skips,
            "failures": [l for l in tail if l.startswith(("FAILED", "ERROR"))]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    res = []
    for name, cwd, files in GROUPS:
        if a.quick and name in ("c1_tiny_llama", "c1_pod_dryrun"):
            continue
        rec = run_group(name, cwd, files)
        res.append(rec)
        print(f"[{name}] {rec['summary']}")
        for s in rec["skips"]:
            print("   ", s[:200])
        for f in rec["failures"]:
            print("   ", f[:200])
    tot = {}
    for r in res:
        for k, v in r["counts"].items():
            tot[k] = tot.get(k, 0) + v
    ok = all(r["returncode"] == 0 for r in res)
    print(f"check_code_c1: {'PASS' if ok else 'FAIL'} {json.dumps(tot)}")
    if a.report:
        Path(a.report).write_text(json.dumps({"pass": ok, "totals": tot, "groups": res}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
