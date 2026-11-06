"""check_code_c1: the single entry point for every C1 CPU test (plan §14.2 step 3). No GPU, no weights, no network.

    python runC1/check_code_c1.py [--report <json>] [--quick]

Groups run in separate pytest processes (profile activation is process-global). The C1 Llama profile is the selected
one (runc1.llama_profile: llama3_8b, DC10); every group runs with C1_PROFILE set explicitly:
  1. analysis + golden-tree regressions + decisions + exposure + guards + modules + stages + profile/grep tests
  2. the tiny-Llama tests (template, label gate, padding, stops, the dry-run end to end; the pod units)
                                                                                             [--quick skips]
  2b. the pod stage commands' dry run on a tiny Llama + tiny comparator (runc1.pod.cli)     [--quick skips]
  2c. the Llama 3.1 profile (history; kept passing): 2 + 2b under C1_PROFILE=llama31_8b      [--quick skips]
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
DEFAULT_PROFILE = "llama3_8b"                       # = runc1.llama_profile.C1_DEFAULT_PROFILE (DC10)
SLOW = ("c1_tiny_llama", "c1_pod_dryrun", "c1_llama31_compat")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
THREAD_CAP = 8                                  # DC18 (the pod's working value)

GROUPS = [
    ("c1_core", RUNC1, ["tests/test_golden_regression.py", "tests/test_decisions_c1.py", "tests/test_exposure.py",
                        "tests/test_safety_guards.py", "tests/test_modules_c1.py", "tests/test_stages_c1.py",
                        "tests/test_profile.py"]),
    ("c1_tiny_llama", RUNC1, ["tests/test_tiny_llama.py", "tests/test_pod_units_c1.py", "tests/test_dc16_c1.py",
                              "tests/test_exposure_paths_c1.py"]),
    ("c1_pod_dryrun", RUNC1, ["tests/test_pod_c1.py"]),
    ("c1_llama31_compat", RUNC1, ["tests/test_tiny_llama.py", "tests/test_pod_units_c1.py", "tests/test_pod_c1.py"],
     "llama31_8b"),
    ("frozen_b1b_decisions", REPO / "runB1b", ["tests/test_decisions_b1b.py", "tests/test_b1b2_decisions.py"]),
]


def run_group(name, cwd, files, profile=None):
    import os
    cmd = [sys.executable, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider"] + files
    env = dict(os.environ, C1_PROFILE=profile or os.environ.get("C1_PROFILE") or DEFAULT_PROFILE)
    for k in THREAD_VARS:                       # DC18: on a many-core pod (208 cores) unbounded BLAS / OpenMP threads
        env.setdefault(k, str(THREAD_CAP))      # made the tiny-model suite take hours; an explicit value wins
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, env=env)
    tail = r.stdout.strip().splitlines()
    summary = tail[-1] if tail else ""
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|error|errors|xfailed|deselected)",
                                                 summary)}
    if "errors" in counts:
        counts["error"] = counts.pop("errors")
    skips = [l for l in tail if l.startswith("SKIPPED")]
    return {"group": name, "profile": env["C1_PROFILE"], "returncode": r.returncode, "summary": summary, "counts": counts, "skips": skips,
            "failures": [l for l in tail if l.startswith(("FAILED", "ERROR"))]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    res = []
    for name, cwd, files, *prof in GROUPS:
        if a.quick and name in SLOW:
            continue
        rec = run_group(name, cwd, files, *prof)
        res.append(rec)
        print(f"[{name} @ {rec['profile']}] {rec['summary']}")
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
