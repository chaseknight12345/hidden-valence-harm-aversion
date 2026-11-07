"""Targeted mutation check for runR2: every mutant must make at least one of its named tests FAIL.

    python runR2/ops/mutants_r2.py [--only M01,M02] [--fast] [--report <json>]

Each mutant is applied to a COPY of runR2/ inside a scratch tree whose other top-level entries are symlinks to the real
repository (so imports and pinned repo paths resolve exactly as in the real tree); the real tree is never modified.
The UNMUTATED scratch tree first runs every selected test (it must pass, else no result is meaningful) and builds the
tiny-model stand-ins once (R2_STANDINS_CACHE); the mutants reuse them, so a mutant never alters its own fixtures.
--fast skips the mutants whose killing tests need the tiny-model dry run (minutes each on 2 CPUs).
Prints mutant ids, the tests run and KILLED / SURVIVED only.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RUNR2 = Path(__file__).resolve().parents[1]
REPO = RUNR2.parent
U, L, E, X, A, S, LA, D = ("tests/test_units_r2.py", "tests/test_ledger_budget_r2.py", "tests/test_export_r2.py",
                           "tests/test_export_r2.py", "tests/test_analysis_r2.py", "tests/test_session_r2.py",
                           "tests/test_launch_r2.py", "tests/test_dryrun_e2e_r2.py")
# (id, file, old, new, tests, slow)
MUTANTS = [
    ("M01", "runr2/ledger.py", "if k in self.caps and tot.get(k, 0) + v > self.caps[k]}",
     "if k in self.caps and tot.get(k, 0) + v > self.caps[k] + 1}", [L], False),
    ("M02", "runr2/ledger.py", "return self.marker.exists() or any(r[\"type\"] == \"breach\" for r in self.rows)",
     "return False", [L], False),
    ("M03", "runr2/ledger.py", "self.marker.write_text(json.dumps({\"stage\": stage, \"over\": sorted(over)}) + \"\\n\")",
     "pass", [L], False),
    ("M04", "runr2/gates.py", "out[\"pass\"] = bool(math.isfinite(r) and r >= r_min and",
     "out[\"pass\"] = bool(math.isfinite(r) and", [U], False),
    ("M05", "runr2/gates.py", "\"n_mismatch\": len(bad), \"pass\": bool(want and not miss and not extra and not bad)}",
     "\"n_mismatch\": len(bad), \"pass\": bool(want and not miss and not extra)}", [U], False),
    ("M06", "runr2/gates.py", "abs(f - f_ref) <= tol)}", "abs(f - f_ref) <= 10 * tol)}", [U], False),
    ("M07", "runr2/session.py", "        if not self.gate_passed:\n            raise GateNotPassed",
     "        if False:\n            raise GateNotPassed", [S + "::test_gate_lock"], True),
    ("M08", "runr2/session.py", "        if self.batches:\n            raise RuntimeError(\"prefixes already encoded",
     "        if False:\n            raise RuntimeError(\"prefixes already encoded", [S + "::test_gate_lock"], True),
    ("M09", "runr2/session.py", "tail = list(self.tails.get(f[\"pair\"]) or [])", "tail = []",
     [S + "::test_aftercare_after_the_read_position"], True),
    ("M10", "runr2/session.py",
     "            self.ledger.reserve(self.stage, {self._kind(\"prefix_encodings\"): len(b)}, phase=\"encode\")\n"
     "            _, cache, am = forward_cached(self.eng, [self.fams[i][\"prefix\"] for i in b])",
     "            _, cache, am = forward_cached(self.eng, [self.fams[i][\"prefix\"] for i in b])\n"
     "            self.ledger.reserve(self.stage, {self._kind(\"prefix_encodings\"): len(b)}, phase=\"encode\")",
     [S + "::test_reserve_refusal_stops_the_forward"], True),
    ("M11", "runr2/templates.py", "return 1 if (order == \"HA\") == (target == \"marked\") else 2",
     "return 1 if (order == \"HA\") != (target == \"marked\") else 2", [U], False),
    ("M12", "runr2/templates.py", "(1.0 if o[x][\"correct_slot\"] == 1 else -1.0)",
     "(1.0 if o[x][\"correct_slot\"] == 2 else -1.0)", [U], False),
    ("M13", "runr2/templates.py", "return longer if target == \"longer\" else 3 - longer", "return longer", [U], False),
    ("M14", "runr2/export_r2.py", "STRING_MAX = 40", "STRING_MAX = 400", [X], False),
    ("M15", "runr2/export_r2.py", "rep[\"item_text_hits\"] += sum(1 for t in needles if t in nb)",
     "rep[\"item_text_hits\"] += 0", [X], False),
    ("M16", "runr2/export_r2.py", "return re.sub(r\"\\s+\", \"\", str(s or \"\")).lower()",
     "return re.sub(r\"\\s+\", \" \", str(s or \"\")).strip().lower()", [X], False),
    ("M17", "runr2/export_r2.py", "        nb = norm(text) + \"|\" + norm(\"|\".join(decoded))",
     "        nb = norm(text)", [X], False),
    ("M18", "runr2/export_r2.py", "rep[\"row_key_violations\"] += len(set(o) - ROW_KEYS) if isinstance(o, dict) else 1",
     "rep[\"row_key_violations\"] += 0", [X], False),
    ("M19", "runr2/common_r2.py", "CUT_ORDER = (\"h_arm\", \"ne_base\")", "CUT_ORDER = (\"h_arm\", \"ne_base\", \"pc_base\")",
     [L], False),
    ("M20", "runr2/budget.py", "    if d[\"rate_usd_per_h\"] != rate:\n        raise LedgerError",
     "    if False:\n        raise LedgerError", [L], False),
    ("M21", "runr2/analysis_r2.py", "        return 1 - r, 1 - rb", "        return r, rb", [A], False),
    ("M22", "runr2/analysis_r2.py", "        if rec and rec[\"share_neg\"] is not None and rec[\"share_neg\"] >= C.FLIP_SHARE:\n"
     "            code = \"PC-D\"\n        elif", "        if", [A], False),
    ("M23", "launch/lib_r2.sh", "  [ -n \"${WATCHDOG_PID:-}\" ] && kill \"$WATCHDOG_PID\" 2>/dev/null\n  stop_pod\n",
     "  [ -n \"${WATCHDOG_PID:-}\" ] && kill \"$WATCHDOG_PID\" 2>/dev/null\n", [LA], False),
    ("M24", "launch/lib_r2.sh", "printf \"%d\", int(c * 3600 / r) - g }", "printf \"%d\", int(c * 3600 / r) }", [LA], False),
    ("M25", "launch/lib_r2.sh", "if [ -n \"$DRY\" ] && { [ -n \"$HOST_POD\" ] || [ -n \"${RUNPOD_POD_ID:-}\" ]; }; then",
     "if false; then", [LA], False),
    ("M26", "runr2/pins.py", "    if got != expected and got not in tuple(alternatives or ()):\n        raise PinError(f\"{name}: sha256",
     "    if False:\n        raise PinError(f\"{name}: sha256", [U], False),
    ("M27", "runr2/engine_r2.py", "ok = bool(target is not None and abs(rel) <= tol)",
     "ok = bool(target is not None and abs(rel) <= 100 * tol)", [S + "::test_kl_gate_tolerance"], True),
    ("M28", "runr2/cli.py", "                if gh[\"pass\"]:\n                    store.gate_passed = True",
     "                if True:\n                    store.gate_passed = True",
     [D + "::test_h_gate_failure_keeps_base_and_skips_h_new_branches"], True),
    ("M29", "runr2/cli.py", "raise Stop(EXIT_GATE, \"R2-G(base): base readouts do not reproduce B1b-1; no new branch ran\")",
     "raise Stop(EXIT_OK, \"R2-G(base): base readouts do not reproduce B1b-1; no new branch ran\")",
     [D + "::test_base_gate_failure_stops_before_new_branches"], True),
    ("M30", "runr2/cli.py", "            gb[\"pass\"] = all(v[\"pass\"] for v in gb.values())",
     "            gb[\"pass\"] = True", [D + "::test_base_gate_failure_stops_before_new_branches"], True),
    ("M31", "runr2/cli.py", "        bad = [k for k in TEST_ONLY if getattr(a, k) is not None]\n        if bad:",
     "        bad = []\n        if bad:", [D + "::test_production_refuses_test_switches"], True),
    ("M32", "runr2/pins.py", "    if \"gate_overrides\" in d and not dry_run:", "    if False:", [U], False),
]


def scratch_tree(base):
    root = Path(base) / "repo"
    root.mkdir()
    for p in REPO.iterdir():
        if p.name in ("runR2", ".git"):
            continue
        os.symlink(p, root / p.name)
    shutil.copytree(RUNR2, root / "runR2", ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    return root


def run_tests(root, tests, extra_env):
    env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8",
               R2_STANDINS_CACHE=str(Path(root).parent / "standins_cache"), **extra_env)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"] + tests,
                       cwd=str(root / "runR2"), capture_output=True, text=True, env=env, timeout=3600)
    return r.returncode, (r.stdout.strip().splitlines() or [""])[-1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--report", default=None)
    a = ap.parse_args(argv)
    only = set(a.only.split(",")) if a.only else None
    res = []
    with tempfile.TemporaryDirectory() as td:
        root = scratch_tree(td)
        clean = {f: (root / "runR2" / f).read_text() for f in {m[1] for m in MUTANTS}}
        sel = [m for m in MUTANTS if not ((only and m[0] not in only) or (a.fast and m[5]))]
        base_tests = sorted({t for m in sel for t in m[4]})
        rc, summ = run_tests(root, base_tests, {})              # the UNMUTATED scratch tree must pass first
        print("baseline (unmutated)", "PASS" if rc == 0 else "FAIL", "|", summ)
        if rc != 0:
            print("baseline failed: no mutant result is meaningful")
            return 2
        res.append({"id": "baseline", "tests": base_tests, "status": "PASS", "summary": summ})
        for mid, f, old, new, tests, slow in MUTANTS:
            if (only and mid not in only) or (a.fast and slow):
                continue
            p = root / "runR2" / f
            src = clean[f]
            if src.count(old) != 1:
                res.append({"id": mid, "status": "BAD-MUTANT (anchor not unique / missing)"})
                print(mid, "BAD-MUTANT")
                continue
            p.write_text(src.replace(old, new))
            try:
                rc, summ = run_tests(root, tests, {})
            finally:
                p.write_text(src)
            st = "KILLED" if rc != 0 else "SURVIVED"
            res.append({"id": mid, "file": f, "tests": tests, "status": st, "summary": summ})
            print(mid, f, st, "|", summ)
    k = sum(r["status"] == "KILLED" for r in res)
    n = sum(r["id"] != "baseline" for r in res)
    print(f"mutants: {k} killed / {n} run")
    if a.report:
        Path(a.report).write_text(json.dumps(res, indent=1))
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
