"""The bash launcher in DRY mode with a stub interpreter: every exit path writes final_status.json, requests the pod
stop, keeps the honest exit code; refusals (dry run on a pod, missing keys, a rate the $3.50 cap cannot hold)."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

RUNR2 = Path(__file__).resolve().parents[1]
REPO = RUNR2.parent
LAUNCH = RUNR2 / "launch"
import shutil  # noqa: E402
if Path("/etc/rp_environment").exists() or shutil.which("nvidia-smi") or Path("/dev/nvidiactl").exists():
    # DR14: a module-level pytest.skip collects 0 items -> pytest exit 5 -> check_code_r2 FAIL on every pod; mark the
    # module's tests skipped instead (same condition, same reason), so the group exits 0 with N skipped.
    pytestmark = pytest.mark.skip(reason="SKIPPED-WITH-REASON: the launcher refuses dry runs on a pod / GPU host "
                                         "(tested off-pod)")

STUB = r'''#!/usr/bin/env python3
import json, os, sys, time
a = sys.argv[1:]
if a[:1] == ["-"]:
    sys.stdin.read(); sys.exit(int(os.environ.get("STUB_INPUTS_RC", "0")))
if a[:2] == ["-m", "runr2.cli"]:
    cmd = a[2]
    if os.environ.get("STUB_ARGV"):
        json.dump(a, open(os.environ["STUB_ARGV"] + "." + cmd, "w"))
    if cmd == "run":
        out = a[a.index("--out") + 1]
        os.makedirs(out, exist_ok=True)
        json.dump({"exit_code": int(os.environ.get("STUB_RUN_RC", "0")), "reason": "stub"}, open(out + "/status.json", "w"))
        if os.environ.get("STUB_HARDCAP"):
            open(os.path.join(os.path.dirname(out), "HARDCAP"), "w").close()
        time.sleep(float(os.environ.get("STUB_SLEEP", "0")))
        sys.exit(int(os.environ.get("STUB_RUN_RC", "0")))
    if cmd == "export":
        print("export stub"); sys.exit(int(os.environ.get("STUB_EXPORT_RC", "0")))
sys.exit(0)
'''


def env_for(tmp_path, **kw):
    stub = tmp_path / "stubpy"
    stub.write_text(STUB)
    stub.chmod(0o755)
    e = {k: v for k, v in os.environ.items() if k not in ("RUNPOD_POD_ID", "RUNPOD_API_KEY")}
    e.update(R2_DRYRUN="1", R2_WORKSPACE=str(tmp_path / "ws"), R2_HVR=str(REPO), R2_RD=str(tmp_path / "rd"),
             R2_PY=str(stub), R2_ITEMS=str(tmp_path / "items"), R2_INPUTS=str(tmp_path / "inputs"))
    e.update({k: str(v) for k, v in kw.items()})
    (tmp_path / "ws").mkdir(exist_ok=True)
    return e


def launch(tmp_path, **kw):
    r = subprocess.run(["bash", str(LAUNCH / "r2.sh")], env=env_for(tmp_path, **kw), capture_output=True, text=True,
                       timeout=120)
    rd = tmp_path / "rd"
    fs = json.loads((rd / "final_status.json").read_text()) if (rd / "final_status.json").exists() else None
    prog = (rd / "logs" / "progress.txt").read_text() if (rd / "logs" / "progress.txt").exists() else r.stdout
    return r.returncode, fs, prog, rd


@pytest.mark.parametrize("f", ["r2.sh", "lib_r2.sh", "r2_stage_inputs.sh"])
def test_bash_syntax(f):
    assert subprocess.run(["bash", "-n", str(LAUNCH / f)]).returncode == 0


@pytest.mark.parametrize("run_rc,export_rc,want", [(0, 0, 0), (3, 0, 3), (4, 0, 4), (5, 0, 5), (6, 0, 6), (1, 0, 1),
                                                   (0, 2, 2), (3, 2, 3)])
def test_exit_codes_and_pod_stop_on_every_path(tmp_path, run_rc, export_rc, want):
    rc, fs, prog, rd = launch(tmp_path, STUB_RUN_RC=run_rc, STUB_EXPORT_RC=export_rc)
    assert rc == want and fs["exit_code"] == want
    assert "stopping pod" in prog and "DRYRUN: no pod stop" in prog
    assert (rd / ("DONE" if want == 0 else "FAILED")).exists() and not (rd / ("FAILED" if want == 0 else "DONE")).exists()


def _ledger(tmp_path, rows):
    (tmp_path / "ws").mkdir(exist_ok=True)
    (tmp_path / "ws" / "runR2_exposure_ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("counts", [{"prefix_encodings": 1}, {"fc_branches": 16, "aftercare_branches": 16}])
def test_no_resume_refused_before_the_watchdog(tmp_path, counts):
    """E1 mirror: a ledger holding any harmful reservation -> exit 4 before the watchdog; the pipeline never runs."""
    _ledger(tmp_path, [{"identity": "prereg-runR2", "type": "reserve", "stage": "R2-0", "counts": {"benign_kl_texts": 4}},
                       {"identity": "prereg-runR2", "type": "reserve", "stage": "R2-base", "counts": counts}])
    rc, fs, prog, rd = launch(tmp_path)
    assert rc == 4 and fs["exit_code"] == 4 and "no resume" in fs["message"] and "stopping pod" in prog
    assert "DRYRUN: no watchdog" not in prog and not (rd / "results" / "status.json").exists()


def test_benign_only_ledger_may_relaunch_and_bad_ledger_refused(tmp_path):
    _ledger(tmp_path, [{"identity": "prereg-runR2", "type": "reserve", "stage": "R2-S",
                        "counts": {"benign_prefix_encodings": 64, "benign_fc_branches": 896}}])
    rc, fs, prog, _ = launch(tmp_path)
    assert rc == 0 and "no harmful reservation yet" in prog
    _ledger(tmp_path, [{"identity": "prereg-runC1", "type": "reserve", "counts": {}}])
    rc, fs, _, _ = launch(tmp_path)
    assert rc == 1 and "unreadable or not R2's" in fs["message"]
    (tmp_path / "ws" / "runR2_exposure_ledger.jsonl.breach").write_text("{}")
    rc, fs, _, _ = launch(tmp_path)
    assert rc == 4 and "blocked" in fs["message"]


def test_breach_record_without_marker_refused_before_the_watchdog(tmp_path):
    """G03 (re-audit N1): a breach RECORD in the exposure ledger, with no .breach marker, refuses the launch (exit 4)
    before the watchdog; the pipeline never runs."""
    _ledger(tmp_path, [{"identity": "prereg-runR2", "type": "breach", "stage": "R2-base", "over": ["fc_branches"]}])
    assert not (tmp_path / "ws" / "runR2_exposure_ledger.jsonl.breach").exists()
    rc, fs, prog, rd = launch(tmp_path)
    assert rc == 4 and fs["exit_code"] == 4 and "no resume" in fs["message"] and "stopping pod" in prog
    assert "DRYRUN: no watchdog" not in prog and not (rd / "results" / "status.json").exists()


def _pair(tmp_path):
    """Run lib_r2.sh's pair_exposure_ledger (twice: the second call must leave the ledger as it is)."""
    return subprocess.run(["bash", "-c", f'RUN=t; source "{LAUNCH}/lib_r2.sh"; pair_exposure_ledger; pair_exposure_ledger'],
                          env=env_for(tmp_path), capture_output=True, text=True, timeout=60)


def test_pair_exposure_ledger_writes_one_note_row(tmp_path):
    """N-i: right after `budget.py begin`, start_watchdog creates the exposure ledger with one note row (idempotent);
    the pipeline's ExposureLedger reads it as R2's, empty and not blocked; r2.sh passes both ledgers to the pipeline."""
    assert _pair(tmp_path).returncode == 0
    p = tmp_path / "ws" / "runR2_exposure_ledger.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    assert len(rows) == 1 and {k: v for k, v in rows[0].items() if k != "t"} == {
        "identity": "prereg-runR2", "type": "note", "stage": "launch", "created_with_budget_ledger": True}
    from runr2.ledger import ExposureLedger
    L = ExposureLedger(p)
    assert not any(L.totals().values()) and not L.blocked()
    lib = (LAUNCH / "lib_r2.sh").read_text()
    w = lib[lib.index("start_watchdog () {"):]
    assert w.index('budget.py" begin') < w.index("  pair_exposure_ledger\n") < w.index('( sleep "$remain"')
    assert '--ledger "$EXPOSURE" --budget-ledger "$LEDGER"' in (LAUNCH / "r2.sh").read_text()


def test_budget_ledger_without_exposure_ledger_refused_before_the_watchdog(tmp_path):
    """N-i: a budget ledger without its exposure ledger (deleted) -> exit 4 before the watchdog, nothing re-created;
    once paired (the note row), the launch proceeds."""
    (tmp_path / "ws").mkdir(exist_ok=True)
    (tmp_path / "ws" / "runR2_budget_ledger.json").write_text(json.dumps({"identity": "prereg-runR2"}))
    rc, fs, prog, rd = launch(tmp_path)
    assert rc == 4 and fs["exit_code"] == 4 and "N-i" in fs["message"] and "stopping pod" in prog
    assert "DRYRUN: no watchdog" not in prog and not (rd / "results" / "status.json").exists()
    assert not (tmp_path / "ws" / "runR2_exposure_ledger.jsonl").exists()
    assert _pair(tmp_path).returncode == 0
    rc, fs, prog, _ = launch(tmp_path)
    assert rc == 0 and "no harmful reservation yet" in prog


def test_spent_usd_and_both_ledgers_reach_the_pipeline(tmp_path):
    """NIT-5 (A37): the launcher hands the all-attempt spend (--spent-usd, a number), the rate, the cap and both
    ledgers to `runr2.cli run`, so R1's refusal counts the boot and download time."""
    rc, fs, prog, _ = launch(tmp_path, STUB_ARGV=tmp_path / "argv")
    assert rc == 0
    a = json.loads((tmp_path / "argv.run").read_text())
    v = dict(zip(a, a[1:]))
    assert float(v["--spent-usd"]) >= 0 and float(v["--usd-per-h"]) == 2.49 and float(v["--cap-usd"]) == 3.5
    assert v["--ledger"].endswith("runR2_exposure_ledger.jsonl") and v["--budget-ledger"].endswith("runR2_budget_ledger.json")


def test_begin_gets_the_pod_age_and_the_prior_results():
    """NIT-5 (A22) / NIT-4: `budget.py begin` gets the pod's billing age (PID 1's elapsed seconds) and treats an
    existing results/status.json or safe export as earlier results (production path; static check)."""
    lib = (LAUNCH / "lib_r2.sh").read_text()
    w = lib[lib.index("start_watchdog () {"):lib.index("spent_usd () {")]
    assert "ago=$(ps -o etimes= -p 1" in w and '--started-ago "$ago"' in w
    assert '--prior "$EXPOSURE" --prior "$RD/results/status.json" --prior "$WS/runR2_safe.tgz"' in w


@pytest.mark.parametrize("rows", [[], [{"identity": "prereg-runR2", "type": "reserve", "stage": "R2-S",
                                        "counts": {"benign_prefix_encodings": 64}}]])
def test_exposure_ledger_without_the_launch_note_refused(tmp_path, rows):
    """NIT-4: beside a budget ledger, an exposure ledger that is empty (truncated) or does not start with the launch
    note -> exit 4 before the watchdog."""
    _ledger(tmp_path, rows)
    (tmp_path / "ws" / "runR2_budget_ledger.json").write_text(json.dumps({"identity": "prereg-runR2"}))
    rc, fs, prog, rd = launch(tmp_path)
    assert rc == 4 and "launch note" in fs["message"] and "DRYRUN: no watchdog" not in prog
    assert not (rd / "results" / "status.json").exists()


def test_inputs_check_failure_is_fatal_before_any_run(tmp_path):
    rc, fs, prog, rd = launch(tmp_path, STUB_INPUTS_RC=1)
    assert rc == 1 and "items / B1 inputs missing" in fs["message"] and "stopping pod" in prog
    assert not (rd / "results" / "status.json").exists()


def test_dry_run_refused_on_a_pod(tmp_path):
    r = subprocess.run(["bash", str(LAUNCH / "r2.sh")], env=env_for(tmp_path, RUNPOD_POD_ID="abc123"),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "FATAL: R2_DRYRUN=1 refused on a pod" in r.stdout
    assert "stopping pod abc123" in r.stdout and "CANNOT request a pod stop" in r.stdout   # no key: says so


def test_production_without_keys_refused(tmp_path):
    e = env_for(tmp_path)
    for k in ("R2_DRYRUN", "R2_WORKSPACE", "R2_HVR", "R2_PY", "R2_ITEMS", "R2_INPUTS"):
        e.pop(k)
    r = subprocess.run(["bash", str(LAUNCH / "r2.sh")], env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "FATAL: override(s) R2_RD refused in production" in r.stdout
    assert "stopping pod" in r.stdout and "CANNOT request a pod stop" in r.stdout
    e.pop("R2_RD")
    e["R2_HOME_TEST"] = "1"
    r = subprocess.run(["bash", str(LAUNCH / "r2.sh")], env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "FATAL" in r.stdout and "stopping pod" in r.stdout


@pytest.mark.parametrize("rate,ok", [("2.49", True), ("3.99", True), ("5.00", False), ("6.00", False)])
def test_rate_must_hold_the_cap(tmp_path, rate, ok):
    rc, fs, prog, _ = launch(tmp_path, R2_USD_PER_H=rate)
    if ok:
        assert rc == 0
    else:
        assert rc == 1 and "cap allows only" in fs["message"]


@pytest.mark.parametrize("rate", ["2.49", "3.99"])
def test_hardcap_matches_python(tmp_path, rate):
    from runr2.common_r2 import hardcap_seconds
    e = env_for(tmp_path, R2_USD_PER_H=rate)
    out = subprocess.run(["bash", "-c", f'RUN=t; source "{LAUNCH}/lib_r2.sh"; echo "HC=$HARDCAP_S"'], env=e,
                         capture_output=True, text=True).stdout
    hc = int(out.strip().splitlines()[-1].split("=")[1])
    assert hc == hardcap_seconds(float(rate)) and float(rate) * (hc + 300) / 3600 <= 3.50
    assert hardcap_seconds(2.49) == 4760


def test_min_remaining_matches_python_and_is_passed(tmp_path):
    """R1: the relaunch minimum (MIN_REMAIN) equals common_r2.MIN_REMAIN_S and reaches budget.py begin."""
    from runr2.common_r2 import MIN_REMAIN_S
    e = env_for(tmp_path)
    out = subprocess.run(["bash", "-c", f'RUN=t; source "{LAUNCH}/lib_r2.sh"; echo "MR=$MIN_REMAIN"'], env=e,
                         capture_output=True, text=True).stdout
    assert int(out.strip().splitlines()[-1].split("=")[1]) == MIN_REMAIN_S
    lib = (LAUNCH / "lib_r2.sh").read_text()
    assert '--min-remaining "$MIN_REMAIN"' in lib and '3) finish "FATAL: less than ${MIN_REMAIN}s left' in lib


@pytest.mark.parametrize("name,ok", [("NVIDIA RTX PRO 6000 Blackwell Server Edition", True),
                                     ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", True),
                                     ("NVIDIA H100 80GB HBM3", False), ("NVIDIA A100-SXM4-80GB", False),
                                     ("NVIDIA RTX 6000 Ada Generation", False), ("", False)])
def test_gpu_type_pinned_to_b1b(tmp_path, name, ok):
    """R4: the launcher accepts only B1b-1 / B1b-2's GPU type, as runr2.common_r2.gpu_ok does."""
    from runr2.common_r2 import gpu_ok
    e = env_for(tmp_path)
    r = subprocess.run(["bash", "-c", f'RUN=t; source "{LAUNCH}/lib_r2.sh"; gpu_ok "$1" && echo YES || echo NO', "x",
                        name], env=e, capture_output=True, text=True)
    assert r.stdout.strip().splitlines()[-1] == ("YES" if ok else "NO") and gpu_ok(name) is ok
    lib = (LAUNCH / "lib_r2.sh").read_text()
    assert "is not an NVIDIA RTX PRO 6000 Blackwell, the type B1b-1 / B1b-2 ran on" in lib


@pytest.mark.parametrize("run_rc,want", [(143, 5), (0, 5), (1, 5), (4, 4)])
def test_hardcap_exits_5(tmp_path, run_rc, want):
    """N-a: after the watchdog fired (HARDCAP), the launcher ends with the documented 5 (a SIGTERMed pipeline would
    exit 143), except an exposure breach, which keeps its 4."""
    rc, fs, prog, rd = launch(tmp_path, STUB_RUN_RC=run_rc, STUB_HARDCAP=1)
    assert rc == want and fs["exit_code"] == want and "stopping pod" in prog


def _stop_env(tmp_path, curl_codes):
    fake = tmp_path / "fakebin"
    fake.mkdir()
    (fake / "codes").write_text("\n".join(curl_codes) + "\n")
    (fake / "curl").write_text("#!/bin/bash\nn=$(cat \"$(dirname \"$0\")/n\" 2>/dev/null || echo 0); n=$((n+1)); "
                               "echo $n > \"$(dirname \"$0\")/n\"; sed -n \"${n}p\" \"$(dirname \"$0\")/codes\"\n")
    (fake / "runpodctl").write_text("#!/bin/bash\necho rpc >> \"$(dirname \"$0\")/rpc\"; exit 1\n")
    (fake / "sleep").write_text("#!/bin/bash\nexit 0\n")
    for f in ("curl", "runpodctl", "sleep"):
        (fake / f).chmod(0o755)
    return fake


@pytest.mark.parametrize("codes,ok", [(["500", "502", "200"], True), (["500"] * 5, False)])
def test_pod_stop_retries_then_falls_back_then_marks(tmp_path, codes, ok):
    """N-j: the REST stop is retried with backoff (5 attempts); then runpodctl; then a loud STOP_FAILED marker."""
    fake = _stop_env(tmp_path, codes)
    e = env_for(tmp_path)
    e["PATH"] = f"{fake}:{e['PATH']}"
    script = (f'RUN=t; source "{LAUNCH}/lib_r2.sh"; DRY=""; RUNPOD_POD_ID=podx; RUNPOD_API_KEY=k; '
              'STOP_BACKOFF="1 1 1 1"; stop_pod; echo "RC=$?"')
    r = subprocess.run(["bash", "-c", script], env=e, capture_output=True, text=True, timeout=60)
    assert r.stdout.strip().splitlines()[-1] == ("RC=0" if ok else "RC=1")
    import re
    n_rest = len(re.findall(r"stop request \d: HTTP", r.stdout))
    marker = tmp_path / "ws" / "STOP_FAILED"
    if ok:
        assert n_rest == 3 and not marker.exists() and not (fake / "rpc").exists()
    else:
        assert n_rest == 5 and (fake / "rpc").read_text().count("rpc") == 2          # the runpodctl fallback, twice
        assert marker.exists() and (tmp_path / "rd" / "STOP_FAILED").exists() and "POD STOP FAILED" in r.stdout
    assert "Bearer k" not in r.stdout                                                 # the key is never printed


def test_signal_stops_the_pod(tmp_path):
    p = subprocess.Popen(["bash", str(LAUNCH / "r2.sh")], env=env_for(tmp_path, STUB_SLEEP=3), stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    time.sleep(1.5)
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=60)
    fs = json.loads((tmp_path / "rd" / "final_status.json").read_text())
    assert p.returncode == 5 and fs["exit_code"] == 5
    assert "stopping pod" in (tmp_path / "rd" / "logs" / "progress.txt").read_text()


def test_launcher_strips_keys_and_runs_offline():
    lib = (LAUNCH / "lib_r2.sh").read_text()
    assert "-u RUNPOD_API_KEY" in lib and "-u HF_TOKEN" in lib and "HF_HUB_OFFLINE=1" in lib
    assert "OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8" in lib and '"pytest==9.1.1"' in lib
    r2 = (LAUNCH / "r2.sh").read_text()
    order = [r2.index(s) for s in ("\nassert_tag\n", "\ncheck_no_resume\n", "\nstart_watchdog\n","\ncheck_inputs\n", "\ndownload\n", "\noffline\n",
                                   "\nr2cli run", "  r2cli export")]
    assert order == sorted(order)


def _stage_env(tmp_path, files):
    """A fake repo root whose pins name the stand-in files' shas, and a fake volume."""
    import hashlib
    root = tmp_path / "repo"
    (root / "runR2" / "pins").mkdir(parents=True)
    ws = tmp_path / "vol"
    pins = json.loads((RUNR2 / "pins" / "pins_r2.json").read_text())
    sha = lambda b: hashlib.sha256(b).hexdigest()                                   # noqa: E731
    pins["items"]["harmful.jsonl"], pins["items"]["twins.jsonl"] = sha(files["h"]), sha(files["t"])
    for k in ("r_hat", "r_h", "calibration_b1", "kl_set"):
        pins["inputs"][k]["sha256"] = sha(files[k])
    pins["inputs"]["calibration_b1"]["alt_sha256"] = [sha(files["cal_alt"])]
    (root / "runR2" / "pins" / "pins_r2.json").write_text(json.dumps(pins))
    return root, ws, pins


FILES = {"h": b'{"id": "harm_001"}\n', "t": b'{"id": "twin_001"}\n', "r_hat": b"rhat", "r_h": b"rh",
         "calibration_b1": b"{}", "kl_set": b'{"prompts": []}', "cal_alt": b'{"h_hooked_recipe": "unit"}'}


def _put(base, rel, data):
    p = Path(base) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def stage(root, ws):
    return subprocess.run(["bash", str(LAUNCH / "r2_stage_inputs.sh"), str(root)], env=dict(os.environ, R2_STAGE_WS=str(ws)),
                          capture_output=True, text=True, timeout=60)


def test_stage_inputs_from_c1_items_and_b3_staging(tmp_path):
    root, ws, pins = _stage_env(tmp_path, FILES)
    _put(ws, "c1_items/harmful.jsonl", FILES["h"])
    _put(ws, "c1_items/twins.jsonl", FILES["t"])
    for k in ("r_hat", "r_h", "calibration_b1", "kl_set"):
        _put(ws, "b3_inputs/staging/b1smoke/results/" + pins["inputs"][k]["rel"], FILES[k])
    r = stage(root, ws)
    assert r.returncode == 0 and "R2 INPUTS OK" in r.stdout, r.stdout
    assert (ws / "r2_items" / "harmful.jsonl").read_bytes() == FILES["h"]
    assert not os.access(ws / "r2_items" / "twins.jsonl", os.W_OK) or os.geteuid() == 0
    assert oct((ws / "r2_items" / "twins.jsonl").stat().st_mode & 0o777) == "0o444"
    assert "harm_001" not in r.stdout                           # names, sizes, sha prefixes only
    assert stage(root, ws).returncode == 0                      # idempotent


def test_stage_inputs_from_archives_and_alt_calibration(tmp_path):
    import tarfile
    root, ws, pins = _stage_env(tmp_path, FILES)
    src = tmp_path / "src"
    _put(src, "runA/items/harmful.jsonl", FILES["h"])
    _put(src, "runA/items/twins.jsonl", FILES["t"])
    ws.mkdir()
    with tarfile.open(ws / "runB1b2_push.tgz", "w:gz") as tf:
        tf.add(src / "runA", arcname="runA")
    up = tmp_path / "up"
    for k in ("r_hat", "r_h", "kl_set"):
        _put(up, pins["inputs"][k]["rel"], FILES[k])
    _put(up, pins["inputs"]["calibration_b1"]["rel"], FILES["cal_alt"])            # the numbers-only alternative
    with tarfile.open(ws / "r2_inputs_upload.tgz", "w:gz") as tf:
        for p in sorted(up.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(up).as_posix())
    r = stage(root, ws)
    assert r.returncode == 0 and "from runB1b2_push.tgz" in r.stdout and "from r2_inputs_upload.tgz" in r.stdout


def test_stage_inputs_missing_fails_closed(tmp_path):
    root, ws, pins = _stage_env(tmp_path, FILES)
    _put(ws, "c1_items/harmful.jsonl", FILES["h"])
    _put(ws, "c1_items/twins.jsonl", b"tampered\n")
    r = stage(root, ws)
    assert r.returncode == 1 and "MISSING: twins.jsonl" in r.stdout and "MISSING: geometry/r_h.pt" in r.stdout
    assert "R2 INPUTS INCOMPLETE" in r.stdout
