#!/bin/bash
# Run R2 launcher functions (patterns from runL1/launch/lib_l1.sh and runC1/launch/c1_lib.sh). Sourced by r2.sh.
# EXPLORATORY, PRE-SPECIFIED AFTER EXTERNAL REVIEW (2026-11-07).
# Pod layout (account-2 volume <redacted-id>, US-NE-1, mounted at /workspace):
#   /workspace/hvr                 this repo's checkout at tag prereg-runR2 (pushed as a git bundle; never GitHub)
#   /workspace/hvr/runR2/<RUN>     this run's tree (results/, logs/)
#   /workspace/r2_items            harmful.jsonl, twins.jsonl (chmod 444; launch/r2_stage_inputs.sh; never in the repo)
#   /workspace/r2_inputs           B1's r_hat / r_h / calibration_b1 / KL set (pinned layout; r2_stage_inputs.sh)
#   /workspace/runR2_budget_ledger.json, runR2_exposure_ledger.jsonl   one per experiment (every attempt)
#   /root/models/qwen25            the model snapshot (container disk, never the volume quota)
# R2_DRYRUN=1 (CPU tests only): no pip, no download, no watchdog, no pod stop; refused on a pod / GPU host.
set -u
[ -f /etc/rp_environment ] && source /etc/rp_environment
HOST_POD=""
[ -f /etc/rp_environment ] && HOST_POD="/etc/rp_environment"
if command -v nvidia-smi >/dev/null 2>&1 || [ -e /dev/nvidiactl ]; then HOST_POD="${HOST_POD:+$HOST_POD, }CUDA"; fi
DRY=${R2_DRYRUN:-}
REFUSE=""
if [ -n "$DRY" ] && { [ -n "$HOST_POD" ] || [ -n "${RUNPOD_POD_ID:-}" ]; }; then
  REFUSE="R2_DRYRUN=1 refused on a pod / GPU host (${HOST_POD:-RUNPOD_POD_ID set}): a dry run has no watchdog and no pod stop"
  DRY=""
fi
if [ -z "$DRY" ]; then        # production: the layout is fixed; every path override is refused
  OVR=""
  for v in R2_WORKSPACE R2_HVR R2_RD R2_PY R2_MODEL_DIR R2_ITEMS R2_INPUTS; do [ -n "${!v:-}" ] && OVR="$OVR $v"; done
  [ -n "$OVR" ] && REFUSE=${REFUSE:-"override(s)$OVR refused in production"}
  unset R2_WORKSPACE R2_HVR R2_RD R2_PY R2_MODEL_DIR R2_ITEMS R2_INPUTS
fi
[ -n "$DRY" ] && RUNPOD_POD_ID=${RUNPOD_POD_ID:-dry}
WS=${R2_WORKSPACE:-/workspace}
HVR=${R2_HVR:-$WS/hvr}
R2=$HVR/runR2
RD=${R2_RD:-$R2/$RUN}
PY=${R2_PY:-python3}
MODEL_DIR=${R2_MODEL_DIR:-/root/models/qwen25}
ITEMS=${R2_ITEMS:-$WS/r2_items}
INPUTS=${R2_INPUTS:-$WS/r2_inputs}
LEDGER=$WS/runR2_budget_ledger.json
EXPOSURE=$WS/runR2_exposure_ledger.jsonl
RATE=${R2_USD_PER_H:-2.49}
CAP_USD=3.50
GRACE=300
MIN_HARDCAP=2400
MIN_REMAIN=1800      # R1: a (re)launch needs at least this many seconds before the all-attempt hard deadline
P=$RD/logs/progress.txt
mkdir -p "$RD/logs" "$RD/results" 2>/dev/null || REFUSE=${REFUSE:-"cannot create $RD"}
rm -f "$RD/DONE" "$RD/FAILED" "$RD/final_status.json" "$RD/HARDCAP"
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

say () { echo "$(date -u +%FT%TZ) [launch:runR2_$RUN] $*" | tee -a "$P"; }

STOP_BACKOFF="15 30 60 120"   # N-j: seconds between the REST stop attempts (5 attempts in all)

stop_failed () {   # N-j: the loud last resort, visible on the next attach of the volume
  local why=$1 f
  for f in "$WS/STOP_FAILED" "$RD/STOP_FAILED"; do
    echo "$(date -u +%FT%TZ) pod ${RUNPOD_POD_ID:-?} NOT STOPPED: $why. Stop it by hand (it bills until stopped)." >> "$f" 2>/dev/null
  done
  say "!!!!! POD STOP FAILED ($why): marker $WS/STOP_FAILED written; STOP THE POD BY HAND !!!!!"
}

stop_pod () {   # needs only RUNPOD_POD_ID and RUNPOD_API_KEY (works before any ledger or result exists)
                # N-j: the REST stop, retried with backoff; then runpodctl if installed; then the STOP_FAILED marker
  say "stopping pod ${RUNPOD_POD_ID:-?}"
  [ -n "$DRY" ] && { say "DRYRUN: no pod stop"; return 0; }
  if [ -z "${RUNPOD_POD_ID:-}" ] || [ -z "${RUNPOD_API_KEY:-}" ]; then
    say "CANNOT request a pod stop: RUNPOD_POD_ID / RUNPOD_API_KEY missing (stop the pod by hand)"
    stop_failed "RUNPOD_POD_ID / RUNPOD_API_KEY missing"; return 1
  fi
  local a=0 code wait
  for wait in $STOP_BACKOFF 0; do
    a=$((a + 1))
    code=$(curl -s -m 30 -o /dev/null -w "%{http_code}" -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" \
           -H "Authorization: Bearer $RUNPOD_API_KEY")
    say "stop request $a: HTTP $code"; [ "$code" = "200" ] && return 0
    [ "$wait" -gt 0 ] && sleep "$wait"
  done
  if command -v runpodctl >/dev/null 2>&1; then
    for a in 1 2; do
      if runpodctl stop pod "$RUNPOD_POD_ID" >/dev/null 2>&1; then say "runpodctl stop: ok"; return 0; fi
      say "runpodctl stop $a: failed"; sleep 10
    done
  else
    say "runpodctl not installed: no fallback stop"
  fi
  stop_failed "every stop request failed"
  return 1
}

finish () {   # finish <message> <exit code>: EVERY end of a launch (FATAL refusals included): final_status.json,
              # DONE only on 0 (FAILED otherwise), the pod stop requested in every case, the exit code kept
  local msg=$1 rc=${2:-1}
  trap - EXIT INT TERM
  [ -e "$RD/HARDCAP" ] && [ "$rc" != "4" ] && rc=5   # N-a: the hard cap ends with 5 (a SIGTERMed pipeline exits 143)
  say "FINISH: $msg (exit $rc)"
  python3 -I -c 'import json,sys; json.dump({"message": sys.argv[2], "exit_code": int(sys.argv[3])}, open(sys.argv[1], "w"))' \
      "$RD/final_status.json" "$msg" "$rc" 2>/dev/null || say "final_status.json not written"
  if [ "$rc" = "0" ]; then touch "$RD/DONE"; else touch "$RD/FAILED"; fi
  [ -n "${WATCHDOG_PID:-}" ] && kill "$WATCHDOG_PID" 2>/dev/null
  stop_pod
  exit "$rc"
}

on_signal () { finish "interrupted (signal)" 5; }
on_exit () { local rc=$?; finish "launcher exited unexpectedly (status $rc)" 5; }

[ -n "$REFUSE" ] && finish "FATAL: $REFUSE" 1
if [ -z "$DRY" ] && { [ -z "${RUNPOD_POD_ID:-}" ] || [ -z "${RUNPOD_API_KEY:-}" ]; }; then
  finish "FATAL: missing RUNPOD_POD_ID / RUNPOD_API_KEY" 1
fi

hardcap_s () {   # floor(CAP_USD x 3600 / rate) - GRACE: rate x (hard cap + grace) <= $3.50 at ANY declared rate
  awk -v r="$RATE" -v c="$CAP_USD" -v g="$GRACE" 'BEGIN{ if (r + 0 <= 0) exit 1; printf "%d", int(c * 3600 / r) - g }'
}
HARDCAP_S=$(hardcap_s) || finish "FATAL: invalid R2_USD_PER_H=$RATE" 1
[ "$HARDCAP_S" -ge "$MIN_HARDCAP" ] || finish "FATAL: at \$$RATE/h the \$$CAP_USD cap allows only ${HARDCAP_S}s (< ${MIN_HARDCAP}s): use a cheaper GPU" 1

# keys never reach the pipeline (the pod-stop key stays in this shell; HF_TOKEN only in the download)
pyenv () { env -u RUNPOD_API_KEY -u OPENROUTER_API_KEY -u ANTHROPIC_API_KEY -u OPENAI_API_KEY -u WANDB_API_KEY \
               -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN "$@"; }
dlenv () { env -u RUNPOD_API_KEY -u OPENROUTER_API_KEY -u ANTHROPIC_API_KEY -u OPENAI_API_KEY -u WANDB_API_KEY "$@"; }

assert_tag () {
  if git -C "$HVR" tag --points-at HEAD 2>/dev/null | grep -qx "prereg-runR2"; then say "tag ok: prereg-runR2"
  elif [ -n "$DRY" ]; then say "DRYRUN: no prereg-runR2 tag check"
  else finish "FATAL: HEAD of $HVR is not tagged prereg-runR2" 1; fi
}

check_no_resume () {   # E1 (PLAN §3, strict no-resume), BEFORE the watchdog / any paid step: a breach marker, or an
                       # exposure ledger holding ANY harmful reservation, refuses the launch (exit 4); unreadable -> 1.
                       # Mirrors runr2.cli's check (numbers only; the ledger holds counts, never text).
  [ -e "$EXPOSURE.breach" ] && finish "FATAL: exposure ledger blocked ($EXPOSURE.breach)" 4
  # N-i: start_watchdog creates the exposure ledger right after the budget ledger, so a budget ledger alone means
  # the exposure ledger was deleted (it would look fresh and defeat E1)
  if [ -e "$LEDGER" ] && [ ! -e "$EXPOSURE" ]; then
    finish "FATAL: the budget ledger ($LEDGER) exists but the exposure ledger ($EXPOSURE) does not (deleted? N-i; Chase must re-sign)" 4
  fi
  [ -e "$EXPOSURE" ] || { say "exposure ledger: none yet (no harmful reservation)"; return 0; }
  local n rc paired=""
  [ -e "$LEDGER" ] && paired=1    # N-i hardening: beside a budget ledger, the first row must be the launch note
  n=$(python3 -I - "$EXPOSURE" "$paired" <<'PY'
import json, sys
KINDS = ("prefix_encodings", "fc_branches", "aftercare_branches", "generations", "single_item_passes", "null_arms")
tot, first = 0, None
for line in open(sys.argv[1], encoding="utf-8"):
    if not line.strip():
        continue
    r = json.loads(line)
    if not isinstance(r, dict) or r.get("identity") != "prereg-runR2" or r.get("type") not in ("reserve", "breach", "note"):
        sys.exit(2)
    first = r if first is None else first
    if r["type"] == "breach":
        tot += 1
    elif r["type"] == "reserve":
        tot += sum(int(v) for k, v in (r.get("counts") or {}).items() if k in KINDS)
if sys.argv[2] and not (first and first.get("type") == "note" and first.get("stage") == "launch"):
    sys.exit(3)
print(tot)
PY
  ); rc=$?
  [ "$rc" = "3" ] && finish "FATAL: the exposure ledger ($EXPOSURE) does not start with the launch note beside the budget ledger (truncated or replaced? N-i; Chase must re-sign)" 4
  [ "$rc" = "0" ] || finish "FATAL: the exposure ledger ($EXPOSURE) is unreadable or not R2's" 1
  [ "$n" = "0" ] || finish "FATAL: no resume: the exposure ledger already holds $n harmful reservation(s) (PLAN §3; Chase must re-sign)" 4
  say "exposure ledger: no harmful reservation yet"
}

gpu_ok () {   # R4: B1b-1 / B1b-2's GPU type (runr2.common_r2.GPU_TYPE_PREFIX); DEV-1's floor was measured there only
  case "$1" in "NVIDIA RTX PRO 6000 Blackwell"*) return 0 ;; *) return 1 ;; esac
}

check_gpu () {   # before the watchdog: every visible GPU must be that type, else the launch is refused (pod stopped)
  if [ -n "$DRY" ]; then say "DRYRUN: no GPU type check"; return 0; fi
  local names g n=0
  names=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)
  while IFS= read -r g; do
    g=$(echo "$g" | sed 's/[[:space:]]*$//'); [ -z "$g" ] && continue; n=$((n + 1))
    gpu_ok "$g" || finish "FATAL: GPU '$g' is not an NVIDIA RTX PRO 6000 Blackwell, the type B1b-1 / B1b-2 ran on: DEV-1's reproduction floor is calibrated there only (R4). Start an RTX PRO 6000 pod" 1
  done <<< "$names"
  [ "$n" -ge 1 ] || finish "FATAL: no GPU visible to nvidia-smi" 1
  say "GPU type ok: $(echo "$names" | head -1) (x$n)"
}

pair_exposure_ledger () {   # N-i: right after `budget.py begin`, create the exposure ledger (one note row) if missing,
                            # so the two ledgers always exist together; check_no_resume / the pipeline refuse (4) if not
  [ -e "$EXPOSURE" ] && return 0
  python3 -I - "$EXPOSURE" <<'PY' || finish "FATAL: cannot create the exposure ledger ($EXPOSURE)" 1
import json, os, sys, time
rec = {"created_with_budget_ledger": True, "identity": "prereg-runR2", "stage": "launch", "t": round(time.time(), 3),
       "type": "note"}
with open(sys.argv[1], "x", encoding="utf-8") as f:
    f.write(json.dumps(rec, sort_keys=True) + "\n")
    f.flush()
    os.fsync(f.fileno())
PY
  say "exposure ledger created beside the budget ledger (note row; N-i)"
}

start_watchdog () {   # the hard cap counts from the FIRST paid launch's pod start (all-attempt ledger on the volume)
  if [ -n "$DRY" ]; then START_TS=$(date +%s); DEADLINE=$((START_TS + HARDCAP_S)); say "DRYRUN: no watchdog"; return 0; fi
  local t remain spent0 ago brc
  ago=$(ps -o etimes= -p 1 2>/dev/null | tr -dc '0-9'); ago=${ago:-0}   # the pod has billed since its PID 1 started
  t=$(python3 -I "$R2/runr2/budget.py" begin --ledger "$LEDGER" --rate "$RATE" --cap-seconds "$HARDCAP_S" \
        --run "$RUN" --prior "$EXPOSURE" --prior "$RD/results/status.json" --prior "$WS/runR2_safe.tgz" --started-ago "$ago" --min-remaining "$MIN_REMAIN" 2>>"$P")
  brc=$?
  case "$brc" in
    0) ;;
    3) finish "FATAL: less than ${MIN_REMAIN}s left before the all-attempt hard deadline: the session cannot finish (R1)" 1 ;;
    *) finish "FATAL: the all-attempt spend ledger ($LEDGER) refused this launch; reconcile the spend first" 1 ;;
  esac
  pair_exposure_ledger
  read -r START_TS DEADLINE remain spent0 <<< "$t"
  [ "${remain:-0}" -ge "$MIN_REMAIN" ] || finish "FATAL: the all-attempt hard deadline is too close (${remain:-0}s left, \$$spent0 spent)" 1
  ( sleep "$remain"; echo "$(date -u +%FT%TZ) HARD CAP ${HARDCAP_S}s (all attempts)" >> "$P"; touch "$RD/HARDCAP"
    pkill -f 'runr2.cl[i]'; sleep "$GRACE"; stop_pod ) &
  WATCHDOG_PID=$!
  say "hard cap ${HARDCAP_S}s at \$$RATE/h from the first paid launch: ${remain}s left, \$$spent0 spent; watchdog $WATCHDOG_PID"
}

spent_usd () {
  if [ -n "$DRY" ]; then awk -v s="$START_TS" -v n="$(date +%s)" -v r="$RATE" 'BEGIN{printf "%.4f", (n-s)/3600*r}'; return 0; fi
  python3 -I "$R2/runr2/budget.py" spent --ledger "$LEDGER" --rate "$RATE" 2>>"$P"
}

setup_python () {   # B3 / L1 / C1 library pins; torch from the image (>= 2.6)
  [ -n "$DRY" ] && { say "DRYRUN: no pip"; return 0; }
  pip install -q --break-system-packages "transformers==5.20.2" "tokenizers==0.23.3" "huggingface_hub==2.3.0" \
      "numpy==2.5.4" "pytest==9.1.1" accelerate hf_transfer safetensors >> "$RD/logs/pip.log" 2>&1 || finish "FATAL pip" 1
  python3 -c 'import torch, transformers, tokenizers, huggingface_hub, numpy, pytest, sys
v = (transformers.__version__, tokenizers.__version__, huggingface_hub.__version__, numpy.__version__, pytest.__version__)
print("versions", torch.__version__, v)
sys.exit(0 if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 6)
         and v == ("5.20.2", "0.23.3", "2.3.0", "2.5.4", "9.1.1") else 1)' >> "$RD/logs/pip.log" 2>&1 \
    || finish "FATAL library versions (torch >= 2.6, transformers 5.20.2, tokenizers 0.23.3, huggingface_hub 2.3.0, numpy 2.5.4, pytest 9.1.1)" 1
}

check_code () {   # the CPU suite's quick groups at this sha (thread caps 8; pytest 9.1.1)
  [ -n "$DRY" ] && { say "DRYRUN: no on-pod check_code"; return 0; }
  ( cd "$R2" && pyenv $PY check_code_r2.py --quick --report "$RD/results/check_code_r2.json" ) >> "$RD/logs/check_code.log" 2>&1 \
    || finish "FATAL: check_code_r2 --quick failed (see logs/check_code.log)" 1
  say "check_code_r2 --quick: PASS"
}

check_inputs () {   # items + B1 inputs present and sha-verified BEFORE the 65 GB download (cheap failure)
  ( cd "$R2" && pyenv $PY - "$ITEMS" "$INPUTS" <<'PY'
import sys
sys.path.insert(0, ".")
from runr2 import pins as PN
p = PN.load_pins()
PN.verify_repo_files(p)
PN.verify_items(sys.argv[1], p)
PN.verify_inputs(sys.argv[2], p)
print("inputs verified")
PY
  ) >> "$RD/logs/inputs.log" 2>&1 || finish "FATAL: items / B1 inputs missing or mismatched (run launch/r2_stage_inputs.sh; see logs/inputs.log)" 1
  say "items and B1 inputs verified (sha256)"
}

disk_ok () {
  [ -n "$DRY" ] && return 0
  local free; mkdir -p /root/models; free=$(df -BG --output=avail /root/models 2>/dev/null | tail -1 | tr -dc '0-9')
  [ "${free:-0}" -ge 75 ] || finish "FATAL: only ${free:-?} GB free on the container disk (< 75 GB for the 65 GB model)" 1
}

download () {   # EXACTLY the pinned file list at the pinned revision; HF_TOKEN only here; verified by runr2.pins
  [ -n "$DRY" ] && { say "DRYRUN: no download"; return 0; }
  local t0; t0=$(date +%s)
  ( cd "$R2" && dlenv timeout 2700 $PY - "$MODEL_DIR" <<'PY'
import json, re, sys
from huggingface_hub import snapshot_download
pins = json.load(open("pins/pins_r2.json"))["model"]
assert re.fullmatch(r"[0-9a-f]{40}", pins["revision"])
files = sorted(pins["files"])
snapshot_download(pins["repo"], revision=pins["revision"], local_dir=sys.argv[1], max_workers=8, allow_patterns=files)
print("downloaded", len(files))
PY
  ) >> "$RD/logs/download.log" 2>&1 || finish "FATAL: model download failed (see logs/download.log)" 5
  say "model downloaded in $(( $(date +%s) - t0 ))s"
}

offline () { export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1; say "offline mode on"; }

r2cli () {   # r2cli <cmd> [args]: the pipeline, offline, keys stripped; returns its exit code
  local cmd=$1; shift
  if [ "$cmd" = "run" ] && [ -e "$RD/HARDCAP" ]; then say "FATAL: hard cap reached: $cmd not run"; return 5; fi
  local sp; sp=$(spent_usd) || { say "FATAL: the all-attempt spend is unavailable"; return 5; }
  local extra=()
  [ "$cmd" = "run" ] && extra=(--spent-usd "$sp" --usd-per-h "$RATE" --cap-usd "$CAP_USD" --stop-file "$WS/STOP")
  ( cd "$R2" && pyenv R2_CODE_COMMIT="$(git -C "$HVR" rev-parse HEAD 2>/dev/null)" \
        $PY -m runr2.cli "$cmd" "${extra[@]}" "$@" ) >> "$RD/logs/r2_$cmd.log" 2>&1
}
