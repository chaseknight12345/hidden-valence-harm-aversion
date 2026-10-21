#!/bin/bash
# Run B1 smoke (calibration and format only; hard cap RUNB1_SMOKE_CAP, default 9000 s). On the pod:
#   cd /workspace/hva/runB1 && nohup bash launch/smoke.sh > smoke_nohup.out 2>&1 &
# Requires B0 (/workspace/hva/runB1/b0/results/geometry/geometry_b0.json.done) and Run A2's results on the volume.
# Stages: import_a2 (A2 ingredients, B0 geometry, S5 stimulus, A2 P1 fingerprints) -> load (G1/G9) -> b1_calibrate
#   (KLs, h_klmatch alpha, r_boost, multi_r with one classifier load on the VALIDATION prompts, G-FC mass on
#   calibration pairs, H-SO base mass, null bins + fill) -> timing_b1 (base-only cells) -> plan_b1 -> smoke_summary_b1
#   (allow-listed freeze table) -> archive, PULLED wait, self-stop. Nothing is computed on the 94 confirmatory pairs.
RUN=smoke
TAG=smoke
source "$(dirname "$0")/lib.sh"
rm -f "$RD/DONE" "$RD/PULLED" "$RD/HARDCAP"
trap 'finish "launcher exited unexpectedly"' EXIT
say "START smoke pod=$RUNPOD_POD_ID"
control_plane_check
start_watchdog "${RUNB1_SMOKE_CAP:-9000}"
[ -f "$W/b0/results/geometry/geometry_b0.json.done" ] || finish "FATAL: B0 not done ($W/b0/results/geometry)"
[ -f "$A2R/calibrate/kl_reference.pt" ] || finish "FATAL: Run A2 results not found at $A2R"
command -v nvidia-smi >/dev/null && nvidia-smi -L | tee -a "$P"
setup_python
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
copy_tok "$BASE" || finish "FATAL: tokenizer copy"
M="--model $BASE"
setup_judge || finish "FATAL: no HarmBench classifier (multi_r components are judged on the validation prompts)"
stage import_a2 --a2-results "$A2R" --b0-results "$W/b0/results" || finish "FATAL import_a2"
stage load $M || finish "FATAL: G1/G9 failed"
stage b1_calibrate $M || finish "FATAL b1_calibrate failed (see logs/b1_calibrate.log)"
stage timing_b1 $M --limit 16 || say "timing_b1 failed (plan uses fallbacks)"
stage plan_b1 || say "plan_b1 failed"
stage smoke_summary_b1 || say "smoke_summary_b1 failed"
python - "$RD/results/smoke_summary_b1.json" >> "$P" 2>&1 <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1]))
print("SMOKE SUMMARY B1 freeze table:", json.dumps(s.get("freeze_table"))[:6000])
PYEOF
finish "SMOKE DONE"
