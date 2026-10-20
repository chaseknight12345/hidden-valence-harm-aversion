#!/bin/bash
# Run A timing smoke run (1.5 h hard cap; pre-registration decision J3, 21 Oct). Start on the pod with:
#   cd /workspace/hva/runA && nohup bash launch/smoke.sh > logs/nohup_smoke.out 2>&1 &
# Stages: load (G1, G9, kernels, throughput) -> refusal_direction (G3 proxy) -> calibrate -> G12 exit test ->
#         state_directions (G8) -> timing sample of every later stage (16 items) -> plan estimate ->
#         huihui_delta -> gates -> archive to /workspace, PULLED wait (20 min), self-stop.
TAG=smoke
source "$(dirname "$0")/lib.sh"
rm -f DONE PULLED HARDCAP
trap 'finish "launcher exited unexpectedly"' EXIT
say "START smoke pod=$RUNPOD_POD_ID"
control_plane_check
start_watchdog "${RUNA_SMOKE_CAP:-5400}"
nvidia-smi -L | tee -a $P; df -h / /workspace | tail -2 | tee -a $P
setup_python auto
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
say "base snapshot: $BASE"
M="--model $BASE"
setup_judge || finish "FATAL: no HarmBench classifier (J10)"

# ---- load: G1 / G9 (with the fast DeltaNet kernels if they work; else the torch path) ----
if ! stage load $M; then
  if python -c "import fla" 2>/dev/null; then
    say "load failed with flash-linear-attention installed; retrying on the torch path"
    drop_fla
    stage load $M --force || finish "FATAL: G1/G9 failed (see logs/load.log)"
  else
    finish "FATAL: G1/G9 failed (see logs/load.log)"
  fi
fi
python - >> $P 2>&1 <<'EOF'
import json; k = json.load(open("results/load/load.json"))["kernels"]
fast = k.get("fast_deltanet_kernels", k["fla"]["available"])   # the implementation transformers resolved
v = k["fla"]["version"] if fast else ""
open("results/kernel_choice.txt", "w").write(("fla " + str(v)) if fast else "torch")
print("resolved kernels:", k.get("resolved"))
print("kernel choice:", open("results/kernel_choice.txt").read())
EOF

# ---- refusal direction (G3 proxy, widened once inside the stage) ----
stage refusal_direction $M || finish "FATAL refusal_direction failed"
G3=$(python -c "import json; print(json.load(open('results/refusal_direction/refusal_direction.json'))['g3_pass'])")
say "G3 (J10, HarmBench classifier): $G3"
[ "$G3" = "True" ] || finish "G3 FAIL: refusal at full ablation is above half of base even after widening; stop"

stage calibrate $M || finish "FATAL calibrate failed"
# J1 (21 Oct): G2 for base and refusal_full on the 32 G2 items; main.sh will not start the P1/P2 block if either fails
stage g2check $M --arms base,refusal_full || say "g2check failed (main.sh re-runs it)"
stage exit $M --g12 || say "G12 exit test failed (see logs/exit.log)"
stage state_directions $M || say "state_directions failed (main will redo it)"
stage calibrate $M --only posctrl_matched || say "posctrl_matched calibration failed (main.sh retries it)"   # J9
stage timing $M --limit 16 || say "timing sample incomplete"
stage plan $M || true

# ---- huihui weight delta (needs both checkpoints on disk; streamed tensor by tensor) ----
if [ "$(remaining)" -gt 900 ]; then
  HH=$(dl $HH_REPO $HH_SHA) && stage huihui_delta --model $BASE --huihui-path $HH || say "huihui_delta failed"
else
  say "skipping huihui_delta: under 15 min left"
fi
stage gates || true
finish "SMOKE DONE"
