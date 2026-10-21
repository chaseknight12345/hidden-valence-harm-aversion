#!/bin/bash
# Run B1 stage B0 ALONE (normally B0 runs on the smoke pod: launch/smoke.sh; audit M9). Geometry; no generation;
# CPU-capable; hard cap RUNB1_B0_CAP, default 7200 s. On the pod:
#   cd /workspace/hva/runB1 && nohup bash launch/b0.sh > b0_nohup.out 2>&1 &
# Downloads the base model and A2's pinned huihui checkpoint to the container disk, then streams both tensor by tensor:
# results in /workspace/hva/runB1/b0/results/geometry/{geometry_b0.json, r_h.pt}. Needs Run A2's results on the volume
# (/workspace/hva/runA2/results: refusal_direction.pt, state_directions/directions.pt). ~130 GB of container disk.
RUN=b0
TAG=b0
source "$(dirname "$0")/lib.sh"
rm -f "$RD/DONE" "$RD/PULLED" "$RD/HARDCAP"
trap 'finish "launcher exited unexpectedly"' EXIT
say "START B0 pod=$RUNPOD_POD_ID"
control_plane_check
start_watchdog "${RUNB1_B0_CAP:-7200}"
[ -f "$A2R/refusal_direction/refusal_direction.pt" ] && [ -f "$A2R/state_directions/directions.pt" ] \
  || finish "FATAL: Run A2 results not found at $A2R"
df -h / $WS 2>/dev/null | tail -2 | tee -a "$P"
setup_python
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
EXT=$(dl $EXT_REPO $EXT_SHA) || finish "FATAL download $EXT_REPO"
say "snapshots: base $(basename $BASE), huihui $(basename $EXT)"
stage geometry --model "$BASE" --huihui-path "$EXT" --a2-results "$A2R" --device auto || finish "FATAL geometry failed"
python - "$RD/results/geometry/geometry_b0.json" >> "$P" 2>&1 <<'PYEOF'
import json, sys
g = json.load(open(sys.argv[1]))
s = g["summary"]
print("B0:", json.dumps({"mode": s["mode"], "min_pairwise_abs_cos": s["min_pairwise_abs_cos"],
                         "cos_r_h_r_hat": g["cosines"]["r_h_vs_r_hat"], "alpha_ls": s["alpha_ls"],
                         "rel_residual": s["rel_residual"], "harm_reading": g["pre_registered_reading"]}))
PYEOF
finish "B0 DONE"
