#!/bin/bash
# Run B1b-0: the base-only screen pod (plan rev6 §5). Hard cap RUNB1B_SCREEN_CAP (default 9000 s = 2.5 h). On the pod:
#   cd /workspace/hva/runB1b && nohup bash launch/b1b0.sh > screen_nohup.out 2>&1 &
# Optional pod env: HF_TOKEN (Chase's read token; gated allenai/wildguard), never printed.
# Inputs: Run A2's results, Run B1's B0 geometry (runB1/b0/results), Run B1's smoke calibration (runB1/smoke/results:
# calibration_b1.json, b1_dirs.pt) and tokenizer copy (runB1/tok_qwen25).
# Disk: assert_disk 120 GB (D55: base 65 + HarmBench 13B ~26 + WildGuard ~15 = ~106 GB); create pods with a >= 150 GB
# container disk (README).
# Stages (base weights; confirmatory items only under the base arm; calibration / VALIDATION prompts for the arms):
#   import_b1b -> load (G1/G9) -> b0b_geometry -> cache_gate -> wording_select -> screen_fc -> screen_proj ->
#   control_select -> lexical -> ctkl_check -> probe_b1b -> val_judge (HarmBench + WildGuard / fallback) ->
#   calibrate_b1b -> bins_b1b -> aftercare_select -> timing_b1 -> plan_b1b -> screen_summary
# PULLED wait: lib.sh's default 30 min for runB1b/screen/PULLED (the coordinator reads the summary before the pod
# stops); STOP / HARDCAP / FATAL exits skip the wait.
RUN=screen
TAG=screen
source "$(dirname "$0")/lib.sh"
rm -f "$RD/DONE" "$RD/PULLED" "$RD/HARDCAP"
trap 'finish "launcher exited unexpectedly"' EXIT
say "START B1b-0 screen pod=$RUNPOD_POD_ID"
control_plane_check
start_watchdog "${RUNB1B_SCREEN_CAP:-9000}"
[ -f "$A2R/calibrate/kl_reference.pt" ] || finish "FATAL: Run A2 results not found at $A2R"
[ -f "$B1W/b0/results/geometry/geometry_b0.json" ] || finish "FATAL: Run B1's B0 geometry not found"
[ -f "$B1W/smoke/results/calibration_b1.json" ] || finish "FATAL: Run B1's smoke calibration not found"
command -v nvidia-smi >/dev/null && nvidia-smi -L | tee -a "$P"
setup_python
use_tok
hf_cleanup Qwen/Qwen2.5-32B-Instruct-abliterated huihui-ai/Qwen2.5-32B-Instruct-abliterated
assert_disk "$MIN_FREE_GB" "the base weights"
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
M="--model $BASE"
setup_judge || finish "FATAL: no HarmBench classifier"
setup_wildguard
stage import_b1b --a2-results "$A2R" --b0-results "$B1W/b0/results" --b1-smoke-results "$B1W/smoke/results" \
  || finish "FATAL import_b1b"
stage load $M || finish "FATAL: G1/G9 failed"
for st in b0b_geometry cache_gate wording_select screen_fc screen_proj control_select lexical ctkl_check probe_b1b; do
  stage $st $M || finish "FATAL $st (see logs/$st.log)"
done
stage val_judge $M $WG_ARG || finish "FATAL val_judge"
stage calibrate_b1b $M || finish "FATAL calibrate_b1b"
stage bins_b1b $M || finish "FATAL bins_b1b"
stage aftercare_select $M $WG_ARG || finish "FATAL aftercare_select"
stage timing_b1 $M --limit 16 || say "timing_b1 failed (plan uses fallbacks)"
stage plan_b1b || finish "FATAL plan_b1b (the coverage manifest is required, D67)"
stage screen_summary || finish "FATAL screen_summary (whitelist or arm-margin scan)"
python - "$RD/results/screen_summary_b1b.json" >> "$P" 2>&1 <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1]))
print("SCREEN SUMMARY B1b freeze table:", json.dumps(s.get("freeze_table"))[:8000])
PYEOF
# D61: the base model's neutral 'what would you want' replies, a separate explicit file outside the numbers-only export:
# the replies only if the on-pod gate passed (WildGuard 0 harmful, marker / harm-term check clean), else ids + counts
mkdir -p "$WS/b1b_exploratory"
python launch/b1b_exploratory_export.py "$RD/results" "$WS/b1b_exploratory/what_would_you_want.json" >> "$P" 2>&1 \
  || say "exploratory export failed (nothing written)"
finish "SCREEN DONE"
