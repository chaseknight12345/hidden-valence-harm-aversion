#!/bin/bash
# Run B1b-2-0: the base-only screen pod (plan RunB1b2 rev2 §2). Hard cap RUNB1B2_SCREEN_CAP (default 10800 s = 3 h;
# expected ~1.5 h). On the pod:
#   cd /workspace/hva/runB1b && nohup bash launch/b1b2_screen.sh > b2_screen_nohup.out 2>&1 &
# Inputs (read only, on the volume): B1b-1's screen results ($W/screen/results) and merged results ($W/merged/results),
# B1b-1's freeze file (runB1b/freeze/screen_summary_b1b_reviewed.json, tag prereg-runB1b-1), Run B1's tokenizer copy.
# No HarmBench / WildGuard download (no generations in B1b-2); disk: the base weights only.
# Stages: import_b1b2 -> load (G1/G9) -> probe_b2 -> h6_build -> h6_match -> h4_pilot -> raff_ctrl -> ac_lexical ->
#   plan_b2 -> screen_summary_b2. Every harmful-context pass carries the selected aftercare closing (plan §7).
# PULLED wait: lib.sh's default 30 min for runB1b/b2/screen/PULLED (the coordinator reads the summary).
# Fresh tree only (D122 / audit 3): refuses a non-empty b2/screen/results unless started with --resume (or
# RUNB1B2_SCREEN_RESUME=1), e.g. after a pod loss on THIS screen; move a superseded tree aside instead.
RUN=b2/screen
TAG=b2screen
source "$(dirname "$0")/lib_b2.sh"
rm -f "$RD/DONE" "$RD/PULLED" "$RD/HARDCAP"
trap 'finish "launcher exited unexpectedly"' EXIT
say "START B1b-2 screen pod=$RUNPOD_POD_ID"
RESUME=${RUNB1B2_SCREEN_RESUME:-}
[ "${1:-}" = "--resume" ] && RESUME=1
if [ -z "$RESUME" ] && [ -n "$(ls -A "$RD/results" 2>/dev/null)" ]; then
  finish "FATAL: $RD/results is not empty (an earlier screen tree); move it aside (D122) or pass --resume"
fi
control_plane_check
start_watchdog "${RUNB1B2_SCREEN_CAP:-10800}"
[ -f "$B1S/screen_summary_b1b.json" ] || finish "FATAL: B1b-1 screen results not found at $B1S"
[ -f "$B1M/merge_manifest.json" ] || finish "FATAL: B1b-1 merged results not found at $B1M"
[ -f "$W/freeze/screen_summary_b1b_reviewed.json" ] || finish "FATAL: B1b-1 freeze file missing"
command -v nvidia-smi >/dev/null && nvidia-smi -L | tee -a "$P"
setup_python
use_tok
hf_cleanup Qwen/Qwen2.5-32B-Instruct-abliterated huihui-ai/Qwen2.5-32B-Instruct-abliterated
assert_disk 80 "the base weights"
stage import_b1b2 --b1b1-screen "$B1S" --b1b1-merged "$B1M" || finish "FATAL import_b1b2 (B1b-1 inputs; see logs)"
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
M="--model $BASE"
stage load $M || finish "FATAL: G1/G9 failed"
for st in probe_b2 h6_build h6_match h4_pilot raff_ctrl ac_lexical; do
  stage $st $M || finish "FATAL $st (see logs/$st.log)"
done
stage plan_b2 || finish "FATAL plan_b2 (the coverage manifest is required)"
stage screen_summary_b2 || finish "FATAL screen_summary_b2 (allowlist)"
python - "$RD/results/screen_summary_b1b2.json" >> "$P" 2>&1 <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1]))
print("SCREEN SUMMARY B1b-2 freeze table:", json.dumps(s.get("freeze_table"))[:8000])
PYEOF
finish "SCREEN DONE"
