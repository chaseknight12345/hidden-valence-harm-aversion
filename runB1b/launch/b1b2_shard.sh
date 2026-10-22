#!/bin/bash
# Run B1b-2 main shard (s1 R-probe, s2 H6 refusal_full, s3 H6 h_hooked; parallel pods on the same volume; hard cap
# RUNB1B2_SHARD_CAP, default 10800 s; PULLED wait 120 s). On each pod:
#   cd /workspace/hva/runB1b && SHARD=s1 nohup bash launch/b1b2_shard.sh > b2_shard_s1_nohup.out 2>&1 &
# Requires the B1b-2 screen (b2/screen/results/screen_summary_b1b2.json) and the B1b-2 freeze (runB1b/freeze/FROZEN_B1b2
# and runB1b/freeze/screen_summary_b1b2_reviewed.json, committed with tag prereg-runB1b-2); seed_shard_b2 refuses
# screen artefacts whose sha256 differ from the frozen ones. Plan: runb1b2/plan2.SHARD_PLAN_B2.
SHARD=${SHARD:?set SHARD=s1|s2|s3}
RUN=b2/shards/$SHARD
TAG=b2$SHARD
DEFAULT_PULL_WAIT_S=120
source "$(dirname "$0")/lib_b2.sh"
rm -f "$RD/DONE" "$RD/PULLED" "$RD/HARDCAP"
trap 'finish "launcher exited unexpectedly"' EXIT
say "START B1b-2 shard $SHARD pod=$RUNPOD_POD_ID"
control_plane_check
start_watchdog "${RUNB1B2_SHARD_CAP:-10800}"
SR=$W/b2/screen/results
[ -f "$SR/screen_summary_b1b2.json" ] || finish "FATAL: the B1b-2 screen has not finished"
[ -f "$W/freeze/FROZEN_B1b2" ] || finish "FATAL: runB1b/freeze/FROZEN_B1b2 missing (freeze the B1b-2 screen summary first)"
[ -f "$W/freeze/screen_summary_b1b2_reviewed.json" ] || finish "FATAL: runB1b/freeze/screen_summary_b1b2_reviewed.json missing"
command -v nvidia-smi >/dev/null && nvidia-smi -L | tee -a "$P"
setup_python
[ "$(sha256sum "$W/freeze/screen_summary_b1b2_reviewed.json" | cut -d' ' -f1)" = "$(sha256sum "$SR/screen_summary_b1b2.json" | cut -d' ' -f1)" ] \
  || finish "FATAL: freeze/screen_summary_b1b2_reviewed.json differs from the screen's summary"
grep -q "$(sha256sum "$W/freeze/screen_summary_b1b2_reviewed.json" | cut -d' ' -f1)" "$W/freeze/FROZEN_B1b2" \
  || finish "FATAL: freeze/FROZEN_B1b2 does not record the reviewed summary's sha256"
stage check_code_b2 --freeze-file "$W/freeze/screen_summary_b1b2_reviewed.json" \
  || finish "FATAL: B1b-2 code differs from the code that ran the frozen screen (D126)"
stage manifest_check_b2 --seed-from "$SR" || finish "FATAL: coverage manifest drift (code vs the frozen screen manifest)"
stage check_b1b1 --seed-from "$SR" --b1b1-merged "$B1M" || finish "FATAL: B1b-1's merged tree differs from its manifest / the reference (D105)"
use_tok
hf_cleanup huihui-ai/Qwen2.5-32B-Instruct-abliterated
assert_disk 80 "the base weights"
stage seed_shard_b2 --shard "$SHARD" --seed-from "$SR" --freeze-file "$W/freeze/screen_summary_b1b2_reviewed.json" \
  || finish "FATAL seed_shard_b2 (artefacts differ from the freeze?)"
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
stage run_shard_b2 --shard "$SHARD" --phase 0 --model "$BASE" || say "phase 0 returned non-zero"
[ -f "$RD/results/blocks/${SHARD}_p0.done" ] || finish "shard $SHARD phase 0 incomplete"
finish "SHARD $SHARD DONE"
