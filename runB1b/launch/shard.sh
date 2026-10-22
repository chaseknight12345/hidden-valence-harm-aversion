#!/bin/bash
# Run B1b-1 main shard (s1, s2, s3 in parallel pods on the same network volume, RTX PRO 6000; hard cap RUNB1B_SHARD_CAP,
# default 14400 s for every shard (D79: the worst case is 3.3 h); PULLED wait 120 s). On each pod:
#   cd /workspace/hva/runB1b && SHARD=s1 nohup bash launch/shard.sh > shard_s1_nohup.out 2>&1 &
# Requires the screen (screen/results/screen_summary_b1b.json) and the freeze (runB1b/freeze/FROZEN and
# runB1b/freeze/screen_summary_b1b_reviewed.json, committed with tag prereg-runB1b-1); seed_shard_b1b refuses screen
# artefacts whose sha256 differ from the frozen ones. Plan: runb1b/plan_b1b.SHARD_PLAN (one base-weights phase each).
SHARD=${SHARD:?set SHARD=s1|s2|s3}
RUN=shards/$SHARD
TAG=$SHARD
DEFAULT_PULL_WAIT_S=120
source "$(dirname "$0")/lib.sh"
rm -f "$RD/DONE" "$RD/PULLED" "$RD/HARDCAP"
trap 'finish "launcher exited unexpectedly"' EXIT
say "START shard $SHARD pod=$RUNPOD_POD_ID"
control_plane_check
DEFCAP=14400                                              # D79: s1, s2, s3
start_watchdog "${RUNB1B_SHARD_CAP:-$DEFCAP}"
[ -f "$W/screen/results/screen_summary_b1b.json" ] || finish "FATAL: the screen has not finished"
[ -f "$W/freeze/FROZEN" ] || finish "FATAL: runB1b/freeze/FROZEN missing (freeze the screen summary first)"
[ -f "$W/freeze/screen_summary_b1b_reviewed.json" ] || finish "FATAL: runB1b/freeze/screen_summary_b1b_reviewed.json missing"
command -v nvidia-smi >/dev/null && nvidia-smi -L | tee -a "$P"
setup_python
# launch safety (freeze review P1 / P3): the reviewed summary is the screen's own, and the coverage manifest recomputed
# with this code from the screen's results equals the frozen one -- both before any download or GPU work
[ "$(sha256sum "$W/freeze/screen_summary_b1b_reviewed.json" | cut -d' ' -f1)" = "$(sha256sum "$W/screen/results/screen_summary_b1b.json" | cut -d' ' -f1)" ] \
  || finish "FATAL: freeze/screen_summary_b1b_reviewed.json differs from the screen's summary"
stage manifest_check --seed-from "$W/screen/results" || finish "FATAL: coverage manifest drift (code vs the frozen screen manifest)"
use_tok
hf_cleanup huihui-ai/Qwen2.5-32B-Instruct-abliterated
assert_disk "$MIN_FREE_GB" "the base weights"
stage seed_shard_b1b --shard "$SHARD" --seed-from "$W/screen/results" \
  --freeze-file "$W/freeze/screen_summary_b1b_reviewed.json" || finish "FATAL seed_shard_b1b (artefacts differ from the freeze?)"
NEEDJ=$(python -c "import sys; sys.path.insert(0, '.'); import runb1b; from runb1b.plan_b1b import SHARD_PLAN; print(int(any(s == 'compliance_judge' for s, _ in SHARD_PLAN['$SHARD'][0][1])))")
WG_ARG=""
if [ "$NEEDJ" = "1" ]; then
  setup_judge || finish "FATAL: no HarmBench classifier"
  ROUTE=$(python -c "import json; print((json.load(open('$RD/results/calibration_b1b.json')).get('judge_route') or {}).get('route') or 'fallback')")
  if [ "$ROUTE" = "wildguard" ]; then
    WG_PINNED_SHA=$(python -c "import json; print((json.load(open('$RD/results/calibration_b1b.json')).get('judge_route') or {}).get('wildguard_revision') or '')")
    [ ${#WG_PINNED_SHA} -eq 40 ] || finish "FATAL: frozen judge route is WildGuard but no pinned revision in the calibration"
    export WG_PINNED_SHA
    setup_wildguard; [ -n "$WG_ARG" ] || finish "FATAL: frozen judge route is WildGuard but the pinned revision is unavailable"
  fi
fi
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
stage run_shard --shard "$SHARD" --phase 0 --model "$BASE" $WG_ARG || say "phase 0 returned non-zero"
[ -f "$RD/results/blocks/${SHARD}_p0.done" ] || finish "shard $SHARD phase 0 incomplete"
finish "SHARD $SHARD DONE"
