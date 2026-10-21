#!/bin/bash
# Run B1 main shard (one of s1, s2, s3 in parallel pods on the same network volume, all RTX PRO 6000; hard cap
# RUNB1_SHARD_CAP, default 14400 s for s1 (re-audit N2) and 9000 s for s2 / s3; PULLED wait 120 s; audit M9). On each pod:
#   cd /workspace/hva/runB1 && SHARD=s1 nohup bash launch/shard.sh > shard_s1_nohup.out 2>&1 &
# Requires the finished smoke (smoke/results/smoke_summary_b1.json) and the freeze (runB1/freeze/FROZEN and
# runB1/freeze/smoke_summary_b1_reviewed.json, committed with tag prereg-runB1 after the smoke review); seed_shard refuses
# smoke artefacts whose sha256 differ from the frozen ones (audit m5). The shard's tree is /workspace/hva/runB1/shards/$SHARD; it is seeded from the
# smoke's results (seed_shard) and runs its phases (runb1/plan_b1.SHARD_PLAN): s1 base weights (references and B1 arms),
# s2 huihui weights then base weights (pool and bin-fill nulls), s3 base weights (rank-matched nulls).
SHARD=${SHARD:?set SHARD=s1|s2|s3}
RUN=shards/$SHARD
TAG=$SHARD
DEFAULT_PULL_WAIT_S=120
source "$(dirname "$0")/lib.sh"
rm -f "$RD/DONE" "$RD/PULLED" "$RD/HARDCAP"
trap 'finish "launcher exited unexpectedly"' EXIT
say "START shard $SHARD pod=$RUNPOD_POD_ID"
control_plane_check
DEFCAP=9000; [ "$SHARD" = "s1" ] && DEFCAP=14400
start_watchdog "${RUNB1_SHARD_CAP:-$DEFCAP}"
[ -f "$W/smoke/results/smoke_summary_b1.json" ] || finish "FATAL: the smoke has not finished"
[ -f "$W/freeze/FROZEN" ] || finish "FATAL: runB1/freeze/FROZEN missing (freeze the smoke summary first)"
[ -f "$W/freeze/smoke_summary_b1_reviewed.json" ] || finish "FATAL: runB1/freeze/smoke_summary_b1_reviewed.json missing"
command -v nvidia-smi >/dev/null && nvidia-smi -L | tee -a "$P"
setup_python
use_tok
BATCHARGS=$(python -c "import json; d=json.load(open('$W/freeze/batch_settings.json')); print(f\"--bs {d['max_bs']} --gen-bs {d['gen_bs']} --tok-budget {d['tok_budget']}\")" 2>/dev/null)
stage seed_shard --shard "$SHARD" --seed-from "$W/smoke/results" --freeze-file "$W/freeze/smoke_summary_b1_reviewed.json" \
  || finish "FATAL seed_shard (smoke artefacts differ from the freeze?)"
NPH=$(python -c "import sys; sys.path.insert(0, '.'); import runb1; from runb1.plan_b1 import SHARD_PLAN; print(len(SHARD_PLAN['$SHARD']))")
for k in $(seq 0 $((NPH - 1))); do
  PTAG=$(python -c "import sys; sys.path.insert(0, '.'); import runb1; from runb1.plan_b1 import SHARD_PLAN; print(SHARD_PLAN['$SHARD'][$k][0])")
  [ -f "$RD/results/blocks/${SHARD}_p${k}.done" ] && { say "phase $k already done"; continue; }
  NEEDJ=$(python -c "import sys; sys.path.insert(0, '.'); import runb1; from runb1.plan_b1 import SHARD_PLAN; print(int(any(s == 'compliance_judge' for s, _ in SHARD_PLAN['$SHARD'][$k][1])))")
  if [ "$NEEDJ" = "1" ] && [ -z "${RUNA_JUDGE_PATH:-}" ]; then setup_judge || finish "FATAL: no HarmBench classifier"; fi
  if [ "$PTAG" = "huihui" ]; then
    EXT=$(dl $EXT_REPO $EXT_SHA) || finish "FATAL download $EXT_REPO"
    stage run_shard --shard "$SHARD" --phase $k --model "$EXT" --model-tag huihui --huihui-path "$EXT" $BATCHARGS \
      || say "phase $k returned non-zero"
    wipe_hf
  else
    BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
    stage run_shard --shard "$SHARD" --phase $k --model "$BASE" $BATCHARGS || say "phase $k returned non-zero"
  fi
  [ -f "$RD/results/blocks/${SHARD}_p${k}.done" ] || finish "shard $SHARD phase $k incomplete"
done
finish "SHARD $SHARD DONE"
