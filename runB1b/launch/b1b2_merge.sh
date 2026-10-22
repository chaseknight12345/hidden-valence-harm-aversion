#!/bin/bash
# Run B1b-2 merge + analysis + safe export (no GPU; cap RUNB1B2_MERGE_CAP, default 3600 s; PULLED wait 120 s):
#   cd /workspace/hva/runB1b && nohup bash launch/b1b2_merge.sh > b2_merge_nohup.out 2>&1 &
# Refuses unless every shard is DONE. Writes b2/merged/results (union, conflict-checked, coverage + screen inputs
# checked: FATAL on a missing screen input), b2/merged/analysis (analysis/prereg_analysis_b1b2.py with the frozen
# analysis/h7_power.json whose sha256 is pinned in freeze/h7_power_b1b2.sha256 (D108), reading B1b-1's merged results
# fail closed and sha-checked against its merge manifest (D105)) and /workspace/b1b2_safe/ (numbers-only export,
# allowlist + item-text scan; tgz /workspace/b1b2_safe.tgz) for the PC.
RUN=b2/merged
TAG=b2merge
DEFAULT_PULL_WAIT_S=120
source "$(dirname "$0")/lib_b2.sh"
rm -f "$RD/DONE" "$RD/PULLED" "$RD/HARDCAP"
trap 'finish "launcher exited unexpectedly"' EXIT
say "START B1b-2 merge pod=$RUNPOD_POD_ID"
control_plane_check
start_watchdog "${RUNB1B2_MERGE_CAP:-3600}"
setup_python
for s in s1 s2 s3; do [ -f "$W/b2/shards/$s/DONE" ] || finish "FATAL: shard $s not DONE"; done
[ -f "analysis/h7_power.json" ] || finish "FATAL: analysis/h7_power.json (frozen) missing"
[ -f "freeze/h7_power_b1b2.sha256" ] || finish "FATAL: freeze/h7_power_b1b2.sha256 (frozen sha of h7_power.json) missing (D108)"
H7SHA=$(tr -dc '0-9a-f' < freeze/h7_power_b1b2.sha256 | cut -c1-64)
stage manifest_check_b2 --seed-from "$W/b2/screen/results" || finish "FATAL: coverage manifest drift"
stage check_b1b1 --seed-from "$W/b2/screen/results" --b1b1-merged "$B1M" || finish "FATAL: B1b-1's merged tree differs (D105)"
# D115: skip the merge only on the success marker merge_b2 writes AFTER its coverage / screen-input checks
if [ ! -f "$RD/results/merge_ok_b1b2.json" ]; then
  rm -rf "$RD/results"; mkdir -p "$RD/results"
  timeout 1800 python -m runb1b2.cli merge_b2 --root "$RD/_mergectx" --shard-root "$W/b2/shards" --shards s1,s2,s3 \
      --merge-out "$RD/results" >> "$RD/logs/merge.log" 2>&1 || finish "FATAL merge_b2 (see logs/merge.log)"
fi
[ -f "$RD/results/coverage_check_b1b2.json" ] && say "coverage: $(python -c "import json; c=json.load(open('$RD/results/coverage_check_b1b2.json')); print(len(c['missing']), 'of', c['expected'], 'expected outputs missing')")"
timeout 1800 python analysis/prereg_analysis_b1b2.py --results "$RD/results" --b1b1-results "$B1M" --b1b1-screen "$B1S" \
    --h7-power-sha "$H7SHA" --out "$RD/analysis" >> "$RD/logs/analysis.log" 2>&1 || say "analysis returned non-zero (see logs/analysis.log)"
rm -rf "$WS/b1b2_safe"; mkdir -p "$WS/b1b2_safe"
if [ -d "$RD/analysis" ]; then
  python launch/b1b2_safe_export.py --scan-only "$RD/analysis" --items ../runA/items >> "$RD/logs/export.log" 2>&1 \
    || finish "FATAL: the analysis folder failed the item-text scan (nothing copied)"
fi
python launch/b1b2_safe_export.py "$RD/results" "$WS/b1b2_safe/results" --items ../runA/items >> "$RD/logs/export.log" 2>&1 \
  && { [ ! -d "$RD/analysis" ] || cp -r "$RD/analysis" "$WS/b1b2_safe/analysis"; } && tar czf "$WS/b1b2_safe.tgz" -C "$WS" b1b2_safe \
  && say "safe export: $(tail -1 "$RD/logs/export.log")" || say "SAFE EXPORT FAILED OR SCAN HIT: nothing to copy off the pod"
finish "MERGE DONE"
