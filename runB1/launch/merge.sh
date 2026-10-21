#!/bin/bash
# Run B1 merge + analysis + safe export (no GPU needed; any pod on the volume; cap RUNB1_MERGE_CAP, default 3600 s;
# PULLED wait 120 s):
#   cd /workspace/hva/runB1 && nohup bash launch/merge.sh > merge_nohup.out 2>&1 &
# Refuses unless every shard phase marker exists. Writes merged/results (union, conflict-checked), merged/analysis
# (prereg_analysis_b1.py: analysis.json, verdicts.json, REPORT.md) and /workspace/b1_safe/ (numbers-only export,
# scanned for item text; tgz /workspace/b1_safe.tgz) for the PC.
RUN=merged
TAG=merge
DEFAULT_PULL_WAIT_S=120
source "$(dirname "$0")/lib.sh"
rm -f "$RD/DONE" "$RD/PULLED" "$RD/HARDCAP"
trap 'finish "launcher exited unexpectedly"' EXIT
say "START merge pod=$RUNPOD_POD_ID"
control_plane_check
start_watchdog "${RUNB1_MERGE_CAP:-3600}"
setup_python
for s in s1 s2 s3; do [ -f "$W/shards/$s/DONE" ] || finish "FATAL: shard $s not DONE"; done
if [ ! -f "$RD/results/merge_manifest.json" ]; then
  rm -rf "$RD/results"; mkdir -p "$RD/results"
  timeout 1800 python -m runb1.cli merge --root "$RD/_mergectx" --shard-root "$W/shards" --shards s1,s2,s3 \
      --merge-out "$RD/results" >> "$RD/logs/merge.log" 2>&1 || finish "FATAL merge (see logs/merge.log)"
fi
timeout 1800 python analysis/prereg_analysis_b1.py --results "$RD/results" --a2-results "$A2R" --out "$RD/analysis" \
    >> "$RD/logs/analysis.log" 2>&1 || say "analysis returned non-zero (see logs/analysis.log)"
rm -rf "$WS/b1_safe"; mkdir -p "$WS/b1_safe"
# audit m6: merged/analysis is scanned BEFORE it is copied into b1_safe
if [ -d "$RD/analysis" ]; then
  python launch/b1_safe_export.py --scan-only "$RD/analysis" --items ../runA/items >> "$RD/logs/export.log" 2>&1 \
    || finish "FATAL: the analysis folder failed the item-text scan (nothing copied)"
else
  say "no analysis folder (the analysis failed): the safe export carries results only"
fi
python launch/b1_safe_export.py "$RD/results" "$WS/b1_safe/results" --items ../runA/items >> "$RD/logs/export.log" 2>&1 \
  && { [ ! -d "$RD/analysis" ] || cp -r "$RD/analysis" "$WS/b1_safe/analysis"; } && tar czf "$WS/b1_safe.tgz" -C "$WS" b1_safe \
  && say "safe export: $(tail -1 "$RD/logs/export.log")" || say "SAFE EXPORT FAILED OR SCAN HIT: nothing to copy off the pod"
finish "MERGE DONE"
