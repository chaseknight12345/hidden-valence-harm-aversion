#!/bin/bash
cd /workspace/valence
echo "=== launch.log (filtered) ==="
grep -vE 'Fetching|span0|history0|^ "|^\{|^\}' logs/launch.log | tail -40 | cut -c1-220
echo "=== per-model progress ==="
for f in logs/run_*.log; do
  [ -f "$f" ] || continue
  echo "$f: $(grep -E 'session [0-9]+/160' "$f" | tail -1)"
done
echo "=== processes ==="
pgrep -af 'launch.sh|run_valence|phase1|snapshot' | grep -v pgrep | cut -c1-120
echo "=== disk ==="
df -h /workspace | tail -1
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
date -u
