#!/bin/bash
# Run B1b-2 launcher functions: B1b's lib.sh (W = $HVA/runB1b, downloads, HF cache fix, disk assertion, watchdog, STOP /
# cap checks, pod stop) with the B1b-2 CLI (python -m runb1b2.cli) and B1b-2's watchdog pattern. The caller sets RUN
# (b2/screen | b2/shards/s1 | b2/shards/s2 | b2/shards/s3 | b2/merged) and TAG.
# B1b-1's trees on the volume are INPUTS (read only): $W/screen/results (its screen) and $W/merged/results (its merge).
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
B1S=${RUNB1B2_B1B1_SCREEN:-$W/screen/results}
B1M=${RUNB1B2_B1B1_MERGED:-$W/merged/results}

start_watchdog () {
  local cap=$1
  if [ -n "$DRY" ]; then START_TS=$(date +%s); DEADLINE=$((START_TS + cap)); say "DRYRUN: no watchdog"; return 0; fi
  (
    sleep "$cap"
    echo "$(date -u +%FT%TZ) [launch:runB1b2_$TAG] HARD CAP ${cap}s reached: killing stages" >> "$P"
    touch "$RD/HARDCAP"
    pkill -f 'runb1b2.cl[i]' 2>/dev/null
    sleep $((PULL_WAIT_S + 300))
    echo "$(date -u +%FT%TZ) [launch:runB1b2_$TAG] watchdog: main script did not stop the pod; stopping" >> "$P"
    for a in $(seq 1 30); do
      curl -s -m 30 -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" -H "Authorization: Bearer $RUNPOD_API_KEY" >/dev/null 2>&1
      sleep 120
    done
  ) &
  WATCHDOG_PID=$!
  START_TS=$(date +%s)
  DEADLINE=$((START_TS + cap))
  say "hard cap ${cap}s (deadline $(date -u -d @$DEADLINE +%FT%TZ)); watchdog pid $WATCHDOG_PID"
}

archive () {   # B1b-2 trees hold numbers only (no generations); hidden states stay on the volume (_b2hidden)
  local name=${RUN//\//_}
  tar czf "$WS/runB1b2_${name}_PODONLY.tgz" -C "$RD" --exclude='_b2hidden' --exclude='_b2cache' \
      --exclude='_s5_transcripts' --exclude='_exploratory' results logs 2>/dev/null
  sync
  say "archived to $WS/runB1b2_${name}_PODONLY.tgz (pod / volume only; pull b1b2_safe.tgz instead)"
}

stage_at () {   # stage_at <run dir> <name> [args...]: one runb1b2 CLI stage with STOP / cap checks
  local root=$1; shift
  local name=$1; shift
  [ -f $WS/STOP ] && finish "global STOP file before $name"
  [ -f "$RD/STOP" ] && finish "STOP file before $name"
  [ -f "$RD/HARDCAP" ] && finish "hard cap reached before $name"
  local rem; rem=$(remaining)
  [ "$rem" -gt 60 ] || finish "no time left before $name"
  say "$name: start ($((rem / 60)) min left)"
  local t0; t0=$(date +%s)
  local tokargs=""
  [ -n "$TOK" ] && tokargs="--tokenizer $TOK"
  mkdir -p "$root/logs"
  timeout "$rem" python -m runb1b2.cli "$name" --root "$root" $tokargs --deadline "$DEADLINE" --stop-file "$RD/STOP" "$@" \
      >> "$root/logs/$name.log" 2>&1
  local rc=$?
  say "$name: exit $rc after $(( $(date +%s) - t0 ))s; $(tail -1 "$root/logs/progress.txt" 2>/dev/null | cut -c1-200)"
  return $rc
}
