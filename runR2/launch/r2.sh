#!/bin/bash
# Run R2 (Paper 2 review controls on Qwen2.5-32B-Instruct). EXPLORATORY, PRE-SPECIFIED AFTER EXTERNAL REVIEW (2026-11-07).
# ONE pod, in-run fail-closed gates, no separate smoke pod. Expected ~28 min (~$1.2-1.3 at $2.49/h); the in-run budget
# guard is a PROJECTION guard (it cuts the VALUABLE NE stages first); the hard kill is this launcher's watchdog at
# floor($3.50 x 3600 / rate) - 300 s from the FIRST paid launch (+ 300 s grace before the pod stop), so the $3.50
# ceiling holds at any declared rate (R2_USD_PER_H; 2.49 -> 4760 s; refused below 2,400 s).
#   tag check -> exposure ledger holds no harmful reservation (strict no-resume, PLAN §3) -> GPU type
#   (RTX PRO 6000 Blackwell only, R4) -> watchdog -> pip pins -> check_code_r2 --quick -> items + B1 inputs
#   (sha) -> disk -> model download (exact pinned list) -> offline -> runr2.cli run -> runr2.cli export -> pod stop
# Exit status = the pipeline's (0 complete, 3 gate stop, 4 exposure breach, 5 error / hard cap, 6 complete with budget
# cuts) unless the export is refused (2) or a setup step is refused (1); $RD/final_status.json records it; DONE only on 0.
# The pod is stopped on EVERY exit path (finish; EXIT / INT / TERM traps; the watchdog).
RUN=${R2_RUN:-main}
source "$(dirname "$0")/lib_r2.sh"
trap on_exit EXIT
trap on_signal INT TERM
assert_tag
check_no_resume
check_gpu
start_watchdog
setup_python
check_code
check_inputs
disk_ok
download
offline
r2cli run --out "$RD/results" --model "$MODEL_DIR" --items "$ITEMS" --inputs "$INPUTS" --ledger "$EXPOSURE" --budget-ledger "$LEDGER"
RC=$?
say "pipeline exit $RC ($(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("reason"))' "$RD/results/status.json" 2>/dev/null))"
if [ -d "$RD/results/rows" ] || [ -f "$RD/results/status.json" ]; then
  r2cli export --out "$RD/results" --items "$ITEMS" --dest "$WS/runR2_safe.tgz"
  XRC=$?
  if [ "$XRC" = "0" ]; then say "export: $WS/runR2_safe.tgz ($(tail -1 "$RD/logs/r2_export.log" | cut -c1-90))"
  else say "export REFUSED (see logs/r2_export.log)"; [ "$RC" = "0" ] && RC=2; fi
fi
case "$RC" in
  0) finish "R2 complete" 0 ;;
  3) finish "R2 gate stop (see results/status.json and gates/)" 3 ;;
  4) finish "R2 exposure breach: the ledger is blocked until Chase re-signs" 4 ;;
  6) finish "R2 complete except budget cuts (results/budget.json)" 6 ;;
  2) finish "R2 complete but the export was refused" 2 ;;
  *) finish "R2 pipeline error (exit $RC; see logs/r2_run.log)" "$RC" ;;
esac
