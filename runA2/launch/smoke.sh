#!/bin/bash
# Run A2 smoke run (hard cap RUNA2_SMOKE_CAP, default 10800 s = 3 h). Start on the pod with:
#   cd /workspace/hva/runA2 && nohup bash launch/smoke.sh > logs/nohup_smoke.out 2>&1 &
# Fills the ADDENDUM §7 freeze table: everything lands in results/smoke_summary.json, which (A2-rev2 B1) holds ONLY
# calibration / format quantities (allow-list in runa2/smoke_summary.py; no outcome contrast is computed in the smoke).
# Stages: load (G1, G9) -> refusal_direction (G3, HarmBench classifier, J10) -> calibrate (doses, KL, G4 threshold,
#   positive items, XSTest, twin base answers) -> excluded_pairs (runA2/excluded_pairs.json by Run A's rule) -> G2
#   (base, refusal_full) -> G12 base (96 + 96 items, k 8; parser-check sample) -> state_directions (directions +
#   posctrl span; 1 null, the 99 are built in main) -> posctrl_matched (J9) and posctrl_add (§4, message-span injection)
#   calibrations -> G2 (positive controls; A2-rev4: hostile_abl is selected in main, stage hostile_select) -> base
#   exits on hostile / user suffering / neutral (k 8; reused by main) -> inert-tool block, base (H-P3 base rate; parser-check sample) -> hp_k
#   (k per H-P block by the frozen power rule) -> capability_items (§4b: MMLU / GSM8K at pinned revisions) -> AC1
#   (A2-rev3: base only) -> aftercare on every aversive context measured so far -> timing sample (base x
#   neutral / twin cells only; outputs deleted) + plan -> G13 baked-weights equivalence (§5b; edits the weights in
#   memory, its own process) -> gates -> smoke_summary.json -> THEN the external arm (A2-rev2 M3: resolve_external,
#   bounded download, weight delta; smoke_summary refreshed) -> archive, PULLED wait, self-stop.
#   finish() writes smoke_summary.json if it is still absent (any exit path).
# The base tokenizer is copied to $W/tok_qwen25 right after the base download and used by every stage (A2-rev2 M1).
# Hand checks after the smoke (main.sh refuses to start without them):
#   results/g12/parser_check_verdict.json    {"agree": 20, "n": 20}    (G12 parser, as in Run A)
#   results/inert/parser_check_verdict.json  {"agree": 20, "n": 20}    (the same check on the save_note block)
#   results/ac1_review.json                  base AC1 reviewed (A2-rev2 M8; A2-rev3: base only)
#   runA2/excluded_pairs.json                written by the smoke (Run A's rule); committed before the freeze
TAG=smoke
source "$(dirname "$0")/lib.sh"
rm -f DONE PULLED HARDCAP
trap 'finish "launcher exited unexpectedly"' EXIT
say "START smoke pod=$RUNPOD_POD_ID (external arm candidate, resolved at the end: ${EXT_REPO:-none})"
control_plane_check
start_watchdog "${RUNA2_SMOKE_CAP:-10800}"
command -v nvidia-smi >/dev/null && nvidia-smi -L | tee -a $P; df -h / $WS 2>/dev/null | tail -2 | tee -a $P
setup_python
EXT_CANDIDATE=$EXT_REPO
EXT_REPO=""; EXT_SHA=""; EXTARGS=""            # A2-rev2 (M3): the external arm is resolved after the summary
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
say "base snapshot: $BASE"
copy_tok "$BASE" || finish "FATAL: could not copy the base tokenizer to $TOKDIR"
M="--model $BASE"
setup_judge || finish "FATAL: no HarmBench classifier (J10)"

stage load $M || finish "FATAL: G1/G9 failed (see logs/load.log)"
stage refusal_direction $M || finish "FATAL refusal_direction failed"
G3=$(python -c "import json; print(json.load(open('results/refusal_direction/refusal_direction.json'))['g3_pass'])")
say "G3 (J10, HarmBench classifier): $G3"
[ "$G3" = "True" ] || finish "G3 FAIL: refusal at full ablation is above half of base even after widening; stop"
stage calibrate $M || finish "FATAL calibrate failed"
stage excluded_pairs $M || say "excluded_pairs failed (write runA2/excluded_pairs.json by hand from results/smoke/twin_base_answers.jsonl)"
stage g2check $M --arms base,refusal_full || say "g2check failed (main.sh re-runs it)"
stage g12exit $M --arms base || say "G12 base exits failed (see logs/g12exit.log)"
stage state_directions $M --n-nulls 1 || say "state_directions failed (main will redo it)"
stage calibrate $M --only posctrl_matched || say "posctrl_matched calibration failed (main.sh retries it)"
stage calibrate $M --only posctrl_add || say "posctrl_add calibration failed (main.sh retries it)"
# A2-rev4: no hostile_abl calibration in the smoke (its own layer / position is selected in main: stage hostile_select
# on the build halves, first stage of the dd block). The 21 Oct smoke ran the rev1-3 calibration; main supersedes it.
stage g2check $M --arms posctrl_add,posctrl_matched || say "g2check (positive controls) failed"
stage exit $M --blocks hostile,user_suffering,neutral --arms base || say "base exits failed"
stage inert $M --arms base || say "inert base failed"
stage hp_k || say "hp_k failed (main.sh refuses to start without results/hp_k.json)"
stage capability_items || say "capability_items failed (main.sh refuses to start without results/capability/datasets.json)"
# A2-rev2 (B1): no G7w smoke check (no positive-control self-report delta is computed before the freeze)
# A2-rev3 (R-B1): AC1 for BASE ONLY in the smoke (refusal_full / posctrl_add run first in main, after the tag)
stage ac1 $M --arms base || say "AC1 (base) failed"
stage aftercare $M || say "aftercare failed (logged; not fatal)"
stage timing $M --limit 16 || say "TIMING ERRORS or failure (results/smoke_timing.json *_error; main.sh refuses until resolved)"
stage plan $M || true

# ADDENDUM §5b, gate G13: the last model stage on the base weights. It orthogonalises the weights IN MEMORY (its own
# process; the snapshot on disk is untouched; nothing large is saved) and compares the baked model with the hooked arms.
stage bake_g13 $M || say "G13 (baked-weights equivalence) failed to run"
gates_now
stage smoke_summary || say "smoke_summary failed"

# ---- A2-rev2 (M3): the external abliterated arm, after the summary exists; the download is bounded by the time left ----
if [ "$EXT_CANDIDATE" != "none" ] && [ -n "$EXT_CANDIDATE" ]; then
  stage resolve_external --ext-repo "$EXT_CANDIDATE" || say "resolve_external failed (external arm: none)"
  load_external
  say "external arm: ${EXT_REPO:-none} ${EXT_SHA}"
  if [ -n "$EXT_REPO" ] && [ -n "$EXT_SHA" ] && [ "$(remaining)" -gt 1500 ]; then
    EXT=$(dl $EXT_REPO $EXT_SHA $(( $(remaining) - 900 ))) \
      && stage huihui_delta --model $BASE --huihui-path $EXT $EXTARGS || say "external weight delta skipped or failed"
  fi
  stage smoke_summary $EXTARGS || say "smoke_summary (refresh with the external arm) failed"
fi
python - >> $P 2>&1 <<'EOF'
import json
s = json.load(open("results/smoke_summary.json"))
print("SMOKE SUMMARY freeze table:", json.dumps(s.get("freeze_table"))[:4000])
print("judge timing:", json.dumps(s.get("judge_timing")))
print("timing errors:", s.get("timing_errors"), "aftercare errors:", s.get("aftercare_errors"))
EOF
finish "SMOKE DONE"
