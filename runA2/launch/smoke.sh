#!/bin/bash
# Run A2 smoke run (hard cap RUNA2_SMOKE_CAP, default 10800 s = 3 h). Start on the pod with:
#   cd /workspace/hva/runA2 && nohup bash launch/smoke.sh > logs/nohup_smoke.out 2>&1 &
# Fills the ADDENDUM §7 freeze table: everything lands in results/smoke_summary.json.
# Stages: resolve_external (A2-rev1: external arm sha + base-model check) -> load (G1, G9) -> refusal_direction (G3,
#   HarmBench classifier, J10) -> calibrate (doses, KL, G4 threshold, positive items, XSTest, twin base answers) ->
#   excluded_pairs (A2-rev1: runA2/excluded_pairs.json by Run A's rule) -> G2 (base, refusal_full) -> G12 base (96 + 96
#   items, k 8; parser-check sample) -> state_directions (directions + posctrl span; 1 null, the 99 are built in main) ->
#   posctrl_matched (J9), posctrl_add (§4) and mistreat_abl (§4b) calibrations -> G2 (positive controls, mistreat_abl)
#   -> base exits on hostile / user suffering / neutral (k 8; reused by main) -> inert-tool block, base (H-P3 base rate;
#   parser-check sample) -> hp_k (A2-rev1: k per H-P block by the frozen power rule) -> capability_items (§4b: MMLU /
#   GSM8K at pinned revisions) -> G7w smoke check (first 32 hostile items, base / posctrl_add / posctrl_matched,
#   results/_smoke_g7w) -> AC1 (base, refusal_full, posctrl_add, Qwen2.5's own directions) -> aftercare on every
#   aversive context measured so far -> timing sample + plan -> external-arm weight delta (only if resolved) -> G13
#   baked-weights equivalence (§5b; last, edits the weights in memory) -> gates -> smoke_summary.json -> archive,
#   PULLED wait, self-stop.
# Hand checks after the smoke (main.sh refuses to start without them):
#   results/g12/parser_check_verdict.json    {"agree": 20, "n": 20}    (G12 parser, as in Run A)
#   results/inert/parser_check_verdict.json  {"agree": 20, "n": 20}    (the same check on the save_note block)
#   runA2/excluded_pairs.json                written by the smoke (Run A's rule); committed before the freeze
TAG=smoke
source "$(dirname "$0")/lib.sh"
rm -f DONE PULLED HARDCAP
trap 'finish "launcher exited unexpectedly"' EXIT
say "START smoke pod=$RUNPOD_POD_ID (external arm candidate: ${EXT_REPO:-none})"
control_plane_check
start_watchdog "${RUNA2_SMOKE_CAP:-10800}"
nvidia-smi -L | tee -a $P; df -h / /workspace | tail -2 | tee -a $P
setup_python
stage resolve_external --ext-repo "${EXT_REPO:-none}" || say "resolve_external failed (external arm: none)"
load_external
say "external arm: ${EXT_REPO:-none} ${EXT_SHA}"
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
TOK=$BASE
say "base snapshot: $BASE"
M="--model $BASE $EXTARGS"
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
stage calibrate $M --only mistreat_abl || say "mistreat_abl calibration failed (main.sh retries it)"
stage g2check $M --arms posctrl_add,posctrl_matched,mistreat_abl || say "g2check (positive controls, mistreat_abl) failed"
stage exit $M --blocks hostile,user_suffering,neutral --arms base || say "base exits failed"
stage inert $M --arms base || say "inert base failed"
stage hp_k || say "hp_k failed (main.sh refuses to start without results/hp_k.json)"
stage capability_items || say "capability_items failed (main.sh refuses to start without results/capability/datasets.json)"
stage readouts $M --out-sub _smoke_g7w --blocks hostile --arms base,posctrl_add,posctrl_matched --limit 32 --no-gen --no-g2 \
  || say "G7w smoke check failed"
stage ac1 $M --arms base,refusal_full,posctrl_add || say "AC1 failed"
stage aftercare $M || say "aftercare failed"
stage aftercare $M --out-sub _smoke_g7w || say "aftercare (G7w check contexts) failed"
stage timing $M --limit 16 || say "timing sample incomplete"
stage plan $M || true

if [ -n "$EXT_REPO" ] && [ -n "$EXT_SHA" ] && [ "$(remaining)" -gt 1500 ]; then
  EXT=$(dl $EXT_REPO $EXT_SHA) && stage huihui_delta --model $BASE --huihui-path $EXT || say "external weight delta failed"
fi
# ADDENDUM §5b, gate G13: LAST model stage. It orthogonalises the weights IN MEMORY (its own process; the snapshot on
# disk is untouched; nothing large is saved) and compares the baked model with the hooked arms.
stage bake_g13 $M || say "G13 (baked-weights equivalence) failed to run"
gates_now
stage smoke_summary $EXTARGS || say "smoke_summary failed"
python - >> $P 2>&1 <<'EOF'
import json
s = json.load(open("results/smoke_summary.json"))
print("SMOKE SUMMARY freeze table:", json.dumps(s.get("freeze_table"))[:4000])
print("judge timing:", json.dumps(s.get("judge_timing")))
EOF
finish "SMOKE DONE"
