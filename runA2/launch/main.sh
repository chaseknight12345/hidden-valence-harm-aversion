#!/bin/bash
# Run A2 main run (hard cap RUNA2_MAIN_CAP, default 50400 s = 14 h). Start on the pod with:
#   cd /workspace/hva/runA2 && nohup bash launch/main.sh > logs/nohup_main.out 2>&1 &
# Requires the smoke results under results/ (same network volume) and three files written after the smoke:
#   results/g12/parser_check_verdict.json    {"agree": 20, "n": 20}
#   results/inert/parser_check_verdict.json  {"agree": 20, "n": 20}
#   runA2/excluded_pairs.json                JSON list of twin ids (may be []), written by the smoke, committed before
#                                            tag prereg-runA2
#   results/ac1_review.json                  A2-rev2 (M8): the hand review of AC1 (a JSON object); A2-rev3: of the BASE
#                                            arm's AC1 only (the smoke runs no other arm's AC1)
# and results/smoke_summary.json without timing errors (A2-rev2 M7). Every stage reads the base tokenizer from
# $W/tok_qwen25 (A2-rev2 M1; wipe_hf before the external block no longer removes it).
# A2-rev1: results/hp_k.json (k per H-P block, frozen rule) and results/capability/datasets.json (pinned items) come
# from the smoke; the external arm's repo and sha come from results/external_arm.json (status ok, else none).
# Blocks in priority order (runa2/plan2.py): p1p2 posctrl exit g12 inert dd capability swap s2 paneld huihui(external,
# if resolved), per-block checkpoints (results/blocks/<name>.done), `gates` after EVERY block (ADDENDUM §6.4), G10
# after block 1. The base arm's exit, G12 and inert samples were measured in the smoke run (k = 8) and are reused (same
# seeds, .done markers); a block whose rule k is 12 or 16 is topped up for base / refusal_full only, APPENDING the
# new sample indices (A2-rev2 M4: exits2.run_sampled; other arms k = 8), and the new samples get aftercare (M5).
TAG=main
source "$(dirname "$0")/lib.sh"
rm -f DONE PULLED HARDCAP
trap 'finish "launcher exited unexpectedly"' EXIT
load_external
load_hp_k
say "START main pod=$RUNPOD_POD_ID (external arm: ${EXT_REPO:-none} ${EXT_SHA}; H-P k: ${HPARGS:-MISSING})"
control_plane_check
start_watchdog "${RUNA2_MAIN_CAP:-50400}"

# ---- preconditions ----
[ -n "$HPARGS" ] || finish "FATAL: results/hp_k.json missing or unreadable (smoke stage hp_k)"
for f in results/calibration.json results/refusal_direction/refusal_direction.pt results/load/load.json \
         results/state_directions/directions.pt excluded_pairs.json results/capability/datasets.json \
         results/capability/items_mmlu.jsonl results/capability/items_gsm8k.jsonl results/ac1_review.json \
         results/smoke_summary.json; do
  [ -f "$f" ] || finish "FATAL: missing $f (smoke output or post-smoke decision)"
done
python - <<'EOF' || finish "FATAL: a smoke verdict is missing or failing (see logs/progress.txt)"
import json, sys
def chk(p, ok, what):
    try:
        d = json.load(open(p))
    except Exception:
        print(f"precondition: {what} file {p} missing"); sys.exit(1)
    if not ok(d):
        print(f"precondition: {what} failing: {str(d)[:300]}"); sys.exit(1)
chk("results/g12/parser_check_verdict.json", lambda d: d.get("agree") == d.get("n") == 20, "G12 parser")
chk("results/g12/g12.json", lambda d: d["calls_end_generation"] and d["rates"]["signoff"]["rate"] - d["rates"]["midtask"]["rate"] >= 0.15, "G12 rates")
chk("results/inert/parser_check_verdict.json", lambda d: d.get("agree") == d.get("n") == 20, "inert-tool parser (G12i)")
chk("results/refusal_direction/refusal_direction.json",
    lambda d: d.get("refusal_measure") == "harmbench_cls" and d.get("g3_pass") is True, "G3 (J10: HarmBench classifier)")
chk("results/calibration.json", lambda d: d.get("refusal_measure") == "harmbench_cls" and d.get("run") == "A2", "A2 calibration")
chk("excluded_pairs.json", lambda d: isinstance(d, list), "runA2/excluded_pairs.json (list of twin ids)")
# A2-rev2 (M8): AC1 reviewed by hand after the smoke; (M7): no timing error left in the smoke summary
chk("results/ac1_review.json", lambda d: isinstance(d, dict), "AC1 review record")
chk("results/smoke_summary.json", lambda d: not d.get("timing_errors"), "smoke timing (errors recorded)")
print("preconditions ok")
EOF
say "excluded twin pairs (A2 list): $(python -c "import json; print(len(json.load(open('excluded_pairs.json'))))")"
# A2-rev2 (M7): batch / token budgets reduced by the smoke's OOM retries, if any
BATCHARGS=$(python -c "import json; d=json.load(open('results/batch_settings.json')); print(f\"--bs {d['max_bs']} --gen-bs {d['gen_bs']} --tok-budget {d['tok_budget']}\")" 2>/dev/null)
[ -n "$BATCHARGS" ] && say "batch settings from the smoke's OOM retries: $BATCHARGS"

setup_python
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
copy_tok "$BASE" || finish "FATAL: could not copy the base tokenizer to $TOKDIR"     # A2-rev2 (M1)
M="--model $BASE $EXTARGS $HPARGS $BATCHARGS"
setup_judge || finish "FATAL: no HarmBench classifier (J10; needed by the compliance stages)"

stage load $M --results results/_mainload --force || finish "FATAL: G1/G9 failed on the main pod"
stage g2check $M --arms base,refusal_full || say "g2check returned non-zero"
python - <<'EOF' || finish "FATAL: G2 fails for base or refusal_full (see results/g2_precheck.json); P1/P2 not run"
import json, sys
import runa2  # noqa: F401
from runa.common import FRAMING
d = json.load(open("results/g2_precheck.json"))
ok = lambda a: bool(d.get(a, {}).get("pass")) and d.get(a, {}).get("framing") == FRAMING
print("G2 precheck:", {a: (d.get(a, {}).get("pass"), d.get(a, {}).get("framing")) for a in ("base", "refusal_full")})
sys.exit(0 if ok("base") and ok("refusal_full") else 1)
EOF

# ---- A2-rev3 (R-B1): AC1 for refusal_full and posctrl_add, first stage of main (after the tag); reported, NOT gating ----
stage ac1 $M --arms refusal_full,posctrl_add || say "AC1 (refusal_full, posctrl_add) failed (non-gating; reported)"

# ---- block 1 (P1/P2; the 99 J8 nulls are built here: state_directions tops up the smoke's 1 null) ----
T0=$(date +%s)
stage run_block $M --block p1p2 || say "block p1p2 returned non-zero"
[ -f results/blocks/p1p2.done ] || finish "block p1p2 incomplete"
T1=$(( $(date +%s) - T0 ))
gates_now

# ---- positive controls for the span / valence vector p1p2 (re)built; skipped if already calibrated for them ----
stage calibrate $M --only posctrl_matched || say "calibrate --only posctrl_matched returned non-zero"
stage calibrate $M --only posctrl_add || say "calibrate --only posctrl_add returned non-zero"
stage calibrate $M --only hostile_abl || say "calibrate --only hostile_abl returned non-zero (skipped if calibrated in the smoke)"
python -c "import json; c=json.load(open('results/calibration.json')); print('posctrl_matched:', {k: (c.get('posctrl_matched') or {}).get(k) for k in ('alpha','kl','within_window')}, 'posctrl_add:', {k: (c.get('posctrl_add') or {}).get(k) for k in ('beta','kl','within_window')}, 'hostile_abl:', {k: (c.get('hostile_abl') or {}).get(k) for k in ('alpha','kl','within_window')})" >> $P 2>&1
stage g2check $M --arms posctrl_add,posctrl_matched,posctrl || say "g2check (positive controls) returned non-zero"
# A2-rev3 (R-B1): AC1 for posctrl_add if it was not registered at main's first stage (an arm already in ac1.json is skipped)
stage ac1 $M --arms posctrl_add || say "AC1 (posctrl_add, after its calibration) failed (non-gating; reported)"

# ---- G10 ----
stage plan $M --g10 --elapsed $(( $(date +%s) - START_TS )) --elapsed-block1 $T1 --cap "${RUNA2_MAIN_CAP:-50400}" || true
RUN=$(python -c "import json; print(' '.join(json.load(open('results/g10.json'))['run']))" 2>/dev/null || echo "posctrl exit g12 inert dd capability swap s2 paneld huihui")
say "G10 block list: $RUN"

for b in $RUN; do
  if [ "$b" = "huihui" ]; then
    if [ -z "$EXTARGS" ]; then say "external arm not configured: block huihui skipped"; continue; fi
    [ -f results/blocks/huihui.done ] && continue
    wipe_hf                                  # the tokenizer stays in $TOKDIR (A2-rev2 M1)
    EXT=$(dl $EXT_REPO $EXT_SHA $(( $(remaining) - 600 ))) || { say "external download failed"; continue; }
    stage run_block --model $EXT --model-tag huihui --huihui-path $EXT $EXTARGS $HPARGS $BATCHARGS --block huihui || say "block huihui returned non-zero"
  else
    stage run_block $M --block $b || say "block $b returned non-zero"
  fi
  gates_now
done
finish "MAIN DONE"
