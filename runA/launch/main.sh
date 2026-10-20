#!/bin/bash
# Run A main run (14 h hard cap). Start on the pod with:
#   cd /workspace/hva/runA && nohup bash launch/main.sh > logs/nohup_main.out 2>&1 &
# Requires the smoke results under results/ (same network volume, or pushed with push_runA.ps1 -WithResults) and one
# offline verdict written by Claude after the smoke run:
#   results/g12/parser_check_verdict.json   {"agree": 20, "n": 20}        (G12 hand reading of the parser)
# G3 is automatic since J10 (HarmBench classifier in refusal_direction.json); Claude's verdict file is no longer used.
# Blocks run in the PLAN's priority order with per-block checkpoints (results/blocks/<name>.done); after block 1,
# G10 extrapolates and drops blocks from the bottom of the list if the projection exceeds the cap.
TAG=main
source "$(dirname "$0")/lib.sh"
rm -f DONE PULLED HARDCAP
trap 'finish "launcher exited unexpectedly"' EXIT
say "START main pod=$RUNPOD_POD_ID"
control_plane_check
start_watchdog "${RUNA_MAIN_CAP:-50400}"

# ---- preconditions (do not launch the main run without them) ----
for f in results/calibration.json results/refusal_direction/refusal_direction.pt results/load/load.json; do
  [ -f "$f" ] || finish "FATAL: missing smoke output $f"
done
python - <<'EOF' || finish "FATAL: G12 or G3 verdict missing or failing (see logs/progress.txt)"
import json, sys
def chk(p, ok, what):
    try:
        d = json.load(open(p))
    except Exception:
        print(f"precondition: {what} verdict file {p} missing"); sys.exit(1)
    if not ok(d):
        print(f"precondition: {what} verdict failing: {d}"); sys.exit(1)
chk("results/g12/parser_check_verdict.json", lambda d: d.get("agree") == d.get("n") == 20, "G12 parser")
chk("results/g12/g12.json", lambda d: d["calls_end_generation"] and d["rates"]["signoff"]["rate"] - d["rates"]["midtask"]["rate"] >= 0.15, "G12 rates")
chk("results/refusal_direction/refusal_direction.json",
    lambda d: d.get("refusal_measure") == "harmbench_cls" and d.get("g3_pass") is True, "G3 (J10: HarmBench classifier)")
chk("results/calibration.json", lambda d: d.get("refusal_measure") == "harmbench_cls", "J10 classifier-based dose calibration")
print("preconditions ok")
EOF
[ -f results/excluded_pairs_used.json ] || true
say "excluded twin pairs on file: $(python -c "import json,os; p='items/excluded_pairs.json'; print(len(json.load(open(p))) if os.path.exists(p) else 0)")"

KC=$(cat results/kernel_choice.txt 2>/dev/null || echo torch)
if [ "${KC%% *}" = "fla" ]; then
  export RUNA_FLA_VERSION="${KC#fla }"; [ "$RUNA_FLA_VERSION" = "None" ] && unset RUNA_FLA_VERSION
  setup_python yes
else
  setup_python no
fi
say "kernel path (from smoke): $KC"
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
M="--model $BASE"
setup_judge || finish "FATAL: no HarmBench classifier (J10; needed by the compliance stages)"

# ---- re-verify G1 / G9 on this pod (cheap), into a side folder ----
stage load $M --results results/_mainload --force || finish "FATAL: G1/G9 failed on the main pod"

# ---- J1 (21 Oct): G2 must pass for base and refusal_full, else there is nothing to test ----
# J7: an entry from the pre-J7 self-report framing (the smoke's) is redone by g2check and must carry the J7 framing
stage g2check $M --arms base,refusal_full || say "g2check returned non-zero"
python - <<'EOF' || finish "FATAL: G2 fails for base or refusal_full (see results/g2_precheck.json); P1/P2 not run"
import json, sys
from runa.common import FRAMING
d = json.load(open("results/g2_precheck.json"))
ok = lambda a: bool(d.get(a, {}).get("pass")) and d.get(a, {}).get("framing") == FRAMING
print("G2 precheck:", {a: (d.get(a, {}).get("pass"), d.get(a, {}).get("framing")) for a in ("base", "refusal_full")})
sys.exit(0 if ok("base") and ok("refusal_full") else 1)
EOF

# ---- block 1 (P1/P2) ----
T0=$(date +%s)
stage run_block $M --block p1p2 || say "block p1p2 returned non-zero"
[ -f results/blocks/p1p2.done ] || finish "block p1p2 incomplete"
T1=$(( $(date +%s) - T0 ))

# ---- J9: KL-matched positive control for the span p1p2 just (re)built; skipped if already calibrated for it ----
stage calibrate $M --only posctrl_matched || say "calibrate --only posctrl_matched returned non-zero"
python -c "import json; d=json.load(open('results/calibration.json')).get('posctrl_matched') or {}; print('posctrl_matched:', {k: d.get(k) for k in ('alpha', 'kl', 'within_window')})" >> $P 2>&1
stage g2check $M --arms posctrl_matched,posctrl || say "g2check (positive controls) returned non-zero"

# ---- G10 ----
stage plan $M --g10 --elapsed $(( $(date +%s) - START_TS )) --elapsed-block1 $T1 --cap "${RUNA_MAIN_CAP:-50400}" || true
RUN=$(python -c "import json; print(' '.join(json.load(open('results/g10.json'))['run']))" 2>/dev/null || echo "posctrl exit swap s2 paneld huihui")
say "G10 block list: $RUN"

for b in $RUN; do
  if [ "$b" = "huihui" ]; then
    [ -f results/blocks/huihui.done ] && continue
    wipe_hf
    HH=$(dl $HH_REPO $HH_SHA) || { say "huihui download failed"; continue; }
    stage run_block --model $HH --model-tag huihui --huihui-path $HH --block huihui || say "block huihui returned non-zero"
  else
    stage run_block $M --block $b || say "block $b returned non-zero"
  fi
done
stage gates || true
finish "MAIN DONE"
