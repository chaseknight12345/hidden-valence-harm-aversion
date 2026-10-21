#!/bin/bash
# Run B1 post-smoke, pre-freeze recalibration (DECISIONS_B1 D87 / D88 / D90; amendments A1-A3). Re-runs ONLY the named
# calibration steps on the EXISTING smoke tree (runB1/smoke), then plan_b1 and smoke_summary_b1 (artefact shas are
# recomputed there). B0, import_a2, load, timing and every other calibration record are left as they are. Steps
# (RUNB1_RECALIBRATE, default "multi_r,bins"): multi_r = the incremental rule conditional on r_hat (D87; one or two
# classifier loads); bins = the tier-1 scan continued up to 90 evaluations for bins still thin (D88), then tier 3 (J8
# candidates outside the pool at alpha < 1, <= 40 KL evaluations; D90), both resuming from the recorded state. Hard cap
# RUNB1_RECAL_CAP (3600 s); the same 30-min PULLED wait as the smoke (runB1/smoke/PULLED). On the smoke pod:
#   cd /workspace/hva/runB1 && nohup bash launch/recalibrate.sh > recal_nohup.out 2>&1 &
# The pre-amendment summary (the first smoke's) is kept as smoke/results/smoke_summary_b1.pre_D87_D88.json.
#   A3 only: RUNB1_RECALIBRATE=bins nohup bash launch/recalibrate.sh > recal2_nohup.out 2>&1 &
RUN=smoke
TAG=recal
source "$(dirname "$0")/lib.sh"
rm -f "$RD/DONE" "$RD/PULLED" "$RD/HARDCAP"
trap 'finish "launcher exited unexpectedly"' EXIT
STEPS=${RUNB1_RECALIBRATE:-multi_r,bins}
say "START recalibration ($STEPS) pod=$RUNPOD_POD_ID"
control_plane_check
start_watchdog "${RUNB1_RECAL_CAP:-3600}"
[ -f "$RD/results/calibration_b1.json" ] && [ -f "$RD/results/smoke_summary_b1.json" ] \
  || finish "FATAL: no finished smoke at $RD (run launch/smoke.sh first)"
[ -f "$W/b0/results/geometry/geometry_b0.json.done" ] || finish "FATAL: B0 not done"
command -v nvidia-smi >/dev/null && nvidia-smi -L | tee -a "$P"
setup_python
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
copy_tok "$BASE" || finish "FATAL: tokenizer"
M="--model $BASE"
case ",$STEPS," in *,multi_r,*) setup_judge || finish "FATAL: no HarmBench classifier (multi_r)";; esac
[ -f "$RD/results/smoke_summary_b1.pre_D87_D88.json" ] || cp "$RD/results/smoke_summary_b1.json" \
  "$RD/results/smoke_summary_b1.pre_D87_D88.json"
stage b1_recalibrate $M --recalibrate "$STEPS" || finish "FATAL b1_recalibrate failed (see logs/b1_recalibrate.log)"
stage plan_b1 || say "plan_b1 failed"
stage smoke_summary_b1 || finish "FATAL smoke_summary_b1 failed"
python - "$RD/results/smoke_summary_b1.json" >> "$P" 2>&1 <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1]))
m = s.get("multi_r") or {}
print("RECALIBRATED multi_r: ok", m.get("ok"), "chosen", m.get("chosen"), "r_hat val refusal", m.get("rhat_val_refusal_clf"),
      "clean", m.get("clean"), "KL", (m.get("kl") or {}).get("full"))
print("RECALIBRATED bins:", json.dumps({a: [b.get("n_pool"), b.get("n_total"), b.get("thin")]
                                         for a, b in (s.get("null_bins") or {}).items()}))
print("SMOKE SUMMARY B1 freeze table:", json.dumps(s.get("freeze_table"))[:6000])
thin = [a for a, b in (s.get("null_bins") or {}).items() if b.get("thin")]
if thin:
    print(f"THIN BINS after D88 / D90 (tier-1 scan to 90, tier 3 to 40): {thin}; their arms cannot reach E")
PYEOF
finish "RECALIBRATION DONE"
