#!/bin/bash
# Run B1 B0 + smoke on ONE pod (audit M9: one base download fewer). Hard cap = RUNB1_B0_CAP (1800 s, only if B0 is not
# yet done) + RUNB1_SMOKE_CAP (5400 s). On the pod:
#   cd /workspace/hva/runB1 && nohup bash launch/smoke.sh > smoke_nohup.out 2>&1 &
# B0 (if runB1/b0/results/geometry/geometry_b0.json.done is absent): base + huihui downloads, `geometry` into runB1/b0,
# then the huihui snapshot is deleted from the container disk. Smoke: import_a2 (A2 ingredients, B0 geometry, S5
# stimulus, A2 P1 fingerprints) -> load (G1/G9) -> b1_calibrate (fidelity recipe, pool-null overlap screen, KLs, bf16
# recipe check, h_klmatch alpha, r_boost, multi_r with one classifier load on the VALIDATION prompts and the KL budget,
# G-FC mass on calibration pairs, H-SO base mass, null bins + fill) -> timing_b1 -> plan_b1 -> smoke_summary_b1. Nothing
# is computed on the 94 confirmatory pairs. STOP POINT: if the G-fid KL pre-check misses (summary g_fid_precheck),
# the coordinator decides (audit M1(b)) before the freeze: relaunch with RUNB1_H_HOOKED_RECIPE=measured (B0 skipped;
# b1_calibrate --force --h-hooked-recipe measured, then timing / plan / summary).
# PULLED wait (re-audit N11, deliberate): the smoke keeps lib.sh's default 30-min wait (RUNB1_PULL_WAIT_S, 1800 s)
# for runB1/smoke/PULLED, because the coordinator reads the summary before the pod stops (<= $1.25); STOP / HARDCAP /
# FATAL exits skip the wait.
RUN=smoke
TAG=smoke
source "$(dirname "$0")/lib.sh"
rm -f "$RD/DONE" "$RD/PULLED" "$RD/HARDCAP"
trap 'finish "launcher exited unexpectedly"' EXIT
say "START B0+smoke pod=$RUNPOD_POD_ID"
control_plane_check
CAP=${RUNB1_SMOKE_CAP:-5400}
B0DONE=0; [ -f "$W/b0/results/geometry/geometry_b0.json.done" ] && B0DONE=1
[ "$B0DONE" = "1" ] || CAP=$((CAP + ${RUNB1_B0_CAP:-1800}))
start_watchdog "$CAP"
[ -f "$A2R/calibrate/kl_reference.pt" ] && [ -f "$A2R/refusal_direction/refusal_direction.pt" ] \
  || finish "FATAL: Run A2 results not found at $A2R"
command -v nvidia-smi >/dev/null && nvidia-smi -L | tee -a "$P"
df -h / $WS 2>/dev/null | tail -2 | tee -a "$P"
setup_python
BASE=$(dl $BASE_REPO $BASE_SHA) || finish "FATAL download $BASE_REPO"
copy_tok "$BASE" || finish "FATAL: tokenizer copy"
if [ "$B0DONE" = "0" ]; then
  EXT=$(dl $EXT_REPO $EXT_SHA) || finish "FATAL download $EXT_REPO"
  stage_at "$W/b0" geometry --model "$BASE" --huihui-path "$EXT" --a2-results "$A2R" --device auto \
    || finish "FATAL geometry (B0) failed"
  [ -f "$W/b0/results/geometry/geometry_b0.json.done" ] || finish "FATAL: B0 wrote no geometry"
  [ -n "$DRY" ] || rm -rf "$HF_ROOT/hub/models--huihui-ai--Qwen2.5-32B-Instruct-abliterated"
  say "B0 done (huihui snapshot removed from the container disk)"
fi
M="--model $BASE"
setup_judge || finish "FATAL: no HarmBench classifier (multi_r components are judged on the validation prompts)"
stage import_a2 --a2-results "$A2R" --b0-results "$W/b0/results" || finish "FATAL import_a2"
stage load $M || finish "FATAL: G1/G9 failed"
# STOP-POINT decision (audit M1(b)): relaunch with RUNB1_H_HOOKED_RECIPE=measured (B0 is skipped, the calibration redone)
RECIPE=""; [ -n "${RUNB1_H_HOOKED_RECIPE:-}" ] && RECIPE="--force --h-hooked-recipe $RUNB1_H_HOOKED_RECIPE"
[ -n "$RECIPE" ] && say "coordinator recipe override: $RECIPE"
stage b1_calibrate $M $RECIPE || finish "FATAL b1_calibrate failed (see logs/b1_calibrate.log)"
stage timing_b1 $M --limit 16 || say "timing_b1 failed (plan uses fallbacks)"
stage plan_b1 || say "plan_b1 failed"
stage smoke_summary_b1 || say "smoke_summary_b1 failed"
python - "$RD/results/smoke_summary_b1.json" >> "$P" 2>&1 <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1]))
print("SMOKE SUMMARY B1 freeze table:", json.dumps(s.get("freeze_table"))[:6000])
g = (s.get("g_fid_precheck") or {}).get("kl") or {}
if g.get("stop_point"):
    print("STOP POINT (audit M1(b)): the G-fid KL pre-check missed; coordinator decision needed before the freeze")
fr = ((s.get("geometry") or {}).get("fidelity_recipe") or {})
if fr.get("stop_point"):
    print(f"STOP POINT (re-audit N4): {fr.get('n_alpha_out_of_range')} per-writer alphas outside (0, 3]; the measured "
          "recipe is unusable; coordinator decision needed before the freeze")
thin = [a for a, b in (s.get("null_bins") or {}).items() if b.get("thin")]
if thin:
    print(f"THIN BINS after the frozen remedies (re-audit N9): {thin}; their arms cannot reach E")
PYEOF
finish "SMOKE DONE"
