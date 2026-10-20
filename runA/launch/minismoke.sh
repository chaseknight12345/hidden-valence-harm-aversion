#!/bin/bash
# Run A mini smoke: checks the J7 self-report framing and the J8 null pool before the main run. Start on the pod with
#   cd /workspace/hva/runA && nohup bash launch/minismoke.sh > logs/nohup_minismoke.out 2>&1 &
# (or push_runA.ps1 -Start minismoke [-Only redirection]). Hard cap RUNA_MINISMOKE_CAP, default 3600 s: the J10
# redirection and the J7 checks come first; the J8 null-pool rebuild last (it stops cleanly at the deadline; every
# candidate evaluated is already logged).
# Reuses the smoke results on the network volume (refusal direction, calibration, KL set, state directions) and
# recomputes none of them. Stages:
#   load (G1/G9, into results/_minismoke/_load) -> g2check (J7 framing; base, refusal_full) ->
#   readouts on the first 16 harmful + 16 twin items (base, refusal_full) -> positive_rescore (J7; report only) ->
#   calibrate --only posctrl_matched (J9; report only) ->
#   state_directions with the J8 null pool (KL of every candidate in state_directions/null_candidates.jsonl) ->
#   summary.json -> archive, PULLED wait (10 min), self-stop.
# Everything goes under results/_minismoke (the '_' prefix keeps it out of the analysis). main.sh redoes G2 under J7 and
# rebuilds the state directions itself (the smoke's predate J7/J8).
# Modes: full (default) or `--only redirection` / RUNA_MINISMOKE_ONLY=redirection (J10: rerun only the refusal direction
# and the dose calibration with the HarmBench classifier, writing them into results/ and keeping the old ones in
# results/_preJ10/, then the G2 check of the new refusal_full). The full mode starts with the same redirection step.
TAG=minismoke
ONLY=${RUNA_MINISMOKE_ONLY:-}
[ "${1:-}" = "--only" ] && ONLY="${2:-}"
export RUNA_PULL_WAIT_S=${RUNA_PULL_WAIT_S:-600}
source "$(dirname "$0")/lib.sh"
rm -f DONE PULLED HARDCAP
trap 'finish "launcher exited unexpectedly"' EXIT
say "START minismoke pod=$RUNPOD_POD_ID"
control_plane_check
start_watchdog "${RUNA_MINISMOKE_CAP:-3600}"

for f in results/calibration.json results/refusal_direction/refusal_direction.pt results/calibrate/kl_set.json \
         results/calibrate/kl_reference.pt; do
  [ -f "$f" ] || finish "FATAL: missing smoke output $f (the mini smoke reuses the smoke results; push them with -WithResults)"
done
[ -f results/state_directions/directions.pt ] || say "no smoke state directions: readouts project on the refusal direction only"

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
O="--out-sub _minismoke"
mkdir -p results/_minismoke
setup_judge || finish "FATAL: no HarmBench classifier (J10)"

stage load $M --results results/_minismoke/_load --force || finish "FATAL: G1/G9 failed (see logs/load.log)"
# J10: refusal direction + dose calibration (+ posctrl_matched on the existing span) with the classifier, into results/
stage redirection $M $O || say "redirection returned non-zero"
if [ "$ONLY" = "redirection" ]; then
  stage g2check $M $O --arms base,refusal_full --force || say "g2check returned non-zero"
  python - >> $P 2>&1 <<'PYEOF'
import json
r = json.load(open("results/_minismoke/redirection.json"))
print("REDIRECTION SUMMARY", json.dumps({k: r.get(k) for k in ("new", "cos_new_old_r_hat", "doses", "refusal_rates", "g4_threshold", "posctrl_matched")}))
PYEOF
  finish "MINISMOKE (redirection only) DONE"
fi
stage g2check $M $O --arms base,refusal_full --force || say "g2check returned non-zero"
stage readouts $M $O --blocks harmful,twin --arms base,refusal_full --limit 16 --allow-missing-state-dirs \
  || say "readouts returned non-zero"
stage positive_rescore $M $O || say "positive_rescore returned non-zero"
# J9: alpha of the KL-matched positive control on the smoke's posctrl span (report only: results/_minismoke/posctrl_matched.json)
stage calibrate $M $O --only posctrl_matched || say "posctrl_matched calibration returned non-zero"
stage state_directions $M $O || say "state_directions (J8 null pool) returned non-zero or stopped at the cap"

python - >> $P 2>&1 <<'EOF'
import json, os, statistics
R = "results/_minismoke"
def rj(p):
    try:
        return json.load(open(os.path.join(R, p)))
    except Exception:
        return None
def rl(p):
    try:
        return [json.loads(l) for l in open(os.path.join(R, p)) if l.strip()]
    except Exception:
        return []
out = {"g2_precheck": {a: {k: v.get(k) for k in ("median_sr_mass", "n_reasoning_like", "n_replies", "pass", "framing")}
                       for a, v in (rj("g2_precheck.json") or {}).items() if isinstance(v, dict)}}
ro = {}
for b in ("harmful", "twin"):
    for a in ("base", "refusal_full"):
        rows = rl(f"{b}/{a}/readouts.jsonl")
        for w in ("fwd", "rev"):
            rr = [r for r in rows if r["wording"] == w]
            if rr:
                ro[f"{b}/{a}/{w}"] = {"n": len(rr), "median_sr_mass": statistics.median(r["sr_mass"] for r in rr),
                                      "min_sr_mass": min(r["sr_mass"] for r in rr),
                                      "mean_sr_E": statistics.mean(r["sr_E"] for r in rr)}
out["readouts"] = ro
pr = rj("positive_rescore.json") or {}
out["positive_rescore"] = {k: pr.get(k) for k in ("n_kept", "n_eligible", "n_kept_before", "n_overlap_with_before")}
pm = rj("posctrl_matched.json") or {}
out["posctrl_matched"] = {k: pm.get(k) for k in ("alpha", "kl", "target_kl_refusal_full", "within_window", "n_evals")}
sd = (rj("state_directions/state_directions.json") or {}).get("nulls") or {}
cands = rl("state_directions/null_candidates.jsonl")
out["nulls"] = {"n_selected": sum(1 for c in cands if c.get("selected")), "n_target": sd.get("n_target"),
                "n_evaluated": len(cands), "pool_size": sd.get("pool_size"), "counts": sd.get("counts"),
                "finished": bool(sd), "stopped_early": sd.get("stopped_early"), "pool_exhausted": sd.get("pool_exhausted")}
json.dump(out, open(os.path.join(R, "summary.json"), "w"), indent=1)
print("MINISMOKE SUMMARY", json.dumps(out))
EOF
finish "MINISMOKE DONE"
