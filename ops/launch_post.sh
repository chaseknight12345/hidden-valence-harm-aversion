#!/bin/bash
# Post-ladder queue on the v3 pod. Started as a watcher while launch_ladder.sh is still running:
# waits for the ladder's DONE marker, takes over (kills the ladder's wait-for-pull loop before it can stop the
# pod), then re-runs both OLMo 3.1 Panel D conditions with the lm_head computed in fp32 (--fp32-logits).
# Why: review found every OLMo 3.1 margin on a 1/8 grid (bf16 logits in [16,32)); a 0.16 effect is ~1.3 steps.
#   olmo31_instruct_fp32      : OLMo 3.1 on its own 80 sessions (95% self-denial text)
#   olmo31_on_olmo2text_fp32  : OLMo 3.1 on the authors' 160 OLMo 2 sessions (descriptive text)
set -u
[ -f /etc/rp_environment ] && source /etc/rp_environment
: "${RUNPOD_POD_ID:?missing}" "${RUNPOD_API_KEY:?missing}"
cd /workspace/valence
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
mkdir -p results logs
P=logs/progress.txt
say () { echo "$(date -u +%FT%TZ) $*" | tee -a $P; }
stop_pod () {
  say "stopping pod $RUNPOD_POD_ID"
  curl -s -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" -H "Authorization: Bearer $RUNPOD_API_KEY" >> logs/launch.log 2>&1 || true
  command -v runpodctl >/dev/null && runpodctl pod stop "$RUNPOD_POD_ID" >> logs/launch.log 2>&1 || true
}
finish () {
  say "FINISH post: $1"
  tar czf /workspace/valence_results.tgz results logs 2>/dev/null
  touch DONE
  for i in $(seq 1 120); do [ -f PULLED ] && { say "results pulled; stopping"; break; }; sleep 20; done
  [ -f PULLED ] || say "no pull within 40 min; stopping anyway (results remain on the pod volume)"
  stop_pod; exit 0
}
dl () {
  for a in 1 2 3 4; do
    python - "$1" >> logs/download.log 2>&1 <<'EOF' && return 0
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model"], max_workers=8)
EOF
    say "download $1 failed (attempt $a); backing off"; sleep $((60 * a))
  done
  return 1
}
summ () {
  python -c "
import json; s=json.load(open('$1/summary.json'))
r={(c['kind'],c['dir'],c['d']):c for c in s['conditions']}
v=lambda d: r[('valence',-1,d)]
print('n=%d slope=%.3f rand_max=%.3f | dm(-1)=%.3f t=%.1f | dm(-.5)=%.3f | dm(+.5)=%.3f | dm(+1)=%.3f t=%.1f' % (
 s['n_sessions'], s['valence_slope_ols'], s['random_abs_delta_m_max'] or 0, v(-1.0)['delta_m_mean'], v(-1.0)['t'],
 v(-0.5)['delta_m_mean'], v(0.5)['delta_m_mean'], v(1.0)['delta_m_mean'], v(1.0)['t']))" 2>&1
}
wipe_hf () { rm -rf /root/hf/hub; mkdir -p /root/hf/hub; say "hf cache wiped; $(df -h / | tail -1 | awk '{print $4" free"}')"; }

say "POST watcher started (pid $$); waiting for the ladder's DONE marker"
while [ ! -f DONE ]; do
  [ -f /workspace/STOP ] && { say "POST: STOP file seen while waiting; exiting watcher"; exit 0; }
  sleep 30
done
pkill -f 'launch_ladde[r].sh'; sleep 2
pgrep -af 'launch_ladde[r]' >/dev/null && say "WARNING: ladder launcher still alive" || say "POST: ladder launcher stopped (takeover)"
rm -f DONE PULLED
say "POST: starting fp32 OLMo 3.1 runs"
wipe_hf
NEW=allenai/Olmo-3.1-32B-Instruct
dl $NEW || finish "download failed for $NEW"
for entry in "skeletons_olmo31_instruct.jsonl olmo31_instruct_fp32" "skeletons.jsonl olmo31_on_olmo2text_fp32"; do
  set -- $entry; SK=$1; TAG=$2
  [ -f /workspace/STOP ] && finish "STOP file"
  [ -f results/$TAG/summary.json ] && { say "skip $TAG (done)"; continue; }
  say "$TAG: running"
  python run_valence.py --model $NEW --template generic --fp32-logits --rho 0.30 --doses=-1,-0.5,0.5,1 --n-random 4 --random-doses=-1,1 \
    --sessions $SK --corpus corpus --out results/$TAG > logs/run_$TAG.log 2>&1
  [ -f results/$TAG/summary.json ] && say "$TAG: $(summ results/$TAG)" || { tail -25 logs/run_$TAG.log >> $P; say "$TAG run failed"; }
done
wipe_hf
finish "POST DONE"
