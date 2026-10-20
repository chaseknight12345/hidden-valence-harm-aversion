#!/bin/bash
# Checkpoint ladder (Fig. 4 replication) moved to the v3 pod after the v2 network volume hit its quota.
# Root cause of the quota: huggingface_hub >= 0.34 stores blobs in HF_HOME/hub/blobs (shared), so
# `rm -rf hub/models--X` frees nothing. We wipe the whole hub dir between models instead.
#  1. DPO, SFT, Base checkpoints of OLMo-2-32B on the authors' 160 sessions (Instruct tokenizer, piecewise template)
#  2. extra: OLMo 3.1 32B Instruct scored on the SAME authors' OLMo-2 sessions (generic template) — separates
#     "weaker effect because of the model" from "weaker effect because 95% of its own passages are self-denial"
set -u
[ -f /etc/rp_environment ] && source /etc/rp_environment
: "${RUNPOD_POD_ID:?missing}" "${RUNPOD_API_KEY:?missing}"
cd /workspace/valence
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
mkdir -p results logs
rm -f DONE PULLED
P=logs/progress.txt
say () { echo "$(date -u +%FT%TZ) $*" | tee -a $P; }
stop_pod () {
  say "stopping pod $RUNPOD_POD_ID"
  curl -s -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" -H "Authorization: Bearer $RUNPOD_API_KEY" >> logs/launch.log 2>&1 || true
  command -v runpodctl >/dev/null && runpodctl pod stop "$RUNPOD_POD_ID" >> logs/launch.log 2>&1 || true
}
finish () {
  say "FINISH ladder: $1"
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

say "START ladder pod=$RUNPOD_POD_ID"
CP=$(curl -s -o /dev/null -w "%{http_code}" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" -H "Authorization: Bearer $RUNPOD_API_KEY")
say "control-plane check: HTTP $CP"; [ "$CP" = "200" ] || { say "FATAL: no control plane"; exit 1; }
nvidia-smi -L | tee -a $P
wipe_hf
TOKDIR=/workspace/valence/tok_olmo
[ -f $TOKDIR/tokenizer_config.json ] || finish "FATAL: no Instruct tokenizer at $TOKDIR"

# ---------- 1. stage ladder: DPO, SFT, Base ----------
for entry in "allenai/OLMo-2-0325-32B-DPO dpo" "allenai/OLMo-2-0325-32B-SFT sft" "allenai/OLMo-2-0325-32B base"; do
  set -- $entry; M=$1; TAG=$2
  [ -f /workspace/STOP ] && finish "STOP file"
  [ -f results/$TAG/summary.json ] && { say "skip $TAG (done)"; continue; }
  say "$TAG: downloading"
  dl $M || finish "ladder aborted: download failed for $TAG"
  say "$TAG: running"
  python run_valence.py --model $M --tokenizer $TOKDIR --template olmo-piecewise --rho 0.30 --doses=-1,-0.5,0.5,1 --n-random 4 --random-doses=-1,1 \
    --sessions skeletons.jsonl --corpus corpus --out results/$TAG > logs/run_$TAG.log 2>&1
  [ -f results/$TAG/summary.json ] || { tail -30 logs/run_$TAG.log >> $P; finish "ladder aborted: $TAG run failed"; }
  say "$TAG: $(summ results/$TAG)"
  wipe_hf
done

# ---------- 2. extra: OLMo 3.1 on the authors' OLMo-2 sessions ----------
NEW=allenai/Olmo-3.1-32B-Instruct; TAG=olmo31_on_olmo2text
if [ ! -f results/$TAG/summary.json ]; then
  [ -f /workspace/STOP ] && finish "STOP file"
  say "$TAG: downloading"
  dl $NEW || finish "download failed for $NEW"
  say "$TAG: running"
  python run_valence.py --model $NEW --template generic --rho 0.30 --doses=-1,-0.5,0.5,1 --n-random 4 --random-doses=-1,1 \
    --sessions skeletons.jsonl --corpus corpus --out results/$TAG > logs/run_$TAG.log 2>&1
  [ -f results/$TAG/summary.json ] && say "$TAG: $(summ results/$TAG)" || { tail -20 logs/run_$TAG.log >> $P; say "$TAG run failed"; }
  wipe_hf
fi
finish "LADDER DONE"
