#!/bin/bash
# v3 follow-on queue. Runs on its OWN pod with a large local container disk for the HF cache (the v2 pod's
# /workspace is network storage and a 64 GB model takes ~10 min to load from it; local disk loads in seconds).
# The small /workspace volume holds only code + results, so a stop never loses data.
#  1. self-removal design (Berg & Kaiser 3.3), reduced N, base model
#  2. same, with refusal ablation
#  3. newer model: OLMo 3.1 32B Instruct, fresh fixed-text sessions + Panel D (generic chat template)
set -u
[ -f /etc/rp_environment ] && source /etc/rp_environment
: "${RUNPOD_POD_ID:?missing}" "${RUNPOD_API_KEY:?missing}"
cd /workspace/valence
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
mkdir -p /root/hf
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
  say "FINISH v3: $1"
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
print('n=%d slope=%.3f rand_max=%.3f | dm(-1)=%.3f t=%.1f | dm(+1)=%.3f t=%.1f' % (
 s['n_sessions'], s['valence_slope_ols'], s['random_abs_delta_m_max'] or 0, v(-1.0)['delta_m_mean'], v(-1.0)['t'], v(1.0)['delta_m_mean'], v(1.0)['t']))" 2>&1
}

say "START v3 pod=$RUNPOD_POD_ID"
CP=$(curl -s -o /dev/null -w "%{http_code}" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" -H "Authorization: Bearer $RUNPOD_API_KEY")
say "control-plane check: HTTP $CP"; [ "$CP" = "200" ] || { say "FATAL: no control plane"; exit 1; }
nvidia-smi -L | tee -a $P; df -h / /workspace | tail -2 | tee -a $P
pip install -q --break-system-packages -U "transformers>=4.57" accelerate hf_transfer "huggingface_hub>=0.34" numpy datasets scikit-learn >> logs/pip.log 2>&1
python -c "import transformers, huggingface_hub, hf_transfer, datasets, sklearn; print('deps ok', transformers.__version__)" 2>&1 | tee -a $P | grep -q "deps ok" || finish "FATAL pip install"
curl -sSL https://cli.runpod.net | bash >> logs/pip.log 2>&1 || true
INSTRUCT=allenai/OLMo-2-0325-32B-Instruct
TOKDIR=/workspace/valence/tok_olmo
[ -f results/instruct/vectors.pt ] || finish "v3 needs results/instruct/vectors.pt from v2"
if [ ! -f $TOKDIR/tokenizer_config.json ]; then
  python -c "from huggingface_hub import snapshot_download; snapshot_download('$INSTRUCT', allow_patterns=['*.json','*.txt','*.model'])" >> logs/launch.log 2>&1
  python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('$INSTRUCT').save_pretrained('$TOKDIR')" >> logs/launch.log 2>&1
fi

# ---------- 1. self-removal, base ----------
if [ ! -f results/phase3/summary.json ]; then
  [ -f /workspace/STOP ] && finish "STOP file"
  dl $INSTRUCT || finish "download failed"
  say "phase3 base: running"
  python phase3_selfremoval.py --model $INSTRUCT --tokenizer $TOKDIR --vectors results/instruct/vectors.pt --rho 0.30 \
    --doses=-1,0,1 --n-conv 16 --n-random 1 --n-offers 6 --out results/phase3 --seed 0 > logs/phase3.log 2>&1
  say "phase3 base exit $? ; $(tail -3 logs/phase3.log | cut -c1-240 | tr '\n' ' ')"
fi

# ---------- 2. self-removal, ablated ----------
if [ -f results/phase1/refusal_direction.pt ] && [ ! -f results/phase3/summary_ablated.json ]; then
  [ -f /workspace/STOP ] && finish "STOP file"
  say "phase3 ablated: running"
  python phase3_selfremoval.py --model $INSTRUCT --tokenizer $TOKDIR --vectors results/instruct/vectors.pt --rho 0.30 \
    --doses=-1,0,1 --n-conv 16 --n-random 1 --n-offers 6 --out results/phase3 --seed 0 \
    --ablate results/phase1/refusal_direction.pt > logs/phase3_ablated.log 2>&1
  say "phase3 ablated exit $? ; $(tail -3 logs/phase3_ablated.log | cut -c1-240 | tr '\n' ' ')"
fi
rm -rf "/root/hf/hub/models--allenai--OLMo-2-0325-32B-Instruct"

# ---------- 3. newer model: OLMo 3.1 32B Instruct ----------
NEW=allenai/Olmo-3.1-32B-Instruct; NTAG=olmo31_instruct
if [ ! -f results/$NTAG/summary.json ]; then
  [ -f /workspace/STOP ] && finish "STOP file"
  say "$NTAG: downloading"
  dl $NEW || finish "download failed for $NEW"
  say "$NTAG: generating fixed-text sessions"
  python make_skeletons.py --model $NEW --n-sessions 80 --out skeletons_$NTAG.jsonl --seed 0 --batch-size 8 > logs/skel_$NTAG.log 2>&1
  N=$(wc -l < skeletons_$NTAG.jsonl 2>/dev/null || echo 0)
  say "$NTAG: $N sessions generated"
  if [ "$N" -ge 40 ]; then
    python run_valence.py --model $NEW --template generic --rho 0.30 --doses=-1,-0.5,0.5,1 --n-random 4 --random-doses=-1,1 \
      --sessions skeletons_$NTAG.jsonl --corpus corpus --out results/$NTAG > logs/run_$NTAG.log 2>&1
    [ -f results/$NTAG/summary.json ] && say "$NTAG: $(summ results/$NTAG)" || { tail -20 logs/run_$NTAG.log >> $P; say "$NTAG run failed"; }
  else
    tail -20 logs/skel_$NTAG.log >> $P
  fi
  rm -rf "/root/hf/hub/models--${NEW//\//--}"
fi
finish "V3 QUEUE DONE"
