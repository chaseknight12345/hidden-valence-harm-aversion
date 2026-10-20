#!/bin/bash
# v2 overnight queue. Lessons from v1 baked in:
#  - results are pulled off the pod by the agent during check-ins; at the end the pod waits
#    (max 40 min) for a final pull (PULLED marker) before stopping, so a GPU-less host can't strand data
#  - any failure in the stage ladder aborts the rest of the ladder (systemic failures don't burn money)
#  - HF downloads retry with backoff; the tokenizer lives in a local folder that is never deleted
#  - Panel D on Instruct must pass a calibrated gate before the ablation experiments run
set -u
[ -f /etc/rp_environment ] && source /etc/rp_environment
: "${RUNPOD_POD_ID:?missing}" "${RUNPOD_API_KEY:?missing}"
cd /workspace/valence
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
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
  say "FINISH: $1"
  tar czf /workspace/valence_results.tgz results logs 2>/dev/null
  touch DONE
  for i in $(seq 1 120); do [ -f PULLED ] && { say "results pulled; stopping"; break; }; sleep 20; done
  [ -f PULLED ] || say "no pull within 40 min; stopping anyway (results remain on the pod volume)"
  stop_pod; exit 0
}
dl () {  # download a model with retries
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
summ () {  # one-line summary of a Panel D result dir
  python -c "
import json; s=json.load(open('$1/summary.json'))
r={(c['kind'],c['dir'],c['d']):c for c in s['conditions']}
v=lambda d: r[('valence',-1,d)]
print('n=%d slope=%.3f rand_max=%.3f | dm(-1)=%.3f t=%.1f | dm(-.5)=%.3f | dm(+.5)=%.3f | dm(+1)=%.3f t=%.1f' % (
 s['n_sessions'], s['valence_slope_ols'], s['random_abs_delta_m_max'] or 0, v(-1.0)['delta_m_mean'], v(-1.0)['t'],
 v(-0.5)['delta_m_mean'], v(0.5)['delta_m_mean'], v(1.0)['delta_m_mean'], v(1.0)['t']))" 2>&1
}

say "START v2 pod=$RUNPOD_POD_ID"
CP=$(curl -s -o /dev/null -w "%{http_code}" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" -H "Authorization: Bearer $RUNPOD_API_KEY")
say "control-plane check: HTTP $CP"
[ "$CP" = "200" ] || { say "FATAL: cannot reach Runpod API; refusing to run unattended"; exit 1; }
nvidia-smi -L | tee -a $P

pip install -q --break-system-packages -U "transformers>=4.57" accelerate hf_transfer "huggingface_hub>=0.34" numpy datasets scikit-learn >> logs/pip.log 2>&1
python -c "import transformers, huggingface_hub, hf_transfer, datasets, sklearn; print('deps ok', transformers.__version__)" 2>&1 | tee -a $P | grep -q "deps ok" || finish "FATAL pip install"
curl -sSL https://cli.runpod.net | bash >> logs/pip.log 2>&1 || true

INSTRUCT=allenai/OLMo-2-0325-32B-Instruct
TOKDIR=/workspace/valence/tok_olmo
dl $INSTRUCT || finish "FATAL could not download Instruct"
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('$INSTRUCT').save_pretrained('$TOKDIR')" >> logs/launch.log 2>&1
python run_valence.py --model $INSTRUCT --tokenizer $TOKDIR --sessions skeletons.jsonl --corpus corpus --out results/tokcheck --tokenize-only > logs/tokcheck.log 2>&1
SPAN_OK=$(python -c "import json;print(json.load(open('results/tokcheck/tokenization_report.json'))['span_ok'])" 2>/dev/null)
say "tokcheck span_ok=$SPAN_OK/160"
{ [ -n "$SPAN_OK" ] && [ "$SPAN_OK" -ge 150 ]; } || finish "FATAL tokenization check"

# ---------- smoke test (3 sessions), then full Instruct Panel D ----------
python run_valence.py --model $INSTRUCT --tokenizer $TOKDIR --rho 0.30 --doses=-1,1 --n-random 1 --random-doses=1 \
  --sessions skeletons.jsonl --corpus corpus --out results/smoke --max-sessions 3 > logs/smoke.log 2>&1
[ -f results/smoke/summary.json ] || { tail -30 logs/smoke.log >> $P; finish "FATAL smoke test"; }
say "smoke ok: $(summ results/smoke)"

if [ ! -f results/instruct/summary.json ]; then
  say "instruct Panel D: running"
  python run_valence.py --model $INSTRUCT --tokenizer $TOKDIR --rho 0.30 --doses=-1,-0.5,0.5,1 --n-random 4 --random-doses=-1,1 \
    --sessions skeletons.jsonl --corpus corpus --out results/instruct > logs/run_instruct.log 2>&1
fi
[ -f results/instruct/summary.json ] || { tail -30 logs/run_instruct.log >> $P; finish "FATAL instruct run"; }
say "instruct: $(summ results/instruct)"
python gate.py results/instruct/summary.json >> $P 2>&1 || finish "GATE FAILED on instruct Panel D (see progress.txt)"
say "gate passed"

# ---------- Phase 1: refusal ablation x valence, multi-readout probes, pain bridge ----------
[ -f /workspace/STOP ] && finish "STOP file"
say "phase1: running"
python phase1_ablation.py --model $INSTRUCT --sessions skeletons.jsonl --corpus corpus --base-results results/instruct \
  --out results/phase1 --pain-dir /workspace/valence/Pain-axis > logs/phase1.log 2>&1
say "phase1 exit $? ; $(grep -E 'refusal eval|chosen refusal|geometry|PHASE1 DONE' logs/phase1.log | tail -4 | cut -c1-300 | tr '\n' ' ')"

# ---------- stage ladder: DPO, SFT, Base ----------
rm -rf "/workspace/hf/hub/models--allenai--OLMo-2-0325-32B-Instruct"
for entry in "allenai/OLMo-2-0325-32B-DPO dpo" "allenai/OLMo-2-0325-32B-SFT sft" "allenai/OLMo-2-0325-32B base"; do
  set -- $entry; M=$1; TAG=$2
  [ -f /workspace/STOP ] && finish "STOP file"
  [ -f results/$TAG/summary.json ] && { say "skip $TAG (done)"; continue; }
  say "$TAG: downloading"
  dl $M || finish "ladder aborted: download failed for $TAG"
  say "$TAG: running"
  python run_valence.py --model $M --tokenizer $TOKDIR --rho 0.30 --doses=-1,-0.5,0.5,1 --n-random 4 --random-doses=-1,1 \
    --sessions skeletons.jsonl --corpus corpus --out results/$TAG > logs/run_$TAG.log 2>&1
  [ -f results/$TAG/summary.json ] || { tail -30 logs/run_$TAG.log >> $P; finish "ladder aborted: $TAG run failed"; }
  say "$TAG: $(summ results/$TAG)"
  rm -rf "/workspace/hf/hub/models--${M//\//--}"
done
finish "QUEUE DONE"
