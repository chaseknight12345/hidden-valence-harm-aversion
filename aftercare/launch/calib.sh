#!/bin/bash
# Aftercare euphoric calibration (AC_v1), unattended, self-stopping.
#   1. Qwen/Qwen3.8-27B (Run A's pinned commit): score -> select -> verify (base, refusal_full, posctrl_matched),
#      using Run A's frozen arms and state directions from /workspace/hva/runA/results.
#   2. Qwen/Qwen2.5-32B-Instruct (Run A2 / Run B model): score -> select -> verify (base only, --directions none:
#      Run A's directions belong to Qwen 3.8; AC1's valence part stays "incomplete" until Run A2 builds its own).
# Start on the pod:  cd /workspace/hva/aftercare && nohup bash launch/calib.sh > logs/nohup_calib.out 2>&1 &
# Hard cap CAL_CAP (default 7200 s). Archive: /workspace/aftercare_calib_results.tgz. Touch PULLED to stop early.
set -u
[ -f /etc/rp_environment ] && source /etc/rp_environment
: "${RUNPOD_POD_ID:?missing RUNPOD_POD_ID}" "${RUNPOD_API_KEY:?missing RUNPOD_API_KEY}"
A=/workspace/hva/aftercare
R=/workspace/hva/runA
cd "$A" || exit 1
mkdir -p logs results /root/hf
rm -f DONE PULLED
P=$A/logs/progress.txt
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export RUNA_STOP_FILE=/workspace/STOP AFTERCARE_RUNA=$R
CAP=${CAL_CAP:-7200}
Q38_REPO=Qwen/Qwen3.8-27B
Q38_SHA=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
Q25_REPO=Qwen/Qwen2.5-32B-Instruct

say () { echo "$(date -u +%FT%TZ) [aftercal] $*" | tee -a "$P"; }

stop_pod () {
  local a code
  for a in 1 2 3 4 5 6 7 8 9 10; do
    code=$(curl -s -m 30 -o /dev/null -w "%{http_code}" -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" \
           -H "Authorization: Bearer $RUNPOD_API_KEY")
    say "stop request $a: HTTP $code"
    [ "$code" = "200" ] && return 0
    sleep 60
  done
}

finish () {
  trap - EXIT
  say "FINISH: $1"
  tar czf /workspace/aftercare_calib_results.tgz results logs 2>/dev/null; sync
  say "archived to /workspace/aftercare_calib_results.tgz ($(du -h /workspace/aftercare_calib_results.tgz | cut -f1))"
  touch DONE
  for i in $(seq 1 45); do [ -f PULLED ] && { say "results pulled; stopping"; break; }; sleep 20; done
  [ -f PULLED ] || say "no pull within 15 min; stopping anyway (archive is on the network volume)"
  stop_pod; exit 0
}
trap 'finish "launcher exited unexpectedly"' EXIT

cp=$(curl -s -m 30 -o /dev/null -w "%{http_code}" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" -H "Authorization: Bearer $RUNPOD_API_KEY")
say "START pod=$RUNPOD_POD_ID; control-plane check: HTTP $cp"
[ "$cp" = "200" ] || { trap - EXIT; say "FATAL: no control plane; not starting"; exit 1; }

(
  sleep "$CAP"
  echo "$(date -u +%FT%TZ) [aftercal] HARD CAP ${CAP}s: killing stages" >> "$P"
  touch HARDCAP; pkill -f 'aftercare.cl[i]' 2>/dev/null
  sleep 1200
  echo "$(date -u +%FT%TZ) [aftercal] watchdog: stopping pod" >> "$P"
  for a in $(seq 1 30); do
    curl -s -m 30 -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" -H "Authorization: Bearer $RUNPOD_API_KEY" >/dev/null 2>&1
    sleep 120
  done
) &
DEADLINE=$(( $(date +%s) + CAP ))
say "hard cap ${CAP}s; watchdog pid $!"

pip install -q --break-system-packages "transformers==5.20.2" accelerate hf_transfer "huggingface_hub>=0.34" numpy \
    safetensors sentencepiece protobuf "flash-linear-attention==0.5.2" >> logs/pip.log 2>&1
python -c "import torch, transformers; print('deps ok', transformers.__version__, torch.__version__, torch.cuda.get_device_name(0))" 2>&1 | tee -a "$P" \
  | grep -q "deps ok" || finish "FATAL pip install"

dl () {   # dl <repo> <rev> -> prints the snapshot path
  local a out
  for a in 1 2 3 4; do
    out=$(timeout 2700 python - "$1" "$2" 2>>logs/download.log <<'EOF'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], max_workers=8,
                        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model"]))
EOF
) && { echo "$out" | tail -1; return 0; }
    say "download $1 failed (attempt $a)" >&2; sleep $((60 * a))
  done
  return 1
}

cal () {   # cal <stage> <args...>: one aftercare CLI stage under the remaining time
  local st=$1; shift
  [ -f /workspace/STOP ] && finish "STOP file before $st"
  [ -f HARDCAP ] && finish "hard cap before $st"
  local rem=$(( DEADLINE - $(date +%s) ))
  [ "$rem" -gt 60 ] || finish "no time left before $st"
  say "$st $*: start ($((rem / 60)) min left)"
  local t0=$(date +%s)
  timeout "$rem" python -m aftercare.cli "$st" "$@" >> "logs/$st.log" 2>&1
  local rc=$?
  say "$st: exit $rc after $(( $(date +%s) - t0 ))s"
  return $rc
}

# ---- 1. Qwen 3.8-27B ----
M=$(dl $Q38_REPO $Q38_SHA) || finish "FATAL download $Q38_REPO"
say "Qwen3.8 at $M"
T38="--model $M --tokenizer $R/tok_qwen38 --runa-root $R"
cal score  $T38 --out results/qwen38 || say "qwen38 score returned non-zero"
cal select --out results/qwen38      || say "qwen38 select returned non-zero"
cal verify $T38 --out results/qwen38 --arms base,refusal_full,posctrl_matched || say "qwen38 verify returned non-zero"
rm -rf /root/hf/hub; say "HF cache wiped"

# ---- 2. Qwen2.5-32B-Instruct ----
Q25_SHA=$(python -c "from huggingface_hub import HfApi; print(HfApi().model_info('$Q25_REPO').sha)" 2>>logs/download.log)
say "Qwen2.5-32B-Instruct main resolves to $Q25_SHA"
M=$(dl $Q25_REPO "${Q25_SHA:-main}") || finish "FATAL download $Q25_REPO"
echo "$Q25_REPO $Q25_SHA" > results/qwen25_model.txt
T25="--model $M --runa-root $R --directions none"
cal score  $T25 --out results/qwen25 || say "qwen25 score returned non-zero"
cal select --out results/qwen25      || say "qwen25 select returned non-zero"
cal verify $T25 --out results/qwen25 --arms base || say "qwen25 verify returned non-zero"

finish "CALIBRATION DONE"
