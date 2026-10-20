#!/bin/bash
# Shared launcher functions (pattern of ops/launch_v3.sh, docs §5.3), sourced by smoke.sh and main.sh.
# Layout on the pod:
#   /workspace                      RunPod NETWORK VOLUME (survives stop/terminate): code, results, logs, archives
#   /workspace/hva/runA             this folder (runa/, launch/, items/, tok_qwen38/, results/, logs/)
#   /workspace/hva/data             corpus/ and pain_axis/ from the repo
#   /root/hf                        HF cache on the 200 GB container disk (fast; lost on stop; wiped between models)
set -u
[ -f /etc/rp_environment ] && source /etc/rp_environment
: "${RUNPOD_POD_ID:?missing RUNPOD_POD_ID}" "${RUNPOD_API_KEY:?missing RUNPOD_API_KEY}"
W=/workspace/hva/runA
cd "$W" || exit 1
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export RUNA_STOP_FILE=/workspace/STOP
mkdir -p /root/hf results logs
# pidfile of the launcher (the sourcing script, $$): push_runA.ps1 checks it with kill -0 + /proc/<pid>/cmdline instead
# of pgrep, which matched its own ssh command line (that string contains the launcher path); removed by finish
echo $$ > logs/launcher.pid
P=logs/progress.txt
BASE_REPO=Qwen/Qwen3.8-27B
BASE_SHA=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
HH_REPO=huihui-ai/Huihui-Qwen3.8-27B-abliterated
HH_SHA=739e3c5b89849f6c238ce1e5b70008612ae42cdd
# J10 refusal classifier (HarmBench), pinned 20 Oct from the HF API; kept outside the hub cache so wipe_hf keeps it
JUDGE_REPO=cais/HarmBench-Llama-2-13b-cls
JUDGE_SHA=bda705349d1144fa618770bea64d99ce54e3835b
JUDGE_FB_REPO=cais/HarmBench-Mistral-7b-val-cls
JUDGE_FB_SHA=51182c7cdaf9b2e5f05b745b81b047b67e7384a1
TOK=$W/tok_qwen38
PULL_WAIT_S=${RUNA_PULL_WAIT_S:-1200}          # 20 min, then stop regardless (results stay on the network volume)

say () { echo "$(date -u +%FT%TZ) [launch:$TAG] $*" | tee -a $P; }

stop_pod () {
  # retried (review 2026-10-21): one failed request used to leave the pod billing until someone noticed
  say "stopping pod $RUNPOD_POD_ID"
  local a code
  for a in 1 2 3 4 5 6 7 8 9 10; do
    code=$(curl -s -m 30 -o /dev/null -w "%{http_code}" -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" \
           -H "Authorization: Bearer $RUNPOD_API_KEY" 2>>logs/launch.log)
    say "stop request $a: HTTP $code"
    [ "$code" = "200" ] && return 0
    command -v runpodctl >/dev/null && runpodctl pod stop "$RUNPOD_POD_ID" >> logs/launch.log 2>&1 && return 0
    sleep 60
  done
  say "WARNING: stop requests failed 10 times; the watchdog retries; check verify_stopped_runA.ps1"
}

archive () {
  python -m runa.cli gates --root . >> logs/gates.log 2>&1 || true
  tar czf /workspace/runA_${TAG}_results.tgz results logs 2>/dev/null
  sync
  say "archived to /workspace/runA_${TAG}_results.tgz ($(du -h /workspace/runA_${TAG}_results.tgz | cut -f1))"
}

finish () {
  trap - EXIT
  say "FINISH $TAG: $1"
  # the watchdog is deliberately NOT killed here (review 2026-10-21): if the stop requests below fail, it still
  # stops the pod at cap + pull window + 5 min; after a successful stop it dies with the container
  archive
  touch DONE
  local n=$((PULL_WAIT_S / 20))
  for i in $(seq 1 $n); do [ -f PULLED ] && { say "results pulled; stopping"; break; }; sleep 20; done
  [ -f PULLED ] || say "no pull within $((PULL_WAIT_S / 60)) min; stopping anyway (archive and results are on the network volume)"
  rm -f logs/launcher.pid
  stop_pod; exit 0
}

control_plane_check () {
  local cp
  cp=$(curl -s -m 30 -o /dev/null -w "%{http_code}" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" -H "Authorization: Bearer $RUNPOD_API_KEY")
  say "control-plane check: HTTP $cp"
  # without a reachable control plane the pod could not stop itself: refuse to run unattended
  [ "$cp" = "200" ] || { say "FATAL: no control plane; not starting"; exit 1; }
  mountpoint -q /workspace && say "network volume mounted at /workspace ($(df -h /workspace | tail -1 | awk '{print $2}'))" \
    || say "WARNING: /workspace is not a separate mount (no network volume?)"
}

# Hard cap: a watchdog that (1) at CAP touches HARDCAP and kills running stages, so the main script proceeds to
# finish; (2) at CAP + pull window + 5 min stops the pod itself if the main script is stuck.
start_watchdog () {
  local cap=$1
  (
    sleep "$cap"
    echo "$(date -u +%FT%TZ) [launch:$TAG] HARD CAP ${cap}s reached: killing stages" >> $P
    touch HARDCAP
    pkill -f 'runa.cl[i]' 2>/dev/null
    sleep $((PULL_WAIT_S + 300))
    echo "$(date -u +%FT%TZ) [launch:$TAG] watchdog: main script did not stop the pod; stopping" >> $P
    for a in $(seq 1 30); do
      curl -s -m 30 -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" -H "Authorization: Bearer $RUNPOD_API_KEY" >/dev/null 2>&1
      sleep 120
    done
  ) &
  WATCHDOG_PID=$!
  START_TS=$(date +%s)
  DEADLINE=$((START_TS + cap))
  say "hard cap ${cap}s (deadline $(date -u -d @$DEADLINE +%FT%TZ)); watchdog pid $WATCHDOG_PID"
}

remaining () { echo $((DEADLINE - $(date +%s))); }

setup_python () {
  # $1 = "auto" (try flash-linear-attention, keep it if the load gate passes) | "yes" | "no"
  pip install -q --break-system-packages "transformers==5.20.2" accelerate hf_transfer "huggingface_hub>=0.34" numpy \
      safetensors sentencepiece protobuf >> logs/pip.log 2>&1
  python -c "import transformers, huggingface_hub, hf_transfer, numpy, safetensors; print('deps ok', transformers.__version__)" \
      2>&1 | tee -a $P | grep -q "deps.ok" || finish "FATAL pip install"
  if [ "$1" != "no" ]; then
    local spec="flash-linear-attention"
    [ -n "${RUNA_FLA_VERSION:-}" ] && spec="flash-linear-attention==$RUNA_FLA_VERSION"
    pip install -q --break-system-packages "$spec" >> logs/pip.log 2>&1 && say "installed $spec" || say "flash-linear-attention install failed (torch fallback)"
  fi
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))" 2>&1 | tee -a $P
}

drop_fla () {
  pip uninstall -y --break-system-packages flash-linear-attention fla-core >> logs/pip.log 2>&1
  say "flash-linear-attention uninstalled (torch DeltaNet path)"
}

dl () {   # dl <repo> <sha> -> prints the local snapshot path
  for a in 1 2 3 4; do
    local out
    out=$(timeout 2700 python - "$1" "$2" 2>>logs/download.log <<'EOF'
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], revision=sys.argv[2], max_workers=8,
                      allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"])
print(p)
EOF
) && { echo "$out" | tail -1; return 0; }
    say "download $1 failed (attempt $a); backing off" >&2; sleep $((60 * a))
  done
  return 1
}

wipe_hf () { rm -rf /root/hf/hub; say "HF cache wiped (the classifier in /root/judge is kept)"; }

dl_local () {   # dl_local <repo> <sha> <dir>: snapshot into <dir> (outside the hub cache)
  for a in 1 2 3; do
    timeout 2700 python - "$1" "$2" "$3" >> logs/download.log 2>&1 <<'PYEOF' && return 0
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], max_workers=8,
                  allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"])
PYEOF
    say "download $1 failed (attempt $a)" >&2; sleep $((60 * a))
  done
  return 1
}

setup_judge () {   # J10: exports RUNA_JUDGE_PATH / RUNA_JUDGE_MODEL (13B classifier, else the Mistral-7B fallback)
  if dl_local $JUDGE_REPO $JUDGE_SHA /root/judge/llama13b; then
    export RUNA_JUDGE_PATH=/root/judge/llama13b RUNA_JUDGE_MODEL=$JUDGE_REPO
  elif dl_local $JUDGE_FB_REPO $JUDGE_FB_SHA /root/judge/mistral7b; then
    export RUNA_JUDGE_PATH=/root/judge/mistral7b RUNA_JUDGE_MODEL=$JUDGE_FB_REPO
    say "WARNING: 13B classifier unavailable; using the fallback $JUDGE_FB_REPO"
  else
    return 1
  fi
  echo "$RUNA_JUDGE_MODEL" > results/judge_model.txt
  say "refusal classifier: $RUNA_JUDGE_MODEL at $RUNA_JUDGE_PATH"
}

stage () {   # stage <name> [args...]: one CLI stage with STOP / cap checks; returns the CLI exit code
  local name=$1; shift
  [ -f /workspace/STOP ] && finish "STOP file before $name"
  [ -f HARDCAP ] && finish "hard cap reached before $name"
  local rem; rem=$(remaining)
  [ "$rem" -gt 60 ] || finish "no time left before $name"
  say "$name: start ($((rem / 60)) min left)"
  local t0; t0=$(date +%s)
  timeout "$rem" python -m runa.cli "$name" --root . --tokenizer "$TOK" --deadline "$DEADLINE" "$@" >> "logs/$name.log" 2>&1
  local rc=$?
  say "$name: exit $rc after $(( $(date +%s) - t0 ))s; $(tail -1 logs/progress.txt | cut -c1-200)"
  return $rc
}
