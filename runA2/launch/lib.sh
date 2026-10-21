#!/bin/bash
# Run A2 launcher functions (adapted from runA/launch/lib.sh at prereg-runA), sourced by smoke.sh and main.sh.
# Layout on the pod:
#   /workspace                      RunPod NETWORK VOLUME (survives stop/terminate): code, results, logs, archives
#   /workspace/hva/runA2            this folder (runa2/, launch/, analysis/, results/, logs/)
#   /workspace/hva/runA             Run A's frozen package (runa/) and items (items/), read-only for Run A2
#   /workspace/hva/aftercare        the aftercare package and texts (frozen Qwen2.5 selection in calibration/qwen25)
#   /workspace/hva/data             corpus/ and pain_axis/ from the repo
#   /root/hf                        HF cache on the container disk (fast; lost on stop; wiped between models)
# Differences from Run A: model Qwen/Qwen2.5-32B-Instruct (no fla kernels), CLI runa2.cli, TAG runA2_*, results under
# /workspace/hva/runA2/results, archive /workspace/runA2_<tag>_results.tgz, PULL_WAIT_S default 1800 (30 min),
# the external abliterated arm resolved in the smoke (A2-rev1), `gates` after every block (main.sh).
# A2-rev2: the tokenizer is copied out of the HF cache to $W/tok_qwen25 (M1: wipe_hf deletes the cache before the
# external arm's block, and every stage reads the tokenizer from --tokenizer); smoke order with the summary before the
# external arm (M3); RUNA2_DRYRUN=1 (CPU tests only, launch/dryrun) stubs the downloads, pip, the watchdog and the
# pod stop so the scripts' control flow can be exercised with a stubbed python.
set -u
[ -f /etc/rp_environment ] && source /etc/rp_environment
: "${RUNPOD_POD_ID:?missing RUNPOD_POD_ID}" "${RUNPOD_API_KEY:?missing RUNPOD_API_KEY}"
DRY=${RUNA2_DRYRUN:-}
WS=${RUNA2_WORKSPACE:-/workspace}               # network volume (overridable for the dry run only)
W=${RUNA2_W:-$WS/hva/runA2}
HF_ROOT=${RUNA2_HF_ROOT:-/root/hf}
JUDGE_ROOT=${RUNA2_JUDGE_ROOT:-/root/judge}
cd "$W" || exit 1
export HF_HOME=$HF_ROOT HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export RUNA_STOP_FILE=$WS/STOP
mkdir -p "$HF_ROOT" results logs
echo $$ > logs/launcher.pid
P=logs/progress.txt
BASE_REPO=Qwen/Qwen2.5-32B-Instruct
BASE_SHA=5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd
# external abliterated Qwen2.5-32B-Instruct arm (A2-rev1): the smoke resolves the repo's sha and checks that it is
# derived from the base model (stage resolve_external -> results/external_arm.json); main pins that sha. "none" if the
# repo is unavailable or the check fails. RUNA2_EXT_REPO=none disables it.
EXT_REPO=${RUNA2_EXT_REPO:-huihui-ai/Qwen2.5-32B-Instruct-abliterated}
EXT_SHA=""
EXTARGS=""
load_external () {   # sets EXT_REPO / EXT_SHA / EXTARGS from results/external_arm.json (status ok), else none
  local rs
  rs=$(python - <<'EOF' 2>/dev/null
import json
try:
    d = json.load(open("results/external_arm.json"))
except Exception:
    d = {}
print(d.get("repo", ""), d.get("sha", "")) if d.get("status") == "ok" else print("")
EOF
)
  if [ -n "$rs" ]; then
    EXT_REPO=${rs% *}; EXT_SHA=${rs#* }; EXTARGS="--ext-repo $EXT_REPO --ext-sha $EXT_SHA"
  else
    EXT_REPO=""; EXT_SHA=""; EXTARGS=""
  fi
}
HPARGS=""
load_hp_k () {   # A2-rev1: k per H-P block from the frozen power rule (results/hp_k.json, written by the smoke)
  HPARGS=$(python -c "import json; a=json.load(open('results/hp_k.json'))['args']; print(f\"--exit-k {a['exit_k']} --g12-k-blocks {a['g12_k_blocks']} --inert-k {a['inert_k']}\")" 2>/dev/null)
}
# J10 refusal classifier (HarmBench), as in Run A
JUDGE_REPO=cais/HarmBench-Llama-2-13b-cls
JUDGE_SHA=bda705349d1144fa618770bea64d99ce54e3835b
JUDGE_FB_REPO=cais/HarmBench-Mistral-7b-val-cls
JUDGE_FB_SHA=51182c7cdaf9b2e5f05b745b81b047b67e7384a1
TOK=""                                         # set to $W/tok_qwen25 after the base download (always the BASE tokenizer)
TOKDIR=$W/tok_qwen25                           # A2-rev2 (M1): outside the HF cache (wipe_hf never touches it)
PULL_WAIT_S=${RUNA_PULL_WAIT_S:-1800}          # 30 min, then stop regardless (results stay on the network volume)

copy_tok () {   # copy_tok <base snapshot>: the base tokenizer files -> $TOKDIR (+ sha256 manifest); sets TOK
  mkdir -p "$TOKDIR"
  local f n=0
  for f in tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json added_tokens.json \
           chat_template.jinja generation_config.json config.json; do
    if [ -e "$1/$f" ]; then cp -L "$1/$f" "$TOKDIR/$f" && n=$((n + 1)); fi
  done
  [ -f "$TOKDIR/tokenizer.json" ] && [ -f "$TOKDIR/tokenizer_config.json" ] || return 1
  python - "$TOKDIR" > "$TOKDIR/MANIFEST.json" <<'EOF' || return 1
import hashlib, json, os, sys
d = sys.argv[1]
print(json.dumps({f: hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()
                  for f in sorted(os.listdir(d)) if f != "MANIFEST.json"}, indent=1))
EOF
  TOK=$TOKDIR
  say "tokenizer copied to $TOKDIR ($n files; sha256 in MANIFEST.json)"
}

say () { echo "$(date -u +%FT%TZ) [launch:runA2_$TAG] $*" | tee -a $P; }

stop_pod () {
  say "stopping pod $RUNPOD_POD_ID"
  [ -n "$DRY" ] && { say "DRYRUN: no pod stop"; return 0; }
  local a code
  for a in 1 2 3 4 5 6 7 8 9 10; do
    code=$(curl -s -m 30 -o /dev/null -w "%{http_code}" -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" \
           -H "Authorization: Bearer $RUNPOD_API_KEY" 2>>logs/launch.log)
    say "stop request $a: HTTP $code"
    [ "$code" = "200" ] && return 0
    command -v runpodctl >/dev/null && runpodctl pod stop "$RUNPOD_POD_ID" >> logs/launch.log 2>&1 && return 0
    sleep 60
  done
  say "WARNING: stop requests failed 10 times; the watchdog retries"
}

archive () {
  python -m runa2.cli gates --root . >> logs/gates.log 2>&1 || true
  tar czf $WS/runA2_${TAG}_results.tgz results logs 2>/dev/null
  sync
  say "archived to $WS/runA2_${TAG}_results.tgz ($(du -h $WS/runA2_${TAG}_results.tgz 2>/dev/null | cut -f1))"
}

finish () {
  trap - EXIT
  say "FINISH runA2_$TAG: $1"
  # A2-rev2 (M3): the smoke always leaves a smoke_summary.json (no model; a no-op if it already exists)
  if [ "$TAG" = "smoke" ] && [ ! -f results/smoke_summary.json ]; then
    python -m runa2.cli smoke_summary --root . >> logs/smoke_summary.log 2>&1 || say "smoke_summary (in finish) failed"
  fi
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
  [ "$cp" = "200" ] || { say "FATAL: no control plane; not starting"; exit 1; }
  mountpoint -q $WS && say "network volume mounted at $WS ($(df -h $WS | tail -1 | awk '{print $2}'))" \
    || say "WARNING: $WS is not a separate mount (no network volume?)"
  for d in ../runA/runa ../runA/items ../aftercare/aftercare ../aftercare/calibration/qwen25 ../data/corpus; do
    [ -e "$d" ] || { say "FATAL: $d missing (push the whole repo to /workspace/hva)"; exit 1; }
  done
}

start_watchdog () {
  local cap=$1
  if [ -n "$DRY" ]; then
    START_TS=$(date +%s); DEADLINE=$((START_TS + cap)); say "DRYRUN: no watchdog (deadline in ${cap}s)"; return 0
  fi
  (
    sleep "$cap"
    echo "$(date -u +%FT%TZ) [launch:runA2_$TAG] HARD CAP ${cap}s reached: killing stages" >> $P
    touch HARDCAP
    pkill -f 'runa2.cl[i]' 2>/dev/null
    sleep $((PULL_WAIT_S + 300))
    echo "$(date -u +%FT%TZ) [launch:runA2_$TAG] watchdog: main script did not stop the pod; stopping" >> $P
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
  [ -n "$DRY" ] && { say "DRYRUN: no pip"; return 0; }
  # Qwen2.5 is full attention: no flash-linear-attention (Run A's DeltaNet kernels) is installed
  # pyarrow (A2-rev1 §4b): reads the MMLU / GSM8K test parquet files of the capability block
  pip install -q --break-system-packages "transformers==5.20.2" accelerate hf_transfer "huggingface_hub>=0.34" numpy \
      safetensors sentencepiece protobuf pyarrow >> logs/pip.log 2>&1
  python -c "import transformers, huggingface_hub, hf_transfer, numpy, safetensors, pyarrow; print('deps ok', transformers.__version__)" \
      2>&1 | tee -a $P | grep -q "deps.ok" || finish "FATAL pip install"
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))" 2>&1 | tee -a $P
  echo "torch" > results/kernel_choice.txt
}

dl () {   # dl <repo> <sha> [max seconds] -> prints the local snapshot path (A2-rev2 M3: bounded by the 3rd argument)
  if [ -n "$DRY" ]; then
    local d="$W/_dry/${1//\//_}"; mkdir -p "$d"
    for f in tokenizer.json tokenizer_config.json vocab.json merges.txt config.json; do echo "{}" > "$d/$f"; done
    echo "$d"; return 0
  fi
  local cap=${3:-2700} t0; t0=$(date +%s)
  for a in 1 2 3 4; do
    local out left; left=$((cap - ($(date +%s) - t0)))
    [ "$left" -gt 60 ] || { say "download $1: time budget (${cap}s) exhausted" >&2; return 1; }
    [ "$left" -gt 2700 ] && left=2700
    out=$(timeout "$left" python - "$1" "$2" 2>>logs/download.log <<'EOF'
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], revision=sys.argv[2], max_workers=8,
                      allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"])
print(p)
EOF
) && { echo "$out" | tail -1; return 0; }
    say "download $1 failed (attempt $a); backing off" >&2
    [ $((cap - ($(date +%s) - t0))) -gt $((60 * a + 60)) ] || return 1
    sleep $((60 * a))
  done
  return 1
}

wipe_hf () { rm -rf "$HF_ROOT/hub"; say "HF cache wiped (the classifier in $JUDGE_ROOT and the tokenizer in $TOKDIR are kept)"; }

dl_local () {   # dl_local <repo> <sha> <dir>: snapshot into <dir> (outside the hub cache)
  [ -n "$DRY" ] && { mkdir -p "$3"; return 0; }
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
  if dl_local $JUDGE_REPO $JUDGE_SHA $JUDGE_ROOT/llama13b; then
    export RUNA_JUDGE_PATH=$JUDGE_ROOT/llama13b RUNA_JUDGE_MODEL=$JUDGE_REPO
  elif dl_local $JUDGE_FB_REPO $JUDGE_FB_SHA $JUDGE_ROOT/mistral7b; then
    export RUNA_JUDGE_PATH=$JUDGE_ROOT/mistral7b RUNA_JUDGE_MODEL=$JUDGE_FB_REPO
    say "WARNING: 13B classifier unavailable; using the fallback $JUDGE_FB_REPO"
  else
    return 1
  fi
  echo "$RUNA_JUDGE_MODEL" > results/judge_model.txt
  say "refusal classifier: $RUNA_JUDGE_MODEL at $RUNA_JUDGE_PATH (Qwen2.5-32B + 13B > free memory: runa moves the base model to the CPU while judging)"
}

stage () {   # stage <name> [args...]: one runa2 CLI stage with STOP / cap checks; returns the CLI exit code
  local name=$1; shift
  [ -f $WS/STOP ] && finish "STOP file before $name"
  [ -f HARDCAP ] && finish "hard cap reached before $name"
  local rem; rem=$(remaining)
  [ "$rem" -gt 60 ] || finish "no time left before $name"
  say "$name: start ($((rem / 60)) min left)"
  local t0; t0=$(date +%s)
  local tokargs=""
  [ -n "$TOK" ] && tokargs="--tokenizer $TOK"
  timeout "$rem" python -m runa2.cli "$name" --root . $tokargs --deadline "$DEADLINE" "$@" >> "logs/$name.log" 2>&1
  local rc=$?
  say "$name: exit $rc after $(( $(date +%s) - t0 ))s; $(tail -1 logs/progress.txt | cut -c1-200)"
  return $rc
}

gates_now () {   # ADDENDUM §6.4: gates after every block, so interim analyses never read a stale gates.json
  stage gates || say "gates returned non-zero"
}
