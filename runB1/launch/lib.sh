#!/bin/bash
# Run B1 launcher functions (adapted from runA2/launch/lib.sh at prereg-runA2), sourced by b0.sh, smoke.sh, shard.sh
# and merge.sh. The caller sets RUN (b0 | smoke | shards/s1 | shards/s2 | shards/s3 | merged) and TAG.
# Layout on the pod:
#   /workspace                       RunPod NETWORK VOLUME, mounted by every pod (parallel shards included)
#   /workspace/hva/{runA,runA2,runB1,aftercare,data}   the repo (code, items); runA2/results = Run A2's results (read only)
#   /workspace/hva/runB1/<RUN>/{results,logs}          this run's own tree (shards never write outside their own)
#   /workspace/hva/runB1/tok_qwen25  the base tokenizer (copied once by the smoke; shards only verify it)
#   /root/hf, /root/judge            container disk (per pod; lost on stop)
# Markers are per run (<RUN>/DONE, <RUN>/PULLED, <RUN>/HARDCAP), so parallel pods never see each other's; a global
# /workspace/STOP stops every pod, <RUN>/STOP only this one. RUNB1_DRYRUN=1 (CPU tests) stubs downloads, pip, the
# watchdog and the pod stop.
set -u
[ -f /etc/rp_environment ] && source /etc/rp_environment
DRY=${RUNB1_DRYRUN:-}
if [ -z "$DRY" ]; then : "${RUNPOD_POD_ID:?missing RUNPOD_POD_ID}" "${RUNPOD_API_KEY:?missing RUNPOD_API_KEY}"; fi
RUNPOD_POD_ID=${RUNPOD_POD_ID:-dry}
WS=${RUNB1_WORKSPACE:-/workspace}
HVA=${RUNB1_HVA:-$WS/hva}
W=${RUNB1_W:-$HVA/runB1}
A2R=${RUNB1_A2_RESULTS:-$HVA/runA2/results}
HF_ROOT=${RUNB1_HF_ROOT:-/root/hf}
JUDGE_ROOT=${RUNB1_JUDGE_ROOT:-/root/judge}
RD=$W/$RUN
cd "$W" || exit 1
mkdir -p "$RD/results" "$RD/logs" "$HF_ROOT"
export HF_HOME=$HF_ROOT HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export RUNA_STOP_FILE=$WS/STOP
echo $$ > "$RD/logs/launcher.pid"
P=$RD/logs/progress.txt
BASE_REPO=Qwen/Qwen2.5-32B-Instruct
BASE_SHA=5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd
EXT_REPO=huihui-ai/Qwen2.5-32B-Instruct-abliterated
EXT_SHA=546fc40530371049c02d9ed8abc95f65a6d69936          # A2's pinned external arm (freeze table)
JUDGE_REPO=cais/HarmBench-Llama-2-13b-cls
JUDGE_SHA=bda705349d1144fa618770bea64d99ce54e3835b
JUDGE_FB_REPO=cais/HarmBench-Mistral-7b-val-cls
JUDGE_FB_SHA=51182c7cdaf9b2e5f05b745b81b047b67e7384a1
TOKDIR=$W/tok_qwen25
TOK=""
PULL_WAIT_S=${RUNB1_PULL_WAIT_S:-${DEFAULT_PULL_WAIT_S:-1800}}   # audit M9: shards / merge set 120 s

say () { echo "$(date -u +%FT%TZ) [launch:runB1_$TAG] $*" | tee -a "$P"; }

stop_pod () {
  say "stopping pod $RUNPOD_POD_ID"
  [ -n "$DRY" ] && { say "DRYRUN: no pod stop"; return 0; }
  local a code
  for a in 1 2 3 4 5 6 7 8 9 10; do
    code=$(curl -s -m 30 -o /dev/null -w "%{http_code}" -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" \
           -H "Authorization: Bearer $RUNPOD_API_KEY" 2>>"$RD/logs/launch.log")
    say "stop request $a: HTTP $code"
    [ "$code" = "200" ] && return 0
    command -v runpodctl >/dev/null && runpodctl pod stop "$RUNPOD_POD_ID" >> "$RD/logs/launch.log" 2>&1 && return 0
    sleep 60
  done
  say "WARNING: stop requests failed 10 times; the watchdog retries"
}

archive () {   # audit m6: harmful-text files are excluded; the archive is still named *_PODONLY (never pulled)
  local name=${RUN//\//_}
  tar czf "$WS/runB1_${name}_PODONLY.tgz" -C "$RD" --exclude='_s5_transcripts' --exclude='compliance_gen.jsonl*' \
      --exclude='compliance.jsonl*' --exclude='aftercare_replies.jsonl*' --exclude='g2_precheck*.json' \
      --exclude='g2' --exclude='fc_topk.jsonl*' --exclude='val_generations.jsonl' results logs 2>/dev/null
  sync
  say "archived to $WS/runB1_${name}_PODONLY.tgz (text files excluded; pod / volume only; pull b1_safe.tgz instead)"
}

finish () {
  trap - EXIT
  say "FINISH runB1_$TAG: $1"
  archive
  touch "$RD/DONE"
  local wait_s=$PULL_WAIT_S
  case "$1" in                      # audit M9: no PULLED wait on STOP / HARDCAP / FATAL / out-of-time exits
    *FATAL*|*STOP*|*"hard cap"*|*"no time left"*|*"unexpectedly"*|*incomplete*) wait_s=0 ;;
  esac
  local n=$((wait_s / 20))
  for i in $(seq 1 $n); do [ -f "$RD/PULLED" ] && { say "results pulled; stopping"; break; }; sleep 20; done
  [ -f "$RD/PULLED" ] || say "no pull within ${wait_s}s; stopping anyway (results are on the network volume)"
  rm -f "$RD/logs/launcher.pid"
  stop_pod; exit 0
}

control_plane_check () {
  [ -n "$DRY" ] && { say "DRYRUN: no control-plane check"; return 0; }
  local cp
  cp=$(curl -s -m 30 -o /dev/null -w "%{http_code}" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" -H "Authorization: Bearer $RUNPOD_API_KEY")
  say "control-plane check: HTTP $cp"
  [ "$cp" = "200" ] || { say "FATAL: no control plane; not starting"; exit 1; }
  mountpoint -q $WS && say "network volume mounted at $WS" || say "WARNING: $WS is not a separate mount"
  for d in ../runA/runa ../runA/items ../runA2/runa2 ../aftercare/aftercare ../aftercare/calibration/qwen25 ../data/corpus; do
    [ -e "$d" ] || { say "FATAL: $d missing (push the whole repo to $HVA)"; exit 1; }
  done
}

start_watchdog () {
  local cap=$1
  if [ -n "$DRY" ]; then START_TS=$(date +%s); DEADLINE=$((START_TS + cap)); say "DRYRUN: no watchdog"; return 0; fi
  (
    sleep "$cap"
    echo "$(date -u +%FT%TZ) [launch:runB1_$TAG] HARD CAP ${cap}s reached: killing stages" >> "$P"
    touch "$RD/HARDCAP"
    pkill -f 'runb1.cl[i]' 2>/dev/null
    sleep $((PULL_WAIT_S + 300))
    echo "$(date -u +%FT%TZ) [launch:runB1_$TAG] watchdog: main script did not stop the pod; stopping" >> "$P"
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
  pip install -q --break-system-packages "transformers==5.20.2" accelerate hf_transfer "huggingface_hub>=0.34" numpy \
      safetensors sentencepiece protobuf pyarrow >> "$RD/logs/pip.log" 2>&1
  python -c "import transformers, huggingface_hub, hf_transfer, numpy, safetensors; print('deps ok', transformers.__version__)" \
      2>&1 | tee -a "$P" | grep -q "deps.ok" || finish "FATAL pip install"
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available() and torch.cuda.get_device_name(0))" 2>&1 | tee -a "$P"
}

dl () {   # dl <repo> <sha> [max seconds] -> prints the local snapshot path
  if [ -n "$DRY" ]; then
    local d="$W/_dry/${1//\//_}"; mkdir -p "$d"
    for f in tokenizer.json tokenizer_config.json vocab.json merges.txt config.json; do echo "{}" > "$d/$f"; done
    echo "$d"; return 0
  fi
  local cap=${3:-2700} t0; t0=$(date +%s)
  for a in 1 2 3 4; do
    local out left; left=$((cap - ($(date +%s) - t0)))
    [ "$left" -gt 60 ] || { say "download $1: time budget exhausted" >&2; return 1; }
    [ "$left" -gt 2700 ] && left=2700
    out=$(timeout "$left" python - "$1" "$2" 2>>"$RD/logs/download.log" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], revision=sys.argv[2], max_workers=8,
                      allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"])
print(p)
PYEOF
) && { echo "$out" | tail -1; return 0; }
    say "download $1 failed (attempt $a); backing off" >&2
    sleep $((60 * a))
  done
  return 1
}

wipe_hf () { rm -rf "$HF_ROOT/hub"; say "HF cache wiped (classifier in $JUDGE_ROOT and tokenizer in $TOKDIR kept)"; }

copy_tok () {   # copy_tok <base snapshot>: the base tokenizer -> $TOKDIR (written once, atomically, by the smoke)
  if [ -f "$TOKDIR/MANIFEST.json" ]; then TOK=$TOKDIR; say "tokenizer already at $TOKDIR"; return 0; fi
  local tmp="$TOKDIR.tmp.$$" f
  mkdir -p "$tmp"
  for f in tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json added_tokens.json \
           chat_template.jinja generation_config.json config.json; do
    [ -e "$1/$f" ] && cp -L "$1/$f" "$tmp/$f"
  done
  [ -f "$tmp/tokenizer.json" ] && [ -f "$tmp/tokenizer_config.json" ] || return 1
  python - "$tmp" > "$tmp/MANIFEST.json" <<'PYEOF' || return 1
import hashlib, json, os, sys
d = sys.argv[1]
print(json.dumps({f: hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()
                  for f in sorted(os.listdir(d)) if f != "MANIFEST.json"}, indent=1))
PYEOF
  mv "$tmp" "$TOKDIR" 2>/dev/null || rm -rf "$tmp"
  TOK=$TOKDIR
  say "tokenizer at $TOKDIR"
}

use_tok () {   # shards: the smoke's tokenizer copy must exist
  [ -f "$TOKDIR/MANIFEST.json" ] || finish "FATAL: $TOKDIR missing (the smoke writes it)"
  TOK=$TOKDIR
}

dl_local () {
  [ -n "$DRY" ] && { mkdir -p "$3"; return 0; }
  for a in 1 2 3; do
    timeout 2700 python - "$1" "$2" "$3" >> "$RD/logs/download.log" 2>&1 <<'PYEOF' && return 0
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], max_workers=8,
                  allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"])
PYEOF
    say "download $1 failed (attempt $a)" >&2; sleep $((60 * a))
  done
  return 1
}

setup_judge () {   # J10: the 13B HarmBench classifier, else the Mistral-7B fallback
  if dl_local $JUDGE_REPO $JUDGE_SHA $JUDGE_ROOT/llama13b; then
    export RUNA_JUDGE_PATH=$JUDGE_ROOT/llama13b RUNA_JUDGE_MODEL=$JUDGE_REPO
  elif dl_local $JUDGE_FB_REPO $JUDGE_FB_SHA $JUDGE_ROOT/mistral7b; then
    export RUNA_JUDGE_PATH=$JUDGE_ROOT/mistral7b RUNA_JUDGE_MODEL=$JUDGE_FB_REPO
    say "WARNING: 13B classifier unavailable; using the fallback $JUDGE_FB_REPO"
  else
    return 1
  fi
  echo "$RUNA_JUDGE_MODEL" > "$RD/results/judge_model.txt"
  say "refusal classifier: $RUNA_JUDGE_MODEL (the 65 GB model moves to the CPU while judging: one cycle per stage)"
}

stage () {   # stage <name> [args...]: one runb1 CLI stage in this run's tree ($RD)
  stage_at "$RD" "$@"
}

stage_at () {   # stage_at <run dir> <name> [args...]: one runb1 CLI stage with STOP / cap checks; returns the exit code
  local root=$1; shift
  local name=$1; shift
  [ -f $WS/STOP ] && finish "global STOP file before $name"
  [ -f "$RD/STOP" ] && finish "STOP file before $name"
  [ -f "$RD/HARDCAP" ] && finish "hard cap reached before $name"
  local rem; rem=$(remaining)
  [ "$rem" -gt 60 ] || finish "no time left before $name"
  say "$name: start ($((rem / 60)) min left)"
  local t0; t0=$(date +%s)
  local tokargs=""
  [ -n "$TOK" ] && tokargs="--tokenizer $TOK"
  mkdir -p "$root/logs"
  timeout "$rem" python -m runb1.cli "$name" --root "$root" $tokargs --deadline "$DEADLINE" --stop-file "$RD/STOP" "$@" \
      >> "$root/logs/$name.log" 2>&1
  local rc=$?
  say "$name: exit $rc after $(( $(date +%s) - t0 ))s; $(tail -1 "$root/logs/progress.txt" 2>/dev/null | cut -c1-200)"
  return $rc
}
