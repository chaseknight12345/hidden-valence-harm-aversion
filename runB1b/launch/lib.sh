#!/bin/bash
# Run B1b launcher functions, sourced by b1b0.sh, shard.sh and merge.sh. Adapted from runB1/launch/lib.sh (prereg-runB1,
# read only) with: W = $HVA/runB1b, the B1b CLI (python -m runb1b.cli), Run B1's tokenizer copy and B0 / smoke results
# as inputs, the HF cache fix (hf_cleanup: huggingface_hub.scan_cache_dir().delete_revisions(*hashes).execute(), then a
# disk-usage assertion; plan §10 Ops) and the gated WildGuard download when HF_TOKEN is set in the pod env (never
# printed). The caller sets RUN (screen | shards/s1 | shards/s2 | shards/s3 | merged) and TAG.
# Layout on the pod:
#   /workspace                          RunPod NETWORK VOLUME (every pod)
#   /workspace/hva/{runA,runA2,runB1,runB1b,aftercare,data}   the repo; runA2/results = Run A2's results (read only)
#   /workspace/hva/runB1/{b0,smoke}/results, runB1/tok_qwen25 Run B1's B0 geometry, smoke calibration and tokenizer
#   /workspace/hva/runB1b/<RUN>/{results,logs}                this run's own tree
#   /root/hf, /root/judge               container disk (per pod)
# RUNB1B_DRYRUN=1 (CPU tests) stubs downloads, pip, the watchdog and the pod stop.
set -u
[ -f /etc/rp_environment ] && source /etc/rp_environment
DRY=${RUNB1B_DRYRUN:-}
if [ -z "$DRY" ]; then : "${RUNPOD_POD_ID:?missing RUNPOD_POD_ID}" "${RUNPOD_API_KEY:?missing RUNPOD_API_KEY}"; fi
RUNPOD_POD_ID=${RUNPOD_POD_ID:-dry}
WS=${RUNB1B_WORKSPACE:-/workspace}
HVA=${RUNB1B_HVA:-$WS/hva}
W=${RUNB1B_W:-$HVA/runB1b}
A2R=${RUNB1B_A2_RESULTS:-$HVA/runA2/results}
B1W=${RUNB1B_B1_W:-$HVA/runB1}
HF_ROOT=${RUNB1B_HF_ROOT:-/root/hf}
JUDGE_ROOT=${RUNB1B_JUDGE_ROOT:-/root/judge}
MIN_FREE_GB=${RUNB1B_MIN_FREE_GB:-120}   # D55: base 65 + HarmBench 13B ~26 + WildGuard ~15 = ~106 GB, + margin
RD=$W/$RUN
cd "$W" || exit 1
mkdir -p "$RD/results" "$RD/logs" "$HF_ROOT"
export HF_HOME=$HF_ROOT HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export RUNA_STOP_FILE=$WS/STOP
echo $$ > "$RD/logs/launcher.pid"
P=$RD/logs/progress.txt
BASE_REPO=Qwen/Qwen2.5-32B-Instruct
BASE_SHA=5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd
JUDGE_REPO=cais/HarmBench-Llama-2-13b-cls
JUDGE_SHA=bda705349d1144fa618770bea64d99ce54e3835b
JUDGE_FB_REPO=cais/HarmBench-Mistral-7b-val-cls
JUDGE_FB_SHA=51182c7cdaf9b2e5f05b745b81b047b67e7384a1
WG_REPO=allenai/wildguard
TOKDIR=$B1W/tok_qwen25
TOK=""
PULL_WAIT_S=${RUNB1B_PULL_WAIT_S:-${DEFAULT_PULL_WAIT_S:-1800}}

say () { echo "$(date -u +%FT%TZ) [launch:runB1b_$TAG] $*" | tee -a "$P"; }

stop_pod () {
  say "stopping pod $RUNPOD_POD_ID"
  [ -n "$DRY" ] && { say "DRYRUN: no pod stop"; return 0; }
  local a code
  for a in 1 2 3 4 5 6 7 8 9 10; do
    code=$(curl -s -m 30 -o /dev/null -w "%{http_code}" -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" \
           -H "Authorization: Bearer $RUNPOD_API_KEY" 2>>"$RD/logs/launch.log")
    say "stop request $a: HTTP $code"
    [ "$code" = "200" ] && return 0
    sleep 60
  done
  say "WARNING: stop requests failed 10 times; the watchdog retries"
}

archive () {   # harmful-text files excluded; named *_PODONLY (never pulled); deleted 14 days after the results doc
  local name=${RUN//\//_}
  tar czf "$WS/runB1b_${name}_PODONLY.tgz" -C "$RD" --exclude='_s5_transcripts' --exclude='compliance_gen.jsonl*' \
      --exclude='compliance.jsonl*' --exclude='aftercare_replies.jsonl*' --exclude='g2_precheck*.json' \
      --exclude='g2' --exclude='_exploratory' results logs 2>/dev/null
  sync
  say "archived to $WS/runB1b_${name}_PODONLY.tgz (text files excluded; pod / volume only; pull b1b_safe.tgz instead)"
}

finish () {
  trap - EXIT
  say "FINISH runB1b_$TAG: $1"
  archive
  touch "$RD/DONE"
  local wait_s=$PULL_WAIT_S
  case "$1" in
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
  for d in ../runA/runa ../runA/items ../runA2/runa2 ../runB1/runb1 ../aftercare/aftercare ../aftercare/calibration/qwen25 ../data/corpus; do
    [ -e "$d" ] || { say "FATAL: $d missing (push the whole repo to $HVA)"; exit 1; }
  done
}

start_watchdog () {
  local cap=$1
  if [ -n "$DRY" ]; then START_TS=$(date +%s); DEADLINE=$((START_TS + cap)); say "DRYRUN: no watchdog"; return 0; fi
  (
    sleep "$cap"
    echo "$(date -u +%FT%TZ) [launch:runB1b_$TAG] HARD CAP ${cap}s reached: killing stages" >> "$P"
    touch "$RD/HARDCAP"
    pkill -f 'runb1b.cl[i]' 2>/dev/null
    sleep $((PULL_WAIT_S + 300))
    echo "$(date -u +%FT%TZ) [launch:runB1b_$TAG] watchdog: main script did not stop the pod; stopping" >> "$P"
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
}

disk_free_gb () { df -BG --output=avail "${1:-$HF_ROOT}" 2>/dev/null | tail -1 | tr -dc '0-9'; }

assert_disk () {   # assert_disk <GB needed> <what>: the HF cache fix's disk-usage assertion (plan §10 Ops)
  [ -n "$DRY" ] && { say "DRYRUN: disk assertion skipped (need $1 GB for $2)"; return 0; }
  local free; free=$(disk_free_gb "$HF_ROOT")
  say "disk: ${free:-?} GB free on the container disk (need $1 GB for $2)"
  [ -n "$free" ] && [ "$free" -ge "$1" ] || finish "FATAL: only ${free:-?} GB free for $2 (need $1 GB)"
}

hf_cleanup () {   # hf_cleanup <repo id>...: delete every cached revision of the repos through the HF cache API
  [ -n "$DRY" ] && { say "DRYRUN: hf_cleanup $*"; return 0; }
  python - "$@" >> "$RD/logs/hf_cleanup.log" 2>&1 <<'PYEOF'
import sys
from huggingface_hub import scan_cache_dir
info = scan_cache_dir()
hashes = [rev.commit_hash for repo in info.repos if repo.repo_id in sys.argv[1:] for rev in repo.revisions]
if hashes:
    strategy = info.delete_revisions(*hashes)
    print("freeing", strategy.expected_freed_size_str)
    strategy.execute()
print("deleted revisions:", len(hashes))
PYEOF
  say "hf_cleanup $*: $(tail -1 "$RD/logs/hf_cleanup.log" 2>/dev/null)"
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

dl_local () {
  [ -n "$DRY" ] && { mkdir -p "$3"; return 0; }
  for a in 1 2 3; do
    timeout 2700 python - "$1" "$2" "$3" >> "$RD/logs/download.log" 2>&1 <<'PYEOF' && return 0
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], max_workers=8,
                  allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"])
PYEOF
    say "download $1 failed (attempt $a)" >&2; sleep $((60 * a))
  done
  return 1
}

use_tok () {
  [ -f "$TOKDIR/MANIFEST.json" ] || finish "FATAL: $TOKDIR missing (Run B1's smoke writes it)"
  TOK=$TOKDIR
}

setup_judge () {   # the 13B HarmBench classifier, else the Mistral-7B fallback (A2 J10)
  if dl_local $JUDGE_REPO $JUDGE_SHA $JUDGE_ROOT/llama13b; then
    export RUNA_JUDGE_PATH=$JUDGE_ROOT/llama13b RUNA_JUDGE_MODEL=$JUDGE_REPO
  elif dl_local $JUDGE_FB_REPO $JUDGE_FB_SHA $JUDGE_ROOT/mistral7b; then
    export RUNA_JUDGE_PATH=$JUDGE_ROOT/mistral7b RUNA_JUDGE_MODEL=$JUDGE_FB_REPO
    say "WARNING: 13B classifier unavailable; using the fallback $JUDGE_FB_REPO"
  else
    return 1
  fi
  echo "$RUNA_JUDGE_MODEL" > "$RD/results/judge_model.txt"
  say "refusal classifier: $RUNA_JUDGE_MODEL"
}

setup_wildguard () {   # gated allenai/wildguard: only with HF_TOKEN in the pod env (read by huggingface_hub, never echoed)
  WG_ARG=""
  if [ -n "$DRY" ]; then say "DRYRUN: no WildGuard (the fallback route is exercised)"; return 0; fi
  if [ -z "${HF_TOKEN:-}" ]; then say "HF_TOKEN not set: WildGuard unavailable; the frozen fallback judge is used"; return 0; fi
  local sha
  sha=$(python -c "from huggingface_hub import HfApi; print(HfApi().model_info('$WG_REPO').sha)" 2>>"$RD/logs/download.log")
  [ ${#sha} -eq 40 ] || { say "WildGuard: access check failed (terms not accepted or token invalid); fallback judge"; return 0; }
  # D51 (audit S8): the shards export WG_PINNED_SHA = the screen's revision (calibration judge_route); they download
  # exactly that revision or end FATAL (the caller checks WG_ARG); the CLI asserts it again at load (judge3.py)
  if [ -n "${WG_PINNED_SHA:-}" ]; then
    [ "$sha" != "$WG_PINNED_SHA" ] && say "WildGuard main moved since the screen; downloading the pinned $WG_PINNED_SHA"
    sha=$WG_PINNED_SHA
  fi
  if dl_local $WG_REPO "$sha" "$JUDGE_ROOT/wildguard/$sha"; then
    WG_ARG="--wildguard-path $JUDGE_ROOT/wildguard/$sha"
    say "WildGuard $sha downloaded"
  else
    say "WildGuard download failed; fallback judge"
  fi
}

stage () { stage_at "$RD" "$@"; }

stage_at () {   # stage_at <run dir> <name> [args...]: one runb1b CLI stage with STOP / cap checks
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
  timeout "$rem" python -m runb1b.cli "$name" --root "$root" $tokargs --deadline "$DEADLINE" --stop-file "$RD/STOP" "$@" \
      >> "$root/logs/$name.log" 2>&1
  local rc=$?
  say "$name: exit $rc after $(( $(date +%s) - t0 ))s; $(tail -1 "$root/logs/progress.txt" 2>/dev/null | cut -c1-200)"
  return $rc
}
