#!/usr/bin/env bash
# Usage: c1_run_stage.sh <pilot|dryrun|screen|rescreen|main|postfreeze|x1|export|analyse> [cli options ...]
#   e.g. c1_run_stage.sh pilot  --model /workspace/llama --ots /workspace/ots --wildguard /workspace/wg/<revision>
#        c1_run_stage.sh dryrun --model ... --ots ... --wildguard ...          (writes $C1_WORK/.dryrun_ok)
#        c1_run_stage.sh screen --model ... --ots ... --wildguard ...          (needs .dryrun_ok at this code sha)
#        c1_run_stage.sh rescreen --model ... --ots ... --wildguard ...        (DC16: the h_hooked-dependent re-screen
#                                                                              on a versioned tree; .dryrun_ok too)
# Runs the fail-closed checks for the stage (disk, the CPU suite, the WildGuard pin, the private items in
# $C1_ITEMS_DIR = /workspace/c1_items verified by sha256 against the committed manifest, version / provenance pins,
# the ids sha, .dryrun_ok for every harmful stage, the frozen power sha after the freeze, no exposure breach marker),
# then execs `python -m runc1.pod.cli <stage>`: its harmful units are reserved in the exposure ledger at forward time
# against the stage's planned cap and the signed caps.
# GPU requirement (audit B1): >= 48 GB. The pod is an RTX PRO 6000 (96 GB) or an H100 80 GB. At most two big
# models are resident together ({base, WildGuard} or {OTS, WildGuard}, ~39.1 GB with the fp32 head and a 6 GiB
# margin); OTS and WildGuard load lazily; `python -m runc1.pod.cli` runs a memory preflight before any model loads.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/c1_lib.sh"
CMD="${1:-}"; shift || true
arg() {              # the value of --name in "$@"
  local name="$1"; shift
  while [ $# -gt 0 ]; do [ "$1" = "$name" ] && { echo "${2:-}"; return; }; shift; done
}
MODEL="$(arg --model "$@")"; WG="$(arg --wildguard "$@")"
case "$CMD" in
  pilot)      STAGE=C1-P ;;
  dryrun)     STAGE=dryrun ;;
  screen)     STAGE=C1-S ;;
  rescreen)   STAGE=C1-S-rescreen ;;
  main)       STAGE=C1-M ;;
  postfreeze) STAGE=post-freeze ;;
  x1)         STAGE=C1-X ;;
  export|analyse) STAGE="" ;;
  *) c1_die "unknown stage command '$CMD'" ;;
esac
c1_items                                         # every command: the private items present and sha-verified
if [ -n "$STAGE" ]; then
  c1_disk
  c1_gpu
  c1_check_code
  c1_ledger_ok
  [ -n "$WG" ] && c1_wildguard_pin "$WG"
  case "$STAGE" in
    C1-M|post-freeze|C1-X) c1_freeze_check ;;
  esac
  [ -n "$MODEL" ] || c1_die "$CMD needs --model"
  c1_stage_checks "$MODEL" "$STAGE"
fi
c1_cli "$CMD" "$@"
