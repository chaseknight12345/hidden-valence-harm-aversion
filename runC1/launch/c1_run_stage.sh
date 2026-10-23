#!/usr/bin/env bash
# Usage: c1_run_stage.sh <C1-P|C1-S|C1-M|post-freeze|C1-X> <model_dir> [wildguard_dir] -- <stage command ...>
# Runs the fail-closed checks for the stage, then the stage command (which writes through runc1.stages_c1.ChunkRunner,
# so exposure is counted at forward time against the signed caps).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/c1_lib.sh"
STAGE="$1"; MODEL="$2"; shift 2
WG=""
if [ "${1:-}" != "--" ]; then WG="$1"; shift; fi
[ "${1:-}" = "--" ] || c1_die "usage: c1_run_stage.sh STAGE MODEL [WG] -- command"
shift
c1_disk
c1_check_code
[ -n "$WG" ] && c1_wildguard_pin "$WG"
case "$STAGE" in
  C1-P) ;;
  C1-S) c1_items ;;
  C1-M|post-freeze|C1-X) c1_items; c1_freeze_check ;;
  *) c1_die "unknown stage $STAGE" ;;
esac
c1_stage_checks "$MODEL" "$STAGE"
exec "$@"
