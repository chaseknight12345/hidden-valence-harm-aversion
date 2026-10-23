#!/usr/bin/env bash
# Run C1 launcher library (plan §14.1 `launch/c1_*.sh`). Sourced by c1_run_stage.sh. Every function fails closed.
set -euo pipefail
C1_ROOT="${C1_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repo root
C1_WORK="${C1_WORK:-/workspace/c1}"                                         # results tree on the pod volume
C1_ITEMS_DIR="${C1_ITEMS_DIR:-/workspace/c1_items}"                         # private items, never in the repo
C1_MIN_DISK_GB="${C1_MIN_DISK_GB:-110}"
C1_PROFILE="${C1_PROFILE:-llama3_8b}"              # DC10: the C1 Llama profile (= runc1.llama_profile.C1_DEFAULT_PROFILE)
export C1_PROFILE
WILDGUARD_REVISION="cbba4823f3e8020e5a74a5e29bf85072def6f2ff"
export C1_ITEMS_DIR

c1_die() { echo "C1 FATAL: $*" >&2; exit 1; }

C1_MIN_GPU_GB="${C1_MIN_GPU_GB:-48}"             # audit B1: >= 48 GB (target RTX PRO 6000 96 GB / H100 80 GB)
c1_gpu() {           # the card must have >= 48 GB (the CLI's memory preflight then checks the planned resident set)
  command -v nvidia-smi >/dev/null || c1_die "no nvidia-smi: a GPU stage needs a CUDA card (>= ${C1_MIN_GPU_GB} GB)"
  local mib; mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -dc '0-9')
  [ $(( ${mib:-0} * 1048576 / 1000000000 )) -ge $(( C1_MIN_GPU_GB - 2 )) ] || \
    c1_die "GPU has ${mib} MiB (< ~${C1_MIN_GPU_GB} GB): use an RTX PRO 6000 (96 GB) or an H100 80 GB"
}

c1_disk() {          # >= 110 GB free on the work volume (C1-P step 1)
  mkdir -p "$C1_WORK"
  local free_gb; free_gb=$(df -BG --output=avail "$C1_WORK" | tail -1 | tr -dc '0-9')
  [ "${free_gb:-0}" -ge "$C1_MIN_DISK_GB" ] || c1_die "only ${free_gb} GB free on $C1_WORK (< ${C1_MIN_DISK_GB})"
}

c1_check_code() {    # the full CPU suite at this code sha
  python "$C1_ROOT/runC1/check_code_c1.py" --report "$C1_WORK/check_code_c1.json" || c1_die "check_code_c1 failed"
}

c1_wildguard_pin() { # FATAL unless the local WildGuard snapshot is the pinned revision
  local path="$1"
  [ "$(basename "$path")" = "$WILDGUARD_REVISION" ] || c1_die "WildGuard $path is not $WILDGUARD_REVISION"
}

c1_items() {         # the private item files from $C1_ITEMS_DIR (/workspace/c1_items): sha256 vs the manifest (fail closed)
  [ -d "$C1_ITEMS_DIR" ] || c1_die "item directory $C1_ITEMS_DIR missing (copy the private items there first)"
  python - <<PY || c1_die "item files missing or mismatched in $C1_ITEMS_DIR"
import sys; sys.path.insert(0, "$C1_ROOT/runC1")
import runc1
from runc1 import items_c1 as IT
IT.verify_items(IT.items_dir())
print("items verified")
PY
}

c1_stage_checks() {  # versions, provenance pins, the 6-conversation ids sha (every GPU stage), .dryrun_ok (harmful)
  local model_dir="$1" stage="$2"
  python - <<PY || c1_die "stage start checks failed ($stage)"
import sys; sys.path.insert(0, "$C1_ROOT/runC1")
import runc1
from runc1 import profiles as P, stages_c1 as S, provenance as PV, template_c1 as T
P.activate_c1()                               # \$C1_PROFILE (default llama3_8b, DC10)
from runa.engine import load_tokenizer
tok = T.prepare_tokenizer(load_tokenizer("$model_dir"), real=True)   # pinned template + the profile pad (id 128004)
v = PV.version_check()
assert v["pass"], v
pins = PV.require_pinned()
exp = PV.expected_ids_sha("$C1_WORK")         # official pin, else the pod pin written by C1-P step 1
if exp is None:
    assert "$stage" == "C1-P", "ids sha not yet pinned on this pod: run the pilot first"
else:
    assert T.check_ids_sha(tok, expected=exp)
if "$stage" not in ("C1-P", "dryrun", "post-freeze"):
    S.require_dryrun_ok("$C1_WORK")              # the benign dry run passed at THIS code sha
print("stage checks ok:", "$stage")
PY
}

c1_freeze_check() {  # power file = its frozen sha, non-provisional, computed from THIS screen (B6); tag (SF3 / D108)
  python - <<PY || c1_die "freeze checks failed (frozen power sha, provisional flag, screen inputs sha, tag)"
import sys; sys.path.insert(0, "$C1_ROOT/runC1")
import runc1
from runc1 import stages_c1 as S
S.require_frozen("$C1_WORK")
print("freeze checks ok")
PY
}

c1_ledger_ok() {     # no exposure breach marker (a breach stops everything until Chase re-signs)
  python - <<PY || c1_die "exposure ledger blocked (breach marker present; see DECISIONS_C1_breach_*.md)"
import sys; sys.path.insert(0, "$C1_ROOT/runC1")
import runc1
from runc1.exposure import ExposureLedger
L = ExposureLedger("$C1_WORK/exposure")
assert not L.blocked()
print("ledger ok:", L.totals())
PY
}

c1_cli() {           # the stage command itself (runc1.pod.cli); every harmful unit is reserved at forward time
  ( cd "$C1_ROOT/runC1" && exec python -m runc1.pod.cli "$@" --work "$C1_WORK" --items "$C1_ITEMS_DIR" )
}
