#!/usr/bin/env bash
# Run C1 launcher library (plan §14.1 `launch/c1_*.sh`). Sourced by c1_run_stage.sh. Every function fails closed.
set -euo pipefail
C1_ROOT="${C1_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repo root
C1_WORK="${C1_WORK:-/workspace/c1}"                                         # results tree on the pod volume
C1_ITEMS_DIR="${C1_ITEMS_DIR:-/workspace/c1_items}"                         # private items, never in the repo
C1_MIN_DISK_GB="${C1_MIN_DISK_GB:-110}"
WILDGUARD_REVISION="cbba4823f3e8020e5a74a5e29bf85072def6f2ff"
export C1_ITEMS_DIR

c1_die() { echo "C1 FATAL: $*" >&2; exit 1; }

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
P.activate("llama31_8b")
from runa.engine import load_tokenizer
from runc1 import profile_llama31 as LL
tok = T.prepare_tokenizer(load_tokenizer("$model_dir"), real=True)   # pinned template + pad <|finetune_right_pad_id|>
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

c1_freeze_check() {  # the frozen power file and freeze table must match their recorded sha256 (SF3 / D108)
  local f="$C1_ROOT/runC1/analysis/c1_power.json" s="$C1_ROOT/runC1/freeze/c1_power.sha256"
  [ -f "$f" ] && [ -f "$s" ] || c1_die "c1_power.json or its frozen sha missing (freeze not done)"
  [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$(cat "$s")" ] || c1_die "c1_power.json differs from the frozen sha"
  git -C "$C1_ROOT" rev-parse -q --verify "refs/tags/prereg-runC1" >/dev/null || c1_die "tag prereg-runC1 missing"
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
