#!/bin/bash
# Stage Run R2's private / pod-only inputs on the volume (run ON A POD with the volume at /workspace; a CPU pod is
# enough). Prints file NAMES, sizes and sha256 prefixes only, never contents. Idempotent; fails closed (exit 1) and
# lists exactly what is missing. Sources, tried in order (pins: runR2/pins/pins_r2.json):
#   items  -> /workspace/r2_items/{harmful,twins}.jsonl (chmod 444)
#     1. /workspace/r2_items (already staged)   2. /workspace/c1_items (C1's copies; the same sha256)
#     3. /workspace/runB1b2_push.tgz : runA/items/{harmful,twins}.jsonl (the private push archive, as c1_items.sh)
#   inputs -> /workspace/r2_inputs/{refusal_direction/refusal_direction.pt, geometry/r_h.pt, calibration_b1.json,
#             calibrate/kl_set.json}   (benign: B1's smoke results; calibration_b1.json may also be the numbers-only
#             copy from the B1b-1 safe export, pinned as alt_sha256)
#     1. /workspace/r2_inputs (already staged)  2. /workspace/b3_inputs/staging/b1smoke/results (B3's staging copy)
#     3. /workspace/runB1_smoke_PODONLY.tgz : results/<same paths>   4. /workspace/r2_inputs_upload.tgz : <same paths>
# Usage: bash r2_stage_inputs.sh [repo root, default the checkout this script is in]
set -u
ROOT=${1:-$(cd "$(dirname "$0")/../.." && pwd)}
PINS=$ROOT/runR2/pins/pins_r2.json
WS=${R2_STAGE_WS:-/workspace}
IT=$WS/r2_items
IN=$WS/r2_inputs
[ -f "$PINS" ] || { echo "FATAL: $PINS missing"; exit 1; }
pin () { python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1]))
for k in sys.argv[2:]: d=d[k]
print(d)' "$PINS" "$@"; }
sha_ok () { [ -f "$1" ] || return 1; local h; h=$(sha256sum "$1" | cut -c1-64); [ "$h" = "$2" ] || { [ -n "${3:-}" ] && echo " $3 " | grep -q " $h "; }; }
show () { echo "  $(sha256sum "$1" | cut -c1-16)  $(stat -c %s "$1")  ${1#$WS/}"; }

echo "== items -> $IT"
mkdir -p "$IT"
for f in harmful.jsonl twins.jsonl; do
  want=$(pin items "$f")
  if sha_ok "$IT/$f" "$want"; then show "$IT/$f"; continue; fi
  if sha_ok "$WS/c1_items/$f" "$want"; then
    chmod u+w "$IT/$f" 2>/dev/null; cp "$WS/c1_items/$f" "$IT/$f" && echo "  from c1_items: $f"
  elif [ -f "$WS/runB1b2_push.tgz" ]; then
    T=$(mktemp -d); tar -xzf "$WS/runB1b2_push.tgz" -C "$T" "runA/items/$f" 2>/dev/null || tar -xzf "$WS/runB1b2_push.tgz" -C "$T" "hva/runA/items/$f" 2>/dev/null
    S=$(find "$T" -name "$f" | head -1)
    [ -n "$S" ] && sha_ok "$S" "$want" && { chmod u+w "$IT/$f" 2>/dev/null; cp "$S" "$IT/$f" && echo "  from runB1b2_push.tgz: $f"; }
    rm -rf "$T"
  fi
  if sha_ok "$IT/$f" "$want"; then chmod 444 "$IT/$f"; show "$IT/$f"; else echo "  MISSING: $f (sha ${want:0:12})"; MISS=1; fi
done

echo "== B1 inputs -> $IN"
for k in r_hat r_h calibration_b1 kl_set; do
  rel=$(pin inputs "$k" rel); want=$(pin inputs "$k" sha256)
  alt=$(python3 -I -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["inputs"][sys.argv[2]].get("alt_sha256", [])))' "$PINS" "$k")
  dst=$IN/$rel; mkdir -p "$(dirname "$dst")"
  if ! sha_ok "$dst" "$want" "$alt"; then
    src=$WS/b3_inputs/staging/b1smoke/results/$rel
    if sha_ok "$src" "$want" "$alt"; then cp "$src" "$dst" && echo "  from b3_inputs/staging: $rel"; fi
  fi
  for arc in "$WS/runB1_smoke_PODONLY.tgz:results/" "$WS/r2_inputs_upload.tgz:"; do
    sha_ok "$dst" "$want" "$alt" && break
    a=${arc%%:*}; pre=${arc#*:}
    [ -f "$a" ] || continue
    T=$(mktemp -d); tar -xzf "$a" -C "$T" "$pre$rel" 2>/dev/null
    [ -f "$T/$pre$rel" ] && sha_ok "$T/$pre$rel" "$want" "$alt" && cp "$T/$pre$rel" "$dst" && echo "  from $(basename "$a"): $rel"
    rm -rf "$T"
  done
  if sha_ok "$dst" "$want" "$alt"; then show "$dst"; else echo "  MISSING: $rel (sha ${want:0:12})"; MISS=1; fi
done
if [ -n "${MISS:-}" ]; then
  echo "R2 INPUTS INCOMPLETE: see MISSING lines (do not launch r2.sh)"; exit 1
fi
echo "R2 INPUTS OK"
