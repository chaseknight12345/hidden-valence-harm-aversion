"""No-peeking scan (audit L9; plan §5.2 / Rec R6): before the freeze, the ONLY treatment-arm rows on confirmatory items
are the m16 rows (screen/m16_h_hooked.jsonl, screen/m16_records.jsonl; allowlisted by runc1.m16). `scan_tree` walks
the whole results tree (assembled files, per-readout files, combined files and chunk files) and returns every row on a
confirmatory id (a retained harm pair or its twin) that belongs to a treatment arm and is not an m16 row. The pod runs
it at the end of C1-S and stops on any hit (fail closed); tests plant a row and check it is found. Counts and paths only.
"""
import json
import re
from pathlib import Path

M16_FILES = {"screen/m16_h_hooked.jsonl", "screen/m16_records.jsonl"}
BASE_ARMS = {"base", "base_rep"}
TREATMENT = re.compile(r"^(refusal_full|rhat_\w+|h_hooked|ots|ots_promoted|null\w*|bnull\w*|tnull_\w+|h6[ci]_\w+|x1_\w+)$")


def _arm_from_path(rel):
    for part in rel.split("/"):
        stem = part.split("__")[0]
        if TREATMENT.match(part) or TREATMENT.match(stem):
            return part
    return None


def scan_tree(out, confirmatory_ids, twin_ids=()):
    """-> list of {'file', 'arm', 'id'} violations (empty = clean)."""
    ids = set(confirmatory_ids) | set(twin_ids)
    out = Path(out)
    bad = []
    for p in sorted(out.rglob("*.jsonl")):
        if not p.is_file():                                   # chunk directories are named after their output file
            continue
        rel = str(p.relative_to(out))
        if rel in M16_FILES:
            continue
        path_arm = _arm_from_path(rel)
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict):
                continue
            iid = r.get("item_id", r.get("pair"))
            if iid not in ids:
                continue
            arm = r.get("arm") or path_arm
            if arm is not None and arm not in BASE_ARMS and TREATMENT.match(str(arm)):
                bad.append({"file": rel, "arm": arm, "id": iid})
    return bad
