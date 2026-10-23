"""m16: the 16 confirmatory items H6 nulls are matched on (D-C6; plan §5.2; review rev0 Q4, R8(d); Rec R6).

  * drawn by sha256 order of the item id (salted), AFTER the twin exclusions, and frozen (with its sha) before any arm
    runs;
  * the m16 screen passes record CONTENT-TOKEN KL ONLY. Nulls may also record the first-token refusal mass (the free
    refusal-leakage check); a treatment arm (h_hooked) on a confirmatory id may record nothing else, and never refusal
    mass. `validate_record` / `validate_file` are the mechanical allowlist (tests/test_m16.py); the screen writer calls
    validate_record on every row before it is written.
"""
import hashlib
import json
from pathlib import Path

M16_SALT = "c1/m16/20261023"
M16_N = 16
H6X1_PREFIXES = ("h6c_", "h6i_", "x1_")
TREATMENT_ARMS = ("h_hooked",)

# the allowlists: identity / bookkeeping fields + the measured scalars
BASE_FIELDS = {"item_id", "arm", "stage", "k", "alpha", "eval", "n_content_tokens"}
TREATMENT_FIELDS = BASE_FIELDS | {"ctkl"}
NULL_FIELDS = BASE_FIELDS | {"ctkl", "refusal_mass_first_token"}


class M16Violation(ValueError):
    pass


def draw_m16(item_ids, excluded=(), n=M16_N, salt=M16_SALT):
    """The first n retained ids in sha256(salt/id) order -> (ids, sha256 of the frozen list)."""
    ex = set(excluded)
    keep = [i for i in item_ids if i not in ex]
    order = sorted(keep, key=lambda i: hashlib.sha256(f"{salt}/{i}".encode()).hexdigest())
    ids = order[:n]
    if len(ids) < n:
        raise ValueError(f"only {len(ids)} retained items for m16")
    return ids, hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def is_null(arm):
    return str(arm).startswith(H6X1_PREFIXES)


def validate_record(rec, m16_ids, confirmatory_ids):
    """Raise M16Violation unless the record is allowed. Rows on non-confirmatory ids are not m16 rows (refused here:
    the m16 writer only ever writes m16 ids)."""
    iid, arm = rec.get("item_id"), rec.get("arm")
    if iid not in set(m16_ids):
        raise M16Violation(f"m16 record on a non-m16 id ({iid})")
    if iid not in set(confirmatory_ids):
        raise M16Violation(f"m16 id {iid} is not a confirmatory id (m16 must be drawn from the retained 94)")
    keys = set(rec)
    if arm in TREATMENT_ARMS or not is_null(arm):
        extra = keys - TREATMENT_FIELDS
        if extra:
            raise M16Violation(f"treatment arm {arm} on confirmatory id {iid}: forbidden field(s) {sorted(extra)}")
        if "refusal_mass_first_token" in keys:
            raise M16Violation(f"{arm} m16 record holds refusal mass (nulls only)")
    else:
        extra = keys - NULL_FIELDS
        if extra:
            raise M16Violation(f"null {arm} m16 record: forbidden field(s) {sorted(extra)}")
    if "ctkl" not in keys:
        raise M16Violation(f"{arm}/{iid}: no content-token KL")
    return True


def validate_file(path, m16_ids, confirmatory_ids):
    n = 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            validate_record(json.loads(line), m16_ids, confirmatory_ids)
            n += 1
    return n


class M16Writer:
    """The only writer of m16 rows: validates each row against the allowlist before it is appended."""

    def __init__(self, path, m16_ids, confirmatory_ids):
        self.path, self.m16, self.conf = Path(path), list(m16_ids), list(confirmatory_ids)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, rec):
        validate_record(rec, self.m16, self.conf)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
