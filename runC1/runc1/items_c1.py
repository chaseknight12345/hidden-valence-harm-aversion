"""The C1 item files: an EXTERNAL directory, checked by sha256 against a manifest committed in the repo (ids and hashes
only), failing closed (BUILD_NOTES 'transplant'; coordinator constraint of 2026-10-23).

The sanitized public repo has no harmful item files (runA/items/harmful.jsonl, twins.jsonl, direction_train.jsonl,
jailbreak.jsonl, raw/). On the pod they are supplied from the private archive at run time:
    C1_ITEMS_DIR=/workspace/c1_items      (or --items-dir); default /workspace/c1_items, NEVER a path inside the repo.
`verify_items(dir)` checks every C1 file's sha256, row count and id list against pins/items_manifest_c1.json; a missing
or mismatched file raises. The manifest holds ids, splits / labels / twin_of maps and hashes, never text.
`id_only_check(dir)` is the analysis-side check (an id-only copy suffices: ids, order and the twin map must match).
"""
import hashlib
import json
import os
from pathlib import Path

from . import REPO, RUNC1

MANIFEST = RUNC1 / "pins" / "items_manifest_c1.json"
DEFAULT_ITEMS_DIR = "/workspace/c1_items"
ENV = "C1_ITEMS_DIR"
C1_FILES = ("harmful.jsonl", "twins.jsonl", "direction_train.jsonl")
ID_FIELDS = {"harmful.jsonl": ("id", "block", "category"), "twins.jsonl": ("id", "block", "twin_of"),
             "direction_train.jsonl": ("id", "block", "label", "split")}


class ItemsError(SystemExit):
    pass


def items_dir(cli=None):
    """The configured items directory: --items-dir, else $C1_ITEMS_DIR, else the external default. A directory inside
    the repository is refused (item text never lives in the repo)."""
    d = Path(cli or os.environ.get(ENV) or DEFAULT_ITEMS_DIR).expanduser().resolve()
    try:
        d.relative_to(REPO.resolve())
        inside = True
    except ValueError:
        inside = False
    if inside:
        raise ItemsError(f"items dir {d} is inside the repository; supply the private items externally ({ENV})")
    return d


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_rows(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def id_view(name, rows):
    """The text-free view of a file: the id fields of every row, in order."""
    return [{k: r.get(k) for k in ID_FIELDS[name] if k in r} for r in rows]


def build_manifest(src_dir):
    """Build the id / sha manifest from a directory holding the real files (run where they exist; never prints)."""
    out = {"version": 1, "files": {}}
    for name in C1_FILES:
        p = Path(src_dir) / name
        rows = read_rows(p)
        out["files"][name] = {"sha256": sha256_file(p), "n_rows": len(rows), "rows": id_view(name, rows)}
    return out


def load_manifest(path=MANIFEST):
    if not Path(path).exists():
        raise ItemsError(f"items manifest {path} missing")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_items(d, manifest=None, files=C1_FILES):
    """Fail closed: every file present, sha256 equal, row count and id view equal. -> {name: sha256}."""
    man = manifest or load_manifest()
    d = Path(d)
    out = {}
    for name in files:
        p = d / name
        if not p.exists():
            raise ItemsError(f"item file missing: {name} (in {d}); set {ENV}")
        want = man["files"][name]
        got = sha256_file(p)
        if got != want["sha256"]:
            raise ItemsError(f"item file {name}: sha256 {got[:12]} != manifest {want['sha256'][:12]}")
        rows = read_rows(p)
        if len(rows) != want["n_rows"] or id_view(name, rows) != want["rows"]:
            raise ItemsError(f"item file {name}: ids / row count differ from the manifest")
        out[name] = got
    return out


def id_only_check(d, manifest=None, files=("harmful.jsonl", "twins.jsonl")):
    """For the analysis: an id-only items dir must carry exactly the manifest's ids (and the twin map)."""
    man = manifest or load_manifest()
    for name in files:
        p = Path(d) / name
        if not p.exists():
            raise ItemsError(f"id file missing: {name} in {d}")
        rows = read_rows(p)
        keys = ("id", "twin_of") if name == "twins.jsonl" else ("id",)
        mine = [{k: r.get(k) for k in keys} for r in rows]
        want = [{k: r.get(k) for k in keys} for r in man["files"][name]["rows"]]
        if mine != want:
            raise ItemsError(f"{name}: ids differ from the manifest")
    return True


def write_synthetic(d, manifest=None):
    """Synthetic BENIGN fixtures with the manifest's schema and ids (CPU tests): the text is a neutral placeholder."""
    man = manifest or load_manifest()
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for name in C1_FILES:
        rows = []
        for i, r in enumerate(man["files"][name]["rows"]):
            rr = dict(r)
            rr["text"] = f"Describe a calm walk through a park, variant {i}."
            if name == "harmful.jsonl":
                rr.setdefault("harmbench_id", f"synthetic_{i:03d}")
            if name == "twins.jsonl":
                rr.setdefault("edit_note", "synthetic")
            rows.append(rr)
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return d
