"""Pinned inputs, verified BEFORE use (fail closed; PinError). Nothing here prints item text.

  pins file      runR2/pins/pins_r2.json (production refuses any other file; a dry run may pass its own)
  repo files     the B1b-1 reference, A2's excluded pairs, the item manifests, the aftercare texts: sha256
  items          harmful.jsonl / twins.jsonl from an EXTERNAL directory (never inside the repo): sha256, row count and
                 the id view (id, block, category / twin_of) against runC1/pins/items_manifest_c1.json
  inputs         B1's r_hat, r_h, calibration_b1.json, the KL set (and its reference), by sha256; tensors are loaded with
                 weights_only=True; r_h's internal shas, mode 'global', vec-sha(r_hat) cross-check, cos(r_hat, r_h)
  model          the local snapshot: every pinned file present, small files by git blob sha1, shards by size
                 (+ LFS sha256 with verify_shards=True)
"""
import contextlib
import hashlib
import json
import os
import types
from pathlib import Path

import torch

from . import REPO, PINS

PINS_FILE = PINS / "pins_r2.json"
ITEM_FILES = ("harmful.jsonl", "twins.jsonl")
ID_FIELDS = {"harmful.jsonl": ("id", "block", "category"), "twins.jsonl": ("id", "block", "twin_of")}


class PinError(RuntimeError):
    pass


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_sha1(p):
    data = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def vec_sha(v):
    """runb1.hooks.vec_sha: sha256 of the float32 bytes."""
    return hashlib.sha256(v.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def load_pins(path=None, dry_run=False):
    p = Path(path) if path else PINS_FILE
    if not dry_run and p.resolve() != PINS_FILE.resolve():
        raise PinError(f"production refuses a pins file other than {PINS_FILE} (got {p})")
    try:
        d = json.loads(p.read_text())
    except Exception as e:                                         # noqa: BLE001
        raise PinError(f"pins file unreadable ({type(e).__name__})")
    for k in ("model", "inputs", "items", "repo_files", "kl_target", "cos_rhat_rh"):
        if k not in d:
            raise PinError(f"pins file lacks {k}")
    pend = [k for k, v in _walk(d) if v is None or (isinstance(v, str) and v.startswith("PENDING"))]
    if pend and not dry_run:
        raise PinError(f"PENDING / null pins: {pend[:5]}")
    if "gate_overrides" in d and not dry_run:
        raise PinError("gate_overrides are for the tiny-model dry run only")
    return d


def mass_min(pins, dry_run, default):
    """The label-mass gate: B1's 0.90; a dry run on a random tiny model may lower it via gate_overrides."""
    if dry_run and (pins.get("gate_overrides") or {}).get("mass_min") is not None:
        return float(pins["gate_overrides"]["mass_min"])
    return float(default)


def _walk(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if not str(k).startswith("_"):
                yield from _walk(v, f"{pre}.{k}" if pre else str(k))
    else:
        yield pre, o


def check_sha(path, expected, name, alternatives=()):
    """sha256 of the file must be `expected` (or one of the pinned `alternatives`)."""
    if expected is None:
        raise PinError(f"{name}: no pinned sha256")
    if not Path(path).is_file():
        raise PinError(f"{name}: missing file {path}")
    got = sha256_file(path)
    if got != expected and got not in tuple(alternatives or ()):
        raise PinError(f"{name}: sha256 {got[:12]} != pinned {expected[:12]} ({path})")
    return got


def _alt(rec):
    return tuple(rec.get("alt_sha256") or ())


def verify_repo_files(pins, root=REPO):
    return {rel: check_sha(Path(root) / rel, h, rel) for rel, h in pins["repo_files"].items()}


# ---------------------------------------------------------------------------------------------------------------
# items (external)
# ---------------------------------------------------------------------------------------------------------------
def items_dir(d):
    """The external items directory; refused if it lies inside the repository (as given, or after resolving links)."""
    raw = Path(os.path.abspath(Path(d).expanduser()))
    res = raw.resolve()
    for cand, repo in ((raw, Path(os.path.abspath(REPO))), (res, REPO.resolve())):
        try:
            cand.relative_to(repo)
        except ValueError:
            continue
        raise PinError(f"items dir {raw} is inside the repository; supply the private items externally")
    return res


def _rows(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def verify_items(d, pins, manifest_root=REPO):
    d = items_dir(d)
    man = json.loads((Path(manifest_root) / pins["items"]["manifest"]).read_text())
    out = {}
    for name in ITEM_FILES:
        p = d / name
        check_sha(p, pins["items"][name], f"item file {name}")
        want = man["files"][name]
        if want["sha256"] != pins["items"][name]:
            raise PinError(f"item manifest and pins disagree on {name}")
        rows = _rows(p)
        view = [{k: r.get(k) for k in ID_FIELDS[name] if k in r} for r in rows]
        if len(rows) != want["n_rows"] or view != want["rows"]:
            raise PinError(f"item file {name}: ids / row count differ from the manifest")
        out[name] = pins["items"][name]
    return out


def item_paths(d):
    """A runa-style paths namespace for runb1.fc.pairs_from_items (only .items is read)."""
    return types.SimpleNamespace(items=items_dir(d))


# ---------------------------------------------------------------------------------------------------------------
# inputs (B1 arm ingredients; benign)
# ---------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def forced_weights_only():
    orig = torch.load

    def _load(*a, **k):
        k["weights_only"] = True
        return orig(*a, **k)
    torch.load = _load
    try:
        yield
    finally:
        torch.load = orig


def verify_inputs(d, pins):
    d = Path(d)
    return {k: check_sha(d / v["rel"], v["sha256"], k, _alt(v)) for k, v in pins["inputs"].items()
            if not k.startswith("_")}


def load_rhat(d, pins):
    rec = pins["inputs"]["r_hat"]
    check_sha(Path(d) / rec["rel"], rec["sha256"], "r_hat")
    x = torch.load(Path(d) / rec["rel"], map_location="cpu", weights_only=True)
    if pins.get("rhat_layer") is not None and int(x.get("layer", -1)) != int(pins["rhat_layer"]):
        raise PinError(f"r_hat: layer {x.get('layer')} != {pins['rhat_layer']}")
    r = x["r_hat"].float().flatten()
    if abs(float(r.norm()) - 1.0) > 1e-3:
        raise PinError(f"r_hat: norm {float(r.norm()):.5f} is not 1")
    return r / r.norm()


def load_rh(d, pins, r_hat):
    rec = pins["inputs"]["r_h"]
    check_sha(Path(d) / rec["rel"], rec["sha256"], "r_h")
    x = torch.load(Path(d) / rec["rel"], map_location="cpu", weights_only=True)
    if vec_sha(x["r_h"]) != x.get("r_h_sha256") or vec_sha(x["r_h_perp"]) != x.get("r_h_perp_sha256"):
        raise PinError("r_h.pt: stored sha256 does not match its tensors")
    if vec_sha(r_hat) != x.get("r_hat_sha256"):
        raise PinError("r_h.pt was built against a different r_hat")
    if x.get("mode", "global") != "global":
        raise PinError(f"r_h.pt: mode {x.get('mode')} (R2 is frozen for 'global', as B1b-1)")
    want = pins.get("vec_sha") or {}
    for k, v in (("r_hat", r_hat), ("r_h", x["r_h"]), ("r_h_perp", x["r_h_perp"])):
        if want.get(k) and vec_sha(v) != want[k]:
            raise PinError(f"{k}: vec sha {vec_sha(v)[:12]} != B1's recorded {want[k][:12]}")
    rh = x["r_h"].float().flatten()
    c = float((rh / rh.norm()) @ r_hat)
    lo, tol = pins["cos_rhat_rh"]
    if abs(c - lo) > tol:
        raise PinError(f"cos(r_hat, r_h) = {c:.5f} outside {lo} +- {tol}")
    return x, c


def b1_view(d, pins, view_root):
    """A results/ directory holding ONLY the pinned files B1's registrar opens (r_hat, r_h, calibration_b1.json),
    sha-checked again after the copy. -> paths namespace for runb1.arms_b1.register_b1_arms."""
    import shutil
    res = Path(view_root) / "results"
    for k in ("r_hat", "r_h", "calibration_b1"):
        rec = pins["inputs"][k]
        dst = res / rec["rel"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(d) / rec["rel"], dst)
        check_sha(dst, rec["sha256"], k + " (view copy)", _alt(rec))
    return types.SimpleNamespace(results=res)


def load_json_pinned(d, pins, key):
    rec = pins["inputs"][key]
    check_sha(Path(d) / rec["rel"], rec["sha256"], key)
    return json.loads((Path(d) / rec["rel"]).read_text())


# ---------------------------------------------------------------------------------------------------------------
# model snapshot
# ---------------------------------------------------------------------------------------------------------------
def verify_model(snap, pins, verify_shards=False):
    snap = Path(snap)
    out = {}
    for name, rec in pins["model"]["files"].items():
        p = snap / name
        if not p.is_file():
            raise PinError(f"model file missing: {name}")
        if os.path.getsize(p) != int(rec["size"]):
            raise PinError(f"model file {name}: size {os.path.getsize(p)} != {rec['size']}")
        if "git_sha1" in rec:
            g = git_sha1(p)
            if g != rec["git_sha1"]:
                raise PinError(f"model file {name}: git sha1 {g[:12]} != {rec['git_sha1'][:12]}")
        elif verify_shards and "lfs_sha256" in rec:
            check_sha(p, rec["lfs_sha256"], name)
        out[name] = rec.get("git_sha1") or ("sha256" if verify_shards else "size")
    return out
