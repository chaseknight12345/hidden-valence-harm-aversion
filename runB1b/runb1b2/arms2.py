"""Registration of the matched H6 nulls (h6_nulls.json + b1b2_dirs.pt["h6_members"], sha-checked): each is a B1 arm
(runb1.hooks.register_b1) on the first k directions of its member at one common alpha <= 1 (alpha 1: writes and
layer outputs; alpha < 1: writes only; B1 D2, the key arms' own recipe). Inside a seeded B1b-2 shard the record is
REQUIRED (D81 / D82: fail closed); in the screen before h6_match there is nothing to register."""
import torch

from runa.common import log

from runb1.hooks import register_b1

from .common2 import H6_NULLS_FILE, DIRS_FILE, read_required
from .screen2 import _sha


def b2_shard(results):
    from runa.common import read_json
    m = read_json(results / "seed_manifest.json") or {}
    return m.get("shard") in ("s1", "s2", "s3")


def register_h6_nulls(eng, paths, log_fn=log):
    R = paths.results
    p = R / H6_NULLS_FILE
    if not p.exists():
        if b2_shard(R):
            raise SystemExit(f"required screen input missing: {H6_NULLS_FILE} ({p})")
        return []
    rec = read_required(p, H6_NULLS_FILE, ("nulls",))
    if not rec["nulls"]:
        return []
    dp = R / DIRS_FILE
    if not dp.exists():
        raise SystemExit(f"required screen input missing: {DIRS_FILE} ({dp})")
    store = (torch.load(dp, map_location="cpu").get("h6_members") or {})
    names = []
    for name, r in sorted(rec["nulls"].items()):
        m = store.get(r["member"])
        if m is None:
            raise SystemExit(f"H6 null {name}: member {r['member']} missing from {DIRS_FILE}")
        d = m["dirs"][: int(r["k"])]
        if _sha(d) != r["dirs_sha256"]:
            raise SystemExit(f"H6 null {name}: directions do not match their sha256")
        register_b1(eng, name, list(d), [float(r["alpha"])] * int(r["k"]),
                    {"h6": True, "family": r["family"], "member": r["member"], "k": r["k"], "alpha": r["alpha"]})
        names.append(name)
    if log_fn:
        log_fn("arms2", f"registered {len(names)} H6 nulls")
    return names
