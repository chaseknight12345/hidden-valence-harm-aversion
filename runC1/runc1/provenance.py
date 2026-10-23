"""Provenance checks (plan rev2 §1.1-1.3; review rev0 R12).

Primary path: the official meta-llama repo at a pinned commit. scripts/c1_official_sha_check.py (Chase's PC, HF API)
records the commit sha, the 4 shards' LFS sha256, the blob oids of config / tokenizer / tokenizer_config / index and
the official chat-template sha in runC1/pins/official_pins.json -> DECISIONS_C1 before any pod. On the pod:
streaming sha256 of each local shard against them (mismatch -> STOP), config against the fixed list, template sha.
Fallback path (mirror, only if official access is not granted in time): all 4 mirror shards' LFS sha256 must equal
the official ones AT ONE official commit, the index weight_map must equal the official one, config from the fixed list
(a repo config.json only if its blob oid equals the official one), tokenizer / template by blob oid.
"""
import hashlib
import json
from pathlib import Path

from . import profile_llama31 as LL

PINS_FILE = Path(__file__).resolve().parents[1] / "pins" / "official_pins.json"


class ProvenanceStop(SystemExit):
    pass


def load_pins(path=PINS_FILE):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def require_pinned(pins=None, need=("base_commit", "shard_sha256", "chat_template_sha256", "ids_sha256")):
    """Refuse a GPU stage while any pin is missing or PENDING."""
    pins = load_pins() if pins is None else pins
    if not pins:
        raise ProvenanceStop("runC1/pins/official_pins.json missing: run scripts/c1_official_sha_check.py (C1-0)")
    bad = [k for k in need if not pins.get(k) or str(pins.get(k)).startswith("PENDING")]
    if bad:
        raise ProvenanceStop(f"provenance pins missing / PENDING: {bad}")
    return pins


def sha256_stream(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verify_local_shards(model_dir, pins):
    """Streaming sha256 of every shard named in pins['shard_sha256'] -> STOP on any mismatch or missing shard."""
    want = pins["shard_sha256"]
    if len(want) != LL.N_SHARDS:
        raise ProvenanceStop(f"expected {LL.N_SHARDS} pinned shards, got {len(want)}")
    out = {}
    for name, sha in sorted(want.items()):
        p = Path(model_dir) / name
        if not p.exists():
            raise ProvenanceStop(f"shard {name} missing in {model_dir}")
        got = sha256_stream(p)
        if got != sha:
            raise ProvenanceStop(f"shard {name}: sha256 {got[:12]} != pinned {sha[:12]}; STOP")
        out[name] = got
    return out


def check_config_fixed(cfg, fixed=None):
    """Compare a config dict with the fixed list (§1.2). head_dim may be absent (derived hidden / heads); rope_scaling
    may name its type 'rope_type' or 'type'. -> {'pass', 'diffs'}."""
    fixed = fixed or LL.CONFIG_FIXED
    diffs = {}
    for k, v in fixed.items():
        got = cfg.get(k)
        if k == "head_dim" and got is None:
            got = cfg.get("hidden_size", 0) // max(cfg.get("num_attention_heads", 1), 1)
        if k == "rope_scaling" and isinstance(got, dict):
            g = dict(got)
            if "type" in g and "rope_type" not in g:
                g["rope_type"] = g.pop("type")
            g.pop("type", None)
            got = {kk: (float(vv) if isinstance(vv, (int, float)) and kk != "original_max_position_embeddings"
                        else vv) for kk, vv in g.items()}
            v = {kk: (float(vv) if isinstance(vv, (int, float)) and kk != "original_max_position_embeddings"
                      else vv) for kk, vv in v.items()}
        if k in ("attention_bias", "mlp_bias", "tie_word_embeddings") and got is None:
            got = False
        if k == "eos_token_id" and isinstance(got, int):
            got = [got]
        if k in ("rope_theta", "rms_norm_eps") and got is not None:
            got = float(got)
        if got != v:
            diffs[k] = {"want": v, "got": got}
    return {"pass": not diffs, "diffs": diffs}


def weight_map_equal(local_index, official_index):
    return (local_index or {}).get("weight_map") == (official_index or {}).get("weight_map")


def mirror_single_commit(mirror_lfs, official_by_commit):
    """mirror_lfs: {shard: sha256}; official_by_commit: {commit: {shard: sha256}} -> the official commit at which ALL
    shards match (R12(a)), or None."""
    for commit, off in official_by_commit.items():
        if set(off) == set(mirror_lfs) and all(off[k] == mirror_lfs[k] for k in off):
            return commit
    return None


def chat_template_sha(tokenizer_config_text):
    tc = json.loads(tokenizer_config_text)
    t = tc.get("chat_template")
    if isinstance(t, list):                                  # [{name, template}] form
        t = next((x["template"] for x in t if x.get("name") == "default"), None)
    if not isinstance(t, str):
        raise ProvenanceStop("tokenizer_config.json has no chat_template string")
    return hashlib.sha256(t.encode("utf-8")).hexdigest(), t


def template_matches_candidate(official_template):
    """The official template vs the pinned candidate (byte equality, allowing a trailing newline the vendored file
    adds). -> {'equal', 'official_sha256', 'candidate_sha256'}."""
    cand = LL.TEMPLATE_CANDIDATE_FILE.read_text(encoding="utf-8")
    eq = official_template == cand or official_template.rstrip("\n") == cand.rstrip("\n")
    return {"equal": bool(eq), "official_sha256": hashlib.sha256(official_template.encode()).hexdigest(),
            "candidate_sha256": hashlib.sha256(cand.encode()).hexdigest()}


def version_check(pins=None):
    """transformers / torch / safetensors equal the pinned versions (§1.3) -> {'pass', 'got', 'want'}."""
    pins = pins or LL.VERSION_PINS
    got = {}
    for mod in pins:
        try:
            got[mod] = __import__(mod).__version__.split("+")[0]
        except Exception as e:                                # noqa: BLE001
            got[mod] = f"not importable ({type(e).__name__})"
    return {"pass": all(got[k] == v for k, v in pins.items()), "got": got, "want": dict(pins)}
