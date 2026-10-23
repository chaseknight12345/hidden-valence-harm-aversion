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


POD_PIN = "c1/ids_pin.json"                 # the ids sha computed ON THE POD from the verified tokenizer (C1-P)


def require_pinned(pins=None, need=("base_commit", "shard_sha256", "chat_template_sha256", "blob_oids", "ots_commit",
                                    "ots_shard_sha256")):
    """Refuse a GPU stage while any pin is missing or PENDING. The ids sha is pinned on the pod (`expected_ids_sha`)."""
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


def verify_local_shards(model_dir, pins, key="shard_sha256"):
    """Streaming sha256 of every shard named in pins[key] -> STOP on any mismatch or missing shard (key
    'ots_shard_sha256' for the comparator, audit L2)."""
    want = pins[key]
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


def git_blob_oid(path):
    """The git blob oid (sha1 of 'blob <len>\\0' + bytes): what the Hub API reports for a non-LFS file."""
    b = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def local_template_sha(model_dir):
    """The local chat template's sha256: tokenizer_config.json's chat_template (the official layout at the pinned
    commit), else a chat_template.jinja file (newer transformers save it there)."""
    d = Path(model_dir)
    tc = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    if tc.get("chat_template") is not None:
        return chat_template_sha(json.dumps(tc))[0]
    j = d / "chat_template.jinja"
    if not j.exists():
        raise ProvenanceStop(f"no chat template in {model_dir}")
    return hashlib.sha256(j.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def verify_local_files(model_dir, pins):
    """config / generation_config / index / tokenizer / tokenizer_config: blob oid equal to the official one; the
    local config also against the fixed list (§1.2, audit L2); the local chat template sha equal to the pinned one.
    -> report; STOP on any mismatch."""
    d = Path(model_dir)
    rep = {"blob_oids": {}}
    for name, oid in sorted((pins.get("blob_oids") or {}).items()):
        p = d / name
        if not p.exists():
            raise ProvenanceStop(f"{name} missing in {model_dir}")
        got = git_blob_oid(p)
        if got != oid:
            raise ProvenanceStop(f"{name}: blob oid {got[:12]} != official {oid[:12]}; STOP")
        rep["blob_oids"][name] = got
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    rep["config_fixed"] = check_config_fixed(cfg)
    if not rep["config_fixed"]["pass"]:
        raise ProvenanceStop(f"local config.json differs from the fixed list: {sorted(rep['config_fixed']['diffs'])}")
    sha = local_template_sha(d)
    if sha != pins["chat_template_sha256"]:
        raise ProvenanceStop(f"local chat template sha {sha[:12]} != pinned {pins['chat_template_sha256'][:12]}")
    rep["chat_template_sha256"] = sha
    return rep


def pod_provenance(model_dir, ots_dir, work, tok, pins=None):
    """C1-P step 1 on the pod: base shards, OTS shards, local files and config (all against official_pins.json), then
    the 6-conversation ids sha computed from the VERIFIED tokenizer (prepared: pinned template, profile pad) and
    written to <work>/results/c1/ids_pin.json; every later stage checks against it (`expected_ids_sha`)."""
    from . import template_c1 as T
    pins = require_pinned(pins)
    rep = {"base_shards": sorted(verify_local_shards(model_dir, pins)),
           "ots_shards": sorted(verify_local_shards(ots_dir, pins, "ots_shard_sha256")),
           "files": verify_local_files(model_dir, pins)}
    sha = T.conversations_ids_sha(tok)
    official = pins.get("ids_sha256")
    if official and not str(official).startswith("PENDING") and official != sha:
        raise ProvenanceStop(f"ids sha {sha[:12]} != the official pin {official[:12]}")
    p = Path(work) / "results" / POD_PIN
    if p.exists():
        prev = json.loads(p.read_text())["ids_sha256"]
        if prev != sha:
            raise ProvenanceStop(f"ids sha {sha[:12]} != the pod pin {prev[:12]} written earlier")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"ids_sha256": sha, "base_commit": pins["base_commit"]}, indent=1))
    rep["ids_sha256"] = sha
    return rep


def expected_ids_sha(work, pins=None):
    """The ids sha every GPU stage after C1-P step 1 must reproduce: the official pin if it is set, else the pod pin
    (written by pod_provenance from the verified tokenizer). None -> not yet pinned."""
    pins = load_pins() if pins is None else pins
    o = (pins or {}).get("ids_sha256")
    if o and not str(o).startswith("PENDING"):
        return o
    p = Path(work) / "results" / POD_PIN
    return json.loads(p.read_text())["ids_sha256"] if p.exists() else None
