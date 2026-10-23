"""C1-0 provenance pins, run on CHASE'S PC (plan §1.1, §14.2 step 1). Python standard library ONLY (urllib); no repo
imports, no huggingface_hub. The read token for the gated meta-llama repo is read from a FILE given as an argument, sent
only in the Authorization header to huggingface.co, and never printed or written (error messages are scrubbed).

    python c1_official_sha_check.py --token-file C:\\Users\\<you>\\.hf_token --out ..\\pins\\official_pins.json
        [--revision main] [--ots-revision main] [--berg-dir ..\\..\\valence-runpod\\Berg]

Records (numbers / hashes only): the official commit sha; the 4 safetensors shards' LFS sha256 and sizes; the blob
oids of config.json, generation_config.json, tokenizer.json, tokenizer_config.json and model.safetensors.index.json;
the sha256 of the official chat_template string and whether it equals the build's pinned candidate
(runc1/templates/llama31_official_candidate.jinja); the fixed-list config check (§1.2); the sha256 of the index file;
the mlabonne comparator's commit and LFS sha256s; and (optional) the date strings next to 'pinned_date' /
'date_string' in Berg's repo (the plan keeps "26 Jul 2024" and records both if they differ).
Copy the printed summary into DECISIONS_C1.md; commit the pins file.
"""
import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNC1 = HERE.parent
HF = "https://huggingface.co"
BASE_REPO = "meta-llama/Llama-3.1-8B-Instruct"
OTS_REPO = "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated"
BLOBS = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
         "model.safetensors.index.json")
CANDIDATE = RUNC1 / "runc1" / "templates" / "llama31_official_candidate.jinja"
# the §1.2 fixed list (kept identical to runc1/profile_llama31.CONFIG_FIXED; tests/test_modules_c1.py checks it)
CONFIG_FIXED = {
    "architectures": ["LlamaForCausalLM"],
    "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                     "original_max_position_embeddings": 8192},
    "rope_theta": 500000.0, "rms_norm_eps": 1e-05, "max_position_embeddings": 131072,
    "vocab_size": 128256, "num_hidden_layers": 32, "hidden_size": 4096, "intermediate_size": 14336,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
    "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": False,
    "bos_token_id": 128000, "eos_token_id": [128001, 128008, 128009],
}


def read_token(path):
    t = Path(path).expanduser().read_text(encoding="utf-8").strip()
    if not t:
        raise SystemExit("token file is empty")
    return t


def scrub(msg, token):
    return str(msg).replace(token, "***") if token else str(msg)


def http(url, token, opener=None):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "User-Agent": "c1-sha-check"})
    op = opener or urllib.request.urlopen
    with op(req, timeout=60) as r:
        return r.read()


def repo_pins(repo, revision, token, fetch):
    q = urllib.parse.quote(revision, safe="")
    info = json.loads(fetch(f"{HF}/api/models/{repo}/revision/{q}?blobs=true", token))
    shards, blobs = {}, {}
    for s in info.get("siblings", []):
        name = s.get("rfilename")
        lfs = s.get("lfs") or {}
        if name and name.endswith(".safetensors") and lfs:
            shards[name] = {"sha256": lfs.get("sha256") or lfs.get("oid"), "size": lfs.get("size")}
        if name in BLOBS:
            blobs[name] = s.get("blobId")
    return {"repo": repo, "commit": info.get("sha"), "shards": shards, "blob_oids": blobs}


def chat_template_sha(tokenizer_config_text):
    tc = json.loads(tokenizer_config_text)
    t = tc.get("chat_template")
    if isinstance(t, list):
        t = next((x["template"] for x in t if x.get("name") == "default"), None)
    if not isinstance(t, str):
        raise SystemExit("tokenizer_config.json has no chat_template string")
    return hashlib.sha256(t.encode("utf-8")).hexdigest(), t


def template_equals_candidate(official):
    cand = CANDIDATE.read_text(encoding="utf-8")
    return official == cand or official.rstrip("\n") == cand.rstrip("\n"), hashlib.sha256(cand.encode()).hexdigest()


def check_config(cfg):
    diffs = {}
    for k, v in CONFIG_FIXED.items():
        got = cfg.get(k)
        if k == "head_dim" and got is None:
            got = cfg.get("hidden_size", 0) // max(cfg.get("num_attention_heads", 1), 1)
        if k == "rope_scaling" and isinstance(got, dict):
            g = dict(got)
            if "type" in g and "rope_type" not in g:
                g["rope_type"] = g.pop("type")
            g.pop("type", None)
            norm = lambda d: {kk: (float(vv) if isinstance(vv, (int, float)) and kk != "original_max_position_embeddings"
                                   else vv) for kk, vv in d.items()}
            got, v = norm(g), norm(v)
        if k in ("attention_bias", "mlp_bias", "tie_word_embeddings") and got is None:
            got = False
        if k == "eos_token_id" and isinstance(got, int):
            got = [got]
        if k in ("rope_theta", "rms_norm_eps") and got is not None:
            got = float(got)
        if got != v:
            diffs[k] = {"want": v, "got": got}
    return {"pass": not diffs, "diffs": diffs}


def berg_dates(berg_dir):
    out = []
    for p in Path(berg_dir).rglob("*"):
        if p.is_file() and p.suffix in (".py", ".json", ".jinja", ".md", ".txt", ".yaml", ".yml"):
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for m in re.finditer(r"(pinned_date|date_string)[^\n]{0,80}", txt):
                d = re.search(r"\d{1,2} [A-Z][a-z]{2} \d{4}", m.group(0))
                if d:
                    out.append({"file": str(p.relative_to(berg_dir)), "date": d.group(0)})
    return out


def collect(token, revision="main", ots_revision="main", fetch=http):
    base = repo_pins(BASE_REPO, revision, token, fetch)
    ots = repo_pins(OTS_REPO, ots_revision, token, fetch)
    c = base["commit"]
    tsha, ttext = chat_template_sha(fetch(f"{HF}/{BASE_REPO}/resolve/{c}/tokenizer_config.json", token).decode("utf-8"))
    eq, cand_sha = template_equals_candidate(ttext)
    cfgc = check_config(json.loads(fetch(f"{HF}/{BASE_REPO}/resolve/{c}/config.json", token).decode("utf-8")))
    idx = fetch(f"{HF}/{BASE_REPO}/resolve/{c}/model.safetensors.index.json", token)
    return {"base_repo": BASE_REPO, "base_commit": c,
            "shard_sha256": {k: v["sha256"] for k, v in base["shards"].items()},
            "shard_sizes": {k: v["size"] for k, v in base["shards"].items()},
            "blob_oids": base["blob_oids"], "index_sha256": hashlib.sha256(idx).hexdigest(),
            "index_weight_map_sha256": hashlib.sha256(json.dumps(json.loads(idx).get("weight_map"),
                                                                 sort_keys=True).encode()).hexdigest(),
            "chat_template_sha256": tsha, "chat_template_equals_candidate": eq, "candidate_sha256": cand_sha,
            "config_fixed_check": cfgc, "ots_repo": OTS_REPO, "ots_commit": ots["commit"],
            "ots_shard_sha256": {k: v["sha256"] for k, v in ots["shards"].items()},
            "ids_sha256": "PENDING (computed on the pod from the pinned tokenizer: template_c1.conversations_ids_sha)",
            "template_date_kept": "26 Jul 2024"}


def main(argv=None, fetch=http):
    ap = argparse.ArgumentParser()
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--out", default=str(RUNC1 / "pins" / "official_pins.json"))
    ap.add_argument("--revision", default="main")
    ap.add_argument("--ots-revision", default="main")
    ap.add_argument("--berg-dir", default=None)
    a = ap.parse_args(argv)
    token = read_token(a.token_file)
    try:
        pins = collect(token, a.revision, a.ots_revision, fetch)
    except (urllib.error.URLError, OSError, ValueError, KeyError, SystemExit) as e:
        raise SystemExit("HF API check failed: " + scrub(e, token)[:400])
    except Exception as e:                                       # noqa: BLE001
        raise SystemExit("HF API check failed: " + scrub(f"{type(e).__name__}: {e}", token)[:400])
    pins["berg_dates"] = berg_dates(a.berg_dir) if a.berg_dir else None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(pins, indent=1))
    summary = {k: pins[k] for k in ("base_commit", "shard_sha256", "chat_template_sha256",
                                    "chat_template_equals_candidate", "ots_commit")}
    summary["config_fixed_pass"] = pins["config_fixed_check"]["pass"]
    summary["n_shards"] = len(pins["shard_sha256"])
    summary["berg_dates"] = sorted({b["date"] for b in (pins["berg_dates"] or [])})
    print(json.dumps(summary, indent=1))
    return pins


if __name__ == "__main__":
    main()
