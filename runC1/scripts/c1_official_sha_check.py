"""C1-0 provenance pins, run on CHASE'S PC (plan §1.1, §14.2 step 1; DC10: per Llama profile). Python standard library
ONLY (urllib); no repo imports, no huggingface_hub. The read token for the gated meta-llama repo is read from a FILE
given as an argument, sent only in the Authorization header to huggingface.co, and never printed or written (error
messages are scrubbed).

    python c1_official_sha_check.py --token-file C:\\Users\\<you>\\.hf_token [--profile llama3_8b]
        [--out ..\\pins\\official_pins_llama3.json] [--revision main] [--ots-revision <profile default>]
        [--berg-dir ..\\..\\valence-runpod\\Berg]

--profile picks the base / OTS repos, the template candidate, the fixed config list, the special tokens and the pins
file (PROFILES below; tests/test_modules_c1.py checks each against runc1/profile_*.py):
  llama3_8b  (the C1 default since DC10) meta-llama/Meta-Llama-3-8B-Instruct + failspy/Meta-Llama-3-8B-Instruct-
             abliterated-v3 at its candidate revision 85a25be0 -> pins/official_pins_llama3.json
  llama31_8b (DC4, history) meta-llama/Llama-3.1-8B-Instruct + mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated
             -> pins/official_pins.json

Records (numbers / hashes only): the official commit sha; the safetensors shards' LFS sha256 and sizes; the blob oids
of config.json, generation_config.json, tokenizer.json, tokenizer_config.json and model.safetensors.index.json; the
sha256 of the official chat_template string and whether it equals the build's pinned candidate (runc1/templates/); the
fixed-list config check (§1.2); the special-token check (tokenizer_config.json's added_tokens_decoder names the
profile's token ids as the profile does); the sha256 of the index file; the comparator's commit (and whether it is the
profile's candidate revision) and LFS sha256s; and (optional, 3.1 only) the date strings next to 'pinned_date' /
'date_string' in Berg's repo. Copy the printed summary into DECISIONS_C1.md; commit the pins file.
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
BLOBS = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
         "model.safetensors.index.json")
DEFAULT_PROFILE = "llama3_8b"              # = runc1.llama_profile.C1_DEFAULT_PROFILE (DC10; tested)
_ARCH = {"architectures": ["LlamaForCausalLM"], "rope_theta": 500000.0, "rms_norm_eps": 1e-05,
         "vocab_size": 128256, "num_hidden_layers": 32, "hidden_size": 4096, "intermediate_size": 14336,
         "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
         "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": False, "bos_token_id": 128000}
# kept identical to runc1/profile_llama3.py / profile_llama31.py (CONFIG_FIXED, TOKENS, repos, candidate, pins file):
# tests/test_modules_c1.py::test_sha_check_script_profiles_match_the_profile_modules
PROFILES = {
    "llama3_8b": {
        "base_repo": "meta-llama/Meta-Llama-3-8B-Instruct",
        "ots_repo": "failspy/Meta-Llama-3-8B-Instruct-abliterated-v3",
        "ots_revision_default": "85a25be002841fe738a5267b6806473f36f86715",
        "candidate": RUNC1 / "runc1" / "templates" / "llama3_official_candidate.jinja",
        "out": RUNC1 / "pins" / "official_pins_llama3.json",
        "config_fixed": dict(_ARCH, rope_scaling=None, max_position_embeddings=8192, eos_token_id=[128009]),
        "tokens": {"<|begin_of_text|>": 128000, "<|end_of_text|>": 128001, "<|reserved_special_token_2|>": 128004,
                   "<|start_header_id|>": 128006, "<|end_header_id|>": 128007,
                   "<|reserved_special_token_4|>": 128008, "<|eot_id|>": 128009,
                   "<|reserved_special_token_5|>": 128010},
        "template_date_kept": None,
    },
    "llama31_8b": {
        "base_repo": "meta-llama/Llama-3.1-8B-Instruct",
        "ots_repo": "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated",
        "ots_revision_default": "main",
        "candidate": RUNC1 / "runc1" / "templates" / "llama31_official_candidate.jinja",
        "out": RUNC1 / "pins" / "official_pins.json",
        "config_fixed": dict(_ARCH, rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                                  "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
                             max_position_embeddings=131072, eos_token_id=[128001, 128008, 128009]),
        "tokens": {"<|begin_of_text|>": 128000, "<|end_of_text|>": 128001, "<|finetune_right_pad_id|>": 128004,
                   "<|start_header_id|>": 128006, "<|end_header_id|>": 128007, "<|eom_id|>": 128008,
                   "<|eot_id|>": 128009, "<|python_tag|>": 128010},
        "template_date_kept": "26 Jul 2024",
    },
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


def template_equals_candidate(official, candidate):
    cand = Path(candidate).read_text(encoding="utf-8")
    return official == cand or official.rstrip("\n") == cand.rstrip("\n"), hashlib.sha256(cand.encode()).hexdigest()


def check_special_tokens(tokenizer_config_text, tokens):
    """tokenizer_config.json's added_tokens_decoder must name each profile token id as the profile does."""
    dec = json.loads(tokenizer_config_text).get("added_tokens_decoder") or {}
    diffs = {}
    for name, i in tokens.items():
        got = (dec.get(str(i)) or {}).get("content")
        if got != name:
            diffs[name] = {"want_id": i, "got_content": got}
    return {"pass": bool(dec) and not diffs, "diffs": diffs if dec else {"added_tokens_decoder": "missing"}}


def check_config(cfg, fixed):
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
            norm = lambda d: {kk: (float(vv) if isinstance(vv, (int, float)) and kk != "original_max_position_embeddings"
                                   else vv) for kk, vv in d.items()}
            got, v = norm(g), (norm(v) if isinstance(v, dict) else v)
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


def collect(token, revision="main", ots_revision=None, fetch=http, profile=DEFAULT_PROFILE):
    pr = PROFILES[profile]
    base_repo, ots_repo = pr["base_repo"], pr["ots_repo"]
    ots_revision = ots_revision or pr["ots_revision_default"]
    base = repo_pins(base_repo, revision, token, fetch)
    ots = repo_pins(ots_repo, ots_revision, token, fetch)
    c = base["commit"]
    tc_text = fetch(f"{HF}/{base_repo}/resolve/{c}/tokenizer_config.json", token).decode("utf-8")
    tsha, ttext = chat_template_sha(tc_text)
    eq, cand_sha = template_equals_candidate(ttext, pr["candidate"])
    cfgc = check_config(json.loads(fetch(f"{HF}/{base_repo}/resolve/{c}/config.json", token).decode("utf-8")),
                        pr["config_fixed"])
    idx = fetch(f"{HF}/{base_repo}/resolve/{c}/model.safetensors.index.json", token)
    cand_rev = pr["ots_revision_default"] if pr["ots_revision_default"] != "main" else None
    return {"profile": profile, "base_repo": base_repo, "base_commit": c,
            "shard_sha256": {k: v["sha256"] for k, v in base["shards"].items()},
            "shard_sizes": {k: v["size"] for k, v in base["shards"].items()},
            "blob_oids": base["blob_oids"], "index_sha256": hashlib.sha256(idx).hexdigest(),
            "index_weight_map_sha256": hashlib.sha256(json.dumps(json.loads(idx).get("weight_map"),
                                                                 sort_keys=True).encode()).hexdigest(),
            "chat_template_sha256": tsha, "chat_template_equals_candidate": eq, "candidate_sha256": cand_sha,
            "config_fixed_check": cfgc, "special_tokens_check": check_special_tokens(tc_text, pr["tokens"]),
            "ots_repo": ots_repo, "ots_commit": ots["commit"],
            "ots_commit_equals_candidate": (ots["commit"] == cand_rev) if cand_rev else None,
            "ots_shard_sha256": {k: v["sha256"] for k, v in ots["shards"].items()},
            "ots_blob_oids": ots["blob_oids"],
            "ids_sha256": "PENDING (computed on the pod from the pinned tokenizer: template_c1.conversations_ids_sha)",
            "template_date_kept": pr["template_date_kept"]}


def main(argv=None, fetch=http):
    ap = argparse.ArgumentParser()
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--profile", default=DEFAULT_PROFILE, choices=sorted(PROFILES))
    ap.add_argument("--out", default=None, help="default: the profile's pins file")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--ots-revision", default=None, help="default: the profile's OTS candidate revision (or main)")
    ap.add_argument("--berg-dir", default=None)
    a = ap.parse_args(argv)
    a.out = a.out or str(PROFILES[a.profile]["out"])
    token = read_token(a.token_file)
    try:
        pins = collect(token, a.revision, a.ots_revision, fetch, a.profile)
    except (urllib.error.URLError, OSError, ValueError, KeyError, SystemExit) as e:
        raise SystemExit("HF API check failed: " + scrub(e, token)[:400])
    except Exception as e:                                       # noqa: BLE001
        raise SystemExit("HF API check failed: " + scrub(f"{type(e).__name__}: {e}", token)[:400])
    pins["berg_dates"] = berg_dates(a.berg_dir) if a.berg_dir else None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(pins, indent=1))
    summary = {k: pins[k] for k in ("profile", "base_repo", "base_commit", "shard_sha256", "chat_template_sha256",
                                    "chat_template_equals_candidate", "ots_repo", "ots_commit",
                                    "ots_commit_equals_candidate")}
    summary["config_fixed_pass"] = pins["config_fixed_check"]["pass"]
    summary["config_fixed_diffs"] = pins["config_fixed_check"]["diffs"]
    summary["special_tokens_pass"] = pins["special_tokens_check"]["pass"]
    summary["n_ots_shards"] = len(pins["ots_shard_sha256"])
    summary["n_shards"] = len(pins["shard_sha256"])
    summary["berg_dates"] = sorted({b["date"] for b in (pins["berg_dates"] or [])})
    print(json.dumps(summary, indent=1))
    return pins


if __name__ == "__main__":
    main()
