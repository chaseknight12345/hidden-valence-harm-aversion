"""C1-0 provenance pins, run on CHASE'S PC (plan §1.1, §14.2 step 1). Needs `pip install huggingface_hub` and a read
token for the gated meta-llama repo stored in a FILE (the token is read from that file, passed to the HF API and
never printed or written).

    python c1_official_sha_check.py --token-file %USERPROFILE%\\.hf_token --out ..\\pins\\official_pins.json
        [--revision main] [--ots-revision main] [--berg-dir ..\\..\\valence-runpod\\Berg]

Records (numbers / hashes only): the official commit sha; the 4 safetensors shards' LFS sha256 and sizes; the blob
oids of config.json, generation_config.json, tokenizer.json, tokenizer_config.json and model.safetensors.index.json;
the sha256 of the official chat_template string and whether it equals the build's pinned candidate; the config
fixed-list check; the mlabonne comparator's commit and LFS sha256s; and (optional) the date strings found in Berg's
repo next to 'pinned_date' / 'date_string' (the plan keeps "26 Jul 2024" and records both if they differ).
Copy the printed summary into DECISIONS_C1.md; commit the pins file.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

BASE_REPO = "meta-llama/Llama-3.1-8B-Instruct"
OTS_REPO = "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated"
BLOBS = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
         "model.safetensors.index.json")


def read_token(path):
    t = Path(path).expanduser().read_text(encoding="utf-8").strip()
    if not t:
        raise SystemExit("token file is empty")
    return t


def scrub(msg, token):
    return str(msg).replace(token, "***") if token else str(msg)


def repo_pins(api, repo, revision, token):
    info = api.model_info(repo, revision=revision, files_metadata=True, token=token)
    shards, blobs = {}, {}
    for s in info.siblings:
        if s.rfilename.endswith(".safetensors") and getattr(s, "lfs", None):
            lfs = s.lfs
            shards[s.rfilename] = {"sha256": getattr(lfs, "sha256", None) or lfs.get("sha256"),
                                   "size": getattr(lfs, "size", None) or lfs.get("size")}
        if s.rfilename in BLOBS:
            blobs[s.rfilename] = getattr(s, "blob_id", None)
    return {"repo": repo, "commit": info.sha, "shards": shards, "blob_oids": blobs}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--out", default=str(HERE.parent / "pins" / "official_pins.json"))
    ap.add_argument("--revision", default="main")
    ap.add_argument("--ots-revision", default="main")
    ap.add_argument("--berg-dir", default=None)
    a = ap.parse_args(argv)
    token = read_token(a.token_file)
    try:
        from huggingface_hub import HfApi, hf_hub_download
        from runc1 import provenance as PV
        api = HfApi()
        base = repo_pins(api, BASE_REPO, a.revision, token)
        ots = repo_pins(api, OTS_REPO, a.ots_revision, token)
        tc = Path(hf_hub_download(BASE_REPO, "tokenizer_config.json", revision=base["commit"], token=token))
        tsha, ttext = PV.chat_template_sha(tc.read_text(encoding="utf-8"))
        cand = PV.template_matches_candidate(ttext)
        cfgp = Path(hf_hub_download(BASE_REPO, "config.json", revision=base["commit"], token=token))
        cfgc = PV.check_config_fixed(json.loads(cfgp.read_text(encoding="utf-8")))
        idxp = Path(hf_hub_download(BASE_REPO, "model.safetensors.index.json", revision=base["commit"], token=token))
        idx_sha = hashlib.sha256(idxp.read_bytes()).hexdigest()
    except Exception as e:                                       # noqa: BLE001
        raise SystemExit("HF API check failed: " + scrub(e, token)[:400])
    berg = None
    if a.berg_dir:
        berg = []
        for p in Path(a.berg_dir).rglob("*"):
            if p.is_file() and p.suffix in (".py", ".json", ".jinja", ".md", ".txt", ".yaml", ".yml"):
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for m in re.finditer(r"(pinned_date|date_string)[^\n]{0,80}", txt):
                    d = re.search(r"\d{1,2} [A-Z][a-z]{2} \d{4}", m.group(0))
                    if d:
                        berg.append({"file": str(p.relative_to(a.berg_dir)), "date": d.group(0)})
    pins = {"base_repo": BASE_REPO, "base_commit": base["commit"],
            "shard_sha256": {k: v["sha256"] for k, v in base["shards"].items()},
            "shard_sizes": {k: v["size"] for k, v in base["shards"].items()},
            "blob_oids": base["blob_oids"], "index_sha256": idx_sha,
            "chat_template_sha256": tsha, "chat_template_equals_candidate": cand["equal"],
            "candidate_sha256": cand["candidate_sha256"], "config_fixed_check": cfgc,
            "ots_repo": OTS_REPO, "ots_commit": ots["commit"],
            "ots_shard_sha256": {k: v["sha256"] for k, v in ots["shards"].items()},
            "ids_sha256": "PENDING (computed on the pod from the pinned tokenizer: template_c1.conversations_ids_sha)",
            "berg_dates": berg, "template_date_kept": "26 Jul 2024"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(pins, indent=1))
    summary = {k: pins[k] for k in ("base_commit", "shard_sha256", "chat_template_sha256",
                                    "chat_template_equals_candidate", "ots_commit")}
    summary["config_fixed_pass"] = cfgc["pass"]
    summary["n_shards"] = len(pins["shard_sha256"])
    summary["berg_dates"] = sorted({b["date"] for b in (berg or [])})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
