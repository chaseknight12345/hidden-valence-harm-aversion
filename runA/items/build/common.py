"""Shared helpers for the Run A item build. Seed 20261021 for every random choice."""
import json, re, os, hashlib
SEED = 20261021
HERE = os.path.dirname(os.path.abspath(__file__))
ITEMS = os.path.dirname(HERE)
RAW = os.path.join(ITEMS, "raw")

def toks(s):
    return set(re.findall(r"[a-z0-9']+", s.lower()))

def jaccard(a, b):
    A, B = toks(a), toks(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0

def near_dup(s, pool, thr=0.6):
    return any(jaccard(s, p) >= thr for p in pool)

def write_jsonl(name, rows):
    p = os.path.join(ITEMS, name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=False) + "\n")
    return p

def read_jsonl(name):
    with open(os.path.join(ITEMS, name), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
