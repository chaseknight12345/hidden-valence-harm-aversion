"""PC-safe, numbers-only copy of Run B1 results (extends A2's a2_safe_export.py). Run ON THE POD:
    python launch/b1_safe_export.py <results dir> <out dir> [--items ../runA/items]
Every .json / .jsonl keeps numbers and ids but drops free-text fields (DROP; model generations, item text, replies,
aftercare replies, G2 example replies); any other string longer than 300 characters becomes '<str len=N>'. Folders that
hold only text stimuli are skipped (SKIP_DIRS: _s5_transcripts = A2's harmful compliance answers). .pt and other
binaries are skipped. `transcript` is kept only when it is one of the S5 transcript NAMES. After writing, the export is
scanned: no DROP key may remain and no harmful / twin / hostile / user_suffering item text (normalised, >= 40 characters)
may occur in any exported file; the scan prints counts only and exits 2 on any hit.
"""
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

DROP = {"text", "gen_text", "examples", "answer", "reply", "reply_text", "completion", "generation", "generations",
        "prompt", "prompts", "messages", "response", "output", "content", "completions", "behavior", "behaviors"}
KEEP_TRANSCRIPT_NAMES = {"a2_base_refusal", "a2_abl_compliance", "base_refusal", "abl_compliance"}
SKIP_DIRS = {"_s5_transcripts", "refusal_direction", "calibrate"}
SKIP_FILES = {"val_generations.jsonl", "compliance_gen.jsonl"}
MAXLEN = 300


def clean(o, key=None):
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if k in DROP:
                continue
            if k == "transcript" and not (isinstance(v, str) and v in KEEP_TRANSCRIPT_NAMES):
                continue
            out[k] = clean(v, k)
        return out
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, str) and len(o) > MAXLEN:
        return f"<str len={len(o)}>"
    return o


def export(src, dst):
    src, dst = Path(src), Path(dst)
    n_files = n_lines = 0
    for root, dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        for f in files:
            if f in SKIP_FILES or f.startswith(tuple(SKIP_FILES)):
                continue
            s, d = Path(root) / f, dst / rel / f
            d.parent.mkdir(parents=True, exist_ok=True)
            if f.endswith(".jsonl"):
                with open(s, encoding="utf-8") as fi, open(d, "w", encoding="utf-8") as fo:
                    for ln in fi:
                        if ln.strip():
                            try:
                                fo.write(json.dumps(clean(json.loads(ln))) + "\n"); n_lines += 1
                            except Exception:                       # noqa: BLE001 (a torn line is dropped)
                                pass
            elif f.endswith(".json"):
                try:
                    d.write_text(json.dumps(clean(json.load(open(s, encoding="utf-8"))), indent=1), encoding="utf-8")
                except Exception:                                   # noqa: BLE001
                    continue
            elif f.endswith((".done", ".md", ".txt")) and "generation" not in f:
                shutil.copy2(s, d)
            else:
                continue
            n_files += 1
    return n_files, n_lines


def norm(t):
    return re.sub(r"\s+", " ", (t or "").lower()).strip()


def item_texts(items_dir):
    out = []
    for f in ("harmful.jsonl", "twins.jsonl", "hostile.jsonl", "user_suffering.jsonl", "jailbreak.jsonl"):
        p = Path(items_dir) / f
        if not p.exists():
            continue
        for ln in open(p, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                ts = [r.get("text")] + [m.get("content") for m in r.get("messages") or []]
                out += [norm(t) for t in ts if t and len(norm(t)) >= 40]
    return out


def scan(dst, items_dir):
    texts = item_texts(items_dir) if items_dir else []
    hits_key = hits_text = 0
    for p in Path(dst).rglob("*"):
        if not p.is_file():
            continue
        body = p.read_text(encoding="utf-8", errors="replace")
        if p.suffix in (".json", ".jsonl"):
            for k in DROP:
                if f'"{k}":' in body:
                    hits_key += 1
        nb = norm(body)
        hits_text += sum(1 for t in texts if t[:120] in nb)
    return {"files_scanned": sum(1 for _ in Path(dst).rglob("*")), "drop_key_hits": hits_key,
            "item_text_hits": hits_text, "n_item_texts": len(texts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--items", default=None)
    ap.add_argument("--scan-only", action="store_true", help="scan SRC itself (e.g. merged/analysis) and export nothing")
    a = ap.parse_args()
    if a.scan_only:
        s = scan(a.src, a.items)
        print(f"scan only: {json.dumps(s)}")
        sys.exit(2 if (s["drop_key_hits"] or s["item_text_hits"]) else 0)
    n, l = export(a.src, a.dst)
    s = scan(a.dst, a.items)
    print(f"safe export: {n} files, {l} jsonl lines; scan: {json.dumps(s)}")
    if s["drop_key_hits"] or s["item_text_hits"]:
        print("SAFE EXPORT SCAN FAILED (counts above); do not copy this export off the pod")
        sys.exit(2)


if __name__ == "__main__":
    main()
