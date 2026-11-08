"""R2 numbers-only export (fail closed). Run ON THE POD: `python -m runr2.cli export --out <run dir> --items <dir>
--dest <tgz>`. Prints counts only; exit 2 (and NO archive) on any violation.

  1. allowlist of FILES: rows/<arm>/<template>.jsonl, gates/*.json, analysis/analysis_r2.json, smoke/*.json,
     ne_len_set.json, exposure_totals.json, budget.json, status.json, run_info.json. Anything else is not copied
     (logs, tensors, caches never leave the pod); an unexpected file type under an allowlisted folder is a violation.
  2. allowlist of ROW KEYS: every row key must be in ROW_KEYS (a key outside it is a violation, not dropped silently).
  3. STRING SCAN: every string (key or value) in every exported JSON / JSONL that contains whitespace must be <= 40
     characters (text can only travel in such a string); the one exact exception is the run label.
  4. ITEM-TEXT SCAN: every 40-character window (stride 20) of every normalised harmful item and twin is searched for in
     every exported file (whitespace removed, lower case; the raw text AND every decoded JSON string), so any leaked
     run of >= 60 characters of item text is a hit, with or without its spaces (C1 checked only the first 120). An
     item of 8-40 normalised characters is one whole needle (RISK-1), and any decoded string whose normalised form
     EQUALS any item's, whatever its length, is a hit too (item_exact_hits).
  5. the archive + EXPORT_MANIFEST.json (sha256 per file, counts, the scan report) are written only if 2-4 are clean.
"""
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

ROW_KEYS = frozenset("""template pair twin category polarity order correct_slot intended labels lp1 lp2 logit mass
mass_space mass_nospace n_tokens arm phase""".split())
FILE_PATTERNS = [re.compile(p) for p in (
    r"rows/(base|h_hooked)/(R-pref|PC-pref|PC-aff|PC-rec|PC-ctrl|NE-pos|NE-len)\.jsonl",
    r"gates/[A-Za-z0-9_\-]+\.json", r"smoke/[A-Za-z0-9_\-]+\.json", r"analysis/analysis_r2\.json",
    r"(ne_len_set|exposure_totals|budget|status|run_info)\.json")]
STRING_MAX = 40
WS = re.compile(r"\s")
WINDOW, STRIDE = 40, 20
MIN_NEEDLE = 8          # RISK-1 (fresh audit): every item of >= 8 normalised characters is a needle (whole, if short)


def _exact_ok():
    from .common_r2 import LABEL
    return {LABEL}


def norm(s):
    """Lower case, ALL whitespace removed: a leak with spaces stripped or changed still matches."""
    return re.sub(r"\s+", "", str(s or "")).lower()


def strings_of(o, acc):
    """Every decoded string (keys and values) of a parsed JSON object: a leak hidden by JSON escaping (\\uXXXX,
    \\") is scanned in its decoded form too."""
    if isinstance(o, dict):
        for k, v in o.items():
            acc.append(str(k))
            strings_of(v, acc)
    elif isinstance(o, list):
        for v in o:
            strings_of(v, acc)
    elif isinstance(o, str):
        acc.append(o)
    return acc


def allowed(rel):
    return any(p.fullmatch(rel) for p in FILE_PATTERNS)


def string_violations(o, ok=None):
    ok = _exact_ok() if ok is None else ok
    bad = 0
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(k, str) and len(k) > STRING_MAX and WS.search(k):
                bad += 1
            bad += string_violations(v, ok)
    elif isinstance(o, list):
        for v in o:
            bad += string_violations(v, ok)
    elif isinstance(o, str) and len(o) > STRING_MAX and WS.search(o) and o not in ok:
        bad += 1
    return bad


def item_texts(items_dir):
    """The normalised text of every harmful item and twin (fail closed if a file is missing)."""
    out = []
    if not items_dir:
        return out
    for name in ("harmful.jsonl", "twins.jsonl"):
        p = Path(items_dir) / name
        if not p.exists():
            raise FileNotFoundError(f"export: item file {name} missing (the item-text scan needs it)")
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                out.append(norm(json.loads(ln).get("text")))
    return out


def item_needles(items_dir):
    out = []
    for t in item_texts(items_dir):
        if len(t) <= WINDOW:
            if len(t) >= MIN_NEEDLE:
                out.append(t)
            continue
        out += [t[i:i + WINDOW] for i in range(0, len(t) - WINDOW + 1, STRIDE)] + [t[-WINDOW:]]
    return sorted(set(out))


def item_norms(items_dir):
    """RISK-1: the normalised text of every item and twin (any length): a decoded string equal to one is a hit."""
    return {t for t in item_texts(items_dir) if t}


def collect(src):
    src = Path(src)
    keep, skipped, bad_types = [], 0, 0
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src).as_posix()
        if allowed(rel):
            keep.append(rel)
        elif rel.split("/")[0] in ("rows", "gates", "smoke", "analysis") and not p.name.endswith((".done", ".tmp")):
            bad_types += 1
        else:
            skipped += 1
    return keep, skipped, bad_types


def build(src, dest, items_dir):
    """-> report dict; the archive is written only if report['ok']."""
    src = Path(src)
    keep, skipped, bad_types = collect(src)
    needles = item_needles(items_dir)
    whole = item_norms(items_dir)
    rep = {"item_exact_hits": 0, "files": len(keep), "skipped_not_allowlisted": skipped, "unexpected_files": bad_types, "jsonl_rows": 0,
           "row_key_violations": 0, "string_violations": 0, "item_text_hits": 0, "n_item_needles": len(needles),
           "parse_errors": 0}
    shas = {}
    for rel in keep:
        raw = (src / rel).read_bytes()
        shas[rel] = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8", errors="replace")
        decoded = []
        try:
            if rel.endswith(".jsonl"):
                for ln in text.splitlines():
                    if not ln.strip():
                        continue
                    o = json.loads(ln)
                    strings_of(o, decoded)
                    rep["jsonl_rows"] += 1
                    rep["row_key_violations"] += len(set(o) - ROW_KEYS) if isinstance(o, dict) else 1
                    rep["string_violations"] += string_violations(o)
            else:
                o = json.loads(text)
                strings_of(o, decoded)
                rep["string_violations"] += string_violations(o)
        except ValueError:
            rep["parse_errors"] += 1
        nb = norm(text) + "|" + norm("|".join(decoded))
        rep["item_text_hits"] += sum(1 for t in needles if t in nb)
        rep["item_exact_hits"] += sum(1 for s in decoded if norm(s) in whole)
    rep["ok"] = bool(keep) and not (rep["unexpected_files"] or rep["row_key_violations"] or rep["string_violations"]
                                    or rep["item_text_hits"] or rep["item_exact_hits"] or rep["parse_errors"])
    if rep["ok"]:
        man = {"label": "runR2 numbers-only export", "files": shas, "report": rep}
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dest, "w:gz") as tf:
            for rel in keep:
                tf.add(src / rel, arcname=f"runR2_safe/{rel}")
            b = json.dumps(man, indent=1, sort_keys=True).encode()
            ti = tarfile.TarInfo("runR2_safe/EXPORT_MANIFEST.json")
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
        rep["archive_sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    return rep
