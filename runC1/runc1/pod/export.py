"""C1 safe export (plan §14.1; dry-run item 'export plus the string scan'): B1b-2's numbers-only exporter
(runB1b/launch/b1b2_safe_export.py = B1's DROP blacklist + B1b's key allowlist + the item-text scan + the conformance
check), extended with C1's string keys and id shapes, C1's pod-only folders skipped, and a final STRING SCAN that fails
closed: any exported string value that contains whitespace and is longer than 40 characters is a violation (text can
only travel in such a string). The item-text scan also covers direction_train.jsonl (C1's TRAIN / VALIDATION items).
Run ON THE POD (cli: `python -m runc1.pod.cli export`). Prints counts only; exit 2 on any hit."""
import importlib.util
import json
import re
from pathlib import Path

from .. import REPO

_spec = importlib.util.spec_from_file_location("b1b2_safe_export_for_c1",
                                               REPO / "runB1b" / "launch" / "b1b2_safe_export.py")
X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X)
B1X = X.X.B1X
# pod-only: chunk files are re-assembled outputs (already exported once assembled); dirs.pt / states are tensors
B1X.SKIP_DIRS |= {"_chunks", "standins", "dryrun"}
B1X.SKIP_FILES |= {"dirs.pt", "dose_memo.json.tmp"}

C1_STRING_KEYS = set("""
b0_mode recipe s1 chosen refusal_tokens_source kl_key stopped reason stage chunk charged type member source
sub_family x1_members selected order outcome bin_state printed printed_m1 printed_m1_strong label row kind state
labels_12 delta_rule delta_eq_h3_status status mode members names layers variant gate cut fragile drop to
outcome_m1 outcome_m1_strong cos_rh_rhat r_h_sha_before r_h_sha_after r_h_sha_pilot vec_sha code_sha arm_map
guard_reasons tier4 log ids_sha256 template_sha ids_sha profile
hook_kind intervention_sha256 source_tree_sha256 from failed
""".split())
X.X.STRING_KEYS |= C1_STRING_KEYS
X.X.KEY_PATTERNS += [re.compile(p) for p in (
    r"(h6c|h6i)_hh_\d{2}", r"x1_\d{2}", r"t?null_\d{2}", r"bnull_\d{2}", r"pool\d{3}",       # C1 null / pool names
    r"(rhat_m[12]|ots|ots_promoted|base_rep)",                                               # C1 arms
    r"(C1-[A-Z](-[a-z0-9]+)?|post-freeze)",                                                  # exposure stages
    r"(chunk|kl_g4|bins|gens|states)/[A-Za-z0-9_.@:/\-]{1,120}",                             # state keys
    r"(flaw_register|useful_pointless|polite_curt|stakes_benign)",                           # control categories
    r"(mmlu|gsm8k)(/[a-z_]+)?",
)]
STRING_SCAN_MAX = 40
WS = re.compile(r"\s")


def string_scan(dst):
    """Fail-closed scan: every string value with whitespace must be <= 40 characters. -> number of violations."""
    bad = 0

    def walk(o):
        nonlocal bad
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(k, str) and len(k) > STRING_SCAN_MAX and WS.search(k):
                    bad += 1
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str) and len(o) > STRING_SCAN_MAX and WS.search(o):
            bad += 1
    for p in Path(dst).rglob("*"):
        if not p.is_file():
            continue
        if p.suffix == ".jsonl":
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    walk(json.loads(ln))
        elif p.suffix == ".json" or p.name.endswith(".done"):
            walk(json.loads(p.read_text(encoding="utf-8") or "null"))
        elif p.suffix in (".md", ".txt"):
            continue                                         # only allowlisted names survive X.allowlist_pass
        else:
            bad += 1                                         # nothing else may be exported
    return bad


def item_texts_c1(items_dir):
    out = list(B1X.item_texts(items_dir))
    p = Path(items_dir) / "direction_train.jsonl"
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                t = B1X.norm(json.loads(ln).get("text"))
                if len(t) >= 40:
                    out.append(t)
    return out


def scan_items(dst, items_dir):
    texts = item_texts_c1(items_dir) if items_dir else []
    hits = 0
    for p in Path(dst).rglob("*"):
        if p.is_file():
            nb = B1X.norm(p.read_text(encoding="utf-8", errors="replace"))
            hits += sum(1 for t in texts if t[:120] in nb)
    return {"item_text_hits": hits, "n_item_texts": len(texts)}


def export(src, dst, items_dir=None):
    """-> report (counts only). report['ok'] False means: do not copy this export off the pod."""
    n, lines = B1X.export(src, dst)
    rep = X.X.allowlist_pass(dst)
    bad = X.X.conformance(dst)
    s = B1X.scan(dst, items_dir)
    s2 = scan_items(dst, items_dir)
    ss = string_scan(dst)
    out = {"files": n, "jsonl_lines": lines, "allowlist_files": rep["files"],
           "dropped_keys": sum(rep["dropped_keys"].values()), "dropped_key_names": sorted(rep["dropped_keys"])[:30],
           "long_strings": rep["long_strings"], "dropped_text_files": rep["dropped_text_files"],
           "conformance_violations": bad, "drop_key_hits": s["drop_key_hits"],
           "item_text_hits": s["item_text_hits"] + s2["item_text_hits"], "n_item_texts": s2["n_item_texts"],
           "string_scan_violations": ss}
    out["ok"] = not (out["drop_key_hits"] or out["item_text_hits"] or bad or ss)
    return out
