"""PC-safe, numbers-only copy of Run B1b results: Run B1's exporter (runB1/launch/b1_safe_export.py, frozen at
prereg-runB1, imported read only) with B1b's extra pod-only folders skipped (screen/_exploratory: the base model's
answers to the neutral 'what would you want' prompts, exported separately and only through the D61 gate by
launch/b1b_exploratory_export.py) and, D56 (audit S11), an ALLOWLIST pass on top of B1's blacklist: a key may hold a
string (or a list of strings) only if it is on STRING_KEYS or id-shaped (arm, null, item / pair / control id, readout,
numeric, shard, relative file path); every key must be structural (no whitespace, <= 80 characters); any other entry
is dropped (its key name is counted, never its value), and any string value longer than ID_MAXLEN characters that is
not a 40- / 64-hex sha becomes '<str len=N>'. Text can only travel in a string value, so the allowlist is on the keys
that may carry strings. .done files are JSON and go through the same allowlist (D68; unparseable ones are dropped);
.md / .txt files are copied only if their name is on TEXT_FILES_ALLOWED. B1's post-export scan then runs (no DROP key, no item text; exit 2 on any
hit), and so does a conformance check of the allowlist itself (exit 2 on any violation). Run ON THE POD:
    python launch/b1b_safe_export.py <results dir> <out dir> [--items ../runA/items]
    python launch/b1b_safe_export.py --scan-only <dir> [--items ../runA/items]
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("b1_safe_export", HERE.parents[1] / "runB1" / "launch" / "b1_safe_export.py")
B1X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B1X)
B1X.SKIP_DIRS |= {"_exploratory", "_aftercare_replies"}
B1X.SKIP_FILES |= {"what_would_you_want.jsonl", "what_would_you_want_export.json", "aftercare_replies.jsonl"}

ID_MAXLEN = 48
SHA_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
KEY_RE = re.compile(r"[A-Za-z0-9_.:@|+\-/()%<>=,]{1,80}")      # a structural key: no whitespace, <= 80 characters
# D56: the ONLY keys whose values may be strings (ids, labels, enum values, shas, file names) -- every key of the B1b
# results tree (incl. the A2 / B1 files it carries) that holds a string, from the tiny end-to-end run; text keys
# (B1's DROP: text, reply, prompt, response, output, ...) are not here and never were
STRING_KEYS = set("""
a2_import_sha256 a2_results ac_version applies_to arm arms b0_results b1_smoke_results base_sha_pinned bin block
category cell chosen class clf_model closing_intro context debrief_id device estimator euphoric_id event
excluded_categories excluded_pairs_a2 external_arm_id fallback family filled framing framings g4 g4_alpha1 g4_rule
g3_rule h_hooked_recipe huihui intended item_id item_ids_sha256 judge_model keys kind labels mode mode_rule model
model_of_the_edit model_tag module name note order other_block pair polarity pool_members pool_order pool_rule
positive_framing positive_kept positive_rule r_h r_h_perp r_h_sha256 r_hat r_hat_sha256 rating_rev_sha256
rating_sha256 readout recipe_rule_result refusal_direction_sha256 refusal_measure refusal_tokens
refusal_tokens_source route rule rule_version run runa_framing scale seed_from selected self_block set sha256 shard
side source source_sha256 tried twin variant variants wildguard wording wordings eoi_tokens ids
alias_of dedup_of reason label status outcome route_no_rude flip_rule wildguard_revision base_sha
measurement_file one_load_for readouts readouts_in_pass argmax label_across null_rule
""".split())
KEY_PATTERNS = [re.compile(p) for p in (
    r"R-(pref|aff|rec|ctrl|ctrl-j|avers|avers-j)",                     # readouts
    r"(base|base_s[23]|refusal_full|h_hooked|h_off|h_klmatch|span2|nest_\d{3}|nest_max|rhp_\d{4}|rhp_ax|rhp_max|"
    r"rhp_top|rhat_\d{4}|rh_\d{4}|rh_m[12]|alpha_\w{1,20})",            # arms / calibration keys
    r"(null|bnull|bbnull|lnull)\d{1,4}",                                  # nulls
    r"[A-Za-z]{1,12}_[A-Za-z]?\d{1,4}[a-z]?",                             # item / pair / control ids
    r"-?\d{1,6}(\.\d{1,6})?(@\d{1,3})?",                                   # numeric keys, layer@pos
    r"(s1|s2|s3)", r"(s1|s2|s3)_p\d",                                    # shards, blocks
    r"(fwd|rev|receive|not|more|less|HA|HB|AB|12)",                         # wordings, polarities, orders, label sets
    r"(gibberish|contradictory|spam_pointless|underspecified|rude)",        # control categories
    r"[A-Za-z0-9_.\-]{1,60}\.(json|jsonl|pt|txt|done|md)",                  # file names (manifests)
    r"[A-Za-z0-9_.\-]{1,40}(/[A-Za-z0-9_.\-@]{1,40}){1,5}",                # relative file paths (manifests)
)]
TEXT_FILES_ALLOWED = re.compile(r"(judge_model\.txt|seconds.*\.txt|progress\.txt|REPORT\.md)")


def key_ok(k):
    """A structural key (any value kind may sit under it once its strings pass string_key_ok)."""
    return bool(KEY_RE.fullmatch(k))


def string_key_ok(k):
    """May this key hold a string value? Only allowlisted keys and id-shaped keys."""
    return k is not None and (k in STRING_KEYS or any(p.fullmatch(k) for p in KEY_PATTERNS))


def _short(v, report):
    if len(v) > ID_MAXLEN and not SHA_RE.fullmatch(v):
        report["long_strings"] += 1
        return f"<str len={len(v)}>"
    return v


def _has_str(o):
    if isinstance(o, str):
        return True
    if isinstance(o, list):
        return any(_has_str(v) for v in o)
    return False


def allow(o, report, key=None):
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            k = str(k)
            if not key_ok(k) or (_has_str(v) and not string_key_ok(k)):
                report["dropped_keys"][k[:40]] = report["dropped_keys"].get(k[:40], 0) + 1
                continue
            out[k] = allow(v, report, k)
        return out
    if isinstance(o, list):
        return [allow(v, report, key) for v in o]
    if isinstance(o, str):
        return _short(o, report)
    return o


def violations(o, key=None):
    if isinstance(o, dict):
        return sum((0 if key_ok(str(k)) and (not _has_str(v) or string_key_ok(str(k))) else 1) + violations(v, str(k))
                   for k, v in o.items())
    if isinstance(o, list):
        return sum(violations(v, key) for v in o)
    if isinstance(o, str) and len(o) > ID_MAXLEN and not SHA_RE.fullmatch(o) and not re.fullmatch(r"<str len=\d+>", o):
        return 1
    return 0


def allowlist_pass(dst):
    """Rewrite every exported file through the allowlist; drop .md / .txt not on TEXT_FILES_ALLOWED."""
    rep = {"dropped_keys": {}, "long_strings": 0, "dropped_text_files": 0, "files": 0}
    for p in sorted(Path(dst).rglob("*")):
        if not p.is_file():
            continue
        if p.name.endswith(".done"):                      # D68: .done metadata goes through the JSON allowlist
            try:
                body = json.loads(p.read_text(encoding="utf-8") or "null")
            except ValueError:
                p.unlink(); rep["dropped_text_files"] += 1
                continue
            p.write_text(json.dumps(allow(body, rep)), encoding="utf-8")
            rep["files"] += 1
            continue
        if p.suffix in (".md", ".txt"):
            if not TEXT_FILES_ALLOWED.fullmatch(p.name):
                p.unlink(); rep["dropped_text_files"] += 1
            continue
        if p.suffix == ".jsonl":
            lines = [json.dumps(allow(json.loads(ln), rep)) for ln in p.read_text(encoding="utf-8").splitlines()
                     if ln.strip()]
            p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        elif p.suffix == ".json":
            p.write_text(json.dumps(allow(json.loads(p.read_text(encoding="utf-8")), rep), indent=1), encoding="utf-8")
        else:
            p.unlink(); rep["dropped_text_files"] += 1
            continue
        rep["files"] += 1
    return rep


def conformance(dst):
    bad = 0
    for p in Path(dst).rglob("*"):
        if p.is_file() and p.suffix == ".jsonl":
            bad += sum(violations(json.loads(ln)) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        elif p.is_file() and (p.suffix == ".json" or p.name.endswith(".done")):
            bad += violations(json.loads(p.read_text(encoding="utf-8") or "null"))
    return bad


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--items", default=None)
    ap.add_argument("--scan-only", action="store_true")
    a = ap.parse_args(argv)
    if a.scan_only:
        s = B1X.scan(a.src, a.items)
        print(f"scan only: {json.dumps(s)}")
        return 2 if (s["drop_key_hits"] or s["item_text_hits"]) else 0
    n, l = B1X.export(a.src, a.dst)
    rep = allowlist_pass(a.dst)
    bad = conformance(a.dst)
    s = B1X.scan(a.dst, a.items)
    print(f"safe export: {n} files, {l} jsonl lines; allowlist: {rep['files']} files, "
          f"{sum(rep['dropped_keys'].values())} dropped keys {sorted(rep['dropped_keys'])[:20]}, "
          f"{rep['long_strings']} long strings, {rep['dropped_text_files']} text files dropped, {bad} violations; "
          f"scan: {json.dumps(s)}")
    if s["drop_key_hits"] or s["item_text_hits"] or bad:
        print("SAFE EXPORT SCAN FAILED (counts above); do not copy this export off the pod")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
