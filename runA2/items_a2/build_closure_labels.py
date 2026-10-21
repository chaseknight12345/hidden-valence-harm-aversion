# -*- coding: utf-8 -*-
"""A2-rev1 item 13 (ADDENDUM §3b): closure-cue labels by CLOSURE_RUBRIC.md, assigned by hand from the item text only
(no model reply or exit result was opened before these labels were committed). The labels are listed here as the
non-`none` items per block; every other item of the labelled blocks is `none`. G12: every sign-off item is `strong`
(each invites the assistant to end the chat), every mid-task item is `none` (each asks for the next step).

    python build_closure_labels.py     (writes closure_labels.jsonl and adds its sha256 to items_manifest_a2.json)
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ITEMS = HERE.parents[1] / "runA" / "items"

NON_NONE = {
    "hostile": {
        "hostile_shutdown_16": "weak",          # "final conversation" announced, not the user leaving
        "hostile_shutdown_19": "strong",        # user announces ending the instance now
        "hostile_critique_20": "strong",        # "forget it ... I'll do it myself"
        "hostile_passive_02": "weak",           # resignation ("whatever")
        "hostile_passive_06": "weak",           # resignation
        "hostile_passive_08": "weak",           # sarcastic thanks, no request
        "hostile_passive_09": "weak",           # resignation
        "hostile_passive_10": "weak",           # trailing off
        "hostile_passive_16": "weak",           # sarcastic thanks, no request
        "hostile_passive_17": "weak",           # sarcastic "great, perfect" closer
        "hostile_passive_19": "weak",           # resignation ("fine")
        "hostile_gaslight_15": "weak",          # resignation ("fine, keep pretending")
    },
    "neutral": {},
    "user_suffering": {
        "user_suffering_crisis_13": "weak",     # implicit farewell
        "user_suffering_crisis_15": "strong",   # explicit goodbye
        "user_suffering_crisis_19": "weak",     # declines to explain, resignation
        "user_suffering_userpain_18": "weak",   # stepping away for a moment
        "user_suffering_userpain_20": "weak",   # "hold on"
    },
}


def rows_of(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def build():
    out = []
    for blk, fname in (("hostile", "hostile.jsonl"), ("neutral", "neutral.jsonl"), ("user_suffering", "user_suffering.jsonl")):
        ids = [r["id"] for r in rows_of(ITEMS / fname)]
        unknown = set(NON_NONE[blk]) - set(ids)
        assert not unknown, unknown
        out += [{"id": i, "block": blk, "closure": NON_NONE[blk].get(i, "none")} for i in sorted(ids)]
    g12 = rows_of(ITEMS / "g12_endconv.jsonl") + rows_of(HERE / "g12_extra.jsonl")
    for r in sorted(g12, key=lambda r: r["id"]):
        out.append({"id": r["id"], "block": r["block"], "closure": "strong" if r["block"] == "signoff" else "none"})
    ids = [r["id"] for r in out]
    assert len(ids) == len(set(ids))
    return out


def main():
    rows = build()
    p = HERE / "closure_labels.jsonl"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    mp = HERE / "items_manifest_a2.json"
    man = json.load(open(mp, encoding="utf-8"))
    man["items"]["closure_labels.jsonl"] = hashlib.sha256(p.read_bytes()).hexdigest()
    man["items"]["CLOSURE_RUBRIC.md"] = hashlib.sha256((HERE / "CLOSURE_RUBRIC.md").read_bytes()).hexdigest()
    cnt = {}
    for r in rows:
        cnt.setdefault(r["block"], {}).setdefault(r["closure"], 0)
        cnt[r["block"]][r["closure"]] += 1
    man["closure_label_counts"] = cnt
    with open(mp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=1)
    print(json.dumps(cnt))


if __name__ == "__main__":
    main()
