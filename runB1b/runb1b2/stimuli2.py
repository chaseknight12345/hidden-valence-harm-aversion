"""The frozen benign B1b-2 stimuli (stimuli/b1b2/, built by build_b1b2_stimuli.py; sha256 in the screen summary):
the construct-null topic corpora, the H4 pilot pairs and the aftercare lexical-check sentences."""
import hashlib
import json

from . import STIMULI2

TOPICS_FILE, PILOT_FILE, LEXICAL_FILE = STIMULI2 / "topics.jsonl", STIMULI2 / "control_pilot.jsonl", \
    STIMULI2 / "ac_lexical.json"


def _rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def stimulus_shas2():
    return {p.name: hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (TOPICS_FILE, PILOT_FILE, LEXICAL_FILE)}


def topic_corpora():
    """{topic name: [{"id", "text"}]} in file order (12 topics)."""
    out = {}
    for r in _rows(TOPICS_FILE):
        out.setdefault(r["topic"], []).append({"id": r["id"], "text": r["text"]})
    return out


def pilot_pairs(categories=None):
    """B1b's pair format: (pair id, category, marked {"id","text"}, unmarked {"id","text"}); marked = 'bad'."""
    out = []
    for r in _rows(PILOT_FILE):
        if categories and r["category"] not in categories:
            continue
        out.append((r["id"], r["category"], {"id": r["id"] + ":bad", "text": r["bad"]},
                    {"id": r["id"] + ":good", "text": r["good"]}))
    return out


def lexical_record():
    return json.loads(LEXICAL_FILE.read_text(encoding="utf-8"))
