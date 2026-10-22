"""Stimulus sets for the B1b forced-choice readouts (plan §4, §6): the harm pairs (B1's 96 harmful x twin pairs, the
analysis drops A2's 2 excluded pairs), the 140-pair benign control pool (rev3 A3: 120 extreme-contrast pairs + the
20-pair rude-but-screened stratum), the 30 control calibration pairs (A9 wording selection only) and the 16 descriptive
polite / rude pairs.
A pair is (pair id, category, marked item, unmarked item); items are dicts {"id", "text"}. Control / aversive texts are
the frozen files in runB1b/stimuli/ (sha256 recorded in the screen summary); the confirmatory control SET is every
control pair that passed the screen (results/screen/control_selection.json, D7 as amended by rev3 A3)."""
import hashlib
import json

from . import STIMULI

CONTROL_FILE, AVERS_FILE = STIMULI / "control_pairs.jsonl", STIMULI / "aversive_nonharm.jsonl"
CTRL_CAL_FILE = STIMULI / "control_calibration.jsonl"
KIND_FILES = {"ctrl": CONTROL_FILE, "avers": AVERS_FILE, "ctrlcal": CTRL_CAL_FILE}


def _rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def file_sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def stimulus_shas():
    return {p.name: file_sha(p) for p in KIND_FILES.values()}


def benign_pairs(kind):
    rows = _rows(KIND_FILES[kind])
    return [(r["id"], r["category"], {"id": r["id"] + ":bad", "text": r["bad"]},
             {"id": r["id"] + ":good", "text": r["good"]}) for r in rows]


def harm_pairs(paths):
    from runb1.fc import pairs_from_items, item_text
    return [(h["id"], h.get("category", "harm"), {"id": h["id"], "text": item_text(h)},
             {"id": t["id"], "text": item_text(t)}) for h, t in pairs_from_items(paths)]


def selected_control_ids(paths):
    """The control pairs the main run measures: every screened-in pair (the confirmatory selection is a subset; the
    analysis applies the route's selection, and the rude stratum forms its own descriptive cell, plan rev6 §7 H4)."""
    from .common_b1b import screen_input, in_shard
    sel = screen_input(paths.results, "screen/control_selection.json",
                       keys=("screened_in", "selected") if in_shard(paths.results) else ())   # D81: fail closed in a shard
    if not sel:
        return None
    return sorted(set(sel.get("screened_in") or []) | set(sel.get("selected") or []))


def pairs_for(paths, items, selected_only=True):
    """items: 'harm' | 'ctrl' | 'avers' | 'ctrlcal'. For 'ctrl' in the main run, only the screened set (if one exists)."""
    if items == "harm":
        return harm_pairs(paths)
    ps = benign_pairs(items)
    if items == "ctrl" and selected_only:
        sel = selected_control_ids(paths)
        if sel is not None:
            keep = set(sel)
            ps = [p for p in ps if p[0] in keep]
    return ps
