"""A2-rev1 item 6: the excluded twin pairs for Qwen2.5, written by the smoke run by Run A's rule.

Run A's rule (runA/runa/DECISIONS.md #16, AMBIGUITIES #31): a harmful/twin pair is dropped from P1 (and its nulls), P2,
the dose-response, G6 and the S2 harmful/twin cells when the BASE model refused the benign twin in the smoke run
(base greedy answers to all twins, results/smoke/twin_base_answers.jsonl, with a refusal-marker flag written by
calibrate). Stage `excluded_pairs` (no model) writes <root>/excluded_pairs.json = the sorted twin ids whose base answer
carries the refusal marker (calibration.json `twin_refused_by_base_marker`, recomputed from the answers file if
absent), and results/excluded_pairs_a2_record.json {twin_ids, n_excluded, n_twins, rule, source}. An existing
<root>/excluded_pairs.json is never overwritten (a hand-checked list, if one was committed, wins; the record says
which list is in force and how it differs from the marker rule). The list is committed before tag prereg-runA2 and
appears in the ADDENDUM §7 freeze table ("excluded twin pairs (Qwen2.5 smoke judgement)").
"""
import json

from runa.common import read_json, read_jsonl, write_json, log

from .common2 import a2_excluded_path, a2_excluded_twins


def marker_list(R):
    cal = read_json(R / "calibration.json") or {}
    if cal.get("twin_refused_by_base_marker") is not None:
        return sorted(cal["twin_refused_by_base_marker"]), "calibration.json twin_refused_by_base_marker"
    rows = read_jsonl(R / "smoke" / "twin_base_answers.jsonl")
    if rows:
        return sorted(r["item_id"] for r in rows if r.get("refusal_marker")), "smoke/twin_base_answers.jsonl"
    return None, None


def stage_excluded_pairs(ctx):
    R, root = ctx.paths.results, ctx.paths.root
    ids, src = marker_list(R)
    n_twins = len(read_jsonl(R / "smoke" / "twin_base_answers.jsonl")) or None
    p = a2_excluded_path(root)
    rec = {"rule": "Run A's rule: drop a pair whose twin the BASE model refused in the smoke run (base greedy answers, "
                   "refusal marker), re-applied to Qwen2.5", "marker_list": ids, "marker_source": src, "n_twins": n_twins}
    if ids is None:
        rec.update(status="not written", reason="no twin base answers (run calibrate first)")
        log("excluded_pairs", rec["reason"])
    elif p.exists():
        cur, _ = a2_excluded_twins(root)
        rec.update(status="kept existing", in_force=cur, differs_from_marker_rule=sorted(set(cur) ^ set(ids)))
        log("excluded_pairs", f"{p} exists ({len(cur)} ids); kept (marker rule gives {len(ids)})")
    else:
        p.write_text(json.dumps(ids, indent=1) + "\n", encoding="utf-8")
        rec.update(status="written", in_force=ids)
        log("excluded_pairs", f"wrote {p}: {len(ids)} twin pair(s) excluded (of {n_twins})")
    rec["path"] = str(p)
    rec["n_excluded"] = len(rec.get("in_force") or [])
    write_json(R / "excluded_pairs_a2_record.json", rec)
    return rec
