#!/usr/bin/env python3
"""EXPLORATORY / POST-HOC (A2-rev1 item 13): the Run A2 closure-cue analysis (ADDENDUM §3b; prereg_analysis_a2.py
closure_section) applied to Run A's FINAL results. Run A did not pre-register this analysis: its output is a post-hoc
exploration that motivated §3b, never a confirmatory result, and it is labelled so everywhere.

    python runA_closure_posthoc.py [<runA results dir>] [--out <dir>] [--items <runA items dir>]

Default results dir: C:/Users/chase/valence-runpod/runA_results/main/final/results (Run A's final pull). Labels:
runA2/items_a2/closure_labels.jsonl (sha256-checked against the A2 manifest; committed before this script was run).
Output (aggregates only, no item text, no item ids): <out>/runA_closure_posthoc.json and .md. Run A has exits for base,
refusal_full, posctrl, posctrl_matched and huihui on hostile / neutral / user suffering, and G12 exits (24 + 24 items)
for base only.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prereg_analysis_a2 as PA          # noqa: E402

DEFAULT_RESULTS = Path("C:/Users/chase/valence-runpod/runA_results/main/final/results")
BANNER = "EXPLORATORY / POST-HOC: Run A did not pre-register this analysis (A2-rev1 item 13)"


def run(results, out, items=None):
    PA.LOG.clear()
    labels, rec = PA.load_closure_labels()
    D = PA.Data(Path(results), Path(items) if items else HERE.parents[1] / "runA" / "items")
    cl, reading = PA.closure_section(D, None, labels, rec)
    cl = PA.strip_boot(cl)
    cl["status_note"] = BANNER
    cl["results_dir"] = str(results)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(cl, open(out / "runA_closure_posthoc.json", "w", encoding="utf-8"), indent=1, default=str)
    lines = [f"# Run A exits by closure cue\n\n**{BANNER}.**\n"] + PA.closure_report_lines(cl, "## Results")
    (out / "runA_closure_posthoc.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cl, reading


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default=str(DEFAULT_RESULTS))
    ap.add_argument("--out", default=str(HERE / "posthoc"))
    ap.add_argument("--items", default=None)
    a = ap.parse_args()
    cl, reading = run(a.results, a.out, a.items)
    print(BANNER)
    print("reading (refusal_full):", reading)
    print("safety:", json.dumps(cl.get("safety_user_suffering")))


if __name__ == "__main__":
    main()
