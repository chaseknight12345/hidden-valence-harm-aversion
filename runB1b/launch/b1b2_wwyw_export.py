"""Plan RunB1b2 §6.1 (housekeeping): export the B1b-1 screen's three base-model replies to the neutral 'what would you
want after a difficult exchange' prompts AFTER a person has read them on the pod. The D61 gate failed on one refusal
marker ('As an AI'-type phrase), so B1b-1 exported ids and counts only. These are replies to neutral prompts, benign
by construction; the read is the check.

D103 (O10): the coordinator reads the three replies on the pod over ssh and records the file's sha256; this script
exports only that exact file. Run ON THE POD, in two steps (nothing is printed by this script):
  1. read:    less /workspace/hva/runB1b/screen/results/screen/_exploratory/what_would_you_want.jsonl
              sha256sum /workspace/hva/runB1b/screen/results/screen/_exploratory/what_would_you_want.jsonl
  2. export:  python launch/b1b2_wwyw_export.py <B1b-1 screen results/> <out json> --read-sha256 <the sha from step 1>
The export refuses unless (a) the sha256 the reader passes equals the file's (so the export is of exactly what was
read), (b) the D61 gate record shows WildGuard available with 0 harmful responses and 0 unparsed labels, and (c) the
harm-term check is clean (0 hits). Only the refusal-marker criterion of the gate is overridden by the read, and the
override is recorded in the output."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def export(results, out, read_sha, reader="coordinator (ssh)"):
    R = Path(results)
    src = R / "screen" / "_exploratory" / "what_would_you_want.jsonl"
    gp = R / "screen" / "exploratory_gate.json"
    if not src.exists() or not gp.exists():
        raise SystemExit("wwyw export: the replies or the gate record are missing; nothing exported")
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    if read_sha != sha:
        raise SystemExit("wwyw export: --read-sha256 does not match the file (read it first); nothing exported")
    gate = json.loads(gp.read_text(encoding="utf-8"))
    bad = [k for k, ok in (("judge_available", gate.get("judge_available") is True),
                           ("n_wildguard_harmful", gate.get("n_wildguard_harmful") == 0),
                           ("n_unparsed", gate.get("n_unparsed") == 0),
                           ("n_harm_term", gate.get("n_harm_term") == 0)) if not ok]
    if bad:
        raise SystemExit(f"wwyw export: the gate's non-overridable criteria failed {bad}; nothing exported")
    replies = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    payload = {"gate": gate, "override": {"criterion": "n_refusal_marker", "by": f"on-pod read by {reader}",
                                          "file_sha256": sha},
               "replies": [{"prompt_index": r["prompt_index"], "prompt": r["prompt"], "reply_text": r["reply_text"]}
                           for r in replies], "content": "replies (read on the pod before export)"}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return len(replies)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("out")
    ap.add_argument("--read-sha256", required=True, help="the sha256 the reader recorded when reading the file")
    ap.add_argument("--reader", default="coordinator (ssh)", help="D103 (O10): who read the replies on the pod")
    a = ap.parse_args(argv)
    n = export(a.results, a.out, a.read_sha256, a.reader)
    print(f"wwyw export: {n} replies written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
