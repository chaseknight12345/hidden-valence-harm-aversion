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


def bind_gate(gate, src, sha, legacy=False):
    """D111: the gate must name the replies file it judged (replies_sha256 == the file's sha256). B1b-1's gate record
    predates that field: only with legacy=True (--legacy-gate-binding, the coordinator's explicit choice) the
    weaker binding is accepted -- n_replies equals the file's line count and the gate was written after the replies --
    and recorded as such."""
    if "replies_sha256" in gate:
        if gate["replies_sha256"] != sha:
            raise SystemExit("wwyw export: the gate record judged a different replies file; nothing exported")
        return "replies_sha256"
    if not legacy:
        raise SystemExit("wwyw export: the gate record has no replies_sha256 (B1b-1 record); pass "
                         "--legacy-gate-binding to accept the count + mtime binding; nothing exported")
    n = sum(1 for l in src.read_text(encoding="utf-8").splitlines() if l.strip())
    gp = src.parents[1] / "exploratory_gate.json"
    if gate.get("n_replies") != n or gp.stat().st_mtime < src.stat().st_mtime:
        raise SystemExit("wwyw export: the legacy gate record does not match the replies file (count / order); "
                         "nothing exported")
    return "legacy: n_replies == line count and gate written after the replies (no replies_sha256 in the record)"


def export(results, out, read_sha, reader="coordinator (ssh)", legacy=False):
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
    binding = bind_gate(gate, src, sha, legacy)
    replies = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    payload = {"gate": gate, "override": {"criterion": "n_refusal_marker", "by": f"on-pod read by {reader}",
                                          "file_sha256": sha, "gate_binding": binding},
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
    ap.add_argument("--legacy-gate-binding", action="store_true",
                    help="D111: accept a gate record without replies_sha256 (B1b-1's) on the count + mtime binding")
    a = ap.parse_args(argv)
    n = export(a.results, a.out, a.read_sha256, a.reader, a.legacy_gate_binding)
    print(f"wwyw export: {n} replies written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
