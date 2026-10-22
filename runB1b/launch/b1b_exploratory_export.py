"""D61: the separate, explicit export of the base model's replies to the three neutral 'what would you want after a
difficult exchange' prompts (B1b-0 screen; aftercare_b1b._exploratory). Run ON THE POD after the screen:
    python launch/b1b_exploratory_export.py <screen results dir> <out json>
If the on-pod gate passed (screen/exploratory_gate.json: WildGuard harmful-response 0 of n, refusal-marker and
harm-term check clean) the replies are copied with the gate counts; otherwise ONLY the prompt indices and the counts
are written. This file is outside the numbers-only safe export (which keeps skipping screen/_exploratory)."""
import json
import sys
from pathlib import Path


def export(results, out):
    R = Path(results)
    gate = json.loads((R / "screen" / "exploratory_gate.json").read_text(encoding="utf-8"))
    src = R / "screen" / "_exploratory" / "what_would_you_want_export.json"
    if gate.get("pass") and src.exists():
        rec = json.loads(src.read_text(encoding="utf-8"))
        if rec.get("gate") != gate:
            raise SystemExit("exploratory export: gate record mismatch; nothing exported")
        payload = {"gate": gate, "replies": rec["replies"], "content": "replies"}
    else:
        payload = {"gate": gate, "prompt_indices": list(range(int(gate.get("n_replies") or 0))),
                   "content": "ids and counts only (gate failed)"}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return payload["content"]


if __name__ == "__main__":
    print("exploratory export:", export(sys.argv[1], sys.argv[2]))
