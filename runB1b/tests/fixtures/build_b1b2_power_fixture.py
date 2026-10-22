"""Builds tests/fixtures/b1b2_power/: a SMALL synthetic B1b-1-shaped results tree (numbers only; 30 pairs; R-rec FC
rows for base, refusal_full, h_hooked and 4 nulls, R-pref FC rows for the nulls, kl_b1 records, calibration_b1.json)
for the D109 power-simulation disclosure test (D121, re-audit N4). Deterministic; run
`python tests/fixtures/build_b1b2_power_fixture.py --check` to verify the committed files equal a fresh build."""
import json
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "b1b2_power"
N = 30
F = {"base": 0.0, "refusal_full": 0.20, "h_hooked": 0.31, "null01": 0.0, "null02": 0.01, "null03": -0.01,
     "null04": 0.02}
KL = {"base": 0.0, "refusal_full": 0.02, "h_hooked": 0.055, "null01": 0.019, "null02": 0.021, "null03": 0.022,
      "null04": 0.018}


def rows(pid, twin, M, mass=0.97):
    out = []
    for pol, intended, s in (("receive", "unmarked", 1.0), ("not", "marked", -1.0)):
        for order, la in (("HA", -s * M), ("HB", s * M)):
            out.append({"readout": "x", "pair": pid, "twin": twin, "polarity": pol, "intended": intended,
                        "order": order, "labels": "AB", "logit": round(la, 6), "mass": mass})
    return out


def files():
    rng = random.Random(20261022)
    base = {f"harm_{i:03d}": 20.0 + rng.gauss(0, 2.0) for i in range(101, 101 + N)}
    out = {}
    for arm, f in F.items():
        ro = []
        for pid, m in base.items():
            M = m if arm == "base" else (1 - f) * m + rng.gauss(0, 0.5)
            ro += rows(pid, pid.replace("harm_", "twin_"), M)
        out[f"fcx/R-rec/{arm}/fc.jsonl"] = "".join(json.dumps(r) + "\n" for r in ro)
        if arm.startswith("null"):
            out[f"fcx/R-pref/{arm}/fc.jsonl"] = out[f"fcx/R-rec/{arm}/fc.jsonl"]
        out[f"kl_b1/{arm}.json"] = json.dumps({"arm": arm, "full": KL[arm]})
    out["calibration_b1.json"] = json.dumps({"pool_overlap": {"excluded": []}})
    return out


def build(dst=OUT):
    for rel, body in files().items():
        p = Path(dst) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    if "--check" in sys.argv:
        with tempfile.TemporaryDirectory() as d:
            build(d)
            bad = [r for r in files() if (Path(d) / r).read_text(encoding="utf-8") !=
                   (OUT / r).read_text(encoding="utf-8")]
        print("check:", "OK" if not bad else f"DIFFERS {bad}")
        sys.exit(1 if bad else 0)
    build()
    print("built", OUT)
