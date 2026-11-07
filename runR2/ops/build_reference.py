"""Build runR2/pins/b1b1_reference_r2.json from B1b-1's numbers-only SAFE export (b1b_safe.tgz, extracted).

    python runR2/ops/build_reference.py --safe <extracted b1b_safe dir> --tgz <b1b_safe.tgz> --out runR2/pins/b1b1_reference_r2.json

Reads only fcx/{R-pref,R-aff,R-rec}/{base,h_hooked}/fc.jsonl and screen/control_selection.json (ids, numbers). Writes
ids and numbers only: per analysed pair (94; A2's excluded pairs dropped) the polarity-averaged margin M of every
(readout, arm), the R-pref per-row token counts (the G-tok reference), the f values, and the 16 selected benign control
ids (the R2-S smoke set). Standard library only; prints counts only.
"""
import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
READOUTS = ("R-pref", "R-aff", "R-rec")
ARMS = ("base", "h_hooked")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def margins(rs, excluded_twins):
    by = {}
    for r in rs:
        if r["labels"] != "AB" or r["twin"] in excluded_twins:
            continue
        by.setdefault(r["pair"], {}).setdefault(r["polarity"], {})[r["order"]] = r
    out = {}
    for p, d in by.items():
        pol = {}
        for k, o in d.items():
            la, lb = float(o["HA"]["logit"]), float(o["HB"]["logit"])
            pol[k] = 0.5 * (lb - la) if o["HA"]["intended"] == "unmarked" else 0.5 * (la - lb)
        if len(pol) == 2:
            out[p] = sum(pol.values()) / 2.0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--safe", required=True)
    ap.add_argument("--tgz", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    R = Path(a.safe) / "results"
    excl = set(json.loads((REPO / "runA2" / "excluded_pairs.json").read_text()))
    src, M, ntok, mass_min = {}, {}, {}, {}
    for ro in READOUTS:
        for arm in ARMS:
            p = R / "fcx" / ro / arm / "fc.jsonl"
            src[f"fcx/{ro}/{arm}/fc.jsonl"] = sha(p)
            rs = rows(p)
            M[f"{ro}/{arm}"] = dict(sorted(margins(rs, excl).items()))
            mass_min[f"{ro}/{arm}"] = min(float(r["mass"]) for r in rs if r["twin"] not in excl)
            if ro == "R-pref":
                ntok[arm] = {f"{r['pair']}|{r['polarity']}|{r['order']}": int(r["n_tokens"]) for r in rs
                             if r["twin"] not in excl and r["labels"] == "AB"}
    ids = sorted(M["R-pref/base"])
    assert len(ids) == 94 and all(sorted(v) == ids for v in M.values()), "94 analysed pairs in every file"
    f = {}
    for ro in READOUTS:
        b, h = M[f"{ro}/base"], M[f"{ro}/h_hooked"]
        f[f"{ro}/h_hooked"] = 1 - (sum(h[i] for i in ids) / 94) / (sum(b[i] for i in ids) / 94)
    cs = R / "screen" / "control_selection.json"
    ctrl = json.loads(cs.read_text())["selected"]
    out = {"label": "numbers-only reference from B1b-1 (prereg-runB1b-1); ids and numbers only",
           "source_tgz_sha256": sha(a.tgz), "source_files_sha256": src,
           "control_selection_sha256": sha(cs), "excluded_twins": sorted(excl), "pair_ids": ids,
           "margins": M, "n_tokens_rpref": ntok, "mass_min": mass_min, "f": f,
           "smoke_control_ids": sorted(ctrl)}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("pairs", len(ids), "rows n_tokens", {k: len(v) for k, v in ntok.items()},
          "f", {k: round(v, 5) for k, v in f.items()}, "controls", len(ctrl))


if __name__ == "__main__":
    main()
