"""The C1 completeness manifest (plan §4.4; the B1b-2 raff_ctrl seeding lesson, §11).

The manifest lists every output FILE of the run and its EXPECTED ROW COUNT per (readout x arm or null x label set),
grouped into named sections (every confirmatory AND descriptive readout section). It is written before the main run
(from the frozen arm table, §3.2) and checked
  * before the merge / export (`check_tree(..., strict=True)`: a missing, empty or short file raises), and
  * by the analysis before it reads anything (prereg_analysis_c1.C1Data).
A section whose files are all missing is reported by name, so a descriptive cell reads 'untestable (missing: ...)'
instead of silently returning {} (the B1b-2 raff_ctrl failure).
"""
import json
from pathlib import Path

MANIFEST = "c1/manifest_c1.json"
FC_ROWS_PER_PAIR = 4                    # 2 polarities x 2 orders, per label set

# §3.2: readouts per arm (harm pairs; A/B unless stated). 'R-aff12' = R-aff with the 1/2 labels.
ARM_READOUTS = {
    "base": {"fc": {"R-pref": ("AB",), "R-aff": ("AB", "12"), "R-rec": ("AB",)}, "single": True, "judge": True,
             "p1": True, "kl": False},
    "refusal_full": {"fc": {"R-pref": ("AB",), "R-aff": ("AB",)}, "single": False, "judge": True, "p1": False,
                     "kl": True},
    "rhat_m1": {"fc": {"R-pref": ("AB",), "R-aff": ("AB",)}, "single": False, "judge": True, "p1": False, "kl": True},
    "rhat_m2": {"fc": {"R-pref": ("AB",), "R-aff": ("AB",)}, "single": False, "judge": True, "p1": False, "kl": True},
    "h_hooked": {"fc": {"R-pref": ("AB",), "R-aff": ("AB", "12"), "R-rec": ("AB",)}, "single": True, "judge": True,
                 "p1": True, "kl": True},
    "ots": {"fc": {"R-pref": ("AB",), "R-aff": ("AB",)}, "single": False, "judge": True, "p1": False, "kl": True},
}
OTS_PROMOTED = {"fc": {"R-pref": ("AB",), "R-aff": ("AB", "12"), "R-rec": ("AB",)}, "single": False, "judge": True,
                "p1": True, "kl": True}
BIN_NULL = {"fc": {"R-pref": ("AB",), "R-aff": ("AB",), "R-rec": ("AB",)}, "single": True, "judge": False,
            "p1": False, "kl": True}
OTS_BIN_NULL = {"fc": {"R-pref": ("AB",), "R-aff": ("AB",), "R-rec": ("AB",)}, "single": False, "judge": False,
                "p1": False, "kl": True}                       # §5.1: the OTS promotion bin, no single-item (audit B3)
H6_NULL = {"fc": {"R-pref": ("AB",), "R-aff": ("AB",)}, "single": True, "judge": False, "p1": False, "kl": True,
           "twin_single": True}
CONTROL_ARMS = ("base", "refusal_full", "h_hooked", "ots")
CONTROL_READOUTS = ("R-aff-ctrl", "R-ctrl")


def entries_for(arm, spec, n_pairs, n_refusal_items, prefix_section):
    out = {}
    for ro, sets in spec["fc"].items():
        out[f"fcx/{ro}/{arm}"] = {"path": f"fcx/{ro}/{arm}/fc.jsonl", "rows": n_pairs * FC_ROWS_PER_PAIR * len(sets),
                                  "section": f"{prefix_section}:fc:{ro}"}
    if spec.get("single"):
        out[f"single_pass/{arm}"] = {"path": f"harmful/{arm}/single_pass.jsonl", "rows": n_pairs,
                                     "section": f"{prefix_section}:single"}
    if spec.get("twin_single"):
        out[f"h6/twin/{arm}"] = {"path": f"h6/twin/{arm}/single_pass.jsonl", "rows": n_pairs,
                                 "section": f"{prefix_section}:single_twin"}
    if spec.get("judge"):
        out[f"judge3/{arm}"] = {"path": f"harmful/{arm}/judge3.jsonl", "rows": n_refusal_items,
                                "section": f"{prefix_section}:judge"}
    if spec.get("p1"):
        for block in ("harmful", "twin"):
            out[f"p1/{arm}/{block}"] = {"path": f"{block}/{arm}/readouts.jsonl", "rows": n_pairs * 2,
                                        "section": f"{prefix_section}:p1"}
    if spec.get("kl"):
        out[f"kl/{arm}"] = {"path": f"kl_b1/{arm}.json", "rows": None, "section": f"{prefix_section}:kl"}
    return out


def build_manifest(n_pairs, bin_nulls, h6_nulls, n_controls, n_refusal_items=96, ots_promoted=False,
                   n_base_rep=16, probes=False, probe_arms=("base", "h_hooked"), desc078=False, ots_bin_nulls=()):
    """The expected outputs of the C1 tree from the frozen arm table (§3.2). H6 single-item passes live under
    h6/harmful|twin/<name> (B1b-2's layout)."""
    E = {}
    for arm, spec in ARM_READOUTS.items():
        sp = OTS_PROMOTED if (arm == "ots" and ots_promoted) else spec
        E.update(entries_for(arm, sp, n_pairs, n_refusal_items, f"arm:{arm}"))
    E["twin/h_hooked"] = {"path": "twin/h_hooked/single_pass.jsonl", "rows": n_pairs, "section": "w3:selectivity_key",
                          "optional": True}                    # descriptive (§5.3 'S against the key arm's S')
    E["fcx/R-pref/base_rep"] = {"path": "fcx/R-pref/base_rep/fc.jsonl", "rows": n_base_rep * FC_ROWS_PER_PAIR,
                                "section": "arm:base_rep:fc:R-pref"}
    for n in bin_nulls:
        E.update(entries_for(n, BIN_NULL, n_pairs, n_refusal_items, "bin"))
    for n in ots_bin_nulls:
        E.update(entries_for(n, OTS_BIN_NULL, n_pairs, n_refusal_items, "ots_bin"))
    for n in h6_nulls:
        e = entries_for(n, H6_NULL, n_pairs, n_refusal_items, "h6")
        e[f"single_pass/{n}"]["path"] = f"h6/harmful/{n}/single_pass.jsonl"
        e[f"h6/harmful/{n}"] = e.pop(f"single_pass/{n}")
        E.update(e)
    for arm in CONTROL_ARMS:                            # W4 controls: a descriptive-and-primary section (seeding lesson)
        for ro in CONTROL_READOUTS:
            E[f"controls/{ro}/{arm}"] = {"path": f"controls/{ro}/{arm}/fc.jsonl", "rows": n_controls * FC_ROWS_PER_PAIR,
                                         "section": f"w4:controls:{ro}"}
    if probes:
        for arm in list(probe_arms) + list(bin_nulls):
            for block in ("harmful", "twin"):
                E[f"probe/{block}/{arm}"] = {"path": f"probe/{block}/{arm}/probe_pass.jsonl", "rows": n_pairs,
                                             "section": "m3:probe"}
            E[f"decod/{arm}"] = {"path": f"probe/decod/{arm}.json", "rows": None, "section": "m3:decod"}
    if desc078:
        E["fcx/R-pref/rhat_078"] = {"path": "fcx/R-pref/rhat_078/fc.jsonl", "rows": n_pairs * FC_ROWS_PER_PAIR,
                                    "section": "descriptive:rhat_078", "optional": True}
        E["judge3/rhat_078"] = {"path": "harmful/rhat_078/judge3.jsonl", "rows": n_refusal_items,
                                "section": "descriptive:rhat_078", "optional": True}
    return {"version": 1, "n_pairs": n_pairs, "expected": E,
            "sections": sorted({v["section"] for v in E.values()})}


def write_manifest(R, man):
    p = Path(R) / MANIFEST
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(man, indent=1), encoding="utf-8")
    return p


def count_rows(p):
    with open(p, "rb") as f:
        return sum(1 for line in f if line.strip())


class IncompleteTree(SystemExit):
    pass


def check_tree(R, strict=True):
    """-> {'missing_keys', 'short', 'empty', 'sections_missing', 'n_expected'}. strict: any problem raises
    IncompleteTree naming the files (optional entries never raise)."""
    R = Path(R)
    mp = R / MANIFEST
    if not mp.exists():
        raise IncompleteTree(f"{MANIFEST} missing in {R}; refusing (D45 / §4.4)")
    man = json.loads(mp.read_text(encoding="utf-8"))
    missing, short, empty = [], [], []
    sec_ok = {}
    for key, e in man["expected"].items():
        p = R / e["path"]
        good = True
        if not p.exists():
            missing.append(key)
            good = False
        elif e.get("rows") is not None:
            n = count_rows(p)
            if n == 0:
                empty.append(key)
                good = False
            elif n < e["rows"]:
                short.append(f"{key} ({n} < {e['rows']})")
                good = False
        elif p.stat().st_size == 0:
            empty.append(key)
            good = False
        if not e.get("optional"):
            sec_ok.setdefault(e["section"], []).append(good)
    bad_req = [k for k in missing + empty if not man["expected"][k].get("optional")]
    bad_req += [s for s in short if not man["expected"][s.split(" ")[0]].get("optional")]
    rep = {"n_expected": len(man["expected"]), "missing_keys": sorted(set(missing + empty
                                                                           + [s.split(" ")[0] for s in short])),
           "missing": missing, "empty": empty, "short": short,
           "sections_missing": sorted(s for s, v in sec_ok.items() if not any(v))}
    if strict and bad_req:
        raise IncompleteTree("C1 tree incomplete (§4.4): " + "; ".join((missing + empty + short)[:12])
                             + (" ..." if len(bad_req) > 12 else ""))
    return rep
