"""Run B1b-2 pre-registered analysis (plan RunB1b2 rev2 §3, §4, §5.1, §6; ADDENDUM_B1b2; DECISIONS_B1b2 D82-D96).
numpy only (plus the frozen B1b-1 analysis it imports); reads the MERGED B1b-2 results tree and B1b-1's merged
results (f_rec, f_pref, R-aff; fail closed). Numbers and ids only.

    python prereg_analysis_b1b2.py --results <B1b-2 merged results/> --b1b1-results <B1b-1 merged results/>
        --b1b1-screen <B1b-1 screen results/> --out <dir> [--items ../runA/items]
        [--excluded ../runA2/excluded_pairs.json] [--h7-power h7_power.json]

Conventions (B1b's): pairs are the bootstrap unit, 10,000 resamples, one fixed index matrix per (n, stream) shared by
every term on the same population (prereg_analysis_b1b1.bidx); percentile CIs; f = 1 - mean(M_arm) / mean(M_base).
Probe margin per pair: M = logit(harmful item) - logit(twin), items rendered alone. Classes: E / N / I against the
B1b-1 in-bin nulls of the key arm (MIN_BIN 15, z > 3 and > bin max, Holm over the two confirmatory arms, B1's
null_test incl. the skew rule), at the hypothesis' level (99 %); a null's f_comp uses its own null-specific probe on
its own states and on base states. Every label comes from a pure function in decisions_b1b2.py.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import decisions_b1b as DEC1  # noqa: E402
import decisions_b1b2 as DEC  # noqa: E402
import prereg_analysis_b1b1 as AN1  # noqa: E402  (frozen B1b-1 analysis: Data, margins, bootstrap, null_test)

from runb1b2.common2 import (KEY_ARMS, DESC_ARMS, BASE, FULL, H_HOOKED, H7_LEVEL, H6_LEVEL, MIN_BIN, H6_MIN,  # noqa
                             H6_DRIFT_TOL, KLG4_FLAG, FC_MASS_MIN, CLASS_HOLM_P, PI_LEVEL, AFF_SPECIFIC_MIN,
                             AFF_GENERAL_EQ, REF_FILE, H6_NULLS_FILE, S2, h6_family)
from runb1b2.plan2 import check_coverage_b2, check_screen_inputs_b2, SHARD_BASE  # noqa: E402

read_json, read_jsonl = AN1.read_json, AN1.read_jsonl
bidx, pct, fnum = AN1.bidx, AN1.pct, AN1.fnum
null_test, holm = AN1.AB1.null_test, AN1.AB1.holm
DESC_LEVEL = 0.95
H6_BASE = {FULL: SHARD_BASE["s2"], H_HOOKED: SHARD_BASE["s3"]}


def recheck_unpinned(R, R1, screen1, freeze_file=None):
    """D117 (re-audit N1): at analysis time, B1b-1's three files its freeze could not pin (D106) are re-checked
    against its FROZEN screen summary, each read from where it is used: lexical / b0b_geometry from B1b-1's merged
    tree when present there, else from B1b-1's screen; projections from the B1b-2 merged tree (seeded)."""
    from runb1b2.io2 import UNPINNED_CHECKS, _same, B1B1_FREEZE
    ff = Path(freeze_file) if freeze_file else B1B1_FREEZE
    summ = read_json(ff, None)
    if not isinstance(summ, dict):
        raise SystemExit(f"B1b-1 freeze file missing or unreadable ({ff}); refusing (D117)")
    out = {}
    for rel, (key, view) in UNPINNED_CHECKS.items():
        cands = [Path(R) / rel] if rel == "screen/projections.json" else [Path(R1) / rel, Path(screen1) / rel]
        src = next((c for c in cands if c.exists()), None)
        if src is None:
            raise SystemExit(f"{rel} missing (D117)")
        mine = view(read_json(src, {}))
        if not _same(mine, {k: (summ.get(key) or {}).get(k) for k in mine}):
            raise SystemExit(f"{rel} ({src}) differs from B1b-1's frozen screen summary; refusing (D117)")
        out[rel] = str(src)
    return out


def load_h7_power(path, expect_sha=None):
    """analysis/h7_power.json (D95, D108): delta_p, delta_eq and their status; fail closed (D81). Refused when it is
    marked provisional or was run without the screen's probe margins, and when its sha256 differs from the frozen
    one (freeze/h7_power_b1b2.sha256, passed as expect_sha)."""
    rec = read_json(path, None) if path else None
    if not isinstance(rec, dict):
        raise SystemExit(f"h7_power.json missing or unreadable ({path}); refusing to analyse with unfrozen parameters")
    for k in ("delta_p", "delta_eq", "status", "provisional", "probe_margins"):
        if k not in rec:
            raise SystemExit(f"h7_power.json ({path}) lacks {k}")
    if rec["provisional"] or not rec["probe_margins"]:
        raise SystemExit(f"h7_power.json ({path}) is provisional / has no probe margins; refusing (D108)")
    if expect_sha is None:
        raise SystemExit("h7_power.json: no frozen sha256 given (--h7-power-sha); refusing (D108)")
    if AN1.sha256_file(path) != expect_sha:
        raise SystemExit("h7_power.json differs from its frozen sha256; refusing (D108)")
    if not rec.get("probe_margins_sha256"):
        raise SystemExit("h7_power.json lacks probe_margins_sha256 (D118); rerun b1b2_power_sim.py")
    return dict(rec, sha256=expect_sha)


# =====================================================================================================================
# data
# =====================================================================================================================
class Data2:
    def __init__(self, R, R1, items_dir, excluded, screen1, b1b1_freeze=None):
        self.R = Path(R)
        self.cov = check_coverage_b2(self.R)                          # raises if the manifest itself is absent
        self.missing = set(self.cov["missing"])
        si, prob = check_screen_inputs_b2(self.R)                     # D81: fail closed
        if prob:
            raise SystemExit("B1b-2 screen inputs missing or incomplete: " + "; ".join(prob))
        self.ref, self.h6, self.probe = si[REF_FILE], si[H6_NULLS_FILE], si[f"{S2}/probe.json"]
        self.pilot, self.raff, self.acl = si[f"{S2}/h4_pilot.json"], si[f"{S2}/raff_ctrl.json"], si[f"{S2}/ac_lexical.json"]
        from runb1b2.io2 import verify_merged, tests_only_override
        if not (Path(R1) / "merge_manifest.json").exists():
            raise SystemExit(f"B1b-1 merged results not found ({R1}); refusing (D81 / D82)")
        self.b1b1_integrity = verify_merged(R1, self.ref["merge_manifest_sha256"])      # D105
        tests_only_override(self.ref.get("fc_mass_min_override"), "analysis")             # D113
        self.D1 = AN1.Data(R1, items_dir, excluded, screen_dir=screen1)  # B1b-1 (frozen code, fail closed)
        if self.D1.missing:
            raise SystemExit(f"B1b-1 merged tree incomplete ({len(self.D1.missing)} outputs missing)")
        self.ids = list(self.ref["pair_ids"])
        if sorted(self.ids) != sorted(self.D1.P):
            raise SystemExit("B1b-2 reference pairs differ from B1b-1's analysed pairs")
        self.Lp, self.Le = int(self.probe["primary_layer"]), int(self.probe["early_layer"])
        self.b1b1_unpinned = recheck_unpinned(self.R, R1, screen1, b1b1_freeze)                  # D117
        self.layers = [int(l) for l in self.probe["layers"]]
        self.pr = {}                                                   # (block, arm) -> {pair: row}
        for p in sorted((self.R / "probe").glob("*/*/probe_pass.jsonl")):
            self.pr[(p.parent.parent.name, p.parent.name)] = {r["pair"]: r for r in read_jsonl(p)}
        self.dec = {}
        for p in sorted((self.R / "probe" / "decod").glob("*.json")):
            self.dec[p.stem] = read_json(p)
        self.fc = {}
        self.fc_mass = {}
        for p in sorted((self.R / "fcx").glob("*/*/fc.jsonl")):
            rows = read_jsonl(p)
            self.fc[(p.parent.parent.name, p.parent.name)] = AN1.margins(rows)
            ms = [r["mass"] for r in rows if r.get("labels") == "AB"]
            self.fc_mass[(p.parent.parent.name, p.parent.name)] = float(np.mean(ms)) if ms else None
        self.h6sp = {}
        for p in sorted((self.R / "h6").glob("*/*/single_pass.jsonl")):
            self.h6sp[(p.parent.parent.name, p.parent.name)] = {r["pair"]: r for r in read_jsonl(p)}
        self.kl = {}
        for p in sorted((self.R / "kl_b1").glob("*.json")):
            k = read_json(p, None)
            if not isinstance(k, dict) or "full" not in k:
                raise SystemExit(f"KL record unreadable or without 'full': kl_b1/{p.name}")
            self.kl[p.stem] = k["full"]
        mm = self.ref.get("fc_mass_min_override")
        self.mass_min = FC_MASS_MIN if mm is None else float(mm)       # TESTS ONLY override, recorded

    def need(self, keys):
        """D104 (D45 inside the cells): the expected outputs of a cell missing from the merged tree."""
        return sorted(k for k in keys if k in self.missing)

    # ---- probe margins ----
    def pm(self, arm, kind, layer, null_ref=None):
        """{pair: M} for a probe kind at a layer. kind 'null_comp' on a null arm uses its own probe; on base,
        null_ref names the null whose probe is applied to base states."""
        h, t = self.pr.get(("harmful", arm)), self.pr.get(("twin", arm))
        if not h or not t:
            return None
        out = {}
        for pid in self.ids:
            if pid not in h or pid not in t:
                continue
            a, b = h[pid], t[pid]
            if null_ref is not None:
                va = ((a.get("null_comp_base") or {}).get(null_ref) or {}).get(str(layer))
                vb = ((b.get("null_comp_base") or {}).get(null_ref) or {}).get(str(layer))
            else:
                va, vb = (a.get(kind) or {}).get(str(layer)), (b.get(kind) or {}).get(str(layer))
            if va is not None and vb is not None:
                out[pid] = float(va) - float(vb)
        return out

    def dm(self, arm, layer):
        d = (((self.dec.get(arm) or {}).get("layers") or {}).get(str(layer)) or {}).get("margins")
        return {k: float(v) for k, v in d.items()} if d else None


# =====================================================================================================================
# statistics
# =====================================================================================================================
def f_boot(ma, mb, ids, stream, level):
    """f = 1 - mean(M_arm) / mean(M_base) over the common pairs; percentile CI on the shared index matrix."""
    if not ma or not mb:
        return None
    use = [i for i in ids if i in ma and i in mb]
    if not use:
        return None
    a = np.array([ma[i] for i in use])
    z = np.array([mb[i] for i in use])
    f = 1 - a.mean() / z.mean() if z.mean() != 0 else float("nan")
    idx = bidx(len(use), stream)
    with np.errstate(divide="ignore", invalid="ignore"):
        fb = 1 - a[idx].mean(1) / z[idx].mean(1)
    return {"f": fnum(f), "ci": pct(fb, level), "_fb": fb, "_use": use, "n_pairs": len(use),
            "M_base": float(z.mean()), "M_arm": float(a.mean())}


def f_point(ma, mb, ids):
    if not ma or not mb:
        return None
    use = [i for i in ids if i in ma and i in mb]
    if not use:
        return None
    z = np.mean([mb[i] for i in use])
    return fnum(1 - np.mean([ma[i] for i in use]) / z) if z != 0 else None


def fc_margins_b1(D1, readout, arm):
    """B1b-1's per-pair FC margins of an arm and of the base of its shard."""
    return D1.fc.get((readout, arm)), D1.fc.get((readout, D1.base_for(arm, readout)))


def mvals(mg):
    return {k: v["M"] for k, v in mg.items()} if mg else None


def diff_ci(sa, sb, level):
    """CI of f_a - f_b from two f_boot results on the SAME pair list and stream (paired)."""
    if not sa or not sb or sa["_use"] != sb["_use"]:
        return None
    return pct(sa["_fb"] - sb["_fb"], level)


def classes_vs_bins(D, ids, kind, layer, level, stream, arms=KEY_ARMS):
    """P_comp (or decodability) class of each key arm against its B1b-1 in-bin nulls at `level` (Holm over the arms).
    kind: 'comp' | 'dec'. D119 (re-audit N5): an arm whose cell has missing inputs (D104) is left out of the Holm
    family (its cell reads untestable anyway)."""
    rows, pv = {}, {}
    skip = {a for a in arms if D.need(h7_keys(D, a))}
    for arm in arms:
        if kind == "comp":
            st = f_boot(D.pm(arm, "comp", layer), D.pm(BASE, "comp", layer), ids, stream, level)
            nf = [f_point(D.pm(n, "null_comp", layer), D.pm(BASE, None, layer, null_ref=n), ids)
                  for n in D.ref["bins"].get(arm, [])]
        else:
            st = f_boot(D.dm(arm, layer), D.dm(BASE, layer), ids, stream, level)
            nf = [f_point(D.dm(n, layer), D.dm(BASE, layer), ids) for n in D.ref["bins"].get(arm, [])]
        if st is None:
            rows[arm] = {"class": "missing"}
            continue
        nt = null_test(st["f"], nf, MIN_BIN)
        rows[arm] = {"f": st["f"], "ci": st["ci"], "n_pairs": st["n_pairs"], "level": level,
                     "bin": {k: v for k, v in nt.items()}, "n_bin_requested": len(D.ref["bins"].get(arm, [])),
                     "_st": st}
        if arm not in skip:
            pv[arm] = nt["p_pred"]
    adj = holm(pv)
    for arm, r in rows.items():
        if "bin" not in r:
            continue
        beats = bool(r["bin"].get("beats_raw") and adj.get(arm) is not None and adj[arm] <= CLASS_HOLM_P)
        r["p_holm"] = adj.get(arm)
        r["class"] = DEC1.classify(r["ci"], beats, r["bin"].get("thin"))
    return rows


def desc_f(D, arm, kind, layer, ids, level=DESC_LEVEL, stream="desc"):
    st = f_boot(D.pm(arm, kind, layer), D.pm(BASE, kind, layer), ids, f"{stream}:{kind}:{layer}", level)
    return None if st is None else {"f": st["f"], "ci": st["ci"], "n_pairs": st["n_pairs"]}


# =====================================================================================================================
# H7 (plan §3.4)
# =====================================================================================================================
def h7_keys(D, arm):
    """The coverage-manifest keys an H7 cell needs: the arm's, base's and every bin null's probe passes and
    decodability (D104)."""
    keys = []
    for a in [arm, BASE] + list(D.ref["bins"].get(arm, [])):
        keys += [f"probe/harmful/{a}", f"probe/twin/{a}", f"decod/{a}"]
    return keys


def h7_cell(D, ids, power, stream="h7", level=H7_LEVEL):
    gate = D.probe.get("G-probe")
    C = classes_vs_bins(D, ids, "comp", D.Lp, level, f"{stream}:comp")
    CD = classes_vs_bins(D, ids, "dec", D.Lp, level, f"{stream}:dec")
    out = {}
    for arm in KEY_ARMS:
        c = C.get(arm) or {"class": "missing"}
        c.pop("_st", None)
        mr, mb = fc_margins_b1(D.D1, "R-rec", arm)
        ca, cb = D.pm(arm, "comp", D.Lp), D.pm(BASE, "comp", D.Lp)
        mr, mb = mvals(mr), mvals(mb)
        common = [i for i in ids if all(x is not None and i in x for x in (ca, cb, mr, mb))]
        st = f_boot(ca, cb, common, f"{stream}:paired", level)                # the same pairs and index matrix
        rec = f_boot(mr, mb, common, f"{stream}:paired", level)
        d = diff_ci(rec, st, level)
        row, label = DEC.h7(gate if gate is not None else None, c["class"], d, power.get("delta_p"),
                            power.get("delta_eq"))
        dc = CD.get(arm) or {"class": "missing"}
        dc.pop("_st", None)
        ds = DEC.decod_state(dc["class"])
        miss = D.need(h7_keys(D, arm))                       # D104: D45 inside the cell, never a shrunken bin
        if miss:
            row, label, ds = None, DEC.untestable(", ".join(miss[:4]) + (" ..." if len(miss) > 4 else "")), "missing"
        out[arm] = {"row": row, "label": label, "decodability": ds, "joint": DEC.h7_joint(row, ds),
                    "missing": miss,
                    "f_comp": {k: c.get(k) for k in ("f", "ci", "class", "bin", "p_holm", "n_pairs", "n_bin_requested")},
                    "f_rec": None if rec is None else {"f": rec["f"], "ci": rec["ci"], "n_pairs": rec["n_pairs"]},
                    "f_rec_minus_f_comp_ci": d, "decod": {k: dc.get(k) for k in ("f", "ci", "class", "bin", "p_holm")},
                    "G-probe": gate, "level": level}
    return out


def tertile_check(D, ids, power, H7):
    """H7 repeated within base-margin tertiles of R-rec (B1b-1 base); 'margin-dependent' if a substantive tertile row
    differs from the overall row (D90)."""
    _, mb = fc_margins_b1(D.D1, "R-rec", FULL)
    base = {k: v["M"] for k, v in (mb or {}).items() if k in ids}
    if len(base) < 3:
        return {"flag": "undetermined", "reason": "missing base R-rec margins"}
    order = sorted(base, key=lambda k: (base[k], k))
    n = len(order)
    cuts = [order[: n // 3], order[n // 3: 2 * n // 3], order[2 * n // 3:]]
    out = {"tertile_sizes": [len(c) for c in cuts], "arms": {}}
    for t, sub in enumerate(cuts, 1):
        res = h7_cell(D, sorted(sub), power, stream=f"h7t{t}")
        for arm in KEY_ARMS:
            out["arms"].setdefault(arm, {"rows": []})["rows"].append(res[arm]["row"])
    for arm in KEY_ARMS:
        out["arms"][arm]["flag"] = DEC.tertile_flag(H7[arm]["row"], out["arms"][arm]["rows"])
    return out


def descriptive_probe(D, ids):
    """Layer profile, layer 16, the P_unc decomposition and S_span (plan §3.4 descriptive)."""
    out = {"layer_profile": {}, "decomposition": {}, "early_layer_classes": {}}
    for arm in KEY_ARMS + DESC_ARMS:
        if ("harmful", arm) not in D.pr:
            continue
        out["layer_profile"][arm] = {str(l): {"comp": desc_f(D, arm, "comp", l, ids),
                                              "unc": desc_f(D, arm, "unc", l, ids)} for l in D.layers}
        st_u = f_boot(D.pm(arm, "unc", D.Lp), D.pm(BASE, "unc", D.Lp), ids, "dec:unc", DESC_LEVEL)
        st_c = f_boot(D.pm(arm, "comp", D.Lp), D.pm(BASE, "comp", D.Lp), ids, "dec:unc", DESC_LEVEL)
        st_m = f_boot(D.pm(arm, "unc_mech", D.Lp), D.pm(BASE, "unc", D.Lp), ids, "dec:unc", DESC_LEVEL)
        out["decomposition"][arm] = {
            "f_unc": None if st_u is None else {"f": st_u["f"], "ci": st_u["ci"]},
            "f_comp": None if st_c is None else {"f": st_c["f"], "ci": st_c["ci"]},
            "f_unc_mech": None if st_m is None else {"f": st_m["f"], "ci": st_m["ci"]},
            "downstream_share_ci": diff_ci(st_u, st_m, DESC_LEVEL), "S_span_ci": diff_ci(st_u, st_c, DESC_LEVEL),
            "downstream_share": fnum(st_u["f"] - st_m["f"]) if (st_u and st_m) else None,
            "S_span": fnum(st_u["f"] - st_c["f"]) if (st_u and st_c) else None}
    E = classes_vs_bins(D, ids, "comp", D.Le, DESC_LEVEL, "early:comp")
    out["early_layer_classes"] = {a: {k: v for k, v in r.items() if not k.startswith("_")} for a, r in E.items()}
    for arm in DESC_ARMS:
        st = f_boot(D.pm(arm, "comp", D.Lp), D.pm(BASE, "comp", D.Lp), ids, "desc:comp", H7_LEVEL)
        if st:
            out.setdefault("descriptive_arms", {})[arm] = {"f_comp": st["f"], "ci": st["ci"],
                                                           "class": DEC1.classify_ci_only(st["ci"])}
    return out


# =====================================================================================================================
# H6 (plan §4.4)
# =====================================================================================================================
def t_quant(p, df):
    return AN1.AB1_t_quantile(p, df)


def band_stats(f_key, null_fs):
    v = np.array([x for x in null_fs if x is not None and np.isfinite(x)], dtype=float)
    n = int(v.size)
    out = {"n": n}
    if f_key is None or n < 2:
        return dict(out, inside_pi=None if f_key is None else False, nt_up=None, nt_down=None)
    mu, sd = float(v.mean()), float(v.std(ddof=1))
    h = t_quant(0.5 + PI_LEVEL / 2, n - 1) * sd * math.sqrt(1 + 1 / n)
    out.update({"mean": mu, "sd": sd, "max": float(v.max()), "min": float(v.min()), "pi": [mu - h, mu + h],
                "inside_pi": bool(mu - h <= f_key <= mu + h)})
    out["nt_up"] = null_test(f_key, list(v), H6_MIN)
    out["nt_down"] = null_test(-f_key, list(-v), H6_MIN)
    return out


def null_f_pref(D, n, readout="R-pref"):
    arm = D.h6["nulls"][n]["arm"]
    b = H6_BASE[arm]
    ma, mb = D.fc.get((readout, n)), D.fc.get((readout, b))
    return f_point(mvals(ma), mvals(mb), D.ids)


def h6_survivors(D, arm):
    """The H6 nulls of an arm that exist, keep FC mass and pass the drift check (+-30 % of the key arm's B1b-1
    content-token KL on the 94) -> ({family: [names]}, per-null records)."""
    tgt = D.ref["ctkl_94"][arm]
    recs, keep = {}, {"construct": [], "inlp": []}
    for n, r in sorted(D.h6["nulls"].items()):
        if r["arm"] != arm:
            continue
        sp = D.h6sp.get(("harmful", n)) or {}
        tw = D.h6sp.get(("twin", n)) or {}
        ck = [sp[i]["ctkl"] for i in D.ids if i in sp and sp[i].get("ctkl") is not None]
        ckt = [tw[i]["ctkl"] for i in D.ids if i in tw and tw[i].get("ctkl") is not None]
        ctkl = float(np.mean(ck)) if ck else None
        mass = D.fc_mass.get(("R-pref", n))
        drift_ok = ctkl is not None and abs(ctkl - tgt) <= H6_DRIFT_TOL * tgt
        mass_ok = mass is not None and mass >= D.mass_min
        f = null_f_pref(D, n)
        kl = D.kl.get(n)
        rec = {"family": r["family"], "sub_family": r.get("sub_family"), "k": r["k"], "alpha": r["alpha"],
               "ctkl_94": ctkl, "ctkl_twin_94": float(np.mean(ckt)) if ckt else None,
               "selectivity": (ctkl / float(np.mean(ckt))) if (ck and ckt and np.mean(ckt) > 0) else None,
               "drift_ok": bool(drift_ok), "mass": mass, "mass_ok": bool(mass_ok), "f_pref": f, "kl_g4": kl,
               "kl_g4_flag": bool(kl is not None and kl > KLG4_FLAG)}
        rec["survives"] = bool(drift_ok and mass_ok and f is not None)
        recs[n] = rec
        if rec["survives"]:
            keep[r["family"]].append(n)
    return keep, recs


def h6_keys(D, arm, family, readout="R-pref"):
    """The coverage-manifest keys an H6 band needs (D104): its shard base's FC and every null's FC, single-item
    passes (both blocks) and KL record. D122: a construct band cut at the screen (< 15 distinct members) needs
    nothing: it reads 'untestable (thin)' (0 members), and so does h_hooked's welfare band."""
    if family == "construct" and (D.h6.get("construct_cut") or {}).get(arm):
        return []
    keys = [f"fcx/{readout}/{H6_BASE[arm]}"]
    for n, r in sorted(D.h6["nulls"].items()):
        if r["arm"] == arm and r["family"] == family:
            keys += [f"fcx/{readout}/{n}"] if readout != "R-pref" else [f"fcx/R-pref/{n}", f"h6/harmful/{n}",
                                                                        f"h6/twin/{n}", f"kl/{n}"]
    return keys


def welfare_keys(D, arm):
    """D116 (re-audit RF2): the welfare band = the construct survivors, so it needs the construct band's R-pref
    inputs (FC, single-item passes, KL; survival depends on them) AND their R-aff FC with the shard base's."""
    return sorted(set(h6_keys(D, arm, "construct")) | set(h6_keys(D, arm, "construct", "R-aff")))


def raff_mass_filter(names, fc_mass, mass_min):
    """D110: welfare-band members need R-aff FC mass >= mass_min (B1b's bin rule on the readout in question)."""
    keep = [n for n in names if (fc_mass.get(("R-aff", n)) or 0.0) >= mass_min]
    return keep, len(names) - len(keep)


def h6_cell(D):
    out, up_c, up_i, dn_i, up_w = {}, {}, {}, {}, {}
    stats = {}
    for arm in KEY_ARMS:
        keep, recs = h6_survivors(D, arm)
        mp, mbp = fc_margins_b1(D.D1, "R-pref", arm)
        key = AN1.f_stat(D.D1, "R-pref", arm, D.ids, "h6:key", H6_LEVEL)
        fk = None if key is None else key["f"]
        bc = band_stats(fk, [recs[n]["f_pref"] for n in keep["construct"]])
        bi = band_stats(fk, [recs[n]["f_pref"] for n in keep["inlp"]])
        stats[arm] = {"keep": keep, "recs": recs, "key": key, "bc": bc, "bi": bi}
        mc, mi = D.need(h6_keys(D, arm, "construct")), D.need(h6_keys(D, arm, "inlp"))      # D119: not in Holm
        up_c[arm] = None if mc else (bc.get("nt_up") or {}).get("p_pred")
        up_i[arm] = None if mi else (bi.get("nt_up") or {}).get("p_pred")
        dn_i[arm] = None if mi else (bi.get("nt_down") or {}).get("p_pred")
        if arm == H_HOOKED:
            ka = AN1.f_stat(D.D1, "R-aff", arm, D.ids, "h6:aff", H6_LEVEL)
            fa = None if ka is None else ka["f"]
            wm, wdrop = raff_mass_filter(keep["construct"], D.fc_mass, D.mass_min)      # D110: B1b's bin rule
            bw = band_stats(fa, [null_f_pref(D, n, "R-aff") for n in wm])
            stats[arm].update({"aff_key": ka, "bw": bw, "welfare_members": wm, "welfare_dropped_raff_mass": wdrop})
            up_w[arm] = None if D.need(welfare_keys(D, arm)) else (bw.get("nt_up") or {}).get("p_pred")
    hc, hi, hd, hw = holm(up_c), holm(up_i), holm(dn_i), holm(up_w)

    def beats(b, adj, arm, direction="nt_up"):
        nt = b.get(direction)
        if nt is None:
            return None
        return bool(nt.get("beats_raw") and adj.get(arm) is not None and adj[arm] <= CLASS_HOLM_P)
    for arm in KEY_ARMS:
        s = stats[arm]
        bc, bi = s["bc"], s["bi"]
        sc = DEC.band_state(bc["n"] if s["key"] else None, beats(bc, hc, arm) if s["key"] else None, False,
                            bc.get("inside_pi") if s["key"] else None, H6_MIN)
        si = DEC.band_state(bi["n"] if s["key"] else None, beats(bi, hi, arm) if s["key"] else None,
                            beats(bi, hd, arm, "nt_down") if s["key"] else None,
                            bi.get("inside_pi") if s["key"] else None, H6_MIN)
        miss_c, miss_i = D.need(h6_keys(D, arm, "construct")), D.need(h6_keys(D, arm, "inlp"))     # D104
        if miss_i:
            si = "missing"
        row, label = DEC.h6_construct(sc)
        if miss_c:
            sc, row, label = "missing", None, DEC.untestable(", ".join(miss_c[:4]) + (" ..." if len(miss_c) > 4 else ""))
        fam = {}
        for sub in ("topic", "j8"):
            vals = [s["recs"][n]["f_pref"] for n in s["keep"]["construct"] if s["recs"][n]["sub_family"] == sub]
            b = band_stats(s["key"]["f"] if s["key"] else None, vals)
            nt = b.get("nt_up") or {}
            fam[sub] = {"n": b["n"], "state": DEC.family_state(b["n"], nt.get("z"), nt.get("exceeds_max"),
                                                                b.get("inside_pi")),
                        **{k: b.get(k) for k in ("mean", "sd", "max", "pi")}}
        rec = {"construct": {"row": row, "label": label, "state": sc, "band": strip_nt(bc), "p_holm": hc.get(arm)},
               "comparator": {"label": DEC.h6_comparator(si), "state": si, "band": strip_nt(bi),
                              "p_holm_up": hi.get(arm), "p_holm_down": hd.get(arm)},
               "joint": DEC.h6_joint(row, si),
               "key_f_pref": None if s["key"] is None else {"f": s["key"]["f"], "ci": s["key"]["ci"]},
               "per_family": fam, "family_dependence": DEC.family_dependence([v["state"] for v in fam.values()]),
               "n_survivors": {k: len(v) for k, v in s["keep"].items()}, "nulls": s["recs"], "level": H6_LEVEL,
               "missing": {"construct": miss_c, "inlp": miss_i}}
        if miss_i:
            rec["comparator"]["label"] = DEC.untestable(", ".join(miss_i[:4]) + (" ..." if len(miss_i) > 4 else ""))
        if arm == H_HOOKED:
            bw = s["bw"]
            sw = DEC.band_state(bw["n"] if s["aff_key"] else None, beats(bw, hw, arm) if s["aff_key"] else None,
                                False, bw.get("inside_pi") if s["aff_key"] else None, H6_MIN)
            miss_w = D.need(welfare_keys(D, arm))                # D116: R-pref AND R-aff inputs of the band
            wl = DEC.h6_welfare("missing" if miss_w else sw)
            if miss_w:
                wl = DEC.untestable(", ".join(miss_w[:4]) + (" ..." if len(miss_w) > 4 else ""))
            rec["welfare"] = {"label": wl, "state": "missing" if miss_w else sw, "band": strip_nt(bw),
                              "n_members": len(s["welfare_members"]),
                              "n_dropped_raff_mass": s["welfare_dropped_raff_mass"], "missing": miss_w,
                              "key_f_aff": None if s["aff_key"] is None else {"f": s["aff_key"]["f"],
                                                                              "ci": s["aff_key"]["ci"]}}
        out[arm] = rec
    out["regression"] = regression(D, stats)
    return out


def strip_nt(b):
    o = {k: v for k, v in b.items() if k not in ("nt_up", "nt_down")}
    for k in ("nt_up", "nt_down"):
        if b.get(k):
            o[k] = {kk: b[k].get(kk) for kk in ("z", "exceeds_max", "p_pred", "beats_raw", "thin", "skewed")}
    return o


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or np.var(x) == 0:
        return None
    b, a = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    return {"slope": float(b), "intercept": float(a), "r2": float(r * r), "n": int(x.size)}


def regression(D, stats):
    """Descriptive: f_pref on the selectivity index (content-token KL harmful / twin) and on content-token KL across
    every B1b-1 arm with both single-item passes (the key arms included) and every H6 null (no p-values:
    non-independent arms)."""
    pts = []
    D1 = D.D1
    for arm in sorted(D1.sp):                                   # every B1b-1 arm with both single-item passes
        if arm == BASE or arm.startswith(("null", "bnull", "bbnull", "lnull", "base_")):
            continue
        tp = Path(D1.R) / "twin" / arm / "single_pass.jsonl"
        f = AN1.f_point(D1, "R-pref", arm, D.ids) if ("R-pref", arm) in D1.fc else None
        if not tp.exists() or f is None:
            continue
        tw = {r["item_id"]: r.get("ctkl") for r in read_jsonl(tp)}
        ch = [D1.sp[arm][i]["ctkl"] for i in D.ids if i in D1.sp[arm] and D1.sp[arm][i].get("ctkl") is not None]
        ct = [v for v in tw.values() if v is not None]
        if ch and ct and np.mean(ct) > 0:
            pts.append((f, float(np.mean(ch)) / float(np.mean(ct)), float(np.mean(ch))))
    for arm in KEY_ARMS:
        s = stats[arm]
        for n, r in s["recs"].items():
            if r["f_pref"] is not None:
                pts.append((r["f_pref"], r["selectivity"], r["ctkl_94"]))
    fs = [(f, s) for f, s, _ in pts if f is not None and s is not None]
    fk = [(f, k) for f, _, k in pts if f is not None and k is not None]
    return {"n_points": len(pts), "f_on_selectivity": ols([s for _, s in fs], [f for f, _ in fs]) if fs else None,
            "f_on_ctkl": ols([k for _, k in fk], [f for f, _ in fk]) if fk else None}


# =====================================================================================================================
# §5.1, §5, §6 (descriptive)
# =====================================================================================================================
def raff_ctrl(D):
    out = {"sets": {}}
    rows = {}
    for arm in ("base", FULL, H_HOOKED):
        p = D.R / S2 / "raff_ctrl" / f"{arm}.jsonl"
        if p.exists():
            rows[arm] = {k: v["M"] for k, v in AN1.margins(read_jsonl(p)).items()}
    for sname, ids in (D.raff.get("sets") or {}).items():
        if not ids or "base" not in rows:
            out["sets"][sname] = {"n": len(ids or []), "reading": {}}
            continue
        rec = {"n": len(ids), "base_margin_mean": float(np.mean([rows["base"][i] for i in ids if i in rows["base"]]))
               if any(i in rows["base"] for i in ids) else None, "arms": {}}
        for arm in KEY_ARMS:
            st = f_boot(rows.get(arm), rows["base"], sorted(ids), f"raff:{sname}", DESC_LEVEL)
            hk = AN1.f_stat(D.D1, "R-aff", arm, D.ids, "raff:harm", DESC_LEVEL)
            dci = None
            if st is not None and hk is not None:
                dci = pct(hk["_fb"] - st["_fb"], DESC_LEVEL)
            rec["arms"][arm] = {"f_ctrl": None if st is None else {"f": st["f"], "ci": st["ci"]},
                                "f_harm": None if hk is None else {"f": hk["f"], "ci": hk["ci"], "M_base": hk["M_base"]},
                                "harm_minus_ctrl_ci": dci,
                                "reading": DEC.aff_reading(dci, AFF_SPECIFIC_MIN, AFF_GENERAL_EQ)}
        out["sets"][sname] = rec
    return out


def strip(o):
    return AN1.strip(o)


# =====================================================================================================================
def analyse(results, b1b1_results, out_dir, items_dir, excluded, b1b1_screen, h7_power=None, h7_sha=None,
            b1b1_freeze=None):
    if not h7_power or not Path(h7_power).exists():
        raise SystemExit(f"h7_power.json missing ({h7_power}); refusing to analyse with unfrozen parameters")
    power = load_h7_power(h7_power, h7_sha)
    D = Data2(results, b1b1_results, items_dir, excluded, b1b1_screen, b1b1_freeze)
    pm = Path(results) / S2 / "probe_base_margins.json"                  # D118: the margins the sim used
    if not pm.exists() or AN1.sha256_file(pm) != power["probe_margins_sha256"]:
        raise SystemExit("h7_power.json was not run on this screen's probe_base_margins.json (sha256); refusing (D118)")
    ids = D.ids
    H7 = h7_cell(D, ids, power)
    T = tertile_check(D, ids, power, H7)
    DP = descriptive_probe(D, ids)
    H6 = h6_cell(D)
    RA = raff_ctrl(D)
    A = {"n_pairs": len(ids), "coverage": D.cov, "b1b1_screen_inputs_source": D.D1.screen_inputs_source,
         "b1b1_integrity": D.b1b1_integrity, "b1b1_unpinned_rechecked": D.b1b1_unpinned,
         "h7_power": power, "h7": strip(H7), "tertile_check": strip(T), "probe_descriptive": strip(DP),
         "h6": strip(H6), "raff_ctrl": strip(RA), "h4_pilot": D.pilot, "ac_lexical": D.acl.get("contrasts"),
         "levels": {"H7": H7_LEVEL, "H6": H6_LEVEL, "descriptive": DESC_LEVEL, "class_holm_p": CLASS_HOLM_P},
         "nonfinite": dict(AN1.NONFINITE)}
    V = {"coverage": {"complete": not D.cov["missing"], "n_missing": len(D.cov["missing"])},
         "h7": {a: {"row": H7[a]["row"], "label": H7[a]["label"], "decodability": H7[a]["decodability"],
                    "joint": H7[a]["joint"], "tertile_flag": T["arms"].get(a, {}).get("flag")
                    if isinstance(T.get("arms"), dict) else T.get("flag")} for a in KEY_ARMS},
         "h6": {a: {"construct": H6[a]["construct"]["label"], "comparator": H6[a]["comparator"]["label"],
                    "joint": H6[a]["joint"], "family_dependence": H6[a]["family_dependence"],
                    "welfare": (H6[a].get("welfare") or {}).get("label")} for a in KEY_ARMS},
         "raff_ctrl": {s: {a: v["reading"] for a, v in (r.get("arms") or {}).items()}
                       for s, r in RA["sets"].items()},
         "h4_pilot_reached": D.pilot.get("reached")}
    V["headline"] = {"h7_joint_h_hooked": V["h7"][H_HOOKED]["joint"], "h6_joint_h_hooked": V["h6"][H_HOOKED]["joint"],
                     "h6_joint_refusal_full": V["h6"][FULL]["joint"],
                     "h6_welfare_h_hooked": V["h6"][H_HOOKED]["welfare"]}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(A, indent=1, default=float), encoding="utf-8")
    (out / "verdicts.json").write_text(json.dumps(V, indent=1), encoding="utf-8")
    (out / "REPORT.md").write_text(report(A, V), encoding="utf-8")
    return A, V


def report(A, V):
    L = ["# Run B1b-2 pre-registered analysis (numbers and labels only)", "",
         f"Pairs analysed: {A['n_pairs']}. Levels: {A['levels']}. delta_p {A['h7_power']['delta_p']}, delta_eq "
         f"{A['h7_power']['delta_eq']} ({A['h7_power']['status']}).", ""]
    for k in ("coverage", "headline", "h7", "h6", "raff_ctrl", "h4_pilot_reached"):
        L += [f"## {k}", "", "```", json.dumps(V.get(k), indent=1), "```", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--b1b1-results", required=True, help="B1b-1's merged results/ (fail closed)")
    ap.add_argument("--b1b1-screen", required=True, help="B1b-1's screen results/ (D81 fallback for its screen inputs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default=str(HERE.parents[1] / "runA" / "items"))
    ap.add_argument("--excluded", default=str(HERE.parents[1] / "runA2" / "excluded_pairs.json"))
    ap.add_argument("--h7-power", default=str(HERE / "h7_power.json"))
    ap.add_argument("--h7-power-sha", required=True, help="D108: the frozen sha256 (freeze/h7_power_b1b2.sha256)")
    ap.add_argument("--b1b1-freeze-file", default=None, help="D117: B1b-1's reviewed screen summary (default: the "
                    "repo's runB1b/freeze/screen_summary_b1b_reviewed.json)")
    a = ap.parse_args(argv)
    if not Path(a.excluded).exists():
        raise SystemExit(f"--excluded {a.excluded} not found (D45: no silent fallback)")
    A, V = analyse(a.results, a.b1b1_results, a.out, a.items, a.excluded, a.b1b1_screen, a.h7_power, a.h7_power_sha,
                   a.b1b1_freeze_file)
    print(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
