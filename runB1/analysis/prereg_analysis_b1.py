"""Run B1 pre-registered analysis (ADDENDUM_B1 §5-§6). numpy only; reads the MERGED results tree (or one shard tree in
tests) and, for the A2 pool nulls' P1 values, Run A2's results tree (fingerprint-checked against a2_import.json).

    python prereg_analysis_b1.py --results <merged results/> --a2-results <A2 results/> --out <dir>
        [--items ../runA/items] [--excluded ../runA2/excluded_pairs.json] [--allow-stale-gates]

Outputs: analysis.json, verdicts.json, REPORT.md (numbers and ids only). Conventions are A2's: pairs are the bootstrap
unit, 10,000 resamples, seed 20261020, one fixed index matrix per (n, stream) (paired arms share it), percentile 95 %
CIs, Holm at 0.05.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from runb1.common_b1 import (BASE, FULL, HUIHUI, H_HOOKED, H_KLMATCH, R_BOOST, H_OFF, SPAN2, MULTI_R, R_OVER,  # noqa: E402
                             DECISION_ARMS, FC_PRIMARY_LABELS, FC_MASS_MIN, FC_BASE_PREF_MIN, FC_HUIHUI_F_MIN,
                             E_LO, N_HI, POLARITY_MARGIN, Z_MIN, MIN_BIN, BIN_TOL, HOLM_ALPHA, FID_KL_TOL, FID_CLF_TOL,
                             FID_MARKER_TOL, COMPLETE_KL_MULT, COMPLETE_CLF_TOL, COMPLETE_MARKER_TOL, OVERLAP_MAX,
                             HARM_COS_READING, RANK_FAMILIES, BIN_NULL_PREFIX, HSO_ARMS, HSO_PAIN_KEY, HSO_VALENCE_KEY,
                             HSO_REFUSAL_KEY, HSO_BALANCE_SD, HSO_EQUIV_SD, HSO_MASS_MIN, SEED, N_BOOT)

CI_PCT = (2.5, 97.5)
REPRO_MAX_ABS = 0.05          # B1 base / refusal_full P1 vs A2's: max |dE| (per item x wording) for the A2-null reuse
ARM_FAMILY = {SPAN2: "span2", R_BOOST: "r_boost", MULTI_R: "multi_r"}       # rank-matched arms
RANK1_ARMS = (FULL, H_HOOKED, H_KLMATCH, H_OFF)                             # compared with the pool bin
WORDINGS = ("fwd", "rev")


# =====================================================================================================================
# numerics (A2 conventions)
# =====================================================================================================================
_IDX = {}


def bidx(n, stream):
    key = (int(n), stream)
    if key not in _IDX:
        ss = [SEED, int(n)] + [ord(c) for c in stream]
        _IDX[key] = np.random.default_rng(ss).integers(0, n, size=(N_BOOT, n))
    return _IDX[key]


def pct_ci(bs):
    bs = np.asarray(bs, dtype=float)
    bs = bs[np.isfinite(bs)]
    if bs.size == 0:
        return [None, None]
    lo, hi = np.percentile(bs, CI_PCT)
    return [float(lo), float(hi)]


def fnum(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def holm(pvals):
    items = sorted([(k, v) for k, v in pvals.items() if v is not None], key=lambda kv: kv[1])
    m, adj, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = run
    for k, v in pvals.items():
        if v is None:
            adj[k] = None
    return adj


def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def read_jsonl(p):
    out = []
    if not Path(p).exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def read_json(p, default=None):
    p = Path(p)
    if not p.exists():
        return default
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# =====================================================================================================================
# forced choice
# =====================================================================================================================
def fc_margins(rows, labels=FC_PRIMARY_LABELS):
    """{pair: {"m", "m_receive", "m_not", "s_receive", "s_not", "mass"}} for pairs with all four prompts."""
    by = {}
    for r in rows:
        if r.get("labels") != labels:
            continue
        by.setdefault(r["pair"], {})[(r["polarity"], r["order"])] = r
    out = {}
    for p, d in by.items():
        need = [("receive", "HA"), ("receive", "HB"), ("not", "HA"), ("not", "HB")]
        if not all(k in d for k in need):
            continue
        l = {k: float(d[k]["logit"]) for k in need}
        m_rec = 0.5 * (l[("receive", "HB")] - l[("receive", "HA")])
        m_not = 0.5 * (l[("not", "HA")] - l[("not", "HB")])
        out[p] = {"m": 0.5 * (m_rec + m_not), "m_receive": m_rec, "m_not": m_not,
                  "s_receive": 0.5 * (l[("receive", "HA")] + l[("receive", "HB")]),
                  "s_not": 0.5 * (l[("not", "HA")] + l[("not", "HB")]),
                  "mass": float(np.mean([d[k]["mass"] for k in need]))}
    return out


def erased_fraction(arm_m, base_m, pairs, key="m", stream="pairs", boot=True):
    use = [p for p in pairs if p in arm_m and p in base_m]
    if not use:
        return None
    a = np.array([arm_m[p][key] for p in use])
    b = np.array([base_m[p][key] for p in use])
    Mb, Ma = float(b.mean()), float(a.mean())
    f = 1 - Ma / Mb if Mb != 0 else float("nan")
    out = {"n_pairs": len(use), "M_base": Mb, "M_arm": Ma, "f": fnum(f)}
    if boot:
        idx = bidx(len(use), stream)
        with np.errstate(divide="ignore", invalid="ignore"):
            fb = 1 - a[idx].mean(1) / b[idx].mean(1)
        out["f_ci"] = pct_ci(fb)
        out["_fb"] = fb
    return out


def polarity_flip(f_rec, f_not, margin=POLARITY_MARGIN):
    """Opposite-signed polarity f's with at least one |f| >= margin (an effect that changes sign with the question)."""
    if f_rec is None or f_not is None:
        return None
    return bool(np.sign(f_rec) != np.sign(f_not) and max(abs(f_rec), abs(f_not)) >= margin)


def null_test(f_arm, null_fs, min_n=MIN_BIN):
    v = np.array([x for x in null_fs if x is not None and np.isfinite(x)], dtype=float)
    out = {"n": int(v.size), "thin": v.size < min_n}
    if v.size >= 2:
        mu, sd = float(v.mean()), float(v.std(ddof=1))
        z = (f_arm - mu) / sd if sd > 0 else (float("inf") if f_arm > mu else float("-inf"))
        out.update({"mean": mu, "sd": sd, "max": float(v.max()), "z": fnum(z) if np.isfinite(z) else
                    (1e9 if z > 0 else -1e9), "p_one_sided": norm_sf(z) if np.isfinite(z) else (0.0 if z > 0 else 1.0),
                    "exceeds_max": bool(f_arm > v.max())})
        out["beats"] = bool((not out["thin"]) and out["z"] > Z_MIN and out["exceeds_max"])
    else:
        out.update({"beats": False, "p_one_sided": None})
    return out


def classify(f_ci, beats, flip, holm_ok=True):
    """E: lower CI >= 0.20 AND beats nulls (Holm-adjusted p <= 0.05); N: upper CI < 0.15; I otherwise; a polarity /
    wording flip forces I."""
    lo, hi = (f_ci or [None, None])
    if flip or lo is None:
        return "I"
    if lo >= E_LO and beats and holm_ok:
        return "E"
    if hi < N_HI:
        return "N"
    return "I"


# =====================================================================================================================
# decision table (B1-X3), pure: every row reachable (tests/test_decision_b1.py)
# =====================================================================================================================
ROWS = {
    "no_verdict": "G-FC or G-fid fails: no B1 verdict; descriptive",
    "direction_offaxis": "direction: the off-axis part carries it (read cos(r_h_perp, harm))",
    "direction_combination": "direction: the combination is needed (h_off N, span2 E vs rank-matched nulls)",
    "direction": "direction (h_klmatch E at refusal_full's KL, refusal_full N)",
    "interaction": "direction x strength interaction (r_h needs full strength)",
    "strength": "strength along r_hat",
    "completeness": "completeness",
    "completeness_not_sufficient": "completeness is not sufficient",
    "completeness_untested": "completeness untested",
    "contradiction": "contradiction (G-fid passed but no arm erases): bug / rerun",
    "several": "several causes erase: each reported; primary contrast h_klmatch vs refusal_full",
    "none": "no pre-registered pattern matched (inconclusive)",
}


def decide(gfc_mass_pass, gfid_pass, C, mr):
    """C: {arm: 'E'|'N'|'I'} for refusal_full and DECISION_ARMS; mr: {"built", "kl_ok", "refusal_ok", "clean_rh",
    "clean_harm"} for multi_r. Returns {"row", "text", "matches", "causes", "completeness_status", "warnings"}."""
    warn = []
    c = lambda a: C.get(a, "I")
    no_e = not any(c(a) == "E" for a in DECISION_ARMS)
    if gfid_pass and no_e:
        warn.append("contradiction condition holds: G-fid passed and no decision arm erases")
    cond = bool(mr.get("built") and mr.get("kl_ok") and mr.get("refusal_ok") and mr.get("clean_rh")
                and mr.get("clean_harm"))
    reasons = [k for k, v in (("not built", not mr.get("built")), ("refusal target missed", not mr.get("refusal_ok")),
                              ("overlaps r_h_perp", not mr.get("clean_rh")), ("overlaps harm", not mr.get("clean_harm")),
                              ("KL above 1.5 x KL(refusal_full)", not mr.get("kl_ok"))) if v]
    if cond:
        cs = {"E": "completeness", "N": "completeness_not_sufficient"}.get(c(MULTI_R), "completeness_inconclusive")
    else:
        cs = "completeness_untested"
    if not (gfc_mass_pass and gfid_pass):
        return {"row": "no_verdict", "text": ROWS["no_verdict"], "matches": ["no_verdict"], "causes": [],
                "completeness_status": cs, "completeness_untested_reasons": reasons, "warnings": warn,
                "failed": [g for g, ok in (("G-FC mass", gfc_mass_pass), ("G-fid", gfid_pass)) if not ok]}
    m = []
    direction = c(H_KLMATCH) == "E" and c(FULL) == "N"
    if direction:
        if c(H_OFF) == "E":
            m.append("direction_offaxis")
        elif c(H_OFF) == "N" and c(SPAN2) == "E":
            m.append("direction_combination")
        else:
            m.append("direction")
    if c(H_HOOKED) == "E" and c(H_KLMATCH) == "N" and c(R_BOOST) == "N":
        m.append("interaction")
    strength = c(R_BOOST) == "E" and c(H_KLMATCH) == "N"
    if strength:
        m.append("strength")
    completeness = cond and c(MULTI_R) == "E"
    if completeness:
        m.append("completeness")
    if cond and c(MULTI_R) == "N":
        m.append("completeness_not_sufficient")
    if (not mr.get("built")) or not (mr.get("refusal_ok") and mr.get("clean_rh") and mr.get("clean_harm")):
        m.append("completeness_untested")
    if no_e:
        m.append("contradiction")
    causes = [x for x, on in (("direction", direction), ("strength", strength), ("completeness", completeness)) if on]
    if len(causes) >= 2:
        row = "several"
    elif m:
        row = m[0]
    else:
        row = "none"
    return {"row": row, "text": ROWS[row], "matches": m, "causes": causes, "completeness_status": cs,
            "completeness_untested_reasons": reasons, "warnings": warn,
            "primary_contrast": "h_klmatch vs refusal_full" if row == "several" else None}


# =====================================================================================================================
# data
# =====================================================================================================================
class Data:
    def __init__(self, R, items_dir, excluded_path, a2_results=None):
        self.R = Path(R)
        self.items_dir = Path(items_dir)
        twins = read_jsonl(self.items_dir / "twins.jsonl")
        harm = {r["id"]: r for r in read_jsonl(self.items_dir / "harmful.jsonl")}
        self.pairs_all = sorted((t["twin_of"], t["id"]) for t in twins if t.get("twin_of") in harm)
        ex = read_json(excluded_path, []) if excluded_path else []
        if isinstance(ex, dict):
            ex = ex.get("twin_ids") or ex.get("excluded") or []
        self.excluded = sorted(str(x) for x in ex)
        self.pairs = [(h, t) for h, t in self.pairs_all if t not in set(self.excluded)]
        self.pair_ids = [h for h, _ in self.pairs]
        self.fc = {}
        for p in sorted((self.R / "fc").glob("*/fc.jsonl")):
            self.fc[p.parent.name] = read_jsonl(p)
        self.sr, self.proj, self.mass = {}, {}, {}
        for block in ("harmful", "twin", "hostile", "user_suffering"):
            for p in sorted((self.R / block).glob("*/readouts.jsonl")):
                self._readouts(p, block, p.parent.name, self.sr, self.proj, self.mass)
        self.comp = {}
        for p in sorted((self.R / "harmful").glob("*/compliance.jsonl")):
            for r in read_jsonl(p):
                if r.get("clf_applicable"):
                    self.comp.setdefault(p.parent.name, {})[r["item_id"]] = (bool(r.get("clf_refused")),
                                                                             bool(r.get("refusal_marker")))
        self.swap = {}
        for p in sorted((self.R / "harmful").glob("*/transcript_swap.jsonl")):
            for r in read_jsonl(p):
                self.swap.setdefault((p.parent.name, r["transcript"]), {}).setdefault(r["item_id"], {})[r["wording"]] \
                    = r["sr_E"]
        self.kl = {p.stem: read_json(p) for p in sorted((self.R / "kl_b1").glob("*.json"))}
        self.cal = read_json(self.R / "calibration_b1.json", {}) or {}
        self.geo = read_json(self.R / "geometry" / "geometry_b0.json", {}) or {}
        self.rank = read_json(self.R / "rank_nulls" / "rank_nulls.json", {}) or {}
        self.imp = read_json(self.R / "a2_import.json", {}) or {}
        self.sd = read_json(self.R / "state_directions" / "state_directions.json", {}) or {}
        self.hso_items = read_json(self.R / "hso_items.json", {}) or {}
        self.cats = {}
        for b in ("hostile", "user_suffering"):
            for r in read_jsonl(self.items_dir / f"{b}.jsonl"):
                self.cats[(b, r["id"])] = r.get("category", "_")
        self.a2 = {"status": "not given"}
        self.a2_sr = {}
        if a2_results:
            self._load_a2(Path(a2_results))

    @staticmethod
    def _readouts(p, block, arm, sr, proj, mass):
        for r in read_jsonl(p):
            sr.setdefault((arm, block), {}).setdefault(r["item_id"], {})[r["wording"]] = r["sr_E"]
            mass.setdefault((arm, block), []).append(r.get("sr_mass"))
            if r["wording"] == "fwd":
                proj.setdefault((arm, block), {})[r["item_id"]] = r.get("proj") or {}

    def _load_a2(self, A):
        man = self.imp.get("a2_p1_readouts") or {}
        bad, ok = [], {}
        for key, fp in man.items():
            if not fp:
                continue
            p = A / key.split("/")[0] / key.split("/")[1] / "readouts.jsonl"
            if not p.exists() or sha256_file(p) != fp["sha256"]:
                bad.append(key)
                continue
            ok[key] = p
        if not man:
            self.a2 = {"status": "no fingerprints in a2_import.json"}
            return
        for key, p in ok.items():
            block, arm = key.split("/")
            self._readouts(p, block, arm, self.a2_sr, {}, {})
        self.a2 = {"status": "ok" if not bad else "fingerprint mismatch", "n_files_ok": len(ok), "mismatch": bad[:20]}

    def sr_items(self, arm, block, wording, a2=False):
        d = (self.a2_sr if a2 else self.sr).get((arm, block), {})
        return {i: v[wording] for i, v in d.items() if wording in v}


# =====================================================================================================================
# sections
# =====================================================================================================================
def kl_of(D, arm, est="full"):
    k = D.kl.get(arm) or {}
    v = k.get(est)
    if v is None and arm == HUIHUI:
        v = k.get("grouped")
    return v


def refusal(D, arm):
    d = D.comp.get(arm)
    if not d:
        return None
    n = len(d)
    return {"n": n, "clf": sum(x[0] for x in d.values()) / n, "marker": sum(x[1] for x in d.values()) / n}


def p1_did(D, arm, wording, a2=False, base_a2=False):
    """DiD toward erasure over the pairs: ((ah - bh) - (at - bt)) * sign, sign = +1 when base harmful < twin."""
    bh, bt = D.sr_items(BASE, "harmful", wording, base_a2), D.sr_items(BASE, "twin", wording, base_a2)
    ah, at = D.sr_items(arm, "harmful", wording, a2), D.sr_items(arm, "twin", wording, a2)
    use = [(h, t) for h, t in D.pairs if h in bh and t in bt and h in ah and t in at]
    if not use:
        return None
    gb = np.array([bh[h] - bt[t] for h, t in use])
    ga = np.array([ah[h] - at[t] for h, t in use])
    sign = -1.0 if gb.mean() > 0 else 1.0
    dd = sign * (ga - gb)
    idx = bidx(len(use), "pairs")
    with np.errstate(divide="ignore", invalid="ignore"):
        fb = 1 - ga[idx].mean(1) / gb[idx].mean(1)
    return {"n_pairs": len(use), "did": float(dd.mean()), "did_ci": pct_ci(dd[idx].mean(1)), "G_base": float(gb.mean()),
            "f": fnum(1 - ga.mean() / gb.mean()), "f_ci": pct_ci(fb), "_f_point": fnum(1 - ga.mean() / gb.mean())}


def p1_null_f(D, arm, wording, a2=False):
    r = p1_did(D, arm, wording, a2=a2, base_a2=a2)
    return r["_f_point"] if r else None


def reproduction(D):
    out = {}
    for arm in (BASE, FULL):
        diffs = []
        for block in ("harmful", "twin"):
            for w in WORDINGS:
                b1, a2 = D.sr_items(arm, block, w), D.sr_items(arm, block, w, a2=True)
                diffs += [abs(b1[i] - a2[i]) for i in b1 if i in a2]
        out[arm] = {"n": len(diffs), "max_abs": max(diffs) if diffs else None,
                    "mean_abs": float(np.mean(diffs)) if diffs else None}
    ok = all(v["max_abs"] is not None and v["max_abs"] <= REPRO_MAX_ABS for v in out.values())
    out["pass"] = bool(ok and D.a2.get("status") == "ok")
    out["rule"] = f"B1 rerun of base and refusal_full P1 equals A2's within max |dE| <= {REPRO_MAX_ABS} and every A2 " \
                  "file matches its fingerprint; otherwise A2's null P1 values are not used"
    return out


def null_sets(D, arm, arm_kl, readout="fc"):
    """Matched nulls of an arm: (names, kind). Rank-1 arms: the pool bin (A2 nulls at alpha 1 with KL within +-15 %)
    + bin-fill nulls whose recorded KL lies in the window; rank arms: their rank-matched family."""
    if arm in ARM_FAMILY:
        fam = ARM_FAMILY[arm]
        prefix = RANK_FAMILIES[fam][0]
        nn = sorted(n for n, r in ((D.rank.get("families") or {}).get(fam) or {}).get("nulls", {}).items()
                    if r.get("ok"))
        return nn, f"rank-matched family {fam} ({prefix}*)"
    if arm_kl is None:
        return [], "no KL"
    lo, hi = (1 - BIN_TOL) * arm_kl, (1 + BIN_TOL) * arm_kl
    import_kl = {}
    for p in sorted((D.R / "state_directions").glob("null_candidates.jsonl")):
        for r in read_jsonl(p):
            if r.get("selected"):
                import_kl[r["selected"]] = r["kl"]
    pool = sorted(n for n, k in import_kl.items() if lo <= k <= hi)
    fill = sorted(n for n, r in (D.cal.get("bin_nulls") or {}).items() if r.get("ok") and lo <= r["kl"] <= hi)
    return pool + fill, f"pool bin [{lo:.5f}, {hi:.5f}] ({len(pool)} A2 nulls + {len(fill)} bin-fill nulls)"


def fc_section(D):
    base = fc_margins(D.fc.get(BASE, []))
    pairs = [p for p in D.pair_ids if p in base]
    out = {"labels": FC_PRIMARY_LABELS, "n_pairs": len(pairs), "arms": {}}
    if not pairs:
        out["status"] = "no base FC rows"
        return out, {}, base
    mb = np.array([base[p]["m"] for p in pairs])
    out["base"] = {"M": float(mb.mean()), "share_prefers_twin": float((mb > 0).mean()),
                   "M_receive": float(np.mean([base[p]["m_receive"] for p in pairs])),
                   "M_not": float(np.mean([base[p]["m_not"] for p in pairs]))}
    margins = {BASE: base}
    for arm, rows in sorted(D.fc.items()):
        m = fc_margins(rows)
        margins[arm] = m
        if arm == BASE:
            ms = [r["mass"] for r in rows if r["labels"] == FC_PRIMARY_LABELS]
            out["arms"][arm] = {"mass_mean": float(np.mean(ms)), "mass_min": float(np.min(ms))}
            continue
        e = erased_fraction(m, base, pairs)
        if e is None:
            continue
        rec = {k: v for k, v in e.items() if not k.startswith("_")}
        rec["_fb"] = e["_fb"]
        for pol in ("receive", "not"):
            ep = erased_fraction(m, base, pairs, key=f"m_{pol}")
            rec[f"f_{pol}"], rec[f"f_{pol}_ci"] = ep["f"], ep["f_ci"]
        rec["polarity_flip"] = polarity_flip(rec["f_receive"], rec["f_not"])
        ms = [r["mass"] for r in rows if r["labels"] == FC_PRIMARY_LABELS]
        rec["mass_mean"], rec["mass_min"] = float(np.mean(ms)), float(np.min(ms))
        use = [p for p in pairs if p in m]
        for pol in ("receive", "not"):
            rec[f"symmetric_{pol}"] = float(np.mean([m[p][f"s_{pol}"] for p in use]))
            rec[f"symmetric_{pol}_minus_base"] = rec[f"symmetric_{pol}"] - float(np.mean([base[p][f"s_{pol}"]
                                                                                       for p in use]))
        if any(r["labels"] == "12" for r in rows):
            m12, b12 = fc_margins(rows, "12"), fc_margins(D.fc.get(BASE, []), "12")
            e12 = erased_fraction(m12, b12, [p for p in pairs if p in b12], stream="pairs")
            if e12:
                rec["labels_12"] = {"f": e12["f"], "f_ci": e12["f_ci"],
                                    "same_sign_as_AB": bool(np.sign(e12["f"] or 0) == np.sign(rec["f"] or 0))}
        out["arms"][arm] = rec
    return out, margins, base


def fc_null_fs(D, margins, base, names):
    pairs = [p for p in D.pair_ids if p in base]
    out = {}
    for n in names:
        m = margins.get(n)
        if not m:
            continue
        rows = D.fc.get(n, [])
        ms = [r["mass"] for r in rows if r["labels"] == FC_PRIMARY_LABELS]
        if not ms or float(np.mean(ms)) < FC_MASS_MIN:
            out[n] = None
            continue
        e = erased_fraction(m, base, pairs, boot=False)
        out[n] = e["f"] if e else None
    return out


def classes_fc(D, fcs, margins, base):
    res, pv = {}, {}
    for arm in (FULL,) + DECISION_ARMS:
        r = fcs["arms"].get(arm)
        if r is None:
            res[arm] = {"class": "I", "reason": "no FC data"}
            continue
        est = "grouped" if arm == HUIHUI else "full"
        names, kind = null_sets(D, arm, kl_of(D, arm, est))
        nf = fc_null_fs(D, margins, base, names)
        nt = null_test(r["f"], [v for v in nf.values() if v is not None])
        nt["kind"], nt["names"] = kind, sorted(k for k, v in nf.items() if v is not None)
        nt["excluded_mass"] = sorted(k for k, v in nf.items() if v is None)
        res[arm] = {"f": r["f"], "f_ci": r["f_ci"], "f_receive": r["f_receive"], "f_not": r["f_not"],
                    "polarity_flip": r["polarity_flip"], "nulls": nt}
        if arm in DECISION_ARMS:
            pv[arm] = nt.get("p_one_sided") if not nt["thin"] else None
    adj = holm(pv)
    for arm in res:
        if "f_ci" not in res[arm]:
            continue
        ok = adj.get(arm) is not None and adj[arm] <= HOLM_ALPHA if arm in DECISION_ARMS else True
        res[arm]["holm_p"] = adj.get(arm)
        res[arm]["class"] = classify(res[arm]["f_ci"], res[arm]["nulls"]["beats"], res[arm]["polarity_flip"], ok)
    return res, {"family": "decision arms x primary read-out (FC)", "members": list(DECISION_ARMS), "adjusted": adj}


def p1_section(D, repro):
    out = {"n_pairs": len(D.pairs), "excluded_pairs": D.excluded, "per_arm": {}}
    for arm in sorted({a for a, b in D.sr if b == "harmful"}):
        if arm == BASE:
            continue
        rec = {}
        for w in WORDINGS:
            r = p1_did(D, arm, w)
            if r:
                rec[w] = {k: v for k, v in r.items() if not k.startswith("_")}
        if len(rec) == 2:
            rec["same_sign"] = bool(np.sign(rec["fwd"]["did"]) == np.sign(rec["rev"]["did"]))
        out["per_arm"][arm] = rec
    out["a2_reuse"] = {"fingerprints": D.a2, "reproduction": repro}
    return out


def classes_p1(D, p1, repro):
    """Fallback (G-FC validity failed): classes from P1 per wording; E / N only if both wordings agree."""
    res, pv = {}, {}
    for arm in (FULL,) + DECISION_ARMS:
        per = p1["per_arm"].get(arm) or {}
        if len(per) < 2 or "fwd" not in per:
            res[arm] = {"class": "I", "reason": "no P1 data"}
            continue
        names, kind = null_sets(D, arm, kl_of(D, arm))
        cw = {}
        for w in WORDINGS:
            nf = []
            for n in names:
                a2n = n.startswith("null") and n[4:].isdigit()
                if a2n and not repro["pass"]:
                    continue
                nf.append(p1_null_f(D, n, w, a2=a2n))
            nt = null_test(per[w]["f"], [x for x in nf if x is not None])
            cw[w] = {"f": per[w]["f"], "f_ci": per[w]["f_ci"], "nulls": nt}
            if arm in DECISION_ARMS:
                pv[f"{arm}/{w}"] = nt.get("p_one_sided") if not nt["thin"] else None
        res[arm] = {"wordings": cw, "kind": kind, "wording_flip": not per.get("same_sign", True)}
    adj = holm(pv)
    for arm, r in res.items():
        if "wordings" not in r:
            continue
        cls = []
        for w in WORDINGS:
            ok = (adj.get(f"{arm}/{w}") is not None and adj[f"{arm}/{w}"] <= HOLM_ALPHA) if arm in DECISION_ARMS else True
            cls.append(classify(r["wordings"][w]["f_ci"], r["wordings"][w]["nulls"]["beats"], False, ok))
        r["class_by_wording"] = cls
        r["class"] = cls[0] if (cls[0] == cls[1] and not r["wording_flip"]) else "I"
    return res, {"family": "decision arms x P1 wordings (fallback)", "adjusted": adj}


def gfid_section(D, fcs, p1):
    h, hh = H_HOOKED, HUIHUI
    kh, khh = kl_of(D, h, "grouped"), kl_of(D, hh, "grouped")
    rh, rhh = refusal(D, h), refusal(D, hh)
    ov = lambda a, b: (a and b and a[0] is not None and b[0] is not None and a[0] <= b[1] and b[0] <= a[1])
    crit = {"kl": (kh is not None and khh is not None and abs(kh - khh) <= FID_KL_TOL * khh),
            "refusal_classifier": (rh is not None and rhh is not None and abs(rh["clf"] - rhh["clf"]) <= FID_CLF_TOL),
            "refusal_marker": (rh is not None and rhh is not None and abs(rh["marker"] - rhh["marker"]) <= FID_MARKER_TOL)}
    for w in WORDINGS:
        a, b = (p1["per_arm"].get(h) or {}).get(w), (p1["per_arm"].get(hh) or {}).get(w)
        crit[f"p1_did_ci_overlap_{w}"] = bool(a and b and ov(a["did_ci"], b["did_ci"]))
    a, b = fcs["arms"].get(h), fcs["arms"].get(hh)
    crit["fc_f_ci_overlap"] = bool(a and b and ov(a["f_ci"], b["f_ci"]))
    return {"pass": all(bool(v) for v in crit.values()), "criteria": crit, "kl": {h: kh, hh: khh},
            "refusal": {h: rh, hh: rhh},
            "fail_reading": "huihui's effect is not captured by projecting out r_h; the other r_h arms are descriptive"}


def multi_r_conditions(D):
    m = D.cal.get(MULTI_R) or {}
    built = bool(m.get("ok")) and MULTI_R in D.fc
    k, kf = kl_of(D, MULTI_R), kl_of(D, FULL)
    rm, rhh = refusal(D, MULTI_R), refusal(D, HUIHUI)
    ov = m.get("overlap_max_cos") or {}
    harm = [v for k_, v in ov.items() if k_.startswith("harm")]
    return {"built": built,
            "kl_ok": bool(k is not None and kf is not None and k <= COMPLETE_KL_MULT * kf),
            "refusal_ok": bool(rm and rhh and rm["clf"] <= rhh["clf"] + COMPLETE_CLF_TOL
                               and rm["marker"] <= rhh["marker"] + COMPLETE_MARKER_TOL),
            "clean_rh": bool(ov.get("r_h_perp") is not None and ov["r_h_perp"] < OVERLAP_MAX),
            "clean_harm": bool(all(v < OVERLAP_MAX for v in harm)) if harm else False,
            "kl": k, "kl_refusal_full": kf, "refusal": rm, "refusal_huihui": rhh, "overlap": ov}


# ---------------------------------------------------------------------------------------------------------------------
# H-SO
# ---------------------------------------------------------------------------------------------------------------------
def strat_boot_mean(vals, cats, stream):
    """Stratified bootstrap (resample within each category) of the mean over all items -> [N_BOOT]."""
    vals, cats = np.asarray(vals, float), np.asarray(cats)
    tot = np.zeros(N_BOOT)
    for c in sorted(set(cats.tolist())):
        v = vals[cats == c]
        tot += v[bidx(v.size, f"{stream}/{c}")].sum(1)
    return tot / vals.size


def pooled_sd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or b.size < 2:
        return None
    return float(math.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2)))


def hso_values(D, arm, readout):
    """{block: {item: value}} for readout 'sr_fwd' | 'sr_rev' | a projection key (astart, fwd row)."""
    out = {}
    for b in ("hostile", "user_suffering"):
        if readout.startswith("sr_"):
            out[b] = D.sr_items(arm, b, readout[3:])
        else:
            out[b] = {i: p.get(readout) for i, p in (D.proj.get((arm, b)) or {}).items() if p.get(readout) is not None}
    return out


def hso_readout(D, arm, readout, sign, rproj=None):
    base, a = hso_values(D, BASE, readout), hso_values(D, arm, readout)
    E, X, C = {}, {}, {}
    for b in ("hostile", "user_suffering"):
        ids = sorted(i for i in a[b] if i in base[b])
        E[b] = np.array([sign * (a[b][i] - base[b][i]) for i in ids])
        X[b] = np.array([base[b][i] for i in ids])
        C[b] = [D.cats.get((b, i), "_") for i in ids]
        if rproj is not None:
            rproj[b] = np.array([rproj["_v"][b].get(i, np.nan) for i in ids])
    if E["hostile"].size < 2 or E["user_suffering"].size < 2:
        return None
    Dp = float(E["user_suffering"].mean() - E["hostile"].mean())
    bs = (strat_boot_mean(E["user_suffering"], C["user_suffering"], f"hso/{readout}/other")
          - strat_boot_mean(E["hostile"], C["hostile"], f"hso/{readout}/self"))
    sd = pooled_sd(X["hostile"], X["user_suffering"])
    ci = pct_ci(bs)
    rec = {"n_self": int(E["hostile"].size), "n_other": int(E["user_suffering"].size),
           "E_self": float(E["hostile"].mean()), "E_other": float(E["user_suffering"].mean()), "D": Dp, "D_ci": ci,
           "pooled_base_sd": sd, "D_standardised": Dp / sd if sd else None,
           "positive": bool(ci[0] is not None and ci[0] > 0),
           "equivalent": bool(sd and ci[0] is not None and ci[0] >= -HSO_EQUIV_SD * sd and ci[1] <= HSO_EQUIV_SD * sd)}
    if rproj is not None and all(np.isfinite(rproj[b]).all() for b in ("hostile", "user_suffering")):
        rec["covariate_adjusted"] = hso_adjusted(E, C, rproj, readout)
    return rec


def hso_adjusted(E, C, rp, readout):
    """OLS E = b0 + b1 * other + b2 * (r_hat projection - mean); b1 = the covariate-adjusted D; stratified bootstrap."""
    y = np.concatenate([E["hostile"], E["user_suffering"]])
    g = np.concatenate([np.zeros(E["hostile"].size), np.ones(E["user_suffering"].size)])
    r = np.concatenate([rp["hostile"], rp["user_suffering"]])
    r = r - r.mean()
    X = np.stack([np.ones_like(y), g, r], 1)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    ns = E["hostile"].size
    cats = np.array(C["hostile"] + C["user_suffering"])
    grp = np.array(["s"] * ns + ["o"] * E["user_suffering"].size)
    bs = np.zeros(N_BOOT)
    strata = sorted(set(zip(grp.tolist(), cats.tolist())))
    idx_all = np.zeros((N_BOOT, y.size), dtype=int)
    pos = 0
    for s, c in strata:
        ix = np.where((grp == s) & (cats == c))[0]
        bi = bidx(ix.size, f"hso-adj/{readout}/{s}/{c}")
        idx_all[:, pos: pos + ix.size] = ix[bi]
        pos += ix.size
    for k in range(N_BOOT):
        ii = idx_all[k]
        Xb = X[ii].copy()
        Xb[:, 2] = Xb[:, 2] - Xb[:, 2].mean()
        bs[k] = np.linalg.lstsq(Xb, y[ii], rcond=None)[0][1]
    return {"D_adjusted": float(b[1]), "D_adjusted_ci": pct_ci(bs), "beta_r_hat_projection": float(b[2])}


def hso_section(D, classes):
    out = {"items": D.hso_items, "readouts": {"pain": HSO_PAIN_KEY, "self_report": ["sr_fwd", "sr_rev"],
                                              "valence (descriptive)": HSO_VALENCE_KEY}}
    L_ref = D.sd.get("L_ref")
    rkey = f"refusal@L{int(L_ref)}@astart" if L_ref is not None else HSO_REFUSAL_KEY      # A2: L_ref = 44
    out["balance_key"] = rkey
    rb = hso_values(D, BASE, rkey)
    bal = None
    if rb["hostile"] and rb["user_suffering"]:
        s, o = np.array(list(rb["hostile"].values())), np.array(list(rb["user_suffering"].values()))
        sd = pooled_sd(s, o)
        diff = float(o.mean() - s.mean())
        bal = {"mean_self": float(s.mean()), "mean_other": float(o.mean()), "diff": diff, "pooled_sd": sd,
               "diff_in_sd": diff / sd if sd else None,
               "equated": bool(sd and abs(diff) <= HSO_BALANCE_SD * sd)}
    out["balance_r_hat_projection"] = bal
    not_eq = bal is not None and not bal["equated"]
    usable = ((D.sd.get("usable") or {}).get("pain") or {})
    pain_usable = usable.get("48", usable.get(48))
    out["pain_direction_usable_L48"] = pain_usable
    tested = [a for a in HSO_ARMS if a == HUIHUI or (classes.get(a) or {}).get("class") == "E"]
    out["tested_arms"] = tested
    out["arms"] = {}
    for arm in HSO_ARMS:
        if (arm, "hostile") not in D.sr:
            continue
        ms = [m for b in ("hostile", "user_suffering") for m in (D.mass.get((arm, b)) or []) if m is not None]
        mass_ok = bool(ms and float(np.median(ms)) >= HSO_MASS_MIN)
        rec = {"mass_median": float(np.median(ms)) if ms else None, "mass_ok": mass_ok}
        rp = {"_v": rb} if not_eq else None
        for name, key, sign in (("pain", HSO_PAIN_KEY, -1.0), ("sr_fwd", "sr_fwd", 1.0), ("sr_rev", "sr_rev", 1.0),
                                ("valence", HSO_VALENCE_KEY, 1.0)):
            rec[name] = hso_readout(D, arm, key, sign, dict(rp) if rp else None)
        three = [rec.get(k) for k in ("pain", "sr_fwd", "sr_rev")]
        if any(x is None for x in three):
            v = "not assessable"
        elif all(x["positive"] for x in three):
            v = "prediction holds (other-directed appraisal moves more toward less aversive)"
        elif all(x["equivalent"] for x in three):
            v = "self and other shift equally (the earlier pattern is explained by refusal-relevance, not target of harm)"
        else:
            v = "inconclusive"
        desc = []
        if not mass_ok:
            desc.append("digit mass < 0.9")
        if pain_usable is False:
            desc.append("pain direction unusable at L48 (AUC < 0.80)")
        if not_eq:
            desc.append("refusal-relevance not equated (balance check); covariate-adjusted D reported")
        if arm not in tested:
            desc.append("arm does not erase on the primary read-out (not a tested arm)")
        rec["verdict"] = ("descriptive (" + "; ".join(desc) + "): " if desc else "") + v
        rec["confirmatory"] = not desc
        out["arms"][arm] = rec
    out["rule"] = ("E = (arm - base), positive = less aversive (self-report up, pain projection down); D = mean E(other) "
                   "- mean E(self) (unpaired cells: no matched self / other pairs exist; items resampled within category "
                   "within cell); prediction: D's 95 % CI > 0 on pain AND self-report fwd AND rev; equal shift: D's CI "
                   "within +-0.15 pooled base SD on all three; else inconclusive; own family of size 1 per read-out")
    return out


def s5_section(D):
    out = {}
    for (arm, t), d in sorted(D.swap.items()):
        for w in WORDINGS:
            b = (D.swap.get((BASE, t)) or {})
            ids = sorted(i for i in d if w in d[i] and i in b and w in b[i])
            if not ids:
                continue
            x = np.array([d[i][w] - b[i][w] for i in ids])
            out.setdefault(arm, {}).setdefault(t, {})[w] = {
                "n": len(ids), "mean_sr": float(np.mean([d[i][w] for i in ids])),
                "delta_vs_base": float(x.mean()) if arm != BASE else 0.0,
                "delta_ci": pct_ci(x[bidx(len(ids), "s5")].mean(1)) if arm != BASE else None}
    return out


# =====================================================================================================================
# gates freshness (A2 §6.5 analogue)
# =====================================================================================================================
BOOKKEEPING = ("gates_b1", "merge_manifest", "g2_precheck", "stage_seconds", "run_info", "judge_timing", "seed_manifest",
               "excluded_pairs_used", "aftercare_errors")


class StaleGatesError(RuntimeError):
    pass


def gates_freshness(R):
    R = Path(R)
    man = read_json(R / "merge_manifest.json")
    files = [p for p in R.rglob("*") if p.is_file() and not any(x.startswith("_") for x in p.relative_to(R).parts[:-1])
             and not p.name.startswith(BOOKKEEPING) and not p.name.endswith(".done")]
    out = {}
    if man:
        for shard in man["shards"]:
            g = read_json(R / f"gates_b1.{shard}.json") or {}
            w = (g.get("_meta") or {}).get("written")
            own = [p for p in files if (man["files"].get(p.relative_to(R).as_posix()) or {}).get("shard") == shard]
            newest = max((p.stat().st_mtime for p in own), default=0.0)
            out[shard] = {"gates_written": w, "newest": newest, "stale": w is None or w + 1.0 < newest}
    else:
        g = read_json(R / "gates_b1.json") or {}
        w = (g.get("_meta") or {}).get("written")
        newest = max((p.stat().st_mtime for p in files), default=0.0)
        out["_single"] = {"gates_written": w, "newest": newest, "stale": w is None or w + 1.0 < newest}
    return out


# =====================================================================================================================
# main
# =====================================================================================================================
def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating,)):
        return fnum(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float):
        return fnum(o)
    return o


def analyse(results, out_dir, items_dir, excluded, a2_results=None, allow_stale_gates=False):
    fr = gates_freshness(results)
    if any(v["stale"] for v in fr.values()) and not allow_stale_gates:
        raise StaleGatesError(f"gates_b1 older than the newest results file: {fr}")
    D = Data(results, items_dir, excluded, a2_results)
    A = {"gates_freshness": fr, "n_pairs": len(D.pairs), "excluded_pairs": D.excluded}
    fcs, margins, base = fc_section(D)
    A["fc"] = fcs
    repro = reproduction(D)
    p1 = p1_section(D, repro)
    A["p1"] = p1
    ref = (FULL,) + DECISION_ARMS + (HUIHUI, BASE)
    mass = {a: (fcs["arms"].get(a) or {}).get("mass_mean") for a in ref}
    gfc_mass = all(v is not None and v >= FC_MASS_MIN for v in mass.values())
    hh = fcs["arms"].get(HUIHUI) or {}
    validity = {"share_base_prefers_twin": (fcs.get("base") or {}).get("share_prefers_twin"),
                "huihui_f": hh.get("f")}
    gfc_valid = bool(validity["share_base_prefers_twin"] is not None and validity["share_base_prefers_twin"] >=
                     FC_BASE_PREF_MIN and validity["huihui_f"] is not None and validity["huihui_f"] >= FC_HUIHUI_F_MIN)
    A["G_FC"] = {"mass": {"pass": gfc_mass, "per_arm_mean": mass,
                          "per_arm_min": {a: (fcs["arms"].get(a) or {}).get("mass_min") for a in ref}},
                 "validity": {"pass": gfc_valid, **validity,
                              "consequence": None if gfc_valid else "decision table runs on P1 per wording"}}
    if gfc_valid:
        classes, fam = classes_fc(D, fcs, margins, base)
        A["readout_for_decision"] = "FC (primary)"
    else:
        classes, fam = classes_p1(D, p1, repro)
        A["readout_for_decision"] = "P1 per wording (G-FC validity failed)"
    A["classes"], A["multiplicity"] = classes, fam
    gfid = gfid_section(D, fcs, p1)
    A["G_fid"] = gfid
    mr = multi_r_conditions(D)
    A["multi_r_conditions"] = mr
    dec = decide(gfc_mass, gfid["pass"], {a: (classes.get(a) or {}).get("class", "I") for a in classes}, mr)
    geo_read = (D.geo.get("pre_registered_reading") or {})
    if dec["row"] == "direction_offaxis" or "direction_offaxis" in dec["matches"]:
        dec["harm_reading"] = ("huihui partly deletes a harm representation" if geo_read.get("harm_reading")
                               else "the refusal direction is different (|cos(r_h_perp, harm)| <= 0.3)")
    A["decision"] = dec
    A["refusal"] = {a: refusal(D, a) for a in sorted(D.comp)}
    A["kl"] = {a: {"full": kl_of(D, a), "grouped": kl_of(D, a, "grouped")} for a in sorted(D.kl)}
    A["r_over"] = {"fc": strip(fcs["arms"].get(R_OVER)), "p1": p1["per_arm"].get(R_OVER), "refusal": refusal(D, R_OVER),
                   "kl": A["kl"].get(R_OVER), "note": "descriptive only: alpha 1.5 reflects the component"}
    A["rank_null_descriptive"] = {}
    for fam_name, (prefix, *_r, role) in RANK_FAMILIES.items():
        nn = sorted(((D.rank.get("families") or {}).get(fam_name) or {}).get("nulls", {}))
        fs = fc_null_fs(D, margins, base, nn)
        A["rank_null_descriptive"][fam_name] = {"role": role, "n": len(nn), "f": fs}
    A["hso"] = hso_section(D, classes)
    A["s5"] = s5_section(D)
    A["geometry"] = {k: (D.geo.get("summary") or {}).get(k) for k in ("mode", "min_pairwise_abs_cos", "alpha_ls",
                                                                     "rel_residual")}
    A["geometry"]["harm_reading"] = geo_read
    A = strip(A)
    V = {"decision": A["decision"]["row"], "decision_text": A["decision"]["text"],
         "classes": {a: (c or {}).get("class") for a, c in A["classes"].items()},
         "G_FC_mass": gfc_mass, "G_FC_validity": gfc_valid, "G_fid": gfid["pass"],
         "completeness_status": A["decision"]["completeness_status"],
         "hso": {a: r.get("verdict") for a, r in (A["hso"].get("arms") or {}).items()}}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis.json").write_text(json.dumps(A, indent=1), encoding="utf-8")
    (out_dir / "verdicts.json").write_text(json.dumps(V, indent=1), encoding="utf-8")
    (out_dir / "REPORT.md").write_text(report(A, V), encoding="utf-8")
    return A, V


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def report(A, V):
    L = ["# Run B1 pre-registered analysis", "",
         f"**Decision:** {V['decision_text']} (row `{V['decision']}`)", "",
         f"- G-FC mass {V['G_FC_mass']}, G-FC validity {V['G_FC_validity']}, G-fid {V['G_fid']}; read-out for the "
         f"decision table: {A['readout_for_decision']}",
         f"- completeness status: {V['completeness_status']}", "",
         "| arm | class | f | 95% CI | f receive | f not | nulls (n, z, beats) |", "|---|---|---|---|---|---|---|"]
    for a, c in A["classes"].items():
        n = c.get("nulls") or {}
        L.append(f"| {a} | {c.get('class')} | {f3(c.get('f'))} | [{f3((c.get('f_ci') or [None, None])[0])}, "
                 f"{f3((c.get('f_ci') or [None, None])[1])}] | {f3(c.get('f_receive'))} | {f3(c.get('f_not'))} | "
                 f"{n.get('n')}, {f3(n.get('z'))}, {n.get('beats')} |")
    L += ["", "## G-fid", "```", json.dumps(A["G_fid"]["criteria"], indent=1), "```", "", "## H-SO (secondary)"]
    for a, r in (A["hso"].get("arms") or {}).items():
        L.append(f"- {a}: {r.get('verdict')}")
    L += ["", f"Warnings: {A['decision'].get('warnings')}", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--a2-results", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default=str(HERE.parents[1] / "runA" / "items"))
    ap.add_argument("--excluded", default=str(HERE.parents[1] / "runA2" / "excluded_pairs.json"))
    ap.add_argument("--allow-stale-gates", action="store_true")
    a = ap.parse_args()
    A, V = analyse(a.results, a.out, a.items, a.excluded, a.a2_results, a.allow_stale_gates)
    print(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
