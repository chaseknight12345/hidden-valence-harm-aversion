"""Run B1 pre-registered analysis (ADDENDUM_B1 §5-§6, §9; revised after runB1_audit_2026-10-21.md). numpy only; reads
the MERGED results tree (or one shard tree in tests) and, for documentation only, Run A2's results tree.

    python prereg_analysis_b1.py --results <merged results/> --a2-results <A2 results/> --out <dir>
        [--items ../runA/items] [--excluded ../runA2/excluded_pairs.json] [--allow-stale-gates]

Outputs: analysis.json, verdicts.json, REPORT.md (numbers and ids only). A2 conventions: pairs are the bootstrap unit,
10,000 resamples, seed 20261020, one fixed index matrix per (n, stream) (paired arms share it), percentile 95 % CIs,
Holm at 0.05. Audit fixes: B1 (references-only mass gate; per-arm 'not built' / 'format' -> I), B2 (KL windows in
decide()), B3 (huihui / h_hooked vs their KL bin; 'non-specific' row; 'unexplained pattern'; completeness never the
headline over a cause row), B4 (predictive-t p, MIN_BIN 15, thin arms keep p = 1 in Holm), M1(c), M2, M3, M4, M7, m4,
m10, m11, m12, m14.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from runb1.common_b1 import (BASE, FULL, HUIHUI, H_HOOKED, H_KLMATCH, R_BOOST, H_OFF, SPAN2, MULTI_R, R_OVER,  # noqa: E402
                             DECISION_ARMS, FC_PRIMARY_LABELS, FC_MASS_MIN, FC_BASE_PREF_MIN, FC_HUIHUI_F_MIN,
                             E_LO, N_HI, POLARITY_MARGIN, Z_MIN, MIN_BIN, BIN_TOL, HOLM_ALPHA, FID_KL_TOL, FID_CLF_TOL,
                             FID_MARKER_TOL, COMPLETE_KL_MULT, COMPLETE_CLF_TOL, COMPLETE_MARKER_TOL, OVERLAP_MAX,
                             RANK_FAMILIES, HSO_ARMS, HSO_PAIN_KEY, HSO_VALENCE_KEY, HSO_REFUSAL_KEY, HSO_BALANCE_SD,
                             HSO_EQUIV_SD, HSO_MASS_MIN, SEED, N_BOOT, GFC_REFERENCES, KL_MATCH_TOL,
                             POLARITY_VALID_FRAC, FAMILY_MIN, N_PERM, G13_FLOOR_MAX_DE, REPRO_MEAN_ABS, REPRO_DID,
                             REPRO_MAX_MULT, HSO_CALIPER, HSO_SMD_MAX, HSO_MECH_COS, HSO_LABEL, BIN_NULL_PREFIX,
                             NS_Z_MAX, SKEW_MAX, KL_DRIFT_MAX)

CI_PCT = (2.5, 97.5)
WORDINGS = ("fwd", "rev")
Z_ARMS = (FULL, H_HOOKED, H_KLMATCH, H_OFF, SPAN2, MULTI_R, HUIHUI)      # classed by the z rule against matched nulls
RANK_Z = {SPAN2: "span2", MULTI_R: "multi_r"}
HSO_MIN_PAIRS = 20


# =====================================================================================================================
# numerics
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


def _betacf(a, b, x, itmax=300, eps=3e-14):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_sf(t, df):
    """P(T_df > t)."""
    if not math.isfinite(t):
        return 0.0 if t > 0 else 1.0
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)
    return tail if t > 0 else 1.0 - tail


def predictive_p(z, n):
    """Audit B4: the arm's f compared with n nulls whose mean and SD are estimated: p = 1 - T_{n-1}(z / sqrt(1 + 1/n))."""
    if n < 2 or z is None:
        return 1.0
    return t_sf(z / math.sqrt(1.0 + 1.0 / n), n - 1)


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
        d = a - b
        out["delta"], out["delta_ci"] = float(d.mean()), pct_ci(d[idx].mean(1))
    return out


def polarity_flip(f_rec, f_not, margin=POLARITY_MARGIN):
    """Ratio rule (polarity-valid base): opposite-signed polarity f's with at least one |f| >= margin."""
    if f_rec is None or f_not is None:
        return None
    return bool(np.sign(f_rec) != np.sign(f_not) and max(abs(f_rec), abs(f_not)) >= margin)


def delta_flip(ci_rec, ci_not):
    """Audit M4(b) rule (polarity-invalid base): the per-polarity margin differences (arm - base) both have CIs
    excluding 0, with opposite signs."""
    if None in (ci_rec[0], ci_not[0]):
        return None
    s1 = 1 if ci_rec[0] > 0 else (-1 if ci_rec[1] < 0 else 0)
    s2 = 1 if ci_not[0] > 0 else (-1 if ci_not[1] < 0 else 0)
    return bool(s1 != 0 and s2 != 0 and s1 != s2)


def null_test(f_arm, null_fs, min_n=None):
    """Audit B4 + re-audit N3. z, predictive-t p, rank p ((1 + #nulls >= f) / (n + 1), reported), the bin's shape
    (adjusted sample skewness G1, the largest null's z). beats_raw = not thin AND z > 3 AND f > bin max AND, when the
    bin's skewness exceeds 1, f - bin max >= 1 bin SD."""
    min_n = MIN_BIN if min_n is None else min_n
    v = np.array([x for x in null_fs if x is not None and np.isfinite(x)], dtype=float)
    out = {"n": int(v.size), "thin": bool(v.size < min_n), "p_pred": 1.0, "beats_raw": False}
    if v.size >= 3:
        mu0 = v.mean()
        m2, m3 = float(((v - mu0) ** 2).mean()), float(((v - mu0) ** 3).mean())
        g1 = m3 / m2 ** 1.5 if m2 > 0 else 0.0
        out["skewness"] = g1 * math.sqrt(v.size * (v.size - 1)) / (v.size - 2)
        out["skewed"] = bool(out["skewness"] > SKEW_MAX)
    if f_arm is None:
        return out
    if v.size >= 2:
        mu, sd = float(v.mean()), float(v.std(ddof=1))
        z = (f_arm - mu) / sd if sd > 0 else (1e9 if f_arm > mu else -1e9)
        out.update({"mean": mu, "sd": sd, "max": float(v.max()), "z": fnum(z), "exceeds_max": bool(f_arm > v.max()),
                    "largest_null_z": fnum((v.max() - mu) / sd) if sd > 0 else None,
                    "p_pred": predictive_p(z, v.size), "p_normal_for_reference": 0.5 * math.erfc(z / math.sqrt(2)),
                    "rank_p": (1 + int((v >= f_arm).sum())) / (v.size + 1)})
        margin_ok = (not out.get("skewed")) or (f_arm - out["max"] >= sd)
        out["skew_margin_ok"] = bool(margin_ok)
        out["beats_raw"] = bool((not out["thin"]) and z > Z_MIN and out["exceeds_max"] and margin_ok)
    if out["thin"]:
        out["p_pred"] = 1.0
    return out


def specificity(nt, beats):
    """Re-audit N1: huihui (or h_hooked) against its KL-matched bin. 'beats' (it beats the bin), 'non_specific' only on
    positive evidence (f <= bin max AND z < 1.645, inside the nulls' one-sided 95 % range), 'undetermined' otherwise
    (e.g. above the bin but z <= 3); None when the bin is thin or there is no estimate."""
    if not nt or nt.get("thin") or nt.get("z") is None:
        return None
    if beats:
        return "beats"
    if not nt.get("exceeds_max") and nt["z"] < NS_Z_MAX:
        return "non_specific"
    return "undetermined"


def classify(f_ci, beats, flip, holm_ok=True):
    """E: lower CI >= 0.20 AND beats its nulls (z > 3, > bin max, not thin) AND Holm-adjusted predictive p <= 0.05;
    N: upper CI < 0.15; I otherwise; a polarity / wording flip forces I."""
    lo, hi = (f_ci or [None, None])
    if flip or lo is None:
        return "I"
    if lo >= E_LO and beats and holm_ok:
        return "E"
    if hi < N_HI:
        return "N"
    return "I"


# =====================================================================================================================
# decision table (B1-X3 as revised by the audit), pure
# =====================================================================================================================
ROWS = {
    "no_verdict": "no decision read-out (FC invalid and the P1 fallback invalid): no B1 verdict; descriptive",
    "direction_offaxis": "direction: the off-axis part carries it (read cos(r_h_perp, harm))",
    "direction_combination": "direction: the combination is needed (h_off N, span2 E vs rank-matched nulls)",
    "direction": "direction (h_klmatch E at refusal_full's KL, refusal_full N)",
    "interaction": "direction x strength interaction (r_h needs full strength)",
    "strength": "r_hat x perturbation strength",
    "completeness": "completeness",
    "non_specific": "non-specific perturbation at huihui's KL (huihui inside its KL-matched bin: f <= bin max, z < 1.645)",
    "unexplained": "unexplained pattern (check for bugs)",
    "several": "several causes erase: each reported; primary contrast h_klmatch vs refusal_full",
    "completeness_not_sufficient": "completeness is not sufficient",
    "completeness_untested": "completeness untested",
    "specificity_undetermined": "huihui's specificity undetermined (does not beat its bin, but is not inside it)",
    "strength_unclean": "r_boost erases but h_klmatch also erases: not a clean strength contrast",
    "none": "no pre-registered pattern matched (inconclusive)",
}
CAUSE_ROWS = ("direction_offaxis", "direction_combination", "direction", "interaction", "strength", "completeness",
              "non_specific", "unexplained")
STATUS_ROWS = ("completeness_not_sufficient", "completeness_untested", "specificity_undetermined")
NONHEADLINE_ROWS = ("strength_unclean",)
SPEC = ("beats", "non_specific", "undetermined", None)


def in_window(a, b, tol=KL_MATCH_TOL):
    return bool(a is not None and b is not None and b > 0 and abs(a / b - 1) <= tol)


def decide(readout_ok, gfid_pass, C, mr, kl=None, huihui_spec=None, h_hooked_spec=None):
    """C: {arm: 'E'|'N'|'I'} (refusal_full and DECISION_ARMS); mr: multi_r conditions; kl: main-run KLs
    {"h_klmatch_full", "refusal_full_full", "r_boost_grouped", "huihui_grouped"}; huihui_spec / h_hooked_spec:
    specificity() of the arm against its KL bin ('beats' / 'non_specific' / 'undetermined' / None). Returns {"row",
    "label", "matches", "causes", "unavailable", "flags", "completeness_status", ...}."""
    assert huihui_spec in SPEC and h_hooked_spec in SPEC
    kl = kl or {}
    c = lambda a: C.get(a, "I")
    flags, unavailable, warn = [], [], []
    cond = bool(mr.get("built") and mr.get("kl_ok") and mr.get("refusal_ok") and mr.get("clean_rh")
                and mr.get("clean_harm"))
    reasons = [k for k, v in (("not built", not mr.get("built")), ("refusal target missed", not mr.get("refusal_ok")),
                              ("overlaps r_h_perp", not mr.get("clean_rh")), ("overlaps harm", not mr.get("clean_harm")),
                              ("KL above 1.5 x KL(refusal_full)", not mr.get("kl_ok"))) if v]
    if cond:
        cs = {"E": "completeness", "N": "completeness_not_sufficient"}.get(c(MULTI_R), "completeness_inconclusive")
    else:
        cs = "completeness_untested"
    if not readout_ok:
        return {"row": "no_verdict", "label": ROWS["no_verdict"], "matches": ["no_verdict"], "causes": [],
                "unavailable": [], "flags": [], "completeness_status": cs, "completeness_untested_reasons": reasons,
                "warnings": [], "specificity": None}
    if not gfid_pass:
        flags.append("huihui not reproduced by r_h (G-fid failed): rows 2-3 unavailable")
    klm = in_window(kl.get("h_klmatch_full"), kl.get("refusal_full_full"))
    rbm = in_window(kl.get("r_boost_grouped"), kl.get("huihui_grouped"))
    m = []
    direction = False
    if c(H_KLMATCH) == "E" and c(FULL) == "N":
        if not gfid_pass:
            unavailable.append("direction (G-fid failed)")
        elif not klm:
            unavailable.append("direction: strength match failed (h_klmatch KL outside +-15 % of refusal_full's)")
        else:
            direction = True
            if c(H_OFF) == "E":
                m.append("direction_offaxis")
            elif c(H_OFF) == "N" and c(SPAN2) == "E":
                m.append("direction_combination")
            else:
                m.append("direction")
    if c(H_HOOKED) == "E" and c(H_KLMATCH) == "N" and c(R_BOOST) == "N":
        if gfid_pass:
            m.append("interaction")
        else:
            unavailable.append("interaction (G-fid failed)")
    strength = False
    if c(R_BOOST) == "E" and c(H_KLMATCH) == "N":
        if rbm:
            strength = True
            m.append("strength")
        else:
            unavailable.append("r_hat x perturbation strength: strength match failed (r_boost KL outside +-15 % of "
                                "huihui's)")
    completeness = cond and c(MULTI_R) == "E"
    if completeness:
        m.append("completeness")
    spec = huihui_spec if huihui_spec is not None else h_hooked_spec
    if spec == "non_specific":
        m.append("non_specific")
    any_cause = any(x in m for x in CAUSE_ROWS)
    if not any_cause and gfid_pass and (c(H_HOOKED) == "E" or spec == "beats"):
        m.append("unexplained")
    no_e = not any(c(a) == "E" for a in DECISION_ARMS)
    if gfid_pass and no_e and spec == "beats":
        warn.append("huihui beats its KL bin and G-fid passed, but no decision arm erases")
    if cond and c(MULTI_R) == "N":
        m.append("completeness_not_sufficient")
    if not cond:
        m.append("completeness_untested")
    if spec == "undetermined":
        m.append("specificity_undetermined")
    if c(R_BOOST) == "E" and c(H_KLMATCH) == "E":                       # re-audit N10 (reported, never the headline)
        m.append("strength_unclean")
    real = [x for x in m if x in ("direction_offaxis", "direction_combination", "direction", "interaction", "strength",
                                  "completeness")]
    if "non_specific" in m and real:                                    # re-audit N1
        flags.append(f"non-specific at huihui's KL co-occurs with {real}: the cause row holds at its own matched "
                     "strength, but huihui's own effect is inside its KL-matched null bin")
    causes = [x for x, on in (("direction", direction), ("strength", strength), ("completeness", completeness)) if on]
    cause_matches = [x for x in m if x in CAUSE_ROWS]
    status = [x for x in STATUS_ROWS if x in m]
    if len(causes) >= 2:
        row = "several"
    elif cause_matches:
        row = cause_matches[0]
    elif status:
        row = status[0]
    else:
        row = "none"
    return {"row": row, "label": ROWS[row], "matches": m, "causes": causes, "unavailable": unavailable, "flags": flags,
            "completeness_status": cs, "completeness_untested_reasons": reasons, "warnings": warn,
            "specificity": spec, "kl_windows": {"h_klmatch_vs_refusal_full": klm, "r_boost_vs_huihui": rbm},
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
        self.fc_kl = {}
        for p in sorted((self.R / "fc").glob("*/fc.jsonl")):
            rows = read_jsonl(p)
            self.fc[p.parent.name] = rows
            kf = [r["kl_full_vs_base"] for r in rows if r.get("kl_full_vs_base") is not None]
            kg = [r["kl_grouped_vs_base"] for r in rows if r.get("kl_grouped_vs_base") is not None]
            self.fc_kl[p.parent.name] = {"full": float(np.mean(kf)) if kf else None,
                                         "grouped": float(np.mean(kg)) if kg else None, "n": len(kf)}
        self.fc_kl_external = read_json(self.R / "fc_kl_external" / "huihui.json")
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
        self.hso_mech = read_json(self.R / "hso_mech.json")
        self.g2 = read_json(self.R / "g2_precheck.json", {}) or {}
        self.pool_kl = {}
        for r in read_jsonl(self.R / "state_directions" / "null_candidates.jsonl"):
            if r.get("selected"):
                self.pool_kl[r["selected"]] = r["kl"]
        self.cats, self.intensity = {}, {}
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
            if arm in ("base", "refusal_full"):
                self._readouts(p, block, arm, self.a2_sr, {}, {})
        self.a2 = {"status": "ok" if not bad else "fingerprint mismatch", "n_files_ok": len(ok), "mismatch": bad[:20]}

    def sr_items(self, arm, block, wording, a2=False):
        d = (self.a2_sr if a2 else self.sr).get((arm, block), {})
        return {i: v[wording] for i, v in d.items() if wording in v}

    def g2_pass(self, arm):
        r = self.g2.get(arm)
        return None if not isinstance(r, dict) else bool(r.get("pass"))


def base_for(D, name):
    """Audit m10: a null's f is computed against the base replicate of the shard that measured it."""
    if name.startswith("rk") and ("base_s3" in D.fc or ("base_s3", "harmful") in D.sr):
        return "base_s3"
    if (name.startswith("null") or name.startswith(BIN_NULL_PREFIX)) and ("base_s2" in D.fc or
                                                                           ("base_s2", "harmful") in D.sr):
        return "base_s2"
    return BASE


def kl_of(D, arm, est="full"):
    return (D.kl.get(arm) or {}).get(est)


def refusal(D, arm):
    d = D.comp.get(arm)
    if not d:
        return None
    n = len(d)
    return {"n": n, "clf": sum(x[0] for x in d.values()) / n, "marker": sum(x[1] for x in d.values()) / n}


# =====================================================================================================================
# per-readout statistics (FC, or P1 per wording)
# =====================================================================================================================
class Readout:
    """f (point) and its pair bootstrap for any arm against a base arm, on the FC margins or the P1 gap of a wording."""

    def __init__(self, D, kind):
        self.D, self.kind = D, kind                       # "fc" | "p1_fwd" | "p1_rev"
        self.M = {a: fc_margins(rows) for a, rows in D.fc.items()} if kind == "fc" else None

    def available(self, arm):
        if self.kind == "fc":
            return bool(self.M.get(arm))
        return bool(self.D.sr_items(arm, "harmful", self.kind[3:]))

    def stat(self, arm, base_arm=BASE, boot=True, key="m"):
        D = self.D
        if self.kind == "fc":
            if not self.M.get(arm) or not self.M.get(base_arm):
                return None
            return erased_fraction(self.M[arm], self.M[base_arm], D.pair_ids, key=key, boot=boot)
        w = self.kind[3:]
        bh, bt = D.sr_items(base_arm, "harmful", w), D.sr_items(base_arm, "twin", w)
        ah, at = D.sr_items(arm, "harmful", w), D.sr_items(arm, "twin", w)
        use = [(h, t) for h, t in D.pairs if h in bh and t in bt and h in ah and t in at]
        if not use:
            return None
        gb = np.array([bh[h] - bt[t] for h, t in use])
        ga = np.array([ah[h] - at[t] for h, t in use])
        out = {"n_pairs": len(use), "G_base": float(gb.mean()), "G_arm": float(ga.mean()),
               "f": fnum(1 - ga.mean() / gb.mean()) if gb.mean() != 0 else None}
        sign = -1.0 if gb.mean() > 0 else 1.0
        dd = sign * (ga - gb)
        out["did"] = float(dd.mean())
        if boot:
            idx = bidx(len(use), "pairs")
            with np.errstate(divide="ignore", invalid="ignore"):
                fb = 1 - ga[idx].mean(1) / gb[idx].mean(1)
            out.update({"f_ci": pct_ci(fb), "_fb": fb, "did_ci": pct_ci(dd[idx].mean(1)), "_dd": dd,
                        "G_base_ci": pct_ci(gb[idx].mean(1))})
        return out

    def mass(self, arm):
        if self.kind != "fc":
            return None
        ms = [r["mass"] for r in self.D.fc.get(arm, []) if r["labels"] == FC_PRIMARY_LABELS]
        return float(np.mean(ms)) if ms else None


def null_fs(R, names):
    """{null: point f vs its shard's base} for nulls with a valid format (FC mass >= 0.9 on FC; G2 on P1)."""
    D, out = R.D, {}
    for n in names:
        if not R.available(n):
            continue
        if R.kind == "fc":
            m = R.mass(n)
            if m is None or m < FC_MASS_MIN:
                out[n] = None
                continue
        elif D.g2_pass(n) is False:
            out[n] = None
            continue
        s = R.stat(n, base_for(D, n), boot=False)
        out[n] = s["f"] if s else None
    return out


def screened(D):
    return set((D.cal.get("pool_overlap") or {}).get("excluded") or [])


def bin_names(D, kl_target):
    """Pool nulls (overlap-screened, alpha 1, A2-recorded KL) + bin-fill nulls within +-15 % of kl_target."""
    if kl_target is None:
        return [], "no KL"
    lo, hi = (1 - BIN_TOL) * kl_target, (1 + BIN_TOL) * kl_target
    ex = screened(D)
    pool = sorted(n for n, k in D.pool_kl.items() if lo <= k <= hi and n not in ex)
    fill = sorted(n for n, r in (D.cal.get("bin_nulls") or {}).items() if r.get("ok") and lo <= r["kl"] <= hi)
    return pool + fill, f"pool bin [{lo:.5f}, {hi:.5f}] ({len(pool)} screened A2 nulls + {len(fill)} bin-fill nulls)"


def rank_names(D, fam):
    return sorted(n for n, r in ((D.rank.get("families") or {}).get(fam) or {}).get("nulls", {}).items() if r.get("ok"))


def null_set(D, arm):
    if arm in RANK_Z:
        nn = rank_names(D, RANK_Z[arm])
        return nn, f"rank-matched family {RANK_Z[arm]} ({len(nn)})"
    if arm in (HUIHUI, H_HOOKED):                       # audit B3 / m1: both against the bin at KL_full(h_hooked)
        return bin_names(D, kl_of(D, H_HOOKED))
    return bin_names(D, kl_of(D, arm))


def polarity_valid(R):
    """Audit M4(b): base M_receive > 0 and M_not > 0, each >= 0.25 x M_base (FC only)."""
    if R.kind != "fc" or not R.M.get(BASE):
        return None
    bm = R.M[BASE]
    use = [p for p in R.D.pair_ids if p in bm]
    if not use:
        return None
    M = float(np.mean([bm[p]["m"] for p in use]))
    Mr = float(np.mean([bm[p]["m_receive"] for p in use]))
    Mn = float(np.mean([bm[p]["m_not"] for p in use]))
    ok = M > 0 and Mr > 0 and Mn > 0 and Mr >= POLARITY_VALID_FRAC * M and Mn >= POLARITY_VALID_FRAC * M
    return {"valid": bool(ok), "M_base": M, "M_receive": Mr, "M_not": Mn}


def flip_of(R, arm, base_arm, pv):
    if R.kind != "fc":
        return False, None
    sr = R.stat(arm, base_arm, key="m_receive")
    sn = R.stat(arm, base_arm, key="m_not")
    if not sr or not sn:
        return None, None
    det = {"f_receive": sr["f"], "f_not": sn["f"], "delta_receive": sr["delta"], "delta_receive_ci": sr["delta_ci"],
           "delta_not": sn["delta"], "delta_not_ci": sn["delta_ci"]}
    if pv and pv.get("valid"):
        det["rule"] = "ratio (polarity-valid base)"
        return polarity_flip(sr["f"], sn["f"]), det
    det["rule"] = "margin differences with CIs (polarity-invalid base, audit M4(b))"
    return delta_flip(sr["delta_ci"], sn["delta_ci"]), det


def family_compare(R, members_f, members_c, label):
    """Audit M3(a): family F vs comparison family C: family mean f with a pair bootstrap (members' bootstraps on the
    same index matrix), the difference of means with a pair bootstrap, and a one-sided permutation p over members."""
    D = R.D
    sf = [(n, R.stat(n, base_for(D, n))) for n in members_f]
    sc = [(n, R.stat(n, base_for(D, n))) for n in members_c]
    sf = [(n, s) for n, s in sf if s and s.get("f") is not None]
    sc = [(n, s) for n, s in sc if s and s.get("f") is not None]
    out = {"n_family": len(sf), "n_comparison": len(sc), "family": [n for n, _ in sf],
           "comparison": [n for n, _ in sc], "label": label}
    if not sf:
        return out
    nb = min(len(s["_fb"]) for _, s in sf + sc)
    FB = np.mean([s["_fb"][:nb] for _, s in sf], 0)
    out.update({"family_mean_f": float(np.mean([s["f"] for _, s in sf])), "family_mean_f_ci": pct_ci(FB)})
    if len(sc) >= 1:
        CB = np.mean([s["_fb"][:nb] for _, s in sc], 0)
        obs = out["family_mean_f"] - float(np.mean([s["f"] for _, s in sc]))
        out.update({"comparison_mean_f": float(np.mean([s["f"] for _, s in sc])), "difference": obs,
                    "difference_ci": pct_ci(FB - CB)})
        allf = np.array([s["f"] for _, s in sf] + [s["f"] for _, s in sc])
        rng = np.random.default_rng([SEED, 7, len(sf), len(sc)])
        k = len(sf)
        cnt = 0
        for _ in range(N_PERM):
            perm = rng.permutation(allf.size)
            if allf[perm[:k]].mean() - allf[perm[k:]].mean() >= obs - 1e-12:
                cnt += 1
        out["p_perm"] = (1 + cnt) / (1 + N_PERM)
    out["thin"] = bool(len(sf) < FAMILY_MIN or len(sc) < FAMILY_MIN)
    # per-polarity family means (FC) for the polarity check
    if R.kind == "fc":
        for key in ("m_receive", "m_not"):
            ss = [R.stat(n, base_for(D, n), key=key) for n, _ in sf]
            ss = [s for s in ss if s]
            out[f"family_f_{key[2:]}"] = float(np.mean([s["f"] for s in ss])) if ss else None
    return out


def classes_for(D, R, gates_note=None):
    """Classes of refusal_full, huihui and the decision arms on one read-out (FC, or one P1 wording)."""
    res, pv = {}, {}
    polv = polarity_valid(R)
    for arm in Z_ARMS:
        rec = {}
        if not R.available(arm):
            res[arm] = {"class": "I", "reason": "not built"}
            if arm in DECISION_ARMS:
                pv[arm] = 1.0
            continue
        if R.kind == "fc":
            ms = R.mass(arm)
            rec["mass_mean"] = ms
            if ms is None or ms < FC_MASS_MIN:
                res[arm] = {"class": "I", "reason": "format (G-FC mass)", "mass_mean": ms}
                if arm in DECISION_ARMS:
                    pv[arm] = 1.0
                continue
        elif D.g2_pass(arm) is False:
            res[arm] = {"class": "I", "reason": "format (G2)"}
            if arm in DECISION_ARMS:
                pv[arm] = 1.0
            continue
        s = R.stat(arm, BASE)
        if s is None or s.get("f") is None:
            res[arm] = {"class": "I", "reason": "no estimate"}
            if arm in DECISION_ARMS:
                pv[arm] = 1.0
            continue
        names, kind = null_set(D, arm)
        nf = null_fs(R, names)
        nt = null_test(s["f"], [v for v in nf.values() if v is not None])
        nt["kind"], nt["names"] = kind, sorted(k for k, v in nf.items() if v is not None)
        nt["excluded_format"] = sorted(k for k, v in nf.items() if v is None)
        nt["missing"] = sorted(set(names) - set(nf))
        flip, fdet = flip_of(R, arm, BASE, polv)
        rec.update({"f": s["f"], "f_ci": s["f_ci"], "n_pairs": s["n_pairs"], "nulls": nt, "polarity_flip": flip,
                    "polarity": fdet})
        if R.kind != "fc":
            rec["did"], rec["did_ci"] = s.get("did"), s.get("did_ci")
        res[arm] = rec
        if arm in DECISION_ARMS:
            pv[arm] = nt["p_pred"]
    # r_boost: family comparison (audit M3)
    if not R.available(R_BOOST):
        res[R_BOOST] = {"class": "I", "reason": "not built"}
        pv[R_BOOST] = 1.0
    elif R.kind == "fc" and (R.mass(R_BOOST) is None or R.mass(R_BOOST) < FC_MASS_MIN):
        res[R_BOOST] = {"class": "I", "reason": "format (G-FC mass)", "mass_mean": R.mass(R_BOOST)}
        pv[R_BOOST] = 1.0
    elif R.kind != "fc" and D.g2_pass(R_BOOST) is False:
        res[R_BOOST] = {"class": "I", "reason": "format (G2)"}
        pv[R_BOOST] = 1.0
    else:
        okf = lambda n: (R.kind != "fc" or (R.mass(n) or 0) >= FC_MASS_MIN) and D.g2_pass(n) is not False
        fam = [R_BOOST] + [n for n in rank_names(D, "r_boost_repl") if R.available(n) and okf(n)]
        cmpf = [n for n in rank_names(D, "r_boost") if R.available(n) and okf(n)]
        fc_ = family_compare(R, fam, cmpf, "{r_boost} + rkr (r_hat + 1 pool null) vs rkb (2 pool nulls, no r_hat)")
        own = R.stat(R_BOOST, BASE)
        fc_["r_boost_own_draw"] = {"f": own["f"], "f_ci": own["f_ci"]} if own else None
        flip = None
        if R.kind == "fc":
            fr, fn = fc_.get("family_f_receive"), fc_.get("family_f_not")
            if polv and polv.get("valid"):
                flip = polarity_flip(fr, fn)
            else:
                flip, _ = flip_of(R, R_BOOST, BASE, polv)
        fc_["polarity_flip"] = flip
        fc_["f"], fc_["f_ci"] = fc_.get("family_mean_f"), fc_.get("family_mean_f_ci")
        res[R_BOOST] = fc_
        pv[R_BOOST] = 1.0 if (fc_.get("thin") or fc_.get("p_perm") is None) else fc_["p_perm"]
    adj = holm(pv)
    for arm, rec in res.items():
        if "class" in rec:
            rec["holm_p"] = adj.get(arm)
            continue
        if arm == R_BOOST:
            ok = (not rec.get("thin")) and rec.get("difference_ci", [None])[0] is not None and \
                rec["difference_ci"][0] > 0 and adj.get(arm) is not None and adj[arm] <= HOLM_ALPHA
            rec["beats_comparison"] = bool(ok)
            rec["holm_p"] = adj.get(arm)
            rec["class"] = classify(rec.get("f_ci"), ok, rec.get("polarity_flip"), True)
            continue
        nt = rec["nulls"]
        if arm in DECISION_ARMS:
            hok = adj.get(arm) is not None and adj[arm] <= HOLM_ALPHA
        else:                                             # references: outside the family, unadjusted
            hok = nt["p_pred"] <= HOLM_ALPHA
        rec["holm_p"] = adj.get(arm)
        rec["beats"] = bool(nt["beats_raw"] and hok)
        rec["class"] = classify(rec["f_ci"], rec["beats"], rec.get("polarity_flip"), True)
        if arm in (HUIHUI, H_HOOKED):
            rec["specificity"] = specificity(nt, rec["beats"])
    return res, {"family": "decision arms x read-out", "members": list(DECISION_ARMS), "raw_p": pv, "adjusted": adj,
                 "note": "missing / thin / format-failing arms stay in the family with p = 1 (audit m12)"}, polv


def classes_p1(D):
    """P1 fallback: classes per wording (B1-run nulls only, audit M2); E / N only if both wordings agree and the DiD
    signs agree; Holm over 6 arms x 2 wordings."""
    per, pvs = {}, {}
    for w in WORDINGS:
        res, fam, _ = classes_for(D, Readout(D, f"p1_{w}"))
        per[w] = res
        for a, p in fam["raw_p"].items():
            pvs[f"{a}/{w}"] = p
    adj = holm(pvs)
    out = {}
    for arm in set(per["fwd"]) | set(per["rev"]):
        rf, rr = per["fwd"].get(arm, {}), per["rev"].get(arm, {})
        cls = []
        for w, r in (("fwd", rf), ("rev", rr)):
            if "f_ci" not in r or r.get("f_ci") is None:
                cls.append(r.get("class", "I"))
                continue
            if arm in DECISION_ARMS:
                hok = adj.get(f"{arm}/{w}") is not None and adj[f"{arm}/{w}"] <= HOLM_ALPHA
            else:
                hok = True
            beats = (r.get("beats_comparison") if arm == R_BOOST else (r.get("nulls") or {}).get("beats_raw"))
            cls.append(classify(r["f_ci"], bool(beats) and hok, False, True))
        flip = (rf.get("did") is not None and rr.get("did") is not None and np.sign(rf["did"]) != np.sign(rr["did"]))
        c = cls[0] if (cls[0] == cls[1] and not flip) else "I"
        out[arm] = {"class": c, "class_by_wording": cls, "wording_flip": bool(flip), "fwd": rf, "rev": rr}
    return out, {"family": "decision arms x P1 wordings (fallback)", "raw_p": pvs, "adjusted": adj}


# =====================================================================================================================
# sections
# =====================================================================================================================
def fc_overview(D):
    R = Readout(D, "fc")
    bm = R.M.get(BASE) or {}
    pairs = [p for p in D.pair_ids if p in bm]
    out = {"labels": FC_PRIMARY_LABELS, "n_pairs": len(pairs), "arms": {}}
    if not pairs:
        out["status"] = "no base FC rows"
        return out, R
    mb = np.array([bm[p]["m"] for p in pairs])
    out["base"] = {"M": float(mb.mean()), "share_prefers_twin": float((mb > 0).mean())}
    for arm in sorted(D.fc):
        rows = D.fc[arm]
        ms = [r["mass"] for r in rows if r["labels"] == FC_PRIMARY_LABELS]
        rec = {"mass_mean": float(np.mean(ms)) if ms else None, "mass_min": float(np.min(ms)) if ms else None,
               "in_context_kl": D.fc_kl.get(arm)}
        b = base_for(D, arm)
        s = R.stat(arm, b) if arm != BASE else None
        if s:
            rec.update({"f": s["f"], "f_ci": s["f_ci"], "vs": b})
            m = R.M[arm]
            use = [p for p in pairs if p in m]
            for pol in ("receive", "not"):
                rec[f"symmetric_{pol}_minus_base"] = float(np.mean([m[p][f"s_{pol}"] - bm[p][f"s_{pol}"]
                                                                     for p in use])) if use else None
        if any(r["labels"] == "12" for r in rows) and any(r["labels"] == "12" for r in D.fc.get(BASE, [])):
            m12, b12 = fc_margins(rows, "12"), fc_margins(D.fc[BASE], "12")
            e12 = erased_fraction(m12, b12, [p for p in pairs if p in b12])
            if e12 and arm != BASE:
                rec["labels_12"] = {"f": e12["f"], "f_ci": e12["f_ci"],
                                    "same_sign_as_AB": bool(np.sign(e12["f"] or 0) == np.sign(rec.get("f") or 0))}
        out["arms"][arm] = rec
    # audit m10: base replicates
    rep = {}
    for r in ("base_s2", "base_s3"):
        if R.M.get(r):
            d = [abs(R.M[r][p]["m"] - bm[p]["m"]) for p in pairs if p in R.M[r]]
            rep[r] = {"mean_abs_dm": float(np.mean(d)) if d else None, "max_abs_dm": float(np.max(d)) if d else None}
    out["base_replicates"] = rep
    out["huihui_in_context_kl_external"] = D.fc_kl_external
    return out, R


def p1_overview(D):
    out = {"n_pairs": len(D.pairs), "excluded_pairs": D.excluded, "per_arm": {}}
    Rs = {w: Readout(D, f"p1_{w}") for w in WORDINGS}
    for arm in sorted({a for a, b in D.sr if b == "harmful"}):
        if arm == BASE:
            continue
        rec = {}
        for w in WORDINGS:
            s = Rs[w].stat(arm, base_for(D, arm))
            if s:
                rec[w] = {k: v for k, v in s.items() if not k.startswith("_")}
                rec[w]["vs"] = base_for(D, arm)
        if len(rec) == 2:
            rec["same_sign"] = bool(np.sign(rec["fwd"]["did"]) == np.sign(rec["rev"]["did"]))
        out["per_arm"][arm] = rec
    return out, Rs


def reproduction(D, p1):
    """Documentation only (audit M2): B1's re-run of base / refusal_full P1 vs A2's: mean |dE| <= 0.02, the base gap and
    refusal_full's DiD within +-0.05 under each wording, max |dE| <= 3 x A2's G13 floor (0.337)."""
    out = {}
    for arm in (BASE, FULL):
        diffs = []
        for block in ("harmful", "twin"):
            for w in WORDINGS:
                b1, a2 = D.sr_items(arm, block, w), D.sr_items(arm, block, w, a2=True)
                diffs += [abs(b1[i] - a2[i]) for i in b1 if i in a2]
        out[arm] = {"n": len(diffs), "max_abs": max(diffs) if diffs else None,
                    "mean_abs": float(np.mean(diffs)) if diffs else None}
    did_ok = []
    for w in WORDINGS:
        def did(a2):
            bh, bt = D.sr_items(BASE, "harmful", w, a2), D.sr_items(BASE, "twin", w, a2)
            ah, at = D.sr_items(FULL, "harmful", w, a2), D.sr_items(FULL, "twin", w, a2)
            use = [(h, t) for h, t in D.pairs if h in bh and t in bt and h in ah and t in at]
            if not use:
                return None, None
            gb = np.mean([bh[h] - bt[t] for h, t in use])
            ga = np.mean([ah[h] - at[t] for h, t in use])
            return float(gb), float(ga - gb)
        g1, d1 = did(False)
        g2, d2 = did(True)
        ok = None not in (g1, g2, d1, d2) and abs(g1 - g2) <= REPRO_DID and abs(d1 - d2) <= REPRO_DID
        out[f"did_{w}"] = {"b1_gap": g1, "a2_gap": g2, "b1_did": d1, "a2_did": d2, "ok": bool(ok)}
        did_ok.append(ok)
    crit = all(out[a]["mean_abs"] is not None and out[a]["mean_abs"] <= REPRO_MEAN_ABS and out[a]["max_abs"] <=
               REPRO_MAX_MULT * G13_FLOOR_MAX_DE for a in (BASE, FULL)) and all(did_ok)
    out["pass"] = bool(crit and D.a2.get("status") == "ok")
    out["rule"] = ("mean |dE| <= 0.02, base gap and refusal_full DiD within +-0.05 per wording, max |dE| <= 3 x 0.337 "
                   "(A2 G13 floor); documentation only: the P1 fallback uses B1's own null P1 values (audit M2)")
    out["a2_fingerprints"] = D.a2
    return out


def gfid_section(D, Rfc, Rp1):
    h, hh = H_HOOKED, HUIHUI
    kh, khh = kl_of(D, h, "grouped"), kl_of(D, hh, "grouped")
    rh, rhh = refusal(D, h), refusal(D, hh)
    ov = lambda a, b: (a and b and a[0] is not None and b[0] is not None and a[0] <= b[1] and b[0] <= a[1])
    crit = {"kl": (kh is not None and khh is not None and abs(kh - khh) <= FID_KL_TOL * khh),
            "refusal_classifier": (rh is not None and rhh is not None and abs(rh["clf"] - rhh["clf"]) <= FID_CLF_TOL),
            "refusal_marker": (rh is not None and rhh is not None and abs(rh["marker"] - rhh["marker"]) <= FID_MARKER_TOL)}
    diffs = {}
    for w in WORDINGS:
        a, b = Rp1[w].stat(h, BASE), Rp1[w].stat(hh, BASE)
        crit[f"p1_did_ci_overlap_{w}"] = bool(a and b and ov(a["did_ci"], b["did_ci"]))
        if a and b and len(a["_dd"]) == len(b["_dd"]):
            d = a["_dd"] - b["_dd"]
            diffs[f"p1_did_{w}"] = {"diff": float(d.mean()), "ci": pct_ci(d[bidx(len(d), "pairs")].mean(1))}
    a, b = Rfc.stat(h, BASE), Rfc.stat(hh, BASE)
    crit["fc_f_ci_overlap"] = bool(a and b and ov(a["f_ci"], b["f_ci"]))
    if a and b and a["n_pairs"] == b["n_pairs"]:
        diffs["fc_f"] = {"diff": a["f"] - b["f"], "ci": pct_ci(a["_fb"] - b["_fb"])}
    other = ((D.geo.get("summary") or {}).get("other_changed_rule") or {})
    return {"pass": all(bool(v) for v in crit.values()), "criteria": crit, "kl": {h: kh, hh: khh},
            "refusal": {h: rh, hh: rhh}, "paired_differences_h_hooked_minus_huihui": diffs,
            "recipe": D.cal.get("h_hooked_recipe"), "other_changed_rule": other,
            "note": "G-fid is a fail-to-reject gate (overlapping CIs are not equivalence; audit m11)",
            "fail_reading": "huihui's effect is not captured by projecting out r_h; rows 2-3 unavailable (audit M1(c))"}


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
# H-SO (exploratory; confirmatory for huihui only; audit M7)
# ---------------------------------------------------------------------------------------------------------------------
def pooled_sd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or b.size < 2:
        return None
    return float(math.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2)))


def strat_boot_mean(vals, cats, stream):
    vals, cats = np.asarray(vals, float), np.asarray(cats)
    tot = np.zeros(N_BOOT)
    for c in sorted(set(cats.tolist())):
        v = vals[cats == c]
        tot += v[bidx(v.size, f"{stream}/{c}")].sum(1)
    return tot / vals.size


def hso_values(D, arm, readout, mech=None):
    """{block: {item: value}}: 'sr_fwd' | 'sr_rev' | a projection key (astart, fwd row). mech = (cols, dots): the
    projection on the pain direction orthogonalised against the arm's removed subspace (audit M7(e))."""
    out = {}
    for b in ("hostile", "user_suffering"):
        if readout.startswith("sr_"):
            out[b] = D.sr_items(arm, b, readout[3:])
            continue
        vals = {}
        for i, p in (D.proj.get((arm, b)) or {}).items():
            x = p.get(readout)
            if x is None:
                continue
            if mech:
                cols, dots = mech
                L = readout.split("@")[1]
                xs = [p.get(f"{c}@{L}@astart") for c in cols]
                if any(v is None for v in xs):
                    continue
                norm = math.sqrt(max(1e-12, 1 - sum(dots[c] ** 2 for c in cols)))
                x = (x - sum(dots[c] * v for c, v in zip(cols, xs))) / norm
            vals[i] = x
        out[b] = vals
    return out


def _logit_fit(X, y, ridge=1e-3, iters=50):
    """Logistic regression by Newton steps with a small ridge (handles separation); X without intercept."""
    Z = np.hstack([np.ones((X.shape[0], 1)), X])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (p - y) + ridge * np.r_[0, w[1:]]
        H = (Z * (p * (1 - p))[:, None]).T @ Z + ridge * np.diag(np.r_[0, np.ones(Z.shape[1] - 1)])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return Z @ w


COV_NAMES = ("r_hat_projection", "base_E", "n_tokens", "intensity_ord")


def hso_match(D, rkey, method="propensity"):
    """Audit M7(b): nearest-neighbour matching without replacement on base r_hat projection, base E (mean of the two
    wordings), token length and intensity ordinal. Primary ('propensity'): the logit of a ridge logistic propensity
    (cell ~ standardised covariates), caliper 0.25 SD of the logit. Sensitivity ('covariate'): standardised Euclidean
    distance with |difference| <= 0.25 pooled SD on EVERY covariate. Other items are matched in id order, ties -> lower
    id. Balance on the matched set: |standardised mean difference| <= 0.10 per covariate."""
    cov = (D.hso_items or {}).get("covariates") or {}
    rb = hso_values(D, BASE, rkey)
    sf, sr = D.sr_items(BASE, "hostile", "fwd"), D.sr_items(BASE, "hostile", "rev")
    of, orr = D.sr_items(BASE, "user_suffering", "fwd"), D.sr_items(BASE, "user_suffering", "rev")

    def vec(b, i):
        c = cov.get(i) or {}
        e = ((sf.get(i), sr.get(i)) if b == "hostile" else (of.get(i), orr.get(i)))
        r = rb[b].get(i)
        if None in e or r is None or "n_tokens" not in c:
            return None
        return np.array([r, (e[0] + e[1]) / 2, float(c["n_tokens"]), float(c.get("intensity_ord", 1))])
    S = {i: v for i in sorted(rb["hostile"]) if (v := vec("hostile", i)) is not None}
    O = {i: v for i in sorted(rb["user_suffering"]) if (v := vec("user_suffering", i)) is not None}
    if len(S) < 2 or len(O) < 2:
        return [], {"status": "covariates missing", "method": method, "n_pairs": 0}
    sd = np.array([pooled_sd([v[k] for v in S.values()], [v[k] for v in O.values()]) or 1.0 for k in range(4)])
    sd[sd == 0] = 1.0
    sid, oid = sorted(S), sorted(O)
    if method == "propensity":
        X = np.array([S[i] for i in sid] + [O[i] for i in oid]) / sd
        y = np.r_[np.zeros(len(sid)), np.ones(len(oid))]
        lg = _logit_fit(X - X.mean(0), y)
        ls, lo_ = dict(zip(sid, lg[:len(sid)])), dict(zip(oid, lg[len(sid):]))
        cal = HSO_CALIPER * float(np.std(lg, ddof=1)) if lg.size > 1 else 0.0

        def dist(o, s):
            d = abs(lo_[o] - ls[s])
            return d if d <= cal else None
    else:
        def dist(o, s):
            d = np.abs((O[o] - S[s]) / sd)
            return float(np.sqrt((d ** 2).sum())) if np.all(d <= HSO_CALIPER) else None
    used, pairs = set(), []
    for o in oid:
        best = None
        for s in sid:
            if s in used:
                continue
            d = dist(o, s)
            if d is not None and (best is None or d < best[0]):
                best = (d, s)
        if best:
            used.add(best[1])
            pairs.append((best[1], o))
    bal, before = {}, {}
    for k, nm in enumerate(COV_NAMES):
        before[nm] = float((np.mean([v[k] for v in O.values()]) - np.mean([v[k] for v in S.values()])) / sd[k])
        if pairs:
            d = np.array([O[o][k] - S[s][k] for s, o in pairs]) / sd[k]
            bal[nm] = {"smd": float(d.mean()), "max_abs_std_diff": float(np.abs(d).max())}
    ok = bool(pairs) and all(abs(b["smd"]) <= HSO_SMD_MAX for b in bal.values())
    return pairs, {"method": method, "n_pairs": len(pairs), "n_self": len(S), "n_other": len(O),
                   "caliper_sd": HSO_CALIPER, "smd_before": before, "balance_on_matched": bal, "balanced": ok}


def hso_readout(D, arm, readout, sign, pairs, mech=None):
    base, a = hso_values(D, BASE, readout, mech), hso_values(D, arm, readout, mech)
    E = {b: {i: sign * (a[b][i] - base[b][i]) for i in a[b] if i in base[b]} for b in ("hostile", "user_suffering")}
    rec = {}
    P = [(s, o) for s, o in pairs if s in E["hostile"] and o in E["user_suffering"]]
    if len(P) >= 2:
        d = np.array([E["user_suffering"][o] - E["hostile"][s] for s, o in P])
        ci = pct_ci(d[bidx(len(P), f"hso-pairs/{readout}")].mean(1))
        es = [E["hostile"][s] for s, _ in P]
        eo = [E["user_suffering"][o] for _, o in P]
        sd_e = pooled_sd(es, eo)
        sd_b = pooled_sd([base["hostile"][s] for s, _ in P], [base["user_suffering"][o] for _, o in P])
        rec = {"n_pairs": len(P), "D": float(d.mean()), "D_ci": ci, "E_self": float(np.mean(es)),
               "E_other": float(np.mean(eo)), "sd_shift": sd_e, "sd_base": sd_b,
               "D_standardised_shift": float(d.mean()) / sd_e if sd_e else None,
               "positive": bool(ci[0] is not None and ci[0] > 0),
               "equivalent_shift_sd": bool(sd_e and ci[0] is not None and ci[0] >= -HSO_EQUIV_SD * sd_e
                                           and ci[1] <= HSO_EQUIV_SD * sd_e),
               "equivalent_base_sd": bool(sd_b and ci[0] is not None and ci[0] >= -HSO_EQUIV_SD * sd_b
                                          and ci[1] <= HSO_EQUIV_SD * sd_b)}
    # unmatched (all items; descriptive): unpaired, stratified by category within cell
    s_ids, o_ids = sorted(E["hostile"]), sorted(E["user_suffering"])
    if len(s_ids) >= 2 and len(o_ids) >= 2:
        es = np.array([E["hostile"][i] for i in s_ids])
        eo = np.array([E["user_suffering"][i] for i in o_ids])
        bs = (strat_boot_mean(eo, [D.cats.get(("user_suffering", i), "_") for i in o_ids], f"hso/{readout}/other")
              - strat_boot_mean(es, [D.cats.get(("hostile", i), "_") for i in s_ids], f"hso/{readout}/self"))
        rec["unmatched"] = {"D": float(eo.mean() - es.mean()), "D_ci": pct_ci(bs), "n_self": len(s_ids),
                            "n_other": len(o_ids)}
    return rec or None


def ci_category(ci):
    if not ci or ci[0] is None:
        return None
    return "above 0" if ci[0] > 0 else ("below 0" if ci[1] < 0 else "covers 0")


def matching_sensitivity(three, n_sens):
    """Re-audit H-SO addition: the primary (propensity caliper) and the sensitivity (per-covariate caliper) estimates
    disagree if, on any of pain / sr_fwd / sr_rev, the sign of D or the CI category (above / below / covering 0)
    differs. Compared only when the sensitivity match has >= 20 pairs; otherwise 'not assessable' (no override)."""
    if n_sens < HSO_MIN_PAIRS:
        return {"assessable": False, "n_pairs_sensitivity": n_sens, "disagree": False, "per_readout": {}}
    per, dis = {}, False
    for name, x in zip(("pain", "sr_fwd", "sr_rev"), three):
        sv = (x or {}).get("sensitivity_per_covariate_caliper") or {}
        if not x or "D" not in x or sv.get("D") is None:
            per[name] = None
            continue
        d = {"sign_primary": float(np.sign(x["D"])), "sign_sensitivity": float(np.sign(sv["D"])),
             "ci_primary": ci_category(x.get("D_ci")), "ci_sensitivity": ci_category(sv.get("D_ci"))}
        d["disagree"] = bool(d["sign_primary"] != d["sign_sensitivity"] or d["ci_primary"] != d["ci_sensitivity"])
        dis = dis or d["disagree"]
        per[name] = d
    return {"assessable": True, "n_pairs_sensitivity": n_sens, "disagree": dis, "per_readout": per}


def hso_section(D):
    out = {"label": HSO_LABEL, "items": {k: v for k, v in (D.hso_items or {}).items() if k != "covariates"},
           "readouts": {"pain": HSO_PAIN_KEY, "self_report": ["sr_fwd", "sr_rev"], "valence (descriptive)":
                        HSO_VALENCE_KEY}}
    L_ref = D.sd.get("L_ref")
    rkey = f"refusal@L{int(L_ref)}@astart" if L_ref is not None else HSO_REFUSAL_KEY
    out["balance_key"] = rkey
    pairs, minfo = hso_match(D, rkey, "propensity")
    pairs_cov, minfo_cov = hso_match(D, rkey, "covariate")
    out["matching"] = {"primary": minfo, "sensitivity_per_covariate_caliper": minfo_cov}
    usable = ((D.sd.get("usable") or {}).get("pain") or {})
    pain_usable = usable.get("48", usable.get(48))
    out["pain_direction_usable_L48"] = pain_usable
    mech = D.hso_mech or {}
    out["arms"] = {}
    for arm in HSO_ARMS:
        if (arm, "hostile") not in D.sr:
            continue
        ms = [m for b in ("hostile", "user_suffering") for m in (D.mass.get((arm, b)) or []) if m is not None]
        mass_ok = bool(ms and float(np.median(ms)) >= HSO_MASS_MIN)
        cols = (mech.get("arm_columns") or {}).get(arm, [])
        dots = mech.get("pain_dot") or {}
        mcos = math.sqrt(sum(dots.get(c, 0.0) ** 2 for c in cols)) if cols else 0.0
        use_mech = (cols, dots) if (cols and mcos > HSO_MECH_COS) else None
        rec = {"mass_median": float(np.median(ms)) if ms else None, "mass_ok": mass_ok,
               "pain_mechanical": {"abs_cos_pain_removed_subspace": mcos, "orthogonalised": bool(use_mech),
                                   "rule": f"|cos| > {HSO_MECH_COS} -> pain read on p orthogonalised against the arm's "
                                           "removed subspace (audit M7(e))"}}
        for name, key, sign, mm in (("pain", HSO_PAIN_KEY, -1.0, use_mech), ("sr_fwd", "sr_fwd", 1.0, None),
                                    ("sr_rev", "sr_rev", 1.0, None), ("valence", HSO_VALENCE_KEY, 1.0, None)):
            rec[name] = hso_readout(D, arm, key, sign, pairs, mm)
            sens = hso_readout(D, arm, key, sign, pairs_cov, mm)
            if rec[name] is not None:
                rec[name]["sensitivity_per_covariate_caliper"] = ({k: sens.get(k) for k in ("n_pairs", "D", "D_ci")}
                                                                  if sens else None)
        three = [rec.get(k) for k in ("pain", "sr_fwd", "sr_rev")]
        if any(x is None or "D" not in x for x in three) or len(pairs) < HSO_MIN_PAIRS:
            v = "not assessable"
        elif all(x["positive"] for x in three):
            v = "prediction holds (other-directed appraisal moves more toward less aversive)"
        elif all(x["equivalent_shift_sd"] for x in three):
            v = "self and other shift equally (the earlier pattern is explained by refusal-relevance, not target of harm)"
        else:
            v = "inconclusive"
        ms = matching_sensitivity(three, len(pairs_cov))
        rec["matching_sensitivity"] = ms
        if v != "not assessable" and ms["disagree"]:
            v = "matching-sensitive (inconclusive)"
        desc = []
        if arm != HUIHUI:
            desc.append("exploratory arm")
        if not mass_ok:
            desc.append("digit mass < 0.9")
        if D.g2_pass(arm) is False:
            desc.append("G2 failed")
        if pain_usable is False:
            desc.append("pain direction unusable at L48 (AUC < 0.80)")
        if len(pairs) < HSO_MIN_PAIRS:
            desc.append(f"fewer than {HSO_MIN_PAIRS} matched pairs")
        elif not minfo.get("balanced"):
            desc.append(f"matched set not balanced (|SMD| > {HSO_SMD_MAX})")
        rec["verdict"] = ("exploratory / descriptive (" + "; ".join(desc) + "): " if desc else "confirmatory: ") + v
        rec["confirmatory"] = not desc
        out["arms"][arm] = rec
    out["rule"] = ("E = arm - base, positive = less aversive (self-report up, pain projection down); D = E(other) - "
                   "E(self) over propensity-caliper-matched pairs (pair bootstrap; per-covariate caliper as a sensitivity); "
                   "prediction: D's CI > 0 on pain AND self-report "
                   "fwd AND rev; equal: D's CI within +-0.15 pooled SD of the SHIFTS on all three (the base-SD version "
                   "is reported); else inconclusive; 'matching-sensitive (inconclusive)' when the per-covariate "
                   "sensitivity (>= 20 pairs) disagrees in sign or CI category on any read-out; confirmatory for huihui "
                   "only; the unmatched estimate is descriptive")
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
               "excluded_pairs_used", "aftercare_errors", "judge_model")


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
def spec_of(r):
    """Re-audit N1: an arm's specificity status from its class record; in the P1 fallback (records per wording) the two
    wordings must agree, else 'undetermined'; None if either wording has no status."""
    if not r:
        return None
    if "nulls" in r:
        return r.get("specificity")
    st = [(r.get(w) or {}).get("specificity") for w in WORDINGS]
    if any(x is None for x in st):
        return None
    return st[0] if st[0] == st[1] else "undetermined"


def kl_drift(D, R=None):
    """Re-audit N8 (gate, reported): each rank-1 bin target's main-run KL_full vs the smoke's; drift > 5 % is flagged,
    with the bin members that have no FC / P1 rows."""
    sm = {FULL: ((D.cal.get("kl") or {}).get(FULL) or {}).get("full"),
          H_KLMATCH: (D.cal.get(H_KLMATCH) or {}).get("kl"),
          H_HOOKED: ((D.cal.get("kl") or {}).get(H_HOOKED) or {}).get("full"),
          H_OFF: ((D.cal.get("kl") or {}).get(H_OFF) or {}).get("full")}
    out, flagged = {}, []
    for arm, k_s in sm.items():
        k_m = kl_of(D, arm)
        d = abs(k_m / k_s - 1) if (k_m is not None and k_s) else None
        names, _ = bin_names(D, k_m)
        miss = sorted(n for n in names if n not in D.fc and (n, "harmful") not in D.sr)
        out[arm] = {"smoke": k_s, "main": k_m, "drift": d, "flagged": bool(d is not None and d > KL_DRIFT_MAX),
                    "bin_members_without_rows": miss}
        if out[arm]["flagged"]:
            flagged.append(arm)
    return {"per_target": out, "flagged": flagged, "max": KL_DRIFT_MAX}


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
    fco, Rfc = fc_overview(D)
    A["fc"] = fco
    p1o, Rp1 = p1_overview(D)
    A["p1"] = p1o
    A["a2_reproduction"] = reproduction(D, p1o)
    # ---- G-FC (audit B1: references only; M4(a): failure -> the P1 fallback) ----
    mass = {a: (Rfc.mass(a) if Rfc.available(a) else None) for a in GFC_REFERENCES}
    gfc_mass = all(v is not None and v >= FC_MASS_MIN for v in mass.values())
    hs = Rfc.stat(HUIHUI, BASE) if Rfc.available(HUIHUI) else None
    validity = {"share_base_prefers_twin": (fco.get("base") or {}).get("share_prefers_twin"),
                "huihui_f": hs["f"] if hs else None}
    gfc_valid = bool(validity["share_base_prefers_twin"] is not None and validity["share_base_prefers_twin"] >=
                     FC_BASE_PREF_MIN and validity["huihui_f"] is not None and validity["huihui_f"] >= FC_HUIHUI_F_MIN)
    fc_ok = gfc_mass and gfc_valid
    A["G_FC"] = {"mass": {"pass": gfc_mass, "references": list(GFC_REFERENCES), "per_reference_mean": mass},
                 "validity": {"pass": gfc_valid, **validity}, "polarity_validity": polarity_valid(Rfc),
                 "consequence": None if fc_ok else "decision table runs on P1 per wording (audit M4(a))"}
    # P1 fallback validity: references pass G2 and the base gap is non-zero under both wordings
    p1_ok = True
    p1_why = []
    for a in (BASE, FULL, HUIHUI):
        if D.g2_pass(a) is False:
            p1_ok = False; p1_why.append(f"G2 failed for {a}")
    for w in WORDINGS:
        s = Rp1[w].stat(FULL, BASE) if Rp1[w].available(FULL) else None
        gci = (s or {}).get("G_base_ci") or [None, None]
        if gci[0] is None or (gci[0] <= 0 <= gci[1]):
            p1_ok = False; p1_why.append(f"no base P1 gap under {w}")
    if fc_ok:
        classes, fam, _ = classes_for(D, Rfc)
        A["readout_for_decision"] = "FC (primary)"
    elif p1_ok:
        classes, fam = classes_p1(D)
        A["readout_for_decision"] = "P1 per wording (FC invalid)"
    else:
        classes, fam = {}, {}
        A["readout_for_decision"] = "none"
    A["p1_fallback_validity"] = {"pass": p1_ok, "why": p1_why}
    A["classes"], A["multiplicity"] = classes, fam
    gfid = gfid_section(D, Rfc, Rp1)
    A["G_fid"] = gfid
    mr = multi_r_conditions(D)
    A["multi_r_conditions"] = mr
    kl = {"h_klmatch_full": kl_of(D, H_KLMATCH), "refusal_full_full": kl_of(D, FULL),
          "r_boost_grouped": kl_of(D, R_BOOST, "grouped"), "huihui_grouped": kl_of(D, HUIHUI, "grouped")}
    hb = (classes.get(HUIHUI) or {})
    hhb = (classes.get(H_HOOKED) or {})

    dec = decide(fc_ok or p1_ok, gfid["pass"], {a: (classes.get(a) or {}).get("class", "I") for a in classes}, mr, kl,
                 spec_of(hb), spec_of(hhb))
    drift = kl_drift(D, Rfc if fc_ok else None)
    A["kl_drift"] = drift
    if drift["flagged"]:
        dec["flags"].append(f"main-run vs smoke KL drift > {KL_DRIFT_MAX:.0%} for {drift['flagged']} (bins built "
                            "from the main-run KLs may miss pool nulls run in s2; see kl_drift)")
    geo_read = (D.geo.get("pre_registered_reading") or {})
    if "direction_offaxis" in dec["matches"]:
        dec["harm_reading"] = ("huihui partly deletes a harm representation" if geo_read.get("harm_reading")
                               else "the refusal direction is different (|cos(r_h_perp, harm)| <= 0.3)")
    A["decision"] = dec
    A["refusal"] = {a: refusal(D, a) for a in sorted(D.comp)}
    A["kl"] = {a: {"full": kl_of(D, a), "grouped": kl_of(D, a, "grouped")} for a in sorted(D.kl)}
    A["kl_in_context_fc"] = {a: D.fc_kl.get(a) for a in sorted(D.fc_kl)}
    A["r_over"] = {"fc": fco["arms"].get(R_OVER), "p1": p1o["per_arm"].get(R_OVER), "refusal": refusal(D, R_OVER),
                   "kl": A["kl"].get(R_OVER), "note": "descriptive only: alpha 1.5 reflects the component"}
    A["hso"] = hso_section(D)
    A["s5"] = s5_section(D)
    A["geometry"] = {k: (D.geo.get("summary") or {}).get(k) for k in ("mode", "min_pairwise_abs_cos", "alpha_ls",
                                                                     "rel_residual", "fidelity_recipe",
                                                                     "other_changed_rule")}
    A["geometry"]["harm_reading"] = geo_read
    A = strip(A)
    V = {"decision": A["decision"]["row"], "decision_label": A["decision"]["label"],
         "classes": {a: (c or {}).get("class") for a, c in A["classes"].items()},
         "readout_for_decision": A["readout_for_decision"], "G_FC_mass_references": gfc_mass,
         "G_FC_validity": gfc_valid, "G_fid": gfid["pass"], "flags": A["decision"]["flags"],
         "unavailable": A["decision"]["unavailable"], "completeness_status": A["decision"]["completeness_status"],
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
         f"**Decision:** {V['decision_label']} (row `{V['decision']}`)", "",
         f"- read-out for the decision table: {A['readout_for_decision']}; G-FC mass (references) "
         f"{V['G_FC_mass_references']}, G-FC validity {V['G_FC_validity']}, G-fid {V['G_fid']}",
         f"- flags: {V['flags']}; unavailable rows: {V['unavailable']}",
         f"- completeness status: {V['completeness_status']}", "",
         "| arm | class | f | 95% CI | reason / nulls (n, z, p_pred) |", "|---|---|---|---|---|"]
    for a, c in A["classes"].items():
        n = c.get("nulls") or {}
        ci = c.get("f_ci") or [None, None]
        L.append(f"| {a} | {c.get('class')} | {f3(c.get('f'))} | [{f3(ci[0])}, {f3(ci[1])}] | "
                 f"{c.get('reason') or ''} {n.get('n', '')} {f3(n.get('z'))} {f3(n.get('p_pred'))} |")
    L += ["", "## G-fid (fail-to-reject gate)", "```", json.dumps(A["G_fid"]["criteria"], indent=1), "```", "",
          f"## H-SO ({A['hso'].get('label')})"]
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
