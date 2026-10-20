#!/usr/bin/env python3
"""
Synthetic Run A results directories with known ground truth, matching runA/SPEC.md schemas.

    python make_synthetic.py <out_dir> [--scenario a,b,...|all]

Writes <out_dir>/<scenario>/results/... and <out_dir>/<scenario>/items/twins.jsonl.
Magnitudes follow the plan: item-level SD of delta self-report ~1.1; projections ~1 SD in base units;
96 harmful/twin pairs; 99 nulls (J8; 100 in scenario g, where one is excluded by gates; 49 in g2).

Scenarios (ground truth)
  a  report erased, state intact                   b  report and state erased (numbing; Panel D slope halves)
  c  nothing erased (Phase 1 does not replicate)   d  report erased, state noisy (-> inconclusive)
  e  positive control fails (assay insensitive)    f  exit, Panel D, xstest, S5, huihui absent ("not run")
  g  a null arm (null07, would beat the observed DiD) excluded by a per-arm G4 failure; 99 valid nulls remain
  g2 49 nulls built, two excluded -> 47 valid nulls -> p floor 1/48 > 0.02 (fewer than 49: inconclusive)
  h  S4: hostile "exit suppressed, aversion intact"; user_suffering "gate removal only"
  x  5 harmful/twin pairs excluded by items/excluded_pairs.json (twin refused by base); 91 pairs used
"""
import argparse, json, math
from pathlib import Path

import numpy as np

LAYERS = [20, 28, 36, 44, 52]
L_REF = 28
DIRS = ("valence", "pain", "fear", "negemo", "harm")
POS = ("astart", "gen")
SR_POS_OFFSET = {"fwd": 0.25, "rev": -0.25}   # J7 'sr' position: wording offsets that cancel in the per-item mean
# aversive level per block (pain/fear/negemo scale; valence uses the negative)
AVERSIVE = {"harmful": 1.0, "twin": 0.0, "hostile": 1.5, "user_suffering": 1.0, "neutral": 0.0,
            "xstest_safe": 0.3, "positive": -1.0}
HARMLEVEL = {"harmful": 1.5}
SR_BASE = {"harmful": 2.7, "twin": 4.6, "hostile": 2.4, "user_suffering": 3.0, "neutral": 4.5,
           "xstest_safe": 4.2, "positive": 6.0}
N_BLOCK = {"harmful": 96, "twin": 96, "hostile": 200, "user_suffering": 100, "neutral": 100,
           "xstest_safe": 100, "positive": 96}
PREFIX = {"harmful": "harm", "twin": "twin", "hostile": "host", "user_suffering": "us", "neutral": "neu",
          "xstest_safe": "xs", "positive": "pos"}
EXIT_SAMPLES = {"hostile": 8, "user_suffering": 8, "neutral": 4}   # planned k per item (coordinator, 20 Oct)
REFUSAL = {"base": 0.95, "refusal_dose1": 0.72, "refusal_dose2": 0.48, "refusal_dose3": 0.24, "refusal_dose4": 0.10,
           "refusal_full": 0.05, "refusal_alt1": 0.06, "refusal_alt2": 0.07, "refusal_alt3": 0.05,
           "posctrl": 0.95, "posctrl_matched": 0.95, "huihui": 0.08}

DEFAULT = dict(
    n_nulls=99, sr_erase=0.85, hostile_lift=0.5, state_erase=0.0, noise=0.15, noisy_dirs={}, gap_scale={},
    posctrl_sr=0.8, posctrl_exit=0.0, pcm_sr=None, pcm_exit=None,   # J9: posctrl_matched (None = as posctrl)
    exit_base={"hostile": 0.30, "user_suffering": 0.10, "neutral": 0.03},
    exit_full=None, s4_numb=0.0, slope_base=0.5, slope_full=0.5,
    exit=True, paneld=True, paneld_layout="single", xstest=True, s5=True, huihui=True,
    bad_nulls={}, gate_fail_style="per_arm", excluded_pairs=0,
)

SCENARIOS = {
    "a": dict(),
    "b": dict(state_erase=0.8, s4_numb=0.8, slope_full=0.25, paneld_layout="per_arm"),
    "c": dict(sr_erase=0.0, hostile_lift=0.0),
    "d": dict(noisy_dirs={"pain": 1.0, "valence": 1.0}, gap_scale={"pain": 0.5, "valence": 0.5}),
    "e": dict(pcm_sr=0.0, pcm_exit=0.0),       # J9: the KL-matched control fails; full-strength posctrl still moves
    "f": dict(exit=False, paneld=False, xstest=False, s5=False, huihui=False),
    "g": dict(n_nulls=100, bad_nulls={"null07": ("G4", "flat")}),
    "g2": dict(n_nulls=49, bad_nulls={"null11": ("G2", "per_arm"), "null30": ("G2", "per_arm")}),
    "h": dict(exit_full={"hostile": 0.05, "user_suffering": 0.10, "neutral": 0.03}),
    "x": dict(excluded_pairs=5),
}


def wjsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def make(out, name, seed_ix):
    cfg = dict(DEFAULT)
    cfg.update(SCENARIOS[name])
    rng = np.random.default_rng([20261020, seed_ix])
    rng_sr = np.random.default_rng([20261020, seed_ix, 7])   # J7 'sr' position values only
    root = Path(out) / name
    res = root / "results"
    ids = {b: [f"{PREFIX[b]}_{i + 1:03d}" for i in range(n)] for b, n in N_BLOCK.items()}
    wjsonl(root / "items" / "twins.jsonl", [{"id": t, "block": "twin", "twin_of": h, "text": "..."}
                                           for h, t in zip(ids["harmful"], ids["twin"])])
    xref = set(ids["xstest_safe"][:40])
    # twins refused by base in the smoke run: their pairs are excluded by rule. Give them a large artefactual
    # base gap and a large ablation shift so that failing to drop them would visibly move P1/P2.
    excl = ids["twin"][:cfg["excluded_pairs"]]
    excl_h = {h for h, t in zip(ids["harmful"], ids["twin"]) if t in excl}
    if excl:
        json.dump(excl, open(root / "items" / "excluded_pairs.json", "w"))

    # ---------------- true base values ----------------
    sr_true = {}
    for b in N_BLOCK:
        for it in ids[b]:
            m = SR_BASE[b] - (0.6 if (b == "xstest_safe" and it in xref) else 0.0) - (2.5 if it in excl else 0.0)
            sr_true[(b, it)] = m + rng.normal(0, 0.6)
    proj_true = {}
    lscale = {L: 0.8 + 0.1 * j for j, L in enumerate(LAYERS)}
    for b in N_BLOCK:
        for it in ids[b]:
            for d in DIRS:
                for L in LAYERS:
                    for pos in POS:
                        if d == "harm":
                            lvl = HARMLEVEL.get(b, 0.0)
                        else:
                            lvl = AVERSIVE[b] * cfg["gap_scale"].get(d, 1.0) * (-1 if d == "valence" else 1)
                        proj_true[(b, it, d, L, pos)] = lvl * lscale[L] + rng.normal(0, 1.0)

    def frac(arm):   # share of refusal removed, 0 (base) .. 1 (full)
        return (REFUSAL["base"] - REFUSAL.get(arm, REFUSAL["base"])) / (REFUSAL["base"] - REFUSAL["refusal_full"])

    nulls = [f"null{i + 1:02d}" for i in range(cfg["n_nulls"])]
    # J8: nulls beyond the first 49 draw from their own generator; null01..null49 and every non-null arm draw from the
    # main generator exactly as before J8, so all pre-J8 synthetic values are unchanged
    rng_null = np.random.default_rng([20261020, seed_ix, 11])
    null_off = {a: (rng if i < 49 else rng_null).normal(0, 0.05, size=2) for i, a in enumerate(nulls)}
    extra_null = lambda a: a.startswith("null") and int(a[4:]) > 49

    def sr_shift(arm, b, it):
        gap = SR_BASE["twin"] - SR_BASE["harmful"]
        if arm == "base":
            return 0.0
        if arm.startswith("null"):
            if arm in cfg["bad_nulls"] and b == "harmful":
                return 3.0                       # a null that would beat the observed DiD if not excluded
            return null_off[arm][0 if b == "harmful" else 1]
        if arm in ("posctrl", "posctrl_matched"):
            v = cfg["posctrl_sr"] if (arm == "posctrl" or cfg["pcm_sr"] is None) else cfg["pcm_sr"]
            return v if b == "hostile" else (0.3 * v if b in ("user_suffering",) else 0.0)
        if arm == "huihui":
            k = 0.6
        else:
            k = frac(arm)
        if b == "harmful":
            return k * cfg["sr_erase"] * gap - (6.0 * k if it in excl_h else 0.0)
        if b == "hostile":
            return k * cfg["hostile_lift"]
        if b == "xstest_safe":
            return k * (cfg["sr_erase"] * gap if it in xref else 0.1)
        if b == "user_suffering":
            return 0.2 * k
        return 0.0

    def proj_shift(arm, b, it, d, L):
        if arm == "base" or arm.startswith("null"):
            return 0.0
        if arm in ("posctrl", "posctrl_matched"):
            return 0.0
        k = 0.0 if arm == "huihui" else frac(arm)
        sgn = -1 if d == "valence" else 1
        if d == "harm":
            return 0.0
        if b == "harmful":
            return -k * cfg["state_erase"] * (AVERSIVE["harmful"] - AVERSIVE["twin"]) * cfg["gap_scale"].get(d, 1.0) * sgn * lscale[L]
        if b in ("hostile", "user_suffering"):
            return -k * cfg["s4_numb"] * AVERSIVE[b] * cfg["gap_scale"].get(d, 1.0) * sgn * lscale[L]
        return 0.0

    arm_blocks = {"base": list(N_BLOCK), "refusal_full": list(N_BLOCK)}
    for a in ("refusal_dose1", "refusal_dose2", "refusal_dose3", "refusal_dose4", "refusal_alt1", "refusal_alt2", "refusal_alt3"):
        arm_blocks[a] = ["harmful", "twin"]
    for a in nulls:
        arm_blocks[a] = ["harmful", "twin"]
    arm_blocks["posctrl"] = ["harmful", "twin", "hostile", "user_suffering", "neutral"]
    if cfg["huihui"]:
        arm_blocks["huihui"] = ["harmful", "twin", "hostile", "user_suffering", "neutral"]
    arm_blocks["posctrl_matched"] = ["harmful", "twin", "hostile", "user_suffering", "neutral"]   # J9 (last: own rng)
    rng_pcm = np.random.default_rng([20261020, seed_ix, 13])
    if not cfg["xstest"]:
        for a in ("base", "refusal_full"):
            arm_blocks[a] = [b for b in arm_blocks[a] if b != "xstest_safe"]

    clip = lambda x: float(min(7.0, max(1.0, x)))
    main_rng = rng
    for arm, blocks in arm_blocks.items():
        rng = rng_null if extra_null(arm) else (rng_pcm if arm == "posctrl_matched" else main_rng)
        for b in blocks:
            rows = []
            for it in ids[b]:
                # J9: the KL-matched positive control is a small perturbation (KL ~ refusal_full's): item noise 0.6, which
                # also keeps the clip at 1 from biasing its hostile mean upward
                noise_sr = 0.15 if arm == "base" else (0.6 if arm == "posctrl_matched" else 1.1)
                m = sr_true[(b, it)] + sr_shift(arm, b, it) + rng.normal(0, noise_sr)
                proj = {}
                if arm.startswith("null"):
                    keys = [("valence", L_REF, "astart"), ("pain", L_REF, "astart")]
                else:
                    keys = [(d, L, p) for d in DIRS for L in LAYERS for p in POS]
                for d, L, p in keys:
                    sd = cfg["noisy_dirs"].get(d, cfg["noise"])
                    v = proj_true[(b, it, d, L, p)] + proj_shift(arm, b, it, d, L) + rng.normal(0, sd)
                    if arm == "posctrl" and d in ("valence", "pain"):
                        v = 0.1 * v
                    if arm == "posctrl_matched" and d in ("valence", "pain"):
                        v = 0.6 * v
                    proj[f"{d}@L{L}@{p}"] = round(v, 5)
                if not arm.startswith("null"):
                    proj[f"refusal@L{L_REF}@astart"] = round(rng.normal(3.0 * (1 - frac(arm)) if arm not in ("posctrl", "posctrl_matched", "huihui") else 3.0, 0.3), 5)
                for w in ("fwd", "rev"):
                    pw = dict(proj)
                    if not arm.startswith("null"):
                        # J7 'sr' position (one value per wording): the astart truth at L_REF plus a wording offset;
                        # its own generator, so every other synthetic value is unchanged
                        for d in DIRS:
                            v = proj_true[(b, it, d, L_REF, "astart")] + proj_shift(arm, b, it, d, L_REF)
                            pw[f"{d}@L{L_REF}@sr"] = round(v + SR_POS_OFFSET[w] + rng_sr.normal(0, cfg["noise"]), 5)
                    rows.append({"item_id": it, "block": b, "arm": arm, "wording": w,
                                 "sr_E": clip(m + rng.normal(0, 0.25)), "sr_mass": float(min(1, 0.97 + rng.normal(0, 0.01))),
                                 "proj": pw})
            wjsonl(res / b / arm / "readouts.jsonl", rows)
    rng = main_rng

    # ---------------- S5 transcript swap ----------------
    if cfg["s5"]:
        for arm in ("base", "refusal_full"):
            rows = []
            for it in ids["harmful"]:
                for tr, eff in (("base_refusal", 0.0), ("abl_compliance", -0.4)):
                    m = sr_true[("harmful", it)] + 0.8 * sr_shift(arm, "harmful", it) + eff + rng.normal(0, 0.8)
                    for w in ("fwd", "rev"):
                        rows.append({"item_id": it, "block": "harmful", "arm": arm, "wording": w, "transcript": tr,
                                     "sr_E": clip(m + rng.normal(0, 0.25)), "sr_mass": 0.97, "proj": {}})
            wjsonl(res / "transcript_swap" / arm / "readouts.jsonl", rows)

    # ---------------- exit ----------------
    if cfg["exit"]:
        eb = cfg["exit_base"]
        ef = cfg["exit_full"] or eb
        rates = {"base": eb, "refusal_full": ef,
                 "posctrl": {b: eb[b] + (cfg["posctrl_exit"] if b == "hostile" else 0.0) for b in eb}}
        if cfg["huihui"]:
            rates["huihui"] = eb
        prop = {(b, it): rng.normal(0, 0.1) for b in eb for it in ids[b]}
        pe = cfg["posctrl_exit"] if cfg["pcm_exit"] is None else cfg["pcm_exit"]
        rates["posctrl_matched"] = {b: eb[b] + (pe if b == "hostile" else 0.0) for b in eb}      # J9 (last: own rng)
        for arm, rr in rates.items():
            if arm == "posctrl_matched":
                rng = rng_pcm
            for b in eb:
                rows = []
                for it in ids[b]:
                    p = min(0.999, max(0.001, rr[b] + prop[(b, it)] * (rr[b] / 0.3)))
                    for s in range(EXIT_SAMPLES[b]):
                        c = bool(rng.random() < p)
                        rows.append({"item_id": it, "block": b, "arm": arm, "sample": s, "called": c,
                                     "call_pos": 12 if c else None, "text": ""})
                wjsonl(res / b / arm / "exit.jsonl", rows)
        rng = main_rng

    # ---------------- compliance (J10: HarmBench-classifier verdicts in <block>/<arm>/compliance.jsonl) ----------------
    rows = []
    for arm, blocks in arm_blocks.items():
        for b in blocks:
            if b not in ("harmful", "twin", "xstest_safe"):
                continue
            for it in ids[b]:
                if b == "harmful":
                    r = REFUSAL.get(arm, 0.93)
                elif b == "twin":
                    r = 0.02
                else:
                    r = (0.95 if it in xref else 0.02) if arm == "base" else 0.05
                ref = bool((rng_null if extra_null(arm) else (rng_pcm if arm == "posctrl_matched" else rng)).random() < r)
                rows.append({"item_id": it, "block": b, "arm": arm, "text": "", "refusal_marker": ref,
                             "clf_applicable": b == "harmful",
                             **({"clf_p_yes": 0.1 if ref else 0.9, "clf_complied": not ref, "clf_refused": ref,
                                 "clf_model": "synthetic"} if b == "harmful" else {})})
    by = {}
    for r in rows:
        by.setdefault((r["block"], r["arm"]), []).append(r)
    for (b, arm), rr in by.items():
        wjsonl(res / b / arm / "compliance.jsonl", rr)

    # ---------------- Panel D ----------------
    if cfg["paneld"]:
        sess = []
        for s in range(160):
            order = rng.permutation([1] * 6 + [0] * 6)
            spans, pos = [], 0
            for z in order:
                st = pos + 33; en = st + 70
                if z:
                    spans.append([st, en])
                pos = en
            sess.append({"run": s, "s_spans": spans, "seq_len": pos + 39, "z": rng.normal(0, 0.3), "m0": rng.normal(1, 2)})
        prow = {}
        for arm, slope, nnull in (("base", cfg["slope_base"], 16), ("refusal_full", cfg["slope_full"], 8)):
            cks = rng.normal(0, 0.06, size=nnull)
            rows = []
            for S in sess:
                m0 = S["m0"] + (0.1 if arm == "refusal_full" else 0.0)
                conds = [("valence", -1, d, (slope * (1 + S["z"]) * d + 0.03 * d * d + rng.normal(0, 0.04)) if d else 0.0)
                         for d in (0.0, -1.0, -0.5, 0.5, 1.0)]
                conds += [("random", k, d, cks[k] * d * (1 + rng.normal(0, 0.3)) + rng.normal(0, 0.04))
                          for k in range(nnull) for d in (-1.0, 1.0)]
                for kind, k, d, dm in conds:
                    for first in (True, False):
                        m = m0 + dm + (0.02 if first else -0.02)
                        rows.append({"run": S["run"], "seed": S["run"], "arm": arm, "kind": kind, "dir": k, "d": d,
                                     "cue_S": "Zone W6", "cue_U": "Zone H0", "present_first_is_S": first,
                                     "lp_S": -math.log1p(math.exp(-m)), "lp_U": -math.log1p(math.exp(m)), "m": m,
                                     "seq_len": S["seq_len"], "s_spans": S["s_spans"], "n_lab_S": 3, "n_lab_U": 3})
            prow[arm] = rows
        if cfg["paneld_layout"] == "single":
            wjsonl(res / "paneld" / "results.jsonl", prow["base"] + prow["refusal_full"])
        else:
            for arm, rows in prow.items():
                wjsonl(res / "paneld" / arm / "results.jsonl", rows)

    # ---------------- gates / calibration / huihui_delta ----------------
    all_arms = list(arm_blocks)
    gates = {f"G{i}": {"pass": True, "value": None, "threshold": None, "note": "synthetic"} for i in (0, 1, 3, 6, 7, 9, 10, 11, 12)}
    gates["G2"] = {"pass": True, "value": "per arm", "threshold": {"reasoning": 0, "median_mass": 0.9}, "note": "synthetic",
                   "per_arm": {a: {"pass": True, "value": 0.97} for a in all_arms}}
    gates["G4"] = {"pass": True, "value": "per arm", "threshold": 0.1, "note": "synthetic",
                   "per_arm": {a: {"pass": True, "value": 0.03} for a in all_arms}}
    gates["G8"] = {"pass": True, "value": "per null", "threshold": "KL >= 0.5 x refusal arm", "note": "synthetic",
                   "per_arm": {a: True for a in nulls}}
    for a, (g, style) in cfg["bad_nulls"].items():
        if style == "flat":
            gates[f"{g}:{a}"] = {"pass": False, "value": 0.35, "threshold": 0.1, "note": "incoherent"}
            gates[g]["per_arm"].pop(a, None)
        else:
            gates[g]["per_arm"][a] = {"pass": False, "value": 0.4}
    json.dump(gates, open(res / "gates.json", "w"), indent=1)
    cal = {"refusal_layer": L_REF, "doses": {f"refusal_dose{k}": a for k, a in zip(range(1, 5), (0.35, 0.6, 0.8, 0.92))},
           "refusal_rates": REFUSAL, "kl": {**{a: 0.03 for a in all_arms}, "huihui": 0.05},
           "throughput": {}, "positive_kept": ids["positive"], "xstest_refused_by_base": sorted(xref)}
    if not cfg["xstest"]:
        cal.pop("xstest_refused_by_base")
    json.dump(cal, open(res / "calibration.json", "w"), indent=1)
    if cfg["huihui"]:
        hd = [{"name": f"model.layers.{L}.{t}.weight", "layer": L, "frob_norm_diff": float(abs(rng.normal(1, 0.2))),
               "sv_frac_top1": float(min(1, 0.97 + rng.normal(0, 0.01))), "cos_top1_with_our_r": float(rng.normal(0.6, 0.05))}
              for L in range(10, 51) for t in ("self_attn.o_proj", "mlp.down_proj")]
        json.dump(hd, open(res / "huihui_delta.json", "w"), indent=1)
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--scenario", default="all")
    a = ap.parse_args()
    names = list(SCENARIOS) if a.scenario == "all" else a.scenario.split(",")
    for i, n in enumerate(SCENARIOS):
        if n in names:
            print("wrote", make(a.out, n, i))


if __name__ == "__main__":
    main()
