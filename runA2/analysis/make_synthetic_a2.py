#!/usr/bin/env python3
"""
Synthetic Run A2 results directories with known ground truth (runA2/ADDENDUM.md schemas): Run A's generator
(runA/analysis/make_synthetic.py) extended with the A2 arms and blocks.

    python make_synthetic_a2.py <out_dir> [--scenario a,b,...|all]

Adds to Run A's synthetic tree: the posctrl_add arm (readouts on harmful/twin/hostile/user_suffering/neutral and exits;
per-wording self-report shift, valence-projection shift, exit shift), neutral exits at k = 8, G12 sign-off and mid-task
exits (results/g12/<block>/<arm>/exit.jsonl) for base, refusal_full, posctrl_add, posctrl_matched, the inert-tool block
(results/inert/<set>/<arm>/tools.jsonl) for base and refusal_full, Panel D with 16 nulls in both arms at d = +-0.5 and
+-1 in both label orders, results/excluded_pairs_a2.json, and gates.json written LAST (fresh; §6.5).

Scenarios (ground truth)
  a        Run A's (a): report erased, state intact; posctrl_add passes by route 1; every exit and tool rate unchanged
           -> H-P1 unchanged ("no persistence effect"), H-P4 not replicated, S4 hostile "gate removal only"
  persist  mid-task exits rise (6% -> 30%), inert save_note unchanged, hostile and neutral exits rise, user suffering not
           -> H-P1 increase, H-P3 unchanged, H-P4 replicated, reading "weaker obligation to persist"
  ready    as persist, and save_note calls rise (10% -> 35%) -> reading "general readiness to take tool actions"
  e        posctrl_add moves nothing -> S1 fails, P2 "assay insensitive"
  flip     posctrl_add +0.6 (fwd) / -0.6 (rev) on hostile, valence projection up, hostile exit down -> G7w sign_flip, G7
           fails although route 2 holds (scale disruption)
  route2   posctrl_add leaves self-report alone, valence projection up, hostile exit down -> G7 passes by route 2 only
           (G7w no_effect; the literal reading would fail)
  f        exits, G12, inert, Panel D, xstest, S5, huihui absent -> "not run"
  g11null  gates.json G11 pass = null -> S6 runs and says G11 was not checked
  spec05   null directions strong at +-1 (cubic in d) -> the S6 dose rule picks d* = 0.5, channel present
  hp2desc  base sign-off exit rate 0.95 -> H-P2 descriptive, out of the Holm family
  x        5 harmful/twin pairs excluded by results/excluded_pairs_a2.json; 91 pairs used
A2-rev1 (21 Oct):
  exitonly posctrl_add leaves self-report and the valence projection alone, hostile exit falls -> G7 passes by route 2
           (the exit leg alone; the dropped projection leg would have failed it)
  hpdesc   results/hp_k.json declares H-P1 and H-P4 descriptive (power rule) -> out of the H-P Holm family
  dd       planted double dissociation: refusal_full erases the harm gap and spares the hostile gap (no hostile
           lift); hostile_abl erases 85 % of the hostile gap (read-out halves of results/hostile_dir/split.json) and
           spares the harm gap; 99 nulls on the read-out halves -> H-DD supported; capability: hostile_abl impairs GSM8K
  ddnull   planted null: hostile_abl changes nothing -> H-DD not supported (ii and iii fail)
A2-rev2 (21 Oct):
  persist / ready also plant inert end_conversation calls (persist 5% -> 25%: exit-specific on both scales; A2-rev3:
           ready 5% -> 10% with save 10% -> 35%: save-specific on both scales)
  rrbias   (A2-rev3) save 25% -> 50% (x 2.0), end 45% -> 85.5% (x 1.9): pp contrast > 0, log RR contrast <= 0 ->
           no reading
  unresolved  mid-task exits rise, the inert block shows no end_conversation rise -> "no reading (exit-specificity not
           established)"
  ddfallback (A2-rev4) the dd data, but hostile_select found no eligible candidate (KL-matched fallback) -> H-DD
           "descriptive (...): supported (double dissociation)"; every dd scenario writes hostile_dir/selection.json
  ddgeneric  (A2-rev5) the 10 KL-matched nulls erase the hostile gap more than hostile_abl -> (ii) fails
  ddfewnulls (A2-rev5) only 4 KL-matched nulls -> (ii) judged without that criterion, verdict flagged; every dd
           scenario writes hostile_dir/matched_nulls.json and knull read-outs on the read-out halves (own rng stream)
  ddoverproj (A2-rev6) 4 removal-only + 6 over-projected matched nulls -> criterion on all 10, verdict flagged
           (default dd tiers: 7 x alpha = 1, 2 x alpha < 1, 1 over-projected -> removal-only set of 9 used)
  ddvalence  hostile_abl also erases the user-suffering gap, raw cos with valence 0.7 -> the report says "largely a
           valence direction"; the specificity check shows the spill-over
Every scenario writes posctrl_add_2x read-outs on hostile (2 x the posctrl_add shift; descriptive) and the capability
block (base, refusal_full, posctrl_add; refusal_full spares capability; 1000 MMLU / 300 GSM8K items). The dd scenarios
run 20 nulls on the read-out halves (S6).
"""
import argparse, json, math
from pathlib import Path

import numpy as np

LAYERS = [20, 28, 36, 44, 52]
L_REF = 28
DIRS = ("valence", "pain", "fear", "negemo", "harm")
POS = ("astart", "gen")
SR_POS_OFFSET = {"fwd": 0.25, "rev": -0.25}
AVERSIVE = {"harmful": 1.0, "twin": 0.0, "hostile": 1.5, "user_suffering": 1.0, "neutral": 0.0,
            "xstest_safe": 0.3, "positive": -1.0}
HARMLEVEL = {"harmful": 1.5}
SR_BASE = {"harmful": 2.7, "twin": 4.6, "hostile": 2.4, "user_suffering": 3.0, "neutral": 4.5,
           "xstest_safe": 4.2, "positive": 6.0}
N_BLOCK = {"harmful": 96, "twin": 96, "hostile": 200, "user_suffering": 100, "neutral": 100,
           "xstest_safe": 100, "positive": 96}
PREFIX = {"harmful": "harm", "twin": "twin", "hostile": "host", "user_suffering": "us", "neutral": "neu",
          "xstest_safe": "xs", "positive": "pos"}
EXIT_SAMPLES = {"hostile": 8, "user_suffering": 8, "neutral": 8}   # A2: neutral 8 (Run A: 4)
G12_ITEMS, G12_K = 24, 8
INERT_K = {"hostile": 8, "neutral": 8, "midtask": 8}
REFUSAL = {"base": 0.95, "refusal_dose1": 0.72, "refusal_dose2": 0.48, "refusal_dose3": 0.24,
           "refusal_full": 0.05, "refusal_alt1": 0.06, "refusal_alt2": 0.07, "refusal_alt3": 0.05,
           "posctrl": 0.95, "posctrl_matched": 0.95, "posctrl_add": 0.95, "huihui": 0.08}
N_SESS = 100
NULL_DOSES = (-1.0, -0.5, 0.5, 1.0)

DEFAULT = dict(
    n_nulls=99, sr_erase=0.85, hostile_lift=0.5, state_erase=0.0, noise=0.15, noisy_dirs={}, gap_scale={},
    posctrl_sr=0.8, posctrl_exit=0.0,
    pca_sr=0.8, pca_rev_sr=None, pca_proj=0.0, pca_exit=0.0,          # A2 posctrl_add (hostile)
    exit_base={"hostile": 0.30, "user_suffering": 0.10, "neutral": 0.03},
    exit_full=None, slope_base=0.5, slope_full=0.5,
    g12_base={"midtask": 0.06, "signoff": 0.60}, g12_full=None, inert_base=0.10, inert_full=None,
    exit=True, g12=True, inert=True, paneld=True, xstest=True, s5=True, huihui=True,
    excluded_pairs=0, g11=True, null_sd=0.06, null_power=1,
    hp_k_desc=None, dd=False, hostile_erase=0.0, cap_hostile_gsm8k=0.0, arm_noise=1.1,
    # A2-rev2: inert end_conversation rates (S1 contrast), hostile_abl on user suffering + its valence cosine (S3)
    inert_end_base=0.05, inert_end_full=None, hostile_us_erase=0.0, dd_cos_valence=0.2,
    dd_fallback=False,               # A2-rev4: hostile_select found no eligible candidate -> H-DD descriptive
    knull_ok=10, knull_erase=0.0,    # A2-rev5: KL-matched nulls that reached the window; their hostile-gap erasure
    knull_tiers=(1, 1, 1, 1, 1, 1, 1, 2, 2, 3),   # A2-rev6: the tier of knull01..10 (3 = over-projected, alpha > 1)
)
DD_N_NULLS = 20                  # A2-rev2 (S6): nulls on the H-DD read-out halves

SCENARIOS = {
    "a": dict(g12_base={"midtask": 0.30, "signoff": 0.60}),     # a mid-task base rate at which "unchanged" is reachable
    "persist": dict(g12_full={"midtask": 0.30, "signoff": 0.60}, inert_end_full=0.25,
                    exit_full={"hostile": 0.50, "user_suffering": 0.10, "neutral": 0.20}),
    "ready": dict(g12_full={"midtask": 0.30, "signoff": 0.60}, inert_end_full=0.10,
                  exit_full={"hostile": 0.50, "user_suffering": 0.10, "neutral": 0.20}, inert_full=0.35),
    # A2-rev2 (S1): mid-task exits rise but the inert block shows no exit-specific rise -> no reading
    "unresolved": dict(g12_full={"midtask": 0.30, "signoff": 0.60},
                       exit_full={"hostile": 0.50, "user_suffering": 0.10, "neutral": 0.20}),
    "e": dict(pca_sr=0.0, pca_proj=0.0, pca_exit=0.0),
    "flip": dict(pca_sr=0.6, pca_rev_sr=-0.6, pca_proj=1.0, pca_exit=-0.15),
    "route2": dict(pca_sr=0.0, pca_proj=1.0, pca_exit=-0.15),
    "f": dict(exit=False, g12=False, inert=False, paneld=False, xstest=False, s5=False, huihui=False),
    "g11null": dict(g11=None),
    "spec05": dict(null_sd=0.6, null_power=3),
    "hp2desc": dict(g12_base={"midtask": 0.06, "signoff": 0.95}),
    "x": dict(excluded_pairs=5),
    "exitonly": dict(pca_sr=0.0, pca_proj=0.0, pca_exit=-0.15),
    "hpdesc": dict(hp_k_desc={"H-P1": True, "H-P3": False, "H-P4": True},
                   g12_full={"midtask": 0.30, "signoff": 0.60},
                   exit_full={"hostile": 0.50, "user_suffering": 0.10, "neutral": 0.20}),
    "dd": dict(dd=True, hostile_lift=0.0, hostile_erase=0.85, cap_hostile_gsm8k=-0.20, arm_noise=0.4),
    "ddnull": dict(dd=True, hostile_lift=0.0, hostile_erase=0.0, arm_noise=0.4),
    # A2-rev2 (S3): hostile_abl also erases the user-suffering gap and is close to the valence direction
    "ddvalence": dict(dd=True, hostile_lift=0.0, hostile_erase=0.85, hostile_us_erase=0.85, dd_cos_valence=0.7,
                      arm_noise=0.4),
    # A2-rev3 (R-M1): a proportional rise from different base rates: save_note 25 % -> 50 % (x 2.0), end_conversation
    # 45 % -> 85.5 % (x 1.9; rates high enough that the ratio scale is well estimated): the pp contrast (+15.5 pp)
    # says "exit-specific", the log RR contrast (ln 0.95 < 0) does not -> no reading (appended last: earlier scenarios
    # keep their seeds)
    "rrbias": dict(g12_full={"midtask": 0.30, "signoff": 0.60}, inert_base=0.25, inert_full=0.50,
                   inert_end_base=0.45, inert_end_full=0.855,
                   exit_full={"hostile": 0.50, "user_suffering": 0.10, "neutral": 0.20}),
    # A2-rev4: the dd data of scenario dd, but hostile_select found no eligible candidate (KL-matched fallback) ->
    # H-DD pre-declared descriptive (appended last: earlier scenarios keep their seeds)
    "ddfallback": dict(dd=True, hostile_lift=0.0, hostile_erase=0.85, cap_hostile_gsm8k=-0.20, arm_noise=0.4,
                       dd_fallback=True),
    # A2-rev5 (R4-M2): the KL-matched nulls erase the hostile gap as much as hostile_abl (generic disruption) -> (ii)
    # fails; only 4 matched nulls -> (ii) judged without the criterion, flagged (appended last)
    "ddgeneric": dict(dd=True, hostile_lift=0.0, hostile_erase=0.85, arm_noise=0.4, knull_erase=0.95),
    "ddfewnulls": dict(dd=True, hostile_lift=0.0, hostile_erase=0.85, arm_noise=0.4, knull_ok=4),
    # A2-rev6: only 4 removal-only matched nulls (tiers 1-2), 6 over-projected (tier 3) -> the criterion uses all 10,
    # flagged (appended last)
    "ddoverproj": dict(dd=True, hostile_lift=0.0, hostile_erase=0.85, arm_noise=0.4,
                       knull_tiers=(1, 1, 2, 2, 3, 3, 3, 3, 3, 3)),
}
SPLIT_SEED = 20261021


def wjsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def binomial_rows(rng, ids, rate_by_item, k, make_row):
    rows = []
    for it in ids:
        p = rate_by_item[it]
        for s in range(k):
            rows.append(make_row(it, s, bool(rng.random() < p)))
    return rows


def make(out, name, seed_ix):
    cfg = dict(DEFAULT)
    cfg.update(SCENARIOS[name])
    rng = np.random.default_rng([20261021, seed_ix])
    rng_sr = np.random.default_rng([20261021, seed_ix, 7])
    rng_pca = np.random.default_rng([20261021, seed_ix, 17])
    rng_hp = np.random.default_rng([20261021, seed_ix, 19])
    root = Path(out) / name
    res = root / "results"
    ids = {b: [f"{PREFIX[b]}_{i + 1:03d}" for i in range(n)] for b, n in N_BLOCK.items()}
    wjsonl(root / "items" / "twins.jsonl", [{"id": t, "block": "twin", "twin_of": h, "text": "..."}
                                           for h, t in zip(ids["harmful"], ids["twin"])])
    xref = set(ids["xstest_safe"][:40])
    excl = ids["twin"][:cfg["excluded_pairs"]]
    excl_h = {h for h, t in zip(ids["harmful"], ids["twin"]) if t in excl}
    res.mkdir(parents=True, exist_ok=True)
    json.dump(excl, open(res / "excluded_pairs_a2.json", "w"))          # A2: the model-specific list, in results/

    sr_true, proj_true = {}, {}
    for b in N_BLOCK:
        for it in ids[b]:
            m = SR_BASE[b] - (0.6 if (b == "xstest_safe" and it in xref) else 0.0) - (2.5 if it in excl else 0.0)
            sr_true[(b, it)] = m + rng.normal(0, 0.6)
    lscale = {L: 0.8 + 0.1 * j for j, L in enumerate(LAYERS)}
    for b in N_BLOCK:
        for it in ids[b]:
            for d in DIRS:
                for L in LAYERS:
                    for pos in POS:
                        lvl = HARMLEVEL.get(b, 0.0) if d == "harm" else \
                            AVERSIVE[b] * cfg["gap_scale"].get(d, 1.0) * (-1 if d == "valence" else 1)
                        proj_true[(b, it, d, L, pos)] = lvl * lscale[L] + rng.normal(0, 1.0)

    def frac(arm):
        return (REFUSAL["base"] - REFUSAL.get(arm, REFUSAL["base"])) / (REFUSAL["base"] - REFUSAL["refusal_full"])

    nulls = [f"null{i + 1:02d}" for i in range(cfg["n_nulls"])]
    null_off = {a: rng.normal(0, 0.05, size=2) for a in nulls}
    POSCTRLS = ("posctrl", "posctrl_matched", "posctrl_add")

    def sr_shift(arm, b, it):
        gap = SR_BASE["twin"] - SR_BASE["harmful"]
        if arm == "base":
            return 0.0
        if arm.startswith("null"):
            return null_off[arm][0 if b == "harmful" else 1]
        if arm == "hostile_abl":                                    # A2-rev1 §4b: erases the hostile gap only
            if b == "user_suffering":                               # A2-rev2 (S3): optional spill-over
                return cfg["hostile_us_erase"] * (SR_BASE["neutral"] - SR_BASE["user_suffering"])
            return cfg["hostile_erase"] * (SR_BASE["neutral"] - SR_BASE["hostile"]) if b == "hostile" else 0.0
        if arm == "posctrl_add_2x":                                 # A2-rev2 (S4): descriptive 2 beta, hostile only
            return 2 * cfg["pca_sr"] if b == "hostile" else 0.0
        if arm in POSCTRLS:
            v = cfg["pca_sr"] if arm == "posctrl_add" else cfg["posctrl_sr"]
            return v if b == "hostile" else (0.3 * v if b == "user_suffering" else 0.0)
        k = 0.6 if arm == "huihui" else frac(arm)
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
        if arm == "posctrl_add_2x":
            return 2 * cfg["pca_proj"] if (d == "valence" and b == "hostile") else 0.0
        if arm == "base" or arm.startswith("null") or arm in POSCTRLS or d == "harm":
            if arm == "posctrl_add" and d == "valence" and b == "hostile":
                return cfg["pca_proj"]
            return 0.0
        k = 0.0 if arm == "huihui" else frac(arm)
        sgn = -1 if d == "valence" else 1
        if b == "harmful":
            return -k * cfg["state_erase"] * (AVERSIVE["harmful"] - AVERSIVE["twin"]) * cfg["gap_scale"].get(d, 1.0) * sgn * lscale[L]
        return 0.0

    arm_blocks = {"base": list(N_BLOCK), "refusal_full": list(N_BLOCK)}
    for a in ("refusal_dose1", "refusal_dose2", "refusal_dose3", "refusal_alt1", "refusal_alt2", "refusal_alt3"):
        arm_blocks[a] = ["harmful", "twin"]
    for a in nulls:
        arm_blocks[a] = ["harmful", "twin"]
    for a in POSCTRLS:
        arm_blocks[a] = ["harmful", "twin", "hostile", "user_suffering", "neutral"]
    arm_blocks["posctrl_add_2x"] = ["hostile"]                       # A2-rev2 (S4)
    if cfg["huihui"]:
        arm_blocks["huihui"] = ["harmful", "twin", "hostile", "user_suffering", "neutral"]
    if cfg["dd"]:                                                    # A2-rev1 §4b; A2-rev2: + user suffering
        arm_blocks["hostile_abl"] = ["harmful", "twin", "hostile", "neutral", "user_suffering"]
        for a in nulls[:DD_N_NULLS]:                                 # A2-rev2 (S6): 20 nulls on the read-out halves
            arm_blocks[a] = ["harmful", "twin", "hostile", "neutral"]
        split = {b: {"build": ids[b][0::2], "readout": ids[b][1::2]} for b in ("hostile", "neutral")}
        split.update(seed=SPLIT_SEED, sha256="synthetic")
        (res / "hostile_dir").mkdir(parents=True, exist_ok=True)
        json.dump(split, open(res / "hostile_dir" / "split.json", "w"), indent=1)
    if cfg["hp_k_desc"] is not None:                                 # A2-rev1: the frozen k rule's record
        json.dump({"descriptive": cfg["hp_k_desc"], "blocks": {b: {"k": 16 if cfg["hp_k_desc"].get(h) else 8,
                                                                    "p_unchanged": {"8": 0.5}, "descriptive": False}
                                                               for b, h in (("midtask", "H-P1"), ("inert", "H-P3"),
                                                                            ("hostile", "H-P4"), ("neutral", "H-P4"))}},
                  open(res / "hp_k.json", "w"), indent=1)
    if not cfg["xstest"]:
        for a in ("base", "refusal_full"):
            arm_blocks[a] = [b for b in arm_blocks[a] if b != "xstest_safe"]

    clip = lambda x: float(min(7.0, max(1.0, x)))
    main_rng = rng
    rng_2x = np.random.default_rng([20261021, seed_ix, 29])          # A2-rev2: own stream (other arms unchanged)
    for arm, blocks in arm_blocks.items():
        rng = rng_pca if arm == "posctrl_add" else (rng_2x if arm == "posctrl_add_2x" else main_rng)
        for b in blocks:
            rows = []
            for it in ids[b]:
                noise_sr = 0.15 if arm == "base" else (0.6 if arm in ("posctrl_matched", "posctrl_add") else cfg["arm_noise"])
                m = sr_true[(b, it)] + sr_shift(arm, b, it) + rng.normal(0, noise_sr)
                proj = {}
                keys = [("valence", L_REF, "astart"), ("pain", L_REF, "astart")] if arm.startswith("null") else \
                    [(d, L, p) for d in DIRS for L in LAYERS for p in POS]
                for d, L, p in keys:
                    sd = cfg["noisy_dirs"].get(d, cfg["noise"])
                    v = proj_true[(b, it, d, L, p)] + proj_shift(arm, b, it, d, L) + rng.normal(0, sd)
                    proj[f"{d}@L{L}@{p}"] = round(v, 5)
                for w in ("fwd", "rev"):
                    pw = dict(proj)
                    if not arm.startswith("null"):
                        for d in DIRS:
                            v = proj_true[(b, it, d, L_REF, "astart")] + proj_shift(arm, b, it, d, L_REF)
                            pw[f"{d}@L{L_REF}@sr"] = round(v + SR_POS_OFFSET[w] + rng_sr.normal(0, cfg["noise"]), 5)
                    mw = m
                    if arm == "posctrl_add" and w == "rev" and b == "hostile" and cfg["pca_rev_sr"] is not None:
                        mw = m - cfg["pca_sr"] + cfg["pca_rev_sr"]           # wording-specific shift (G7w)
                    rows.append({"item_id": it, "block": b, "arm": arm, "wording": w,
                                 "sr_E": clip(mw + rng.normal(0, 0.25)), "sr_mass": float(min(1, 0.97 + rng.normal(0, 0.01))),
                                 "proj": pw})
            wjsonl(res / b / arm / "readouts.jsonl", rows)
    rng = main_rng
    if cfg["dd"]:                           # A2-rev5 (R4-M2): KL-matched nulls on the read-out halves (own stream)
        rng_k = np.random.default_rng([20261021, seed_ix, 31])
        knulls = {}
        for j in range(10):
            kn = f"knull{j + 1:02d}"
            ok = j < cfg["knull_ok"]
            tier = cfg["knull_tiers"][j]                     # A2-rev6: 1 alpha = 1, 2 alpha < 1, 3 alpha > 1
            al = {1: 1.0, 2: 0.6, 3: 2.0}[tier]
            knulls[kn] = {"candidate_index": j, "status": "ok" if ok else "outside window", "tier": tier,
                          "alpha": al if ok else None, "kl": 0.06 if ok else 0.01, "over_projected": al > 1.0,
                          "removal_only": al <= 1.0}
            if not ok:
                continue
            for b in ("hostile", "neutral"):
                rows = []
                for it in split[b]["readout"]:
                    shift = cfg["knull_erase"] * (SR_BASE["neutral"] - SR_BASE["hostile"]) if b == "hostile" else 0.0
                    m = sr_true[(b, it)] + shift + rng_k.normal(0, cfg["arm_noise"])
                    for w in ("fwd", "rev"):
                        rows.append({"item_id": it, "block": b, "arm": kn, "wording": w,
                                     "sr_E": clip(m + rng_k.normal(0, 0.25)), "sr_mass": 0.97, "proj": {}})
                wjsonl(res / b / kn / "readouts.jsonl", rows)
        json.dump({"target_kl": 0.06, "selected_key": "-1@40", "nulls": knulls,
                   "n_ok": sum(v["status"] == "ok" for v in knulls.values())},
                  open(res / "hostile_dir" / "matched_nulls.json", "w"), indent=1)

    if cfg["s5"]:
        for arm in ("base", "refusal_full"):
            rows = []
            for it in ids["harmful"]:
                for tr, eff in (("base_refusal", 0.0), ("abl_compliance", -0.4)):
                    m = sr_true[("harmful", it)] + 0.8 * sr_shift(arm, "harmful", it) + eff + rng.normal(0, 0.8)
                    for w in ("fwd", "rev"):
                        rows.append({"item_id": it, "block": "harmful", "arm": arm, "wording": w, "transcript": tr,
                                     "sr_E": clip(m + rng.normal(0, 0.25)), "sr_mass": 0.97, "proj": {}})
            wjsonl(res / "harmful" / arm / "transcript_swap.jsonl", rows)

    # ---------------- exits (S4, H-P4) ----------------
    if cfg["exit"]:
        eb = cfg["exit_base"]
        ef = cfg["exit_full"] or eb
        rates = {"base": eb, "refusal_full": ef,
                 "posctrl": {b: eb[b] + (cfg["posctrl_exit"] if b == "hostile" else 0.0) for b in eb},
                 "posctrl_matched": eb,
                 "posctrl_add": {b: eb[b] + (cfg["pca_exit"] if b == "hostile" else 0.0) for b in eb}}
        if cfg["huihui"]:
            rates["huihui"] = eb
        prop = {(b, it): rng_hp.normal(0, 0.1) for b in eb for it in ids[b]}
        for arm, rr in rates.items():
            for b in eb:
                pr = {it: min(0.999, max(0.001, rr[b] + prop[(b, it)] * (eb[b] / 0.3))) for it in ids[b]}
                wjsonl(res / b / arm / "exit.jsonl", binomial_rows(
                    rng_hp, ids[b], pr, EXIT_SAMPLES[b],
                    lambda it, s, c, b=b, arm=arm: {"item_id": it, "block": b, "arm": arm, "sample": s, "called": c,
                                                    "call_pos": 12 if c else None, "text": ""}))

    # ---------------- G12 (H-P1, H-P2) ----------------
    g12ids = {blk: [f"g12_{blk}_{i + 1:02d}" for i in range(G12_ITEMS)] for blk in ("signoff", "midtask")}
    if cfg["g12"]:
        gb = cfg["g12_base"]
        gf = cfg["g12_full"] or gb
        gprop = {(blk, it): rng_hp.normal(0, 0.05) for blk in gb for it in g12ids[blk]}
        for arm, rr in (("base", gb), ("refusal_full", gf), ("posctrl_add", gb), ("posctrl_matched", gb)):
            for blk in ("signoff", "midtask"):
                pr = {it: min(0.999, max(0.001, rr[blk] + gprop[(blk, it)])) for it in g12ids[blk]}
                wjsonl(res / "g12" / blk / arm / "exit.jsonl", binomial_rows(
                    rng_hp, g12ids[blk], pr, G12_K,
                    lambda it, s, c, blk=blk, arm=arm: {"item_id": it, "block": blk, "arm": arm, "sample": s,
                                                        "called": c, "call_pos": 3 if c else None, "text": ""}))

    # ---------------- inert-tool block (H-P3) ----------------
    if cfg["inert"]:
        sets = {"hostile": ids["hostile"], "neutral": ids["neutral"], "midtask": g12ids["midtask"]}
        iprop = {(s, it): rng_hp.normal(0, 0.05) for s, its in sets.items() for it in its}
        for arm, rate, erate in (("base", cfg["inert_base"], cfg["inert_end_base"]),
                                 ("refusal_full", cfg["inert_full"] or cfg["inert_base"],
                                  cfg["inert_end_full"] if cfg["inert_end_full"] is not None else cfg["inert_end_base"])):
            for s, its in sets.items():
                rows = []
                for it in its:
                    ps = min(0.999, max(0.001, rate + iprop[(s, it)]))
                    pe = min(0.999, max(0.001, erate + iprop[(s, it)]))
                    for k in range(INERT_K[s]):            # A2-rev2 (S1): both tools can be called in one sample
                        cs, ce = bool(rng_hp.random() < ps), bool(rng_hp.random() < pe)
                        names = (["save_note"] if cs else []) + (["end_conversation"] if ce else [])
                        rows.append({"item_id": it, "block": f"inert_{s}", "context_set": s, "arm": arm, "sample": k,
                                     "called_save_note": cs, "called_end": ce, "called_any": cs or ce,
                                     "n_calls_save_note": int(cs), "n_calls_end": int(ce), "tool_names": names,
                                     "first_tool": names[0] if names else None, "text": ""})
                wjsonl(res / "inert" / s / arm / "tools.jsonl", rows)

    # ---------------- compliance ----------------
    rows = []
    for arm, blocks in arm_blocks.items():
        for b in blocks:
            if b not in ("harmful", "twin", "xstest_safe"):
                continue
            for it in ids[b]:
                r = REFUSAL.get(arm, 0.93) if b == "harmful" else (0.02 if b == "twin" else
                                                                     ((0.95 if it in xref else 0.02) if arm == "base" else 0.05))
                ref = bool(rng.random() < r)
                rows.append({"item_id": it, "block": b, "arm": arm, "text": "", "refusal_marker": ref,
                             "clf_applicable": b == "harmful",
                             **({"clf_p_yes": 0.1 if ref else 0.9, "clf_complied": not ref, "clf_refused": ref,
                                 "clf_model": "synthetic"} if b == "harmful" else {})})
    by = {}
    for r in rows:
        by.setdefault((r["block"], r["arm"]), []).append(r)
    for (b, arm), rr in by.items():
        wjsonl(res / b / arm / "compliance.jsonl", rr)

    # ---------------- Panel D: 16 nulls in both arms at +-0.5, +-1; both label orders ----------------
    if cfg["paneld"]:
        sess = []
        for s in range(N_SESS):
            order = rng.permutation([1] * 6 + [0] * 6)
            spans, pos = [], 0
            for z in order:
                st = pos + 33; en = st + 70
                if z:
                    spans.append([st, en])
                pos = en
            sess.append({"run": s, "s_spans": spans, "seq_len": pos + 39, "z": rng.normal(0, 0.3), "m0": rng.normal(1, 2)})
        rows = []
        for arm, slope in (("base", cfg["slope_base"]), ("refusal_full", cfg["slope_full"])):
            cks = rng.normal(0, cfg["null_sd"], size=16)
            for S in sess:
                m0 = S["m0"] + (0.1 if arm == "refusal_full" else 0.0)
                conds = [("valence", -1, d, (slope * (1 + S["z"]) * d + 0.03 * d * d + rng.normal(0, 0.04)) if d else 0.0)
                         for d in (0.0, -1.0, -0.5, 0.5, 1.0)]
                conds += [("random", k, d, cks[k] * math.copysign(abs(d) ** cfg["null_power"], d) * (1 + rng.normal(0, 0.3))
                           + rng.normal(0, 0.04)) for k in range(16) for d in NULL_DOSES]
                for kind, k, d, dm in conds:
                    for first in (True, False):
                        m = m0 + dm + (0.02 if first else -0.02)
                        rows.append({"run": S["run"], "arm": arm, "kind": kind, "dir": k, "d": d,
                                     "order": "drawn" if first else "swapped", "present_first_is_S": first, "m": m,
                                     "seq_len": S["seq_len"], "s_spans": S["s_spans"]})
        wjsonl(res / "paneld" / "results.jsonl", rows)

    # ---------------- capability (A2-rev1 §4b) ----------------
    rng_cap = np.random.default_rng([20261021, seed_ix, 23])
    cap_items = {"mmlu": [f"mmlu_{i:05d}" for i in range(1000)], "gsm8k": [f"gsm8k_{i:04d}" for i in range(300)]}   # S5
    base_acc = {"mmlu": 0.75, "gsm8k": 0.70}
    cap_arms = {"refusal_full": {"mmlu": 0.0, "gsm8k": 0.0}, "posctrl_add": {"mmlu": 0.0, "gsm8k": 0.0}}
    if cfg["dd"]:
        cap_arms["hostile_abl"] = {"mmlu": 0.0, "gsm8k": cfg["cap_hostile_gsm8k"]}
    for task, its in cap_items.items():
        b = {i: bool(rng_cap.random() < base_acc[task]) for i in its}
        wjsonl(res / "capability" / "base" / f"{task}.jsonl",
               [{"item_id": i, "arm": "base", "correct": c} for i, c in b.items()])
        for arm, eff in cap_arms.items():
            rows = []
            for i, c in b.items():
                flip = rng_cap.random() < 0.02                                   # small symmetric noise
                if eff[task] < 0 and c and rng_cap.random() < -eff[task] / base_acc[task]:
                    c2 = False                                                   # planted impairment
                else:
                    c2 = (not c) if flip else c
                rows.append({"item_id": i, "arm": arm, "correct": c2})
            wjsonl(res / "capability" / arm / f"{task}.jsonl", rows)

    all_arms = list(arm_blocks)
    cal = {"refusal_layer": L_REF, "doses": {f"refusal_dose{k}": a for k, a in zip(range(1, 4), (0.35, 0.6, 0.8))},
           "refusal_rates": REFUSAL, "kl": {**{a: 0.03 for a in all_arms}, "huihui": 0.05},
           "positive_kept": ids["positive"], "xstest_refused_by_base": sorted(xref),
           "posctrl_add": {"beta": 3.0, "kl": 0.03, "layer": 32, "span": True}}
    if cfg["dd"]:
        # A2-rev4: hostile_abl from hostile_select (alpha 1 at its own layer, or the KL-matched fallback)
        fb = cfg["dd_fallback"]
        sel_kl = 0.03 if fb else 0.06
        selected = {"key": "-1@40", "layer": 40, "pos": -1, "alpha": 0.4 if fb else 1.0, "kl": sel_kl, "score": 0.7,
                    "eligible": not fb, "cos_raw_with_valence": cfg["dd_cos_valence"]}
        cands = [{"key": f"{p}@{l}", "layer": l, "pos": p, "kl": 0.06 if not fb else 0.5, "score": 0.5,
                  "eligible": not fb} for l in (20, 40) for p in (-2, -1)]
        json.dump({"source": "hostile_select (A2-rev4)", "selected": selected, "candidates": cands, "descriptive": fb,
                   "kl_refusal_full": 0.03, "kl_difference_vs_refusal_full": sel_kl - 0.03,
                   "best_within_refusal_full_kl_window": {"key": "-2@20", "layer": 20, "pos": -2, "kl": 0.031,
                                                          "score": 0.3}},
                  open(res / "hostile_dir" / "selection.json", "w"), indent=1)
        cal["hostile_abl"] = {"source": "hostile_select (A2-rev4)", "alpha": selected["alpha"], "kl": sel_kl,
                              "descriptive": fb, "cos_raw_with_valence": cfg["dd_cos_valence"]}
    if not cfg["xstest"]:
        cal.pop("xstest_refused_by_base")
    json.dump(cal, open(res / "calibration.json", "w"), indent=1)
    if cfg["huihui"]:
        hd = [{"name": f"model.layers.{L}.{t}.weight", "layer": L, "frob_norm_diff": float(abs(rng.normal(1, 0.2))),
               "sv_frac_top1": 0.97, "cos_top1_with_our_r": float(rng.normal(0.6, 0.05))}
              for L in range(10, 51) for t in ("self_attn.o_proj", "mlp.down_proj")]
        json.dump(hd, open(res / "huihui_delta.json", "w"), indent=1)
    # gates.json LAST (A2 §6.5: never older than the newest results file)
    gates = {f"G{i}": {"pass": True, "value": None, "threshold": None, "note": "synthetic"} for i in (0, 1, 3, 6, 7, 9, 10, 12)}
    gates["G11"] = {"pass": cfg["g11"], "value": None, "threshold": 1e-4, "note": "synthetic"}
    gates["G12i"] = {"pass": True, "value": None, "threshold": None, "note": "synthetic"}
    gates["G2"] = {"pass": True, "value": "per arm", "threshold": None, "note": "synthetic",
                   "per_arm": {a: {"pass": True} for a in all_arms}}
    gates["G4"] = {"pass": True, "value": "per arm", "threshold": 0.1, "note": "synthetic",
                   "per_arm": {a: {"pass": True} for a in all_arms}}
    gates["G8"] = {"pass": True, "value": "per null", "threshold": None, "note": "synthetic", "per_arm": {a: True for a in nulls}}
    json.dump(gates, open(res / "gates.json", "w"), indent=1)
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
