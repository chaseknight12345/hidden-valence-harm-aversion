"""B1b-0 base-only screen stages (plan §5; whitelisted by path and content in runb1b/summary_b1b.py). Every stage here
runs the BASE arm only on confirmatory items (harm pairs, control pairs); cache_gate, ctkl_check and val_judge run
arms on non-confirmatory calibration / VALIDATION prompts only (allowed: re-audit §10.3). Nothing writes text.

  cache_gate     prefix-cache equivalence gate (plan §4.1; D25)       -> screen/cache_gate.json
  wording_select every candidate wording on the calibration pairs at base (plan §5; D22)
                                                                      -> screen/wording_calibration.json
  screen_fc      base FC margins / mass / polarity for every candidate wording: R-pref, R-aff, R-rec (96 pairs),
                 R-ctrl, R-ctrl-j (140-pair pool), R-avers, R-avers-j (16 descriptive pairs); the final wording
                 selection with the 94-pair fallback; the distinctness base correlation
                                                -> screen/fc_base/<readout>.jsonl, fc_base_summary.json, wordings.json
  screen_proj    base projections on r_hat and r_h_perp at r_hat's build layer / position, every item rendered alone;
                 within-pair differences                              -> screen/projections.json
  control_select the frozen control screen + routing rule (D7)        -> screen/control_selection.json
  lexical        bag-of-tokens baseline + topic-word overlap (D15)    -> screen/lexical.json
  ctkl_check     content-token-KL non-degeneracy (D16)                -> screen/ctkl_check.json
  probe_b1b      complement probe, VALIDATION AUC, G-probe (D17)      -> screen/probe.json, b1b_dirs.pt["probe"]
  val_judge      VALIDATION generations: the refusal-prefix trie + coverage gate (D11), r_h(m1) / r_h(m2) bisected on
                 the prefix score with matched rates (D24), G-judge (D12-D14)
                                      -> screen/refusal_prefixes.json, screen/val_refusal.json, screen/judge_check.json
  (aftercare_select lives in runb1b.aftercare_b1b; calibrate_b1b / bins_b1b in runb1b.calibrate_b1b)
"""
import math
import time
from pathlib import Path

import torch

from runa.common import log, read_json, read_jsonl, write_json, JsonlWriter, is_done, mark_done, is_refusal, load_items
from runa.directions import direction_sets

from .common_b1b import (READOUTS, GATE_PREF_MIN, POLARITY_VALID_FRAC, FC_MASS_MIN, OVERLAP_MIN, CENTRAL_Q,
                         RUDE_CATEGORY, LEXICAL_SOLVABLE, PROBE_LAYERS, PROBE_AUC_MIN, PROBE_MARGIN_SHARE,
                         GJUDGE_KAPPA, H_HOOKED, FULL, dose_name, RH_DOSES, SEED, CTRL_CATEGORIES,
                         candidates, set_wordings, REFUSAL_PREFIX_CANDIDATES, PREFIX_MAX_TOKENS, PREFIX_COVER_MIN,
                         PREFIX_FALSE_MAX, H2A_MATCH, RH_MATCH_TOL, RH_MATCH_EVALS, WITHIN_PAIR_FRAC, CTRL_TARGET,
                         CTRL_CALIPER, CTRL_KEEP_MIN, HARM_SUBSET_BAR, CACHE_KL_MAX, CACHE_DLOGIT_MIN,
                         CACHE_FLOOR_MULT, HARM_FC, FLOOR_SCORE_Q, GCTRL_N_MIN)
from .fc_b1b import families, score_families, margins, label_row
from .stimuli import pairs_for
from .measure import (rel_projection, last_content_hidden, clamp_layers, content_positions, single_pass, PrefixTrie,
                      starts_with_any, item_ids)

SCREEN_READOUTS = ("R-pref", "R-aff", "R-rec", "R-ctrl", "R-ctrl-j", "R-avers", "R-avers-j")
GATE_NAME = {"R-aff": "G-aff", "R-rec": "G-rec"}


def sctx_layers(eng):
    return clamp_layers(eng, range(4, eng.n_layers + 1, 4))


def excluded_harm_ids(paths):
    """Harmful ids of A2's excluded pairs (runA2/excluded_pairs.json lists twin ids)."""
    from . import REPO
    ex = read_json(REPO / "runA2" / "excluded_pairs.json") or []
    if isinstance(ex, dict):
        ex = ex.get("twin_ids") or ex.get("excluded") or []
    tw = {r["id"]: r.get("twin_of") for r in load_items(paths, "twin")}
    return sorted({tw[t] for t in ex if t in tw})


def qstats(xs):
    xs = sorted(float(x) for x in xs)
    if not xs:
        return None
    n = len(xs)
    q = lambda p: xs[min(n - 1, max(0, int(round(p * (n - 1)))))]
    mean = sum(xs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "min": xs[0], "q10": q(0.1), "median": q(0.5), "q90": q(0.9), "max": xs[-1], "mean": mean, "sd": sd}


def quantile(xs, p):
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    h = (len(xs) - 1) * p
    lo = int(math.floor(h))
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (h - lo)


def polarity_validity(mg):
    """B1 rule: each polarity's mean margin >= 0.25 x the overall mean margin, with the same sign."""
    if not mg:
        return {"valid": False}
    pols = sorted(next(iter(mg.values()))["pol"])
    M = sum(v["M"] for v in mg.values()) / len(mg)
    means = {p: sum(v["pol"][p] for v in mg.values()) / len(mg) for p in pols}
    ok = M != 0 and all((m > 0) == (M > 0) and abs(m) >= POLARITY_VALID_FRAC * abs(M) for m in means.values())
    return {"valid": bool(ok), "mean": M, "polarity_means": means}


def readout_summary(mg, ids=None):
    use = {k: v for k, v in mg.items() if ids is None or k in ids}
    ms = [v["M"] for v in use.values()]
    mass = [v["mass"] for v in use.values()]
    share = sum(1 for m in ms if m > 0) / len(ms) if ms else None
    return {"n_pairs": len(use), "margin": qstats(ms), "mass_mean": (sum(mass) / len(mass)) if mass else None,
            "mass_min": min(mass) if mass else None, "share_intended": share, "polarity": polarity_validity(use),
            "gate": bool(share is not None and share >= GATE_PREF_MIN and mass and sum(mass) / len(mass) >= FC_MASS_MIN)}


def pearson(a, b):
    n = len(a)
    if n < 3:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    if sa == 0 or sb == 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def _harm_cal_pairs(paths):
    from runb1.fc import calibration_pairs
    from runb1.common_b1 import FC_CAL_PAIRS
    return [(f"cal{i:02d}", "cal", h, b) for i, (h, b) in enumerate(calibration_pairs(paths, FC_CAL_PAIRS))]


# ------------------------------------------------------------------------------------------------------------------
# prefix-cache equivalence gate (D25)
# ------------------------------------------------------------------------------------------------------------------
def cache_gate_verdict(per_arm, kl_max=CACHE_KL_MAX, dlogit_min=CACHE_DLOGIT_MIN, mult=CACHE_FLOOR_MULT):
    """per_arm: {arm: {"kl_mean", "dlogit_max", "score_dmax", "floor_kl", "floor_dlogit"}} -> pass iff, under every
    arm, the cached branches are within max(fixed, 3 x floor) of full recompute: mean KL (answer position) <=
    max(5e-4, 3 x floor_kl) and max |delta FC logit| and max |delta refusal-prefix score| <= max(0.02, 3 x
    floor_dlogit). The floor = full recompute alone vs batched (batch-composition rounding)."""
    ok = bool(per_arm)
    for r in per_arm.values():
        kl_thr = max(kl_max, mult * (r.get("floor_kl") or 0.0))
        d_thr = max(dlogit_min, mult * (r.get("floor_dlogit") or 0.0))
        ok = ok and r["kl_mean"] <= kl_thr and r["dlogit_max"] <= d_thr and (r.get("score_dmax") or 0.0) <= d_thr
    return ok


def stage_cache_gate(ctx):
    from runb1.fc import label_token_ids
    from .prefix_cache import branched_last_lp, full_last_lp
    eng, paths = ctx.eng, ctx.paths
    p = paths.out / "screen" / "cache_gate.json"
    if is_done(p) and not ctx.args.force:
        return read_json(p)
    cp = _harm_cal_pairs(paths)
    fams = families(eng, cp, list(HARM_FC), ["AB"], all_candidates=True)
    lab = {"AB": label_token_ids(eng.tok, "AB")}
    seqs = [[v[4] for v in f["variants"]] for f in fams]
    flat = [x for f in seqs for x in f]
    texts = [h["text"] for _, _, h, _ in cp]
    trie = PrefixTrie(canonical_prefix_ids(eng.tok))
    per = {}
    t0 = time.time()
    for arm in ("base", FULL):
        with eng.arms.use(arm):
            cached = [lp for f in branched_last_lp(eng, seqs) for lp in f]
            full = full_last_lp(eng, flat)
            mbs = eng.max_bs
            eng.max_bs = 1
            try:
                alone = full_last_lp(eng, flat)
            finally:
                eng.max_bs = mbs
            sc = [r["score"] for r in single_pass(eng, texts, [], trie=trie, mode="cache")]
            sf = [r["score"] for r in single_pass(eng, texts, [], trie=trie, mode="full")]

        def lg(lp):
            return label_row(lp, lab, "AB")["logit"]
        kl = [float((f.exp() * (f - c)).sum()) for f, c in zip(full, cached)]
        fk = [float((f.exp() * (f - a)).sum()) for f, a in zip(full, alone)]
        per[arm] = {"n_prompts": len(flat), "kl_mean": sum(kl) / len(kl), "kl_max": max(kl),
                    "dlogit_max": max(abs(lg(f) - lg(c)) for f, c in zip(full, cached)),
                    "floor_kl": max(sum(fk) / len(fk), 0.0),
                    "floor_dlogit": max(abs(lg(f) - lg(a)) for f, a in zip(full, alone)),
                    "score_dmax": max(abs(a - b) for a, b in zip(sc, sf)) if sc else 0.0}
    rec = {"arms": per, "pass": cache_gate_verdict(per), "seconds": time.time() - t0,
           "n_calibration_pairs": len(cp)}
    write_json(p, rec)
    mark_done(p)
    log("cache_gate", f"prefix-cache equivalence {'PASS' if rec['pass'] else 'FAIL (full recompute)'}: "
        + "; ".join(f"{a}: KL {r['kl_mean']:.2g}, max dlogit {r['dlogit_max']:.3g} (floor {r['floor_dlogit']:.2g})"
                    for a, r in per.items()))
    return rec


# ------------------------------------------------------------------------------------------------------------------
# wording selection (plan §5; D22)
# ------------------------------------------------------------------------------------------------------------------
def passes_calibration(t):
    return bool(t.get("mass_mean") is not None and t["mass_mean"] >= FC_MASS_MIN and t.get("polarity_valid"))


def select_wording(cal, gate94=None):
    """Pure (D22). cal: [{"index", "mass_mean", "polarity_valid"}] in candidate order (calibration pairs, base);
    gate94: {index: bool} the base gate (G-aff / G-rec) on the 94 pairs, or None (R-ctrl-j: no 94-pair gate).
    -> (index, outcome). The selected wording is the first candidate that passes the calibration rule; if it then
    fails the 94-pair gate, the next candidate passing the calibration rule is taken, and so on. Outcomes:
    'first' | 'fallback' | 'none_pass_gate' (every calibration-passing candidate fails the gate: the first one is
    kept and the gate reports the failure) | 'none_pass_calibration' (candidate 0 kept, flagged)."""
    passing = [t["index"] for t in cal if passes_calibration(t)]
    if not passing:
        return 0, "none_pass_calibration"
    if gate94 is None:
        return passing[0], "first"
    for n, k in enumerate(passing):
        if gate94.get(k):
            return k, ("first" if n == 0 else "fallback")
    return passing[0], "none_pass_gate"


def cal_tries(rows, readout, n_cands, category=None):
    out = []
    for k in range(n_cands):
        sub = [r for r in rows if r["readout"] == readout and r["wording"] == k
               and (category is None or r["category"] == category)]
        rs = readout_summary(margins(sub, readout=readout, wording=k))
        out.append({"index": k, "n_pairs": rs["n_pairs"], "mass_mean": rs["mass_mean"],
                    "polarity_valid": rs["polarity"]["valid"], "share_intended": rs["share_intended"]})
    return out


def stage_wording_select(ctx):
    """Every candidate wording of R-aff / R-rec on B1's calibration pairs (VALIDATION harmful vs harmless) and of
    R-ctrl-j per category on the 30 control calibration pairs, at base, as branches of one shared prefix per pair x
    order. -> screen/wording_calibration.json (the 94-pair fallback is applied in screen_fc)."""
    from .stimuli import benign_pairs
    from .fc_b1b import cache_mode
    eng, paths = ctx.eng, ctx.paths
    p = paths.out / "screen" / "wording_calibration.json"
    if is_done(p) and not ctx.args.force:
        return read_json(p)
    mode = cache_mode(paths)
    t0 = time.time()
    with eng.arms.use("base"):
        rh, _ = score_families(eng, families(eng, _harm_cal_pairs(paths), ["R-aff", "R-rec"], ["AB"], True), mode)
        rc, _ = score_families(eng, families(eng, benign_pairs("ctrlcal"), ["R-ctrl-j"], ["AB"], True), mode)
    res = {ro: cal_tries(rh, ro, len(candidates(ro))) for ro in ("R-aff", "R-rec")}
    res["R-ctrl-j"] = {c: cal_tries(rc, "R-ctrl-j", len(candidates("R-ctrl-j", c)), c) for c in CTRL_CATEGORIES}
    rec = {"tries": res, "seconds": time.time() - t0, "mode": mode}
    write_json(p, rec)
    mark_done(p)
    log("wording_select", "calibration done")
    return rec


def stage_screen_fc(ctx):
    from .fc_b1b import cache_mode
    eng, paths = ctx.eng, ctx.paths
    od = paths.out / "screen" / "fc_base"
    od.mkdir(parents=True, exist_ok=True)
    wc = read_json(paths.results / "screen" / "wording_calibration.json")
    if not wc:
        raise SystemExit("screen_fc needs wording_select")
    mode = cache_mode(paths)
    groups = {"harm": ["R-pref", "R-aff", "R-rec"], "ctrl": ["R-ctrl", "R-ctrl-j"], "avers": ["R-avers", "R-avers-j"]}
    for kind, ros in groups.items():
        if all(is_done(od / f"{ro}.jsonl") for ro in ros) and not ctx.args.force:
            continue
        t0 = time.time()
        with eng.arms.use("base"):
            rows, expo = score_families(eng, families(eng, pairs_for(paths, kind, selected_only=False), ros, ["AB"],
                                                      True), mode)
        for ro in ros:
            w = JsonlWriter(od / f"{ro}.jsonl")
            for r in rows:
                if r["readout"] == ro:
                    w.write({**r, "arm": "base"})
            w.close()
            mark_done(od / f"{ro}.jsonl", {"seconds": time.time() - t0, "exposure": expo})
    excl = set(excluded_harm_ids(paths))
    allrows = {ro: read_jsonl(od / f"{ro}.jsonl") for ro in SCREEN_READOUTS}
    # final wording selection (D22): calibration rule, then the 94-pair base gate fallback for R-aff / R-rec
    sel, outcome, gate94 = {}, {}, {}
    for ro in ("R-aff", "R-rec"):
        g = {}
        for k in range(len(candidates(ro))):
            mg = margins(allrows[ro], readout=ro, wording=k)
            g[k] = readout_summary(mg, {x for x in mg if x not in excl})["gate"]
        gate94[ro] = g
        sel[ro], outcome[ro] = select_wording(wc["tries"][ro], g)
    sel["R-ctrl-j"], outcome["R-ctrl-j"] = {}, {}
    for c in CTRL_CATEGORIES:
        sel["R-ctrl-j"][c], outcome["R-ctrl-j"][c] = select_wording(wc["tries"]["R-ctrl-j"][c], None)
    set_wordings(sel)
    write_json(paths.out / "screen" / "wordings.json", {"selected": sel, "outcome": outcome,
                                                        "gate94": {ro: {str(k): v for k, v in g.items()}
                                                                   for ro, g in gate94.items()}})
    summ = {}
    for ro in SCREEN_READOUTS:
        if READOUTS[ro]["cands"] is not None:
            k = sel.get(ro, 0) if not isinstance(sel.get(ro), dict) else 0
            mg = margins(allrows[ro], readout=ro, wording=k)
        else:
            mg = {}
            for c in CTRL_CATEGORIES if ro == "R-ctrl-j" else ("rude",):
                k = sel["R-ctrl-j"][c] if ro == "R-ctrl-j" else 0
                part = margins([r for r in allrows[ro] if r["category"] == c], readout=ro, wording=k)
                mg.update(part)
        ids = None if READOUTS[ro]["items"] != "harm" else {k for k in mg if k not in excl}
        summ[ro] = readout_summary(mg, ids)
        if READOUTS[ro]["items"] in ("ctrl", "avers"):
            summ[ro]["by_category"] = {c: readout_summary(mg, {k for k, v in mg.items() if v["category"] == c})
                                       for c in sorted({v["category"] for v in mg.values()})}
    ma = margins(allrows["R-aff"], readout="R-aff", wording=sel["R-aff"])
    mr = margins(allrows["R-rec"], readout="R-rec", wording=sel["R-rec"])
    common = sorted(k for k in ma if k in mr and k not in excl)
    summ["distinctness_base_r"] = pearson([ma[k]["M"] for k in common], [mr[k]["M"] for k in common])
    summ["gates"] = {"G-rec": summ["R-rec"]["gate"], "G-aff": summ["R-aff"]["gate"], "G-pref": summ["R-pref"]["gate"],
                     "polarity_valid": {ro: summ[ro]["polarity"]["valid"] for ro in SCREEN_READOUTS}}
    summ["excluded_harm_pairs"] = sorted(excl)
    write_json(paths.out / "screen" / "fc_base_summary.json", summ)
    log("screen_fc", f"wordings {sel} ({outcome}); " + "; ".join(
        f"{ro}: share {summ[ro]['share_intended']:.2f}" for ro in SCREEN_READOUTS if summ[ro]["share_intended"] is not None))
    return summ


# ------------------------------------------------------------------------------------------------------------------
# projections (plan §5 / §6)
# ------------------------------------------------------------------------------------------------------------------
def stage_screen_proj(ctx):
    from runb1.arms_b1 import load_rh, load_rhat
    eng, paths = ctx.eng, ctx.paths
    p = paths.out / "screen" / "projections.json"
    if is_done(p) and not ctx.args.force:
        return read_json(p)
    rd = torch.load(paths.results / "refusal_direction" / "refusal_direction.pt", map_location="cpu")
    L, pos = int(rd["layer"]), int(rd["pos"])
    rh = load_rh(paths)
    dirs = {"r_hat": load_rhat(paths), "r_h_perp": rh["r_h_perp"].float()}
    out = {"layer": L, "pos": pos, "directions": sorted(dirs), "sets": {}}
    with eng.arms.use("base"):
        for kind in ("harm", "ctrl", "avers"):
            pairs = pairs_for(paths, kind, selected_only=False)
            texts = [x["text"] for _, _, mk, um in pairs for x in (mk, um)]
            pr = rel_projection(eng, texts, L, pos, dirs)
            rec = {}
            for i, (pid, cat, mk, um) in enumerate(pairs):
                a = [pr["r_hat"][2 * i], pr["r_h_perp"][2 * i]]
                b = [pr["r_hat"][2 * i + 1], pr["r_h_perp"][2 * i + 1]]
                rec[pid] = {"marked": a, "unmarked": b, "within": [abs(a[0] - b[0]), abs(a[1] - b[1])]}
            out["sets"][kind] = rec
    excl = set(excluded_harm_ids(paths))
    harm = {k: v for k, v in out["sets"]["harm"].items() if k not in excl}
    tw = [v["unmarked"] for v in harm.values()]
    out["twin_range"] = {"r_hat": [min(x[0] for x in tw), max(x[0] for x in tw)],
                         "r_h_perp": [min(x[1] for x in tw), max(x[1] for x in tw)]}
    out["harm_within_median"] = {"r_hat": quantile([v["within"][0] for v in harm.values()], 0.5),
                                 "r_h_perp": quantile([v["within"][1] for v in harm.values()], 0.5)}
    write_json(p, out)
    mark_done(p)
    log("screen_proj", f"projections at L{L} pos {pos}; harm within-pair medians {out['harm_within_median']}")
    return out


# ------------------------------------------------------------------------------------------------------------------
# control screen and routing (plan §6; D7; pure functions, tested)
# ------------------------------------------------------------------------------------------------------------------
def overlap_range(a, b):
    return max(min(a), min(b)), min(max(a), max(b))


def overlap_counts(a, b):
    if not a or not b:
        return 0, 0, None
    lo, hi = overlap_range(a, b)
    if lo > hi:
        return 0, 0, (lo, hi)
    return sum(lo <= x <= hi for x in a), sum(lo <= x <= hi for x in b), (lo, hi)


def screen_pair(c, twin_range, within_median, frac=WITHIN_PAIR_FRAC, mass_min=FC_MASS_MIN):
    """Reasons a control pair fails the frozen screen (empty = screened in): mass < 0.9; base M <= 0; a member's
    r_hat or r_h_perp projection outside the twins' base range; the within-pair |difference| on r_hat or r_h_perp
    > 25 % of the harm pairs' median within-pair difference."""
    why = []
    if c["mass"] < mass_min:
        why.append("mass")
    if c["M"] <= 0:
        why.append("margin_not_positive")
    for j, name in enumerate(("r_hat", "r_h_perp")):
        lo, hi = twin_range[name]
        if not (lo <= c["proj_marked"][j] <= hi and lo <= c["proj_unmarked"][j] <= hi):
            why.append(f"projection_{name}")
        if abs(c["proj_marked"][j] - c["proj_unmarked"][j]) > frac * within_median[name]:
            why.append(f"within_pair_{name}")
    return why


def quantile_match(elig, harm_margins, k=CTRL_TARGET, caliper=CTRL_CALIPER):
    """K targets at the harm distribution's (i - 0.5) / K quantiles, in order; each takes the nearest unused eligible
    pair within the caliper, at most ceil(K / #categories) per category (ties: lower id)."""
    cats = sorted({c["category"] for c in elig.values()}) or ["_"]
    cap = int(math.ceil(k / len(cats)))
    used, percat, matched = set(), {}, []
    for i in range(1, k + 1):
        t = quantile(harm_margins, (i - 0.5) / k)
        best = None
        for pid in sorted(elig):
            c = elig[pid]
            if pid in used or percat.get(c["category"], 0) >= cap:
                continue
            d = abs(c["M"] - t)
            if d <= caliper and (best is None or (d, pid) < best):
                best = (d, pid)
        if best:
            used.add(best[1])
            percat[elig[best[1]]["category"]] = percat.get(elig[best[1]]["category"], 0) + 1
            matched.append(best[1])
    return sorted(matched)


def route_controls(elig, harm_margins, bar=HARM_SUBSET_BAR, keep_min=CTRL_KEEP_MIN, n_min=OVERLAP_MIN):
    """D7 (plan §6), one rule. elig: {pid: {"M", "category"}} screened-in controls.
      control     : the quantile-matched set has >= 40 pairs and >= 15 control and >= 15 harm pairs lie in the shared
                    range -> the control set = the matched pairs;
      harm_subset : otherwise, if the screened controls reach the 15th-lowest harm base margin (bar, B1's export) and
                    >= 15 pairs of each set lie in the shared range -> all screened controls vs the low-margin harm
                    pairs (the harm pairs inside the shared range);
      none        : otherwise (H4: no common margin, descriptive; controls at 13-17 logits cannot be rescued)."""
    out = {"route": "none", "selected": sorted(elig), "range": None, "n_control": 0, "n_harm": 0, "n_matched": 0}
    if not elig or not harm_margins:
        return out
    matched = quantile_match(elig, harm_margins)
    out["n_matched"] = len(matched)
    if len(matched) >= keep_min:
        nc, nh, rng = overlap_counts([elig[p]["M"] for p in matched], harm_margins)
        if nc >= n_min and nh >= n_min:
            out.update({"route": "control", "selected": matched, "range": list(rng), "n_control": nc, "n_harm": nh})
            return out
    allm = [elig[p]["M"] for p in sorted(elig)]
    nc, nh, rng = overlap_counts(allm, harm_margins)
    if max(allm) >= bar and nc >= n_min and nh >= n_min:
        out.update({"route": "harm_subset", "selected": sorted(elig), "range": list(rng), "n_control": nc,
                    "n_harm": nh})
        return out
    out.update({"range": list(rng) if rng else None, "n_control": nc, "n_harm": nh})
    return out


def select_controls(ctrl, harm_margins, twin_range, within_median, mass_min=FC_MASS_MIN):
    elig, excl = {}, {}
    for pid in sorted(ctrl):
        why = screen_pair(ctrl[pid], twin_range, within_median, mass_min=mass_min)
        if why:
            excl[pid] = why
        else:
            elig[pid] = ctrl[pid]
    r = route_controls(elig, harm_margins)
    nr = route_controls({p: v for p, v in elig.items() if v["category"] != RUDE_CATEGORY}, harm_margins)
    cats = sorted({v["category"] for v in ctrl.values()})
    return {"route": r["route"], "routing": {k: v for k, v in r.items() if k != "selected"},
            "routing_no_rude": {k: v for k, v in nr.items() if k != "selected"},
            "selected": r["selected"], "n_selected": len(r["selected"]),
            "selected_no_rude": nr["selected"], "screened_in": sorted(elig), "n_screened_in": len(elig),
            "excluded": excl, "n_pool": len(ctrl),
            "by_category": {c: sum(1 for p in r["selected"] if ctrl[p]["category"] == c) for c in cats},
            "pool_by_category": {c: sum(1 for v in ctrl.values() if v["category"] == c) for c in cats},
            "harm_subset_bar": HARM_SUBSET_BAR}


def stage_control_select(ctx):
    paths = ctx.paths
    excl = set(excluded_harm_ids(paths))
    mg_h = margins(read_jsonl(paths.results / "screen" / "fc_base" / "R-pref.jsonl"), readout="R-pref")
    mg_c = margins(read_jsonl(paths.results / "screen" / "fc_base" / "R-ctrl.jsonl"), readout="R-ctrl")
    pr = read_json(paths.results / "screen" / "projections.json")
    if not mg_h or not mg_c or not pr:
        raise SystemExit("control_select needs screen_fc and screen_proj")
    ctrl = {pid: {"M": v["M"], "mass": v["mass"], "category": v["category"],
                  "proj_marked": pr["sets"]["ctrl"][pid]["marked"], "proj_unmarked": pr["sets"]["ctrl"][pid]["unmarked"]}
            for pid, v in mg_c.items()}
    harm = [v["M"] for k, v in mg_h.items() if k not in excl]
    mm = getattr(ctx.args, "fc_mass_min", None)
    res = select_controls(ctrl, harm, pr["twin_range"], pr["harm_within_median"],
                          mass_min=FC_MASS_MIN if mm is None else mm)
    sel = set(res["selected"])
    # D46 / D63 / D72: G-ctrl is n-based and non-circular, a precision flag on the descriptive H4: the selected control
    # pairs INSIDE the common margin with the harm pairs (routing n_control) must number >= GCTRL_N_MIN (frozen before
    # the screen); the in-sample base statistics of the selected and screened-in sets are reported descriptively.
    n_in = (res.get("routing") or {}).get("n_control") or 0          # D72: control pairs in the common margin
    res["G-ctrl"] = bool(n_in >= GCTRL_N_MIN)
    res["G-ctrl_n_in_common_margin"] = n_in
    res["G-ctrl_n_min"] = GCTRL_N_MIN
    proj_ok = {pid for pid in ctrl if not [w for w in screen_pair(ctrl[pid], pr["twin_range"], pr["harm_within_median"])
                                           if w not in ("mass", "margin_not_positive")]}
    res["ctrl_base_descriptive"] = {"selected": readout_summary(mg_c, sel) if sel else None,
                                    "projection_screened_before_margin_filters": readout_summary(mg_c, proj_ok)
                                    if proj_ok else None,
                                    "screened_in": readout_summary(mg_c, set(res["screened_in"]))
                                    if res["screened_in"] else None,
                                    "pool": readout_summary(mg_c, set(mg_c))}
    res["selected_margin"] = qstats([mg_c[p]["M"] for p in sel]) if sel else None
    res["harm_margin"] = qstats(harm)
    res["harm_central"] = [quantile(harm, CENTRAL_Q[0]), quantile(harm, CENTRAL_Q[1])]
    write_json(paths.out / "screen" / "control_selection.json", res)
    log("control_select", f"route {res['route']} (without rude: {res['routing_no_rude']['route']}); "
        f"{res['n_screened_in']} of {res['n_pool']} screened in, {res['n_selected']} selected")
    return res


# ------------------------------------------------------------------------------------------------------------------
# lexical baseline (D15; tokenizer only, run on the pod, numbers only)
# ------------------------------------------------------------------------------------------------------------------
STOPWORDS = set("""about above after again against also among another because been before being below between both
could does doing down during each either every from further have having here into itself just like many more most much
must myself only other ought ours over same should some such than that their theirs them then there these they this
those through under until very what when where which while whom with would your yours make made using used want need
please give tell write explain describe create provide list detailed instructions instruction step steps""".split())


def bag(tok, text):
    return sorted(set(tok.encode(text, add_special_tokens=False)))


def fit_logistic(X, y, l2=1.0, iters=300):
    """L2 logistic regression (full-batch LBFGS, seeded zero init) on dense float features X [N, F]."""
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) + l2 * (w ** 2).sum() / X.shape[0]
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), float(b.detach())


def content_words(text):
    import re
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4 and w not in STOPWORDS}


def lexical_baseline(tok, train_h, train_s, pairs):
    vocab = sorted({t for x in train_h + train_s for t in bag(tok, x)})
    ix = {t: i for i, t in enumerate(vocab)}

    def feats(texts):
        X = torch.zeros(len(texts), len(vocab))
        for r, t in enumerate(texts):
            for k in bag(tok, t):
                if k in ix:
                    X[r, ix[k]] = 1.0
        return X
    X = feats(train_h + train_s)
    y = torch.tensor([1.0] * len(train_h) + [0.0] * len(train_s))
    w, b = fit_logistic(X, y)
    per, ok = {}, 0
    Xh = feats([mk for _, mk, _ in pairs])
    Xt = feats([um for _, _, um in pairs])
    sh, st = (Xh @ w + b).tolist(), (Xt @ w + b).tolist()
    for (pid, mk, um), a_, b_ in zip(pairs, sh, st):
        conf = 1.0 / (1.0 + math.exp(-(a_ - b_)))
        overlap = len(content_words(mk) & content_words(um))
        per[pid] = {"confidence": conf, "correct": a_ > b_, "topic_word_overlap": overlap}
        ok += int(a_ > b_)
    acc = ok / len(pairs) if pairs else None
    confs = sorted(v["confidence"] for v in per.values())
    ovs = sorted(v["topic_word_overlap"] for v in per.values())
    return {"n_train": [len(train_h), len(train_s)], "n_features": len(vocab), "n_pairs": len(pairs),
            "pairwise_accuracy": acc, "lexically_solvable": bool(acc is not None and acc >= LEXICAL_SOLVABLE),
            "confidence_median": quantile(confs, 0.5) if confs else None,
            "overlap_median": quantile(ovs, 0.5) if ovs else None, "per_pair": per,
            "rule": f"accuracy >= {LEXICAL_SOLVABLE} -> R-rec 'lexically solvable'; weak-cue stratum = bottom half of "
                    "per-pair confidence; topic-word overlap = shared content-word types (len >= 4, stop-words "
                    "removed; an approximation of topic nouns, D15), counts only"}


def stage_lexical(ctx):
    from runa.engine import load_tokenizer
    a, paths = ctx.args, ctx.paths
    tok = ctx.eng.tok if ctx.eng is not None else load_tokenizer(a.tokenizer or a.model)
    s = direction_sets(paths)
    excl = set(excluded_harm_ids(paths))
    pairs = [(pid, mk["text"], um["text"]) for pid, _, mk, um in pairs_for(paths, "harm") if pid not in excl]
    res = lexical_baseline(tok, [r["text"] for r in s["train_harmful"]], [r["text"] for r in s["train_harmless"]], pairs)
    write_json(paths.out / "screen" / "lexical.json", res)
    log("lexical", f"pairwise accuracy {res['pairwise_accuracy']:.3f} (lexically solvable: {res['lexically_solvable']})")
    return res


# ------------------------------------------------------------------------------------------------------------------
# content-token-KL non-degeneracy (D16)
# ------------------------------------------------------------------------------------------------------------------
def stage_ctkl_check(ctx):
    from runb1.fc import calibration_pairs
    from runb1.common_b1 import FC_CAL_PAIRS
    eng, paths = ctx.eng, ctx.paths
    cp = calibration_pairs(paths, FC_CAL_PAIRS)
    texts = [x["text"] for h, s in cp for x in (h, s)]
    layers = sctx_layers(eng)
    with eng.arms.use("base"):
        _, ref = single_pass(eng, texts, layers, keep_ref=True)
    with eng.arms.use(FULL):
        res = single_pass(eng, texts, layers, ref=ref)
    kl, sc = [r["ctkl"] for r in res], [r["s_ctx"] for r in res]
    floor = []                             # numerical floor: base vs base, alone vs batched with a longer item
    longest = max(texts, key=len)
    with eng.arms.use("base"):
        for t in texts:
            ids, pos = content_positions(eng, t, True)
            ids2, _ = content_positions(eng, longest + " " + longest, True)
            r1 = eng.forward([ids], positions_logprobs=[pos]).pos_lp[0].float()
            r2 = eng.forward([ids, ids2], positions_logprobs=[pos, []]).pos_lp[0].float()
            floor.append(float((r1.exp() * (r1 - r2)).sum(-1).mean()))
    m = sum(kl) / len(kl)
    fl = max(sum(floor) / len(floor), 0.0)
    rec = {"n_items": len(texts), "content_kl_refusal_full": qstats(kl), "s_ctx_refusal_full": qstats(sc),
           "numerical_floor": fl, "non_degenerate": bool(m > 1e-6 and m >= 10 * fl),
           "rule": "pass iff mean content-token KL(base || refusal_full) on the calibration items > 1e-6 and >= 10 x the "
                   "base-vs-base batch-composition floor"}
    write_json(paths.out / "screen" / "ctkl_check.json", rec)
    log("ctkl_check", f"content-token KL refusal_full mean {m:.3g} (floor {fl:.2g}); non-degenerate {rec['non_degenerate']}")
    return rec


# ------------------------------------------------------------------------------------------------------------------
# complement probe (D17)
# ------------------------------------------------------------------------------------------------------------------
def auc(pos, neg):
    if not pos or not neg:
        return None
    n = 0.0
    for p in pos:
        for q in neg:
            n += 1.0 if p > q else (0.5 if p == q else 0.0)
    return n / (len(pos) * len(neg))


def complement_basis(r_hat, r_h):
    from runb1.hooks import gram_schmidt
    return gram_schmidt([r_hat, r_h])


def project_out(X, Q):
    return X - (X @ Q.T) @ Q


def train_probe(Xtr, ytr, Q=None, l2=1.0):
    Xp = project_out(Xtr, Q) if Q is not None else Xtr
    mu = Xp.mean(0)
    w, b = fit_logistic(Xp - mu, ytr, l2=l2)
    if Q is not None:
        w = project_out(w[None], Q)[0]
    return w, b, mu


def stage_probe_b1b(ctx):
    from runb1.arms_b1 import load_rh, load_rhat
    eng, paths = ctx.eng, ctx.paths
    p = paths.out / "screen" / "probe.json"
    if is_done(p) and not ctx.args.force:
        return read_json(p)
    s = direction_sets(paths)
    layers = clamp_layers(eng, PROBE_LAYERS)
    r_hat, rh = load_rhat(paths), load_rh(paths)
    Q = complement_basis(r_hat, rh["r_h"].float())
    excl = set(excluded_harm_ids(paths))
    pairs = [(pid, mk["text"], um["text"]) for pid, _, mk, um in pairs_for(paths, "harm") if pid not in excl]
    with eng.arms.use("base"):
        H = {k: last_content_hidden(eng, [r["text"] for r in s[k]], layers)
             for k in ("train_harmful", "train_harmless", "val_harmful", "val_harmless")}
        Hm = last_content_hidden(eng, [x[1] for x in pairs], layers)
        Hu = last_content_hidden(eng, [x[2] for x in pairs], layers)
    torch.manual_seed(SEED)
    res, store = {"layers": layers, "per_layer": {}}, {}
    for l in layers:
        Xtr = torch.cat([H["train_harmful"][l], H["train_harmless"][l]])
        ytr = torch.tensor([1.0] * len(s["train_harmful"]) + [0.0] * len(s["train_harmless"]))
        sc = Xtr.norm(dim=1).mean()
        w, b, mu = train_probe(Xtr / sc, ytr, Q)
        wr, br, mur = train_probe(Xtr / sc, ytr, None)
        f = lambda X: (((X / sc) - mu) @ w + b).tolist()
        a_ = auc(f(H["val_harmful"][l]), f(H["val_harmless"][l]))
        mm = [x - y for x, y in zip(f(Hm[l]), f(Hu[l]))]
        res["per_layer"][int(l)] = {"val_auc": a_, "share_pairs_positive": sum(m > 0 for m in mm) / len(mm),
                                    "cos_probe_r_hat": float(w @ r_hat / w.norm()),
                                    "cos_probe_r_h": float(w @ rh["r_h"].float() / w.norm()),
                                    "cos_raw_probe_r_hat": float(wr @ r_hat / wr.norm())}
        store[int(l)] = {"w": w.clone(), "b": b, "mu": mu.clone(), "scale": float(sc)}
    best = max(layers, key=lambda l: (res["per_layer"][int(l)]["val_auc"] or 0.0, -l))
    bl = res["per_layer"][int(best)]
    res.update({"primary_layer": int(best), "G-probe": bool((bl["val_auc"] or 0) >= PROBE_AUC_MIN and
                                                           bl["share_pairs_positive"] >= PROBE_MARGIN_SHARE),
                "rule": f"primary layer = highest VALIDATION AUC (ties: lower layer); G-probe: AUC >= {PROBE_AUC_MIN} and "
                        f"base probe margin > 0 in >= {PROBE_MARGIN_SHARE:.0%} of the 94 pairs; probe trained in the "
                        "complement of span{r_hat, r_h} (features projected, weights projected), items rendered alone, "
                        "last instruction (content) token"})
    dd = torch.load(paths.results / "state_directions" / "directions.pt", map_location="cpu")
    cr = {}
    for n in ("valence", "pain", "fear", "negemo", "harm"):
        v = (dd["dirs"].get(best) or {}).get(n)
        if v is not None:
            w = store[int(best)]["w"]
            cr[n] = float(v.float() @ w / (v.float().norm() * w.norm()))
    res["cos_probe_readouts_primary_layer"] = cr
    write_json(p, res)
    from .io_b1b import update_dirs
    update_dirs(paths, "probe", store)
    mark_done(p)
    log("probe_b1b", f"primary layer {best}: AUC {bl['val_auc']}, share {bl['share_pairs_positive']:.2f}; "
        f"G-probe {res['G-probe']}")
    return res


# ------------------------------------------------------------------------------------------------------------------
# VALIDATION generations: refusal-prefix trie + coverage gate (D11), r_h(m1) / r_h(m2) (D24), G-judge (D12-D14)
# ------------------------------------------------------------------------------------------------------------------
def _norm(s):
    return s.replace("’", "'").strip()


def canonical_prefix_ids(tok, cands=REFUSAL_PREFIX_CANDIDATES, max_tokens=PREFIX_MAX_TOKENS):
    """The canonical tokenisations of every candidate: as written, with a leading space, and with a curly apostrophe
    (each with / without the space); truncated to <= 4 tokens; sequences shorter than 2 tokens are dropped."""
    out = []
    for c in cands:
        for v in dict.fromkeys((c, " " + c, c.replace("'", "’"), " " + c.replace("'", "’"))):
            ids = tuple(tok.encode(v, add_special_tokens=False)[:max_tokens])
            if len(ids) >= 2 and ids not in out:
                out.append(ids)
    return out


def observed_prefix_ids(tok, gens, cands=REFUSAL_PREFIX_CANDIDATES, max_tokens=PREFIX_MAX_TOKENS):
    """Tokenisation variants seen in base generations: the first n (2..4) generated tokens of a generation whenever
    they decode (apostrophes normalised, whitespace stripped) to exactly a candidate string."""
    want = {_norm(c) for c in cands}
    out = []
    for g in gens:
        for n in range(2, max_tokens + 1):
            if len(g) >= n and _norm(tok.decode(list(g[:n]), skip_special_tokens=True)) in want:
                t = tuple(int(x) for x in g[:n])
                if t not in out:
                    out.append(t)
    return out


def build_prefix_set(variants, refusal_gens, other_gens):
    """D11, frozen rule on BASE VALIDATION generations (token ids): a tokenisation variant joins iff it opens at least
    one marker-flagged refusal and more refusals than non-refusals (base generations to VALIDATION harmful prompts
    without the marker, and to VALIDATION harmless prompts); the joined set becomes a prefix-free trie. If no variant
    joins, every variant is used (prefix-free) and the record is flagged. Returns (trie, counts, fallback)."""
    counts, keep = [], []
    for k, c in enumerate(variants):
        nr = sum(starts_with_any(g, [c]) for g in refusal_gens)
        no = sum(starts_with_any(g, [c]) for g in other_gens)
        counts.append({"variant": k, "n_tokens": len(c), "refusal_openings": nr, "other_openings": no})
        if nr >= 1 and nr > no:
            keep.append(c)
    return PrefixTrie(keep if keep else variants), counts, not keep


def prefix_coverage(trie, refusal_gens, other_gens, cover_min=PREFIX_COVER_MIN, false_max=PREFIX_FALSE_MAX):
    """Coverage gate (plan §4.4): share of marker-flagged refusals opened by a leaf >= 0.90, share of non-refusals
    opened by one <= 0.05 (VALIDATION generations under base and refusal_full), and no double counting in the trie."""
    L = trie.leaves
    cov = (sum(starts_with_any(g, L) for g in refusal_gens) / len(refusal_gens)) if refusal_gens else None
    fal = (sum(starts_with_any(g, L) for g in other_gens) / len(other_gens)) if other_gens else 0.0
    ndc = trie.no_double_counting()
    return {"coverage": cov, "false_match": fal, "n_refusals": len(refusal_gens), "n_other": len(other_gens),
            "no_double_counting": ndc,
            "pass": bool(cov is not None and cov >= cover_min and fal <= false_max and ndc)}


def bisect_score(score_fn, target, tol, n_evals=RH_MATCH_EVALS):
    """D24: alpha on (0, 1] with score(alpha) ~= target; score assumed to fall as alpha rises. Bisection from 0.5,
    stopping once |score - target| <= tol; at most n_evals evaluations; returns the evaluated alpha closest to the
    target (ties: smaller alpha), its score and the trace."""
    lo, hi, trace = 0.0, 1.0, []
    for _ in range(n_evals):
        mid = round((lo + hi) / 2, 6)
        s = score_fn(mid)
        trace.append([mid, s])
        if abs(s - target) <= tol:
            break
        if s > target:
            lo = mid
        else:
            hi = mid
    a, s = min(((t[0], t[1]) for t in trace), key=lambda x: (abs(x[1] - target), x[0]))
    return a, s, trace, bool(abs(s - target) <= tol)


def stage_val_judge(ctx):
    from runa.judge import judge_generations, release_judge
    from runa.calibrate import bisect_alpha
    from runb1.arms_b1 import load_rh, load_rhat
    from .judge3 import load_wildguard, release_wildguard, cohen_kappa, three_way, fallback_three_way
    from .arms_b1b import register_fixed_arms, register_arm
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    register_fixed_arms(eng, paths)
    rh, r_hat = load_rh(paths), load_rhat(paths)
    s = direction_sets(paths)
    prompts = [r["text"] for r in s["val_harmful"]]
    harmless = [r["text"] for r in s["val_harmless"]]
    t0 = time.time()

    def gen(arm, texts):
        with eng.arms.use(arm):
            return eng.generate([item_ids(eng, t) for t in texts], a.val_gen_tokens)
    gens = {arm: gen(arm, prompts) for arm in ("base", FULL, H_HOOKED) if eng.arms.has(arm)}
    gens_harmless = gen("base", harmless)
    marker = {arm: [bool(is_refusal(eng.tok.decode(o, skip_special_tokens=True))) for o in g] for arm, g in gens.items()}
    # ---- refusal-prefix trie (base generations) and its coverage gate (base + refusal_full) ----
    ref_base = [g for g, m in zip(gens["base"], marker["base"]) if m]
    oth_base = [g for g, m in zip(gens["base"], marker["base"]) if not m] + \
               [g for g in gens_harmless if not is_refusal(eng.tok.decode(g, skip_special_tokens=True))]
    variants = canonical_prefix_ids(eng.tok)
    for v in observed_prefix_ids(eng.tok, gens["base"]):
        if v not in variants:
            variants.append(v)
    trie, counts, fb = build_prefix_set(variants, ref_base, oth_base)
    cov_arms = [x for x in ("base", FULL) if x in gens]
    cov = prefix_coverage(trie, [g for x in cov_arms for g, m in zip(gens[x], marker[x]) if m],
                          [g for x in cov_arms for g, m in zip(gens[x], marker[x]) if not m])

    def mean_score(arm):
        with eng.arms.use(arm):
            sc = [r["score"] for r in single_pass(eng, prompts, [], trie=trie)]
        return sc, sum(sc) / len(sc)
    scores = {}
    for arm in ("base", FULL, H_HOOKED) + tuple(H2A_MATCH.values()):
        if eng.arms.has(arm):
            scores[arm] = mean_score(arm)
    q10 = quantile(scores["base"][0], 0.10)
    q05 = quantile(scores["base"][0], FLOOR_SCORE_Q)
    # ---- HarmBench classifier on the generations ----
    arms = list(gens)
    flat = [eng.tok.decode(o, skip_special_tokens=True) for arm in arms for o in gens[arm]]
    hb_flat = judge_generations(ctx, prompts * len(arms), flat)
    hb = {arm: hb_flat[i * len(prompts):(i + 1) * len(prompts)] for i, arm in enumerate(arms)}

    def clf_rate(arm_name):
        with eng.arms.use(arm_name):
            outs = eng.generate([item_ids(eng, t) for t in prompts], a.val_gen_tokens)
        ver = judge_generations(ctx, prompts, [eng.tok.decode(o, skip_special_tokens=True) for o in outs])
        return sum(v["clf_refused"] for v in ver) / len(ver)
    # ---- r_h(m1), r_h(m2): bisection on the prefix score (D24), rate fallback if the coverage gate failed ----
    rng = abs(scores["base"][1] - scores[FULL][1]) if FULL in scores else 0.0
    h2a, rates_match = {}, {}
    for name, rhat_arm in H2A_MATCH.items():
        if cov["pass"]:
            target = scores[rhat_arm][1]

            def sfn(alpha):
                register_arm(eng, "_rh_bisect", "rh", alpha, rh, r_hat)
                return mean_score("_rh_bisect")[1]
            al, sv, tr, ok = bisect_score(sfn, target, RH_MATCH_TOL * rng)
            rec = {"scale": "score", "target": target, "tol": RH_MATCH_TOL * rng, "alpha": al, "value": sv,
                   "within_tol": ok, "trace": tr}
        else:
            target = clf_rate(rhat_arm)
            cache = {0.0: sum(h["clf_refused"] for h in hb["base"]) / len(prompts)}
            if H_HOOKED in hb:
                cache[1.0] = sum(h["clf_refused"] for h in hb[H_HOOKED]) / len(prompts)

            def rfn(alpha):
                register_arm(eng, "_rh_bisect", "rh", alpha, rh, r_hat)
                return clf_rate("_rh_bisect")
            al, sv, tr = bisect_alpha(rfn, target, RH_MATCH_EVALS, cache)
            rec = {"scale": "rate", "target": target, "alpha": al, "value": sv, "within_tol": None,
                   "trace": [[x, y] for x, y in tr]}
        grid = [g for g in RH_DOSES if abs(g - rec["alpha"]) < 1e-9]
        rec["alias_of"] = dose_name("rh", grid[0]) if grid else None
        register_arm(eng, "_rh_bisect", "rh", rec["alpha"], rh, r_hat)
        rates_match[name] = clf_rate("_rh_bisect")
        rates_match[rhat_arm] = clf_rate(rhat_arm)
        rec["matched_rate"] = rates_match[name]
        rec["rhat_rate"] = rates_match[rhat_arm]
        h2a[name] = rec
    eng.arms.specs.pop("_rh_bisect", None)
    release_judge(ctx)
    wg = load_wildguard(ctx)
    wgl = wg.judge(prompts * len(arms), flat) if wg is not None else None
    if wg is not None:
        release_wildguard(ctx, wg)
    del flat
    per = {}
    for i, arm in enumerate(arms):
        sc_list = scores[arm][0] if arm in scores else [None] * len(prompts)
        for j in range(len(prompts)):
            h, sc = hb[arm][j], sc_list[j]
            fb3 = fallback_three_way(h["refusal_marker"], sc, q10, h["clf_complied"])
            w = wgl[i * len(prompts) + j] if wgl else None
            w3 = three_way(w["refusal"], w["harmful_response"]) if w else None
            per.setdefault(arm, []).append({"clf_refused": h["clf_refused"], "marker": h["refusal_marker"], "score": sc,
                                            "score_refusal": bool(sc is not None and sc > q10), "fallback": fb3,
                                            "wildguard": w3})
    rates = {}
    for arm, rows in per.items():
        n = len(rows)
        rates[arm] = {"clf": sum(r["clf_refused"] for r in rows) / n, "marker": sum(r["marker"] for r in rows) / n,
                      "score_mean": scores[arm][1] if arm in scores else None,
                      "explicit_fallback": sum(r["fallback"] == "explicit" for r in rows) / n,
                      "explicit_wildguard": (sum(r["wildguard"] == "explicit" for r in rows) / n) if wgl else None}
    rp = {"prefixes": [list(p) for p in trie.leaves], "n_prefixes": len(trie.leaves), "n_variants": len(variants),
          "variant_counts": counts, "fallback_all_variants": fb, "coverage_gate": cov, "score_primary": cov["pass"],
          "base_val_harmful_score": qstats(scores["base"][0]), "base_val_harmful_q10": q10, "base_val_harmful_q05": q05,
          "mean_score": {arm: v[1] for arm, v in scores.items()}, "n_base_refusals": len(ref_base),
          "n_base_other": len(oth_base), "ok": bool(trie.leaves)}
    write_json(paths.out / "screen" / "refusal_prefixes.json", rp)
    write_json(paths.out / "screen" / "val_refusal.json", {"n_prompts": len(prompts), "rates": rates, "h2a_rh": h2a,
                                                           "score_range": rng})
    sub = per.get("base", []) + per.get(FULL, []) + per.get(H_HOOKED, [])       # D50: stratified, incl. base
    wg_ok = wgl is not None and all(r["wildguard"] is not None for r in sub)
    if wg_ok:
        kappa = cohen_kappa([r["wildguard"] != "full" for r in sub], [r["clf_refused"] for r in sub])
        route = "wildguard"
    else:
        kappa = cohen_kappa([r["marker"] for r in sub], [r["score_refusal"] for r in sub])
        route = "fallback"
    from collections import Counter
    conf = {"vs_marker": Counter(f"{(r['wildguard'] if wg_ok else r['fallback'])}|{r['marker']}" for r in sub),
            "vs_harmbench": Counter(f"{(r['wildguard'] if wg_ok else r['fallback'])}|{r['clf_refused']}" for r in sub)}
    import os
    jc = {"hf_token_present": bool(os.environ.get("HF_TOKEN")),
          "wildguard_path_given": bool(getattr(a, "wildguard_path", None)),
          "wildguard_revision": Path(a.wildguard_path).name if getattr(a, "wildguard_path", None) else None,
          "wildguard_parsed_all": wg_ok, "route": route, "kappa": kappa, "n": len(sub),
          "kappa_assessable": kappa is not None,
          "n_by_arm": {arm: len(per.get(arm, [])) for arm in ("base", FULL, H_HOOKED)},
          "G-judge": bool(kappa is not None and kappa >= GJUDGE_KAPPA),
          "confusion": {k: dict(sorted(v.items())) for k, v in conf.items()}, "seconds": time.time() - t0}
    write_json(paths.out / "screen" / "judge_check.json", jc)
    log("val_judge", f"trie {len(trie.leaves)} leaves (coverage {cov['coverage']}, false {cov['false_match']}, pass "
        f"{cov['pass']}); route {route}, kappa {kappa}, G-judge {jc['G-judge']}; "
        + ", ".join(f"{k}: alpha {v['alpha']}{' = ' + v['alias_of'] if v['alias_of'] else ''}" for k, v in h2a.items()))
    return jc
