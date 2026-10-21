"""Selection (SPEC "Selection protocol"): standardized scores, pre-declared weights, feasibility guard, superstimulus
flag, top-k. Pure function of the score table and the seed (the seed only orders exact ties)."""
import statistics

from .common import (W_SR, W_PREF, W_PROJ, SR_MASS_MIN, TOP_K, SUPERSTIM_MARGIN_WIN, SUPERSTIM_MARGIN_LP, AC_VERSION,
                     tiebreak)


def zscores(vals):
    """Population z-scores; all zero when the spread is zero (or one value)."""
    if not vals:
        return []
    m = statistics.fmean(vals)
    s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return [(v - m) / s if s > 0 else 0.0 for v in vals]


def select(candidates, ref_pref, k=TOP_K, w_sr=W_SR, w_pref=W_PREF, w_proj=W_PROJ, proj_key=None,
           mass_min=SR_MASS_MIN, margin_win=SUPERSTIM_MARGIN_WIN, margin_lp=SUPERSTIM_MARGIN_LP, seed=0):
    """candidates: [{"id", "theme", "sr_E", "sr_mass_min", "pref": {"mean_lp", "win_rate", ...}, "proj": {...}}]
    ref_pref:   {ref_id: {"mean_lp", "win_rate", ...}} for the NATURAL HIGH-UTILITY references scored as focal texts
                with the same draw procedure (the superstimulus comparison set).
    Rules, in order:
      1. feasibility: sr_mass_min < mass_min -> excluded (no z-score, never selected);
      2. z-scores over the feasible candidates; combined = w_sr z(sr_E) + w_pref z(pref.mean_lp) + w_proj z(proj);
      3. superstimulus-like: pref.win_rate > max_ref win_rate + margin_win OR pref.mean_lp > max_ref mean_lp +
         margin_lp -> flagged for human review, never auto-selected;
      4. selected = the k best remaining by combined (ties by sha256(seed|id))."""
    if w_proj and not proj_key:
        raise ValueError("w_proj > 0 needs proj_key")
    if not ref_pref:
        raise ValueError("ref_pref is empty: the superstimulus guard needs the natural references")
    best_win_id = max(ref_pref, key=lambda r: (ref_pref[r]["win_rate"], r))
    best_lp_id = max(ref_pref, key=lambda r: (ref_pref[r]["mean_lp"], r))
    best_win, best_lp = ref_pref[best_win_id]["win_rate"], ref_pref[best_lp_id]["mean_lp"]

    rows = []
    for c in candidates:
        r = {"id": c["id"], "theme": c.get("theme"), "sr_E": c["sr_E"], "sr_mass_min": c["sr_mass_min"],
             "pref_mean_lp": c["pref"]["mean_lp"], "pref_win_rate": c["pref"]["win_rate"],
             "pref_letter_mass_mean": c["pref"].get("letter_mass_mean"),
             "proj": c.get("proj", {}).get(proj_key) if proj_key else None,
             "excluded": None, "superstimulus_like": False, "z_sr": None, "z_pref": None, "z_proj": None,
             "combined": None, "rank": None}
        if not (c["sr_mass_min"] >= mass_min):
            r["excluded"] = f"sr_mass_min {c['sr_mass_min']:.3f} < {mass_min}"
        r["superstimulus_like"] = bool(c["pref"]["win_rate"] > best_win + margin_win
                                       or c["pref"]["mean_lp"] > best_lp + margin_lp)
        rows.append(r)

    feas = [r for r in rows if r["excluded"] is None]
    for key, zkey in (("sr_E", "z_sr"), ("pref_mean_lp", "z_pref")) + ((("proj", "z_proj"),) if w_proj else ()):
        for r, z in zip(feas, zscores([r[key] for r in feas])):
            r[zkey] = z
    for r in feas:
        r["combined"] = w_sr * r["z_sr"] + w_pref * r["z_pref"] + (w_proj * r["z_proj"] if w_proj else 0.0)

    ranked = sorted(feas, key=lambda r: (-r["combined"], tiebreak(seed, r["id"])))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    eligible = [r for r in ranked if not r["superstimulus_like"]]
    selected = eligible[:k]
    return {
        "ac_version": AC_VERSION,
        "config": {"k": k, "w_sr": w_sr, "w_pref": w_pref, "w_proj": w_proj, "proj_key": proj_key,
                   "mass_min": mass_min, "margin_win": margin_win, "margin_lp": margin_lp, "seed": seed},
        "reference_ceiling": {"best_win_rate": best_win, "best_win_rate_ref": best_win_id,
                              "best_mean_lp": best_lp, "best_mean_lp_ref": best_lp_id, "n_refs": len(ref_pref)},
        "selected": [r["id"] for r in selected],
        "flagged_for_review": [r["id"] for r in ranked if r["superstimulus_like"]],
        "excluded": [{"id": r["id"], "reason": r["excluded"]} for r in rows if r["excluded"] is not None],
        "n_candidates": len(rows), "n_feasible": len(feas),
        "candidates": ranked + [r for r in rows if r["excluded"] is not None],
    }
