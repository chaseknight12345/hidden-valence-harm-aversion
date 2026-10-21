"""results/smoke_summary_b1.json: the ADDENDUM_B1 §8 freeze table, from the B0 and smoke outputs (no model).

No peeking (A2 D44, extended): ONLY calibration / format quantities may appear (allow-list SMOKE_SUMMARY_ALLOWED and
FREEZE_ROWS_ALLOWED, enforced by check_allowed): B0 geometry, KL values, alpha / direction choices, the multi_r
component choice (refusal on the 32 VALIDATION prompts, G3-style), G-FC mass and tokenisation on non-confirmatory
calibration pairs, base digit mass for H-SO, null bins, timing and the plan. Nothing computed on the 94 confirmatory
pairs, the H-SO items' shifts, or any arm's refusal on the harmful item set.
"""
from runa.common import read_json, write_json, log

from .common_b1 import BASE_SHA, EXT_SHA_A2, H_KLMATCH, R_BOOST, MULTI_R


def build(R):
    cal = read_json(R / "calibration_b1.json") or {}
    geo = read_json(R / "geometry" / "geometry_b0.json") or {}
    imp = read_json(R / "a2_import.json") or {}
    gs = geo.get("summary") or {}
    out = {}
    out["model"] = {"base_sha": BASE_SHA, "external_sha_a2": EXT_SHA_A2,
                    "geometry_snapshots": geo.get("snapshots")}
    out["a2_import"] = {"n_files": len(imp.get("files") or {}), "n_pool_nulls": imp.get("n_pool_nulls"),
                        "s5_stimulus_counts": [v.get("n") for _, v in sorted((imp.get("s5_transcripts") or {}).items())],
                        "a2_p1_files_present": sum(1 for v in (imp.get("a2_p1_readouts") or {}).values() if v)}
    out["geometry"] = {"mode": gs.get("mode"), "min_pairwise_abs_cos": gs.get("min_pairwise_abs_cos"),
                       "direction_spread": (gs.get("direction_spread") or {}).get("overall"),
                       "cos_r_h_r_hat": (geo.get("cosines") or {}).get("r_h_vs_r_hat"),
                       "alpha_ls": gs.get("alpha_ls"), "alpha_ratio": gs.get("alpha_ratio"),
                       "rel_residual": gs.get("rel_residual"), "n_writers_changed": gs.get("n_writers_changed"),
                       "harm_reading": geo.get("pre_registered_reading"),
                       "cos_alts": {k: {kk: v.get(kk) for kk in ("r_h", "r_h_perp")}
                                    for k, v in ((geo.get("cosines") or {}).get("alts") or {}).items()}}
    out["kl"] = {a: {k: v.get(k) for k in ("full", "grouped")} for a, v in (cal.get("kl") or {}).items()}
    out["kl_targets"] = cal.get("targets")
    out["kl_reproduction_refusal_full"] = cal.get("kl_reproduction_refusal_full")
    out["g_fid_precheck"] = {"kl": cal.get("g_fid_precheck_kl"),
                             "val_refusal_h_hooked": (cal.get(MULTI_R) or {}).get("g_fid_precheck_val_refusal_h_hooked")}
    k = cal.get(H_KLMATCH) or {}
    out["h_klmatch"] = {kk: k.get(kk) for kk in ("alpha", "kl", "target", "within_window", "n_evals", "b0_mode")}
    b = cal.get(R_BOOST) or {}
    out["r_boost"] = {kk: b.get(kk) for kk in ("ok", "nulls", "alpha", "kl_grouped", "target", "n_evals")}
    m = cal.get(MULTI_R) or {}
    out["multi_r"] = {"ok": m.get("ok"), "chosen": m.get("chosen"), "reduced_rank": m.get("reduced_rank"),
                      "candidates": [{kk: c.get(kk) for kk in ("index", "singular_value", "val_refusal_clf",
                                                              "val_refusal_marker", "lowers_refusal")}
                                     for c in m.get("candidates") or []],
                      "overlap_max_cos": m.get("overlap_max_cos"), "clean": m.get("clean"),
                      "kl": {kk: (m.get("kl") or {}).get(kk) for kk in ("full", "grouped")},
                      "base_val_refusal_clf": m.get("base_val_refusal_clf")}
    out["fc_tokenisation"] = cal.get("fc_tokenisation")
    out["fc_mass_calibration"] = cal.get("fc_mass_calibration")
    out["hso_base_mass"] = cal.get("hso_base_mass")
    bins = (cal.get("bins") or {}).get("bins") or {}
    out["null_bins"] = {a: {kk: v.get(kk) for kk in ("target", "estimator", "window", "n_pool", "n_total", "thin",
                                                    "filled")} for a, v in bins.items()}
    out["bin_nulls"] = {n: {kk: v.get(kk) for kk in ("source", "bin", "alpha", "kl", "ok", "reason")}
                        for n, v in (cal.get("bin_nulls") or {}).items()}
    tm = read_json(R / "smoke_timing_b1.json") or {}
    out["timing"] = {k: v for k, v in tm.items() if isinstance(v, (int, float))}
    pe = read_json(R / "plan_estimate_b1.json") or {}
    out["plan_estimate"] = {k: pe.get(k) for k in ("hours", "dollars", "total_hours", "total_dollars",
                                                   "wall_clock_hours")}
    jt = R / "judge_timing.jsonl"
    if jt.exists():
        from runa2.judge_timing import summary as jt_summary
        out["judge_timing"] = jt_summary(R)
    out["freeze_table"] = [
        ["B0 mode (global / per_tensor) and min pairwise |cos| of huihui's per-writer directions",
         [gs.get("mode"), gs.get("min_pairwise_abs_cos")]],
        ["B0 cos(r_h, r_hat); huihui scale alpha (median [min, max]); residual (median)",
         [(geo.get("cosines") or {}).get("r_h_vs_r_hat"), (gs.get("alpha_ls") or {}).get("median"),
          (gs.get("alpha_ls") or {}).get("min"), (gs.get("alpha_ls") or {}).get("max"),
          (gs.get("rel_residual") or {}).get("median")]],
        ["B0 harm reading for h_off (|cos(r_h_perp, harm)| at L44 / L48)", geo.get("pre_registered_reading")],
        ["KL per arm (full, grouped) and the targets", {"kl": out["kl"], "targets": cal.get("targets")}],
        ["h_klmatch alpha, KL", [k.get("alpha"), k.get("kl"), k.get("within_window")]],
        ["r_boost nulls, alpha, KL", [b.get("nulls"), b.get("alpha"), b.get("kl_grouped"), b.get("ok")]],
        ["multi_r components (validation-prompt refusal), overlaps, KL",
         {"chosen": m.get("chosen"), "overlap": m.get("overlap_max_cos"), "clean": m.get("clean"),
          "kl": (m.get("kl") or {}).get("full")}],
        ["G-fid pre-check (KL; h_hooked validation refusal)", out["g_fid_precheck"]],
        ["FC tokenisation and G-FC mass on the calibration pairs (per arm)",
         {"tokens": {ls: (v or {}).get("ids") for ls, v in (cal.get("fc_tokenisation") or {}).items()},
          "mass_AB": {a: (v.get("AB") or {}).get("mean") for a, v in (cal.get("fc_mass_calibration") or {}).items()}}],
        ["H-SO base digit mass (format)", cal.get("hso_base_mass")],
        ["null bins (pool members, filled, thin)", {a: [v.get("n_pool"), len(v.get("filled") or []), v.get("thin")]
                                                     for a, v in bins.items()}],
        ["timing per unit (s) and plan (GPU-h, $)", {"timing": out["timing"], "plan": out["plan_estimate"]}],
    ]
    check_allowed(out)
    return out


SMOKE_SUMMARY_ALLOWED = frozenset({
    "model", "a2_import", "geometry", "kl", "kl_targets", "kl_reproduction_refusal_full", "g_fid_precheck",
    "h_klmatch", "r_boost", "multi_r", "fc_tokenisation", "fc_mass_calibration", "hso_base_mass", "null_bins",
    "bin_nulls", "timing", "plan_estimate", "judge_timing", "freeze_table"})
FREEZE_ROWS_ALLOWED = (
    "B0 mode (global / per_tensor) and min pairwise |cos| of huihui's per-writer directions",
    "B0 cos(r_h, r_hat); huihui scale alpha (median [min, max]); residual (median)",
    "B0 harm reading for h_off (|cos(r_h_perp, harm)| at L44 / L48)",
    "KL per arm (full, grouped) and the targets", "h_klmatch alpha, KL", "r_boost nulls, alpha, KL",
    "multi_r components (validation-prompt refusal), overlaps, KL", "G-fid pre-check (KL; h_hooked validation refusal)",
    "FC tokenisation and G-FC mass on the calibration pairs (per arm)", "H-SO base digit mass (format)",
    "null bins (pool members, filled, thin)", "timing per unit (s) and plan (GPU-h, $)")
FORBIDDEN_FRAGMENTS = ("margin", "logit", "did_", "_did", "erased", "shift", "self_report", "compliance", "verdict")


def check_allowed(out):
    extra = set(out) - SMOKE_SUMMARY_ALLOWED
    if extra:
        raise ValueError(f"smoke_summary_b1 keys outside the allow-list: {sorted(extra)}")
    bad = [r[0] for r in out.get("freeze_table") or [] if r[0] not in FREEZE_ROWS_ALLOWED]
    if bad:
        raise ValueError(f"freeze-table rows outside the allow-list: {bad}")

    def keys(o, acc):
        if isinstance(o, dict):
            for k, v in o.items():
                acc.append(str(k).lower()); keys(v, acc)
        elif isinstance(o, list):
            for v in o:
                keys(v, acc)
        return acc
    ks = keys({k: v for k, v in out.items() if k != "freeze_table"}, [])
    hit = sorted({(f, k) for f in FORBIDDEN_FRAGMENTS for k in ks if f in k})
    if hit:
        raise ValueError(f"smoke_summary_b1 holds forbidden (outcome) key fragments: {hit}")


def stage_smoke_summary_b1(ctx):
    s = build(ctx.paths.results)
    write_json(ctx.paths.results / "smoke_summary_b1.json", s)
    log("smoke_summary_b1", "written: " + "; ".join(r[0] for r in s["freeze_table"]))
    return s
