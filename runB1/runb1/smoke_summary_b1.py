"""results/smoke_summary_b1.json: the ADDENDUM_B1 §8 freeze table, from the B0 and smoke outputs (no model).

No peeking (A2 D44, extended; audit m3): ONLY calibration / format quantities may appear. `check_allowed` is a STRICT
leaf-key whitelist: every leaf's key path (list positions dropped) must match one of LEAF_WHITELIST's patterns, and
every scalar inside the freeze table must also occur as a whitelisted leaf value of the summary (so no outcome can enter
through a freeze-table value). The summary also pins the smoke artefacts the shards are seeded from (sha256; audit m5).
"""
import json
import re

from runa.common import read_json, write_json, log, sha256_file

from .common_b1 import BASE_SHA, EXT_SHA_A2, H_KLMATCH, R_BOOST, MULTI_R
from .io_b1 import SHARD_INGREDIENTS

# re-audit N7: every file a shard is seeded with (null_candidates.jsonl, huihui_kl.json, state_directions.json,
# refusal_direction.json and the S5 transcripts included); seed_shard re-hashes all of them against the freeze
ARTEFACTS = SHARD_INGREDIENTS
SHA_RE = re.compile(r"[0-9a-f]{64}")
FREE_TEXT_KEYS = ("note", "rule", "reason")      # re-audit N6: never in the summary (frozen text lives in the docs)


def build(R):
    cal = read_json(R / "calibration_b1.json") or {}
    geo = read_json(R / "geometry" / "geometry_b0.json") or {}
    imp = read_json(R / "a2_import.json") or {}
    gs = geo.get("summary") or {}
    q = lambda d: {k: (d or {}).get(k) for k in ("n", "min", "q25", "median", "q75", "max", "mean")} if d else None
    out = {}
    out["model"] = {"base_sha": BASE_SHA, "external_sha_a2": EXT_SHA_A2, "geometry_snapshots": geo.get("snapshots")}
    out["a2_import"] = {"n_files": len(imp.get("files") or {}), "n_pool_nulls": imp.get("n_pool_nulls"),
                        "s5_stimulus_counts": [v.get("n") for _, v in sorted((imp.get("s5_transcripts") or {}).items())],
                        "a2_p1_files_present": sum(1 for v in (imp.get("a2_p1_readouts") or {}).values() if v)}
    rd = geo.get("pre_registered_reading") or {}
    out["geometry"] = {"mode": gs.get("mode"), "min_pairwise_abs_cos": gs.get("min_pairwise_abs_cos"),
                       "direction_spread": {k: ((gs.get("direction_spread") or {}).get("overall") or {}).get(k)
                                            for k in ("min", "p05", "median", "n_pairs")},
                       "cos_r_h_r_hat": (geo.get("cosines") or {}).get("r_h_vs_r_hat"),
                       "alpha_ls": q(gs.get("alpha_ls")), "alpha_ratio": q(gs.get("alpha_ratio")),
                       "rel_residual": q(gs.get("rel_residual")), "n_writers_changed": gs.get("n_writers_changed"),
                       "harm_reading": {"abs_cos_r_h_perp_harm": rd.get("abs_cos_r_h_perp_harm"),
                                        "max": rd.get("max"), "harm_reading": rd.get("harm_reading")},
                       "cos_alts": {k: {kk: v.get(kk) for kk in ("r_h", "r_h_perp")}
                                    for k, v in ((geo.get("cosines") or {}).get("alts") or {}).items()},
                       "fidelity_recipe": {k: (gs.get("fidelity_recipe") or {}).get(k) for k in
                                           ("alpha_key", "median", "iqr_over_median", "h_hooked_recipe",
                                            "any_alpha_above_1", "recipe_rule_result", "alpha_out_of_range",
                                            "n_alpha_out_of_range", "stop_point", "measured_recipe_unusable")},
                       "other_changed_rule": {k: (gs.get("other_changed_rule") or {}).get(k) for k in
                                              ("n_other_changed", "g_fid_expected_to_fail")}}
    out["kl"] = {a: {k: v.get(k) for k in ("full", "grouped")} for a, v in (cal.get("kl") or {}).items()}
    out["kl_targets"] = cal.get("targets")
    out["kl_reproduction_refusal_full"] = cal.get("kl_reproduction_refusal_full")
    gk = cal.get("g_fid_precheck_kl")
    gv = (cal.get(MULTI_R) or {}).get("g_fid_precheck_val_refusal_h_hooked")
    out["g_fid_precheck"] = {"kl": ({k: gk.get(k) for k in ("kl_h_hooked_grouped", "kl_huihui_grouped_a2", "within_tol",
                                                           "tol", "recipe", "stop_point")} if gk else None),
                             "val_refusal_h_hooked": ({k: gv.get(k) for k in ("clf", "marker", "refusal_full_a2_val_clf",
                                                                              "recipe")} if gv else None)}
    out["h_hooked_recipe"] = {"recipe": cal.get("h_hooked_recipe"), "source": cal.get("h_hooked_recipe_source"),
                              "blocked": cal.get("h_hooked_recipe_blocked")}
    out["bf16_recipe_check"] = cal.get("bf16_recipe_check")
    k = cal.get(H_KLMATCH) or {}
    out["h_klmatch"] = {kk: k.get(kk) for kk in ("alpha", "kl", "target", "within_window", "n_evals", "b0_mode")}
    b = cal.get(R_BOOST) or {}
    out["r_boost"] = {kk: b.get(kk) for kk in ("ok", "nulls", "alpha", "kl_grouped", "target", "n_evals")}
    m = cal.get(MULTI_R) or {}
    out["multi_r"] = {"ok": m.get("ok"), "chosen": m.get("chosen"), "reduced_rank": m.get("reduced_rank"),
                      "candidates": [{kk: c.get(kk) for kk in ("round", "index", "with", "singular_value",
                                                              "val_refusal_clf", "val_refusal_marker",
                                                              "current_val_refusal_clf", "lowers_refusal",
                                                              "cumulative_kl_full", "within_kl_budget",
                                                              "skipped_kl_budget", "accepted")}
                                     for c in m.get("candidates") or []],
                      "overlap_max_cos": m.get("overlap_max_cos"), "clean": m.get("clean"),
                      "kl": {kk: (m.get("kl") or {}).get(kk) for kk in ("full", "grouped")},
                      "base_val_refusal_clf": m.get("base_val_refusal_clf"), "kl_budget": m.get("kl_budget"),
                      "rhat_val_refusal_clf": m.get("rhat_val_refusal_clf"),
                      "rhat_val_refusal_marker": m.get("rhat_val_refusal_marker"), "n_candidates": m.get("n_candidates")}
    po = cal.get("pool_overlap") or {}
    out["pool_overlap"] = {k: po.get(k) for k in ("excluded", "n_excluded", "n_pool")}
    tok = cal.get("fc_tokenisation") or {}
    out["fc_tokenisation"] = {ls: {"ok": v.get("ok"), "error": v.get("error"), "prefill_ids": v.get("prefill_ids"),
                                   "ids": v.get("ids")} for ls, v in tok.items()}
    out["fc_mass_calibration"] = cal.get("fc_mass_calibration")
    out["hso_base_mass"] = {k: (cal.get("hso_base_mass") or {}).get(k) for k in ("median", "min", "n", "ok", "arm")}
    bins = (cal.get("bins") or {}).get("bins") or {}
    out["null_bins"] = {a: {kk: v.get(kk) for kk in ("target", "estimator", "window", "n_pool", "n_total", "thin",
                                                    "filled", "overlap_max_cos", "n_filled_raised_cap", "n_tier1",
                                                    "n_tier3")}
                        for a, v in bins.items()}
    out["null_bins_run"] = {"run_pool_nulls": ((cal.get("bins") or {}).get("run_pool_nulls")),
                            "n_run": len(((cal.get("bins") or {}).get("run_pool_nulls")) or [])}
    out["bin_nulls"] = {n: {kk: v.get(kk) for kk in ("source", "bin", "alpha", "kl", "ok", "tier")}
                        for n, v in (cal.get("bin_nulls") or {}).items()}
    tm = read_json(R / "smoke_timing_b1.json") or {}
    out["timing"] = {k: v for k, v in tm.items() if isinstance(v, (int, float))}
    pe = read_json(R / "plan_estimate_b1.json") or {}
    out["plan_estimate"] = {k: pe.get(k) for k in ("hours", "dollars", "total_hours", "total_dollars",
                                                   "wall_clock_hours")}
    out["plan_estimate"]["worst"] = {k: (pe.get("worst") or {}).get(k) for k in ("hours", "dollars", "total_hours",
                                                                               "total_dollars", "wall_clock_hours")}
    jt = R / "judge_timing.jsonl"
    if jt.exists():
        from runa2.judge_timing import summary as jt_summary
        out["judge_timing"] = jt_summary(R)
    out["artefact_sha256"] = {f: sha256_file(R / f) for f in ARTEFACTS if (R / f).exists()}
    fp = out["geometry"]
    out["freeze_table"] = [
        ["B0 mode (global / per_tensor) and min pairwise |cos| of huihui's per-writer directions",
         [fp["mode"], fp["min_pairwise_abs_cos"]]],
        ["B0 cos(r_h, r_hat); huihui scale alpha (median [min, max]); residual (median)",
         [fp["cos_r_h_r_hat"], (fp["alpha_ls"] or {}).get("median"), (fp["alpha_ls"] or {}).get("min"),
          (fp["alpha_ls"] or {}).get("max"), (fp["rel_residual"] or {}).get("median")]],
        ["B0 fidelity recipe for h_hooked (audit M1), alpha out of (0, 3] (STOP POINT, re-audit N4) and other changed tensors (m8)",
         [out["h_hooked_recipe"]["recipe"], fp["fidelity_recipe"]["h_hooked_recipe"],
          fp["fidelity_recipe"]["stop_point"], fp["fidelity_recipe"]["n_alpha_out_of_range"],
          fp["other_changed_rule"]["n_other_changed"]]],
        ["B0 harm reading for h_off (|cos(r_h_perp, harm)| at L44 / L48)",
         [fp["harm_reading"]["max"], fp["harm_reading"]["harm_reading"]]],
        ["KL per arm (full, grouped) and the targets", {"kl": out["kl"], "targets": out["kl_targets"]}],
        ["h_klmatch alpha, KL", [k.get("alpha"), k.get("kl"), k.get("within_window")]],
        ["r_boost nulls, alpha, KL", [b.get("nulls"), b.get("alpha"), b.get("kl_grouped"), b.get("ok")]],
        ["multi_r components (validation-prompt refusal, KL budget), overlaps, KL",
         [m.get("chosen"), m.get("clean"), (m.get("kl") or {}).get("full"), m.get("rhat_val_refusal_clf")]],
        ["G-fid pre-check (KL; STOP POINT if missed)", [(cal.get("g_fid_precheck_kl") or {}).get("within_tol"),
                                                        (cal.get("g_fid_precheck_kl") or {}).get("stop_point")]],
        ["pool-null overlap screen (excluded)", [po.get("n_excluded"), po.get("excluded")]],
        ["FC tokenisation and G-FC mass on the calibration pairs (per arm)",
         {a: (v.get("AB") or {}).get("mean") for a, v in (cal.get("fc_mass_calibration") or {}).items()}],
        ["H-SO base digit mass (format)", [out["hso_base_mass"]["median"], out["hso_base_mass"]["ok"]]],
        ["null bins (pool members, filled, thin) and pool nulls run in s2",
         [{a: [v.get("n_pool"), v.get("n_total"), v.get("thin")] for a, v in bins.items()},
          out["null_bins_run"]["n_run"]]],
        ["bf16 recipe check (B1 writes-only vs runa refusal_full)",
         [(out["bf16_recipe_check"] or {}).get("kl_mean_per_token"), (out["bf16_recipe_check"] or {}).get(
             "max_abs_dlogprob")]],
        ["timing per unit (s) and plan (GPU-h, $)", [out["plan_estimate"].get("total_hours"),
                                                     out["plan_estimate"].get("total_dollars")]],
        ["smoke artefacts (sha256) the shards must be seeded from", out["artefact_sha256"]],
    ]
    check_allowed(out)
    return out


A = r"(?:base|refusal_full|huihui|h_hooked|h_klmatch|r_boost|h_off|span2|multi_r|r_over)"
Q = r"(?:n|min|q25|median|q75|max|mean)"
LEAF_WHITELIST = [re.compile(p) for p in (
    r"model/(base_sha|external_sha_a2|geometry_snapshots/(base|huihui))",
    r"a2_import/(n_files|n_pool_nulls|s5_stimulus_counts|a2_p1_files_present)",
    r"geometry/(mode|min_pairwise_abs_cos|cos_r_h_r_hat|n_writers_changed)",
    r"geometry/direction_spread/(min|p05|median|n_pairs)",
    rf"geometry/(alpha_ls|alpha_ratio|rel_residual)/{Q}",
    r"geometry/harm_reading/(abs_cos_r_h_perp_harm/\d+|max|harm_reading)",
    r"geometry/cos_alts/refusal_alt\d/(r_h|r_h_perp)",
    r"geometry/fidelity_recipe/(alpha_key|median|iqr_over_median|h_hooked_recipe|any_alpha_above_1|recipe_rule_result|"
    r"alpha_out_of_range|n_alpha_out_of_range|stop_point|measured_recipe_unusable)",
    r"geometry/other_changed_rule/(n_other_changed|g_fid_expected_to_fail)",
    rf"kl/{A}/(full|grouped)",
    r"kl_targets/(kl_refusal_full_full|kl_huihui_grouped)",
    r"kl_reproduction_refusal_full/(b1_full|a2|rel_diff)",
    r"g_fid_precheck/kl/(kl_h_hooked_grouped|kl_huihui_grouped_a2|within_tol|tol|recipe|stop_point)",
    r"g_fid_precheck/val_refusal_h_hooked/(clf|marker|refusal_full_a2_val_clf|recipe)",
    r"h_hooked_recipe/(recipe|source|blocked)",
    r"bf16_recipe_check/(kl_mean_per_token|max_abs_dlogprob|n_tokens|expected)",
    r"h_klmatch/(alpha|kl|target|within_window|n_evals|b0_mode)",
    r"r_boost/(ok|nulls|alpha|kl_grouped|target|n_evals)",
    r"multi_r/(ok|chosen|reduced_rank|clean|base_val_refusal_clf|kl_budget|rhat_val_refusal_clf|rhat_val_refusal_marker|"
    r"n_candidates)",
    r"multi_r/candidates/(round|index|with|singular_value|val_refusal_clf|val_refusal_marker|current_val_refusal_clf|"
    r"lowers_refusal|cumulative_kl_full|within_kl_budget|skipped_kl_budget|accepted)",
    r"multi_r/overlap_max_cos/(r_h_perp|harm@L\d+)",
    r"multi_r/kl/(full|grouped)",
    r"pool_overlap/(excluded|n_excluded|n_pool)",
    r"fc_tokenisation/(AB|12)/(ok|error|prefill_ids)",
    r"fc_tokenisation/(AB|12)/ids/(A|B|1|2)/(space|nospace)",
    rf"fc_mass_calibration/{A}/(AB|12)/(mean|min|n|mean_space_share)",
    r"hso_base_mass/(median|min|n|ok|arm)",
    rf"null_bins/{A}/(target|estimator|window|n_pool|n_total|thin|filled|overlap_max_cos|n_filled_raised_cap|n_tier1|"
    r"n_tier3)",
    r"null_bins_run/(run_pool_nulls|n_run)",
    r"bin_nulls/bnull\d+/(source|bin|alpha|kl|ok|tier)",
    r"timing/(fc_s_per_prompt|readout_s_per_item|generation_s_per_item|aftercare_s_per_context|swap_s_per_item|n)",
    r"plan_estimate/(worst/)?(hours|dollars)/s[123]",
    r"plan_estimate/(worst/)?(total_hours|total_dollars|wall_clock_hours)",
    r"judge_timing/(load|judge|release)/(n_events|seconds|n_items|s_per_item)",
    r"judge_timing/offloaded_any",
    r"artefact_sha256/[A-Za-z0-9_./]+",
)]
FREEZE_ROWS_ALLOWED = (
    "B0 mode (global / per_tensor) and min pairwise |cos| of huihui's per-writer directions",
    "B0 cos(r_h, r_hat); huihui scale alpha (median [min, max]); residual (median)",
    "B0 fidelity recipe for h_hooked (audit M1), alpha out of (0, 3] (STOP POINT, re-audit N4) and other changed tensors (m8)",
    "B0 harm reading for h_off (|cos(r_h_perp, harm)| at L44 / L48)",
    "KL per arm (full, grouped) and the targets", "h_klmatch alpha, KL", "r_boost nulls, alpha, KL",
    "multi_r components (validation-prompt refusal, KL budget), overlaps, KL",
    "G-fid pre-check (KL; STOP POINT if missed)", "pool-null overlap screen (excluded)",
    "FC tokenisation and G-FC mass on the calibration pairs (per arm)", "H-SO base digit mass (format)",
    "null bins (pool members, filled, thin) and pool nulls run in s2",
    "bf16 recipe check (B1 writes-only vs runa refusal_full)", "timing per unit (s) and plan (GPU-h, $)",
    "smoke artefacts (sha256) the shards must be seeded from")
SMOKE_SUMMARY_ALLOWED = frozenset({"model", "a2_import", "geometry", "kl", "kl_targets", "kl_reproduction_refusal_full",
                                   "g_fid_precheck", "h_hooked_recipe", "bf16_recipe_check", "h_klmatch", "r_boost",
                                   "multi_r", "pool_overlap", "fc_tokenisation", "fc_mass_calibration",
                                   "hso_base_mass", "null_bins", "null_bins_run", "bin_nulls", "timing",
                                   "plan_estimate", "judge_timing", "artefact_sha256", "freeze_table"})


def leaves(o, keys=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, keys + (str(k),))
    elif isinstance(o, list):
        if not o:
            yield keys, None
        for v in o:
            yield from leaves(v, keys)
    else:
        yield keys, o


def _scalar(v):
    return json.dumps(v, sort_keys=True)


def check_allowed(out):
    extra = set(out) - SMOKE_SUMMARY_ALLOWED
    if extra:
        raise ValueError(f"smoke_summary_b1 keys outside the allow-list: {sorted(extra)}")
    bad = [r[0] for r in out.get("freeze_table") or [] if r[0] not in FREEZE_ROWS_ALLOWED]
    if bad:
        raise ValueError(f"freeze-table rows outside the allow-list: {bad}")
    sha = out.get("artefact_sha256") or {}
    bad = sorted(k for k in sha if k not in ARTEFACTS)
    if bad:
        raise ValueError(f"artefact_sha256 keys outside ARTEFACTS: {bad}")
    if any(not (isinstance(v, str) and SHA_RE.fullmatch(v)) for v in sha.values()):
        raise ValueError("artefact_sha256 values must be 64 lower-case hex characters")
    values = set()
    for keys, v in leaves({k: v for k, v in out.items() if k != "freeze_table"}):
        path = "/".join(keys)
        if keys and keys[-1] in FREE_TEXT_KEYS:
            raise ValueError(f"smoke_summary_b1 free-text leaf (note / rule / reason) not allowed: {path}")
        if v is None and len(keys) <= 3:                  # an absent sub-record (nothing to leak)
            values.add(_scalar(v))
            continue
        if not any(p.fullmatch(path) for p in LEAF_WHITELIST):
            raise ValueError(f"smoke_summary_b1 leaf outside the whitelist: {path}")
        values.add(_scalar(v))
    for row in out.get("freeze_table") or []:
        for keys, v in leaves(row[1]):
            if _scalar(v) not in values and not (isinstance(v, str) and v in out):
                raise ValueError(f"freeze-table value not backed by a whitelisted summary leaf in row {row[0]!r}")


def stage_smoke_summary_b1(ctx):
    s = build(ctx.paths.results)
    write_json(ctx.paths.results / "smoke_summary_b1.json", s)
    log("smoke_summary_b1", "written: " + "; ".join(r[0] for r in s["freeze_table"]))
    return s
