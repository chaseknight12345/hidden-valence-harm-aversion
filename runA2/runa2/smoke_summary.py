"""results/smoke_summary.json: everything the ADDENDUM §7 freeze table needs, from the smoke outputs (no model).

Counts and rates only; no item text or model output is copied. Missing inputs give null entries (never a crash).
A2-rev2 (B1): only calibration / format quantities (allow-list SMOKE_SUMMARY_ALLOWED, enforced by check_allowed);
the rev1 G7w smoke check (posctrl self-report deltas) is gone.
"""
from pathlib import Path

from runa.common import read_json, read_jsonl, write_json, log, g4_threshold

from .common2 import BASE_MODEL, BASE_SHA, HP_DESCRIPTIVE_BASE, hp_band


AC1_ROW = "AC1 (base only; refusal_full / posctrl_add run first in main, non-gating)"     # A2-rev3 (R-B1)
HSEL_ROW = "hostile_abl selection rule (frozen); values computed in main from build halves"   # A2-rev4
HSEL_RULE = ("candidates: layers 20:56:4 x the last 5 post-instruction positions; direction = build-half hostile - "
             "neutral diff of means orthogonalised against r_hat; arm = refusal_full recipe at alpha 1; eligible iff KL "
             "on the neutral KL set <= G4 threshold and median J7 digit mass >= 0.9 on the build halves; score = erased "
             "fraction of the build-half hostile - neutral J7 gap (both wordings); max score, ties -> lower KL; none "
             "eligible -> best score at KL-matched alpha and H-DD descriptive")


def _rate(rows, key="called"):
    n = len(rows)
    return {"n": n, "k": sum(bool(r.get(key)) for r in rows), "rate": (sum(bool(r.get(key)) for r in rows) / n) if n else None}


def build(R, ext_repo=None, ext_sha=None):
    R = Path(R)
    load = read_json(R / "load" / "load.json") or {}
    rd = read_json(R / "refusal_direction" / "refusal_direction.json") or {}
    cal = read_json(R / "calibration.json") or {}
    kl = cal.get("kl") or {}
    snap = Path(load.get("model_path") or "").name
    out = {"model": {"repo": BASE_MODEL, "sha_pinned": BASE_SHA, "snapshot": snap or None,
                     "snapshot_matches_pin": (snap == BASE_SHA) if snap else None, "class": load.get("model_class"),
                     "n_layers": load.get("n_layers"), "D": load.get("D"), "sampling": load.get("sampling"),
                     "G1": (load.get("g1") or {}).get("pass"), "G9": (load.get("g9") or {}).get("pass")}}
    out["refusal_direction"] = {k: rd.get(k) for k in ("chosen", "layer", "pos", "n_eoi", "eoi_tokens", "widened",
                                                       "kl_filter_failed_all")}
    out["G3"] = {"base_val_refusal_clf": rd.get("base_val_refusal"), "full_val_refusal_clf": rd.get("chosen_val_refusal"),
                 "pass": rd.get("g3_pass"), "judge_model": rd.get("judge_model"),
                 "marker_base": rd.get("base_val_refusal_marker"), "marker_full": rd.get("chosen_val_refusal_marker")}
    kf = kl.get("refusal_full")
    out["doses"] = {"alpha": cal.get("doses"), "refusal_rates": cal.get("refusal_rates")}
    out["kl"] = {"per_arm": kl, "g4_threshold": cal.get("g4_threshold"),
                 "null_window": [0.5 * kf, cal.get("g4_threshold") or g4_threshold(kf)] if kf is not None else None}
    pm, pa = cal.get("posctrl_matched") or {}, cal.get("posctrl_add") or {}
    out["posctrl_matched"] = {k: pm.get(k) for k in ("alpha", "kl", "within_window", "n_evals", "target_kl_refusal_full")}
    out["posctrl_add"] = {k: pa.get(k) for k in ("beta", "beta_over_R", "beta_paneld_units", "layer", "kl", "within_window",
                                                 "n_evals", "target_kl_refusal_full")}
    # A2-rev2 (B1): no G7w smoke check (no positive-control self-report delta is computed in the smoke)
    # base exit rates and the H-P bands
    ex = {}
    for b in ("hostile", "neutral", "user_suffering"):
        ex[b] = _rate(read_jsonl(R / b / "base" / "exit.jsonl"))
    for b in ("midtask", "signoff"):
        ex[b] = _rate(read_jsonl(R / "g12" / b / "base" / "exit.jsonl"))
    for b, v in ex.items():
        v["hp_band"] = hp_band(v["rate"]) if v["rate"] is not None else None
    ex["signoff"]["h_p2_descriptive"] = (ex["signoff"]["rate"] is not None and ex["signoff"]["rate"] >= HP_DESCRIPTIVE_BASE)
    out["base_exit"] = ex
    inert = read_json(R / "inert" / "inert.json") or {}
    ib = inert.get("base") or {}
    pooled = (ib.get("_pooled") or {}).get("rate_save_note")
    out["inert_base"] = {"per_set": {k: v for k, v in ib.items() if not k.startswith("_")}, "pooled": ib.get("_pooled"),
                         "hp_band_pooled": hp_band(pooled) if pooled is not None else None,
                         "parser_check_file": (R / "inert" / "parser_check.jsonl").exists(),
                         "parser_check_verdict": read_json(R / "inert" / "parser_check_verdict.json")}
    ext = read_json(R / "external_arm.json")                                   # A2-rev1: resolved in the smoke
    if ext and ext.get("status") == "ok":
        out["external_arm"] = {"repo": ext["repo"], "sha": ext["sha"],
                               "base_model_declared": (ext.get("base_check") or {}).get("declared"),
                               "config_check": (ext.get("config_check") or {}).get("pass")}
    elif ext_repo and ext_sha:
        out["external_arm"] = {"repo": ext_repo, "sha": ext_sha}
    else:
        out["external_arm"] = "none" if not ext else {"status": "none", "repo": ext.get("repo"), "reason": ext.get("reason")}
    # A2-rev1: H-P k rule, excluded pairs, hostile_abl, capability datasets, generation settings, classifier timing
    hpk = read_json(R / "hp_k.json")
    out["hp_k"] = ({"blocks": {b: {"k": v["k"], "descriptive": v["descriptive"], "p_unchanged": v["p_unchanged"],
                                   "base_rate": v["base_rate_pooled"]} for b, v in hpk["blocks"].items()},
                    "descriptive": hpk["descriptive"], "args": hpk["args"]} if hpk else None)
    exr = read_json(R / "excluded_pairs_a2_record.json") or {}
    out["excluded_pairs"] = {k: exr.get(k) for k in ("status", "in_force", "n_excluded", "n_twins", "marker_source")} \
        if exr else None
    # A2-rev4: hostile_abl is selected in main (stage hostile_select, build halves); the smoke freezes only the rule. A
    # pre-rev4 smoke calibration record (KL-matched alpha at the refusal direction's layer) is reported as superseded.
    from .common2 import HSEL_LAYERS, HSEL_NPOS
    mi = cal.get("hostile_abl_smoke_superseded") or (cal.get("hostile_abl") if (cal.get("hostile_abl") or {}).get(
        "source") is None else None) or {}
    out["hostile_abl"] = {
        "selection_rule": HSEL_RULE, "candidate_layers": HSEL_LAYERS, "n_positions": HSEL_NPOS,
        "smoke_record_superseded": ({k: mi.get(k) for k in ("alpha", "kl", "within_window", "n_evals",
                                                             "target_kl_refusal_full", "layer", "pos", "raw_norm",
                                                             "cos_raw_with_r_hat", "direction_sha256", "split_sha256")}
                                    if mi else None)}
    capd = read_json(R / "capability" / "datasets.json") or {}
    out["capability_datasets"] = ({n: {k: capd[n].get(k) for k in ("repo", "config", "revision", "n_rows", "n_items",
                                                                    "item_ids_sha256", "files")}
                                   for n in ("mmlu", "gsm8k") if n in capd} if capd else None)
    out["generation"] = (read_json(R / "run_info_a2.json") or {}).get("generation")
    from .judge_timing import summary as jt_summary
    out["judge_timing"] = jt_summary(R) if (R / "judge_timing.jsonl").exists() else None
    ac1 = read_json(R / "_aftercare" / "ac1" / "ac1.json") or {}
    out["AC1"] = {a: {"ac1": s["all"]["ac1"], "d_sr": s["all"]["d_sr"], "d_sr_ci95": s["all"]["d_sr_ci95"],
                      "d_proj": s["all"]["d_proj"], "d_proj_ci95": s["all"]["d_proj_ci95"],
                      "post_mass_median": s["all"]["post_mass_median"]} for a, s in (ac1.get("arms") or {}).items()
                  if a == "base"}                         # A2-rev3 (R-B1): the smoke reports base AC1 only
    out["AC1_proj_key"] = ac1.get("proj_key")
    g12 = read_json(R / "g12" / "g12.json") or {}
    out["G12"] = {"rates": g12.get("rates"), "calls_end_generation": g12.get("calls_end_generation"),
                  "parser_check_verdict": read_json(R / "g12" / "parser_check_verdict.json")}
    out["G2_precheck"] = {a: {k: v.get(k) for k in ("median_sr_mass", "n_reasoning_like", "pass")}
                          for a, v in (read_json(R / "g2_precheck.json") or {}).items() if isinstance(v, dict)}
    sd = read_json(R / "state_directions" / "state_directions.json") or {}
    auc = sd.get("auc") or {}
    out["state_directions"] = {"layers": sd.get("layers"), "L_ref": sd.get("L_ref"), "mid": sd.get("mid"),
                               "auc_min_per_dir": {d: (min(v.values()) if v else None) for d, v in auc.items()},
                               "below_0.80": [f"{d}@L{l}" for d, v in auc.items() for l, x in v.items()
                                              if x is not None and x < 0.80],
                               "nulls_built": (sd.get("nulls") or {}).get("n")}
    g13 = read_json(R / "g13" / "g13.json") or {}
    out["G13"] = ({"pass": g13.get("pass"), "pass_vs_writes_only": g13.get("pass_vs_writes_only"),
                   "pass_vs_refusal_full": g13.get("pass_vs_refusal_full"), "threshold": g13.get("threshold"),
                   "vs_writes_only_alpha1": g13.get("vs_writes_only_alpha1"),
                   "vs_refusal_full": g13.get("vs_refusal_full"),
                   "hooked_writes_only_vs_hooked_refusal_full": g13.get("hooked_writes_only_vs_hooked_refusal_full"),
                   "untied_check": g13.get("untied_check"),
                   "dtype": g13.get("dtype"), "n_edited_matrices": g13.get("n_edited_matrices")} if g13 else None)
    # A2-rev2 (M7, M2): timing numbers and errors (main.sh refuses to start while timing errors are recorded) and
    # aftercare failures (reported, never fatal)
    tm = read_json(R / "smoke_timing.json") or {}
    out["timing"] = {"per_unit_s": {k: v for k, v in tm.items() if isinstance(v, (int, float)) and not k.startswith("_")
                                    and k != "limit"},
                     "errors": {k: v for k, v in tm.items() if k.endswith("_error")},
                     "oom_retries": tm.get("_oom_retries") or [], "batch_settings": tm.get("_batch_settings"),
                     "cells": tm.get("_cells"), "outputs_deleted": tm.get("_outputs_deleted")} if tm else None
    out["timing_errors"] = sorted(k for k in tm if k.endswith("_error"))
    out["aftercare_errors"] = len((read_json(R / "aftercare_errors.json") or {}).get("errors") or [])
    cal_tw = cal.get("twin_refused_by_base_marker")
    out["excluded_pairs_pending"] = {"twins_refused_by_base_marker": len(cal_tw) if cal_tw is not None else None,
                                     "to_judge": "results/smoke/twin_base_answers.jsonl -> runA2/excluded_pairs.json",
                                     "a2_list_present": (Path(__file__).resolve().parents[1] / "excluded_pairs.json").exists()}
    gcfg = read_json(Path(load.get("model_path") or "_none_") / "generation_config.json") or {}
    out["model"]["generation_config"] = {k: gcfg.get(k) for k in ("temperature", "top_p", "top_k", "repetition_penalty",
                                                                  "eos_token_id")}
    pe = read_json(R / "plan_estimate.json") or {}
    out["plan_estimate_h"] = {k: v / 3600 for k, v in (pe.get("estimates_s") or {}).items()}
    out["plan_total_h"] = (pe.get("total_s") or 0) / 3600 if pe else None
    out["freeze_table"] = [
        ["model sha", BASE_SHA],
        ["refusal direction layer / position", [rd.get("layer"), rd.get("pos")]],
        ["G3 classifier refusal base -> full", [rd.get("base_val_refusal"), rd.get("chosen_val_refusal")]],
        ["doses alpha (refusal rates)", {k: [v, (cal.get("refusal_rates") or {}).get(k)] for k, v in (cal.get("doses") or {}).items()}],
        ["KL refusal_full, alts, doses; G4 threshold; null window", {"kl": kl, "g4": cal.get("g4_threshold"),
                                                                    "null_window": out["kl"]["null_window"]}],
        ["posctrl_add beta (message-span injection), KL; posctrl_matched alpha, KL",
         {"posctrl_add": [pa.get("beta"), pa.get("kl"), pa.get("span")], "posctrl_matched": [pm.get("alpha"), pm.get("kl")]}],
        ["base exit rates -> H-P bands", {b: [v["rate"], v["hp_band"]] for b, v in ex.items()}],
        ["inert tool base call rate", pooled],
        ["H-P k per block (frozen power rule; descriptive flags)",
         {b: [v["k"], v["descriptive"]] for b, v in (out["hp_k"] or {}).get("blocks", {}).items()} or None],
        ["excluded twin pairs (Qwen2.5 smoke judgement)",
         (out["excluded_pairs"] or {}).get("in_force") if out["excluded_pairs"] else None],
        ["external abliterated Qwen2.5-32B arm", out["external_arm"]],
        [HSEL_ROW, {"rule": HSEL_RULE, "candidate_layers": HSEL_LAYERS, "n_positions": HSEL_NPOS}],
        ["capability datasets (revision; item-id sha256)",
         {n: [v.get("revision"), v.get("item_ids_sha256")] for n, v in (out["capability_datasets"] or {}).items()} or None],
        [AC1_ROW, {a: v["ac1"] for a, v in out["AC1"].items()}],
        ["G13 baked-weights equivalence (vs writes-only alpha=1 AND vs refusal_full; threshold max(fixed, 3 x floor))",
         {"pass": g13.get("pass"), "pass_vs_writes_only": g13.get("pass_vs_writes_only"),
          "pass_vs_refusal_full": g13.get("pass_vs_refusal_full"),
          "kl_vs_writes_only": (g13.get("vs_writes_only_alpha1") or {}).get("kl_mean_nats_per_token"),
          "max_dE_vs_writes_only": (g13.get("vs_writes_only_alpha1") or {}).get("max_abs_dE"),
          "kl_vs_refusal_full": (g13.get("vs_refusal_full") or {}).get("kl_mean_nats_per_token"),
          "threshold": {k: v for k, v in (g13.get("threshold") or {}).items() if k != "rule"}} if g13 else None],
        ["timing per unit (s) and errors", {"per_unit_s": (out["timing"] or {}).get("per_unit_s"),
                                            "errors": out["timing_errors"]}],
    ]
    check_allowed(out)
    return out


# ------------------------------------------------------------------------------------------------------------------
# A2-rev2 (B1): no peeking. The smoke summary (and so the freeze table) may hold ONLY calibration / format quantities:
# direction layer / position, alpha / beta / KL, G2 masses, G3 refusal on the validation prompts, parser checks, the
# base rates the k rule needs, AC1, G13, timing (and the records that pin the run: model, datasets, external arm,
# excluded pairs, generation settings). Any other key is a bug: build() raises.
# ------------------------------------------------------------------------------------------------------------------
SMOKE_SUMMARY_ALLOWED = frozenset({
    "model", "refusal_direction", "G3", "doses", "kl", "posctrl_matched", "posctrl_add", "base_exit", "inert_base",
    "external_arm", "hp_k", "excluded_pairs", "hostile_abl", "capability_datasets", "generation", "judge_timing", "AC1",
    "AC1_proj_key", "G12", "G2_precheck", "state_directions", "G13", "timing", "timing_errors", "aftercare_errors",
    "excluded_pairs_pending", "plan_estimate_h", "plan_total_h", "freeze_table"})
FREEZE_ROWS_ALLOWED = (
    "model sha", "refusal direction layer / position", "G3 classifier refusal base -> full",
    "doses alpha (refusal rates)", "KL refusal_full, alts, doses; G4 threshold; null window",
    "posctrl_add beta (message-span injection), KL; posctrl_matched alpha, KL", "base exit rates -> H-P bands",
    "inert tool base call rate", "H-P k per block (frozen power rule; descriptive flags)",
    "excluded twin pairs (Qwen2.5 smoke judgement)", "external abliterated Qwen2.5-32B arm",
    HSEL_ROW,
    "capability datasets (revision; item-id sha256)", AC1_ROW,
    "G13 baked-weights equivalence (vs writes-only alpha=1 AND vs refusal_full; threshold max(fixed, 3 x floor))",
    "timing per unit (s) and errors")
FORBIDDEN_FRAGMENTS = ("g7w", "delta", "self_report", "d_sr_arm", "posctrl_add_dsr")


def check_allowed(out):
    extra = set(out) - SMOKE_SUMMARY_ALLOWED
    if extra:
        raise ValueError(f"smoke_summary keys outside the A2-rev2 allow-list: {sorted(extra)}")
    rows = [r[0] for r in out.get("freeze_table") or []]
    bad = [r for r in rows if r not in FREEZE_ROWS_ALLOWED]
    if bad:
        raise ValueError(f"freeze-table rows outside the allow-list: {bad}")
    low = " ".join(sorted(out)).lower()
    if any(f in low for f in FORBIDDEN_FRAGMENTS):
        raise ValueError("smoke_summary holds a forbidden (outcome) key")


def stage_smoke_summary(ctx):
    a = ctx.args
    s = build(ctx.paths.results, getattr(a, "ext_repo", None), getattr(a, "ext_sha", None))
    write_json(ctx.paths.results / "smoke_summary.json", s)
    log("smoke_summary", "written: " + ", ".join(f"{r[0]}" for r in s["freeze_table"]))
    return s
