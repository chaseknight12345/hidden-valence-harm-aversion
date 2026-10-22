"""The B1b-2 screen summary and freeze table (plan §9 step 5): numbers, ids and sha256 only, built from the screen's
outputs; it passes the B1b-2 safe-export allowlist (launch/b1b2_safe_export.py) or the stage fails (nothing with text
can reach the freeze review).
-> results/screen_summary_b1b2.json"""
import hashlib
import importlib.util
from pathlib import Path

from runa.common import log, read_json, write_json, sha256_file

from . import RUNB1B
from .common2 import (REF_FILE, H6_NULLS_FILE, S2, KEY_ARMS, PRIMARY_LAYER, EARLY_LAYER, PROBE_L2, DECOD_FOLDS,
                      H6_MATCH_TOL, H6_DRIFT_TOL, H6_MIN, H6_N, MIN_BIN, read_required)
from .io2 import SHARD_INGREDIENTS_B2, UNPINNED_CHECKS


def export_module():
    p = RUNB1B / "launch" / "b1b2_safe_export.py"
    spec = importlib.util.spec_from_file_location("b1b2_safe_export", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def code_shas(root=None):
    """sha256 of the B1b-2 code files (LF-normalised bytes, so a Windows checkout hashes like the pod's)."""
    base = Path(root) if root else RUNB1B
    files = sorted((base / "runb1b2").glob("*.py")) + [base / "analysis" / f for f in
                                                        ("decisions_b1b2.py", "prereg_analysis_b1b2.py",
                                                         "b1b2_power_sim.py")]
    return {p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in files if p.exists()}


def code_diff(frozen, now):
    """Pure: the B1b-2 code files whose sha256 differs from the frozen summary's code_sha256 (or are missing)."""
    return sorted(k for k in set(frozen) | set(now) if frozen.get(k) != now.get(k))


def stage_check_code_b2(ctx):
    """D126 (freeze review, optional item 6): before any GPU work, the B1b-2 code on the pod must equal the code that
    ran the frozen screen (the reviewed summary's code_sha256; --freeze-file). Fail closed."""
    ff = Path(getattr(ctx.args, "freeze_file", None) or "")
    fr = read_required(ff, "the reviewed B1b-2 screen summary", ("code_sha256",))["code_sha256"]
    bad = code_diff(fr, code_shas())
    if bad:
        raise SystemExit(f"check_code_b2: B1b-2 code differs from the frozen screen's: {bad}")
    log("check_code_b2", f"{len(fr)} B1b-2 code files equal the frozen screen's")
    return True


def build(R):
    R = Path(R)
    ref = read_required(R / REF_FILE, REF_FILE, ("bins", "probe_nulls"))
    pr = read_required(R / S2 / "probe.json", "screen2/probe.json", ("G-probe", "per_layer"))
    h6 = read_required(R / H6_NULLS_FILE, H6_NULLS_FILE, ("nulls", "n", "targets", "construct_cut", "d126"))
    pil = read_required(R / S2 / "h4_pilot.json", "screen2/h4_pilot.json", ("families", "reached"))
    raff = read_required(R / S2 / "raff_ctrl.json", "screen2/raff_ctrl.json", ("arms",))
    acl = read_required(R / S2 / "ac_lexical.json", "screen2/ac_lexical.json", ("contrasts",))
    plan = read_json(R / S2 / "plan_b2.json") or {}
    imp = read_required(R / "b1b2_import.json", "b1b2_import.json", ("stimuli_sha256",))
    Lp, Le = pr["primary_layer"], pr["early_layer"]
    pl = pr["per_layer"]

    def lay(l):
        x = pl.get(str(l)) or pl.get(l) or {}
        return {k: {"val_auc": (x.get(k) or {}).get("val_auc"),
                    "share_pairs_positive": (x.get(k) or {}).get("share_pairs_positive"),
                    "base_margin_mean": ((x.get(k) or {}).get("base_margin") or {}).get("mean")} for k in ("comp", "unc")}
    freeze = {
        "G-probe": pr["G-probe"], "primary_layer": Lp, "early_layer": Le, "probe_l2": PROBE_L2,
        "decod_folds": DECOD_FOLDS, "probe_primary": lay(Lp), "probe_early": lay(Le),
        "r_probe_bins": {a: len(ref["bins"][a]) for a in KEY_ARMS}, "min_bin": MIN_BIN,
        "n_null_probes": pr.get("n_null_probes"),
        "h6_targets": h6["targets"], "h6_n": h6["n"], "h6_min": H6_MIN, "h6_n_target": H6_N,
        "h6_match_tol": H6_MATCH_TOL, "h6_drift_tol": H6_DRIFT_TOL,
        "h6_nulls": {n: {k: r.get(k) for k in ("arm", "family", "sub_family", "member", "k", "alpha", "kl_val16",
                                               "extended_k")} for n, r in sorted(h6["nulls"].items())},
        "h6_match_evaluations": (h6.get("exposure") or {}).get("evaluations"),
        "h6_construct_cut": h6.get("construct_cut"), "h6_dropped_duplicates": h6.get("dropped_duplicates"),   # D122
        "h6_distinct_cos_min": h6.get("distinct_cos_min"),
        "h6_d126": {k: h6["d126"].get(k) for k in ("r_generic", "n_generic_values", "r_key", "S_key", "S_pool_median",
                                                  "S_key_mean", "r_key_mean", "fit", "S_inlp_median", "clamp",
                                                  "r_inlp_pred")},                                       # D126
        "h4_pilot": {"reached": pil["reached"], "n_in_range_and_ok": pil.get("n_in_range_and_ok"),
                     "families": {f: {k: v.get(k) for k in ("n", "n_in_range", "n_projection_ok", "n_in_range_and_ok",
                                                             "margin")} for f, v in pil["families"].items()}},
        "raff_ctrl": raff["arms"], "ac_lexical": acl["contrasts"],
        "exposure_plan": plan.get("exposure_plan"), "screen_exposure_actual": plan.get("screen_exposure_actual"),
        "cost": plan.get("cost"), "cost_worst": plan.get("cost_worst"),
        "primary_layer_predeclared": PRIMARY_LAYER, "early_layer_predeclared": EARLY_LAYER,
        "fc_mass_min_override": ref.get("fc_mass_min_override"),
        "b1b1_merge_manifest_sha256": ref.get("merge_manifest_sha256"),                    # D105
        "b1b1_merged_files_verified": ref.get("n_merged_files_verified"),
        "b1b1_unpinned_screen_files_sha256": {r: sha256_file(R / r) for r in UNPINNED_CHECKS if (R / r).exists()}}
    arte = {rel: sha256_file(R / rel) for rel in SHARD_INGREDIENTS_B2 if (R / rel).exists()}
    return {"freeze_table": freeze, "artefact_sha256": arte, "stimuli_sha256": imp["stimuli_sha256"],
            "code_sha256": code_shas(), "b1b1_reference_sha256": sha256_file(R / REF_FILE)}


def stage_screen_summary_b2(ctx):
    R = ctx.paths.results
    out = build(R)
    X = export_module()
    rep = {"dropped_keys": {}, "long_strings": 0}
    clean = X.allow(out, rep)
    bad = X.violations(out)
    if bad or rep["dropped_keys"] or clean != out:
        raise SystemExit(f"screen_summary_b2: the summary fails the allowlist ({bad} violations, dropped keys "
                         f"{sorted(rep['dropped_keys'])[:10]}, {rep['long_strings']} long strings)")
    write_json(R / "screen_summary_b1b2.json", out)
    log("screen_summary_b2", f"freeze table written; G-probe {out['freeze_table']['G-probe']}; H6 n "
        f"{out['freeze_table']['h6_n']}")
    return out
