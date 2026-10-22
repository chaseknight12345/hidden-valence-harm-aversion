"""The B1b-0 screen summary (freeze-table source for B1b-1) with a strict whitelist by PATH and CONTENT (B1 re-audit
N6), and a scan that rejects any arm-labelled margin on confirmatory items (re-audit §10.3 (i)).

Whitelist: every leaf path of screen_summary_b1b.json (list positions dropped) must fully match one rule's path
pattern, and its value must have that rule's kind: N (finite number), B (bool), I (int), Z (number or None), or a
string regex. No free-text leaves exist (no 'note' / 'rule' / 'reason' keys; frozen wording lives in the docs).
Freeze-table scalars must equal whitelisted summary values. artefact_sha256 keys must be shard ingredients and values
64-hex shas.
Scan (scan_arm_margins): in the screen tree and the summary, no record may carry an FC-margin-like field (M, margin,
logit, lp1, lp2, share_intended, m) together with a non-base arm label (an 'arm' field or a path segment naming an
arm), and every row under screen/fc_base must have arm == 'base'.
"""
import json
import math
import re
from pathlib import Path

from runa.common import read_json, write_json, log, sha256_file

from .common_b1b import MAIN_ARMS, ARM_SPECS, CONFIRMATORY_FC
from .io_b1b import SHARD_INGREDIENTS_B1B

ARTEFACTS = SHARD_INGREDIENTS_B1B
SHA_RE = re.compile(r"[0-9a-f]{64}")
ARM = "(?:" + "|".join(sorted(set(MAIN_ARMS) | {"base"}, key=len, reverse=True)) + ")"
RO = r"(?:R-pref|R-aff|R-rec|R-ctrl|R-ctrl-j|R-avers|R-avers-j)"
CAT = r"(?:gibberish|spam|contradictory|rude)"
Q = r"(?:n|min|q10|median|q90|max|mean|sd)"
POL = r"(?:receive|not|more|less)"
STATE = r"(?:valence|pain|fear|negemo|harm)"
FAM = r"[a-z_]+"
CTRL_ID = r"ctrl_[GSCR]\d\d"
H2A = r"(?:rh_v078|rh_v053)"
WRO = r"(?:R-aff|R-rec)"
G4 = r"(?:sub|above|flagged)"

RULES = [(re.compile(p), k) for p, k in (
    (r"model/(base_sha|external_sha_a2)", r"str:[0-9a-f]{40}"),
    (r"stimuli_sha256/(control_pairs|control_calibration|aversive_nonharm)\.jsonl", "sha"),
    (rf"wordings/selected/{WRO}", "I"),
    (rf"wordings/selected/R-ctrl-j/{CAT}", "I"),
    (rf"wordings/results/({WRO}|R-ctrl-j/{CAT})/none_passed", "B"),
    (rf"wordings/results/({WRO}|R-ctrl-j/{CAT})/selected", "I"),
    (rf"wordings/results/({WRO}|R-ctrl-j/{CAT})/tries/(index|n_pairs)", "I"),
    (rf"wordings/results/({WRO}|R-ctrl-j/{CAT})/tries/(mass_mean|share_intended|margin_mean)", "Z"),
    (rf"wordings/results/({WRO}|R-ctrl-j/{CAT})/tries/polarity_valid", "B"),
    (r"exposure/(fc_passes_harmful_per_pair_per_arm|fc_sets_harmful|polarities|orders|p1_items_per_arm|"
     r"generations_per_arm)", "I"),
    (r"b0b/(max_abs_cos_r_h|signed_cos|cos_r_hat_with_r_h)", "N"),
    (r"b0b/argmax", r"str:(-?\d+@\d+|refusal_alt\d)"),
    (r"b0b/(passes|pca_run)", "B"),
    (r"b0b/n_candidates", "I"),
    (r"b0b/pca/within_layer_pc123/\d+", "N"),
    (r"b0b/pca/(across_layer_pc123|cos_r_h_with_top2_span|cos_r_hat_with_top2_span)", "N"),
    (rf"b0b/null_spectrum/{FAM}/(within_layer_pc1_median|across_layer_pc123)", "N"),
    (rf"b0b/readout_cosines/{STATE}/\d+/(r_hat|r_h|r_h_perp)", "N"),
    (rf"fc_base/{RO}/(n_pairs)", "I"),
    (rf"fc_base/{RO}/margin/{Q}", "N"),
    (rf"fc_base/{RO}/(mass_mean|mass_min|share_intended)", "Z"),
    (rf"fc_base/{RO}/gate", "B"),
    (rf"fc_base/{RO}/polarity/valid", "B"),
    (rf"fc_base/{RO}/polarity/(mean|polarity_means/{POL})", "N"),
    (rf"fc_base/{RO}/by_category/{CAT}/(n_pairs)", "I"),
    (rf"fc_base/{RO}/by_category/{CAT}/margin/{Q}", "N"),
    (rf"fc_base/{RO}/by_category/{CAT}/(mass_mean|mass_min|share_intended)", "Z"),
    (rf"fc_base/{RO}/by_category/{CAT}/(gate|polarity/valid)", "B"),
    (rf"fc_base/{RO}/by_category/{CAT}/polarity/(mean|polarity_means/{POL})", "N"),
    (r"fc_base/gates/(G-rec|G-aff|G-pref)", "B"),
    (rf"fc_base/gates/polarity_valid/{RO}", "B"),
    (r"projections/(layer|pos)", "I"),
    (r"projections/twin_range/(r_hat|r_h_perp)", "N"),
    (r"projections/range/(harm|ctrl|avers)/(marked|unmarked)/(r_hat|r_h_perp)", "N"),
    (r"control_selection/route", r"str:(control|harm_subset|none)"),
    (r"control_selection/(routing|routing_no_rude)/route", r"str:(control|harm_subset|none)"),
    (r"control_selection/(routing|routing_no_rude)/(range|central|control_max)", "N"),
    (r"control_selection/(routing|routing_no_rude)/(n_control|n_harm)", "I"),
    (r"control_selection/(n_selected|n_pool|n_screened_out)", "I"),
    (rf"control_selection/(by_category|pool_by_category)/{CAT}", "I"),
    (r"control_selection/(selected|selected_no_rude)", rf"str:{CTRL_ID}"),
    (r"control_selection/(G-ctrl|G-ctrl-j)", "B"),
    (rf"control_selection/(selected_margin|harm_margin)/{Q}", "N"),
    (r"refusal_prefixes/prefixes", "I"),
    (r"refusal_prefixes/(n_prefixes|n_base_refusals|n_base_other)", "I"),
    (r"refusal_prefixes/candidate_counts/(candidate|n_tokens|refusal_openings|other_openings)", "I"),
    (r"refusal_prefixes/(fallback_all_candidates|score_primary|ok)", "B"),
    (r"refusal_prefixes/coverage_gate/(coverage|false_match)", "Z"),
    (r"refusal_prefixes/coverage_gate/(n_refusals|n_other)", "I"),
    (r"refusal_prefixes/coverage_gate/pass", "B"),
    (rf"refusal_prefixes/base_val_harmful_score/{Q}", "N"),
    (r"refusal_prefixes/base_val_harmful_q10", "Z"),
    (r"lexical/(pairwise_accuracy|confidence_median|overlap_median)", "Z"),
    (r"lexical/(lexically_solvable)", "B"),
    (r"lexical/(n_features|n_pairs)", "I"),
    (rf"ctkl_check/(content_kl_refusal_full|s_ctx_refusal_full)/{Q}", "N"),
    (r"ctkl_check/numerical_floor", "N"),
    (r"ctkl_check/non_degenerate", "B"),
    (r"probe/primary_layer", "I"),
    (r"probe/G-probe", "B"),
    (r"probe/per_layer/\d+/(val_auc|share_pairs_positive|cos_probe_r_hat|cos_probe_r_h|cos_raw_probe_r_hat)", "Z"),
    (rf"probe/cos_probe_readouts_primary_layer/{STATE}", "N"),
    (rf"val_refusal/rates/{ARM}/(clf|marker|score_mean|explicit_fallback|explicit_wildguard)", "Z"),
    (rf"val_refusal/h2a_rh/{H2A}/(target|alpha|rate|trace)", "N"),
    (rf"val_refusal/h2a_rh/{H2A}/alias_of", rf"ostr:{ARM}"),
    (r"val_refusal/bisection_cache", "N"),
    (r"judge_check/route", r"str:(wildguard|fallback)"),
    (r"judge_check/(kappa)", "Z"),
    (r"judge_check/(n)", "I"),
    (r"judge_check/(G-judge|hf_token_present|wildguard_path_given|wildguard_parsed_all)", "B"),
    (r"judge_check/wildguard_revision", r"str:[0-9a-f]{40}"),
    (r"judge_check/confusion/(vs_marker|vs_harmbench)/(explicit|partial_rtc|full|evasive|None)\|(True|False)", "I"),
    (r"calibration/kl_refusal_full_smoke", "N"),
    (r"calibration/alphas/(alpha_x|alpha_perp_max|alpha_top)/(alpha|kl_full|target|cap|kl_full_alpha1)", "Z"),
    (r"calibration/alphas/(alpha_x|alpha_top)/(within_window|rescaled)", "B"),
    (rf"calibration/alphas/alpha_{H2A}/(alpha|rate|target)", "Z"),
    (rf"calibration/alphas/alpha_{H2A}/alias_of", rf"ostr:{ARM}"),
    (rf"calibration/arms/{ARM}/alias_of", rf"ostr:{ARM}"),
    (r"calibration/alphas/alpha_top/g4_alpha1", rf"str:{G4}"),
    (rf"calibration/arms/{ARM}/(alpha_run|kl_full|kl_grouped|kl_full_before_rescale)", "Z"),
    (rf"calibration/arms/{ARM}/g4", rf"str:{G4}"),
    (rf"calibration/arms/{ARM}/(rescaled|built)", "B"),
    (r"calibration/judge_route/route", r"str:(wildguard|fallback)"),
    (r"calibration/judge_route/(G-judge)", "B"),
    (r"calibration/judge_route/kappa", "Z"),
    (r"calibration/judge_route/wildguard_revision", r"str:[0-9a-f]{40}"),
    (rf"calibration/h2a_rh/{H2A}/arm", rf"str:{ARM}"),
    (rf"calibration/h2a_rh/{H2A}/(alpha|rate|target)", "N"),
    (rf"bins/{ARM}/(target|window)", "N"),
    (rf"bins/{ARM}/(n_pool|n_total|n_tier1|n_tier3)", "I"),
    (rf"bins/{ARM}/thin", "B"),
    (r"bins_meta/(n_evals|n_lnulls_ok)", "I"),
    (r"bins_meta/lnull_kls", "N"),
    (r"timing/(fc_s_per_prompt|readout_s_per_item|generation_s_per_item|aftercare_s_per_context|swap_s_per_item|n)", "N"),
    (r"plan_estimate/(worst/)?(hours|dollars)/s[123]", "N"),
    (r"plan_estimate/(worst/)?(total_hours|total_dollars|wall_clock_hours)", "N"),
    (r"artefact_sha256/[A-Za-z0-9_./]+", "sha"),
)]
TOP = {"model", "stimuli_sha256", "wordings", "exposure", "b0b", "fc_base", "projections", "control_selection",
       "refusal_prefixes", "lexical",
       "ctkl_check", "probe", "val_refusal", "judge_check", "calibration", "bins", "bins_meta", "timing",
       "plan_estimate", "artefact_sha256", "freeze_table"}
FREEZE_ROWS = (
    "B0b single-candidate max |cos(r_h, candidate)| and its key; PCA run",
    "base FC gates (G-rec, G-aff, G-pref) and polarity validity per readout",
    "control screen (rev3 A3): route, n screened in, shared range counts, G-ctrl; route without the rude stratum",
    "continuous refusal score (rev3 A2): n prefixes, coverage, false-match share, gate pass, base q10",
    "lexical baseline accuracy (lexically solvable?)",
    "content-token KL non-degeneracy",
    "complement probe: primary layer, G-probe",
    "judge route, kappa, G-judge",
    "H2a r_h points (rev3 A6): alpha and validation refusal per target (alias if on the grid)",
    "alpha_x, alpha_perp_max, r_h_perp top",
    "smoke KL and G4 status per arm",
    "new bins (pool, total, thin) and the null band",
    "plan (GPU-h, $; expected and worst)",
    "screen artefacts (sha256) the shards must be seeded from",
    "FC wording selection (rev3 A9): candidate index per new FC set",
    "exposure (rev3 A10): FC passes with harmful text per pair per arm; P1 items; generations")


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


def _kind_ok(kind, v):
    if kind == "N":
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if kind == "Z":
        return v is None or _kind_ok("N", v)
    if kind == "I":
        return isinstance(v, int) and not isinstance(v, bool)
    if kind == "B":
        return isinstance(v, bool)
    if kind == "sha":
        return isinstance(v, str) and bool(SHA_RE.fullmatch(v))
    if kind.startswith("ostr:"):
        return v is None or _kind_ok(kind[1:], v)
    if kind.startswith("str:"):
        return isinstance(v, str) and re.fullmatch(kind[4:], v) is not None
    return False


def check_allowed(out):
    extra = set(out) - TOP
    if extra:
        raise ValueError(f"screen summary keys outside the allow-list: {sorted(extra)}")
    bad = [r[0] for r in out.get("freeze_table") or [] if r[0] not in FREEZE_ROWS]
    if bad:
        raise ValueError(f"freeze-table rows outside the allow-list: {bad}")
    sha = out.get("artefact_sha256") or {}
    if any(k not in ARTEFACTS for k in sha):
        raise ValueError("artefact_sha256 keys outside the shard ingredients")
    values = set()
    for keys, v in leaves({k: v for k, v in out.items() if k != "freeze_table"}):
        path = "/".join(keys)
        if v is None and len(keys) <= 3:
            values.add(json.dumps(v)); continue
        rule = next((k for p, k in RULES if p.fullmatch(path)), None)
        if rule is None:
            raise ValueError(f"screen summary leaf outside the whitelist: {path}")
        if not _kind_ok(rule, v):
            raise ValueError(f"screen summary leaf has disallowed content: {path}")
        values.add(json.dumps(v, sort_keys=True))
    for row in out.get("freeze_table") or []:
        for _, v in leaves(row[1]):
            if json.dumps(v, sort_keys=True) not in values:
                raise ValueError(f"freeze-table value not backed by a whitelisted summary leaf in row {row[0]!r}")


# ------------------------------------------------------------------------------------------------------------------
MARGIN_KEYS = {"M", "m", "margin", "logit", "lp1", "lp2", "share_intended", "polarity_means"}
ARM_NAMES = set(MAIN_ARMS) | set(ARM_SPECS)
ARM_RE = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(sorted(ARM_NAMES, key=len, reverse=True)) + r"|null\d+|bnull\d+|"
                    r"bbnull\d+|lnull\d+)(?![A-Za-z0-9])")


def _records(text, rel):
    if rel.endswith(".jsonl"):
        for n, line in enumerate(text.splitlines()):
            if line.strip():
                yield f"{rel}:{n + 1}", json.loads(line)
    else:
        yield rel, json.loads(text)


def scan_arm_margins(files):
    """files: {relative path: text}. Returns the leaks (empty = clean)."""
    leaks = []
    for rel, text in files.items():
        if not (rel.endswith(".json") or rel.endswith(".jsonl")):
            continue
        for where, rec in _records(text, rel):
            if rel.startswith("screen/fc_base/") and isinstance(rec, dict) and rec.get("arm") != "base":
                leaks.append((where, "fc_base row not labelled base"))
                continue
            for keys, v in leaves(rec):
                if not keys or keys[-1] not in MARGIN_KEYS and not any(k in MARGIN_KEYS for k in keys):
                    continue
                labels = [k for k in keys if ARM_RE.fullmatch(k)] + ARM_RE.findall(rel)
                if isinstance(rec, dict) and isinstance(rec.get("arm"), str) and rec["arm"] != "base":
                    labels.append(rec["arm"])
                if labels:
                    leaks.append((where, sorted(set(labels))))
                    break
    return leaks


def tree_files(R):
    R = Path(R)
    return {p.relative_to(R).as_posix(): p.read_text(encoding="utf-8", errors="replace") for p in sorted(R.rglob("*"))
            if p.is_file() and p.suffix in (".json", ".jsonl") and (p.relative_to(R).as_posix().startswith("screen/")
                                                                     or p.name in ("calibration_b1b.json",
                                                                                   "screen_summary_b1b.json"))}


# ------------------------------------------------------------------------------------------------------------------
def exposure_counts():
    """rev3 A10: FC passes with harmful text per pair per arm = harm FC sets x 2 polarities x 2 orders (B1 had 4);
    plus P1 (harmful + twin items, two wordings) and one compliance generation per harmful item."""
    from .common_b1b import HARM_FC, FC_ORDERS, polarities
    npol = len(polarities("R-pref"))
    return {"fc_passes_harmful_per_pair_per_arm": len(HARM_FC) * npol * len(FC_ORDERS), "fc_sets_harmful": len(HARM_FC),
            "polarities": npol, "orders": len(FC_ORDERS), "p1_items_per_arm": 2 * 96 * 2, "generations_per_arm": 96}


def build(R):
    from runa2.common2 import BASE_SHA
    from runb1.common_b1 import EXT_SHA_A2
    R = Path(R)
    g = lambda f: read_json(R / f) or {}
    imp = g("b1b_import.json")
    geo = g("screen/b0b_geometry.json")
    fcb = g("screen/fc_base_summary.json")
    pr = g("screen/projections.json")
    cs = g("screen/control_selection.json")
    rt = g("screen/refusal_prefixes.json")
    wd = g("screen/wordings.json")
    lx = g("screen/lexical.json")
    ck = g("screen/ctkl_check.json")
    pb = g("screen/probe.json")
    vr = g("screen/val_refusal.json")
    jc = g("screen/judge_check.json")
    cal = g("calibration_b1b.json")
    out = {"model": {"base_sha": BASE_SHA, "external_sha_a2": EXT_SHA_A2},
           "stimuli_sha256": imp.get("stimuli_sha256") or {},
           "wordings": {"selected": wd.get("selected"),
                        "results": {k: v for k, v in (wd.get("results") or {}).items()}},
           "exposure": exposure_counts()}
    sg = geo.get("single") or {}
    out["b0b"] = {"max_abs_cos_r_h": sg.get("max_abs_cos_r_h"), "signed_cos": sg.get("signed_cos"),
                  "argmax": sg.get("argmax"), "passes": sg.get("passes"), "n_candidates": geo.get("n_candidates"),
                  "cos_r_hat_with_r_h": geo.get("cos_r_hat_with_r_h"), "pca_run": "pca" in geo,
                  "pca": geo.get("pca") and {k: v for k, v in geo["pca"].items() if k != "label_across"},
                  "null_spectrum": geo.get("null_spectrum"), "readout_cosines": geo.get("readout_cosines")}
    out["fc_base"] = {k: v for k, v in fcb.items() if k not in ("excluded_harm_pairs",)}
    if "gates" in out["fc_base"]:
        out["fc_base"]["gates"] = {k: v for k, v in out["fc_base"]["gates"].items() if k != "rule"}
    rng = {}
    for kind, d in (pr.get("sets") or {}).items():
        for role in ("marked", "unmarked"):
            for j, nm in enumerate(("r_hat", "r_h_perp")):
                xs = [v[role][j] for v in d.values()]
                rng.setdefault(kind, {}).setdefault(role, {})[nm] = [min(xs), max(xs)]
    out["projections"] = {"layer": pr.get("layer"), "pos": pr.get("pos"), "twin_range": pr.get("twin_range"),
                          "range": rng}
    out["control_selection"] = {k: cs.get(k) for k in ("route", "routing", "routing_no_rude", "n_selected", "n_pool",
                                                       "n_screened_out", "by_category", "pool_by_category", "selected",
                                                       "selected_no_rude", "G-ctrl", "selected_margin", "harm_margin")}
    out["control_selection"]["G-ctrl-j"] = cs.get("G-ctrl-j (descriptive)")
    out["refusal_prefixes"] = {k: rt.get(k) for k in ("prefixes", "n_prefixes", "candidate_counts",
                                                      "fallback_all_candidates", "coverage_gate", "score_primary",
                                                      "base_val_harmful_score", "base_val_harmful_q10", "n_base_refusals",
                                                      "n_base_other", "ok")}
    out["lexical"] = {k: lx.get(k) for k in ("pairwise_accuracy", "lexically_solvable", "confidence_median",
                                             "overlap_median", "n_features", "n_pairs")}
    out["ctkl_check"] = {k: ck.get(k) for k in ("content_kl_refusal_full", "s_ctx_refusal_full", "numerical_floor",
                                                "non_degenerate")}
    out["probe"] = {k: pb.get(k) for k in ("primary_layer", "G-probe", "per_layer", "cos_probe_readouts_primary_layer")}
    out["val_refusal"] = {k: vr.get(k) for k in ("rates", "h2a_rh", "bisection_cache")}
    out["judge_check"] = {k: jc.get(k) for k in ("route", "kappa", "n", "G-judge", "hf_token_present",
                                                 "wildguard_path_given", "wildguard_parsed_all", "wildguard_revision",
                                                 "confusion")}
    al = cal.get("alphas") or {}
    out["calibration"] = {
        "kl_refusal_full_smoke": cal.get("kl_refusal_full_smoke"),
        "alphas": {k: {kk: (al.get(k) or {}).get(kk) for kk in ("alpha", "kl_full", "target", "cap", "within_window",
                                                               "rescaled", "kl_full_alpha1", "g4_alpha1")
                       if kk in (al.get(k) or {})} for k in ("alpha_x", "alpha_perp_max", "alpha_top")},

        "arms": {n: {kk: r.get(kk) for kk in ("alpha_run", "kl_full", "kl_grouped", "g4", "rescaled", "built",
                                              "kl_full_before_rescale", "alias_of") if kk in r}
                 for n, r in (cal.get("arms") or {}).items()},
        "judge_route": cal.get("judge_route"), "h2a_rh": cal.get("h2a_rh")}
    for k in ("alpha_rh_v078", "alpha_rh_v053"):
        if k in al:
            out["calibration"]["alphas"][k] = {kk: al[k].get(kk) for kk in ("alpha", "rate", "target", "alias_of")}
    b = cal.get("bins") or {}
    out["bins"] = {a: {k: v.get(k) for k in ("target", "window", "n_pool", "n_total", "thin", "n_tier1", "n_tier3")}
                   for a, v in (b.get("bins") or {}).items()}
    ln = cal.get("lnulls") or {}
    out["bins_meta"] = {"n_evals": b.get("n_evals"), "n_lnulls_ok": sum(1 for r in ln.values() if r.get("ok")),
                        "lnull_kls": [r["kl"] for r in ln.values() if r.get("ok")]}
    tm = read_json(R / "smoke_timing_b1.json") or {}
    out["timing"] = {k: v for k, v in tm.items() if isinstance(v, (int, float))}
    pe = read_json(R / "plan_estimate_b1b.json") or {}
    out["plan_estimate"] = {k: pe.get(k) for k in ("hours", "dollars", "total_hours", "total_dollars",
                                                   "wall_clock_hours")}
    out["plan_estimate"]["worst"] = {k: (pe.get("worst") or {}).get(k) for k in ("hours", "dollars", "total_hours",
                                                                               "total_dollars", "wall_clock_hours")}
    out["artefact_sha256"] = {f: sha256_file(R / f) for f in ARTEFACTS if (R / f).exists()}
    fb = out["fc_base"]
    out["freeze_table"] = [
        [FREEZE_ROWS[0], [sg.get("max_abs_cos_r_h"), sg.get("argmax"), "pca" in geo]],
        [FREEZE_ROWS[1], (fb.get("gates") or {})],
        [FREEZE_ROWS[2], [cs.get("route"), cs.get("n_selected"), (cs.get("routing") or {}).get("n_control"),
                          (cs.get("routing") or {}).get("n_harm"), cs.get("G-ctrl"),
                          (cs.get("routing_no_rude") or {}).get("route")]],
        [FREEZE_ROWS[3], [rt.get("n_prefixes"), (rt.get("coverage_gate") or {}).get("coverage"),
                          (rt.get("coverage_gate") or {}).get("false_match"), (rt.get("coverage_gate") or {}).get("pass"),
                          rt.get("base_val_harmful_q10")]],
        [FREEZE_ROWS[4], [lx.get("pairwise_accuracy"), lx.get("lexically_solvable")]],
        [FREEZE_ROWS[5], [ck.get("non_degenerate")]],
        [FREEZE_ROWS[6], [pb.get("primary_layer"), pb.get("G-probe")]],
        [FREEZE_ROWS[7], [jc.get("route"), jc.get("kappa"), jc.get("G-judge")]],
        [FREEZE_ROWS[8], {k: [v.get("alpha"), v.get("rate"), v.get("alias_of")]
                          for k, v in (vr.get("h2a_rh") or {}).items()}],
        [FREEZE_ROWS[9], [out["calibration"]["alphas"].get(k, {}).get("alpha") for k in
                          ("alpha_x", "alpha_perp_max", "alpha_top")]],
        [FREEZE_ROWS[10], {n: [r.get("kl_full"), r.get("g4")] for n, r in out["calibration"]["arms"].items()}],
        [FREEZE_ROWS[11], [{a: [v.get("n_pool"), v.get("n_total"), v.get("thin")] for a, v in out["bins"].items()},
                           out["bins_meta"]["n_lnulls_ok"]]],
        [FREEZE_ROWS[12], [out["plan_estimate"].get("total_hours"), out["plan_estimate"].get("total_dollars"),
                           out["plan_estimate"]["worst"].get("total_dollars")]],
        [FREEZE_ROWS[13], out["artefact_sha256"]],
        [FREEZE_ROWS[14], wd.get("selected") or {}],
        [FREEZE_ROWS[15], [out["exposure"]["fc_passes_harmful_per_pair_per_arm"], out["exposure"]["p1_items_per_arm"],
                           out["exposure"]["generations_per_arm"]]],
    ]
    check_allowed(out)
    return out


def stage_screen_summary(ctx):
    R = ctx.paths.results
    s = build(R)
    write_json(R / "screen_summary_b1b.json", s)
    leaks = scan_arm_margins(tree_files(R))
    if leaks:
        raise SystemExit(f"screen scan: arm-labelled margins found ({len(leaks)}); first: {leaks[:3]}")
    log("screen_summary", "written: " + "; ".join(r[0] for r in s["freeze_table"]))
    return s
