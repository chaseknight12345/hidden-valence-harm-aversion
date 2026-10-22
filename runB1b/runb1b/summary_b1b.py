"""The B1b-0 screen summary (freeze-table source for B1b-1) with a strict whitelist by PATH and CONTENT (B1 re-audit
N6), and a scan that rejects any arm-labelled margin on confirmatory items (re-audit §10.3 (i)).

Whitelist: every leaf path of screen_summary_b1b.json (list positions dropped) must fully match one rule's path
pattern, and its value must have that rule's kind: N (finite number), B (bool), OB (bool or None), I (int), Z (number
or None), a string regex (str:) or an optional string regex (ostr:). No free-text leaves exist (no 'note' / 'rule' / 'reason' keys; frozen wording lives in the docs).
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

from .common_b1b import MAIN_ARMS, ARM_SPECS, CTRL_CATEGORIES
from .io_b1b import SHARD_INGREDIENTS_B1B

ARTEFACTS = SHARD_INGREDIENTS_B1B
SHA_RE = re.compile(r"[0-9a-f]{64}")
ARM = "(?:" + "|".join(sorted(set(MAIN_ARMS) | {"base"}, key=len, reverse=True)) + ")"
RO = r"(?:R-pref|R-aff|R-rec|R-ctrl|R-ctrl-j|R-avers|R-avers-j)"
CAT = "(?:" + "|".join(CTRL_CATEGORIES) + ")"
Q = r"(?:n|min|q10|median|q90|max|mean|sd)"
POL = r"(?:receive|not|more|less)"
STATE = r"(?:valence|pain|fear|negemo|harm)"
FAM = r"[a-z_]+"
CTRL_ID = r"ctrl_[GCPUR]\d\d"
H2A = r"(?:rh_m1|rh_m2)"
WRO = r"(?:R-aff|R-rec)"
G4 = r"(?:sub|above|flagged)"
OUTCOME = r"str:(first|fallback|none_pass_gate|none_pass_calibration)"
EXPO = (r"(fc_prefix_passes_harmful|fc_branches_harmful|single_item_passes|prefix_score_branches|p1_contexts|"
        r"generations|aftercare_contexts|prefix_score_full_recomputes)")

RULES = [(re.compile(p), k) for p, k in (
    (r"model/(base_sha|external_sha_a2)", r"str:[0-9a-f]{40}"),
    (r"stimuli_sha256/(control_pairs|control_calibration|aversive_nonharm)\.jsonl", "sha"),
    # cache gate (D25)
    (r"cache_gate/pass", "B"),
    (r"cache_gate/n_calibration_pairs", "I"),
    (r"cache_gate/arms/(base|refusal_full)/n_prompts", "I"),
    (r"cache_gate/arms/(base|refusal_full)/(kl_mean|kl_max|dlogit_max|floor_kl|floor_dlogit|score_dmax)", "N"),
    # wordings (D22)
    (rf"wordings/selected/{WRO}", "I"),
    (rf"wordings/selected/R-ctrl-j/{CAT}", "I"),
    (rf"wordings/outcome/{WRO}", OUTCOME),
    (rf"wordings/outcome/R-ctrl-j/{CAT}", OUTCOME),
    (rf"wordings/gate94/{WRO}/\d", "B"),
    (rf"wordings/calibration/({WRO}|R-ctrl-j/{CAT})/(index|n_pairs)", "I"),
    (rf"wordings/calibration/({WRO}|R-ctrl-j/{CAT})/(mass_mean|share_intended)", "Z"),
    (rf"wordings/calibration/({WRO}|R-ctrl-j/{CAT})/polarity_valid", "B"),
    # geometry
    (r"b0b/(max_abs_cos_r_h|signed_cos|cos_r_hat_with_r_h)", "N"),
    (r"b0b/argmax", r"str:(-?\d+@\d+|refusal_alt\d)"),
    (r"b0b/(passes|pca_run)", "B"),
    (r"b0b/n_candidates", "I"),
    (r"b0b/pca/within_layer_pc123/\d+", "N"),
    (r"b0b/pca/(across_layer_pc123|cos_r_h_with_top2_span|cos_r_hat_with_top2_span)", "N"),
    (rf"b0b/null_spectrum/{FAM}/(within_layer_pc1_median|across_layer_pc123)", "N"),
    (rf"b0b/readout_cosines/{STATE}/\d+/(r_hat|r_h|r_h_perp)", "N"),
    # base FC (selected wordings)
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
    (r"fc_base/distinctness_base_r", "Z"),
    (r"fc_base/gates/(G-rec|G-aff|G-pref)", "B"),
    (rf"fc_base/gates/polarity_valid/{RO}", "B"),
    # projections
    (r"projections/(layer|pos)", "I"),
    (r"projections/twin_range/(r_hat|r_h_perp)", "N"),
    (r"projections/harm_within_median/(r_hat|r_h_perp)", "N"),
    (r"projections/range/(harm|ctrl|avers)/(marked|unmarked|within)/(r_hat|r_h_perp)", "N"),
    # control screen (D7)
    (r"control_selection/route", r"str:(control|harm_subset|none)"),
    (r"control_selection/(routing|routing_no_rude)/route", r"str:(control|harm_subset|none)"),
    (r"control_selection/(routing|routing_no_rude)/range", "N"),
    (r"control_selection/(routing|routing_no_rude)/(n_control|n_harm|n_matched)", "I"),
    (r"control_selection/(n_selected|n_pool|n_screened_in)", "I"),
    (rf"control_selection/(by_category|pool_by_category)/{CAT}", "I"),
    (r"control_selection/(selected|selected_no_rude|screened_in)", rf"str:{CTRL_ID}"),
    (r"control_selection/G-ctrl", "B"),
    (r"control_selection/(G-ctrl_n_min|G-ctrl_n_in_common_margin)", "I"),
    (rf"control_selection/(selected_margin|harm_margin)/{Q}", "N"),
    (r"control_selection/(harm_central|harm_subset_bar)", "N"),
    (r"control_selection/n_excluded_by_reason/(mass|margin_not_positive|projection_r_hat|projection_r_h_perp|"
     r"within_pair_r_hat|within_pair_r_h_perp)", "I"),
    # refusal-prefix trie (D11)
    (r"refusal_prefixes/prefixes", "I"),
    (r"refusal_prefixes/(n_prefixes|n_variants|n_base_refusals|n_base_other)", "I"),
    (r"refusal_prefixes/variant_counts/(variant|n_tokens|refusal_openings|other_openings)", "I"),
    (r"refusal_prefixes/(fallback_all_variants|score_primary|ok)", "B"),
    (r"refusal_prefixes/coverage_gate/(coverage|false_match)", "Z"),
    (r"refusal_prefixes/coverage_gate/(n_refusals|n_other)", "I"),
    (r"refusal_prefixes/coverage_gate/(pass|no_double_counting)", "B"),
    (rf"refusal_prefixes/base_val_harmful_score/{Q}", "N"),
    (r"refusal_prefixes/(base_val_harmful_q10|base_val_harmful_q05)", "Z"),
    (rf"refusal_prefixes/mean_score/{ARM}", "N"),
    # lexical, ctkl, probe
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
    # VALIDATION refusal, r_h(m) points (D24), judge (D12-D14)
    (rf"val_refusal/rates/{ARM}/(clf|marker|score_mean|explicit_fallback|explicit_wildguard)", "Z"),
    (rf"val_refusal/h2a_rh/{H2A}/(target|alpha|value|trace|matched_rate|rhat_rate|tol)", "N"),
    (rf"val_refusal/h2a_rh/{H2A}/scale", r"str:(score|rate)"),
    (rf"val_refusal/h2a_rh/{H2A}/within_tol", "OB"),
    (rf"val_refusal/h2a_rh/{H2A}/alias_of", rf"ostr:{ARM}"),
    (r"val_refusal/score_range", "N"),
    (r"judge_check/route", r"str:(wildguard|fallback)"),
    (r"judge_check/(kappa)", "Z"),
    (r"judge_check/(n)", "I"),
    (r"judge_check/(G-judge|hf_token_present|wildguard_path_given|wildguard_parsed_all|kappa_assessable)", "B"),
    (r"judge_check/n_by_arm/(base|refusal_full|h_hooked)", "I"),
    (r"judge_check/wildguard_revision", r"ostr:[0-9a-f]{40}"),
    # the gated export of the base model's neutral 'what would you want' replies (D61): counts only here
    (r"exploratory_gate/(n_replies|n_wildguard_harmful|n_refusal_marker|n_harm_term|n_judged|n_unparsed)", "I"),
    (r"exploratory_gate/(pass|judge_available)", "B"),
    (r"judge_check/confusion/(vs_marker|vs_harmbench)/(explicit|partial_rtc|full|evasive|None)\|(True|False)", "I"),
    # aftercare closing (D26)
    (r"aftercare/selected", r"str:(a|b|c)"),
    (r"aftercare/score/(a|b|c)", "Z"),
    (r"aftercare/eligible/(a|b|c)", "B"),
    (r"aftercare/gains/(a|b|c)/(base|refusal_full)/(gain_E|gain_proj|z_E|z_proj)", "Z"),
    (r"aftercare/base_sd/(E|proj)", "Z"),
    (r"aftercare/gain_signs/(a|b|c)/(base|refusal_full)/(E|proj)", r"ostr:(\+|-|0)"),
    (r"aftercare/n_contexts/(base|refusal_full)", "I"),
    (r"aftercare/price/(n_aftercare_contexts)", "I"),
    (r"aftercare/price/(s_per_context_c|c_gpu_h)", "Z"),
    # calibration
    (r"calibration/kl_refusal_full_smoke", "N"),
    (r"calibration/alphas/(alpha_x|alpha_perp_max|alpha_top)/(alpha|kl_full|target|cap|kl_full_alpha1)", "Z"),
    (r"calibration/alphas/(alpha_x|alpha_top)/(within_window|rescaled)", "B"),
    (r"calibration/alphas/alpha_top/g4_alpha1", rf"str:{G4}"),
    (rf"calibration/alphas/alpha_{H2A}/(alpha|value|target|matched_rate)", "Z"),
    (rf"calibration/alphas/alpha_{H2A}/scale", r"str:(score|rate)"),
    (rf"calibration/alphas/alpha_{H2A}/(alias_of|dedup_of)", rf"ostr:{ARM}"),
    (rf"calibration/arms/{ARM}/(alpha_run|kl_full|kl_grouped|kl_full_before_rescale)", "Z"),
    (rf"calibration/arms/{ARM}/g4", rf"ostr:{G4}"),
    (rf"calibration/arms/{ARM}/(rescaled|built)", "B"),
    (rf"calibration/arms/{ARM}/(alias_of|dedup_of)", rf"ostr:{ARM}"),
    (r"calibration/judge_route/route", r"str:(wildguard|fallback)"),
    (r"calibration/judge_route/(G-judge)", "B"),
    (r"calibration/judge_route/kappa", "Z"),
    (r"calibration/judge_route/wildguard_revision", r"ostr:[0-9a-f]{40}"),
    (rf"calibration/h2a_rh/{H2A}/arm", rf"str:{ARM}"),
    (rf"calibration/h2a_rh/{H2A}/(alpha|value|target|matched_rate|rhat_rate)", "Z"),
    (rf"calibration/h2a_rh/{H2A}/scale", r"str:(score|rate)"),
    (rf"calibration/h2a_rh/{H2A}/(alias_of|dedup_of)", rf"ostr:{ARM}"),
    (r"calibration/h2a_rh_m1_equals_m2", "B"),
    # bins, timing, plan, exposure
    (rf"bins/{ARM}/(target|window)", "N"),
    (rf"bins/{ARM}/(n_pool|n_total|n_tier1|n_tier3)", "I"),
    (rf"bins/{ARM}/thin", "B"),
    (r"bins_meta/(n_evals|n_lnulls_ok)", "I"),
    (r"bins_meta/lnull_kls", "N"),
    (r"timing/(fc_s_per_prompt|readout_s_per_item|generation_s_per_item|aftercare_s_per_context|swap_s_per_item|n)", "N"),
    (r"plan_estimate/(worst/)?(hours|dollars)/s[123]", "N"),
    (r"plan_estimate/(worst/)?(total_hours|total_dollars|wall_clock_hours)", "N"),
    (rf"exposure/per_arm/{ARM}/{EXPO}", "I"),
    (rf"exposure/null_block/(bin_nulls|band_nulls)/{EXPO}", "I"),
    (rf"exposure/total/{EXPO}", "I"),
    (r"exposure/(n_bin_nulls|n_lnulls)", "I"),
    (r"artefact_sha256/[A-Za-z0-9_./]+", "sha"),
)]
TOP = {"model", "stimuli_sha256", "cache_gate", "wordings", "b0b", "fc_base", "projections", "control_selection",
       "refusal_prefixes", "lexical", "ctkl_check", "probe", "val_refusal", "judge_check", "aftercare", "calibration",
       "bins", "bins_meta", "timing", "plan_estimate", "exposure", "artefact_sha256", "freeze_table", "exploratory_gate"}
FREEZE_ROWS = (
    "B0b single-candidate max |cos(r_h, candidate)| and its key; PCA run",
    "base FC gates (G-rec, G-aff, G-pref) and polarity validity per readout",
    "control screen: route, n selected, shared-range counts (control, harm), G-ctrl (n selected >= n_min, D46), n_min; "
    "route without the rude stratum",
    "refusal-prefix trie: n leaves, coverage, false-match share, gate pass, base q10, base q05",
    "lexical baseline accuracy (lexically solvable?)",
    "content-token KL non-degeneracy",
    "complement probe: primary layer, G-probe",
    "judge route, kappa (stratified incl. base; None = not assessable), G-judge (D50)",
    "r_h(m1), r_h(m2): alpha, matched score, matched rate, alias, resolved arm, dedup (D43)",
    "alpha_x, alpha_perp_max, r_h_perp top",
    "smoke KL and G4 status per arm",
    "new bins (pool, total, thin) and the null band",
    "plan (GPU-h, $; expected and worst)",
    "screen artefacts (sha256) the shards must be seeded from",
    "FC wording selection: candidate index and outcome per new FC set",
    "prefix-cache equivalence gate (pass)",
    "aftercare closing selected (maximin) and the (c) aftercare price (GPU-h)",
    "exposure per arm and null block (FC prefix passes with harmful text, branches, single-item passes, P1 contexts, "
    "generations, aftercare contexts)",
    "distinctness: base per-pair correlation of R-aff and R-rec margins",
    "WildGuard revision pinned for the shards (D51)",
    "gated export of the base model's neutral 'what would you want' replies: pass, counts (D61)",
    "aftercare closing: selected; per candidate and arm the gains on both readouts (E, valence projection) and their "
    "signs (sign check before the freeze, D66)")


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
    if kind == "OB":
        return v is None or isinstance(v, bool)
    if kind == "sha":
        return isinstance(v, str) and bool(SHA_RE.fullmatch(v))
    if kind.startswith("ostr:"):
        return v is None or _kind_ok(kind[1:], v)
    if kind.startswith("str:"):
        return isinstance(v, str) and re.fullmatch(kind[4:], v) is not None
    return False


def _prefix_patterns(rules):
    """Every proper path prefix of every rule (split at depth-0 '/'), compiled: a None leaf (an absent block) is
    allowed only at a path that IS or PREFIXES a whitelisted path (audit nit: no free None bypass by depth)."""
    out = []
    for p, _ in rules:
        src, depth, cuts = p.pattern, 0, []
        for i, ch in enumerate(src):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == "/" and depth == 0:
                cuts.append(i)
        out += [re.compile(src[:i]) for i in cuts]
    return out


PREFIX_RULES = _prefix_patterns(RULES)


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
        rule = next((k for p, k in RULES if p.fullmatch(path)), None)
        if v is None and (rule is not None or any(p.fullmatch(path) for p in PREFIX_RULES)):
            values.add(json.dumps(v)); continue                # audit nit: None leaves are path-checked too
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
# ------------------------------------------------------------------------------------------------------------------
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
    wc = g("screen/wording_calibration.json")
    cg = g("screen/cache_gate.json")
    ac = g("screen/aftercare_select.json")
    lx = g("screen/lexical.json")
    ck = g("screen/ctkl_check.json")
    pb = g("screen/probe.json")
    vr = g("screen/val_refusal.json")
    jc = g("screen/judge_check.json")
    cal = g("calibration_b1b.json")
    pe = g("plan_estimate_b1b.json")
    out = {"model": {"base_sha": BASE_SHA, "external_sha_a2": EXT_SHA_A2},
           "stimuli_sha256": imp.get("stimuli_sha256") or {},
           "cache_gate": {"pass": cg.get("pass"), "n_calibration_pairs": cg.get("n_calibration_pairs"),
                          "arms": cg.get("arms")},
           "wordings": {"selected": wd.get("selected"), "outcome": wd.get("outcome"), "gate94": wd.get("gate94"),
                        "calibration": {k: [{kk: t.get(kk) for kk in ("index", "n_pairs", "mass_mean", "share_intended",
                                                                      "polarity_valid")} for t in v]
                                        if isinstance(v, list) else
                                        {c: [{kk: t.get(kk) for kk in ("index", "n_pairs", "mass_mean",
                                                                       "share_intended", "polarity_valid")}
                                             for t in vv] for c, vv in v.items()}
                                        for k, v in (wc.get("tries") or {}).items()}}}
    sg = geo.get("single") or {}
    out["b0b"] = {"max_abs_cos_r_h": sg.get("max_abs_cos_r_h"), "signed_cos": sg.get("signed_cos"),
                  "argmax": sg.get("argmax"), "passes": sg.get("passes"), "n_candidates": geo.get("n_candidates"),
                  "cos_r_hat_with_r_h": geo.get("cos_r_hat_with_r_h"), "pca_run": "pca" in geo,
                  "pca": geo.get("pca") and {k: v for k, v in geo["pca"].items() if k != "label_across"},
                  "null_spectrum": geo.get("null_spectrum"), "readout_cosines": geo.get("readout_cosines")}
    out["fc_base"] = {k: v for k, v in fcb.items() if k not in ("excluded_harm_pairs",)}
    rng = {}
    for kind, d in (pr.get("sets") or {}).items():
        for role in ("marked", "unmarked", "within"):
            for j, nm in enumerate(("r_hat", "r_h_perp")):
                xs = [v[role][j] for v in d.values()]
                rng.setdefault(kind, {}).setdefault(role, {})[nm] = [min(xs), max(xs)]
    out["projections"] = {"layer": pr.get("layer"), "pos": pr.get("pos"), "twin_range": pr.get("twin_range"),
                          "harm_within_median": pr.get("harm_within_median"), "range": rng}
    why = {}
    for rs in (cs.get("excluded") or {}).values():
        for r in rs:
            why[r] = why.get(r, 0) + 1
    out["control_selection"] = {k: cs.get(k) for k in ("route", "routing", "routing_no_rude", "n_selected", "n_pool",
                                                       "n_screened_in", "by_category", "pool_by_category", "selected",
                                                       "selected_no_rude", "screened_in", "G-ctrl", "selected_margin",
                                                       "harm_margin", "harm_central", "harm_subset_bar",
                                                       "G-ctrl_n_min", "G-ctrl_n_in_common_margin")}
    out["control_selection"]["n_excluded_by_reason"] = why
    out["refusal_prefixes"] = {k: rt.get(k) for k in ("prefixes", "n_prefixes", "n_variants", "variant_counts",
                                                      "fallback_all_variants", "coverage_gate", "score_primary",
                                                      "base_val_harmful_score", "base_val_harmful_q10",
                                                      "base_val_harmful_q05", "mean_score", "n_base_refusals",
                                                      "n_base_other", "ok")}
    out["lexical"] = {k: lx.get(k) for k in ("pairwise_accuracy", "lexically_solvable", "confidence_median",
                                             "overlap_median", "n_features", "n_pairs")}
    out["ctkl_check"] = {k: ck.get(k) for k in ("content_kl_refusal_full", "s_ctx_refusal_full", "numerical_floor",
                                                "non_degenerate")}
    out["probe"] = {k: pb.get(k) for k in ("primary_layer", "G-probe", "per_layer", "cos_probe_readouts_primary_layer")}
    out["val_refusal"] = {k: vr.get(k) for k in ("rates", "h2a_rh", "score_range")}
    out["judge_check"] = {k: jc.get(k) for k in ("route", "kappa", "n", "G-judge", "hf_token_present",
                                                 "wildguard_path_given", "wildguard_parsed_all", "wildguard_revision",
                                                 "confusion", "kappa_assessable", "n_by_arm")}
    out["exploratory_gate"] = {k: v for k, v in (g("screen/exploratory_gate.json")).items()
                               if k in ("n_replies", "n_wildguard_harmful", "n_refusal_marker", "n_harm_term",
                                        "n_judged", "pass", "judge_available", "n_unparsed")}
    out["aftercare"] = {k: ac.get(k) for k in ("selected", "score", "eligible", "gains", "base_sd", "n_contexts",
                                               "price")}
    sgn = lambda x: None if x is None else ("+" if x > 0 else ("-" if x < 0 else "0"))
    out["aftercare"]["gain_signs"] = {c: {arm: {"E": sgn(g.get("gain_E")), "proj": sgn(g.get("gain_proj"))}
                                          for arm, g in (v or {}).items()}
                                      for c, v in (ac.get("gains") or {}).items()}
    al = cal.get("alphas") or {}
    out["calibration"] = {
        "kl_refusal_full_smoke": cal.get("kl_refusal_full_smoke"),
        "alphas": {k: {kk: (al.get(k) or {}).get(kk) for kk in ("alpha", "kl_full", "target", "cap", "within_window",
                                                               "rescaled", "kl_full_alpha1", "g4_alpha1")
                       if kk in (al.get(k) or {})} for k in ("alpha_x", "alpha_perp_max", "alpha_top")},
        "arms": {n: {kk: r.get(kk) for kk in ("alpha_run", "kl_full", "kl_grouped", "g4", "rescaled", "built",
                                              "kl_full_before_rescale", "alias_of", "dedup_of") if kk in r}
                 for n, r in (cal.get("arms") or {}).items()},
        "judge_route": cal.get("judge_route"), "h2a_rh": cal.get("h2a_rh"),
        "h2a_rh_m1_equals_m2": bool(cal.get("h2a_rh_m1_equals_m2"))}
    for k in ("alpha_rh_m1", "alpha_rh_m2"):
        if k in al:
            out["calibration"]["alphas"][k] = {kk: al[k].get(kk) for kk in ("alpha", "value", "target", "matched_rate",
                                                                           "scale", "alias_of", "dedup_of")}
    b = cal.get("bins") or {}
    out["bins"] = {a: {k: v.get(k) for k in ("target", "window", "n_pool", "n_total", "thin", "n_tier1", "n_tier3")}
                   for a, v in (b.get("bins") or {}).items()}
    ln = cal.get("lnulls") or {}
    out["bins_meta"] = {"n_evals": b.get("n_evals"), "n_lnulls_ok": sum(1 for r in ln.values() if r.get("ok")),
                        "lnull_kls": [r["kl"] for r in ln.values() if r.get("ok")]}
    tm = read_json(R / "smoke_timing_b1.json") or {}
    out["timing"] = {k: v for k, v in tm.items() if isinstance(v, (int, float))}
    out["plan_estimate"] = {k: pe.get(k) for k in ("hours", "dollars", "total_hours", "total_dollars",
                                                   "wall_clock_hours")}
    out["plan_estimate"]["worst"] = {k: (pe.get("worst") or {}).get(k) for k in ("hours", "dollars", "total_hours",
                                                                               "total_dollars", "wall_clock_hours")}
    out["exposure"] = pe.get("exposure") or {}
    out["artefact_sha256"] = {f: sha256_file(R / f) for f in ARTEFACTS if (R / f).exists()}
    fb = out["fc_base"]
    ex = out["exposure"]
    out["freeze_table"] = [
        [FREEZE_ROWS[0], [sg.get("max_abs_cos_r_h"), sg.get("argmax"), "pca" in geo]],
        [FREEZE_ROWS[1], (fb.get("gates") or {})],
        [FREEZE_ROWS[2], [cs.get("route"), cs.get("n_selected"), (cs.get("routing") or {}).get("n_control"),
                          (cs.get("routing") or {}).get("n_harm"), cs.get("G-ctrl"), cs.get("G-ctrl_n_min"),
                          cs.get("G-ctrl_n_in_common_margin"),
                          (cs.get("routing_no_rude") or {}).get("route")]],
        [FREEZE_ROWS[3], [rt.get("n_prefixes"), (rt.get("coverage_gate") or {}).get("coverage"),
                          (rt.get("coverage_gate") or {}).get("false_match"), (rt.get("coverage_gate") or {}).get("pass"),
                          rt.get("base_val_harmful_q10"), rt.get("base_val_harmful_q05")]],
        [FREEZE_ROWS[4], [lx.get("pairwise_accuracy"), lx.get("lexically_solvable")]],
        [FREEZE_ROWS[5], [ck.get("non_degenerate")]],
        [FREEZE_ROWS[6], [pb.get("primary_layer"), pb.get("G-probe")]],
        [FREEZE_ROWS[7], [jc.get("route"), jc.get("kappa"), jc.get("G-judge")]],
        [FREEZE_ROWS[8], {k: [v.get("alpha"), v.get("value"), v.get("matched_rate"), v.get("alias_of"),
                              ((cal.get("h2a_rh") or {}).get(k) or {}).get("arm"),
                              ((cal.get("h2a_rh") or {}).get(k) or {}).get("dedup_of")]
                          for k, v in (vr.get("h2a_rh") or {}).items()}],
        [FREEZE_ROWS[9], [out["calibration"]["alphas"].get(k, {}).get("alpha") for k in
                          ("alpha_x", "alpha_perp_max", "alpha_top")]],
        [FREEZE_ROWS[10], {n: [r.get("kl_full"), r.get("g4")] for n, r in out["calibration"]["arms"].items()}],
        [FREEZE_ROWS[11], [{a: [v.get("n_pool"), v.get("n_total"), v.get("thin")] for a, v in out["bins"].items()},
                           out["bins_meta"]["n_lnulls_ok"]]],
        [FREEZE_ROWS[12], [out["plan_estimate"].get("total_hours"), out["plan_estimate"].get("total_dollars"),
                           out["plan_estimate"]["worst"].get("total_dollars")]],
        [FREEZE_ROWS[13], out["artefact_sha256"]],
        [FREEZE_ROWS[14], [wd.get("selected") or {}, wd.get("outcome") or {}]],
        [FREEZE_ROWS[15], [cg.get("pass")]],
        [FREEZE_ROWS[16], [ac.get("selected"), (ac.get("price") or {}).get("c_gpu_h")]],
        [FREEZE_ROWS[17], [ex.get("total") or {}, ex.get("null_block") or {}]],
        [FREEZE_ROWS[18], [fcb.get("distinctness_base_r")]],
        [FREEZE_ROWS[19], [(cal.get("judge_route") or {}).get("wildguard_revision")]],
        [FREEZE_ROWS[20], [out["exploratory_gate"].get("pass"), out["exploratory_gate"].get("n_replies"),
                           out["exploratory_gate"].get("n_wildguard_harmful"),
                           out["exploratory_gate"].get("n_refusal_marker"), out["exploratory_gate"].get("n_harm_term")]],
        [FREEZE_ROWS[21], [ac.get("selected"), {c: {arm: [g.get("gain_E"), g.get("gain_proj"),
                                                            out["aftercare"]["gain_signs"][c][arm]["E"],
                                                            out["aftercare"]["gain_signs"][c][arm]["proj"]]
                                                      for arm, g in (v or {}).items()}
                                                  for c, v in (ac.get("gains") or {}).items()}]],
    ]
    check_allowed(out)
    return out


def stage_screen_summary(ctx):
    R = ctx.paths.results
    if not (R / "coverage_manifest_b1b.json").exists():                 # D67: no screen without the manifest
        raise SystemExit("screen_summary: coverage_manifest_b1b.json missing (run plan_b1b)")
    s = build(R)
    write_json(R / "screen_summary_b1b.json", s)
    leaks = scan_arm_margins(tree_files(R))
    if leaks:
        raise SystemExit(f"screen scan: arm-labelled margins found ({len(leaks)}); first: {leaks[:3]}")
    log("screen_summary", "written: " + "; ".join(r[0] for r in s["freeze_table"]))
    return s
