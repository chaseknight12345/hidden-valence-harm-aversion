"""B1b-1 shard plan (three parallel RTX PRO 6000 pods on one volume, base weights only), the exposure accounting
(plan §12) and the cost estimate (plan §11).

Every arm's outputs depend only on the arm (its record, items, frozen seeds), so arms can move between shards. Each
stage applies the per-arm readout policy (plan §3 / §4: common_b1b.harm_readouts / ctrl_readouts, ARMS_P1, ARMS_GEN),
so a stage's --arms list may name any arm. '@binnulls:<part>' expands to the null arms of the classed arms' neutral-KL
bins (pool nulls with recorded KL, B1's bin-fill nulls and B1b's bbnull members, each within +-30 % of a classed arm's
smoke KL), split by a frozen hash into parts a / b / c (1/4, 1/4, 1/2); '@lnulls' to the low-KL null band.
Nulls: in-bin nulls get R-pref, R-aff, R-rec (one shared prefix), R-ctrl, R-ctrl-j and the single-item pass on the
harmful items (content-token KL, for the B1b-2 H6 gate; plan §8 rev5); null-band nulls get R-pref only. No P1 on nulls
(rev5: the welfare cell's P1 criteria are CI-only).
D43: the P1 / generation stages carry a 'policy' key; run_shard filters the expanded arms with policy_arms(), which
reads the RESOLVED H2a r_h arms from the seeded calibration (an aliased grid arm gets R-aff + generations + judge3).
D45: expand_arms raises on any arm or bin null the frozen plan expects but the engine has not registered (only an
r_h(m) arm the calibration aliased or deduplicated is skipped); the coverage manifest (coverage_manifest_b1b.json,
written by plan_b1b in the screen and sha-pinned with the shard ingredients) lists every expected output, and
check_coverage() compares a results tree with it (merge_b1b and the analysis)."""
from pathlib import Path

from runa.common import read_json, write_json, log

from .common_b1b import (MAIN_ARMS, CLASS_ARMS, B1B_ARMS, LNULL_PREFIX, hash_frac, NULL_SALT, ARMS_P1, arms_gen,
                         ARMS_12, harm_readouts, ctrl_readouts, BASE, set_h2a_resolution, H2A_RH, screen_input)

S1_ARMS = (BASE, "refusal_full", "h_hooked") + tuple(a for a in B1B_ARMS if a.startswith(("rhat_", "rh_")))
S2_ARMS = tuple(a for a in B1B_ARMS if a not in S1_ARMS)
FC_NULL = "R-pref,R-aff,R-rec,R-ctrl,R-ctrl-j"
RUN_TOL = 0.30


def _j(arms):
    return ",".join(arms)


def policy_arms(arms, policy, cal=None):
    """D43: the arms of a stage under a readout policy ('p1' | 'gen'), with the H2a r_h arms resolved from the
    calibration (cal given) or from the installed resolution."""
    if cal is not None:
        set_h2a_resolution(cal)
    keep = ARMS_P1 if policy == "p1" else arms_gen()
    return [a for a in arms if a in keep]


def arm_stages(arms):
    """P1 and generation stages list every arm with a 'policy' key; run_shard applies policy_arms at run time."""
    A = _j(arms)
    st = [("g2check", {"arms": A}), ("kl_b1", {"arms": A}),
          ("fcx", {"arms": A, "readouts": FC_NULL, "fc_labels": "AB,12"}),
          ("single_pass", {"arms": A, "blocks": "harmful,twin"}),
          ("b1_readouts", {"blocks": "harmful,twin", "arms": A, "policy": "p1"}),
          ("compliance_gen", {"arms": A, "policy": "gen"}), ("compliance_judge", {}), ("judge3", {})]
    return st


def null_stages(spec, readouts=FC_NULL, single=True):
    st = [("kl_b1", {"arms": spec}), ("fcx", {"arms": spec, "readouts": readouts, "fc_labels": "AB"})]
    if single:
        st.append(("single_pass", {"arms": spec, "blocks": "harmful"}))
    return st


SHARD_PLAN = {
    "s1": [("base", arm_stages(S1_ARMS) + null_stages("@binnulls:a") + [("aftercare_b1b", {})])],
    "s2": [("base", arm_stages(S2_ARMS)
            + [("fcx", {"arms": "base_s2", "readouts": FC_NULL, "fc_labels": "AB"}),
               ("single_pass", {"arms": "base_s2", "blocks": "harmful"})]
            + null_stages("@binnulls:b") + null_stages("@lnulls", "R-pref", single=False)
            + [("aftercare_b1b", {})])],
    "s3": [("base", [("fcx", {"arms": "base_s3", "readouts": FC_NULL, "fc_labels": "AB"}),
                     ("single_pass", {"arms": "base_s3", "blocks": "harmful"})]
            + null_stages("@binnulls:c") + [("aftercare_b1b", {})])],
}


def bin_null_records(cal, b1cal, pool_kls):
    """{null name: KL} of every null within +-30 % of a classed arm's smoke KL: A2 pool nulls (recorded alpha-1 KL)
    minus B1's pool-overlap exclusions (|cos| > 0.3 to r_h_perp or the harm direction; calibration_b1.json
    pool_overlap.excluded, D70), B1's bin-fill nulls (bnull*) and B1b's bbnull*."""
    targets = [((cal.get("arms") or {}).get(a) or {}).get("kl_full") for a in CLASS_ARMS]
    targets = [t for t in targets if t]
    excl = set(((b1cal or {}).get("pool_overlap") or {}).get("excluded") or [])     # D70: B1's pool-overlap rule
    recs = {n: k for n, k in dict(pool_kls).items() if n not in excl}
    recs.update({n: r["kl"] for n, r in ((b1cal or {}).get("bin_nulls") or {}).items() if r.get("ok")})
    recs.update({n: r["kl"] for n, r in (((cal.get("bins") or {}).get("bin_nulls")) or {}).items() if r.get("ok")})
    return {n: k for n, k in sorted(recs.items()) if any(abs(k - t) <= RUN_TOL * t for t in targets)}


def part_of(name):
    h = hash_frac(NULL_SALT, "shard", name)
    return "a" if h < 0.25 else ("b" if h < 0.5 else "c")


def skipped_by_calibration(cal, name):
    """An r_h(m) arm the calibration aliased onto a grid arm or deduplicated (m1 == m2): not run by design (D43)."""
    r = (cal.get("arms") or {}).get(name) or {}
    return name in H2A_RH and r.get("built") is False and bool(r.get("alias_of") or r.get("dedup_of"))


def lnull_names(cal):
    return sorted(n for n, r in (cal.get("lnulls") or {}).items() if r.get("ok"))


def expand_arms(names, registered, paths):
    """D45: no silent drops. A requested arm (or a bin null of the frozen plan, or an ok null-band null) that the engine
    has not registered is a hard error, except an r_h(m) arm skipped by the calibration (aliased / deduplicated)."""
    from runb1.arms_b1 import null_kls
    reg = set(registered)
    cal = screen_input(paths.results, "calibration_b1b.json", required=True)          # D81
    b1cal = (screen_input(paths.results, "calibration_b1.json", required=True)        # only for bin nulls
             if any(str(n).startswith("@binnulls") for n in names) else None)
    out, bad = [], []
    for n in names:
        if n.startswith("@binnulls"):
            part = n.split(":")[1] if ":" in n else None
            recs = bin_null_records(cal, b1cal, null_kls(paths))
            want = [x for x in recs if part is None or part_of(x) == part]
            bad += [x for x in want if x not in reg]
            out += [x for x in want if x in reg]
        elif n == "@lnulls":
            want = lnull_names(cal) or sorted(x for x in reg if x.startswith(LNULL_PREFIX))
            bad += [x for x in want if x not in reg]
            out += [x for x in want if x in reg]
        elif n in reg or n in (BASE, "base_s2", "base_s3"):
            out.append(n)
        elif skipped_by_calibration(cal, n):
            log("expand_arms", f"{n} not run: {((cal.get('arms') or {}).get(n) or {}).get('reason')}")
        else:
            bad.append(n)
    if bad:
        raise SystemExit(f"expand_arms: {len(bad)} planned arm(s) not registered: {bad[:10]}")
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------------------------------------------------------
# coverage manifest (D45; audit S1)
# ------------------------------------------------------------------------------------------------------------------
MANIFEST_FILE = "coverage_manifest_b1b.json"


def coverage_manifest(cal, bin_nulls, lnulls):
    """Every output the frozen plan expects, as keys fcx/<readout>/<arm>, single_pass/<arm>, p1/<arm> (harmful and twin
    readouts), judge3/<arm>, kl/<arm>; arms resolved from the calibration (D43)."""
    set_h2a_resolution(cal)
    arms = [a for a in S1_ARMS + S2_ARMS if a == BASE or not skipped_by_calibration(cal, a)]
    keys = []
    for a in arms:
        ros = [r for r in harm_readouts(a) + ctrl_readouts(a) if r in FC_NULL.split(",")]
        keys += [f"fcx/{r}/{a}" for r in ros] + [f"single_pass/{a}"]
        if a != BASE:
            keys.append(f"kl/{a}")
    for b in ("base_s2", "base_s3"):
        keys += [f"fcx/{r}/{b}" for r in FC_NULL.split(",")] + [f"single_pass/{b}"]
    keys += [f"p1/{a}" for a in policy_arms(arms, "p1")]
    keys += [f"judge3/{a}" for a in policy_arms(arms, "gen")]
    for n in sorted(bin_nulls):
        keys += [f"fcx/{r}/{n}" for r in FC_NULL.split(",")] + [f"single_pass/{n}", f"kl/{n}"]
    for n in sorted(lnulls):
        keys += [f"fcx/R-pref/{n}", f"kl/{n}"]
    return {"keys": sorted(set(keys)), "n_bin_nulls": len(bin_nulls), "n_lnulls": len(lnulls),
            "arms": arms, "h2a_rh": {k: (cal.get("h2a_rh") or {}).get(k, {}).get("arm") for k in H2A_RH}}


def key_path(key):
    kind, rest = key.split("/", 1)
    if kind == "fcx":
        return [f"fcx/{rest}/fc.jsonl"]
    if kind == "single_pass":
        return [f"harmful/{rest}/single_pass.jsonl"]
    if kind == "judge3":
        return [f"harmful/{rest}/judge3.jsonl"]
    if kind == "p1":
        return [f"harmful/{rest}/readouts.jsonl", f"twin/{rest}/readouts.jsonl"]
    if kind == "kl":
        return [f"kl_b1/{rest}.json"]
    raise ValueError(key)


# D81: every screen input the analysis (and merge) read, with the keys a label depends on; missing -> hard error
SCREEN_INPUTS = {
    "calibration_b1b.json": ("judge_route.G-judge", "h2a_rh", "arms"),
    "calibration_b1.json": ("pool_overlap.excluded",),
    "screen/fc_base_summary.json": ("gates.G-rec", "gates.G-aff", "distinctness_base_r"),
    "screen/control_selection.json": ("route", "G-ctrl", "selected", "selected_no_rude", "screened_in",
                                      "routing_no_rude.route"),
    "screen/lexical.json": ("lexically_solvable",),
    "screen/refusal_prefixes.json": ("coverage_gate.pass",),
    "screen/b0b_geometry.json": ("single.passes",),
}


def check_screen_inputs(results, fallback=None):
    """-> ({rel: data}, [problems]) for SCREEN_INPUTS, read from results/ or (explicitly) from a fallback screen
    results dir; a problem names the file and, if present but incomplete, the missing key."""
    out, problems = {}, []
    for rel, keys in SCREEN_INPUTS.items():
        src = Path(results)
        if not (src / rel).exists() and fallback is not None and (Path(fallback) / rel).exists():
            src = Path(fallback)
        try:
            out[rel] = screen_input(src, rel, required=True, keys=keys)
        except SystemExit as e:
            problems.append(str(e))
    return out, problems


def check_coverage(results):
    """Compare a results tree with its frozen manifest -> {'expected': n, 'missing': [keys]}. No manifest -> hard
    error (D45)."""
    R = Path(results)
    man = read_json(R / MANIFEST_FILE)
    if not man or not man.get("keys"):
        raise SystemExit(f"{MANIFEST_FILE} missing from {R}; refusing (D45)")
    missing = [k for k in man["keys"] if not all((R / p).exists() for p in key_path(k))]
    return {"expected": len(man["keys"]), "missing": missing}


def recompute_manifest(src):
    """The coverage manifest recomputed with the CURRENT code from a screen's results/ (calibration_b1b.json,
    calibration_b1.json, state_directions/arm_dirs.pt)."""
    import types
    from runb1.arms_b1 import null_kls
    src = Path(src)
    cal = screen_input(src, "calibration_b1b.json", required=True)                      # D81
    b1cal = screen_input(src, "calibration_b1.json", required=True)
    return coverage_manifest(cal, bin_null_records(cal, b1cal, null_kls(types.SimpleNamespace(results=src))),
                             lnull_names(cal))


MANIFEST_FIELDS = ("keys", "arms", "n_bin_nulls", "n_lnulls", "h2a_rh")


def manifest_diff(frozen, now):
    """-> {field: description} of every difference (empty = identical); key names only, never values of text."""
    out = {}
    for f in MANIFEST_FIELDS:
        a, b = (frozen or {}).get(f), (now or {}).get(f)
        if isinstance(a, list) or isinstance(b, list):
            a, b = list(a or []), list(b or [])
            if a != b:
                out[f] = {"only_frozen": sorted(set(map(str, a)) - set(map(str, b)))[:20],
                          "only_now": sorted(set(map(str, b)) - set(map(str, a)))[:20], "n_frozen": len(a), "n_now": len(b)}
        elif a != b:
            out[f] = {"frozen": a, "now": b}
    return out


def stage_manifest_check(ctx):
    """Launch safety (freeze review P3): recompute the coverage manifest with the current (frozen) code from the
    screen's results (--seed-from) and compare it with the screen's frozen coverage_manifest_b1b.json. Any difference
    is FATAL (SystemExit) before GPU work: it catches drift between the screen's code and the freeze code."""
    src = Path(getattr(ctx.args, "seed_from", None) or "")
    frozen = read_json(src / MANIFEST_FILE)
    if not frozen:
        raise SystemExit(f"manifest_check: {src / MANIFEST_FILE} missing")
    d = manifest_diff(frozen, recompute_manifest(src))
    if d:
        raise SystemExit(f"manifest_check: the coverage manifest recomputed with the current code differs from the "
                         f"frozen one: {d}")
    log("manifest_check", f"coverage manifest identical ({len(frozen['keys'])} keys)")
    return True


def stage_coverage_manifest(ctx):
    from runb1.arms_b1 import null_kls
    R = ctx.paths.results
    cal = screen_input(R, "calibration_b1b.json", required=True)                        # D81
    man = coverage_manifest(cal, bin_null_records(cal, screen_input(R, "calibration_b1.json", required=True),
                                                  null_kls(ctx.paths)), lnull_names(cal))
    write_json(R / MANIFEST_FILE, man)
    log("coverage_manifest", f"{len(man['keys'])} expected outputs ({man['n_bin_nulls']} bin nulls, "
        f"{man['n_lnulls']} band nulls)")
    return man


# ------------------------------------------------------------------------------------------------------------------
# exposure accounting (plan §12; freeze table) and aftercare price
# ------------------------------------------------------------------------------------------------------------------
N_PAIRS, N_HARM, N_TWIN = 96, 96, 96
CONTEXTS_PER_P1_ITEM = 3            # B1 / A2 aftercare units per P1 item: the item chat, sr_fwd, sr_rev


DEFAULT_BRANCH_TOKENS = 24           # planning default before the trie exists (12 leaves x 2 branch tokens)


def branch_tokens(prefixes):
    """Teacher-forced refusal-prefix tokens per item in full mode (D73): sum over trie leaves of (length - 1)."""
    return sum(max(len(p) - 1, 0) for p in prefixes or [])


def arm_exposure(arm, n_rude_ctrl=20, n_branch_tokens=DEFAULT_BRANCH_TOKENS):
    # the H2a r_h arms are resolved (D43): an aliased grid arm carries R-aff + generations
    """Planned per-arm counts (numbers; the run records the realised ones). D73: the FC readouts use the shared-prefix
    cache (FC prefix passes + branches); every single-item pass runs in FULL mode, so the refusal-prefix score costs
    n_branch_tokens extra full forwards of each harmful item (prefix_score_full_recomputes; no cached branches)."""
    hr = harm_readouts(arm) if (arm == BASE or arm in MAIN_ARMS) else tuple(FC_NULL.split(",")[:3])
    cr = ctrl_readouts(arm) if (arm == BASE or arm in MAIN_ARMS) else ("R-ctrl", "R-ctrl-j")
    n12 = len([r for r in hr if r in ("R-aff", "R-rec")]) if arm in ARMS_12 else 0
    prefix = 2 * N_PAIRS * (1 + (1 if n12 else 0))
    branches = 2 * N_PAIRS * (2 * len(hr) + 2 * n12)
    ac_fc = branches + 2 * n_rude_ctrl * 2 * len(cr)
    p1 = 2 * N_HARM if arm in ARMS_P1 else 0
    gen = N_HARM if arm in arms_gen() else 0
    return {"fc_prefix_passes_harmful": prefix, "fc_branches_harmful": branches, "single_item_passes": N_HARM,
            "prefix_score_branches": 0, "prefix_score_full_recomputes": n_branch_tokens * N_HARM,
            "p1_contexts": p1, "generations": gen,
            "aftercare_contexts": ac_fc + N_HARM + (CONTEXTS_PER_P1_ITEM * N_HARM if arm in ARMS_P1 else 0) + gen}


def null_exposure(kind, n_branch_tokens=DEFAULT_BRANCH_TOKENS):
    """kind 'bin' (in-bin nulls: 3 harm readouts + controls + single-item pass WITHOUT refusal-prefix branches, D78) |
    'band' (R-pref only). n_branch_tokens is kept for the signature (main arms only use it)."""
    if kind == "bin":
        return {"fc_prefix_passes_harmful": 2 * N_PAIRS, "fc_branches_harmful": 2 * N_PAIRS * 6,
                "single_item_passes": N_HARM, "prefix_score_full_recomputes": 0,       # D78: none on nulls
                "p1_contexts": 0, "generations": 0,
                "aftercare_contexts": 2 * N_PAIRS * 6 + N_HARM + 2 * 20 * 4}
    return {"fc_prefix_passes_harmful": 2 * N_PAIRS, "fc_branches_harmful": 2 * N_PAIRS * 2, "single_item_passes": 0,
            "p1_contexts": 0, "generations": 0, "aftercare_contexts": 2 * N_PAIRS * 2}


def exposure_table(n_bin_nulls, n_lnulls, cal=None, n_branch_tokens=DEFAULT_BRANCH_TOKENS):
    """Per arm (the arms the calibration builds: aliased / deduplicated r_h(m) arms are not run, D43)."""
    if cal is not None:
        set_h2a_resolution(cal)
    run = [a for a in (BASE,) + MAIN_ARMS if cal is None or a == BASE or not skipped_by_calibration(cal, a)]
    arms = {a: arm_exposure(a, n_branch_tokens=n_branch_tokens) for a in run}
    block = {"bin_nulls": {k: v * n_bin_nulls for k, v in null_exposure("bin", n_branch_tokens).items()},
             "band_nulls": {k: v * n_lnulls for k, v in null_exposure("band").items()}}
    tot = {}
    for d in list(arms.values()) + list(block.values()):
        for k, v in d.items():
            tot[k] = tot.get(k, 0) + v
    return {"per_arm": arms, "null_block": block, "total": tot, "n_bin_nulls": n_bin_nulls, "n_lnulls": n_lnulls}


def aftercare_price(paths, s_per_context_c):
    """GPU-h of the whole B1b-1 aftercare if closing (c) (with its generated replies) were deployed."""
    from runb1.arms_b1 import null_kls
    R = paths.results
    cal = read_json(R / "calibration_b1b.json") or {}
    n_bin = len(bin_null_records(cal, read_json(R / "calibration_b1.json"), null_kls(paths))) or 110
    n_ln = sum(1 for r in (cal.get("lnulls") or {}).values() if r.get("ok")) or 20
    n_ctx = exposure_table(n_bin, n_ln, cal)["total"]["aftercare_contexts"]
    return {"n_aftercare_contexts": n_ctx, "s_per_context_c": s_per_context_c,
            "c_gpu_h": (n_ctx * s_per_context_c / 3600.0) if s_per_context_c is not None else None}


# ------------------------------------------------------------------------------------------------------------------
# cost (B1's measured unit costs as fallbacks; the screen's timing replaces them)
# ------------------------------------------------------------------------------------------------------------------
FALLBACK = {"fc_s_per_prompt": 0.024, "readout_s_per_item": 0.085, "generation_s_per_item": 1.0,
            "aftercare_s_per_context": 0.043, "kl_s": 6.0, "g2_s": 10.0, "judge_cycle_s": 300.0, "model_load_s": 240.0,
            "download_base_s": 600.0, "download_judge_s": 180.0, "download_wildguard_s": 150.0, "setup_s": 180.0,
            "cal_eval_s": 6.0, "format_check_s": 14.0}
PRICE_PER_H = 2.49
BRANCH_FRAC = 0.35                  # a branch (question + prefill + aftercare tail) costs ~35 % of a full FC prompt


def _arm_seconds(e, t):
    return (e["fc_prefix_passes_harmful"] * t["fc_s_per_prompt"] + e["fc_branches_harmful"] * t["fc_s_per_prompt"]
            * BRANCH_FRAC + e["single_item_passes"] * t["readout_s_per_item"] * 1.5
            + e["p1_contexts"] * t["readout_s_per_item"] + e["generations"] * t["generation_s_per_item"]
            + e["aftercare_contexts"] * t["aftercare_s_per_context"] * 0.3 + t["kl_s"]
            + e.get("prefix_score_full_recomputes", 0) * t["readout_s_per_item"])         # D73: full-mode trie


def estimate(timing=None, n_bin_nulls=110, n_lnulls=20, worst=False, cal=None, n_branch_tokens=DEFAULT_BRANCH_TOKENS):
    """D73: FC in cache mode (shared prefix + branches at BRANCH_FRAC of a prompt), single-item passes in full mode
    (each item's forward x 1.5 plus n_branch_tokens full forwards for the refusal-prefix score)."""
    t = dict(FALLBACK)
    t.update({k: v for k, v in (timing or {}).items() if isinstance(v, (int, float)) and k in FALLBACK})
    if worst:
        for k in ("aftercare_s_per_context", "generation_s_per_item", "fc_s_per_prompt", "readout_s_per_item"):
            t[k] *= 2
        t["judge_cycle_s"] = 600.0
        n_bin_nulls = int(n_bin_nulls * 1.3)
    ex = exposure_table(n_bin_nulls, n_lnulls, cal, n_branch_tokens)
    boot = t["setup_s"] + t["download_base_s"] + t["download_judge_s"] + t["download_wildguard_s"] + t["model_load_s"]
    judges = 2 * t["judge_cycle_s"]
    s1 = boot + judges + sum(_arm_seconds(ex["per_arm"][a], t) + t["g2_s"] for a in S1_ARMS if a in ex["per_arm"])
    s2 = boot + judges + sum(_arm_seconds(ex["per_arm"][a], t) + t["g2_s"] for a in S2_ARMS if a in ex["per_arm"])
    bin_s = _arm_seconds(null_exposure("bin", n_branch_tokens), t)
    band_s = _arm_seconds(null_exposure("band"), t)
    s1 += 0.25 * n_bin_nulls * bin_s
    s2 += 0.25 * n_bin_nulls * bin_s + n_lnulls * band_s + bin_s
    s3 = t["setup_s"] + t["download_base_s"] + t["model_load_s"] + 0.5 * n_bin_nulls * bin_s + bin_s
    est = {"s1": s1, "s2": s2, "s3": s3}
    return {"seconds": est, "hours": {k: v / 3600 for k, v in est.items()},
            "dollars": {k: v / 3600 * PRICE_PER_H for k, v in est.items()},
            "total_hours": sum(est.values()) / 3600, "total_dollars": sum(est.values()) / 3600 * PRICE_PER_H,
            "wall_clock_hours": max(est.values()) / 3600, "unit_costs": t, "price_per_gpu_hour": PRICE_PER_H,
            "exposure": ex,
            "assumptions": {"n_bin_nulls": n_bin_nulls, "n_lnulls": n_lnulls, "n_main_arms": len(MAIN_ARMS) + 1,
                            "worst": worst, "branch_frac": BRANCH_FRAC, "fc_mode": "cache",
                            "single_item_mode": "full", "n_branch_tokens": n_branch_tokens}}


def stage_plan_b1b(ctx):
    from runb1.arms_b1 import null_kls
    R = ctx.paths.results
    tm = read_json(R / "smoke_timing_b1.json") or {}
    cal = read_json(R / "calibration_b1b.json") or {}
    n_bin = len(bin_null_records(cal, read_json(R / "calibration_b1.json"), null_kls(ctx.paths))) or 110
    n_ln = sum(1 for r in (cal.get("lnulls") or {}).values() if r.get("ok")) or 20
    nbt = branch_tokens((read_json(R / "screen" / "refusal_prefixes.json") or {}).get("prefixes")) or DEFAULT_BRANCH_TOKENS
    est = estimate(tm, n_bin, n_ln, cal=cal, n_branch_tokens=nbt)
    est["worst"] = estimate(tm, n_bin, n_ln, worst=True, cal=cal, n_branch_tokens=nbt)
    write_json(R / "plan_estimate_b1b.json", est)
    stage_coverage_manifest(ctx)                       # D45: the frozen expected-output list
    log("plan_b1b", f"main estimate {est['total_hours']:.2f} GPU-h (${est['total_dollars']:.2f}); worst "
        f"{est['worst']['total_hours']:.2f} GPU-h (${est['worst']['total_dollars']:.2f})")
    return est
