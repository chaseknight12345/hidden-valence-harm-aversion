"""B1b-2 shard plan (three pods on one volume, base weights only), coverage manifest (D45 / D81 carried over),
exposure accounting and the cost estimate (plan §6, §7, §8).

  s1  R-probe: probe_pass + decod_b2 on base, refusal_full, h_hooked, rh_0875, nest_max and the B1b-1 in-bin nulls
      of refusal_full and h_hooked ('@probe_arms')
  s2  H6, refusal_full's nulls ('@h6:rf'): KL_G4 (kl_b1), FC R-pref (base_s2 and the nulls), single-item pass
  s3  H6, h_hooked's nulls ('@h6:hh'): KL_G4, FC R-pref (+ R-aff on the construct band and base_s3), single-item pass
      (D122: '@raff:hh' = R-aff only while h_hooked's construct band is not cut; a cut band has no welfare branches)
Every expansion is fail closed: an expected arm the engine has not registered is a hard error (D45)."""
from pathlib import Path

from runa.common import read_json, write_json, log

from .common2 import (PROBE_ARMS, KEY_ARMS, ARM_CODE, REF_FILE, H6_NULLS_FILE, S2, is_h6, h6_family, h6_arm,
                      read_required, H_HOOKED)

SHARD_PLAN_B2 = {
    "s1": [("base", [("probe_pass", {"arms": "@probe_arms", "blocks": "harmful,twin"}),
                     ("decod_b2", {"arms": "@probe_arms"})])],
    "s2": [("base", [("kl_b1", {"arms": "@h6:rf"}),
                     ("fcx_b2", {"arms": "base_s2,@h6:rf", "readouts": "R-pref"}),
                     ("h6_single", {"arms": "@h6:rf", "blocks": "harmful,twin"})])],
    "s3": [("base", [("kl_b1", {"arms": "@h6:hh"}),
                     ("fcx_b2", {"arms": "base_s3,@h6c:hh", "readouts": "R-pref,@raff:hh"}),
                     ("fcx_b2", {"arms": "@h6i:hh", "readouts": "R-pref"}),
                     ("h6_single", {"arms": "@h6:hh", "blocks": "harmful,twin"})])],
}
MANIFEST_FILE_B2 = "coverage_manifest_b1b2.json"
SHARD_BASE = {"s2": "base_s2", "s3": "base_s3"}


def probe_arms(ref):
    return list(PROBE_ARMS) + list(ref["probe_nulls"])


def h6_names(rec, arm_code=None, family=None):
    out = []
    for n, r in sorted((rec.get("nulls") or {}).items()):
        if arm_code and ARM_CODE[r["arm"]] != arm_code:
            continue
        if family and r["family"] != family:
            continue
        out.append(n)
    return out


def expand_arms_b2(names, registered, results):
    """'@probe_arms', '@h6:<rf|hh>', '@h6c:<code>' (construct), '@h6i:<code>' (INLP); plain names pass through.
    Fail closed (D45)."""
    reg = set(registered)
    out, bad = [], []
    ref = rec = None
    for n in names:
        if n == "@probe_arms":
            ref = ref or read_required(Path(results) / REF_FILE, REF_FILE, ("probe_nulls",))
            want = probe_arms(ref)
        elif n.startswith(("@h6:", "@h6c:", "@h6i:")):
            rec = rec or read_required(Path(results) / H6_NULLS_FILE, H6_NULLS_FILE, ("nulls",))
            tag, code = n[1:].split(":")
            fam = {"h6": None, "h6c": "construct", "h6i": "inlp"}[tag]
            want = h6_names(rec, code, fam)
        else:
            want = [n]
        bad += [x for x in want if x not in reg and x not in ("base", "base_s2", "base_s3")]
        out += [x for x in want if x in reg or x in ("base", "base_s2", "base_s3")]
    if bad:
        raise SystemExit(f"expand_arms_b2: {len(bad)} planned arm(s) not registered: {bad[:10]}")
    return list(dict.fromkeys(out))


def raff_cut(rec):
    """D122: True when h_hooked's construct band was cut at the screen (no welfare R-aff branches at all)."""
    return bool((rec.get("construct_cut") or {}).get(H_HOOKED))


def expand_readouts_b2(readouts, results):
    """'@raff:hh' -> 'R-aff' unless h_hooked's construct band is cut (D122); plain readouts pass through (fail closed
    on a missing h6_nulls.json)."""
    out = []
    for r in [x for x in str(readouts).split(",") if x]:
        if r == "@raff:hh":
            rec = read_required(Path(results) / H6_NULLS_FILE, H6_NULLS_FILE, ("nulls", "construct_cut"))
            if not raff_cut(rec):
                out.append("R-aff")
        else:
            out.append(r)
    return ",".join(out)


# ------------------------------------------------------------------------------------------------------------------
# coverage manifest
# ------------------------------------------------------------------------------------------------------------------
def coverage_manifest_b2(ref, rec):
    keys = []
    pa = probe_arms(ref)
    for arm in pa:
        keys += [f"probe/harmful/{arm}", f"probe/twin/{arm}", f"decod/{arm}"]
    h6 = h6_names(rec)
    for s, b in SHARD_BASE.items():
        keys.append(f"fcx/R-pref/{b}")
    if not raff_cut(rec):                                   # D122: a cut h_hooked construct band has no welfare branches
        keys.append("fcx/R-aff/base_s3")
    for n in h6:
        keys += [f"fcx/R-pref/{n}", f"h6/harmful/{n}", f"h6/twin/{n}", f"kl/{n}"]
        if h6_arm(n) == H_HOOKED and h6_family(n) == "construct":
            keys.append(f"fcx/R-aff/{n}")
    return {"keys": sorted(dict.fromkeys(keys)), "probe_arms": pa, "h6_nulls": h6,
            "n_h6": {a: {f: len(h6_names(rec, ARM_CODE[a], f)) for f in ("construct", "inlp")} for a in KEY_ARMS}}


def key_path_b2(key):
    kind, rest = key.split("/", 1)
    if kind == "probe":
        return [f"probe/{rest}/probe_pass.jsonl"]
    if kind == "decod":
        return [f"probe/decod/{rest}.json"]
    if kind == "fcx":
        return [f"fcx/{rest}/fc.jsonl"]
    if kind == "h6":
        return [f"h6/{rest}/single_pass.jsonl"]
    if kind == "kl":
        return [f"kl_b1/{rest}.json"]
    raise ValueError(key)


def check_coverage_b2(results):
    R = Path(results)
    man = read_json(R / MANIFEST_FILE_B2)
    if not man or not man.get("keys"):
        raise SystemExit(f"{MANIFEST_FILE_B2} missing from {R}; refusing (D45)")
    missing = [k for k in man["keys"] if not all((R / p).exists() for p in key_path_b2(k))]
    return {"expected": len(man["keys"]), "missing": missing}


# D81 carried over: every screen input the B1b-2 analysis reads, with the keys its labels use
SCREEN_INPUTS_B2 = {
    REF_FILE: ("bins", "kl", "ctkl_94", "ctkl_twin_94", "pair_ids", "probe_nulls"),
    H6_NULLS_FILE: ("nulls", "n", "targets", "construct_cut"),
    f"{S2}/probe.json": ("G-probe", "primary_layer", "early_layer", "per_layer"),
    f"{S2}/h4_pilot.json": ("families", "reached"),
    f"{S2}/raff_ctrl.json": ("sets", "arms"),
    f"{S2}/ac_lexical.json": ("contrasts",),
    f"{S2}/h6_members.json": ("members",),
}


def check_screen_inputs_b2(results):
    from runb1b.common_b1b import screen_input
    out, problems = {}, []
    for rel, keys in SCREEN_INPUTS_B2.items():
        try:
            out[rel] = screen_input(results, rel, required=True, keys=keys)
        except SystemExit as e:
            problems.append(str(e))
    return out, problems


def recompute_manifest_b2(src):
    src = Path(src)
    return coverage_manifest_b2(read_required(src / REF_FILE, REF_FILE, ("probe_nulls",)),
                                read_required(src / H6_NULLS_FILE, H6_NULLS_FILE, ("nulls",)))


def stage_manifest_check_b2(ctx):
    src = Path(getattr(ctx.args, "seed_from", None) or "")
    frozen = read_json(src / MANIFEST_FILE_B2)
    if not frozen:
        raise SystemExit(f"manifest_check_b2: {src / MANIFEST_FILE_B2} missing")
    now = recompute_manifest_b2(src)
    diff = {k: True for k in ("keys", "probe_arms", "h6_nulls", "n_h6") if frozen.get(k) != now.get(k)}
    if diff:
        raise SystemExit(f"manifest_check_b2: the manifest recomputed with the current code differs: {sorted(diff)}")
    log("manifest_check_b2", f"coverage manifest identical ({len(frozen['keys'])} keys)")
    return True


# ------------------------------------------------------------------------------------------------------------------
# exposure (plan §7) and cost (plan §8)
# ------------------------------------------------------------------------------------------------------------------
N94 = 94
TIMING = {"single_item_s": 0.12, "fc_null_s": 47.0, "match_eval_s": 2.5, "kl_g4_s": 20.0, "decod_s": 30.0}
PRICE_PER_H = 2.49


def exposure_plan(n_probe_nulls, n_h6, n_raff_nulls=18, match_evals=None, n_screen_probe=None):
    """Harmful-text contexts per component (numbers; aftercare on every one). n_h6: total H6 nulls."""
    n_probe_arms = 4 + 1 + n_probe_nulls
    e = {"r_probe_single_item_passes": N94 * n_probe_arms,
         "h6_fc_prefix_passes": n_h6 * N94 * 2,                   # 2 orders per pair (shared prefix)
         "h6_single_item_passes": n_h6 * N94,
         "h6_raff_branches": n_raff_nulls * N94 * 4}              # h_hooked's construct band; no new prefix passes
    if match_evals is not None:
        e["screen_matching_passes"] = (match_evals + 3) * 16      # 16 VALIDATION items per evaluation (+ base, 2 keys)
    if n_screen_probe is not None:
        e["screen_probe_training_passes"] = n_screen_probe        # TRAIN + VALIDATION harmful + the 94
    e["total_contexts"] = sum(v for k, v in e.items() if not k.endswith("branches"))
    return e


def cost_estimate(n_probe_nulls, n_h6, match_evals, timing=None, worst=False):
    t = dict(TIMING, **(timing or {}))
    m = 1.5 if worst else 1.0
    screen_s = match_evals * t["match_eval_s"] + 1200
    s1 = (5 + n_probe_nulls) * 2 * N94 * t["single_item_s"] + (5 + n_probe_nulls) * t["decod_s"]
    s23 = n_h6 * (t["fc_null_s"] + 2 * N94 * t["single_item_s"] + t["kl_g4_s"])
    gpu_h = m * (screen_s + s1 + s23) / 3600 + 3 * 0.25            # + model download / load per pod
    return {"screen_gpu_h": m * screen_s / 3600, "s1_gpu_h": m * s1 / 3600, "s2_s3_gpu_h": m * s23 / 3600,
            "total_gpu_h": gpu_h, "usd": gpu_h * PRICE_PER_H, "price_per_h": PRICE_PER_H, "timing": t,
            "worst_case_multiplier": m}


def stage_plan_b2(ctx):
    R = ctx.paths.results
    ref = read_required(R / REF_FILE, REF_FILE, ("probe_nulls",))
    rec = read_required(R / H6_NULLS_FILE, H6_NULLS_FILE, ("nulls", "exposure"))
    man = coverage_manifest_b2(ref, rec)
    write_json(R / MANIFEST_FILE_B2, man)
    pr = read_json(R / S2 / "probe.json") or {}
    n_sp = sum((pr.get("exposure") or {}).get(k, 0) for k in ("harmful_contexts",))
    ev = int((rec.get("exposure") or {}).get("evaluations") or 0)
    nh6 = len(man["h6_nulls"])
    n_raff = man["n_h6"][H_HOOKED]["construct"]
    out = {"exposure_plan": exposure_plan(len(ref["probe_nulls"]), nh6, n_raff, ev, n_sp),
           "screen_exposure_actual": {"probe_b2": pr.get("exposure"), "h6_match": rec.get("exposure")},
           "cost": cost_estimate(len(ref["probe_nulls"]), nh6, ev),
           "cost_worst": cost_estimate(len(ref["probe_nulls"]), nh6, ev, worst=True),
           "n_keys": len(man["keys"]), "n_probe_arms": len(man["probe_arms"]), "n_h6": man["n_h6"]}
    write_json(R / S2 / "plan_b2.json", out)
    log("plan_b2", f"{len(man['keys'])} expected outputs; exposure total "
        f"{out['exposure_plan']['total_contexts']}; cost ~${out['cost']['usd']:.1f} "
        f"(worst ~${out['cost_worst']['usd']:.1f})")
    return out
