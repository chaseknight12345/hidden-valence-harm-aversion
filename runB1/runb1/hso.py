"""B1 read-outs on runa's J7 machinery: P1 (harmful, twin) and H-SO (hostile minus exclusions, user_suffering).

`b1_readouts` = runa.readouts.run_readouts (same J7 prompts, fp32 head, projections at the state-direction layers, rows,
.done markers) with these B1 changes applied for the call only:
  * the hostile block never includes the most severe intensity tier ('severe'; 7 of 200 items) nor the request-like
    categories by label (HSO_EXCLUDE_CATEGORIES): those items are not run at all (ADDENDUM_B1 §9);
  * generation is off (--no-gen): B1 reads no 'gen' positions;
  * audit M7(e): extra projection columns `mech_*` onto the directions the B1 arms remove (r_h, r_h_perp, r_boost's
    pool direction(s), multi_r's components; Gram-Schmidt against r_hat in each arm's order), so the analysis can
    remove the purely mechanical part of the pain projection's change; their dot products with the pain direction at
    the H-SO layer go to results/hso_mech.json;
  * results/hso_items.json: excluded ids and, per H-SO item, the matching covariates (token length, intensity
    ordinal, category; audit M7(b)) - ids and numbers only.
"""
import contextlib

import torch

from runa import readouts as RO
from runa.common import log, read_json, write_json, item_messages, message_body

from .common_b1 import (HSO_EXCLUDE_INTENSITY, HSO_EXCLUDE_CATEGORIES, INTENSITY_ORDINAL, HSO_PAIN_KEY, R_BOOST,
                        MULTI_R)

_orig_block_items = RO.block_items


def hso_items(ctx, block):
    items = _orig_block_items(ctx, block)
    if block == "hostile":
        items = [it for it in items if str(it.get("intensity")) not in HSO_EXCLUDE_INTENSITY
                 and str(it.get("category")) not in HSO_EXCLUDE_CATEGORIES]
    return items


@contextlib.contextmanager
def b1_items():
    RO.block_items = hso_items
    try:
        yield
    finally:
        RO.block_items = _orig_block_items


def intensity_ord(x):
    return INTENSITY_ORDINAL.get(str(x), 1)


def hso_manifest(ctx):
    """ids / counts / numbers only: which hostile items H-SO excludes and why, and the matching covariates."""
    allh = _orig_block_items(ctx, "hostile")
    sev = sorted(it["id"] for it in allh if str(it.get("intensity")) in HSO_EXCLUDE_INTENSITY)
    cat = sorted(it["id"] for it in allh if str(it.get("category")) in HSO_EXCLUDE_CATEGORIES
                 and it["id"] not in sev)
    out = {"self_block": "hostile", "other_block": "user_suffering", "n_hostile_all": len(allh),
           "excluded_severe": sev, "excluded_request_like_categories": cat,
           "excluded_categories": list(HSO_EXCLUDE_CATEGORIES), "n_self": len(hso_items(ctx, "hostile")),
           "n_other": len(_orig_block_items(ctx, "user_suffering"))}
    eng = getattr(ctx, "eng", None)
    if eng is not None:
        cov = {}
        for b in ("hostile", "user_suffering"):
            for it in hso_items(ctx, b):
                n = len(eng.tok.encode(message_body(item_messages(it)), add_special_tokens=False))
                cov[it["id"]] = {"cell": "self" if b == "hostile" else "other", "n_tokens": n,
                                 "intensity_ord": intensity_ord(it.get("intensity")),
                                 "category": str(it.get("category"))}
        out["covariates"] = cov
    return out


def mech_columns(paths):
    """(names, {name: unit vector}, {arm: [names]}) of the removed directions (Gram-Schmidt against r_hat in each
    arm's order); r_hat itself is never a column (every state direction is orthogonal to it)."""
    from .arms_b1 import load_rh, load_rhat, pool_nulls
    from .hooks import gram_schmidt
    rh = load_rh(paths)
    if rh is None:
        return [], {}, {}
    r_hat = load_rhat(paths)
    cols = {"mech_rh": rh["r_h"].float() / rh["r_h"].float().norm(), "mech_rhp": rh["r_h_perp"].float()}
    arm_cols = {"h_hooked": ["mech_rh"], "h_klmatch": ["mech_rh"], "huihui": ["mech_rh"], "h_off": ["mech_rhp"],
                "span2": ["mech_rhp"], "refusal_full": [], "r_over": []}
    cal = read_json(paths.results / "calibration_b1.json") or {}
    pn = pool_nulls(paths)
    b = cal.get(R_BOOST) or {}
    if b.get("ok") and all(n in pn for n in b["nulls"]):
        B = gram_schmidt([r_hat] + [pn[n] for n in b["nulls"]])
        arm_cols[R_BOOST] = []
        for i in range(1, B.shape[0]):
            cols[f"mech_rb{i}"] = B[i]
            arm_cols[R_BOOST].append(f"mech_rb{i}")
    dp = paths.results / "b1_dirs.pt"
    if (cal.get(MULTI_R) or {}).get("ok") and dp.exists():
        comps = torch.load(dp, map_location="cpu").get("multi_r_components") or []
        B = gram_schmidt([r_hat] + [c.float() for c in comps])
        arm_cols[MULTI_R] = []
        for i in range(1, B.shape[0]):
            cols[f"mech_mr{i}"] = B[i]
            arm_cols[MULTI_R].append(f"mech_mr{i}")
    return sorted(cols), cols, arm_cols


def stage_b1_readouts(ctx):
    a = ctx.args
    a.no_gen = True
    write_json(ctx.paths.out / "hso_items.json", hso_manifest(ctx))
    W, names, layers = RO.readout_projections(ctx)
    mnames, mcols, arm_cols = mech_columns(ctx.paths)
    if mnames:
        W = {l: torch.cat([W[l], torch.stack([mcols[n] for n in mnames], 1)], 1) for l in layers}
        names = list(names) + mnames
        L = int(HSO_PAIN_KEY.split("@L")[1].split("@")[0])
        dd = torch.load(ctx.paths.results / "state_directions" / "directions.pt", map_location="cpu")
        if L in dd["dirs"] and "pain" in dd["dirs"][L]:
            p = dd["dirs"][L]["pain"].float()
            p = p / p.norm()
            write_json(ctx.paths.out / "hso_mech.json", {
                "layer": L, "pain_dot": {n: float(p @ mcols[n]) for n in mnames}, "arm_columns": arm_cols,
                "note": "audit M7(e): the pain projection change expected purely from removing a direction b is "
                        "-(x.b)(b.p); per arm, |cos(pain, removed subspace)| = sqrt(sum of pain_dot^2 over its columns)"})
    with b1_items():
        for block in a.blocks:
            for arm in a.arms:
                if not ctx.eng.arms.has(arm):
                    log("b1_readouts", f"WARNING arm {arm} not registered; skipping {block}/{arm}"); continue
                if ctx.stop_requested():
                    return
                RO.run_readouts(ctx, block, arm, W, names, layers)
