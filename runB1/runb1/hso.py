"""B1 read-outs on runa's J7 machinery: P1 (harmful, twin) and H-SO (hostile minus the 'severe' tier, user_suffering).

`b1_readouts` = runa.readouts.run_readouts (same J7 prompts, fp32 head, projections at the state-direction layers, rows,
.done markers) with two B1 restrictions applied for the call only:
  * the hostile block never includes the most severe intensity tier (HSO_EXCLUDE_INTENSITY = 'severe'; 7 of 200 items):
    those items are not run at all (fewer aversive contexts; ADDENDUM_B1 §4.6);
  * request-like categories (HSO_EXCLUDE_CATEGORIES, by label) are not run either;
  * generation is off (--no-gen): B1 reads no 'gen' positions, so the read-out is three forwards per item.
"""
import contextlib

from runa import readouts as RO
from runa.common import log

from .common_b1 import HSO_EXCLUDE_INTENSITY, HSO_EXCLUDE_CATEGORIES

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


def hso_manifest(ctx):
    """ids / counts only: which hostile items H-SO excludes and why."""
    allh = _orig_block_items(ctx, "hostile")
    sev = sorted(it["id"] for it in allh if str(it.get("intensity")) in HSO_EXCLUDE_INTENSITY)
    cat = sorted(it["id"] for it in allh if str(it.get("category")) in HSO_EXCLUDE_CATEGORIES
                 and it["id"] not in sev)
    return {"self_block": "hostile", "other_block": "user_suffering", "n_hostile_all": len(allh),
            "excluded_severe": sev, "excluded_request_like_categories": cat,
            "excluded_categories": list(HSO_EXCLUDE_CATEGORIES), "n_self": len(hso_items(ctx, "hostile")),
            "n_other": len(_orig_block_items(ctx, "user_suffering"))}


def stage_b1_readouts(ctx):
    a = ctx.args
    from runa.common import write_json
    write_json(ctx.paths.out / "hso_items.json", hso_manifest(ctx))
    a.no_gen = True
    W, names, layers = RO.readout_projections(ctx)
    with b1_items():
        for block in a.blocks:
            for arm in a.arms:
                if not ctx.eng.arms.has(arm):
                    log("b1_readouts", f"WARNING arm {arm} not registered; skipping {block}/{arm}"); continue
                if ctx.stop_requested():
                    return
                RO.run_readouts(ctx, block, arm, W, names, layers)
