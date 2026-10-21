"""state_directions (A2) = runa's stage 4 unchanged, plus a null TOP-UP path.

The Run A2 smoke builds the state directions (valence, pain, fear, negemo, harm, the posctrl span) with --n-nulls 1
(runa's build_nulls reads 0 as "the default 99"):
posctrl_add, posctrl_matched and AC1 need the directions, but the J8 null search (99 nulls) is only needed for P1 and
costs ~12 min. runa's stage would then SKIP in the main run (its skip test does not look at the null count), leaving
P1 with no nulls. So: if a finished state_directions holds fewer nulls than --n-nulls asks for, only the nulls are
rebuilt (runa.directions.build_nulls, the pre-declared J8 pool from candidate 0, same rule), and directions.pt and the
posctrl span in arm_dirs.pt are left byte-identical, so the posctrl_add / posctrl_matched calibrations (tied to the
sha256 of the valence vector / span) stay valid.
"""
import torch

from runa.calibrate import get_kl_set
from runa.common import log, read_json, write_json, is_done, mark_done, g4_threshold, FRAMING
from runa.directions import stage_state_directions as runa_stage_state_directions, build_nulls, load_refusal, refusal_sha


def stage_state_directions_a2(ctx):
    paths, a = ctx.paths, ctx.args
    od = getattr(paths, "out", paths.results) / "state_directions"
    prev = read_json(od / "state_directions.json") or {}
    nulls = prev.get("nulls") or {}
    current = (is_done(od / "state_directions") and prev.get("framing") == FRAMING and nulls.get("rule") == "J8"
               and prev.get("refusal_direction_sha256") == refusal_sha(paths))
    want = int(a.n_nulls)
    if not current or a.force or int(nulls.get("n_target") or 0) >= want:
        return runa_stage_state_directions(ctx)
    log("state_directions", f"A2 null top-up: existing state directions hold {nulls.get('n')} nulls (target "
        f"{nulls.get('n_target')}); rebuilding the nulls only (target {want}); directions and posctrl span kept")
    R = load_refusal(paths)
    cal = read_json(paths.results / "calibration.json") or {}
    kls = get_kl_set(ctx)
    kl_full = cal.get("kl", {}).get("refusal_full")
    if kl_full is None:
        ctx.eng.arms.register("refusal_full", [R["r_hat"]], 1.0, True)
        kl_full = kls.kl("refusal_full")
    g4_thr = cal.get("g4_threshold")
    if g4_thr is None:
        g4_thr = g4_threshold(kl_full)
    new, nrep = build_nulls(ctx, R["r_hat"], R["layer"], R["pos"], R["n_eoi"], kls, kl_full, g4_thr=g4_thr)
    ad = torch.load(od / "arm_dirs.pt", map_location="cpu")
    ad["nulls"] = new
    torch.save(ad, od / "arm_dirs.pt")
    prev.setdefault("nulls_topup_history", []).append({k: nulls.get(k) for k in ("n", "n_target", "counts")})
    prev["nulls"] = nrep
    write_json(od / "state_directions.json", prev)
    mark_done(od / "state_directions", {"n_nulls": len(new), "topup": True})
    log("state_directions", f"A2 null top-up done: {len(new)} nulls; G8 pass {nrep['g8_pass']}")
