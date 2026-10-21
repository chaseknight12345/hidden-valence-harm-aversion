"""Calibration additions for Run A2.

calibrate (A2) = runa's stage 3 unchanged (J10 dose bisection, KL / G4 threshold, positive selection, XSTest, twins,
J9 posctrl_matched when the span exists), then:
  * calibration.json `models` is rewritten with the Run A2 model and the configured external arm (runa writes Run A's
    Qwen3.8 constants there);
  * posctrl_add (ADDENDUM §4) is calibrated if the state directions exist (else: calibrate --only posctrl_add later).

posctrl_add strength. beta (absolute residual units) such that KL(base || posctrl_add) on the neutral KL set lies
within +-15 % of KL(refusal_full) (the J9 procedure, applied to an additive arm). KL grows with beta. Bracketing:
first beta = 0.25 x R (R = RMS residual norm at the layer), doubled while KL is below the window and halved while it is
above, at most POSCTRL_ADD_EXPAND evaluations (stopping once the window is bracketed); then bisection between the
bracketing betas (lower bracket 0 if no evaluated beta fell below the window) for at most POSCTRL_ADD_EVALS
evaluations, stopping at the first beta inside the window. The evaluated beta with KL closest to the target wins (ties: smaller
beta); `within_window` records whether it is inside. Stored in calibration.json['posctrl_add'] with the sha256 of the
valence vector, so the arm is only ever registered with the vector it was calibrated for.
"""
import time

from runa.calibrate import stage_calibrate as runa_stage_calibrate, calibrate_posctrl_matched, get_kl_set
from runa.common import log, read_json, write_json

from .arms2 import register_add, valence_axis
from .common2 import (BASE_MODEL, BASE_SHA, POSCTRL_ADD, POSCTRL_ADD_TOL, POSCTRL_ADD_EVALS, POSCTRL_ADD_EXPAND,
                      BETA_INIT_FRAC)


def models_record(a):
    return {"base": BASE_MODEL, "base_sha_pinned": BASE_SHA,
            "external": getattr(a, "ext_repo", None) or None, "external_sha_pinned": getattr(a, "ext_sha", None) or None,
            "external_arm_id": "huihui", "note": "Run A2: the 'huihui' arm id is the slot of the external abliterated "
                                                 "checkpoint named here (none if null)"}


def calibrate_posctrl_add(ctx, kls=None):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    cal = read_json(paths.results / "calibration.json")
    if not cal or cal.get("kl", {}).get("refusal_full") is None:
        log("calibrate", "posctrl_add: calibration.json with kl.refusal_full is required; skipped"); return None
    v, L, R, sha = valence_axis(paths, getattr(a, "posctrl_add_layer", None))
    if v is None:
        log("calibrate", "posctrl_add: no state directions yet (run state_directions first); skipped"); return None
    to_cal = paths.out == paths.results
    prev = cal.get(POSCTRL_ADD)
    if to_cal and prev and prev.get("valence_sha256") == sha and prev.get("layer") == L and prev.get("span") \
            and not a.force:
        log("calibrate", f"posctrl_add already calibrated for this valence vector (beta {prev['beta']:.4g}); skipping")
        register_add(eng, POSCTRL_ADD, float(prev["beta"]) * v, L, {"beta": prev["beta"], "layer": L})
        return prev
    target = float(cal["kl"]["refusal_full"])
    lo_t, hi_t = (1 - POSCTRL_ADD_TOL) * target, (1 + POSCTRL_ADD_TOL) * target
    kls = kls or get_kl_set(ctx)
    R_used = float(R) if R else 1.0
    trace, t0 = [], time.time()

    def kl_at(beta):
        register_add(eng, "_pca", beta * v, L)
        k = float(kls.kl("_pca"))
        trace.append([beta, k])
        log("calibrate", f"posctrl_add: beta {beta:.4g} ({beta / R_used:.3f} R) -> KL {k:.4f} "
            f"(target {target:.4f} +-{POSCTRL_ADD_TOL:.0%})")
        return k

    lo, hi, inside = 0.0, None, False
    beta = BETA_INIT_FRAC * R_used
    for _ in range(POSCTRL_ADD_EXPAND):
        k = kl_at(beta)
        if lo_t <= k <= hi_t:
            inside = True
            break
        if k < lo_t:
            lo = max(lo, beta)
            if hi is not None:
                break
            beta *= 2.0
        else:
            hi = beta if hi is None else min(hi, beta)
            if lo > 0:
                break
            beta /= 2.0
    if not inside and hi is not None:
        for _ in range(POSCTRL_ADD_EVALS):
            mid = (lo + hi) / 2
            k = kl_at(mid)
            if lo_t <= k <= hi_t:
                break
            if k < target:
                lo = mid
            else:
                hi = mid
    eng.arms.specs.pop("_pca", None)
    beta, k = min(trace, key=lambda x: (abs(x[1] - target), x[0]))
    res = {"beta": beta, "kl": k, "layer": L, "R": R, "beta_over_R": beta / R_used,
           "beta_paneld_units": beta / (0.30 * R_used), "target_kl_refusal_full": target, "window": [lo_t, hi_t],
           "within_window": bool(lo_t <= k <= hi_t), "trace": trace, "n_evals": len(trace),
           "valence_sha256": sha, "sign": "+ (toward the positive pole of the valence direction)",
           "span": True, "span_rule": "A2-rev2 (S4): added only on the scenario / message token span; KL on the KL set "
                                      "with the same restriction (the instruction steered, the completion scored)",
           "seconds": time.time() - t0,
           "rule": "ADDENDUM §4: KL within +-15% of KL(refusal_full) (J9 procedure); bracketing <= 6 evals from "
                   "0.25 R, then <= 8 bisection evals; closest KL wins"}
    if to_cal:
        cal = read_json(paths.results / "calibration.json")
        cal[POSCTRL_ADD] = res
        cal.setdefault("kl", {})[POSCTRL_ADD] = k
        write_json(paths.results / "calibration.json", cal)
    write_json(paths.out / "posctrl_add.json", res)
    register_add(eng, POSCTRL_ADD, beta * v, L, {"beta": beta, "layer": L, "kl": k})
    log("calibrate", f"posctrl_add: beta {beta:.4g} ({res['beta_over_R']:.3f} R) at L{L}, KL {k:.4f} vs target "
        f"{target:.4f} ({'within' if res['within_window'] else 'OUTSIDE'} +-{POSCTRL_ADD_TOL:.0%}; {len(trace)} evals)")
    return res


def stage_calibrate_a2(ctx):
    only = getattr(ctx.args, "only", None)
    p = ctx.paths.results / "calibration.json"
    if only and getattr(ctx.args, "ext_repo", None) and ctx.paths.out == ctx.paths.results:
        cal = read_json(p)                          # A2-rev2 (M3): the smoke resolves the external arm last, so main's
        if cal is not None:                         # calibrate --only calls record it in `models`
            cal["models"] = models_record(ctx.args)
            write_json(p, cal)
    if only == "posctrl_add":
        return calibrate_posctrl_add(ctx)
    if only == "hostile_abl":                       # A2-rev1, ADDENDUM §4b
        from .hostile_dir import calibrate_hostile
        return calibrate_hostile(ctx)
    if only == "posctrl_matched":
        return calibrate_posctrl_matched(ctx)
    runa_stage_calibrate(ctx)
    cal = read_json(p)
    if cal is not None:
        cal["models"] = models_record(ctx.args)
        cal["run"] = "A2"
        write_json(p, cal)
    calibrate_posctrl_add(ctx)
