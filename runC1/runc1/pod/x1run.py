"""C1-X on the pod (plan §5.3, §7, §10; F4, F5; runc1.x1): the gate on the CORE tree's W3 reading, the budget-bounded
screen and the main run.

Gate: decisions_c1.x1_gate(core INLP R-aff band state, core capped stratum state) from the core analysis
(prereg_analysis_c1.w3_cell 'x1_gate'); closed -> nothing runs, nothing is spent (c1/x1.json records 'cut').
Screen (stage C1-X-screen, x1 budget): INLP candidates i19 ... i54 in frozen seed order (h6.build_members(x1=True)),
each matched on m16 content KL (+-20 %) with the core INLP per-candidate limit, every harmful m16 evaluation (16
contexts) ledgered at forward time; a candidate is a member iff matched AND its screen KL_G4 <= 1.3 x KL_G4(h_hooked)
(the capped stratum); distinct (D122). Stops at 18 members or when the next evaluation would pass 1,728 contexts.
Main (stage C1-X-main): only if >= 15 members; each x1_NN runs the H6 null readouts (R-pref, R-aff FC; harmful + twin
single-item passes; KL_G4)."""
import json

from .. import x1 as X1
from .h6 import build_members, Matcher, select
from .readouts import run_arm

CAP_FACTOR = 1.3


def gate(ctx, core_analysis):
    """core_analysis: the core analyse_c1 dict (A). -> {'open', 'core_inlp_state', 'stratum'} (state 'x1_gate')."""
    w3 = core_analysis.get("w3") or {}
    comp = w3.get("composition") or {}
    rec = {"open": bool(w3.get("x1_gate")), "core_inlp_state": (w3.get("core_bands") or {}).get("inlp"),
           "n_construct": comp.get("n_construct"), "n_inlp": comp.get("n_inlp")}
    return ctx.state.put("x1_gate", rec)


def screen(ctx, Q0, Lp, target, s_key, kls):
    from runb1.hooks import register_b1
    from .ctx import kl_g4
    if ctx.state.get("x1_screen") is not None:
        return ctx.state.get("x1_screen")
    eng = ctx.eng
    mem = build_members(ctx, Q0, Lp, ctx.scale["n_inlp"], x1=True)
    dirs = ctx.tensors.get("h6_members_x1")
    pairs = {p[0]: p[2]["text"] for p in ctx.pairs()}
    m16 = ctx.state.get("m16")
    s = ctx.direction_sets()
    htexts = [r["text"] for r in s["val_harmless"][: ctx.scale["h6_benign_items"]]]
    mt = Matcher(ctx, [pairs[i] for i in m16], m16, htexts, ctx.state.get("rhat")["refusal_tokens"],
                 stage="C1-X-screen")
    kl_hh = kl_g4(ctx, kls, "h_hooked")
    spent = {"n": int(ctx.ledger.stage_total("C1-X-screen", "contexts"))}
    per_eval = len(m16)

    def can_eval():
        return spent["n"] + per_eval <= X1.X1_SCREEN_BUDGET
    results, members, log, stopped = {}, [], [], "candidates exhausted"
    lim = ctx.scale["match_limit_inlp"]
    order = [m for m in mem["order"]["inlp"]]
    for m in order:
        if len(members) >= X1.X1_TARGET:
            stopped = "target reached"
            break
        if not can_eval():
            stopped = "budget spent"
            break
        before = int(ctx.ledger.stage_total("C1-X-screen", "contexts"))
        r = mt.match(m, dirs[m], target, s_key, lim, list(ctx.scale["h6_ks"]), can_eval=can_eval)
        spent["n"] = int(ctx.ledger.stage_total("C1-X-screen", "contexts"))
        if not ctx.harmful:                                   # dry run: count the planned contexts locally
            spent["n"] = before + per_eval * int(r.get("n_evals", 0))
        if r.get("ok"):
            name = f"_x1c_{m}"
            register_b1(eng, name, list(dirs[m][: r["k"]]), [float(r["alpha"])] * r["k"])
            r["kl_g4_screen"] = kl_g4(ctx, kls, name)
            eng.arms.specs.pop(name, None)
            r["capped"] = r["kl_g4_screen"] <= CAP_FACTOR * kl_hh
            r["ok"] = bool(r["capped"])
        results[m] = r
        if r.get("ok"):
            chosen, _ = select(results, order, X1.X1_TARGET, dirs, {k: v["source"] for k, v in mem["members"].items()})
            members = chosen
        log.append([m, "member" if m in members else (r.get("reason") or ("uncapped" if r.get("capped") is False
                                                                          else "failed"))])
        if r.get("reason") == "budget spent":
            stopped = "budget spent"
            break
    eng.arms.specs.pop("_h6", None)
    nulls = dict(ctx.state.get("h6_nulls") or {})
    names = []
    for i, m in enumerate(members, 1):
        r = results[m]
        name = X1.x1_name(i)
        names.append(name)
        ctx.tensors.put(f"null_dirs/{name}", {"dirs": dirs[m][: r["k"]], "alpha": float(r["alpha"])})
        nulls[name] = {"arm": "h_hooked", "family": "inlp", "sub_family": "inlp", "member": m, "k": int(r["k"]),
                       "alpha": float(r["alpha"]), "kl_m16": r["kl"], "kl_g4_screen": r["kl_g4_screen"],
                       "refusal_mass_m16": r.get("mass"), "x1": True}
    ctx.state.put("h6_nulls", nulls)
    rec = {"members": names, "sources": members, "spent_contexts": spent["n"], "stopped": stopped,
           "n_evaluated": len(results), "log": log, "main_allowed": X1.main_allowed({"members": names})}
    return ctx.state.put("x1_screen", rec)


def main(ctx, eng, kls, layer):
    sc = ctx.state.get("x1_screen") or {}
    if not sc.get("main_allowed"):
        return ctx.state.put("x1_main", {"ran": False, "reason": f"{len(sc.get('members') or [])} < "
                                                                 f"{X1.X1_MIN} screen members (cut)"})
    from .arms import register_null
    for name in sc["members"]:
        register_null(ctx, eng, name)
        run_arm(ctx, eng, name, "h6_null", "C1-X-main", kls=kls, layer=layer)
        eng.arms.specs.pop(name, None)
    return ctx.state.put("x1_main", {"ran": True, "members": sc["members"]})


x1_for_analysis = X1.x1_for_analysis
