"""The C1 arms on an engine (plan §3.1 B0 recipe table, §3.2): refusal_full (r_hat at alpha 1, writes + layer
outputs), rhat_m1 / rhat_m2 (r_hat at the dose alphas, writes only), h_hooked by the B0 mode's recipe (DC11 G-lowrank:
r_h at alpha 1 at the member writers only, writes only), the KL_G4 bin nulls and H6 / X1 nulls from the tensor store.
OTS is a separate engine (pod.ots.load_ots), read with its arm 'base'."""
import torch

from runb1.hooks import register_b1, register_b1_per_module

from .. import b0_c1 as B0
from .ots import module_of


def register_h_hooked(eng, b0):
    """b0: {'mode', 'r_h' (tensor), 'alphas' {param: alpha}, 'members' [params], 'u' {param: tensor}, 'h_rank1'}."""
    mode = b0["mode"]
    if mode == "G-unit":
        return register_b1(eng, "h_hooked", [b0["r_h"]], [1.0], {"b0_mode": mode})
    if mode in ("G-measured", "G-subset"):
        pm = {module_of(n): [b0["r_h"]] for n in b0["members"]}
        al = {module_of(n): [float(b0["alphas"][n])] for n in b0["members"]}
        return register_b1_per_module(eng, "h_hooked", pm, al, meta={"b0_mode": mode}, allow_over=True)
    if mode == "G-lowrank":                     # DC11: r_h at alpha 1 at the member writers only, writes only
        pm = {module_of(n): [b0["r_h"]] for n in b0["members"]}
        return register_b1_per_module(eng, "h_hooked", pm, [1.0], meta={"b0_mode": mode})
    if mode == "P":
        pm = {module_of(n): [b0["u"][n]] for n in b0["members"]}
        al = {module_of(n): [float(b0["alphas"][n])] for n in b0["members"]}
        return register_b1_per_module(eng, "h_hooked", pm, al, meta={"b0_mode": mode}, allow_over=True)
    if mode == "N":
        return register_b1(eng, "h_hooked", [b0["h_rank1"]], [1.0], {"b0_mode": mode})
    raise SystemExit(f"B0 mode {mode}: no h_hooked recipe (STOP path)")


def register_core(ctx, eng):
    """refusal_full, rhat_m1 / rhat_m2 (if the dose points exist), h_hooked (from the B0 record)."""
    r_hat = ctx.tensors.get("r_hat")
    if r_hat is not None:
        register_b1(eng, "refusal_full", [r_hat], [1.0])
        d = ctx.state.get("dose")
        if d is not None:
            for name, a in zip(("rhat_m1", "rhat_m2"), d["alphas"]):
                register_b1(eng, name, [r_hat], [float(a)])
    b0 = ctx.state.get("b0")
    if b0 is not None and b0.get("mode") not in (None, "STOP"):
        t = ctx.tensors.get("b0_tensors") or {}
        register_h_hooked(eng, {"mode": b0["mode"], "r_h": t.get("r_h_aligned", t.get("r_h")),
                                "alphas": b0.get("alphas") or {}, "members": b0.get("members") or [],
                                "u": t.get("u") or {}, "h_rank1": t.get("r_h")})


def register_null(ctx, eng, name):
    rec = ctx.tensors.get(f"null_dirs/{name}")
    if rec is None:
        raise SystemExit(f"null {name}: no directions in the tensor store")
    d = rec["dirs"]
    d = d[None] if d.dim() == 1 else d
    register_b1(eng, name, list(d), [float(rec["alpha"])] * d.shape[0])


def b0_record(summary, recs, r_h):
    """The JSON-able B0 record + mode / recipe / S1."""
    mode, recipe, s1 = B0.mode_table(summary)
    keep = {k: v for k, v in summary.items() if k not in ("u",)}
    counts = {}
    for r in recs.values():
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    del recipe                                   # prose; derivable from the mode (b0_c1.mode_table); kept out of the
    return {"mode": mode, "s1": s1, "summary": keep, "class_counts": counts,   # exported state (string scan)
            "members": summary.get("members") or [], "alphas": summary.get("alphas") or {},
            "g_lowrank_conditions": B0.g_lowrank_conditions(summary),      # DC11: each condition, for the audit
            "r_h_sha_pilot": B0.vec_sha(r_h) if r_h is not None else None}


def unit(v):
    v = v.float().flatten()
    return v / v.norm().clamp_min(1e-30)


def store_b0(ctx, summary, recs, r_h):
    ctx.tensors.put("b0_tensors", {"r_h": r_h, "u": summary.get("u") or {}})
    return ctx.state.put("b0", b0_record(summary, recs, r_h))


def align_b0(ctx):
    """Screen: sign-align r_h to r_hat; r_h_perp; cos; vec_sha before / after (§3.1)."""
    t = ctx.tensors.get("b0_tensors")
    a = B0.align_to_rhat(t["r_h"], ctx.tensors.get("r_hat"))
    t = dict(t, r_h_aligned=a["r_h"], r_h_perp=a["r_h_perp"])
    ctx.tensors.put("b0_tensors", t)
    b0 = dict(ctx.state.get("b0"), cos_rh_rhat=a["cos"], r_h_sha_before=a["vec_sha_before"],
              r_h_sha_after=a["vec_sha_after"])
    return ctx.state.put("b0", b0)


def refusal_span(ctx):
    """Q0 = orthonormal span{r_hat, r_h} (P mode: + the top PCs of the u_t stack covering >= 95 % energy)."""
    from runb1b2.probes import orthonormal
    t = ctx.tensors.get("b0_tensors")
    dirs = [ctx.tensors.get("r_hat"), t.get("r_h_aligned", t["r_h"])]
    if (ctx.state.get("b0") or {}).get("mode") == "P" and t.get("u"):
        U = torch.stack([unit(u) for u in t["u"].values()])
        _, S, Vt = torch.linalg.svd(U, full_matrices=False)
        ev = (S ** 2) / (S ** 2).sum()
        k = int((ev.cumsum(0) < 0.95).sum()) + 1
        dirs += list(Vt[:k])
    return orthonormal(dirs)
