"""The C1 arms on an engine (plan §3.1 B0 recipe table, §3.2): refusal_full (r_hat at alpha 1, writes + layer
outputs), rhat_m1 / rhat_m2 (r_hat at the dose alphas, writes only), h_hooked by the B0 mode's recipe, the KL_G4 bin
nulls and H6 / X1 nulls from the tensor store. OTS is a separate engine (pod.ots.load_ots), read with its arm 'base'.

h_hooked in B0 mode G-lowrank (DC16, Option A, confirmed by Chase 2026-11-05): the EXACT comparator-delta action,
hook kind `comparator_delta_exact` (pod.comparator_hook): at each of the census' member writer LINEAR modules,
linear(true input, W'_t, bias) with the pinned comparator matrix W'_t. It supersedes DC11's rank-1 recipe (r_h at
alpha 1 at the member writes; hook kind `rank1_r_h_writers`), which left refusal at base (DC15) and is kept only as a
named legacy kind for the history and the tests. Every results tree is stamped with the intervention it was made with
(state.json `intervention`); a mismatch is a STOP (no h_hooked cache made with another intervention is reused)."""
import torch

from runb1.hooks import register_b1, register_b1_per_module

from .. import b0_c1 as B0
from . import comparator_hook as CH
from .ots import module_of

HOOK_KIND_BY_MODE = {"G-lowrank": CH.HOOK_KIND}       # DC16; every other mode keeps its projection recipe
# state keys that only an h_hooked result writes: an unstamped tree holding any of them was made before DC16
HOOKED_MARKERS = ("kl_g4/h_hooked", "gjudge", "cache_gate", "bins/h_hooked", "h6_nulls", "s_key", "kl_pilot",
                  "chunk/C1-S/gen/val_h_hooked", "chunk/C1-S/m16/h_hooked")


class InterventionMismatch(SystemExit):
    pass


def hook_kind(b0):
    """The h_hooked intervention kind for a B0 record: an explicit b0['hook_kind'] (tests / history), else DC16's
    kind for G-lowrank, else the mode's projection recipe."""
    if b0.get("hook_kind"):
        return b0["hook_kind"]
    mode = b0.get("mode")
    return HOOK_KIND_BY_MODE.get(mode, f"projection:{mode}")


def register_h_hooked(eng, b0, comparator=None):
    """b0: {'mode', 'r_h' (tensor), 'alphas' {param: alpha}, 'members' [params], 'u' {param: tensor}, 'h_rank1',
    'hook_kind'?}. comparator: (weights {param: W'}, identity) for the comparator_delta_exact kind (DC16)."""
    mode = b0["mode"]
    kind = hook_kind(b0)
    if kind == CH.HOOK_KIND:
        if comparator is None:
            raise CH.ComparatorStop("h_hooked (comparator_delta_exact) needs the pinned comparator matrices (--ots)")
        w, ident = comparator
        if sorted(w) != sorted(b0["members"]):
            raise CH.ComparatorStop("comparator matrices do not cover exactly the B0 members")
        return CH.register_comparator_arm(eng, "h_hooked", w, ident, meta={"b0_mode": mode})
    if mode == "G-unit":
        return register_b1(eng, "h_hooked", [b0["r_h"]], [1.0], {"b0_mode": mode})
    if mode in ("G-measured", "G-subset"):
        pm = {module_of(n): [b0["r_h"]] for n in b0["members"]}
        al = {module_of(n): [float(b0["alphas"][n])] for n in b0["members"]}
        return register_b1_per_module(eng, "h_hooked", pm, al, meta={"b0_mode": mode}, allow_over=True)
    if mode == "G-lowrank" and kind == CH.LEGACY_HOOK_KIND:     # DC11 (superseded by DC16): r_h at the member writes
        pm = {module_of(n): [b0["r_h"]] for n in b0["members"]}
        return register_b1_per_module(eng, "h_hooked", pm, [1.0], meta={"b0_mode": mode, "hook_kind": kind})
    if mode == "P":
        pm = {module_of(n): [b0["u"][n]] for n in b0["members"]}
        al = {module_of(n): [float(b0["alphas"][n])] for n in b0["members"]}
        return register_b1_per_module(eng, "h_hooked", pm, al, meta={"b0_mode": mode}, allow_over=True)
    if mode == "N":
        return register_b1(eng, "h_hooked", [b0["h_rank1"]], [1.0], {"b0_mode": mode})
    raise SystemExit(f"B0 mode {mode} / hook kind {kind}: no h_hooked recipe (STOP path)")


def _canon(v):
    """A direction with a canonical sign (its largest-|.| component positive): projections are sign-invariant."""
    v = v.detach().float().flatten().cpu()
    i = int(v.abs().argmax())
    return v if float(v[i]) >= 0 else -v


def projection_sha(rec):
    """The identity of a projection-recipe h_hooked (every mode but DC16's): mode, members, alphas and the
    sign-canonical r_h / u directions (so the screen's sign alignment to r_hat leaves it unchanged)."""
    import hashlib
    import json
    h = hashlib.sha256()
    h.update(json.dumps({"mode": rec["mode"], "kind": hook_kind(rec), "members": sorted(rec["members"]),
                         "alphas": {k: float(v) for k, v in sorted((rec.get("alphas") or {}).items())
                                    if v is not None}}, sort_keys=True).encode())
    for v in [rec.get("h_rank1")] + [rec["u"][n] for n in sorted(rec.get("u") or {})]:
        if v is not None:
            h.update(_canon(v).numpy().tobytes())
    return h.hexdigest()


def stamp_intervention(ctx, kind, sha, identity=None):
    """Every h_hooked-dependent cache of a results tree belongs to ONE intervention (DC16 cache rule). The first
    registration in a tree stamps state.json `intervention`; a later one with another kind / sha is a STOP. An
    unstamped tree that already holds h_hooked results (HOOKED_MARKERS) was made before DC16, i.e. with DC11's legacy
    kind in G-lowrank: refused unless that is the current kind (use `rescreen`, a versioned tree, DC16)."""
    st = ctx.state
    cur = st.get("intervention")
    if cur is None:
        held = [k for k in HOOKED_MARKERS if k in st]
        if held:
            legacy = CH.LEGACY_HOOK_KIND if (st.get("b0") or {}).get("mode") == "G-lowrank" else None
            if kind != legacy:
                raise InterventionMismatch(
                    f"results tree {ctx.out} holds h_hooked results made before DC16 ({held[:3]}; unstamped, kind "
                    f"{legacy}); the current h_hooked is {kind}. Run `rescreen` (a versioned tree; DC16)")
            return st.put("intervention", {"hook_kind": kind, "intervention_sha256": sha, "legacy_unstamped": True})
        rec = {"hook_kind": kind, "intervention_sha256": sha}
        if identity is not None:
            rec["identity"] = {k: v for k, v in identity.items() if k != "tensors"}
            rec["tensor_sha256"] = {n: r["sha256"] for n, r in identity["tensors"].items()}
        return st.put("intervention", rec)
    if cur.get("hook_kind") != kind or cur.get("intervention_sha256") != sha:
        raise InterventionMismatch(f"results tree {ctx.out} is stamped with h_hooked {cur.get('hook_kind')} "
                                   f"{str(cur.get('intervention_sha256'))[:12]}; the current one is {kind} "
                                   f"{str(sha)[:12]}: no cache made with another intervention is reused (DC16)")
    return cur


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
        rec = {"mode": b0["mode"], "r_h": t.get("r_h_aligned", t.get("r_h")), "alphas": b0.get("alphas") or {},
               "members": b0.get("members") or [], "u": t.get("u") or {}, "h_rank1": t.get("r_h"),
               "hook_kind": b0.get("hook_kind")}
        kind = hook_kind(rec)
        if kind == CH.HOOK_KIND:
            have = eng.arms.specs.get("h_hooked")
            ident = ctx.comparator_identity(eng)
            stamp_intervention(ctx, kind, ident["intervention_sha256"], ident)     # refuse BEFORE touching the engine
            if have is None or getattr(have, "comparator", None) is None or \
                    have.comparator["sha"] != ident["intervention_sha256"]:
                spec = register_h_hooked(eng, rec, ctx.comparator_writers(eng))
                ctx.release_comparator_weights()
            else:
                spec = have
        else:
            stamp_intervention(ctx, kind, projection_sha(rec))
            spec = register_h_hooked(eng, rec)
        return spec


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
