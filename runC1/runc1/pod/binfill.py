"""C1-S: the KL_G4 bin search for h_hooked (and the OTS promotion bin), BEFORE the H6 band draws (bins win the
dedup), and C1-M's sequential fill (plan §5.1; Rec R4, R5; benign: KL_G4 is measured on the neutral set).

Screen: pool directions (orthogonalised against r_hat, overlap-excluded ones removed) in sha256 order; tier 1 = an
alpha-1 KL_G4 inside +-15 % of the target; tier 3 = alpha-1 KL above the window -> alpha bisected on (0, 1) into it
(B1b's bisect_to, <= 6 evaluations; nulls only ever get weaker); tier 4 (only if the frozen reachability trigger fires)
= rank-2 then rank-4 subsets of sha-ordered pool directions at alpha <= 1. Distinctness: bins_c1.Registry (bins first).
The screen list holds up to bin_max (18) members in order; the main run runs the first 15 and adds the next ones ONLY
while a readout's FC-mass filter leaves fewer than 15 valid (sequential_fill).
"""
import numpy as np
import torch

from runb1.hooks import register_b1
from runb1b.calibrate_b1b import bisect_to

from .. import bins_c1 as B

TOL = B.BIN_TOL


def bin_search(ctx, kls, target, prefix="null", tier4=False, stage_tag="bin"):
    eng = ctx.eng
    key = f"bins/{stage_tag}"
    if ctx.state.get(key) is not None:
        return ctx.state.get(key)
    pool = ctx.tensors.get("pool") or {}
    excl = set(ctx.state.get("pool_overlap_excluded") or [])
    names = [n for n in B.sha_order(list(pool)) if n not in excl]
    reg = B.Registry()
    for n in ctx.state.get("bin_sources") or []:
        if n in pool:
            reg.register(f"_prev_{n}", "bin", {"source": n, "basis": pool[n][:, None]})
    members, log = [], []
    lo, hi = (1 - TOL) * target, (1 + TOL) * target

    def try_cand(cname, dirs, source):
        if reg.duplicate_of({"source": source, "basis": np.stack([d.numpy() for d in dirs], 1)}) is not None:
            log.append((cname, "duplicate"))
            return None
        register_b1(eng, "_bin", list(dirs), [1.0] * len(dirs))
        k1 = float(kls.kl("_bin"))
        if k1 < lo:
            log.append((cname, "below window at alpha 1"))
            return None
        alpha, kl = 1.0, k1
        if k1 > hi:
            def ev(a):
                register_b1(eng, "_bin", list(dirs), [float(a)] * len(dirs))
                return float(kls.kl("_bin"))
            alpha, kl, _, ok = bisect_to(ev, target, TOL)
            if not ok:
                log.append((cname, "bisection missed the window"))
                return None
        name = B.bin_member_name(len(members) + 1, tier4=len(dirs) > 1).replace("null", prefix, 1)
        reg.register(name, "bin", {"source": source, "basis": np.stack([d.numpy() for d in dirs], 1)})
        rec = {"name": name, "source": source, "rank": len(dirs), "alpha": float(alpha), "kl_g4": kl}
        ctx.tensors.put(f"null_dirs/{name}", {"dirs": torch.stack([d.float() for d in dirs]), "alpha": float(alpha)})
        log.append((cname, "member"))
        return rec
    for n in names:
        if len(members) >= ctx.scale["bin_max"]:
            break
        r = try_cand(n, [pool[n]], n)
        if r:
            members.append(r)
    if tier4 and len(members) < ctx.scale["bin_max"]:
        for rank in (2, 4):
            for j in range(0, len(names) - rank + 1, rank):
                if len(members) >= ctx.scale["bin_max"]:
                    break
                src = names[j:j + rank]
                r = try_cand("+".join(src), [pool[s] for s in src], src)
                if r:
                    members.append(r)
    eng.arms.specs.pop("_bin", None)
    for m in members:
        ctx.state.put(f"kl_g4/{m['name']}", m["kl_g4"])
    srcs = sorted(set(ctx.state.get("bin_sources") or []) | {s for m in members for s in
                                                              (m["source"] if isinstance(m["source"], list)
                                                               else [m["source"]])})
    ctx.state.put("bin_sources", srcs)
    return ctx.state.put(key, {"target": target, "members": members, "n": len(members), "tier4": tier4,
                               "log": [list(x) for x in log[:500]]})


def sequential_fill(members, run_member, mass_ok, n_first=B.MIN_BIN, may_extend=None):
    """Main run: run the first n_first members, then the next ones (<= the screened list) ONLY while some readout has
    fewer than n_first mass-valid members (audit L10: per readout, §5.1). mass_ok(name) -> {readout: bool} (or one
    bool for all readouts). may_extend(name) -> bool gates every member beyond n_first (the OTS bin's 16th-18th:
    stage cap + core headroom after the resume allowance, audit B2). -> (ran, valid {readout: [names]}, stop)."""
    ran, stop = [], "screened list exhausted"

    def valid_by_ro():
        out = {}
        for x in ran:
            ok = mass_ok(x)
            ok = ok if isinstance(ok, dict) else {"all": bool(ok)}
            for ro, v in ok.items():
                out.setdefault(ro, [])
                if v:
                    out[ro].append(x)
        return out
    for m in members:
        if len(ran) >= n_first:
            v = valid_by_ro()
            if v and min(len(x) for x in v.values()) >= n_first:
                stop = "every readout has n_first mass-valid members"
                break
            if may_extend is not None and not may_extend(m):
                stop = "extra not admitted (stage cap / core headroom after the resume allowance)"
                break
        run_member(m)
        ran.append(m)
    return ran, valid_by_ro(), stop
