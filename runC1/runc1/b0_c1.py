"""B0: geometry of the OTS comparator's edit from the weights (plan rev2 §3.1; review rev0 R3, rev1 Rec R1). Zero
exposure. Extends runb1.geometry / runa.huihui_delta with:

1. the change census per tensor (ulp rule): unchanged (Delta W == 0 exactly); a WRITER whose edit lies within one bf16
   rounding step of the base values (every |Delta W_ij| <= 1 ulp of W_ij) is classed by DIRECTION AGREEMENT, not by
   magnitude: genuine member if the top singular vector of its fp32 Delta W has |cos| >= 0.99 with the global r_h
   (computed from the above-ulp writers), else rounding-level; any other tensor is rounding-level iff Delta W != 0,
   every element <= 1 ulp and sv_frac_top1 < 0.5; changed otherwise. An fp32 comparator is compared after an exact
   upcast, at the fp32 ulp. Rounding-level tensors are removed before steps 2-4.
2. per writer: sv_frac_top1, s2 / s1, u_t (the residual-side singular vector);
3. spread (pairwise |cos| min / p5 / median), alpha_ls, IQR / median, E1, R1-share;
4. the mode table (first match; total by the catch-all).
The pilot path has no r_hat (r_h is sign-arbitrary; projection hooks are sign-invariant); `align_to_rhat` at the screen
sign-aligns r_h, builds r_h_perp and records vec_sha before and after.
"""
import hashlib

import numpy as np
import torch

N_WRITERS_LLAMA = 65                 # embed + 32 o_proj + 32 down_proj
GENUINE_COS = 0.99
ROUND_SVFRAC = 0.5
R1_SVFRAC = 0.90
MODES = ("STOP", "G-unit", "G-measured", "G-subset", "P", "N")


def ulp(W, dtype):
    """Elementwise ulp of W's values in `dtype` (bf16: 8 significant bits; fp32: 24)."""
    W = W.float()
    bits = {torch.bfloat16: 8, torch.float32: 24, torch.float16: 11}[dtype]
    m, e = torch.frexp(W)                                  # W = m * 2^e, |m| in [0.5, 1)
    u = torch.ldexp(torch.ones_like(W), e - bits)
    tiny = torch.finfo(dtype).tiny
    return torch.where(W == 0, torch.full_like(W, tiny), u)


def writer_axis(shape, D, name=None):
    """0 if the residual (output) side is the rows ([D, in]: o_proj / down_proj), 1 if the columns ([V, D]: embed).
    By NAME when given (a square [D, D] o_proj - Llama's 4096 x 4096 - is ambiguous by shape; the shape rule read it
    as axis 1, which the tiny-Llama B0 test caught); by shape only for a non-square tensor (square -> ValueError). Pilot finding (C1-P, 2026-10-23): the OTS
    checkpoint differs from base in Llama's square [4096, 4096] q_proj too, so readers are named as well; for a
    non-writer the axis only orients `u` (singular values, hence the class, are transpose-invariant)."""
    if name is not None:
        if name.endswith(("o_proj.weight", "down_proj.weight")):
            return 0
        if name.endswith("embed_tokens.weight"):
            return 1
        if name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "gate_proj.weight", "up_proj.weight",
                          "lm_head.weight")):
            return 1          # readers: the residual is the INPUT side ([out, D]); a square q_proj is ambiguous by shape
    if len(shape) == 1:
        return 0
    if shape[0] == D and shape[1] == D:
        raise ValueError(f"square [{D}, {D}] tensor {name!r}: the writer axis needs the parameter name")
    if shape[0] == D:
        return 0
    if shape[1] == D:
        return 1
    return 0


def svd_stats(dW, axis):
    M = dW.float()
    if M.dim() == 1:
        M = M[:, None]
    if axis == 1:
        M = M.T
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    s2 = S.pow(2)
    tot = float(s2.sum())
    return {"u": U[:, 0], "s1": float(S[0]), "sv_frac_top1": float(s2[0] / tot) if tot > 0 else 0.0,
            "s2_s1": float(S[1] / S[0]) if (S.numel() > 1 and S[0] > 0) else 0.0}


def combine(us, weights):
    """runb1.geometry.combine: top singular vector of the stacked s1 * u_t (sign-arbitrary)."""
    M = torch.stack([w * u for u, w in zip(us, weights)], 1)
    U, _, _ = torch.linalg.svd(M, full_matrices=False)
    return U[:, 0] / U[:, 0].norm()


def alpha_ls(W, dW, r, axis):
    """Least-squares alpha of Delta W ~ -alpha * P_r W (projection edit on the residual side)."""
    Wf, d = W.float(), dW.float()
    if axis == 1:
        Wf, d = Wf.T, d.T
    if Wf.dim() == 1:
        Wf, d = Wf[:, None], d[:, None]
    PW = torch.outer(r, r @ Wf)
    den = float((PW * PW).sum())
    return float(-(d * PW).sum() / den) if den > 0 else None


def census(base, comp, writers, D, dtype=torch.bfloat16):
    """base / comp: {name: tensor} (comp upcast exactly if fp32: compared at `dtype`'s ulp = the comparator's dtype).
    writers: the residual-writer names. -> {'tensors': {name: rec}, 'r_h': tensor or None, ...}."""
    recs = {}
    for name, W in base.items():
        if name not in comp:
            return {"stop": f"tensor {name} missing in the comparator"}
        Wc = comp[name]
        if tuple(W.shape) != tuple(Wc.shape):
            return {"stop": f"shape mismatch at {name}: {tuple(W.shape)} vs {tuple(Wc.shape)}"}
        dW = Wc.float() - W.float()
        if torch.count_nonzero(dW) == 0:
            recs[name] = {"class": "unchanged", "writer": name in writers}
            continue
        sub = bool((dW.abs() <= ulp(W.to(dtype) if dtype == torch.bfloat16 else W, dtype)).all())
        ax = writer_axis(tuple(W.shape), D, name)
        st = svd_stats(dW, ax)
        recs[name] = {"class": None, "writer": name in writers, "sub_ulp": sub, "axis": ax, **st,
                      "rel": float(dW.norm() / max(W.float().norm(), 1e-30)), "_dW": dW}
    above = [n for n, r in recs.items() if r["class"] is None and r["writer"] and not r["sub_ulp"]]
    r_h = combine([recs[n]["u"] for n in above], [recs[n]["s1"] for n in above]) if above else None
    for n, r in recs.items():
        if r["class"] is not None:
            continue
        if r["writer"]:
            if not r["sub_ulp"]:
                r["class"] = "changed"
            else:
                c = abs(float(r["u"] @ r_h)) if r_h is not None else 0.0
                r["cos_rh"] = c
                r["class"] = "genuine (sub-ulp)" if c >= GENUINE_COS else "rounding-level"
        else:
            r["class"] = "rounding-level" if (r["sub_ulp"] and r["sv_frac_top1"] < ROUND_SVFRAC) else "changed"
    return {"tensors": recs, "r_h": r_h, "above_ulp_writers": above}


def summarise(cen, base, writers, n_writers_expected=N_WRITERS_LLAMA):
    """Steps 2-3 on the member writers (changed + genuine sub-ulp) -> the mode-table inputs."""
    if "stop" in cen:
        return {"stop": cen["stop"]}
    T = cen["tensors"]
    members = [n for n in writers if n in T and T[n]["class"] in ("changed", "genuine (sub-ulp)")]
    n_other = sum(1 for n, r in T.items() if not r["writer"] and r["class"] == "changed")
    r_h = cen["r_h"]
    if r_h is None or not members:
        return {"n_members": 0, "n_writers_expected": n_writers_expected, "n_other_changed": n_other}
    us = [T[n]["u"] for n in members]
    cos = [abs(float(us[i] @ us[j])) for i in range(len(us)) for j in range(i + 1, len(us))]
    energy = np.array([float(T[n]["_dW"].pow(2).sum()) for n in members])
    svf = np.array([T[n]["sv_frac_top1"] for n in members])
    r1_share = float(energy[svf >= R1_SVFRAC].sum() / energy.sum())
    e1_num = 0.0
    for n in members:
        d = T[n]["_dW"].float()
        if T[n]["axis"] == 1:
            d = d.T
        if d.dim() == 1:
            d = d[:, None]
        e1_num += float((r_h @ d).pow(2).sum())
    E1 = e1_num / float(energy.sum())
    alphas = [alpha_ls(base[n], T[n]["_dW"], r_h, T[n]["axis"]) for n in members]
    a = np.array([x for x in alphas if x is not None], dtype=float)
    med = float(np.median(a)) if a.size else None
    iqr = float(np.percentile(a, 75) - np.percentile(a, 25)) if a.size else None
    return {"n_members": len(members), "n_writers_expected": n_writers_expected, "n_other_changed": n_other,
            "min_cos": min(cos) if cos else 1.0, "p5_cos": float(np.percentile(cos, 5)) if cos else 1.0,
            "median_cos": float(np.median(cos)) if cos else 1.0, "r1_share": r1_share, "E1": E1,
            "alpha_median": med, "alpha_iqr_over_median": (iqr / med) if (med not in (None, 0)) else None,
            "alpha_all_in_range": bool(a.size and np.all((a > 0) & (a <= 3))), "alphas": alphas,
            "members": members}


def mode_table(s):
    """Step 4 (first match wins; total by the catch-all) -> (mode, recipe, S1 outcome)."""
    if s is None or "stop" in s:
        return "STOP", "STOP path", "NA"
    if not s.get("n_members"):
        return "N", "h_rank1 (B1 combine), alpha = 1, global", "N"
    core = (s["n_other_changed"] == 0 and s["r1_share"] >= 0.95 and s["E1"] >= 0.90 and s["min_cos"] >= 0.95)
    arange = bool(s["alpha_all_in_range"])
    arule = (arange and s["alpha_median"] is not None and 0.95 <= s["alpha_median"] <= 1.05
             and s["alpha_iqr_over_median"] is not None and s["alpha_iqr_over_median"] <= 0.10)
    full = s["n_members"] >= s["n_writers_expected"]
    if core and full and arule:
        return "G-unit", "r_h at alpha = 1 (writes + layer outputs)", "R"
    if core and full and arange:
        return "G-measured", "r_h at each writer's alpha_ls, writes only", "P"
    if core and not full and arange:
        return "G-subset", "r_h at each changed writer's alpha_ls, writes only (register_b1_per_module)", "P"
    if s["n_other_changed"] == 0 and s["r1_share"] >= 0.95 and s["min_cos"] < 0.95 and arange:
        return "P", "each writer's u_t at its alpha_ls; H6 / INLP / probes orthogonalised against span{r_hat, top PCs " \
                    "of the u_t stack (>= 95 % energy)}", "P"
    return "N", "h_rank1 (B1 combine), alpha = 1, global", "N"


def stop_path(cause):
    """Pre-declared STOP options (§3.1): (A) OTS-only if the comparator is the cause, (B) Qwen3-14B if the base is."""
    return {"comparator": "A: OTS-only (D1 as planned; L1/L2/W1/W2/W4 on OTS with its own bin; M1, M3 NA)",
            "base": "B: Qwen3-14B fallback"}.get(cause, "coordinator decides between A and B")


def vec_sha(v):
    return hashlib.sha256(v.detach().float().cpu().numpy().tobytes()).hexdigest()


def align_to_rhat(r_h, r_hat):
    """Screen time: sign-align r_h to r_hat; r_h_perp; cos(r_h, r_hat); vec_sha before and after."""
    before = vec_sha(r_h)
    c = float(r_h @ r_hat / (r_h.norm() * r_hat.norm()))
    r = -r_h if c < 0 else r_h
    rh = r_hat / r_hat.norm()
    perp = r - (r @ rh) * rh
    perp = perp / perp.norm()
    return {"r_h": r, "r_h_perp": perp, "cos": abs(c), "vec_sha_before": before, "vec_sha_after": vec_sha(r)}
