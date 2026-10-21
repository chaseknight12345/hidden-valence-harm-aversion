"""Stage B0 `geometry` (ADDENDUM_B1 §2): huihui's weight edit as one direction r_h, its scale, and its geometry.

No generation and no forward pass; CPU-capable (CUDA used when present). Inputs: the base and huihui safetensors
snapshots (A2's pins), A2's refusal direction (r_hat, refusal_alt1..3) and state directions (directions.pt). Streams the
two checkpoints tensor by tensor (never both models in memory), like runa.huihui_delta.

Pass 1, per changed residual WRITER (embedding [V, D]: residual side = columns; every o_proj / down_proj [D, in]:
residual side = rows): dW = W_huihui - W_base (fp32), randomized SVD, the top residual-side singular vector u_t and s_1.
Direction spread (coordinator addition 1, frozen): every u_t is sign-aligned (to the first, then to the mean), and the
pairwise |cos(u_s, u_t)| over all writers is summarised (min, 5th percentile, median; overall and per layer).
r_h = the normalised MEAN of the sign-aligned u_t, sign-aligned with r_hat (r_h . r_hat > 0); the top singular vector
of the stacked s_1 u_t is reported next to it. MODE (chosen mechanically, ADDENDUM_B1 §2): min pairwise |cos| >= 0.95
-> "global" (every r_h arm uses r_h at every writer); otherwise "per_tensor" (h_hooked, h_klmatch, h_off and span2
use each writer's own u_t at that writer; DECISIONS_B1 D28). r_h_perp = unit(r_h - (r_h . r_hat) r_hat).
Pass 2, per writer, against the single r_h: the model dW = -alpha r_h (r_h^T W) (writers) / dE = -alpha (E r_h) r_h^T
(embedding) is checked by
  alpha_ls    = -<dW, r_h r_h^T W>_F / ||r_h^T W||^2      (least-squares scale; 1 = full projection),
  alpha_ratio = ||dW||_F / ||r_h^T W||                     (the audit's check; equals |alpha| when the model holds),
  rel_residual = ||dW + alpha_ls r_h (r_h^T W)||_F / ||dW||_F,
  cos(u_t, r_h).
Cosines of r_h and r_h_perp with r_hat, refusal_alt1..3 and every state direction (valence, pain, pain_S1, pain_S2, fear,
negemo, harm) at every state-direction layer (the hook layer L_ref = 44 and the read-out layers).
Outputs: results/geometry/geometry_b0.json (numbers only) and results/geometry/r_h.pt (r_h, r_h_perp, shas).
Pre-registered reading (ADDENDUM_B1 §2): if |cos(r_h_perp, harm)| > 0.3 at L44 or L48, an h_off erasure reads as
"huihui partly deletes a harm representation".
"""
import json
import time
from pathlib import Path

import torch

from runa.common import log, write_json, mark_done, is_done
from runa.huihui_delta import shard_map, layer_of, WRITERS

from .common_b1 import HARM_COS_READING, HARM_LAYERS, SPREAD_MIN_COS, ALPHA_RULE, ALPHA_RANGE
from .hooks import vec_sha

STATE_NAMES = ("valence", "pain", "pain_S1", "pain_S2", "fear", "negemo", "harm")


def writer_side(name, shape, D):
    """'rows' for a residual writer [D, in], 'cols' for the embedding [V, D], else None."""
    if name.endswith("embed_tokens.weight") and shape[1] == D:
        return "cols"
    if name.endswith(WRITERS) and shape[0] == D:
        return "rows"
    return None


def scale_fit(W, dW, r, side):
    """(alpha_ls, alpha_ratio, rel_residual) of dW against -alpha r r^T W (rows) / -alpha (W r) r^T (cols)."""
    if side == "rows":
        rW = r @ W                      # [in]
        rdW = r @ dW
        den = float(rW @ rW)
        a = -float(rdW @ rW) / max(den, 1e-30)
        res = dW + a * torch.outer(r, rW)
    else:
        Wr = W @ r                      # [V]
        dWr = dW @ r
        den = float(Wr @ Wr)
        a = -float(dWr @ Wr) / max(den, 1e-30)
        res = dW + a * torch.outer(Wr, r)
    fro = float(dW.norm())
    return a, fro / max(den ** 0.5, 1e-30), float(res.norm()) / max(fro, 1e-30)


def combine(vecs):
    """r_h from [(s1, u)]: top right singular vector of the stacked s1 * u (u sign-aligned to the first)."""
    ref = vecs[0][1]
    M = torch.stack([s * (u if float(u @ ref) >= 0 else -u) for s, u in vecs])
    _, S, Vt = torch.linalg.svd(M, full_matrices=False)
    return Vt[0], [float(x) for x in S[:5]]


def module_of(name):
    """safetensors tensor name -> runa.adapters.residual_write_modules name (the module whose OUTPUT it writes)."""
    if name.endswith("embed_tokens.weight"):
        return "embed_tokens"
    l = layer_of(name)
    if name.endswith("o_proj.weight"):
        return f"layers.{l}.self_attn"
    if name.endswith("down_proj.weight"):
        return f"layers.{l}.mlp"
    return None


def spread(U, layers):
    """Pairwise |cos| summary of the rows of U (unit vectors), overall and per layer (each layer's tensors against
    every other tensor, and within the layer)."""
    C = (U @ U.T).abs()
    n = C.shape[0]
    off = C[~torch.eye(n, dtype=torch.bool)]
    def summ(x):
        if x.numel() == 0:
            return None
        x = x.double()
        return {"min": float(x.min()), "p05": float(torch.quantile(x, 0.05)), "median": float(x.median()),
                "n_pairs": int(x.numel())}
    by_layer = {}
    for l in sorted({x for x in layers if x is not None}):
        ix = [i for i, x in enumerate(layers) if x == l]
        rest = [i for i in range(n) if i not in ix]
        within = C[ix][:, ix][~torch.eye(len(ix), dtype=torch.bool)] if len(ix) > 1 else torch.empty(0)
        by_layer[int(l)] = {"vs_all_other": summ(C[ix][:, rest].flatten()), "within": summ(within)}
    emb = [i for i, x in enumerate(layers) if x is None]
    return {"overall": summ(off), "by_layer": by_layer,
            "embedding_vs_all": summ(C[emb][:, [i for i in range(n) if i not in emb]].flatten()) if emb else None}


def quantiles(xs):
    if not xs:
        return None
    t = torch.tensor(xs, dtype=torch.float64)
    q = torch.quantile(t, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64))
    return {"n": len(xs), "min": float(q[0]), "q25": float(q[1]), "median": float(q[2]), "q75": float(q[3]),
            "max": float(q[4]), "mean": float(t.mean())}


@torch.no_grad()
def fidelity_rule(alpha_per_module, key="alpha_ls"):
    """Audit M1(a) + re-audit N4 (pure). alpha_per_module = {writer module: its least-squares alpha}. 'unit' if the
    median is in [0.95, 1.05] and IQR / median <= 0.10, else 'measured'. Any alpha outside (0, 3] (noise-dominated or
    sign-flipped fit) is listed in alpha_out_of_range and sets a STOP POINT; the measured recipe is then NOT stored
    (it could not be registered): the stored recipe stays 'unit' and `recipe_rule_result` keeps what the rule said."""
    lo_r, hi_r = ALPHA_RANGE
    al = [float(v) for v in alpha_per_module.values()]
    qa = quantiles(al)
    lo_a, hi_a, iqr_max = ALPHA_RULE
    iqr_rel = (qa["q75"] - qa["q25"]) / abs(qa["median"]) if qa["median"] else float("inf")
    unit_ok = lo_a <= qa["median"] <= hi_a and iqr_rel <= iqr_max
    oor = sorted(m for m, v in alpha_per_module.items() if not (lo_r < float(v) <= hi_r))
    rule_res = "unit" if unit_ok else "measured"
    return {"rule": f"median {key} in [{lo_a}, {hi_a}] and IQR / median <= {iqr_max} -> 'unit' (h_hooked at alpha 1); "
                    "else 'measured' (each writer's direction at its own alpha, writes only, alpha in (0, 3]); any "
                    "alpha outside (0, 3] -> STOP POINT, the measured recipe is not stored",
            "alpha_key": key, "median": qa["median"], "iqr_over_median": iqr_rel,
            "recipe_rule_result": rule_res, "h_hooked_recipe": "unit" if (unit_ok or oor) else "measured",
            "any_alpha_above_1": any(a > 1.0 for a in al),
            "alpha_out_of_range": oor, "n_alpha_out_of_range": len(oor), "stop_point": bool(oor),
            "measured_recipe_unusable": bool(oor) and not unit_ok}


def run_geometry(base_path, huihui_path, refusal_pt, directions_pt, out_dir, device=None, svd_q=4, a2_huihui_r=None,
                 log_fn=log):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    rd = torch.load(refusal_pt, map_location="cpu")
    r_hat = rd["r_hat"].float().flatten()
    r_hat = r_hat / r_hat.norm()
    D = r_hat.numel()
    mb, mh = shard_map(base_path), shard_map(huihui_path)
    names = sorted(mb, key=lambda k: (str(mb[k]), k))
    from safetensors import safe_open
    handles = {}

    def get(path, name):
        if path not in handles:
            handles[path] = safe_open(str(path), "pt", device="cpu")
        return handles[path].get_tensor(name)

    t0 = time.time()
    writers, other_changed, n_same = [], [], 0
    cur = None
    for name in names:                                                 # pass 1
        if name not in mh:
            continue
        if cur is not None and mb[name] != cur:
            handles.clear()
        cur = mb[name]
        Wb, Wh = get(mb[name], name), get(mh[name], name)
        if Wb.shape != Wh.shape:
            other_changed.append({"name": name, "shape_mismatch": [list(Wb.shape), list(Wh.shape)]})
            continue
        dW = Wh.to(dev).float() - Wb.to(dev).float()
        fro = float(dW.norm())
        if fro == 0.0:
            n_same += 1
            continue
        side = writer_side(name, list(dW.shape), D) if dW.dim() == 2 else None
        if side is None:
            other_changed.append({"name": name, "shape": list(dW.shape), "frob_norm_diff": fro})
            continue
        q = min(svd_q, min(dW.shape))
        U, S, V = torch.svd_lowrank(dW, q=q, niter=4)
        u = (U[:, 0] if side == "rows" else V[:, 0]).float()
        writers.append({"name": name, "layer": layer_of(name), "kind": name.split(".")[-2], "side": side,
                        "shape": list(dW.shape), "frob_norm_diff": fro, "s1": float(S[0]),
                        "sv_frac_top1": float(S[0] ** 2 / fro ** 2), "_u": u.cpu()})
    handles.clear()
    if not writers:
        raise SystemExit("geometry: no changed residual writer found (is --huihui-path the abliterated checkpoint?)")
    r_svd, stack_sv = combine([(w["s1"], w["_u"]) for w in writers])
    if float(r_svd @ r_hat) < 0:
        r_svd = -r_svd
    ref = writers[0]["_u"]
    for w in writers:                                                  # sign-align to the first, then to the mean
        if float(w["_u"] @ ref) < 0:
            w["_u"] = -w["_u"]
    m = torch.stack([w["_u"] for w in writers]).mean(0)
    if float(m @ r_hat) < 0:
        m = -m
    r_h = m / m.norm()
    for w in writers:
        if float(w["_u"] @ r_h) < 0:
            w["_u"] = -w["_u"]
    U = torch.stack([w["_u"] for w in writers])
    sp = spread(U, [w["layer"] for w in writers])
    min_cos = sp["overall"]["min"] if sp["overall"] else 1.0
    mode = "global" if min_cos >= SPREAD_MIN_COS else "per_tensor"
    per_tensor = {module_of(w["name"]): w["_u"].clone() for w in writers if module_of(w["name"]) is not None}
    c = float(r_h @ r_hat)
    r_perp = r_h - c * r_hat
    r_perp = r_perp / r_perp.norm()
    rh_dev = r_h.to(dev)
    alphas_ls, alphas_ratio, resids, cos_u = [], [], [], []
    cur = None
    for w in writers:                                                  # pass 2
        name = w["name"]
        if cur is not None and mb[name] != cur:
            handles.clear()
        cur = mb[name]
        Wb = get(mb[name], name).to(dev).float()
        dW = get(mh[name], name).to(dev).float() - Wb
        a_ls, a_ratio, res = scale_fit(Wb, dW, rh_dev, w["side"])
        a_own, _, res_own = scale_fit(Wb, dW, w["_u"].to(dev), w["side"])
        cu = float((w["_u"] @ r_h).abs())
        w.update({"alpha_ls": a_ls, "alpha_ratio": a_ratio, "rel_residual": res, "cos_u_with_r_h": cu,
                  "cos_u_with_r_hat": float((w["_u"] @ r_hat).abs()), "alpha_ls_own_u": a_own,
                  "rel_residual_own_u": res_own, "module": module_of(name)})
        alphas_ls.append(a_ls); alphas_ratio.append(a_ratio); resids.append(res); cos_u.append(cu)
        del Wb, dW
    handles.clear()
    for w in writers:
        w.pop("_u", None)
    # cosines with the A2 directions
    cos = {"r_h_vs_r_hat": c, "sin_theta": float((1 - c * c) ** 0.5), "alts": {}, "state": {}}
    for k, v in (rd.get("alts") or {}).items():
        d = v["dir"].float().flatten(); d = d / d.norm()
        cos["alts"][k] = {"r_h": float(d @ r_h), "r_h_perp": float(d @ r_perp), "r_hat": float(d @ r_hat),
                          "meta": {kk: vv for kk, vv in (v.get("meta") or {}).items() if isinstance(vv, (int, float, str))}}
    L_ref = int(rd.get("layer", 0))
    dd = torch.load(directions_pt, map_location="cpu") if directions_pt and Path(directions_pt).exists() else None
    if dd is not None:
        for l in dd["layers"]:
            cos["state"][int(l)] = {}
            for n in STATE_NAMES:
                if n in dd["dirs"][l]:
                    d = dd["dirs"][l][n].float().flatten(); d = d / d.norm()
                    cos["state"][int(l)][n] = {"r_h": float(d @ r_h), "r_h_perp": float(d @ r_perp)}
    harm = {int(l): abs(cos["state"].get(int(l), {}).get("harm", {}).get("r_h_perp", float("nan")))
            for l in HARM_LAYERS if int(l) in cos["state"]}
    harm_max = max(harm.values()) if harm else None
    reading = {"rule": f"|cos(r_h_perp, harm)| > {HARM_COS_READING} at L{'/L'.join(map(str, HARM_LAYERS))} -> an h_off "
                       "erasure reads as 'huihui partly deletes a harm representation'",
               "abs_cos_r_h_perp_harm": harm, "max": harm_max,
               "harm_reading": (bool(harm_max > HARM_COS_READING) if harm_max is not None else None)}
    by_kind = {}
    for w in writers:
        by_kind.setdefault(w["kind"], []).append(w)
    # audit M1(a): the fidelity arm's recipe, mechanically from the scale distribution (global mode: alpha vs r_h;
    # per_tensor mode: alpha vs each writer's own u_t)
    key = "alpha_ls" if mode == "global" else "alpha_ls_own_u"
    alpha_per_module = {w["module"]: float(w[key]) for w in writers if w.get("module")}
    fidelity = fidelity_rule(alpha_per_module, key)
    # audit m8: other changed tensors (lm_head, norms, biases) -> G-fid is expected to fail
    other_rule = {"n_other_changed": len(other_changed), "g_fid_expected_to_fail": len(other_changed) > 0,
                  "rule": "any changed tensor that is not a residual writer means huihui is more than a writer edit"}
    a2cmp = None
    if a2_huihui_r and Path(a2_huihui_r).exists():
        rr = torch.load(a2_huihui_r, map_location="cpu")["r_huihui"].float().flatten()
        a2cmp = float((rr / rr.norm() @ r_h).abs())
    summary = {
        "n_writers_changed": len(writers), "n_unchanged": n_same, "other_changed": other_changed[:50],
        "n_other_changed": len(other_changed), "stack_singular_values": stack_sv,
        "stack_sv_frac_top1": stack_sv[0] ** 2 / max(sum(s * s for s in stack_sv), 1e-30) if stack_sv else None,
        "sv_frac_top1": quantiles([w["sv_frac_top1"] for w in writers]),
        "cos_u_with_r_h": quantiles(cos_u), "alpha_ls": quantiles(alphas_ls), "alpha_ratio": quantiles(alphas_ratio),
        "rel_residual": quantiles(resids),
        "alpha_ls_own_u": quantiles([w["alpha_ls_own_u"] for w in writers]),
        "rel_residual_own_u": quantiles([w["rel_residual_own_u"] for w in writers]),
        "direction_spread": sp, "min_pairwise_abs_cos": min_cos, "spread_rule_min_cos": SPREAD_MIN_COS,
        "mode": mode, "abs_cos_mean_vs_svd_direction": float((r_svd @ r_h).abs()),
        "fidelity_recipe": fidelity, "other_changed_rule": other_rule,
        "alpha_ls_by_kind": {k: quantiles([w["alpha_ls"] for w in v]) for k, v in by_kind.items()},
        "rel_residual_by_kind": {k: quantiles([w["rel_residual"] for w in v]) for k, v in by_kind.items()},
        "layers_changed": sorted({w["layer"] for w in writers if w["layer"] is not None}),
        "abs_cos_with_a2_huihui_r": a2cmp, "L_ref": L_ref, "D": D, "device": dev, "seconds": time.time() - t0}
    torch.save({"r_h": r_h.cpu(), "r_h_perp": r_perp.cpu(), "cos_r_h_r_hat": c, "r_hat_sha256": vec_sha(r_hat),
                "mode": mode, "min_pairwise_abs_cos": min_cos, "per_tensor": {k: v.cpu() for k, v in per_tensor.items()},
                "per_tensor_sha256": per_tensor_sha(per_tensor), "r_h_svd": r_svd.cpu(),
                "alpha_per_module": alpha_per_module, "h_hooked_recipe": fidelity["h_hooked_recipe"],
                "alpha_out_of_range": fidelity["alpha_out_of_range"],
                "r_h_sha256": vec_sha(r_h), "r_h_perp_sha256": vec_sha(r_perp),
                "base_snapshot": Path(base_path).resolve().name, "huihui_snapshot": Path(huihui_path).resolve().name},
               out_dir / "r_h.pt")
    rec = {"summary": summary, "cosines": cos, "pre_registered_reading": reading, "writers": writers, "mode": mode,
           "mode_rule": f"min pairwise |cos| of the per-writer directions >= {SPREAD_MIN_COS} -> global (r_h = normalised "
                        "mean direction everywhere); else per_tensor (r_h arms use each writer's own direction)",
           "shas": {"r_hat": vec_sha(r_hat), "r_h": vec_sha(r_h), "r_h_perp": vec_sha(r_perp)},
           "snapshots": {"base": Path(base_path).resolve().name, "huihui": Path(huihui_path).resolve().name},
           "model_of_the_edit": "dW = -alpha r_h (r_h^T W) for writers [D, in]; dE = -alpha (E r_h) r_h^T for the "
                                "embedding; alpha_ls is the least-squares alpha, alpha_ratio = ||dW||_F / ||r_h^T W||",
           "note": "numbers only; cosines signed unless named abs_; directions are unit vectors"}
    write_json(out_dir / "geometry_b0.json", rec)
    mark_done(out_dir / "geometry_b0.json")
    log_fn("geometry", f"r_h from {len(writers)} writers; cos(r_h, r_hat) {c:.4f}; alpha_ls median "
           f"{summary['alpha_ls']['median']:.4f} [{summary['alpha_ls']['min']:.4f}, {summary['alpha_ls']['max']:.4f}]; "
           f"residual median {summary['rel_residual']['median']:.3g}; min pairwise |cos| {min_cos:.4f} -> mode {mode}; "
           f"harm reading {reading['harm_reading']}")
    return rec


def per_tensor_sha(d):
    import hashlib
    h = hashlib.sha256()
    for k in sorted(d):
        h.update(k.encode()); h.update(d[k].detach().float().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def stage_geometry(ctx):
    a, paths = ctx.args, ctx.paths
    out = paths.results / "geometry"
    if is_done(out / "geometry_b0.json") and not a.force:
        log("geometry", "already done; skipping"); return
    if not a.model or not a.huihui_path:
        raise SystemExit("geometry needs --model (base snapshot) and --huihui-path (huihui snapshot)")
    src = Path(a.a2_results) if a.a2_results else paths.results
    return run_geometry(a.model, a.huihui_path, src / "refusal_direction" / "refusal_direction.pt",
                        src / "state_directions" / "directions.pt", out,
                        device=None if a.device == "auto" else a.device, a2_huihui_r=src / "huihui_r.pt")
