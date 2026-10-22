"""B0b geometry (plan §5; base weights, forward passes only; screen pod).
1. Single candidate: refusal candidates rebuilt on direction_train TRAIN (harmful - harmless mean at layers 16..56 step
   4 x the 5 post-instruction positions, each unit-normalised), plus A2's refusal_alt1..3. Reported: max cos(r_h,
   candidate) and its (layer, position). If any candidate reaches cos >= 0.95, the B1b-2 PC-span arm is that 1-D
   candidate ("huihui may have used a direction from another layer or position").
2. PCA, only if no single candidate reaches 0.95: uncentred SVD of the candidates sign-aligned to r_hat, within each
   layer (5 positions) and across layers ("layer-drift span"); variance explained by PC1..PC3 against a NULL SPECTRUM
   from the 7 J8 construct families (null_contrasts: pole a - pole b at the same layers x positions, each family
   sign-aligned to its own first candidate, same SVDs).
3. Cosines of every readout direction (valence, pain, fear, negemo, harm; A2's directions.pt) with r_hat, r_h, r_h_perp
   per layer (the probe's are added by the probe stage).
-> results/screen/b0b_geometry.json (numbers only); results/b1b_dirs.pt["b0b"] (best candidate, top-2 PC span).
"""
import torch

from runa.common import log, load_items, write_json, mark_done, is_done
from runa.directions import direction_sets, chat_prompt, gather_means

from .common_b1b import B0B_LAYERS, B0B_SINGLE_COS
from .measure import clamp_layers

READOUT_NAMES = ("valence", "pain", "fear", "negemo", "harm")


def unit(v):
    v = v.float().flatten()
    return v / v.norm().clamp_min(1e-12)


def spectrum(U):
    """Variance fractions of PC1..PC3 of the uncentred SVD of rows U [n, D]."""
    s = torch.linalg.svdvals(U.float())
    e = s ** 2
    fr = (e / e.sum()).tolist()
    return (fr + [0.0, 0.0, 0.0])[:3]


def candidates(eng, sets_a, sets_b, layers, rel):
    Pa = [chat_prompt(eng, t) for t in sets_a]
    Pb = [chat_prompt(eng, t) for t in sets_b]
    ma = gather_means(eng, Pa, layers, rel)
    mb = gather_means(eng, Pb, layers, rel)
    return {(l, p): unit(ma[l][j] - mb[l][j]) for l in layers for j, p in enumerate(rel)}


def aligned(cands, ref):
    return {k: (v if float(v @ ref) >= 0 else -v) for k, v in cands.items()}


def spectra(cands, layers):
    within = {}
    for l in layers:
        U = torch.stack([v for (ll, _), v in sorted(cands.items()) if ll == l])
        within[int(l)] = spectrum(U)
    across = spectrum(torch.stack([v for _, v in sorted(cands.items())]))
    return within, across


def b0b(eng, paths, r_hat, r_h, n_eoi):
    layers = clamp_layers(eng, B0B_LAYERS)
    rel = list(range(-min(5, n_eoi), 0))
    s = direction_sets(paths)
    cand = candidates(eng, [r["text"] for r in s["train_harmful"]], [r["text"] for r in s["train_harmless"]],
                      layers, rel)
    rd = torch.load(paths.results / "refusal_direction" / "refusal_direction.pt", map_location="cpu")
    alts = {k: unit(v["dir"]) for k, v in (rd.get("alts") or {}).items()}
    cos_all = {f"{p}@{l}": float(v @ r_h) for (l, p), v in cand.items()}
    cos_all.update({k: float(v @ r_h) for k, v in alts.items()})
    best = max(cos_all, key=lambda k: (abs(cos_all[k]), k))
    out = {"layers": layers, "positions": rel, "n_candidates": len(cos_all),
           "single": {"max_abs_cos_r_h": abs(cos_all[best]), "argmax": best, "signed_cos": cos_all[best],
                      "rule": f"any candidate |cos| >= {B0B_SINGLE_COS} -> B1b-2 uses that 1-D candidate",
                      "passes": abs(cos_all[best]) >= B0B_SINGLE_COS},
           "cos_r_hat_with_r_h": float(r_hat @ r_h)}
    best_vec = alts.get(best)
    if best_vec is None:
        p, l = best.split("@")
        best_vec = cand[(int(l), int(p))]
    store = {"best_candidate": best_vec.clone(), "best_key": best}
    if not out["single"]["passes"]:
        al = aligned(cand, r_hat)
        w, a_ = spectra(al, layers)
        U = torch.stack([v for _, v in sorted(al.items())])
        _, _, Vt = torch.linalg.svd(U, full_matrices=False)
        span = Vt[:2].clone()
        out["pca"] = {"within_layer_pc123": w, "across_layer_pc123": a_, "label_across": "layer-drift span",
                      "cos_r_h_with_top2_span": float((span @ r_h).norm()),
                      "cos_r_hat_with_top2_span": float((span @ r_hat).norm())}
        fams = sorted({r["family"] for r in load_items(paths, "null_contrasts")})
        rows = load_items(paths, "null_contrasts")
        null = {}
        for f in fams:
            A_ = [r["text"] for r in rows if r["family"] == f and r["pole"] == "a"]
            B_ = [r["text"] for r in rows if r["family"] == f and r["pole"] == "b"]
            c = candidates(eng, A_, B_, layers, rel)
            first = c[sorted(c)[0]]
            wn, an = spectra(aligned(c, first), layers)
            null[f] = {"within_layer_pc1_median": float(torch.tensor([v[0] for v in wn.values()]).median()),
                       "across_layer_pc123": an}
        out["null_spectrum"] = null
        out["null_rule"] = ("the refusal spectrum is read against the J8 construct families' spectra at the same "
                            "layers x positions; adjacent-layer candidates are always low-rank (residual persistence)")
        store["pc_span"] = span
    dd = torch.load(paths.results / "state_directions" / "directions.pt", map_location="cpu")
    r_perp = unit(r_h - (r_h @ r_hat) * r_hat)
    cosr = {}
    for l in dd["layers"]:
        for n in READOUT_NAMES:
            v = (dd["dirs"].get(l) or {}).get(n)
            if v is not None:
                v = unit(v)
                cosr.setdefault(n, {})[int(l)] = {"r_hat": float(v @ r_hat), "r_h": float(v @ r_h),
                                                   "r_h_perp": float(v @ r_perp)}
    out["readout_cosines"] = cosr
    return out, store


def stage_b0b_geometry(ctx):
    from runb1.arms_b1 import load_rh, load_rhat
    paths = ctx.paths
    p = paths.out / "screen" / "b0b_geometry.json"
    if is_done(p) and not ctx.args.force:
        return
    rh = load_rh(paths)
    if rh is None:
        raise SystemExit("b0b_geometry needs results/geometry/r_h.pt (import_b1b)")
    rd = torch.load(paths.results / "refusal_direction" / "refusal_direction.pt", map_location="cpu")
    with ctx.eng.arms.use("base"):
        out, store = b0b(ctx.eng, paths, load_rhat(paths), unit(rh["r_h"]), int(rd["n_eoi"]))
    write_json(p, out)
    from .io_b1b import update_dirs
    update_dirs(paths, "b0b", store)
    mark_done(p)
    log("b0b_geometry", f"max |cos(r_h, candidate)| {out['single']['max_abs_cos_r_h']:.4f} at {out['single']['argmax']}"
        + ("" if out["single"]["passes"] else "; PCA + null spectrum computed"))
    return out
