"""Stage 10: weight difference huihui-abliterated minus base, streamed tensor by tensor (never both models in GPU
memory). For every tensor: Frobenius norm of the difference; for 2-D differences with a non-negligible norm, the top
singular values (randomized SVD), sv_frac_top1 = s1^2 / ||dW||_F^2, and |cos| of the top left and right singular
vectors with our r_hat where that side has the residual width D. Weight orthogonalisation against r (W' = W - r r^T W
for a matrix writing to the residual, rows = D) gives a rank-1 dW whose LEFT singular vector is r; for the embedding
([V, D], rows are residual vectors) the RIGHT singular vector is r. `residual_side` records which side lives in the
residual stream and `role` whether the matrix writes to it or reads from it.
"""
import json
import re
from pathlib import Path

import torch

from .common import log, write_json, read_json, mark_done, is_done, HUIHUI_SHA

WRITERS = ("out_proj.weight", "o_proj.weight", "down_proj.weight")


def shard_map(d):
    d = Path(d)
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        wm = json.load(open(idx))["weight_map"]
        return {k: d / v for k, v in wm.items()}
    from safetensors import safe_open
    p = d / "model.safetensors"
    with safe_open(p, "pt") as f:
        return {k: p for k in f.keys()}


def layer_of(name):
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def group_of(name):
    if name.startswith("mtp."):
        return "mtp"
    if ".visual." in name or name.startswith("visual."):
        return "visual"
    return "text"


@torch.no_grad()
def stage_huihui_delta(ctx):
    paths, a = ctx.paths, ctx.args
    out = paths.out / "huihui_delta.json"
    if is_done(out) and not a.force:
        log("huihui_delta", "already done; skipping"); return
    from safetensors import safe_open
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    rd = torch.load(paths.results / "refusal_direction" / "refusal_direction.pt", map_location="cpu")
    r = rd["r_hat"].float().to(dev)
    D = r.numel()
    cand = {k: v.float().to(dev) for k, v in rd.get("dirs", {}).items()}
    mb, mh = shard_map(a.model), shard_map(a.huihui_path)
    names = sorted(mb, key=lambda k: (str(mb[k]), k))
    missing = sorted(set(mb) ^ set(mh))
    tensors, writer_vecs = [], []
    n_same, n_changed = 0, 0
    handles = {}

    def get(path, name):
        if path not in handles:
            handles[path] = safe_open(path, "pt", device="cpu")
        return handles[path].get_tensor(name)

    cur_shard = None
    for name in names:
        if name not in mh:
            continue
        if cur_shard is not None and mb[name] != cur_shard:          # one shard pair open at a time
            handles.clear()
        cur_shard = mb[name]
        Wb = get(mb[name], name)
        Wh = get(mh[name], name)
        if Wb.shape != Wh.shape:
            tensors.append({"name": name, "shape_mismatch": [list(Wb.shape), list(Wh.shape)]}); continue
        dW = Wh.to(dev).float() - Wb.to(dev).float()
        fro = float(dW.norm())
        if fro == 0.0:
            n_same += 1; continue
        n_changed += 1
        base_fro = float(Wb.to(dev).float().norm())
        ent = {"name": name, "group": group_of(name), "layer": layer_of(name), "shape": list(dW.shape),
               "frob_norm_diff": fro, "rel_frob_diff": fro / max(base_fro, 1e-30)}
        if dW.dim() == 2 and fro > a.delta_rel_eps * base_fro:
            q = min(a.delta_svd_q, min(dW.shape))
            U, S, V = torch.svd_lowrank(dW, q=q, niter=4)
            ent["top_sv"] = [float(s) for s in S[: min(5, q)]]
            ent["sv_frac_top1"] = float(S[0] ** 2 / (fro ** 2))
            u1, v1 = U[:, 0], V[:, 0]
            ent["cos_left_with_r"] = float((u1 @ r).abs()) if u1.numel() == D else None
            ent["cos_right_with_r"] = float((v1 @ r).abs()) if v1.numel() == D else None
            is_embed = name.endswith("embed_tokens.weight")
            if name.endswith(WRITERS) and dW.shape[0] == D:
                side, role, vec = "left", "write", u1
            elif is_embed and dW.shape[1] == D:
                side, role, vec = "right", "write", v1
            elif dW.shape[1] == D:
                side, role, vec = "right", "read", v1
            elif dW.shape[0] == D:
                side, role, vec = "left", "write?", u1
            else:
                side, role, vec = None, None, None
            ent["residual_side"], ent["role"] = side, role
            ent["cos_top1_with_our_r"] = float((vec @ r).abs()) if vec is not None else None
            if role == "write" and ent["sv_frac_top1"] > 0.5:
                writer_vecs.append((float(S[0]), vec.detach()))
        tensors.append(ent)
    snap = Path(a.huihui_path).resolve().name             # HF snapshot folder = the commit sha actually downloaded
    summary = {"n_tensors_compared": len(names), "n_unchanged": n_same, "n_changed": n_changed,
               "name_mismatch": missing[:50], "device": dev, "huihui_sha_pinned": HUIHUI_SHA,
               "huihui_snapshot": snap, "huihui_sha_matches_pin": snap == HUIHUI_SHA}
    ch = [t for t in tensors if "frob_norm_diff" in t and t.get("group") == "text"]
    summary["changed_text_layers"] = sorted({t["layer"] for t in ch if t["layer"] is not None})
    summary["changed_matrix_kinds"] = sorted({t["name"].split(".")[-2] for t in ch})
    summary["changed_groups"] = sorted({t["group"] for t in tensors if "frob_norm_diff" in t})
    if writer_vecs:
        ref = writer_vecs[0][1]
        M = torch.stack([s * (v if float(v @ ref) >= 0 else -v) for s, v in writer_vecs])
        _, _, Vt = torch.linalg.svd(M, full_matrices=False)
        r_h = Vt[0]
        summary["r_huihui_cos_with_our_r"] = float((r_h @ r).abs())
        if cand:
            best = max(cand, key=lambda k: float((r_h @ cand[k]).abs()))
            summary["best_matching_candidate_direction"] = {"key": best, "cos": float((r_h @ cand[best]).abs())}
        sd = paths.results / "state_directions" / "directions.pt"
        if sd.exists():
            dd = torch.load(sd, map_location="cpu")
            summary["r_huihui_cos_with_valence"] = {int(l): float((r_h.cpu() @ dd["dirs"][l]["valence"]).abs())
                                                    for l in dd["layers"]}
        torch.save({"r_huihui": r_h.cpu()}, paths.out / "huihui_r.pt")
        summary["n_rank1_writers"] = len(writer_vecs)
    write_json(out, {"tensors": tensors, "summary": summary,
                     "note": "layer = 0-indexed decoder module index from the tensor name; cosines are absolute"})
    # J6 (21 Oct): the weight delta is the pin sanity check; the commit is recorded in calibration.json too
    cp = paths.results / "calibration.json"
    cal = read_json(cp)
    if cal is not None:
        cal.setdefault("models", {}).update({"huihui_sha_pinned": HUIHUI_SHA, "huihui_snapshot": snap,
                                             "huihui_sha_matches_pin": snap == HUIHUI_SHA,
                                             "huihui_changed_text_layers": summary["changed_text_layers"]})
        write_json(cp, cal)
    mark_done(out)
    log("huihui_delta", f"{n_changed} changed / {n_same} unchanged tensors; text layers changed "
        f"{summary['changed_text_layers'][:3]}..{summary['changed_text_layers'][-3:] if summary['changed_text_layers'] else ''}; "
        f"cos(r_huihui, r) {summary.get('r_huihui_cos_with_our_r')}")
