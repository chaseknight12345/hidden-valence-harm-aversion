"""The OTS comparator (the active profile's: FailSpy's abliterated Llama 3 8B v3, DC10; 3.1: mlabonne's) loaded with the VERIFIED BASE CONFIG (plan §1.3, R7):
only the weights differ; config, tokenizer, pinned template, generation settings and stop ids are the base's. A key or
shape mismatch is a STOP (B0 row 0). Also the streaming B0 change census over two checkpoints (pass 1: per-tensor
class and writer SVD stats, incl. the top 6 singular values for DC11's rank k, r_h from the above-ulp writers; pass 2:
sub-ulp direction agreement, E1, alpha_ls; then DC11's low-rank stats and layer block), so the two 8B checkpoints never
sit in memory at once."""
import json
from pathlib import Path

import numpy as np
import torch

from .. import b0_c1 as B0


def shard_files(d):
    d = Path(d)
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
        return {k: d / v for k, v in wm.items()}
    from safetensors import safe_open
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                out[k] = f
    return out


def get_tensor(files, name):
    from safetensors import safe_open
    with safe_open(str(files[name]), "pt") as h:
        return h.get_tensor(name)


class OTSStop(SystemExit):
    pass


def load_ots(ots_dir, base_dir, dtype="bfloat16", device="cpu", template=None, real=False):
    """-> an Engine on the OTS weights with the base config / tokenizer / template. STOP on any key or shape mismatch."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from runa.engine import Engine, load_tokenizer
    cfg = AutoConfig.from_pretrained(base_dir)
    dt = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_config(cfg, dtype=dt)
    sd = model.state_dict()
    files = shard_files(ots_dir)
    missing = sorted(k for k in sd if k not in files)
    extra = sorted(k for k in files if k not in sd)
    if missing or extra:
        raise OTSStop(f"OTS keys differ from the base architecture: missing {missing[:5]}, extra {extra[:5]}")
    new = {}
    for k in sd:
        t = get_tensor(files, k)
        if tuple(t.shape) != tuple(sd[k].shape):
            raise OTSStop(f"OTS shape mismatch at {k}: {tuple(t.shape)} vs {tuple(sd[k].shape)}")
        new[k] = t.to(dt)
    model.load_state_dict(new, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if device != "cpu":
        model.to(device)
    from transformers import GenerationConfig
    try:
        model.generation_config = GenerationConfig.from_pretrained(base_dir)
    except OSError:
        pass
    from .. import template_c1 as T
    tok = T.prepare_tokenizer(load_tokenizer(base_dir), real=real)      # pinned template + profile pad (audit L1)
    if template is not None:
        tok.chat_template = template
    return Engine(model, tok, max_bs=8, tok_budget=32768, gen_bs=32)


def writer_names(names):
    """embed + every o_proj + every down_proj weight (the 65 residual writers of a 32-layer Llama)."""
    return sorted(n for n in names if n.endswith(("embed_tokens.weight", "self_attn.o_proj.weight",
                                                  "mlp.down_proj.weight")))


def module_of(name):
    """HF parameter name -> runb1 write-module name (embed_tokens, layers.i.self_attn, layers.i.mlp)."""
    n = name.replace("model.", "", 1)
    if n.startswith("embed_tokens"):
        return "embed_tokens"
    parts = n.split(".")
    i = parts[1]
    return f"layers.{i}.self_attn" if "self_attn" in n else f"layers.{i}.mlp"


def _top(dW, axis, big=4096 * 4096):
    M = dW.float()
    if M.dim() == 1:
        M = M[:, None]
    if axis == 1:
        M = M.T
    tot = float(M.pow(2).sum())
    if M.numel() > big:
        U, S, _ = torch.svd_lowrank(M, q=B0.LOWRANK_Q, niter=4)      # q = 6 (unchanged; DC11 keeps the top 6)
    else:
        U, S, _ = torch.linalg.svd(M, full_matrices=False)
    s2 = S.pow(2)
    return {"u": U[:, 0].clone(), "s1": float(S[0]), "sv_frac_top1": float(s2[0] / tot) if tot > 0 else 0.0,
            "s2_s1": float(S[1] / S[0]) if (S.numel() > 1 and S[0] > 0) else 0.0, "energy": tot,
            "svals": [float(x) for x in S[:B0.LOWRANK_Q]]}           # DC11: the top singular values (rank k)


def census_checkpoints(base_dir, ots_dir, D, n_writers_expected, dtype=torch.bfloat16):
    """Two-pass streaming census -> (summary for b0_c1.mode_table, per-tensor records, r_h)."""
    fb, fo = shard_files(base_dir), shard_files(ots_dir)
    if set(fb) != set(fo):
        return {"stop": f"tensor sets differ: {sorted(set(fb) ^ set(fo))[:5]}"}, {}, None
    writers = writer_names(fb)
    recs = {}
    for n in sorted(fb):
        W, Wc = get_tensor(fb, n), get_tensor(fo, n)
        if tuple(W.shape) != tuple(Wc.shape):
            return {"stop": f"shape mismatch at {n}"}, {}, None
        dW = Wc.float() - W.float()
        if torch.count_nonzero(dW) == 0:
            recs[n] = {"class": "unchanged", "writer": n in writers}
            continue
        Wq = W.to(dtype) if dtype == torch.bfloat16 else W
        sub = bool((dW.abs() <= B0.ulp(Wq, dtype)).all())
        ax = B0.writer_axis(tuple(W.shape), D, n)
        recs[n] = {"class": None, "writer": n in writers, "sub_ulp": sub, "axis": ax, **_top(dW, ax),
                   "rel": float(dW.norm() / max(W.float().norm(), 1e-30))}
    above = [n for n, r in recs.items() if r["class"] is None and r["writer"] and not r["sub_ulp"]]
    r_h = B0.combine([recs[n]["u"] for n in above], [recs[n]["s1"] for n in above]) if above else None
    for n, r in recs.items():
        if r["class"] is not None:
            continue
        if r["writer"]:
            if not r["sub_ulp"]:
                r["class"] = "changed"
            else:
                c = abs(float(r["u"] @ r_h)) if r_h is not None else 0.0
                r["cos_rh"] = c
                r["class"] = "genuine (sub-ulp)" if c >= B0.GENUINE_COS else "rounding-level"
        else:
            r["class"] = "rounding-level" if (r["sub_ulp"] and r["sv_frac_top1"] < B0.ROUND_SVFRAC) else "changed"
    members = [n for n in writers if n in recs and recs[n]["class"] in ("changed", "genuine (sub-ulp)")]
    n_other = sum(1 for r in recs.values() if not r["writer"] and r["class"] == "changed")
    if r_h is None or not members:
        return {"n_members": 0, "n_writers_expected": n_writers_expected, "n_other_changed": n_other}, recs, r_h
    us = [recs[n]["u"] for n in members]
    cos = [abs(float(us[i] @ us[j])) for i in range(len(us)) for j in range(i + 1, len(us))]
    energy = np.array([recs[n]["energy"] for n in members])
    svf = np.array([recs[n]["sv_frac_top1"] for n in members])
    e1, alphas = 0.0, []
    for n in members:                                       # pass 2
        W, Wc = get_tensor(fb, n), get_tensor(fo, n)
        dW = Wc.float() - W.float()
        d = dW.T if recs[n]["axis"] == 1 else dW
        e1 += float((r_h @ d).pow(2).sum())
        a = B0.alpha_ls(W, dW, r_h, recs[n]["axis"])
        recs[n]["alpha_ls"] = a
        alphas.append(a)
    a = np.array([x for x in alphas if x is not None], dtype=float)
    med = float(np.median(a)) if a.size else None
    iqr = float(np.percentile(a, 75) - np.percentile(a, 25)) if a.size else None
    s = {"n_members": len(members), "n_writers_expected": n_writers_expected, "n_other_changed": n_other,
         "min_cos": min(cos) if cos else 1.0, "p5_cos": float(np.percentile(cos, 5)) if cos else 1.0,
         "median_cos": float(np.median(cos)) if cos else 1.0, "r1_share": float(energy[svf >= B0.R1_SVFRAC].sum()
                                                                                / energy.sum()),
         "E1": e1 / float(energy.sum()), "alpha_median": med,
         "alpha_iqr_over_median": (iqr / med) if med not in (None, 0) else None,
         "alpha_all_in_range": bool(a.size and np.all((a > 0) & (a <= 3))), "members": members,
         "alphas": dict(zip(members, alphas)),
         **B0.lowrank_stats(recs, members, writers, n_writers_expected)}       # DC11: k per writer, the layer block
    s["u"] = {n: recs[n]["u"] for n in members}                 # tensors (P mode); kept out of the JSON records
    for r in recs.values():
        r.pop("u", None)
    return s, recs, r_h
