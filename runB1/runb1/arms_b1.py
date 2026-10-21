"""Registration of every B1 arm from its records (sha256-checked; an arm whose record does not match its ingredients is
never registered, so a stale calibration can never run silently).

  h_hooked  [r_h]                at 1          (fidelity arm; G-fid)
  h_klmatch [r_h]                at alpha_k<1  (writes only; KL = KL(refusal_full) +-15 %, smoke)
  r_boost   [r_hat, n_1(, n_2)]  at 1, a(, a)  (J8-pool nulls; KL = KL(huihui) +-15 %, smoke; a <= 1)
  h_off     [r_h_perp]           at 1
  span2     [r_hat, r_h]         at 1, 1       (Gram-Schmidt: span{r_hat, r_h} = span{r_hat, r_h_perp})
  multi_r   [r_hat, c_1, c_2]    at 1, 1, 1    (smoke-selected components)
  r_over    [r_hat]              at 1.5        (descriptive only: reflection)
  bnullNN   [n]                  at a <= 1     (smoke bin fill)
  rk?NN     [(r_hat,) n_1(, n_2)] at (1,) a, a (rank-matched null families; s3)
B0 mode (geometry r_h.pt 'mode', chosen mechanically from the direction spread): 'global' as above; 'per_tensor':
h_hooked / h_klmatch / h_off / span2 use each writer's own direction u_t at that writer (register_rh_arm), writes only
(span2 keeps r_hat at 1 on the layer outputs).
"""
import torch

from runa.common import read_json, log

from .common_b1 import (H_HOOKED, H_KLMATCH, R_BOOST, H_OFF, SPAN2, MULTI_R, R_OVER, R_OVER_ALPHA, RANK_FAMILIES)
from .hooks import register_b1, register_b1_per_module, vec_sha, perp_unit


def load_rh(paths):
    p = paths.results / "geometry" / "r_h.pt"
    if not p.exists():
        return None
    d = torch.load(p, map_location="cpu")
    if vec_sha(d["r_h"]) != d.get("r_h_sha256") or vec_sha(d["r_h_perp"]) != d.get("r_h_perp_sha256"):
        raise ValueError("geometry/r_h.pt: stored sha256 does not match the tensors")
    if d.get("mode", "global") not in ("global", "per_tensor"):
        raise ValueError(f"geometry/r_h.pt: unknown mode {d.get('mode')}")
    if d.get("mode") == "per_tensor":
        from .geometry import per_tensor_sha
        if per_tensor_sha(d["per_tensor"]) != d.get("per_tensor_sha256"):
            raise ValueError("geometry/r_h.pt: per-tensor directions do not match their sha256")
    return d


def load_rhat(paths):
    d = torch.load(paths.results / "refusal_direction" / "refusal_direction.pt", map_location="cpu")
    r = d["r_hat"].float().flatten()
    return r / r.norm()


def pool_nulls(paths):
    """{name: unit direction} of A2's J8 nulls (results/state_directions/arm_dirs.pt)."""
    p = paths.results / "state_directions" / "arm_dirs.pt"
    if not p.exists():
        return {}
    d = torch.load(p, map_location="cpu")
    return {k: v["dir"].float().flatten() for k, v in sorted((d.get("nulls") or {}).items())}


def null_kls(paths):
    """{pool null name: its alpha-1 KL recorded by A2's J8 search}."""
    p = paths.results / "state_directions" / "arm_dirs.pt"
    if not p.exists():
        return {}
    d = torch.load(p, map_location="cpu")
    return {k: float((v.get("meta") or {}).get("kl")) for k, v in (d.get("nulls") or {}).items()
            if (v.get("meta") or {}).get("kl") is not None}


def register_rh_arm(eng, rh, r_hat, kind, name, alpha=1.0, meta=None):
    """kind 'h' (r_h), 'off' (r_h_perp), 'span2' (span{r_hat, r_h}); in B0 mode 'per_tensor' per writer."""
    meta = dict(meta or {}, b0_mode=rh.get("mode", "global"))
    if kind == "h_measured":                       # audit M1(a): huihui's edit as measured (own alpha per writer)
        apm = rh.get("alpha_per_module") or {}
        src = rh["per_tensor"] if rh.get("mode", "global") == "per_tensor" else {m: rh["r_h"] for m in apm}
        dirs = {m: [src[m].float()] for m in apm if m in src}
        return register_b1_per_module(eng, name, dirs, {m: [apm[m]] for m in dirs},
                                      meta=dict(meta, recipe="measured"), allow_over=True)
    if rh.get("mode", "global") == "per_tensor":
        pt = rh["per_tensor"]
        if kind == "h":
            return register_b1_per_module(eng, name, {m: [u.float()] for m, u in pt.items()}, [alpha], meta=meta)
        if kind == "off":
            return register_b1_per_module(eng, name, {m: [perp_unit(u.float(), [r_hat])] for m, u in pt.items()},
                                          [alpha], meta=meta)
        if kind == "span2":
            return register_b1_per_module(eng, name, {m: [r_hat, u.float()] for m, u in pt.items()}, [1.0, 1.0],
                                          layer_dirs=[r_hat], layer_alphas=[1.0], meta=meta)
    else:
        if kind == "h":
            return register_b1(eng, name, [rh["r_h"].float()], [alpha], meta)
        if kind == "off":
            return register_b1(eng, name, [rh["r_h_perp"].float()], [alpha], meta)
        if kind == "span2":
            return register_b1(eng, name, [r_hat, rh["r_h"].float()], [1.0, 1.0], meta)
    raise ValueError(kind)


def _dirs_ok(rec_shas, dirs):
    return list(rec_shas) == [vec_sha(d) for d in dirs]


def register_b1_arms(eng, paths, log_fn=log, only=None):
    """Register every B1 arm whose record exists and matches. Returns the registered names."""
    names = []
    rh = load_rh(paths)
    rhat_p = paths.results / "refusal_direction" / "refusal_direction.pt"
    if rh is None or not rhat_p.exists():
        if log_fn:
            log_fn("arms_b1", "no geometry/r_h.pt or refusal direction: no B1 arm registered")
        return names
    r_hat = load_rhat(paths)
    if vec_sha(r_hat) != rh.get("r_hat_sha256"):
        raise ValueError("r_h.pt was built against a different r_hat than results/refusal_direction")
    cal = read_json(paths.results / "calibration_b1.json") or {}
    geo_sha = rh["r_h_sha256"]

    def want(n):
        return only is None or n in only

    def reg(name, dirs, alphas, meta):
        register_b1(eng, name, dirs, alphas, meta)
        names.append(name)

    def reg_rh(name, kind, alpha=1.0, meta=None):
        register_rh_arm(eng, rh, r_hat, kind, name, alpha, meta)
        names.append(name)
    recipe = cal.get("h_hooked_recipe") or rh.get("h_hooked_recipe") or "unit"
    if want(H_HOOKED):
        reg_rh(H_HOOKED, "h_measured" if recipe == "measured" else "h", 1.0, {"r_h_sha256": geo_sha,
                                                                            "recipe": recipe})
    if want(H_OFF):
        reg_rh(H_OFF, "off", 1.0, {"r_h_perp_sha256": rh["r_h_perp_sha256"]})
    if want(SPAN2):
        reg_rh(SPAN2, "span2", 1.0, {"r_h_sha256": geo_sha})
    if want(R_OVER):
        reg(R_OVER, [r_hat], [R_OVER_ALPHA], {"descriptive": True})
    k = cal.get(H_KLMATCH) or {}
    if want(H_KLMATCH) and k:
        if k.get("r_h_sha256") == geo_sha:
            reg_rh(H_KLMATCH, "h", float(k["alpha"]), {"alpha": k["alpha"], "kl": k.get("kl")})
        elif log_fn:
            log_fn("arms_b1", "h_klmatch NOT registered: calibrated for a different r_h")
    pn = pool_nulls(paths)
    b = cal.get(R_BOOST) or {}
    if want(R_BOOST) and b.get("ok"):
        dirs = [pn[n] for n in b["nulls"] if n in pn]
        if len(dirs) == len(b["nulls"]) and _dirs_ok(b["null_sha256"], dirs) and b.get("r_hat_sha256") == vec_sha(r_hat):
            reg(R_BOOST, [r_hat] + dirs, [1.0] + [float(b["alpha"])] * len(dirs),
                {"nulls": b["nulls"], "alpha": b["alpha"], "kl_grouped": b.get("kl_grouped")})
        elif log_fn:
            log_fn("arms_b1", "r_boost NOT registered: its null directions do not match the record")
    m = cal.get(MULTI_R) or {}
    dp = paths.results / "b1_dirs.pt"
    bd = torch.load(dp, map_location="cpu") if dp.exists() else {}
    if want(MULTI_R) and m.get("ok") and "multi_r_components" in bd:
        comps = [c.float() for c in bd["multi_r_components"]]
        if _dirs_ok(m["component_sha256"], comps) and m.get("r_hat_sha256") == vec_sha(r_hat):
            reg(MULTI_R, [r_hat] + comps, [1.0] * (1 + len(comps)), {"n_components": len(comps), "kl": m.get("kl")})
        elif log_fn:
            log_fn("arms_b1", "multi_r NOT registered: components do not match the record")
    for nm, rec in sorted((cal.get("bin_nulls") or {}).items()):
        if not want(nm) or not rec.get("ok"):
            continue
        d = pn.get(rec["source"])
        if d is None:                                  # re-audit N9: tier-1 directions (J8 candidates outside the pool)
            d = (bd.get("bin_fill_tier1") or {}).get(rec["source"])
            d = d.float() if d is not None else None
        if d is not None and vec_sha(d) == rec["source_sha256"]:
            reg(nm, [d], [float(rec["alpha"])], {"source": rec["source"], "alpha": rec["alpha"], "kl": rec.get("kl"),
                                                 "bin": rec.get("bin")})
    rn = read_json(paths.results / "rank_nulls" / "rank_nulls.json") or {}
    for fam, frec in sorted((rn.get("families") or {}).items()):
        inc_rhat = RANK_FAMILIES[fam][1]
        for nm, rec in sorted((frec.get("nulls") or {}).items()):
            if not want(nm) or not rec.get("ok"):
                continue
            dirs = [pn.get(s) for s in rec["sources"]]
            if any(d is None for d in dirs) or not _dirs_ok(rec["source_sha256"], dirs):
                continue
            pre = [r_hat] if inc_rhat else []
            reg(nm, pre + dirs, [1.0] * len(pre) + [float(rec["alpha"])] * len(dirs),
                {"family": fam, "sources": rec["sources"], "alpha": rec["alpha"], "kl": rec.get("kl")})
    if log_fn:
        log_fn("arms_b1", f"registered {len(names)} B1 arms: {', '.join(names[:14])}{' ...' if len(names) > 14 else ''}")
    return names
