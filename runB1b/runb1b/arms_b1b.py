"""Registration of the B1b-1 arms (plan §3) and the B1b null arms, from their records (sha-checked). Every arm is a
runb1.hooks B1 arm (one alpha per orthonormal basis direction; writes-only at alpha != 1, alpha = 1 components also on
the layer outputs; B1 D2). refusal_full is runa's arm (r_hat at 1) and h_hooked is B1's (r_h at 1).

  rhat_<a>   [r_hat]                at a            (0.5, 0.859, 0.922)
  rh_<a>     [r_h]                  at a            (0.5, 0.625, 0.75, 0.875)
  rhp_0250, rhp_0750, rhp_ax, rhp_top, rhp_max   [r_h_perp] at a
  nest_050, nest_max   [r_hat, r_h_perp] at (1, a)  (Gram-Schmidt: r_h_perp is already orthogonal to r_hat)
  bbnullNN   one J8 / pool direction at a <= 1      (new tier-filled bins for the key arms)
  lnullNN    one pool null at a < 1                 (the low-KL null band)
The calibrated alphas live in calibration_b1b.json["arms"][name]["alpha_run"] (the guard-band rescale included);
before calibration only the fixed-alpha arms can be registered (register_fixed_arms)."""
import torch

from runa.common import log

from runb1.arms_b1 import load_rh, load_rhat, register_rh_arm, pool_nulls
from runb1.hooks import register_b1, vec_sha

from .common_b1b import ARM_SPECS


def _components(kind, rh, r_hat, alpha):
    """(dirs, alphas) of a global-mode arm."""
    if kind == "rhat":
        return [r_hat], [alpha]
    if kind == "rh":
        return [rh["r_h"].float()], [alpha]
    if kind == "rhp":
        return [rh["r_h_perp"].float()], [alpha]
    if kind == "nest":
        return [r_hat, rh["r_h_perp"].float()], [1.0, alpha]
    raise ValueError(kind)


def register_arm(eng, name, kind, alpha, rh=None, r_hat=None, paths=None, meta=None):
    rh = rh if rh is not None else load_rh(paths)
    r_hat = r_hat if r_hat is not None else load_rhat(paths)
    meta = dict(meta or {}, b1b_kind=kind, b1b_alpha=float(alpha))
    if rh.get("mode", "global") == "per_tensor":
        if kind in ("rh", "rhp"):
            return register_rh_arm(eng, rh, r_hat, "h" if kind == "rh" else "off", name, float(alpha), meta)
        if kind == "rhat":
            return register_b1(eng, name, [r_hat], [float(alpha)], meta)
        raise NotImplementedError("nested arms in B0 mode per_tensor (B1's B0 found mode global)")
    dirs, al = _components(kind, rh, r_hat, float(alpha))
    return register_b1(eng, name, dirs, al, meta)


def register_fixed_arms(eng, paths):
    """The arms whose alpha is fixed in the plan (no calibration needed)."""
    rh, r_hat = load_rh(paths), load_rhat(paths)
    names = []
    for name, (kind, a) in ARM_SPECS.items():
        if isinstance(a, float):
            register_arm(eng, name, kind, a, rh, r_hat)
            names.append(name)
    return names


def register_b1b_arms(eng, paths, log_fn=log):
    """Every B1b arm from calibration_b1b.json (alpha_run; sha of r_h / r_hat checked) and every B1b null."""
    from .common_b1b import screen_input
    cal = screen_input(paths.results, "calibration_b1b.json")          # D81: required inside a shard
    rh, r_hat = load_rh(paths), load_rhat(paths)
    if rh is None:
        return []
    if cal and (cal.get("r_h_sha256") != rh["r_h_sha256"] or cal.get("r_hat_sha256") != vec_sha(r_hat)):
        raise ValueError("calibration_b1b.json was made for a different r_h / r_hat")
    names = []
    arms = cal.get("arms") or {}
    for name, (kind, a) in ARM_SPECS.items():
        rec = arms.get(name)
        alpha = rec["alpha_run"] if rec else (a if isinstance(a, float) else None)
        if alpha is None:
            continue
        register_arm(eng, name, kind, alpha, rh, r_hat, meta={"g4": (rec or {}).get("g4")})
        names.append(name)
    pn = pool_nulls(paths)
    import os
    bd_p = paths.results / "b1_dirs.pt"
    bd = torch.load(bd_p, map_location="cpu") if os.path.exists(bd_p) else {}
    for nm, r in sorted(((cal.get("bins") or {}).get("bin_nulls") or {}).items()):
        if not r.get("ok"):
            continue
        d = pn.get(r["source"])
        if d is None:
            d = (bd.get("bin_fill_tier1") or {}).get(r["source"])
        if d is not None and vec_sha(d.float()) == r["source_sha256"]:
            register_b1(eng, nm, [d.float()], [float(r["alpha"])], {"source": r["source"], "bin": r.get("bin")})
            names.append(nm)
    for nm, r in sorted((cal.get("lnulls") or {}).items()):
        d = pn.get(r["source"])
        if r.get("ok") and d is not None and vec_sha(d) == r["source_sha256"]:
            register_b1(eng, nm, [d], [float(r["alpha"])], {"source": r["source"], "null_band": True})
            names.append(nm)
    if log_fn:
        log_fn("arms_b1b", f"registered {len(names)} B1b arms / nulls")
    return names
