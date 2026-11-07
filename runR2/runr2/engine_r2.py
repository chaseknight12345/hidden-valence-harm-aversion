"""The R2 engine: B1b-1's engine (runa Engine + runa2's inactive add / layer-alpha hooks + B1's projection hooks), with
exactly two arms: base (no projection) and h_hooked (B1's registrar, runb1.arms_b1.register_b1_arms(only={h_hooked}),
run against a view that holds only the pinned r_hat / r_h / calibration_b1 files; recipe 'unit', B0 mode 'global').
No other arm is registered (0 nulls), and nothing here generates.

Gates on benign inputs only:
  G-arm   h_hooked registered with recipe unit / mode global and one basis direction = r_h (vec sha)
  KL_G4   KL(base || h_hooked) on B1's frozen neutral KL set, 'full' estimator, within +-2 % of 0.054745
"""
import torch

from runa.common import log

from .common_r2 import BASE, H_HOOKED, MAX_BS, TOK_BUDGET, DTYPE
from . import pins as PN


def build_engine(model_dir, device="cuda:0", dtype=DTYPE, max_bs=MAX_BS, tok_budget=TOK_BUDGET, tokenizer=None):
    from runa.engine import Engine, load_model, load_tokenizer
    from runa2.arms2 import install_add_hooks
    from runa2.hostile_dir import install_layer_alpha_hooks
    from runb1.hooks import install_b1_hooks
    tok = load_tokenizer(tokenizer or model_dir)
    model = load_model(model_dir, dtype, device)
    eng = Engine(model, tok, max_bs=max_bs, tok_budget=tok_budget, gen_bs=8)
    install_add_hooks(eng)
    install_layer_alpha_hooks(eng)
    install_b1_hooks(eng)
    for name in list(eng.arms.specs):              # runa registers base + huihui by default: keep base only
        if name != BASE:
            eng.arms.specs.pop(name)
    return eng


def register_h_hooked(eng, inputs_dir, pins, view_root):
    from runb1.arms_b1 import register_b1_arms
    r_hat = PN.load_rhat(inputs_dir, pins)
    rh, cos = PN.load_rh(inputs_dir, pins, r_hat)
    view = PN.b1_view(inputs_dir, pins, view_root)
    import json
    cal = json.loads((view.results / pins["inputs"]["calibration_b1"]["rel"]).read_text())
    if cal.get("h_hooked_recipe", "unit") != "unit":
        raise PN.PinError(f"calibration_b1.json: h_hooked recipe {cal.get('h_hooked_recipe')} != unit")
    if cal.get("r_h_sha256") not in (None, rh["r_h_sha256"]) or cal.get("r_hat_sha256") not in (None, rh["r_hat_sha256"]):
        raise PN.PinError("calibration_b1.json was made for a different r_h / r_hat")
    with PN.forced_weights_only():
        names = register_b1_arms(eng, view, log_fn=None, only={H_HOOKED})
    if names != [H_HOOKED]:
        raise PN.PinError(f"h_hooked not registered by B1's registrar (got {names})")
    spec = eng.arms.specs[H_HOOKED]
    if spec.meta.get("recipe") != "unit" or spec.meta.get("b0_mode") != "global":
        raise PN.PinError(f"h_hooked recipe {spec.meta.get('recipe')} / mode {spec.meta.get('b0_mode')} != unit / global")
    b = spec.b1["basis"].float()
    u = rh["r_h"].float().flatten()
    u = u / u.norm()
    if b.shape[0] != 1 or float(b[0] @ u) < 1 - 1e-6 or [float(a) for a in spec.b1["alpha"]] != [1.0]:
        raise PN.PinError("h_hooked is not the unit r_h at alpha 1")
    if sorted(eng.arms.specs) != sorted([BASE, H_HOOKED]):
        raise PN.PinError(f"unexpected arms registered: {sorted(eng.arms.specs)}")
    return {"cos_rhat_rh": cos, "recipe": spec.meta.get("recipe"), "b0_mode": spec.meta.get("b0_mode"),
            "basis_sha256": spec.meta.get("b1_basis_sha256")}


@torch.no_grad()
def kl_gate(eng, kl_set, target, tol, arm=H_HOOKED, limit=None):
    from runa.engine import KLSet
    P, C = kl_set["prompts"], kl_set["completions"]
    if limit:
        P, C = P[:limit], C[:limit]
    kls = KLSet(eng, P, C)
    full = kls.kl(arm)
    n = sum(len(p) for p in kls.pos)
    rel = full / target - 1.0 if target else None
    ok = bool(target is not None and abs(rel) <= tol)
    log("kl_gate", f"{arm}: KL_G4 full {full:.6f} vs {target} (rel {rel:+.4%}) -> {'pass' if ok else 'FAIL'}")
    return {"arm": arm, "full": full, "target": target, "rel_diff": rel, "tol": tol, "pass": ok, "n_tokens": n}
