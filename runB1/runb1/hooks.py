"""B1 projection arms: a subspace with one strength per basis direction.

Every B1 arm is an orthonormal basis b_1..b_k of residual-stream directions with strengths alpha_1..alpha_k:
  every residual WRITE (embedding, every self_attn, every mlp; runa.adapters.residual_write_modules):
        x <- x - sum_i alpha_i (x . b_i) b_i
  every decoder-LAYER output: the same with alpha_i replaced by 1 if alpha_i == 1 else 0.
So a component at alpha = 1 gets refusal_full's recipe exactly (writes AND layer outputs, the layer re-projection
being a no-op up to rounding), and a component at alpha != 1 gets the doses' recipe (writes only, Run A J9 / A2 doses),
which equals weight orthogonalisation with scale alpha, W <- (I - alpha b b^T) W, i.e. exactly the form of huihui's
own edit (dW = -alpha r_h r_h^T W, B0). Partial strengths therefore never compound across layers (DECISIONS_B1 D6).

B0 mode 'per_tensor' (coordinator addition 1): an arm may instead carry one basis PER WRITE MODULE (huihui's own
per-writer direction at that writer; register_b1_per_module); its decoder-layer outputs then get only an explicit
layer basis (span2: r_hat at 1) or nothing, i.e. the writes-only recipe = weight orthogonalisation per tensor.

Mechanics: one B1Hook per write module and one per decoder layer, registered with prepend=True AFTER the Engine was
built, so they run before runa's (inactive) projection hooks, before runa2's hooks and before the read-out taps. A B1
arm is registered in runa's ArmManager with basis None (runa's and runa2's hooks ignore it) and carries `b1 =
{"basis": [k, D], "alpha": [k]}`; it is switched only through ArmManager.use (no nesting, reset on exit).
"""
import hashlib

import torch

from runa import adapters as A
from runa.arms import orthonormal_basis, unit


class B1Hook:
    def __init__(self, mgr, kind, module_name):
        self.mgr, self.kind, self.module = mgr, kind, module_name      # kind: "write" | "layer"

    def __call__(self, module, inputs, output):
        st = self.mgr.state
        spec = getattr(st, "b1", None) if st is not None else None
        if spec is None:
            return None
        hs = output[0] if isinstance(output, tuple) else output
        B, a = spec_dev(spec, hs.device, self.kind, self.module)
        if B is None:
            return None
        x = hs.float()
        x = x - ((x @ B.T) * a) @ B
        hs2 = x.to(hs.dtype)
        return (hs2,) + tuple(output[1:]) if isinstance(output, tuple) else hs2


def spec_dev(spec, device, kind, module):
    """(basis [k, D], alphas [k]) on `device` for one hooked module, or (None, None) = leave it untouched.
    Global spec: the arm's basis at every write (alphas) and every layer output (alpha 1 components only).
    Per-module spec (B0 mode 'per_tensor'): spec['per_module'][module] at that write; spec['layer'] (or nothing) at the
    layer outputs."""
    key = (str(device), kind, module if spec.get("per_module") is not None else None)
    c = spec["_dev"].get(key)
    if c is None:
        if spec.get("per_module") is not None:
            pm = spec["per_module"].get(module) if kind == "write" else spec.get("layer")
            basis, al = (pm["basis"], pm["alpha"].float()) if pm is not None else (None, None)
        else:
            basis, al = spec["basis"], spec["alpha"].float()
            if kind == "layer":
                al = (al == 1.0).float()
        if basis is None or float(al.abs().sum()) == 0.0:
            c = (None, None)
        else:
            c = (basis.float().to(device), al.to(device))
        spec["_dev"][key] = c
    return c


def install_b1_hooks(eng):
    """Idempotent: one B1Hook per residual write module and per decoder layer (prepend=True)."""
    if getattr(eng, "_b1_hooks", None):
        return eng._b1_hooks
    hs = []
    for name, mod in A.residual_write_modules(eng.model):
        is_layer = name.count(".") == 1 and name.startswith("layers.")
        hs.append(mod.register_forward_hook(B1Hook(eng.arms, "layer" if is_layer else "write", name), prepend=True))
    eng._b1_hooks = hs
    eng._b1_write_modules = [n for n, _ in A.residual_write_modules(eng.model)
                             if not (n.count(".") == 1 and n.startswith("layers."))]
    return hs


def gram_schmidt(dirs):
    """Orthonormal basis of the directions IN ORDER (b_1 = unit(d_1), b_2 = unit(d_2 minus its part on b_1), ...), so
    a basis vector keeps the meaning of its direction (r_hat stays r_hat). Raises on a (near-)dependent direction."""
    out = []
    for d in dirs:
        v = d.detach().float().flatten().clone()
        for b in out:
            v = v - (v @ b) * b
        n = float(v.norm())
        if n < 1e-6 * max(float(d.detach().float().norm()), 1e-30):
            raise ValueError("direction is (nearly) in the span of the earlier ones")
        out.append(v / n)
    return torch.stack(out)


def register_b1(eng, name, dirs, alphas, meta=None):
    """Register B1 arm `name`: Gram-Schmidt basis of `dirs` (in order) with one strength per direction."""
    install_b1_hooks(eng)
    if len(dirs) != len(alphas):
        raise ValueError("one alpha per direction")
    for a in alphas:
        if not (0.0 < float(a) <= 1.0) and float(a) != 1.5:
            raise ValueError(f"alpha {a} not allowed (B1: 0 < alpha <= 1; 1.5 only for the descriptive r_over)")
    basis = gram_schmidt(dirs)
    spec = eng.arms.register(name, None, 1.0, False, meta or {})
    spec.b1 = {"basis": basis.cpu(), "alpha": torch.tensor([float(a) for a in alphas]), "_dev": {}}
    spec.meta = dict(spec.meta, b1_alpha=[float(a) for a in alphas], b1_rank=int(basis.shape[0]),
                     b1_basis_sha256=basis_sha(basis))
    return spec


def register_b1_per_module(eng, name, per_module_dirs, alphas, layer_dirs=None, layer_alphas=None, meta=None,
                           allow_over=False):
    """B0 mode 'per_tensor' (and the audit-M1 'measured' fidelity arm): at each write module m, the Gram-Schmidt basis
    of per_module_dirs[m] at `alphas` (a list, one per direction, the same for every module; or a dict module -> list);
    modules without an entry are untouched; decoder-layer outputs get layer_dirs at layer_alphas (e.g. r_hat at 1 for
    span2) or nothing. alpha > 1 only with allow_over (the measured fidelity arm, audit M1(a); flagged in meta)."""
    install_b1_hooks(eng)
    known = set(eng._b1_write_modules)
    bad = sorted(set(per_module_dirs) - known)
    if bad:
        raise ValueError(f"unknown write modules {bad[:4]}")
    amap = alphas if isinstance(alphas, dict) else {m: alphas for m in per_module_dirs}
    over = False
    for m, al in amap.items():
        for a in al:
            if float(a) <= 0.0 or (float(a) > 1.0 and not allow_over) or float(a) > 3.0:
                raise ValueError(f"alpha {a} not allowed in a per-module arm")
            over = over or float(a) > 1.0
    pm = {}
    for m, dirs in per_module_dirs.items():
        al = amap[m]
        if len(dirs) != len(al):
            raise ValueError("one alpha per direction")
        pm[m] = {"basis": gram_schmidt(dirs).cpu(), "alpha": torch.tensor([float(a) for a in al])}
    lay = None
    if layer_dirs:
        lay = {"basis": gram_schmidt(layer_dirs).cpu(), "alpha": torch.tensor([float(a) for a in layer_alphas])}
    spec = eng.arms.register(name, None, 1.0, False, meta or {})
    spec.b1 = {"basis": None, "alpha": None, "per_module": pm, "layer": lay, "_dev": {}}
    import hashlib
    h = hashlib.sha256()
    for m in sorted(pm):
        h.update(m.encode()); h.update(pm[m]["basis"].numpy().tobytes()); h.update(pm[m]["alpha"].numpy().tobytes())
    spec.meta = dict(spec.meta, b1_per_module=len(pm), b1_basis_sha256=h.hexdigest(), b1_alpha_over_1=over)
    return spec


def basis_sha(basis):
    return hashlib.sha256(basis.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def vec_sha(v):
    return hashlib.sha256(v.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def principal_cosines(U, V):
    """Cosines of the principal angles between span(U) and span(V) (rows = directions), largest first."""
    Qu = orthonormal_basis(list(U))
    Qv = orthonormal_basis(list(V))
    s = torch.linalg.svdvals(Qu @ Qv.T)
    return [float(x) for x in s]


def perp_unit(v, against):
    """unit(v minus its projection on span(against)); `against` a list of directions."""
    v = v.detach().float().flatten().clone()
    Q = orthonormal_basis(list(against))
    v = v - Q.T @ (Q @ v)
    return unit(v)
