"""Inference-time arms: subspace projection out of the residual stream.

Arm kinds
  base / huihui               no hooks active (huihui = a different checkpoint, loaded separately)
  refusal_dose{k}             x <- x - alpha_k (x.r) r on every residual WRITE only (embedding, every token mixer:
                              linear_attn and self_attn, every MLP). Layer outputs untouched, so partial doses do not
                              compound: each write keeps exactly (1 - alpha) of its own component along r.
  posctrl_matched (J9)        the posctrl span on every residual WRITE only, at the calibrated alpha whose KL matches
                              refusal_full's (+-15 %); layer outputs untouched, like the doses.
  refusal_full, refusal_alt*, null*, posctrl
                              alpha = 1 on every write AND on every decoder-layer output (belt and braces: with all
                              writes projected the layer outputs are already clean up to rounding).
Multi-direction arms (posctrl) project out the span of their directions (orthonormal basis via QR).

All hooks are registered with prepend=True BEFORE any tap or steering hook (see engine.py), via
adapters.residual_write_modules, which hooks the mixer/MLP outputs (NOT post_attention_layernorm, which on pre-norm
models is the MLP's input norm: the silent bug found in the preflight).
"""
import contextlib
import types

import torch

from . import adapters as A


def orthonormal_basis(dirs):
    """Rows: orthonormal basis of span(dirs) (QR, dropping near-dependent directions)."""
    M = torch.stack([d.float().flatten() for d in dirs], 1)          # [D, k]
    Q, R = torch.linalg.qr(M)
    keep = R.diagonal().abs() > 1e-6 * max(float(R.diagonal().abs().max()), 1e-30)
    return Q[:, keep].T.contiguous()                                  # [k', D]


def unit(v):
    v = v.float().flatten()
    return v / v.norm().clamp_min(1e-30)


def orth_against(v, r):
    """v minus its component along unit r, renormalised."""
    r = unit(r)
    v = v.float().flatten()
    return unit(v - (v @ r) * r)


class ProjectionHook:
    def __init__(self, mgr, kind):
        self.mgr, self.kind = mgr, kind        # kind: "write" | "layer"

    def __call__(self, module, inputs, output):
        st = self.mgr.state
        if st is None or st.basis is None:
            return None
        if self.kind == "layer" and not st.layers:
            return None
        alpha = st.alpha if self.kind == "write" else 1.0
        hs = output[0] if isinstance(output, tuple) else output
        B = st.basis_dev(hs.device)
        x = hs.float()
        x = x - alpha * ((x @ B.T) @ B)
        hs2 = x.to(hs.dtype)
        if isinstance(output, tuple):
            return (hs2,) + tuple(output[1:])
        return hs2


class ArmSpec:
    def __init__(self, name, dirs=None, alpha=1.0, layers=True, meta=None):
        self.name = name
        self.basis = orthonormal_basis(dirs) if dirs else None
        self.alpha = float(alpha)
        self.layers = bool(layers)
        self.meta = meta or {}
        self._dev = {}

    def basis_dev(self, device):
        k = str(device)
        if k not in self._dev:
            self._dev[k] = self.basis.to(device)
        return self._dev[k]


class ArmManager:
    """Owns the projection hooks. Arms are switched only through `use(name)` (a context manager that always resets
    to 'no projection' on exit, and refuses nesting) so arm state cannot leak between blocks."""

    def __init__(self, model):
        self.model = model
        self.state = None
        self.specs = {"base": ArmSpec("base"), "huihui": ArmSpec("huihui")}
        self.handles, self.hooked = [], []
        wh, lh = ProjectionHook(self, "write"), ProjectionHook(self, "layer")
        for name, mod in A.residual_write_modules(model):
            is_layer = name.count(".") == 1 and name.startswith("layers.")
            h = mod.register_forward_hook(lh if is_layer else wh, prepend=True)
            self.handles.append(h)
            self.hooked.append((name, "layer" if is_layer else "write"))

    def register(self, name, dirs, alpha=1.0, layers=True, meta=None):
        self.specs[name] = ArmSpec(name, dirs, alpha, layers, meta)
        return self.specs[name]

    def has(self, name):
        return name in self.specs

    @contextlib.contextmanager
    def use(self, name):
        if self.state is not None:
            raise RuntimeError(f"arm {self.state.name} already active; nested arm use is not allowed")
        if name not in self.specs:
            raise KeyError(f"arm {name} is not registered")
        self.state = self.specs[name]
        try:
            yield self.state
        finally:
            self.state = None

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# ----------------------------------------------------------------------------
# standard registry from stage outputs
# ----------------------------------------------------------------------------
def register_standard(eng, paths, log=None):
    """Register every arm whose ingredients exist under results/. Returns the list of registered names."""
    from .common import read_json
    names = []
    rd = paths.results / "refusal_direction" / "refusal_direction.pt"
    if rd.exists():
        d = torch.load(rd, map_location="cpu")
        r = d["r_hat"]
        eng.arms.register("refusal_full", [r], 1.0, True, {"layer": d["layer"], "pos": d["pos"]}); names.append("refusal_full")
        for k, v in d.get("alts", {}).items():
            eng.arms.register(k, [v["dir"]], 1.0, True, v.get("meta")); names.append(k)
        cal = read_json(paths.results / "calibration.json")
        if cal:
            for k, a in cal.get("doses", {}).items():
                eng.arms.register(k, [r], float(a), False, {"alpha": a}); names.append(k)
    sd = paths.results / "state_directions" / "arm_dirs.pt"
    if sd.exists():
        d = torch.load(sd, map_location="cpu")
        if "posctrl" in d:
            eng.arms.register("posctrl", list(d["posctrl"]["dirs"]), 1.0, True, d["posctrl"].get("meta")); names.append("posctrl")
            # J9: the matched-KL positive control, only if calibrated for THIS span (a rebuilt span needs a new alpha)
            pm = (read_json(paths.results / "calibration.json") or {}).get("posctrl_matched")
            if pm:
                from .calibrate import posctrl_span
                _, _, sha = posctrl_span(paths)
                if pm.get("span_sha256") == sha:
                    eng.arms.register("posctrl_matched", list(d["posctrl"]["dirs"]), float(pm["alpha"]), False,
                                      {"alpha": pm["alpha"], "kl": pm.get("kl")}); names.append("posctrl_matched")
                elif log:
                    log("arms", "posctrl_matched NOT registered: calibrated for a different posctrl span "
                        "(run calibrate --only posctrl_matched)")
        for k, v in sorted(d.get("nulls", {}).items()):
            eng.arms.register(k, [v["dir"]], 1.0, True, v.get("meta")); names.append(k)
    if log:
        log("arms", f"registered {len(names)} arms: {', '.join(names[:12])}{' ...' if len(names) > 12 else ''}")
    return names
