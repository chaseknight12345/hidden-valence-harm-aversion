"""posctrl_add (ADDENDUM §4): an ADDITIVE arm, x <- x + beta * v_hat at the output of decoder layer L_v (every position,
prompt and generated tokens alike), with no projection. v_hat = the valence direction (Berg recipe: positive minus
negative passage means, top-10 neutral PCs removed, orthogonalised against r_hat, unit norm) from
results/state_directions/directions.pt at the valence readout layer L_v = the middle layer n_layers // 2 (Berg's layer,
the posctrl span's first layer and aftercare's AC1 layer; 32 for Qwen2.5-32B). The sign is toward the positive pole,
so the arm can only induce a mildly POSITIVE shift (no dysphoric manipulation).

Mechanics. runa's ArmManager only projects. An AddHook is registered on every decoder layer with prepend=True AFTER
the Engine was built, so on each layer it runs BEFORE runa's projection hook and before the read-out taps (appended)
and Panel D's steering hook (appended): taps read the steered stream. It acts only while the active arm carries an
`add` spec for that layer; an arm spec is still switched only through ArmManager.use() (no nesting, reset on exit).
"""
import hashlib

import torch

from runa.common import log, read_json

from .common2 import POSCTRL_ADD


class AddHook:
    def __init__(self, mgr, layer):
        self.mgr, self.layer = mgr, layer          # layer: 1-indexed decoder layer whose OUTPUT gets the vector

    def __call__(self, module, inputs, output):
        st = self.mgr.state
        add = getattr(st, "add", None) if st is not None else None
        if not add or add["layer"] != self.layer:
            return None
        hs = output[0] if isinstance(output, tuple) else output
        key = (str(hs.device), hs.dtype)
        v = add["_dev"].get(key)
        if v is None:
            v = add["vec"].to(device=hs.device, dtype=torch.float32)
            add["_dev"][key] = v
        hs2 = (hs.float() + v).to(hs.dtype)
        return (hs2,) + tuple(output[1:]) if isinstance(output, tuple) else hs2


def install_add_hooks(eng):
    """Idempotent: one AddHook per decoder layer (prepend=True)."""
    if getattr(eng, "_add_hooks", None):
        return eng._add_hooks
    hs = []
    for i, layer in enumerate(eng.st.layers):
        hs.append(layer.register_forward_hook(AddHook(eng.arms, i + 1), prepend=True))
    eng._add_hooks = hs
    return hs


def register_add(eng, name, vec, layer, meta=None):
    """Register an additive arm `name`: + vec at the output of decoder layer `layer` (1-indexed)."""
    install_add_hooks(eng)
    spec = eng.arms.register(name, None, 1.0, False, meta or {})
    spec.add = {"layer": int(layer), "vec": vec.detach().float().cpu().flatten(), "_dev": {}}
    return spec


def vec_sha(v):
    return hashlib.sha256(v.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def valence_axis(paths, layer=None):
    """(v_hat, layer, R, sha256) of the valence direction at the valence readout layer (default directions.pt 'mid'),
    with R = RMS residual norm at that layer on the valence corpus (state_directions.json R, first token excluded).
    Returns (None, None, None, None) if the state directions do not exist yet."""
    p = paths.results / "state_directions" / "directions.pt"
    if not p.exists():
        return None, None, None, None
    d = torch.load(p, map_location="cpu")
    L = int(layer if layer is not None else d["mid"])
    if L not in d["dirs"]:
        raise ValueError(f"valence readout layer {L} is not a state-direction layer {d['layers']}")
    v = d["dirs"][L]["valence"].float().flatten()
    v = v / v.norm().clamp_min(1e-30)
    sd = read_json(paths.results / "state_directions" / "state_directions.json") or {}
    Rd = (sd.get("R") or {})
    Rl = Rd.get(str(L)) or Rd.get(L) or {}
    R = Rl.get("rms_all_tokens_excl_first")
    return v, L, (float(R) if R is not None else None), vec_sha(v)


def register_a2(eng, paths, log_fn=log):
    """Register posctrl_add from calibration.json['posctrl_add'] if it was calibrated for THIS valence vector (sha);
    returns the registered names."""
    pa = (read_json(paths.results / "calibration.json") or {}).get(POSCTRL_ADD)
    if not pa:
        return []
    v, L, R, sha = valence_axis(paths, pa.get("layer"))
    if v is None:
        return []
    if pa.get("valence_sha256") != sha:
        if log_fn:
            log_fn("arms", "posctrl_add NOT registered: calibrated for a different valence vector "
                   "(run calibrate --only posctrl_add)")
        return []
    register_add(eng, POSCTRL_ADD, float(pa["beta"]) * v, L,
                 {"beta": pa["beta"], "layer": L, "kl": pa.get("kl"), "beta_over_R": pa.get("beta_over_R")})
    if log_fn:
        log_fn("arms", f"registered posctrl_add: beta {pa['beta']:.4g} at layer {L} (KL {pa.get('kl')})")
    return [POSCTRL_ADD]
