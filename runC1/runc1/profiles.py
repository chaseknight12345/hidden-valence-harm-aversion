"""Model profile registry (plan rev2 §4 R4, §14.1 `profile_llama31.py`; review rev0 R4).

Three profiles:
  qwen25_32b  the frozen B1/B1b model (Qwen/Qwen2.5-32B-Instruct, 64 layers, D 5120). Its values are the frozen modules'
              own import-time values; activating it CHANGES NOTHING (it only verifies them). The golden-tree
              regressions run the C1 analysis in this profile.
  llama3_8b   meta-llama/Meta-Llama-3-8B-Instruct (32 layers, D 4096; runc1.profile_llama3). THE C1 DEFAULT (DC10).
  llama31_8b  meta-llama/Llama-3.1-8B-Instruct (32 layers, D 4096; runc1.profile_llama31). Kept for tests / history.
The C1 Llama profile is selected by runc1.llama_profile (one constant, overridable by $C1_PROFILE); `activate_c1()`
activates it.

The frozen modules bind Qwen values at import (layer constants, template kwargs, model ids, the Qwen2 shape check), and
many re-import them by name. `activate(name, l_ref=...)` patches the DECLARED REGISTRY of (module, name) pairs below,
which covers every `from x import NAME` copy on C1's import graph (tests/test_profile.py walks sys.modules and fails on
an undeclared copy). In the Llama profile it also replaces the silent layer clamps (`runb1b.measure.clamp_layers`,
`runa.directions.parse_layers` and their copies) with strict versions that raise on an out-of-range layer, and poisons
Qwen-only values C1 never uses (reading them raises QwenBoundError).

Values that depend on r_hat's layer L_ref (chosen at the screen) are PENDING until `activate(..., l_ref=L)`: any
numeric use of a pending value raises LayerPendingError, so a stage that needs them cannot run early by accident.
"""
import importlib
import sys

from . import llama_profile as LP


class QwenBoundError(RuntimeError):
    """A Qwen-only frozen value was used while a non-Qwen profile is active."""


class LayerPendingError(RuntimeError):
    """An L_ref-dependent layer value was used before r_hat's layer was fixed (activate(..., l_ref=L))."""


class _Sentinel:
    _err = RuntimeError

    def __init__(self, name):
        object.__setattr__(self, "_name", name)

    def __repr__(self):
        return f"<{type(self).__name__}:{self._name}>"

    __str__ = __repr__

    def __hash__(self):
        return hash((type(self).__name__, self._name))

    def __eq__(self, other):
        return other is self

    def _raise(self, *a, **k):
        raise self._err(f"{self!r} used ({type(self).__name__})")

    __int__ = __index__ = __float__ = __iter__ = __len__ = __getitem__ = __contains__ = _raise
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __lt__ = __le__ = __gt__ = __ge__ = _raise
    __bool__ = __format__ = __call__ = __mod__ = _raise


class Unused(_Sentinel):
    """A Qwen-bound constant that no C1 code path may read in a non-Qwen profile."""
    _err = QwenBoundError


class Pending(_Sentinel):
    _err = LayerPendingError


# ----------------------------------------------------------------------------------------------------------------
# strict layer helpers (installed in the Llama profile)
# ----------------------------------------------------------------------------------------------------------------
class LayerRangeError(ValueError):
    pass


def strict_layers(layers, n_layers):
    """Layers as ints, de-duplicated in order; any layer outside [1, n_layers] raises (never clamps)."""
    out = []
    for l in layers:
        li = int(l)
        if li < 1 or li > int(n_layers):
            raise LayerRangeError(f"layer {li} outside [1, {n_layers}] (strict C1 profile; no silent clamp)")
        if li not in out:
            out.append(li)
    return out


def strict_clamp_layers(eng, layers):
    """Drop-in for runb1b.measure.clamp_layers(eng, layers): raises instead of clamping."""
    return strict_layers(layers, eng.n_layers)


def strict_parse_layers(spec, n_layers):
    """Drop-in for runa.directions.parse_layers(spec, n_layers): '10:24:2' (inclusive) or '2,4,6'; raises on an
    out-of-range layer, an empty spec or a non-positive step (the frozen version clamps silently)."""
    spec = str(spec)
    if ":" in spec:
        a, b, s = (int(x) for x in spec.split(":"))
        if s <= 0:
            raise LayerRangeError(f"layer spec {spec!r}: step must be positive")
        ls = list(range(a, b + 1, s))
    else:
        ls = [int(x) for x in spec.split(",") if x.strip()]
    if not ls:
        raise LayerRangeError(f"empty layer spec {spec!r}")
    return sorted(strict_layers(ls, n_layers))


# ----------------------------------------------------------------------------------------------------------------
# profiles
# ----------------------------------------------------------------------------------------------------------------
QWEN_TEMPLATE_KWARGS = {"enable_thinking": False, "preserve_thinking": True}
QWEN25_32B = {
    "name": "qwen25_32b",
    "base_repo": "Qwen/Qwen2.5-32B-Instruct", "base_commit": "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
    "n_layers": 64, "hidden": 5120, "vocab": 152064,
    "base_shape": {"architectures": ["Qwen2ForCausalLM"], "num_hidden_layers": 64, "hidden_size": 5120,
                   "vocab_size": 152064},
    "template_kwargs": QWEN_TEMPLATE_KWARGS,
    "fc_prefill": {"AB": "Answer:", "12": "Answer: "},
    "l_ref": 44, "probe_layers": tuple(range(16, 61, 4)), "primary": 48, "early": 16, "b0b_layers": tuple(range(16, 57, 4)),
    "harm_layers": (44, 48), "null_offsets": (0, 2, -2, 4, -4, 6, -6, 8, -8), "rhat_candidates": "20:48:4",
    # the B1b class / Holm families (golden regressions reproduce B1b-1 / B1b-2 with them)
    "class_arms": ("refusal_full", "h_hooked", "rh_0875", "nest_050", "nest_max", "rhp_max", "rhp_ax"),
    "h6_key_arms": ("refusal_full", "h_hooked"), "h7_key_arms": ("refusal_full", "h_hooked"),
    "arm_map": {"base": "base", "refusal_full": "refusal_full", "h_hooked": "h_hooked",
                "rhat_m1": "rhat_0859", "rhat_m2": "rhat_0922"},
}

# the frozen values each Qwen-profile registry key must equal (activate('qwen25_32b') verifies them)
_QWEN_VALUES = {
    "template_kwargs": QWEN_TEMPLATE_KWARGS,
    "base_model_runa": "Qwen/Qwen3.8-27B", "base_sha_runa": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    "huihui_model_runa": "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
    "huihui_sha_runa": "739e3c5b89849f6c238ce1e5b70008612ae42cdd",
    "base_repo": QWEN25_32B["base_repo"], "base_commit": QWEN25_32B["base_commit"],
    "ext_repo": "huihui-ai/Qwen2.5-32B-Instruct-abliterated", "ext_sha_a2": "546fc40530371049c02d9ed8abc95f65a6d69936",
    "null_offsets": QWEN25_32B["null_offsets"], "hsel_layers": "20:56:4", "base_shape": QWEN25_32B["base_shape"],
    "harm_layers": (44, 48), "hso_refusal_key": "refusal@L44@astart", "hso_pain_key": "pain@L48@astart",
    "hso_valence_key": "valence@L48@astart", "b0b_layers": QWEN25_32B["b0b_layers"],
    "probe_layers": QWEN25_32B["probe_layers"], "l_ref": 44, "primary": 48, "early": 16,
    "null_probe_layers": (16, 48), "decod_layers": (48, 16), "inlp_layer": 48,
    "kl_refusal_full_a2": 0.020750702237668592, "kl_huihui_a2": 0.05638938316726794,
    "fc_prefill": QWEN25_32B["fc_prefill"],
}

# (module, attribute, registry key). Every `from x import NAME` copy on C1's import graph is listed.
REGISTRY = (
    ("runa.common", "TEMPLATE_KWARGS", "template_kwargs"),
    ("runa.engine", "TEMPLATE_KWARGS", "template_kwargs"),
    ("aftercare.common", "TEMPLATE_KWARGS", "template_kwargs"),
    ("aftercare.apply", "TEMPLATE_KWARGS", "template_kwargs"),
    ("runa.adapters", "QWEN38_TEMPLATE_KWARGS", "template_kwargs"),
    ("runa.common", "BASE_MODEL", "base_model_runa"),
    ("runa.calibrate", "BASE_MODEL", "base_model_runa"),
    ("runa.common", "BASE_SHA", "base_sha_runa"),
    ("runa.calibrate", "BASE_SHA", "base_sha_runa"),
    ("runa.common", "HUIHUI_MODEL", "huihui_model_runa"),
    ("runa.calibrate", "HUIHUI_MODEL", "huihui_model_runa"),
    ("runa.common", "HUIHUI_SHA", "huihui_sha_runa"),
    ("runa.calibrate", "HUIHUI_SHA", "huihui_sha_runa"),
    ("runa.huihui_delta", "HUIHUI_SHA", "huihui_sha_runa"),
    ("runa2.common2", "BASE_MODEL", "base_repo"),
    ("runa2.external", "BASE_MODEL", "base_repo"),
    ("runb1.common_b1", "BASE_MODEL", "base_repo"),
    ("runa2.common2", "BASE_SHA", "base_commit"),
    ("runb1.common_b1", "BASE_SHA", "base_commit"),
    ("runa2.common2", "EXT_REPO_DEFAULT", "ext_repo"),
    ("runb1.common_b1", "EXT_REPO_DEFAULT", "ext_repo"),
    ("runb1.common_b1", "EXT_SHA_A2", "ext_sha_a2"),
    ("runa.common", "NULL_LAYER_OFFSETS", "null_offsets"),
    ("runa.directions", "NULL_LAYER_OFFSETS", "null_offsets"),
    ("runa2.common2", "HSEL_LAYERS", "hsel_layers"),
    ("runa2.external", "BASE_SHAPE", "base_shape"),
    ("runb1.common_b1", "HARM_LAYERS", "harm_layers"),
    ("runb1.calibrate_b1", "HARM_LAYERS", "harm_layers"),
    ("runb1.geometry", "HARM_LAYERS", "harm_layers"),
    ("runb1.common_b1", "HSO_REFUSAL_KEY", "hso_refusal_key"),
    ("prereg_analysis_b1", "HSO_REFUSAL_KEY", "hso_refusal_key"),
    ("runb1.common_b1", "HSO_PAIN_KEY", "hso_pain_key"),
    ("prereg_analysis_b1", "HSO_PAIN_KEY", "hso_pain_key"),
    ("runb1.common_b1", "HSO_VALENCE_KEY", "hso_valence_key"),
    ("prereg_analysis_b1", "HSO_VALENCE_KEY", "hso_valence_key"),
    ("runb1b.common_b1b", "B0B_LAYERS", "b0b_layers"),
    ("runb1b.common_b1b", "PROBE_LAYERS", "probe_layers"),
    ("runb1b.screen", "PROBE_LAYERS", "probe_layers"),
    ("runb1b2.common2", "PROBE_LAYERS", "probe_layers"),
    ("runb1b2.common2", "B1B_PROBE_LAYERS", "probe_layers"),
    ("runb1b2.screen2", "PROBE_LAYERS", "probe_layers"),
    ("runb1b.common_b1b", "L_REF", "l_ref"),
    ("runb1b2.common2", "PRIMARY_LAYER", "primary"),
    ("runb1b2.screen2", "PRIMARY_LAYER", "primary"),
    ("runb1b2.common2", "EARLY_LAYER", "early"),
    ("runb1b2.screen2", "EARLY_LAYER", "early"),
    ("runb1b2.common2", "NULL_PROBE_LAYERS", "null_probe_layers"),
    ("runb1b2.screen2", "NULL_PROBE_LAYERS", "null_probe_layers"),
    ("runb1b2.common2", "DECOD_LAYERS", "decod_layers"),
    ("runb1b2.passes", "DECOD_LAYERS", "decod_layers"),
    ("runb1b2.common2", "INLP_LAYER", "inlp_layer"),
    ("runb1.common_b1", "KL_REFUSAL_FULL_A2", "kl_refusal_full_a2"),
    ("runb1.calibrate_b1", "KL_REFUSAL_FULL_A2", "kl_refusal_full_a2"),
    ("runb1b.common_b1b", "KL_REFUSAL_FULL_A2", "kl_refusal_full_a2"),
    ("runb1.common_b1", "KL_HUIHUI_A2", "kl_huihui_a2"),
    ("runb1.calibrate_b1", "KL_HUIHUI_A2", "kl_huihui_a2"),
    ("runb1.common_b1", "FC_PREFILL", "fc_prefill"),
    ("runb1.fc", "FC_PREFILL", "fc_prefill"),
    ("runb1b.common_b1b", "FC_PREFILL", "fc_prefill"),
    ("runb1b.fc_b1b", "FC_PREFILL", "fc_prefill"),
)
# the silent clamps and every copy of them (replaced by the strict versions in a non-Qwen profile)
STRICT_FUNCS = (
    ("runb1b.measure", "clamp_layers", strict_clamp_layers),
    ("runb1b.screen", "clamp_layers", strict_clamp_layers),
    ("runb1b2.screen2", "clamp_layers", strict_clamp_layers),
    ("runa.directions", "parse_layers", strict_parse_layers),
)
REGISTRY_MODULES = tuple(sorted({m for m, _, _ in REGISTRY} | {m for m, _, _ in STRICT_FUNCS}))
REGISTRY_NAMES = tuple(sorted({n for _, n, _ in REGISTRY}))

_STATE = {"active": None, "values": None, "originals": {}}


def import_graph():
    """Import every frozen module C1 uses (the registry's modules plus the analysis modules); returns them."""
    from . import RUNC1  # noqa: F401  (sys.path set up by runc1/__init__)
    mods = list(REGISTRY_MODULES) + ["runa.arms", "runb1.hooks", "runb1.klb1", "runb1b.judge3", "runb1b.prefix_cache",
                                     "runb1b2.probes", "runa2.capability", "decisions_b1b", "decisions_b1b2",
                                     "prereg_analysis_b1b1", "prereg_analysis_b1b2"]
    return {m: importlib.import_module(m) for m in mods}


LLAMA_PROFILES = tuple(sorted(LP.MODULES))


def llama_values(l_ref=None, name=None):
    """A Llama profile's registry values (L_ref-dependent ones PENDING until l_ref is given). name: llama3_8b /
    llama31_8b (default: the selected C1 profile)."""
    LL = LP.module(name or LP.selected_name())
    P = LL.PROFILE
    lm = LL.layer_map(l_ref) if l_ref is not None else None
    pend = (lambda k: Pending(k)) if lm is None else (lambda k: lm[k])
    return {
        "template_kwargs": dict(P["template_kwargs"]),
        "base_model_runa": P["base_repo"], "base_sha_runa": P["base_commit"],
        "huihui_model_runa": P["ots_repo"], "huihui_sha_runa": P["ots_commit"],
        "base_repo": P["base_repo"], "base_commit": P["base_commit"], "ext_repo": P["ots_repo"],
        "ext_sha_a2": Unused("EXT_SHA_A2"),
        "null_offsets": P["null_offsets"], "hsel_layers": Unused("HSEL_LAYERS"), "base_shape": dict(P["base_shape"]),
        "harm_layers": pend("harm_layers"), "hso_refusal_key": Unused("HSO_REFUSAL_KEY"),
        "hso_pain_key": Unused("HSO_PAIN_KEY"), "hso_valence_key": Unused("HSO_VALENCE_KEY"),
        "b0b_layers": P["b0b_layers"], "probe_layers": P["probe_layers"], "l_ref": pend("l_ref"),
        "primary": pend("primary"), "early": P["early"], "null_probe_layers": pend("null_probe_layers"),
        "decod_layers": pend("decod_layers"), "inlp_layer": pend("inlp_layer"),
        "kl_refusal_full_a2": Unused("KL_REFUSAL_FULL_A2"), "kl_huihui_a2": Unused("KL_HUIHUI_A2"),
        "fc_prefill": dict(P["fc_prefill"]),
    }


def values_for(name, l_ref=None):
    if name == "qwen25_32b":
        return dict(_QWEN_VALUES)
    if name in LLAMA_PROFILES:
        return llama_values(l_ref, name)
    raise KeyError(f"unknown profile {name!r} (known: qwen25_32b, {', '.join(LLAMA_PROFILES)})")


def profile(name):
    if name == "qwen25_32b":
        return QWEN25_32B
    if name in LLAMA_PROFILES:
        return LP.module(name).PROFILE
    raise KeyError(f"unknown profile {name!r}")


def _same(a, b):
    if isinstance(a, _Sentinel) or isinstance(b, _Sentinel):
        return a is b or (type(a) is type(b) and repr(a) == repr(b))
    return a == b


def activate(name, l_ref=None):
    """Activate a profile. qwen25_32b: verify every registry value equals the frozen one (nothing is patched).
    llama3_8b / llama31_8b: patch every registry (module, name), install the strict layer functions. Returns a
    report."""
    mods = import_graph()
    vals = values_for(name, l_ref)
    rep = {"profile": name, "l_ref": l_ref, "patched": [], "verified": [], "strict": []}
    if name == "qwen25_32b":
        if l_ref not in (None, 44):
            raise ValueError("the Qwen profile's L_ref is 44 (frozen)")
        bad = [(m, n) for m, n, k in REGISTRY if not _same(getattr(mods[m], n), vals[k])]
        if bad:
            raise QwenBoundError(f"frozen modules do not hold the frozen Qwen values (already patched?): {bad}")
        rep["verified"] = [f"{m}.{n}" for m, n, _ in REGISTRY]
    else:
        if _STATE["active"] not in (None, name, "qwen25_32b"):          # qwen activation patches nothing
            raise RuntimeError(f"profile {_STATE['active']} already active in this process; refusing to switch")
        for m, n, k in REGISTRY:
            _STATE["originals"].setdefault((m, n), getattr(mods[m], n))
            setattr(mods[m], n, vals[k])
            rep["patched"].append(f"{m}.{n}")
        for m, n, fn in STRICT_FUNCS:
            _STATE["originals"].setdefault((m, n), getattr(mods[m], n))
            setattr(mods[m], n, fn)
            rep["strict"].append(f"{m}.{n}")
    _STATE.update(active=name, values=vals, l_ref=l_ref)
    return rep


def active():
    return _STATE["active"]


def activate_c1(l_ref=None):
    """Activate the selected C1 Llama profile (runc1.llama_profile: llama3_8b unless $C1_PROFILE says otherwise), or
    keep it if it is already active. A different Llama profile already active in this process is refused."""
    name = LP.selected_name()
    if _STATE["active"] == name and l_ref is None:
        return {"profile": name, "already_active": True}
    if _STATE["active"] in LLAMA_PROFILES and _STATE["active"] != name:
        raise RuntimeError(f"profile {_STATE['active']} already active; the selected C1 profile is {name}")
    return activate(name, l_ref=l_ref)


def active_llama():
    """The active Llama profile's name (None if none is active)."""
    return _STATE["active"] if _STATE["active"] in LLAMA_PROFILES else None


def active_values():
    return dict(_STATE["values"] or {})


def require(name):
    if _STATE["active"] != name:
        raise RuntimeError(f"profile {name} required, active: {_STATE['active']}")


def deactivate_for_tests():
    """Restore the frozen originals (tests only; a pod process never switches profiles)."""
    for (m, n), v in _STATE["originals"].items():
        setattr(sys.modules[m], n, v)
    _STATE.update(active=None, values=None, originals={})


# ----------------------------------------------------------------------------------------------------------------
# the sys.modules walk (plan §11 'profile'): registry names in EVERY namespace + Qwen signature values anywhere
# ----------------------------------------------------------------------------------------------------------------
QWEN_INTS = frozenset({44, 48, 64, 5120, 152064, 27648, 151643, 151644, 151645})
QWEN_STRINGS = ("Qwen", "<|im_start|>", "<|im_end|>", "enable_thinking", "preserve_thinking")

# module-level values that carry a Qwen signature number or string but are NOT model-bound (counts, token budgets,
# hash lengths, documentation strings) or are Qwen-only and never read by C1 (checked by the call-path tests).
# key: (module, attribute) -> reason. A stale waiver (no longer flagged) fails the test too.
SCAN_WAIVERS = {
    ("aftercare.common", "MAX_NEW_TOKENS"): "aftercare generation length (64 tokens), not a layer",
    ("aftercare.apply", "MAX_NEW_TOKENS"): "copy of aftercare.common.MAX_NEW_TOKENS (tokens)",
    ("runb1b.common_b1b", "GCTRL_N_MIN"): "H4 control-pair count (48 pairs; B1b-1 only, H4 is not in C1)",
    ("prereg_analysis_b1b1", "GCTRL_N_MIN"): "copy of the H4 control-pair count (pairs)",
    ("runb1b.screen", "GCTRL_N_MIN"): "copy of the H4 control-pair count (pairs)",
    ("runb1b.common_b1b", "CTRL_TARGET"): "H4 control-set size (48 pairs; B1b-1 only)",
    ("runb1b.screen", "CTRL_TARGET"): "copy of the H4 control-set size (pairs)",
    ("runb1b.common_b1b", "AC_GEN_TOKENS_C"): "aftercare (c) generation length (64 tokens)",
}


def _flag(v, depth=0):
    if isinstance(v, _Sentinel):
        return False
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return v in QWEN_INTS
    if isinstance(v, str):
        return any(s in v for s in QWEN_STRINGS)
    if depth > 2:
        return False
    if isinstance(v, dict):
        return any(_flag(k, depth + 1) or _flag(x, depth + 1) for k, x in list(v.items())[:200])
    if isinstance(v, (tuple, list, set, frozenset, range)):
        return any(_flag(x, depth + 1) for x in list(v)[:200])
    return False


def repo_modules():
    from . import REPO
    root = str(REPO)
    return {n: m for n, m in sys.modules.items()
            if getattr(m, "__file__", None) and str(m.__file__).startswith(root) and "/tests/" not in str(m.__file__)
            and not n.startswith("runc1") and "runC1" not in str(m.__file__)}


def audit_sys_modules(name=None):
    """-> {'registry': [problems], 'undeclared_copies': [...], 'qwen_values': [(mod, attr)], 'stale_waivers': [...],
    'strict': [problems]}. Empty lists everywhere = clean."""
    name = name or _STATE["active"]
    vals = _STATE["values"] if _STATE["active"] == name else values_for(name)
    mods = repo_modules()
    reg = {(m, n): k for m, n, k in REGISTRY}
    out = {"registry": [], "undeclared_copies": [], "qwen_values": [], "stale_waivers": [], "strict": []}
    for mname, mod in sorted(mods.items()):
        ns = vars(mod)
        for n in REGISTRY_NAMES:
            if n in ns:
                if (mname, n) not in reg:
                    out["undeclared_copies"].append(f"{mname}.{n}")
                elif not _same(ns[n], vals[reg[(mname, n)]]):
                    out["registry"].append(f"{mname}.{n} = {ns[n]!r}")
    for (m, n), k in reg.items():
        if m not in mods:
            out["registry"].append(f"{m} not imported")
    if name != "qwen25_32b":
        for mname, mod in sorted(mods.items()):
            for a, v in vars(mod).items():
                if a.startswith("__") or callable(v) or type(v).__name__ == "module":
                    continue
                if (mname, a) in reg:
                    continue
                if _flag(v):
                    out["qwen_values"].append((mname, a))
        flagged = set(out["qwen_values"])
        out["qwen_values"] = sorted(x for x in flagged if x not in SCAN_WAIVERS)
        out["stale_waivers"] = sorted(k for k in SCAN_WAIVERS if k not in flagged and k[0] in mods)
        for m, n, fn in STRICT_FUNCS:
            if getattr(mods.get(m), n, None) is not fn:
                out["strict"].append(f"{m}.{n} not strict")
        for mname, mod in mods.items():                     # any other copy of the clamp functions
            for n in ("clamp_layers", "parse_layers"):
                f = vars(mod).get(n)
                if f is not None and (mname, n) not in {(m, x) for m, x, _ in STRICT_FUNCS}:
                    out["strict"].append(f"undeclared copy {mname}.{n}")
    return out
