"""DC16 (Option A, confirmed by Chase 2026-11-05): h_hooked as the EXACT comparator-delta action.

At each B0 member writer t (the `model.layers.i.self_attn.o_proj` / `model.layers.i.mlp.down_proj` LINEAR modules of
the census members), a forward hook takes the linear module's TRUE input x and returns

        y = linear(x, W'_t, bias_t)          W'_t = W_t + Delta_t = the pinned comparator matrix,

computed directly with W'_t (never W_t x + Delta_t x, which rounds differently), in the inference dtype of the
engine (= the OTS engine's dtype). No SVD truncation, no fitted alpha, no rank-1 surrogate, no decoder-layer
re-projection; every other tensor and operation stays at base. The module's own parameters are never mutated: W'_t is
held as a NON-PERSISTENT buffer on the linear module (so it moves with the model between GPU and CPU under
pod.memory.Residency and never enters a state_dict), and the hook acts only while the h_hooked arm is active
(ArmManager.use; reset on exit).

W'_t is read through pod.ots's streaming safetensors loader (shard_files / get_tensor), from shards whose sha256 equals
the pinned OTS shard sha256 (real mode; provenance.verify_local_shards' rule), and cast once to the inference dtype as
pod.ots.load_ots does. The identity record holds, per member, the sha256 of the cast tensor's bytes, its shape and
dtype; the INTERVENTION SHA hashes the hook kind, the dtype and those records. Every h_hooked-dependent cache in a
results tree is stamped with it (pod.migrate) so no result made with another intervention can be reused.

The B0 census and mode (G-lowrank) stay descriptive; r_h is no longer the intervention.
"""
import hashlib
import json

import torch

HOOK_KIND = "comparator_delta_exact"
LEGACY_HOOK_KIND = "rank1_r_h_writers"          # DC11: r_h at alpha 1 at the member writes (superseded by DC16)
BUFFER = "_c1_comparator_weight"


class ComparatorStop(SystemExit):
    pass


# Audit N3: the C1-P census members of FailSpy v3 vs the official Llama 3 8B Instruct weights (DECISIONS DC13; the
# ADDENDUM's B0 rows: 54 changed = o_proj + down_proj of layers 3..29). In real mode the comparator arm is built only
# from exactly this member set (its sha256 is recorded in the ADDENDUM).
CENSUS_MEMBERS = {"llama3_8b": sorted(f"model.layers.{i}.{w}" for i in range(3, 30)
                                      for w in ("self_attn.o_proj.weight", "mlp.down_proj.weight"))}


def members_sha(members):
    return hashlib.sha256("\n".join(sorted(members)).encode()).hexdigest()


CENSUS_MEMBERS_SHA256 = {k: members_sha(v) for k, v in CENSUS_MEMBERS.items()}


def require_census_members(members, profile):
    """Real mode: the B0 members must be the ADDENDUM census set of the profile (54 for llama3_8b), else STOP."""
    want = CENSUS_MEMBERS.get(profile)
    if want is None:
        raise ComparatorStop(f"no pinned census member set for profile {profile}")
    if len(members) != len(want) or members_sha(members) != CENSUS_MEMBERS_SHA256[profile]:
        raise ComparatorStop(f"B0 members ({len(members)}, sha {members_sha(members)[:12]}) are not the ADDENDUM census "
                             f"set ({len(want)}, sha {CENSUS_MEMBERS_SHA256[profile][:12]}): STOP")
    return True


def linear_module_name(param_name):
    """HF parameter name -> the LINEAR module's name in the CausalLM (model.layers.i.self_attn.o_proj)."""
    if not param_name.endswith((".self_attn.o_proj.weight", ".mlp.down_proj.weight")):
        raise ComparatorStop(f"{param_name}: DC16 hooks o_proj / down_proj writers only")
    return param_name[: -len(".weight")]


def tensor_sha(t):
    """sha256 of a tensor's raw bytes in its own dtype (bf16 viewed as int16)."""
    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def intervention_sha(hook_kind, dtype, records):
    h = hashlib.sha256()
    h.update(json.dumps({"hook_kind": hook_kind, "dtype": str(dtype)}, sort_keys=True).encode())
    for n in sorted(records):
        r = records[n]
        h.update(json.dumps([n, r["sha256"], list(r["shape"]), r["dtype"]]).encode())
    return h.hexdigest()


def writer_bytes(members, D, F, itemsize=2):
    """Bytes of the retained comparator matrices: o_proj D x D, down_proj D x F, at `itemsize` bytes."""
    n = 0
    for m in members:
        n += D * D if m.endswith("o_proj.weight") else D * F
    return n * itemsize


def load_comparator_writers(ots_dir, members, dtype, pins=None, verify=True):
    """-> (weights {param: tensor in `dtype` on the CPU}, identity record). verify: every shard holding a member
    must hash to the pinned OTS shard sha256 (pins['ots_shard_sha256']); a missing pin or a mismatch is a STOP."""
    from .ots import shard_files, get_tensor
    from pathlib import Path
    files = shard_files(ots_dir)
    miss = [m for m in members if m not in files]
    if miss:
        raise ComparatorStop(f"comparator checkpoint lacks member tensors {miss[:4]}")
    shards = sorted({Path(files[m]).name for m in members})
    shard_sha = {}
    if verify:
        from ..provenance import sha256_stream
        want = (pins or {}).get("ots_shard_sha256") or {}
        for s in shards:
            if s not in want:
                raise ComparatorStop(f"comparator shard {s} is not pinned (ots_shard_sha256)")
            got = sha256_stream(Path(ots_dir) / s)
            if got != want[s]:
                raise ComparatorStop(f"comparator shard {s}: sha256 {got[:12]} != pinned {want[s][:12]}; STOP")
            shard_sha[s] = got
    dt = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    weights, recs = {}, {}
    for m in sorted(members):
        w = get_tensor(files, m).to(dt).contiguous()
        weights[m] = w
        recs[m] = {"sha256": tensor_sha(w), "shape": list(w.shape), "dtype": str(w.dtype),
                   "shard": Path(files[m]).name}
    ident = {"hook_kind": HOOK_KIND, "dtype": str(dt), "n_members": len(members), "members": sorted(members),
             "tensors": recs, "shards_verified": shard_sha, "verified": bool(verify),
             "intervention_sha256": intervention_sha(HOOK_KIND, dt, recs)}
    return weights, ident


class ComparatorWriterHook:
    """Forward hook on one member linear module: under the arm that owns it, linear(true input, W'_t, bias)."""

    def __init__(self, mgr, arm, module_name):
        self.mgr, self.arm, self.module = mgr, arm, module_name

    def __call__(self, module, inputs, output):
        st = self.mgr.state
        if st is None or st.name != self.arm or getattr(st, "comparator", None) is None:
            return None
        W = getattr(module, BUFFER)
        st.comparator["calls"][self.module] = st.comparator["calls"].get(self.module, 0) + 1
        return torch.nn.functional.linear(inputs[0], W, module.bias)


def remove_comparator_arm(eng, name="h_hooked"):
    for h in (getattr(eng, "_c1_comparator_hooks", None) or {}).pop(name, []):
        h.remove()
    spec = eng.arms.specs.get(name)
    if spec is not None and getattr(spec, "comparator", None) is not None:
        for mn in spec.comparator["modules"]:
            mod = eng.model.get_submodule(mn)
            if hasattr(mod, BUFFER):
                delattr(mod, BUFFER)
        eng.arms.specs.pop(name, None)


def register_comparator_arm(eng, name, weights, ident, meta=None):
    """Register arm `name` on the base engine: W'_t as a non-persistent buffer on each member linear module and one
    ComparatorWriterHook per member (prepend=True). Idempotent for the same intervention sha; another sha replaces the
    previous registration. Fails closed on a module that is not a Linear, a shape or dtype mismatch, or a member whose
    comparator matrix equals base (not a changed writer)."""
    old = eng.arms.specs.get(name)
    sha = ident["intervention_sha256"]
    if old is not None and getattr(old, "comparator", None) is not None and old.comparator["sha"] == sha:
        return old
    remove_comparator_arm(eng, name)
    hooks, mods, done = [], [], False
    try:                                         # audit N2: a failure part-way leaves no hook and no buffer behind
        for p, W in sorted(weights.items()):
            mn = linear_module_name(p)
            mod = eng.model.get_submodule(mn)
            if not isinstance(mod, torch.nn.Linear):
                raise ComparatorStop(f"{mn} is not a Linear module")
            if tuple(mod.weight.shape) != tuple(W.shape):
                raise ComparatorStop(f"{mn}: comparator shape {tuple(W.shape)} != base {tuple(mod.weight.shape)}")
            if mod.weight.dtype != W.dtype:
                raise ComparatorStop(f"{mn}: comparator dtype {W.dtype} != the inference dtype {mod.weight.dtype}")
            if torch.equal(mod.weight.detach().cpu(), W):
                raise ComparatorStop(f"{mn}: the comparator matrix equals base (not a changed member)")
            mod.register_buffer(BUFFER, W.to(mod.weight.device), persistent=False)
            mods.append(mn)
            hooks.append(mod.register_forward_hook(ComparatorWriterHook(eng.arms, name, mn), prepend=True))
        done = True
    finally:
        if not done:
            for h in hooks:
                h.remove()
            for mn in mods:
                m = eng.model.get_submodule(mn)
                if hasattr(m, BUFFER):
                    delattr(m, BUFFER)
    eng.__dict__.setdefault("_c1_comparator_hooks", {})[name] = hooks
    spec = eng.arms.register(name, None, 1.0, False, dict(meta or {}))
    spec.comparator = {"sha": sha, "modules": mods, "calls": {}}
    spec.meta = dict(spec.meta, hook_kind=HOOK_KIND, intervention_sha256=sha, n_hooked_writers=len(mods),
                     dtype=ident["dtype"])
    return spec
