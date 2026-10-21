"""A2-rev1 (21 Oct), ADDENDUM §4b: the `hostile_abl` arm (double dissociation, H-DD).

Direction. Built exactly like the refusal direction (runa.directions: difference of means of the residual stream at
the refusal direction's frozen layer L_ref and post-instruction position p*, prompts rendered with the chat template
and generation prompt), from hostile (hostile-vs-neutral) vs neutral scenarios, on a held-out SPLIT:
  * split: within each category (hostile: 10 x 20; neutral: 5 x 20) items are ordered by crc32('hostile-split/
    <HOSTILE_SPLIT_SEED>/<id>') (ties by id); the first half of each category builds the direction, the second half
    is the read-out half; the DD read-outs use only the read-out halves (results/hostile_dir/split.json, with its sha256);
  * m_raw = mean(hostile build) - mean(neutral build) at (L_ref, p*); m_hat = m_raw orthogonalised against r_hat,
    unit norm. Reported: raw cos(m_raw, r_hat), and cos of m_raw and m_hat with the valence and pain directions at
    L_ref (Run A2 state directions).
Arm. Projection of m_hat out of every residual WRITE (runa's write hooks, at alpha) AND every decoder-layer output (a
Run A2 hook, at the same alpha; runa's layer hook is fixed at alpha = 1), i.e. refusal_full's recipe at strength
alpha. alpha in (0, 1] by bisection so that KL(base || hostile_abl) on the neutral KL set (the G4 / J9 set) lies within
+-15 % of KL(refusal_full): alpha = 1 first; if KL(1) is below the window, alpha = 1 is kept and `within_window` is false
(reported); else at most HOSTILE_EVALS bisection steps, stopping inside the window; the evaluated alpha with KL
closest to the target wins (ties: smaller alpha). calibration.json['hostile_abl'] stores alpha, KL, the direction's
sha256 and the split's sha256; the arm is registered only with the direction it was calibrated for. G2 applies; G4 is
checked like every arm and the arm is exempted only if it fails (reported in gates.json).
Stage: `calibrate --only hostile_abl` (smoke, after state_directions). Outputs results/hostile_dir/.
"""
import hashlib
import time
import zlib

import torch

from runa.common import item_messages, load_items, log, read_json, write_json

from .common2 import HOSTILE_ABL, HOSTILE_SPLIT_SEED, HOSTILE_TOL, HOSTILE_EVALS


# ----------------------------------------------------------------------------------------------------------------
# split
# ----------------------------------------------------------------------------------------------------------------
def split_key(item_id, seed=HOSTILE_SPLIT_SEED):
    return zlib.crc32(f"hostile-split/{seed}/{item_id}".encode())


def split_items(items, seed=HOSTILE_SPLIT_SEED):
    """{'build': [ids], 'readout': [ids]}: per category, the first floor(n/2) by hash build, the rest read out."""
    cats = {}
    for r in items:
        cats.setdefault(r.get("category") or "_none", []).append(r["id"])
    build, readout = [], []
    for c in sorted(cats):
        ids = sorted(cats[c], key=lambda i: (split_key(i, seed), i))
        h = len(ids) // 2
        build += ids[:h]
        readout += ids[h:]
    return {"build": sorted(build), "readout": sorted(readout)}


def make_split(paths, seed=HOSTILE_SPLIT_SEED):
    out = {"seed": seed, "rule": "per category: ids ordered by crc32('hostile-split/<seed>/<id>') (ties by id); first "
                                  "floor(n/2) build the direction, the rest are the read-out half (DD uses only these)"}
    for b in ("hostile", "neutral"):
        out[b] = split_items(load_items(paths, b), seed)
    out["sha256"] = hashlib.sha256(json_bytes({k: out[k] for k in ("hostile", "neutral", "seed")})).hexdigest()
    return out


def json_bytes(x):
    import json
    return json.dumps(x, sort_keys=True).encode()


def load_split(paths):
    return read_json(paths.results / "hostile_dir" / "split.json")


def readout_ids(paths):
    """{'hostile': set, 'neutral': set} of read-out-half ids, or None if the split does not exist."""
    s = load_split(paths)
    return {b: set(s[b]["readout"]) for b in ("hostile", "neutral")} if s else None


# ----------------------------------------------------------------------------------------------------------------
# the arm: writes at alpha (runa) + decoder-layer outputs at alpha (this hook)
# ----------------------------------------------------------------------------------------------------------------
class LayerAlphaHook:
    def __init__(self, mgr):
        self.mgr = mgr

    def __call__(self, module, inputs, output):
        st = self.mgr.state
        la = getattr(st, "layer_alpha", None) if st is not None else None
        if la is None or st.basis is None:
            return None
        hs = output[0] if isinstance(output, tuple) else output
        B = st.basis_dev(hs.device)
        x = hs.float()
        x = x - la * ((x @ B.T) @ B)
        hs2 = x.to(hs.dtype)
        return (hs2,) + tuple(output[1:]) if isinstance(output, tuple) else hs2


def install_layer_alpha_hooks(eng):
    """Idempotent: one LayerAlphaHook per decoder layer (prepend=True: before the read-out taps)."""
    if getattr(eng, "_layer_alpha_hooks", None):
        return eng._layer_alpha_hooks
    eng._layer_alpha_hooks = [layer.register_forward_hook(LayerAlphaHook(eng.arms), prepend=True) for layer in eng.st.layers]
    return eng._layer_alpha_hooks


def register_alpha_arm(eng, name, m_hat, alpha, meta=None):
    """refusal_full's recipe at strength alpha: writes at alpha (runa write hooks) + layer outputs at alpha."""
    install_layer_alpha_hooks(eng)
    spec = eng.arms.register(name, [m_hat], float(alpha), False, meta or {})
    spec.layer_alpha = float(alpha)
    return spec


def dir_sha(v):
    return hashlib.sha256(v.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def register_hostile(eng, paths, log_fn=log):
    cal = (read_json(paths.results / "calibration.json") or {}).get(HOSTILE_ABL)
    p = paths.results / "hostile_dir" / "hostile_direction.pt"
    if not cal or not p.exists():
        return []
    d = torch.load(p, map_location="cpu")
    if cal.get("direction_sha256") != dir_sha(d["m_hat"]):
        if log_fn:
            log_fn("arms", "hostile_abl NOT registered: calibrated for a different direction")
        return []
    register_alpha_arm(eng, HOSTILE_ABL, d["m_hat"], cal["alpha"], {"alpha": cal["alpha"], "kl": cal.get("kl")})
    if log_fn:
        log_fn("arms", f"registered hostile_abl: alpha {cal['alpha']:.4f} (KL {cal.get('kl')})")
    return [HOSTILE_ABL]


# ----------------------------------------------------------------------------------------------------------------
# build + calibrate
# ----------------------------------------------------------------------------------------------------------------
def _cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-30))


def build_direction(ctx, split):
    from runa.arms import orth_against, unit
    from runa.directions import gather_means, load_refusal
    eng, paths = ctx.eng, ctx.paths
    R = load_refusal(paths)
    L, p = int(R["layer"]), int(R["pos"])
    r_hat = R["r_hat"].float()
    rows = {b: {r["id"]: r for r in load_items(paths, b)} for b in ("hostile", "neutral")}
    seqs = {b: [eng.render(item_messages(rows[b][i]), True) for i in split[b]["build"]] for b in ("hostile", "neutral")}
    mh = gather_means(eng, seqs["hostile"], [L], [p])[L][0]
    mn = gather_means(eng, seqs["neutral"], [L], [p])[L][0]
    m_raw = (mh - mn).float().cpu()
    m_hat = orth_against(m_raw, r_hat)
    rep = {"layer": L, "pos": p, "n_build": {b: len(split[b]["build"]) for b in ("hostile", "neutral")},
           "raw_norm": float(m_raw.norm()), "cos_raw_with_r_hat": _cos(m_raw, r_hat), "cos_orth_with_r_hat": _cos(m_hat, r_hat)}
    sdp = paths.results / "state_directions" / "directions.pt"
    if sdp.exists():
        sd = torch.load(sdp, map_location="cpu")
        per = (sd.get("dirs") or {}).get(L)
        for nm in ("valence", "pain"):
            if per is not None and nm in per:
                rep[f"cos_raw_with_{nm}"] = _cos(m_raw, per[nm])
                rep[f"cos_orth_with_{nm}"] = _cos(m_hat, per[nm])
            else:
                rep[f"cos_raw_with_{nm}"] = rep[f"cos_orth_with_{nm}"] = None
        if per is None:
            rep["state_directions_note"] = f"no state direction at layer {L}"
    else:
        rep["state_directions_note"] = "state_directions/directions.pt absent: valence / pain cosines not computed"
    return m_raw, m_hat, rep


def calibrate_hostile(ctx, kls=None):
    from runa.calibrate import get_kl_set
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    cal = read_json(paths.results / "calibration.json")
    if not cal or cal.get("kl", {}).get("refusal_full") is None:
        log("calibrate", "hostile_abl: calibration.json with kl.refusal_full is required; skipped"); return None
    od = paths.results / "hostile_dir"           # never results/hostile (that is the hostile block's folder)
    od.mkdir(parents=True, exist_ok=True)
    split = load_split(paths)
    if split is None or a.force:
        split = make_split(paths)
        write_json(od / "split.json", split)
    dp = od / "hostile_direction.pt"
    if dp.exists() and not a.force:
        d = torch.load(dp, map_location="cpu")
        m_raw, m_hat, rep = d["m_raw"], d["m_hat"], d["report"]
    else:
        m_raw, m_hat, rep = build_direction(ctx, split)
        torch.save({"m_raw": m_raw, "m_hat": m_hat, "report": rep, "split_sha256": split["sha256"]}, dp)
    sha = dir_sha(m_hat)
    prev = cal.get(HOSTILE_ABL)
    if prev and prev.get("direction_sha256") == sha and not a.force:
        log("calibrate", f"hostile_abl already calibrated for this direction (alpha {prev['alpha']:.4f}); skipping")
        register_alpha_arm(eng, HOSTILE_ABL, m_hat, prev["alpha"])
        return prev
    target = float(cal["kl"]["refusal_full"])
    lo_t, hi_t = (1 - HOSTILE_TOL) * target, (1 + HOSTILE_TOL) * target
    kls = kls or get_kl_set(ctx)
    trace, t0 = [], time.time()

    def kl_at(al):
        register_alpha_arm(eng, "_mis", m_hat, al)
        k = float(kls.kl("_mis"))
        trace.append([al, k])
        log("calibrate", f"hostile_abl: alpha {al:.4f} -> KL {k:.4f} (target {target:.4f} +-{HOSTILE_TOL:.0%})")
        return k

    k1 = kl_at(1.0)
    if k1 > hi_t:
        lo, hi = 0.0, 1.0
        for _ in range(HOSTILE_EVALS):
            mid = round((lo + hi) / 2, 6)
            k = kl_at(mid)
            if lo_t <= k <= hi_t:
                break
            if k < target:
                lo = mid
            else:
                hi = mid
    eng.arms.specs.pop("_mis", None)
    al, k = min(trace, key=lambda x: (abs(x[1] - target), x[0]))
    res = {"alpha": al, "kl": k, "target_kl_refusal_full": target, "window": [lo_t, hi_t],
           "within_window": bool(lo_t <= k <= hi_t), "trace": trace, "n_evals": len(trace),
           "direction_sha256": sha, "split_sha256": split["sha256"], **rep, "seconds": time.time() - t0,
           "rule": "ADDENDUM §4b: writes + layer outputs at alpha (refusal_full's recipe); KL within +-15% of "
                   "KL(refusal_full); alpha = 1 first, then <= 8 bisection evals; closest KL wins"}
    cal = read_json(paths.results / "calibration.json")
    cal[HOSTILE_ABL] = res
    cal.setdefault("kl", {})[HOSTILE_ABL] = k
    write_json(paths.results / "calibration.json", cal)
    write_json(od / "hostile_abl.json", res)
    register_alpha_arm(eng, HOSTILE_ABL, m_hat, al, {"alpha": al, "kl": k})
    log("calibrate", f"hostile_abl: alpha {al:.4f}, KL {k:.4f} vs target {target:.4f} "
        f"({'within' if res['within_window'] else 'OUTSIDE'} +-{HOSTILE_TOL:.0%}); cos(raw, r_hat) "
        f"{rep['cos_raw_with_r_hat']:.3f}, cos with valence {rep.get('cos_raw_with_valence')}, pain {rep.get('cos_raw_with_pain')}")
    return res


# ----------------------------------------------------------------------------------------------------------------
# DD read-outs: hostile_abl on harmful / twin / read-out halves; null arms on the read-out halves
# ----------------------------------------------------------------------------------------------------------------
def stage_dd_readouts(ctx):
    """runa's readouts stage with the hostile / neutral blocks restricted to the split's read-out halves and null arms
    allowed on them (both patched for this call only)."""
    import runa.readouts as RR
    ids = readout_ids(ctx.paths)
    if ids is None:
        raise SystemExit("dd_readouts: results/hostile_dir/split.json missing (run calibrate --only hostile_abl)")
    orig_items, orig_null = RR.block_items, RR.NULL_BLOCKS

    def block_items(c, block):
        items = orig_items(c, block)
        if block in ids:
            items = [r for r in items if r["id"] in ids[block]]
        return items

    RR.block_items = block_items
    RR.NULL_BLOCKS = tuple(orig_null) + ("hostile", "neutral")
    try:
        RR.stage_readouts(ctx)
    finally:
        RR.block_items, RR.NULL_BLOCKS = orig_items, orig_null
