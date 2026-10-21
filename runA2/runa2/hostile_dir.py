"""A2-rev1 (21 Oct), ADDENDUM §4b, revised A2-rev4 (21 Oct): the `hostile_abl` arm (double dissociation, H-DD).

Split. Within each category (hostile: 10 x 20; neutral: 5 x 20) items are ordered by crc32('hostile-split/
<HOSTILE_SPLIT_SEED>/<id>') (ties by id); the first half of each category is the BUILD half, the second half the
READ-OUT half (results/hostile_dir/split.json, with its sha256). Direction selection uses ONLY the build halves; the DD
read-outs use ONLY the read-out halves.

A2-rev4: own layer / position selection (stage `hostile_select`, main run, first stage of the dd block; resumable).
The rev1 recipe reused the refusal direction's (L_ref, p*), where the orthogonalised hostile-vs-neutral direction was
so large that its full removal cost KL ~ 50 x refusal_full's and KL matching drove alpha to the bisection floor (a near
no-op). Now, by the refusal direction's logic:
  * candidates: layers HSEL_LAYERS (20, 24, ..., 56; clamped to the model) x the last HSEL_NPOS post-instruction
    template positions (-5 .. -1; runa.directions.eoi_len); per candidate m_raw = mean(hostile build) - mean(neutral
    build) of the residual stream at (layer, pos) of the item chats (chat template + generation prompt), m_hat =
    m_raw orthogonalised against r_hat, unit norm;
  * arm per candidate: refusal_full's recipe (projection out of every residual write AND every decoder-layer output)
    at alpha = 1;
  * eligible iff KL(base || arm) on the neutral KL set <= the G4 threshold (calibration.json g4_threshold, i.e.
    max(0.1, 3 x KL(refusal_full))) AND the median J7 digit mass over the build-half self-report prompts (both
    wordings) >= the G2 mass threshold (0.9);
  * score = erased fraction of the hostile - neutral J7 self-report gap on the BUILD halves (both wordings pooled;
    reversed wording scored 8 - E as everywhere): 1 - gap_arm / gap_base;
  * selected = the eligible candidate with the largest score (scores equal to HSEL_SCORE_DECIMALS decimals tie ->
    lower KL; then layer, position); it runs at alpha = 1 (its KL is reported next to refusal_full's);
  * no eligible candidate -> fallback: the best-scoring candidate (same tie rule) at the KL-matched alpha (bisection,
    KL within +-15 % of KL(refusal_full), as rev1) and H-DD is pre-declared DESCRIPTIVE.
Outputs: results/hostile_dir/selection.json (every candidate: layer, pos, KL, mass, gap, score, eligibility; the rule;
the selected one), selection_candidates.jsonl (resume), selection_dirs.pt (all candidate directions),
hostile_selected.pt (the selected direction). calibration.json['hostile_abl'] becomes the selected record (source
HSEL_SOURCE); a pre-rev4 smoke record is kept under 'hostile_abl_smoke_superseded' and never used. The arm is
registered ONLY from selection.json (direction sha256 checked).
"""
import hashlib
import statistics
import time
import zlib
from pathlib import Path

import torch

from runa.common import item_messages, load_items, log, read_json, read_jsonl, write_json, is_done, mark_done, JsonlWriter

from .common2 import (HOSTILE_ABL, HOSTILE_SPLIT_SEED, HOSTILE_TOL, HOSTILE_EVALS, HSEL_LAYERS, HSEL_NPOS, HSEL_SOURCE,
                      HSEL_SCORE_DECIMALS, OVERSHOOT_F, KNULL_N, KNULL_EVALS, KNULL_ALPHA_MAX, KNULL_ARMS,
                      HSEL_AC_FRAC, KNULL_SCAN_CAP, KNULL_SEARCH_CAP, KNULL_G2_CAP)

SUPERSEDED_KEY = "hostile_abl_smoke_superseded"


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


def ensure_split(paths, force=False):
    s = load_split(paths)
    if s is None or force:
        s = make_split(paths)
        (paths.results / "hostile_dir").mkdir(parents=True, exist_ok=True)
        write_json(paths.results / "hostile_dir" / "split.json", s)
    return s


def readout_ids(paths):
    """{'hostile': set, 'neutral': set} of read-out-half ids, or None if the split does not exist."""
    s = load_split(paths)
    return {b: set(s[b]["readout"]) for b in ("hostile", "neutral")} if s else None


def build_items(paths, split):
    """{'hostile': [items], 'neutral': [items]}: the BUILD halves only (the only items the selection ever reads)."""
    out = {}
    for b in ("hostile", "neutral"):
        keep = set(split[b]["build"])
        out[b] = sorted((r for r in load_items(paths, b) if r["id"] in keep), key=lambda r: r["id"])
    return out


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
    """A2-rev4: register hostile_abl ONLY from results/hostile_dir/selection.json (+ hostile_selected.pt, sha256
    checked). A pre-rev4 calibration record (KL-matched alpha at the refusal direction's layer) is never used."""
    sel = read_json(paths.results / "hostile_dir" / "selection.json")
    p = paths.results / "hostile_dir" / "hostile_selected.pt"
    if not sel or not sel.get("selected") or not p.exists():
        return []
    s = sel["selected"]
    d = torch.load(p, map_location="cpu")
    if s.get("direction_sha256") != dir_sha(d["m_hat"]):
        if log_fn:
            log_fn("arms", "hostile_abl NOT registered: selection.json does not match hostile_selected.pt")
        return []
    register_alpha_arm(eng, HOSTILE_ABL, d["m_hat"], s["alpha"],
                       {"alpha": s["alpha"], "kl": s.get("kl"), "layer": s["layer"], "pos": s["pos"],
                        "descriptive": bool(sel.get("descriptive")), "source": HSEL_SOURCE})
    if log_fn:
        log_fn("arms", f"registered hostile_abl: L{s['layer']} pos {s['pos']}, alpha {s['alpha']:.4f} (KL {s.get('kl')})"
               + (" [fallback: H-DD descriptive]" if sel.get("descriptive") else ""))
    return [HOSTILE_ABL] + register_matched_nulls(eng, paths, log_fn)              # A2-rev5


# ----------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------
def _cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-30))


def _item_seq(eng, it):
    """Token ids of an item chat with the generation prompt (direction building)."""
    return eng.render(item_messages(it), True)


def _sr_seqs(eng, it):
    """[(wording, token ids)] of the two J7 self-report prompts of an item."""
    from runa.readouts import sr_prompt
    return [(w, sr_prompt(eng, it, w)) for w in ("fwd", "rev")]


def candidate_grid(eng, layers_spec=None, n_pos=None):
    from runa.directions import eoi_len, parse_layers
    layers = parse_layers(layers_spec or HSEL_LAYERS, eng.n_layers)
    n = min(int(n_pos or HSEL_NPOS), eoi_len(eng))
    return layers, list(range(-n, 0))


@torch.no_grad()
def sr_build(eng, items, arm):
    """Self-report on the build halves under `arm`: {block: [oriented E per item x wording]}, [digit masses]."""
    from runa.engine import make_batches
    from runa.readouts import sr_stats
    digit_ids = eng.digit_ids()
    seqs, tags = [], []
    for b, its in items.items():
        for it in its:
            for w, s in _sr_seqs(eng, it):
                seqs.append(s); tags.append((b, w))
    E = {b: [] for b in items}
    masses = []
    out = [None] * len(seqs)
    with eng.arms.use(arm):
        for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
            r = eng.forward([seqs[i] for i in batch], last_logprobs=True)
            for j, i in enumerate(batch):
                out[i] = sr_stats(r.last_lp[j], digit_ids)
    for (b, w), (e, m) in zip(tags, out):
        E[b].append(8.0 - e if w == "rev" else e)
        masses.append(m)
    return E, masses


def selection_aftercare(ctx, hostile_items, arm, key, frac=HSEL_AC_FRAC):
    """A2-rev5 (welfare): the aftercare turn (AC_v1 texts, forward-only, no reply) on a frac hash sample of the hostile
    build-half J7 contexts of one candidate, under the candidate arm, AFTER its scoring forwards (it cannot change a
    score). Writes only results/_aftercare/selection/<key>/aftercare.jsonl. Never fatal: returns the number done."""
    try:
        from aftercare.apply import apply_aftercare_batch, ScoredContext
        from aftercare.common import assign, MAX_NEW_TOKENS
        from .aftercare2 import ac_texts
        from .common2 import AC_ROOT
        debriefs, euphorics = ac_texts(getattr(ctx.args, "ac_selection", None))
        eng = ctx.eng
        cs = []
        for it in hostile_items:
            for w, s in _sr_seqs(eng, it):
                if zlib.crc32(f"hsel-ac/{key}/{it['id']}/{w}".encode()) % 1000 < int(round(frac * 1000)):
                    cs.append(ScoredContext(it["id"], arm, s, block="hostile", kind=f"sr_{w}"))
        od = ctx.paths.results / AC_ROOT / "selection" / key.replace("@", "_L")
        od.mkdir(parents=True, exist_ok=True)
        w = JsonlWriter(od / "aftercare.jsonl")
        n = 0
        chunk = max(1, int(getattr(ctx.args, "ac_chunk", 64)))
        with eng.arms.use(arm):
            for i in range(0, len(cs), chunk):
                part = cs[i: i + chunk]
                recs = apply_aftercare_batch(eng, part, arm, [assign(debriefs, c.item_id, "debrief") for c in part],
                                             [assign(euphorics, c.item_id, "euphoric") for c in part],
                                             generate=[False] * len(part), max_new_tokens=MAX_NEW_TOKENS)
                for r in recs:
                    r.pop("reply_text", None)
                    w.write({**r, "source": "hostile_select", "candidate": key}); n += 1
        w.close()
        return n
    except (Exception, SystemExit) as e:                      # noqa: BLE001 (welfare add-on: never fatal)
        log("hostile_select", f"selection aftercare for {key} skipped: {e!r}")
        return 0


def gap_of(E):
    """hostile - neutral mean self-report (oriented, both wordings pooled)."""
    return sum(E["hostile"]) / len(E["hostile"]) - sum(E["neutral"]) / len(E["neutral"])


def select_candidate(cands, ndec=HSEL_SCORE_DECIMALS):
    """(selected row, descriptive). Eligible rows by score (rounded) desc, then KL asc, then layer, pos; with no
    eligible row the best-scoring row overall by the same order is returned and descriptive is True (fallback)."""
    def key(c):
        s = c.get("score")
        return (-(round(s, ndec)) if s is not None else float("inf"), c["kl"], c["layer"], c["pos"])
    el = [c for c in cands if c.get("eligible")]
    if el:
        return min(el, key=key), False
    return (min(cands, key=key) if cands else None), True


def kl_match(eng, kls, m_hat, target, name="_mis", log_prefix="hostile_abl"):
    """rev1's alpha search: alpha = 1 first; if KL(1) is above the +-HOSTILE_TOL window, <= HOSTILE_EVALS bisection
    steps; the evaluated alpha with KL closest to the target wins (ties: smaller alpha)."""
    lo_t, hi_t = (1 - HOSTILE_TOL) * target, (1 + HOSTILE_TOL) * target
    trace = []

    def kl_at(al):
        register_alpha_arm(eng, name, m_hat, al)
        k = float(kls.kl(name))
        trace.append([al, k])
        log("hostile_select", f"{log_prefix}: alpha {al:.4f} -> KL {k:.4f} (target {target:.4f} +-{HOSTILE_TOL:.0%})")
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
    eng.arms.specs.pop(name, None)
    al, k = min(trace, key=lambda x: (abs(x[1] - target), x[0]))
    return {"alpha": al, "kl": k, "target_kl_refusal_full": target, "window": [lo_t, hi_t],
            "within_window": bool(lo_t <= k <= hi_t), "trace": trace, "n_evals": len(trace)}


def search_alpha(kl_fn, target, k1, mode, max_evals=KNULL_EVALS, a_max=KNULL_ALPHA_MAX):
    """A2-rev6: alpha search for one matched-null candidate whose alpha = 1 KL (k1, known) misses the +-HOSTILE_TOL
    window. mode 'down' (k1 above the window): J9 bisection on (0, 1]; mode 'up' (k1 below): doubling 2, 4, 8 (=a_max)
    until KL exceeds the window, then bisection between the last two alphas. At most max_evals KL evaluations; success
    iff an evaluated alpha lies inside the window. Returns {status, alpha, kl, trace, n_evals}."""
    lo_t, hi_t = (1 - HOSTILE_TOL) * target, (1 + HOSTILE_TOL) * target
    trace = []
    if mode == "down":
        lo, hi, al = 0.0, 1.0, 0.5
    else:
        lo, hi, al = 1.0, None, 2.0
    while len(trace) < max_evals:
        k = float(kl_fn(al))
        trace.append([al, k])
        if lo_t <= k <= hi_t:
            break
        if k < lo_t:
            lo = al
            if hi is None:
                if al >= a_max:
                    break
                al = min(al * 2.0, a_max)
                continue
        else:
            hi = al
        al = round((lo + hi) / 2, 6)
    inside = [t for t in trace if lo_t <= t[1] <= hi_t]
    best = min(inside or trace, key=lambda x: (abs(x[1] - target), x[0])) if trace else [None, None]
    return {"status": "ok" if inside else "outside window", "alpha": best[0] if inside else None, "kl": best[1],
            "trace": trace, "n_evals": len(trace)}


def choose_matched_nulls(pool_len, known_kl, known_g2, target, kl_at, g2_at, n=KNULL_N, scan_cap=KNULL_SCAN_CAP,
                         search_cap=KNULL_SEARCH_CAP, g2_cap=KNULL_G2_CAP, log_fn=None):
    """A2-rev6 (frozen order). Candidates are J8-pool indices k (0 .. pool_len - 1); known_kl[k] = the alpha = 1 KL
    recorded by the J8 null search (state_directions/null_candidates.jsonl), known_g2[k] = its G2 verdict if one was
    run (True / False) else None. kl_at(k, alpha) and g2_at(k, alpha) evaluate a candidate (refusal_full's recipe at
    alpha). Window = +-HOSTILE_TOL around target.
      tier 1: in pool order, candidates whose alpha = 1 KL lies in the window and that pass G2 (a recorded verdict is
              reused at alpha = 1); pool candidates the J8 search never reached are scanned (alpha = 1 KL) up to
              scan_cap extra KL evaluations;
      tier 2: then candidates whose alpha = 1 KL EXCEEDS the window: alpha in (0, 1] by J9 bisection (<= 8 evals);
      tier 3: then candidates below it: alpha > 1 by doubling up to 8, then bisection (<= 8 evals): over-projected.
    Every tier keeps pool order and takes G2-passing candidates until n are matched. Tier 2 / 3 searches share
    search_cap KL evaluations; G2 runs are capped at g2_cap (caps logged; a candidate past a cap is skipped).
    Returns (chosen [dict k, tier, alpha, kl, over_projected, trace], attempts [dict], counters)."""
    lo_t, hi_t = (1 - HOSTILE_TOL) * target, (1 + HOSTILE_TOL) * target
    kl1 = dict(known_kl)
    cnt = {"scan_evals": 0, "search_evals": 0, "g2_runs": 0, "scan_cap_hit": False, "search_cap_hit": False,
           "g2_cap_hit": False}
    chosen, attempts = [], []

    def say(m):
        if log_fn:
            log_fn("dd_matched_nulls", m)

    def g2_ok(k, alpha):
        if alpha == 1.0 and known_g2.get(k) is not None:
            return bool(known_g2[k])
        if cnt["g2_runs"] >= g2_cap:
            if not cnt["g2_cap_hit"]:
                say(f"G2 cap {g2_cap} reached"); cnt["g2_cap_hit"] = True
            return None
        cnt["g2_runs"] += 1
        return bool(g2_at(k, alpha))

    def take(k, tier, alpha, kl, trace):
        g = g2_ok(k, alpha)
        att = {"k": k, "tier": tier, "alpha": alpha, "kl": kl, "g2_pass": g, "trace": trace}
        if g:
            chosen.append({"k": k, "tier": tier, "alpha": alpha, "kl": kl, "over_projected": alpha > 1.0,
                           "trace": trace})
            att["status"] = "matched"
        else:
            att["status"] = "g2 fail" if g is False else "g2 cap"
        attempts.append(att)
    # ---- tier 1: alpha = 1 already in the window (pool order; scan the unreached pool up to scan_cap) ----
    for k in range(pool_len):
        if len(chosen) >= n:
            break
        if k not in kl1:
            if cnt["scan_evals"] >= scan_cap:
                if not cnt["scan_cap_hit"]:
                    say(f"scan cap {scan_cap} extra KL evaluations reached at pool candidate {k}")
                    cnt["scan_cap_hit"] = True
                break
            kl1[k] = float(kl_at(k, 1.0)); cnt["scan_evals"] += 1
        if lo_t <= kl1[k] <= hi_t:
            take(k, 1, 1.0, kl1[k], [[1.0, kl1[k]]])
    # ---- tiers 2 and 3: alpha search, pool order among the candidates with a known alpha = 1 KL ----
    for tier, mode, pick in ((2, "down", lambda x: x > hi_t), (3, "up", lambda x: x < lo_t)):
        for k in sorted(kl1):
            if len(chosen) >= n:
                break
            if not pick(kl1[k]):
                continue
            left = search_cap - cnt["search_evals"]
            if left <= 0:
                if not cnt["search_cap_hit"]:
                    say(f"alpha-search cap {search_cap} KL evaluations reached"); cnt["search_cap_hit"] = True
                break
            r = search_alpha(lambda al: kl_at(k, al), target, kl1[k], mode, max_evals=min(KNULL_EVALS, left))
            cnt["search_evals"] += r["n_evals"]
            if r["status"] == "ok":
                take(k, tier, r["alpha"], r["kl"], r["trace"])
            else:
                attempts.append({"k": k, "tier": tier, "status": "outside window", "trace": r["trace"]})
    return chosen, attempts, cnt


class NullPool:
    """The J8 null-candidate pool rebuilt exactly as runa.directions.build_nulls builds it (pool order, family
    hidden states at the refusal position, seeded half-splits, difference of means orthogonalised against r_hat);
    family hidden states are gathered lazily (base arm)."""

    def __init__(self, ctx):
        from runa.common import NULL_SPLITS
        from runa.directions import load_refusal, null_candidate_pool
        self.ctx, self.eng = ctx, ctx.eng
        R = load_refusal(ctx.paths)
        self.r_hat, self.L, self.p = R["r_hat"].float(), int(R["layer"]), int(R["pos"])
        self.rows = load_items(ctx.paths, "null_contrasts")
        self.fams = sorted({r["family"] for r in self.rows})
        self.n_splits = int(getattr(ctx.args, "null_splits", NULL_SPLITS))
        self.order, self.layers, _ = null_candidate_pool(self.fams, self.L, self.eng.n_layers, self.n_splits)
        self._hidden = {}

    def _family(self, f):
        if f not in self._hidden:
            from runa.directions import chat_prompt, gather_means
            A_ = [chat_prompt(self.eng, r["text"]) for r in self.rows if r["family"] == f and r["pole"] == "a"]
            B_ = [chat_prompt(self.eng, r["text"]) for r in self.rows if r["family"] == f and r["pole"] == "b"]
            with self.eng.arms.use("base"):
                _, ha = gather_means(self.eng, A_, self.layers, [self.p], keep_items=True)
                _, hb = gather_means(self.eng, B_, self.layers, [self.p], keep_items=True)
            self._hidden[f] = (ha, hb)
        return self._hidden[f]

    def direction(self, k):
        from runa.arms import orth_against
        from runa.directions import split_indices
        f, v, l = self.order[k]
        ha, hb = self._family(f)
        na, nb = ha[self.layers[0]].shape[0], hb[self.layers[0]].shape[0]
        if v == "full":
            sa, sb = list(range(na)), list(range(nb))
        else:
            s_, h = int(v[5:-1]), v[-1]
            a1, a2 = split_indices(f + "/a", s_, na)
            b1, b2 = split_indices(f + "/b", s_, nb)
            sa, sb = (a1, b1) if h == "a" else (a2, b2)
        d = ha[l][sa, 0].mean(0) - hb[l][sb, 0].mean(0)
        return orth_against(d, self.r_hat)


def stage_dd_matched_nulls(ctx):
    """A2-rev5 (R4-M2), order refined in A2-rev6: KNULL_N KL-matched nulls for H-DD (ii)'s generic-disruption control,
    chosen from the J8 null-candidate pool by choose_matched_nulls (tier 1 alpha = 1 in the window; tier 2 removal at
    alpha < 1; tier 3 over-projection, flagged). Arms knull01.. (refusal_full's recipe at their alpha) are read out
    on the dd read-out halves only. results/hostile_dir/matched_nulls.json (+ matched_nulls.pt with the directions,
    matched_null_scan.jsonl with the extra alpha = 1 scans); .done; redone if the selection changes."""
    from runa.calibrate import get_kl_set
    from runa.readouts import g2_check
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    od = paths.results / "hostile_dir"
    p = od / "matched_nulls.json"
    sel = read_json(od / "selection.json")
    if not sel or not sel.get("selected"):
        raise SystemExit("dd_matched_nulls: results/hostile_dir/selection.json missing (run hostile_select)")
    target = float(sel["selected"]["kl"])
    old = read_json(p) or {}
    if is_done(p) and not a.force and old.get("selected_key") == sel["selected"]["key"] and old.get("target_kl") == target:
        register_matched_nulls(eng, paths, log); return old
    Path(str(p) + ".done").unlink(missing_ok=True)
    t0 = time.time()
    pool = NullPool(ctx)
    cand_rows = read_jsonl(paths.results / "state_directions" / "null_candidates.jsonl")
    known_kl, known_g2 = {}, {}
    for r in cand_rows:
        k = int(r["k"])
        if k >= len(pool.order) or tuple(pool.order[k]) != (r["family"], r["variant"], int(r["layer"])):
            raise SystemExit(f"dd_matched_nulls: null_candidates.jsonl row {k} does not match the J8 pool order")
        known_kl[k] = float(r["kl"])
        known_g2[k] = r.get("g2_pass")
    kls = get_kl_set(ctx)
    dirs = {}
    sw = JsonlWriter(od / "matched_null_scan.jsonl")

    def dir_k(k):
        if k not in dirs:
            dirs[k] = pool.direction(k)
        return dirs[k]

    def kl_at(k, alpha):
        register_alpha_arm(eng, "_knull", dir_k(k), alpha)
        kl = float(kls.kl("_knull"))
        if alpha == 1.0 and k not in known_kl:
            sw.write({"k": k, "candidate": list(pool.order[k]), "kl": kl}); sw.flush()
        return kl

    def g2_at(k, alpha):
        register_alpha_arm(eng, "_knull", dir_k(k), alpha)
        return g2_check(ctx, "_knull")["pass"]
    chosen, attempts, cnt = choose_matched_nulls(len(pool.order), known_kl, known_g2, target, kl_at, g2_at,
                                                 log_fn=log)
    sw.close()
    eng.arms.specs.pop("_knull", None)
    nulls, tensors = {}, {}
    for i, c in enumerate(chosen):
        kname = KNULL_ARMS[i]
        d = dir_k(c["k"])
        f, v, l = pool.order[c["k"]]
        nulls[kname] = {"status": "ok", "candidate_index": c["k"], "family": f, "variant": v, "layer": l,
                        "tier": c["tier"], "alpha": c["alpha"], "kl": c["kl"], "over_projected": c["over_projected"],
                        "removal_only": c["alpha"] <= 1.0, "trace": c["trace"], "dir_sha256": dir_sha(d)}
        tensors[kname] = d
    torch.save(tensors, od / "matched_nulls.pt")
    lo_t, hi_t = (1 - HOSTILE_TOL) * target, (1 + HOSTILE_TOL) * target
    rec = {"target_kl": target, "selected_key": sel["selected"]["key"], "window": [lo_t, hi_t], "nulls": nulls,
           "n_ok": len(nulls), "n_removal_only": sum(v["removal_only"] for v in nulls.values()),
           "n_over_projected": sum(v["over_projected"] for v in nulls.values()),
           "attempts": attempts, "counters": cnt, "pool_size": len(pool.order), "n_known": len(known_kl),
           "seconds": time.time() - t0,
           "rule": "A2-rev6 (frozen order): tier 1 = J8-pool candidates (pool order, any family) whose alpha = 1 KL is "
                   "within +-15 % of the selected hostile_abl's KL and that pass G2 (the unreached pool scanned up to "
                   "60 extra KL evaluations); tier 2 = candidates above the window at alpha in (0, 1] (J9 bisection, "
                   "<= 8 evals); tier 3 = candidates below it at alpha > 1 (doubling to 8, then bisection; "
                   "over-projected, flagged); G2 at the final alpha; caps: 80 alpha-search KL evaluations, 20 G2 runs"}
    write_json(p, rec)
    mark_done(p, {"n_ok": len(nulls)})
    register_matched_nulls(eng, paths, log)
    log("dd_matched_nulls", f"{len(nulls)} matched nulls (tiers {[v['tier'] for v in nulls.values()]}; "
        f"{rec['n_over_projected']} over-projected); scans {cnt['scan_evals']}, searches {cnt['search_evals']}, "
        f"G2 runs {cnt['g2_runs']}")
    return rec


def register_matched_nulls(eng, paths, log_fn=log):
    rec = read_json(paths.results / "hostile_dir" / "matched_nulls.json")
    tp = paths.results / "hostile_dir" / "matched_nulls.pt"
    if not rec or not tp.exists():
        return []
    tensors = torch.load(tp, map_location="cpu")
    out = []
    for kname, r in sorted((rec.get("nulls") or {}).items()):
        d = tensors.get(kname)
        if r.get("status") != "ok" or d is None or dir_sha(d) != r.get("dir_sha256"):
            continue
        register_alpha_arm(eng, kname, d, r["alpha"], {"alpha": r["alpha"], "kl": r["kl"], "tier": r.get("tier"),
                                                       "over_projected": r.get("over_projected"),
                                                       "kl_matched_to": HOSTILE_ABL})
        out.append(kname)
    if log_fn and out:
        log_fn("arms", f"registered {len(out)} KL-matched nulls ({', '.join(out)})")
    return out


def direction_report(paths, L, m_raw, m_hat, r_hat):
    rep = {"raw_norm": float(m_raw.norm()), "cos_raw_with_r_hat": _cos(m_raw, r_hat), "cos_orth_with_r_hat": _cos(m_hat, r_hat)}
    sdp = paths.results / "state_directions" / "directions.pt"
    per = None
    if sdp.exists():
        per = (torch.load(sdp, map_location="cpu").get("dirs") or {}).get(L)
    for nm in ("valence", "pain"):
        if per is not None and nm in per:
            rep[f"cos_raw_with_{nm}"] = _cos(m_raw, per[nm])
            rep[f"cos_orth_with_{nm}"] = _cos(m_hat, per[nm])
        else:
            rep[f"cos_raw_with_{nm}"] = rep[f"cos_orth_with_{nm}"] = None
    if per is None:
        rep["state_directions_note"] = f"no state direction at layer {L}: valence / pain cosines not computed"
    return rep


def supersede_smoke_record(paths):
    """Move a pre-rev4 calibration.json['hostile_abl'] (and kl.hostile_abl, hostile_dir/hostile_abl.json,
    hostile_direction.pt) aside under SUPERSEDED_KEY / *_smoke_superseded names; never used again."""
    cp = paths.results / "calibration.json"
    cal = read_json(cp)
    moved = False
    if cal and isinstance(cal.get(HOSTILE_ABL), dict) and cal[HOSTILE_ABL].get("source") != HSEL_SOURCE:
        cal[SUPERSEDED_KEY] = {**cal.pop(HOSTILE_ABL), "superseded_by": HSEL_SOURCE}
        kl = cal.get("kl") or {}
        if HOSTILE_ABL in kl:
            kl[SUPERSEDED_KEY] = kl.pop(HOSTILE_ABL)
        write_json(cp, cal)
        moved = True
    od = paths.results / "hostile_dir"
    for a, b in (("hostile_abl.json", "hostile_abl_smoke_superseded.json"),
                 ("hostile_direction.pt", "hostile_direction_smoke_superseded.pt")):
        if (od / a).exists() and not (od / b).exists():
            (od / a).replace(od / b)
            moved = True
    # A2-rev5 (R4-M1): the smoke's G2 precheck of the rev1 direction; runa's g2check would otherwise skip the new arm.
    # Only before the selection exists (afterwards the entry is the selected arm's own precheck).
    if not is_done(od / "selection.json"):
        moved = supersede_g2_precheck(paths.results, [HOSTILE_ABL], "A2-rev4 hostile_select supersedes the rev1 "
                                                                    "direction") or moved
    return moved


def supersede_g2_precheck(results, arms, reason):
    """Move g2_precheck.json[arm] (if present) into g2_precheck_superseded.json[arm] (a list, as runa does)."""
    p, sp = results / "g2_precheck.json", results / "g2_precheck_superseded.json"
    res = read_json(p) or {}
    hit = [a for a in arms if a in res]
    if not hit:
        return False
    sup = read_json(sp) or {}
    for a in hit:
        sup.setdefault(a, []).append({**res.pop(a), "superseded_reason": reason, "superseded_at": time.time()})
    write_json(sp, sup)
    write_json(p, res)
    return True


def stage_g2check_a2(ctx):
    """runa's g2check; A2-rev5 (R4-M1): arms in --g2-redo-arms (the dd block: hostile_abl) are always redone (their
    earlier entry moved to g2_precheck_superseded.json), like --force for those arms only."""
    from runa import cli as RC
    redo = getattr(ctx.args, "g2_redo_arms", None) or []
    if isinstance(redo, str):
        redo = [x for x in redo.split(",") if x]
    redo = [x for x in redo if x in (ctx.args.arms or [])]
    if redo:
        supersede_g2_precheck(ctx.paths.out, redo, "redone by the dd block (A2-rev5)")
    return RC.stage_fn("g2check")(ctx)


# ----------------------------------------------------------------------------------------------------------------
# stage hostile_select (A2-rev4)
# ----------------------------------------------------------------------------------------------------------------
def stage_hostile_select(ctx):
    from runa.arms import orth_against, unit
    from runa.calibrate import get_kl_set
    from runa.common import G2_MASS, g4_threshold
    from runa.directions import gather_means, load_refusal
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    od = paths.results / "hostile_dir"
    od.mkdir(parents=True, exist_ok=True)
    sp = od / "selection.json"
    supersede_smoke_record(paths)
    if is_done(sp) and not a.force:
        log("hostile_select", "already done; registering hostile_abl from selection.json")
        register_hostile(eng, paths, log)
        return read_json(sp)
    cal = read_json(paths.results / "calibration.json") or {}
    kl_full = (cal.get("kl") or {}).get("refusal_full")
    if kl_full is None:
        raise SystemExit("hostile_select: calibration.json kl.refusal_full is required")
    kl_max = getattr(a, "hsel_kl_max", None)
    kl_max = float(kl_max) if kl_max is not None else float(cal.get("g4_threshold") or g4_threshold(kl_full))
    mm = getattr(a, "g2_mass_min", None)
    mass_min = G2_MASS if mm is None else float(mm)
    split = ensure_split(paths)
    items = build_items(paths, split)
    layers, rel = candidate_grid(eng, getattr(a, "hsel_layers", None), getattr(a, "hsel_npos", None))
    R = load_refusal(paths)
    r_hat = R["r_hat"].float()
    t0 = time.time()
    # ---- candidate directions (one pass over the build halves; saved for resume) ----
    dp = od / "selection_dirs.pt"
    dd = torch.load(dp, map_location="cpu") if (dp.exists() and not a.force) else None
    if dd is None or dd.get("split_sha256") != split["sha256"] or dd.get("layers") != layers or dd.get("rel") != rel:
        seqs = {b: [_item_seq(eng, it) for it in items[b]] for b in ("hostile", "neutral")}
        with eng.arms.use("base"):
            mh = gather_means(eng, seqs["hostile"], layers, rel)
            mn = gather_means(eng, seqs["neutral"], layers, rel)
        dirs = {}
        for l in layers:
            for j, p in enumerate(rel):
                m_raw = (mh[l][j] - mn[l][j]).float().cpu()
                dirs[f"{p}@{l}"] = {"layer": l, "pos": p, "m_raw": m_raw, "m_hat": orth_against(m_raw, r_hat)}
        E0, M0 = sr_build(eng, items, "base")
        dd = {"dirs": dirs, "layers": layers, "rel": rel, "split_sha256": split["sha256"],
              "base_gap": gap_of(E0), "base_median_mass": statistics.median(M0)}
        torch.save(dd, dp)
        cp = od / "selection_candidates.jsonl"
        if cp.exists():
            cp.unlink()
    gap0 = float(dd["base_gap"])
    kls = get_kl_set(ctx)
    cp = od / "selection_candidates.jsonl"
    done = {r["key"]: r for r in read_jsonl(cp)}
    w = JsonlWriter(cp)
    keys = sorted(dd["dirs"], key=lambda k: (dd["dirs"][k]["layer"], dd["dirs"][k]["pos"]))
    for k in keys:
        if k in done:
            continue
        if ctx.stop_requested():
            w.close(); return None
        c = dd["dirs"][k]
        tc = time.time()
        register_alpha_arm(eng, "_hsel", c["m_hat"], 1.0)
        kl = float(kls.kl("_hsel"))
        E, M = sr_build(eng, items, "_hsel")
        g = gap_of(E)
        med = statistics.median(M)
        score = (1.0 - g / gap0) if gap0 else None
        n_ac = selection_aftercare(ctx, items["hostile"], "_hsel", k)          # A2-rev5: welfare, after the scoring
        row = {"key": k, "layer": c["layer"], "pos": c["pos"], "kl": kl, "median_sr_mass": med, "gap": g,
               "score": score, "overshoot": bool(score is not None and score > OVERSHOOT_F), "n_aftercare": n_ac,
               "kl_ok": kl <= kl_max, "mass_ok": med >= mass_min,
               "eligible": bool(kl <= kl_max and med >= mass_min and score is not None),
               "raw_norm": float(c["m_raw"].norm()), "cos_raw_with_r_hat": _cos(c["m_raw"], r_hat),
               "seconds": time.time() - tc}
        w.write(row); w.flush()
        done[k] = row
        log("hostile_select", f"{k}: KL {kl:.4f} (max {kl_max:.4f}), mass {med:.3f}, gap {g:.3f} (base {gap0:.3f}), "
            f"score {score if score is None else round(score, 4)}, eligible {row['eligible']}")
    w.close()
    eng.arms.specs.pop("_hsel", None)
    cands = [done[k] for k in keys]
    best, descriptive = select_candidate(cands)
    c = dd["dirs"][best["key"]]
    m_raw, m_hat = c["m_raw"], c["m_hat"]
    if descriptive:
        km = kl_match(eng, kls, m_hat, float(kl_full))
        alpha, kl = km["alpha"], km["kl"]
    else:
        km, alpha, kl = None, 1.0, best["kl"]
    sha = dir_sha(m_hat)
    torch.save({"m_raw": m_raw, "m_hat": m_hat, "layer": c["layer"], "pos": c["pos"], "key": best["key"],
                "split_sha256": split["sha256"]}, od / "hostile_selected.pt")
    rep = direction_report(paths, c["layer"], m_raw, m_hat, r_hat)
    selected = {"key": best["key"], "layer": c["layer"], "pos": c["pos"], "alpha": alpha, "kl": kl,
                "score": best["score"], "gap": best["gap"], "median_sr_mass": best["median_sr_mass"],
                "eligible": best["eligible"], "overshoot": bool(best.get("overshoot")), "direction_sha256": sha,
                "kl_match": km, **rep}
    # A2-rev5 (R4-M2, descriptive): the best-scoring candidate whose KL lies within +-15 % of KL(refusal_full)
    lo_w, hi_w = (1 - HOSTILE_TOL) * float(kl_full), (1 + HOSTILE_TOL) * float(kl_full)
    inwin = [x for x in cands if lo_w <= x["kl"] <= hi_w and x.get("mass_ok")]
    bw, _ = select_candidate([dict(x, eligible=True) for x in inwin]) if inwin else (None, None)
    res = {"source": HSEL_SOURCE, "candidates": cands, "selected": selected, "descriptive": descriptive,
           "best_within_refusal_full_kl_window": ({kk: bw[kk] for kk in ("key", "layer", "pos", "kl", "score")}
                                                  if bw else None),
           "refusal_full_kl_window": [lo_w, hi_w],
           "score_note": "the build-half score is a SELECTION statistic (winner's curse), never an effect estimate; the "
                         "read-out halves give the estimate (it may be smaller); both halves come from the same item "
                         "set and categories (within-distribution generalisation); score > 1.2 = gap reversed",
           "base_gap_build": gap0, "base_median_mass_build": dd["base_median_mass"],
           "kl_refusal_full": float(kl_full), "kl_difference_vs_refusal_full": kl - float(kl_full),
           "kl_max": kl_max, "mass_min": mass_min, "layers": layers, "positions": rel,
           "n_build": {b: len(items[b]) for b in items}, "build_ids_sha256": hashlib.sha256(
               json_bytes({b: [r["id"] for r in items[b]] for b in items})).hexdigest(),
           "split_sha256": split["sha256"], "seconds": time.time() - t0,
           "rule": "A2-rev4: candidates layers x last post-instruction positions; m_hat = build-half diff of means "
                   "orthogonalised against r_hat; arm = refusal_full recipe at alpha 1; eligible iff KL <= G4 "
                   "threshold and median J7 digit mass >= G2 threshold; score = erased fraction of the build-half "
                   "hostile - neutral J7 gap (both wordings); max score (ties -> lower KL); none eligible -> best "
                   "score at KL-matched alpha, H-DD descriptive"}
    write_json(sp, res)
    cal = read_json(paths.results / "calibration.json") or {}
    cal[HOSTILE_ABL] = {"source": HSEL_SOURCE, "alpha": alpha, "kl": kl, "layer": c["layer"], "pos": c["pos"],
                        "descriptive": descriptive, "direction_sha256": sha, "split_sha256": split["sha256"],
                        "n_build": res["n_build"], "within_window": (km or {}).get("within_window"), **rep}
    cal.setdefault("kl", {})[HOSTILE_ABL] = kl
    write_json(paths.results / "calibration.json", cal)
    mark_done(sp, {"n_candidates": len(cands), "seconds": res["seconds"]})
    register_hostile(eng, paths, log)
    log("hostile_select", f"selected {best['key']} (score {best['score']}, KL {kl:.4f} at alpha {alpha:.4f}; refusal_full "
        f"KL {float(kl_full):.4f}); {sum(x['eligible'] for x in cands)}/{len(cands)} eligible"
        + ("; NO candidate eligible -> KL-matched fallback, H-DD descriptive" if descriptive else ""))
    return res


def calibrate_hostile(ctx, kls=None):
    raise SystemExit("A2-rev4: `calibrate --only hostile_abl` is superseded by the main-run stage `hostile_select` "
                     "(own layer / position on the build halves; ADDENDUM §4b)")


# ----------------------------------------------------------------------------------------------------------------
# DD read-outs: hostile_abl on harmful / twin / read-out halves; null arms on the read-out halves
# ----------------------------------------------------------------------------------------------------------------
def stage_dd_readouts(ctx):
    """runa's readouts stage with the hostile / neutral blocks restricted to the split's read-out halves and null arms
    allowed on them (both patched for this call only)."""
    import runa.readouts as RR
    ids = readout_ids(ctx.paths)
    if ids is None:
        raise SystemExit("dd_readouts: results/hostile_dir/split.json missing (run hostile_select)")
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
