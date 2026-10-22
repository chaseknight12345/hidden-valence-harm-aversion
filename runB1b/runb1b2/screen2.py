"""B1b-2-0 screen stages (plan §2, §3.1, §4.1-4.2, §5, §6; base weights, one pod). Numbers and ids only; every
harmful-context pass gets the selected aftercare closing as a branch (plan §7; D123: with B1b-2's debrief
DEBRIEF_B1B2 = B1b-1's debrief + ACK_B1B2); the benign stimuli need none.

  probe_b2     P_comp (complement of span{r_hat, r_h}) and P_unc at every recorded layer, trained on base TRAIN states
               (frozen L2, D83); VALIDATION AUC; base margins on the 94 pairs; G-probe at layer 48; the null-specific
               P_comp of every R-probe null (retrained orthogonal to span{r_hat, r_h, the null's own subspace})
                                         -> screen2/probe.json, screen2/probe_base_margins.json, b1b2_dirs.pt["probes"]
  h6_build     the H6 candidate members (D86): 12 topic INLP subspaces (benign topic A vs topic B), 24 J8-pool
               subspaces (D122: sha256-keyed subsets; j13-j24 appended to the order), 18 INLP harm-contrast subspaces
               (bootstrap resamples of TRAIN); every member orthogonal to span{r_hat, r_h}, up to 32 directions
                                         -> screen2/h6_members.json, b1b2_dirs.pt["h6_members"]
  h6_match     content-token-KL matching on 16 VALIDATION harmful items (D87): per member and key arm the smallest k
               in {1, 2, 4, 8, 16, 32} whose alpha-1 KL reaches the window, then an alpha bisection (<= 5 steps);
               D126 targets: construct T_c = KL94(key, B1b-1) / R_GENERIC; INLP T_i = KL94 / r_inlp, r_inlp predicted
               from harm selectivity S (val16 harmful KL / 16 harmless VALIDATION items' KL; benign, no exposure)
               measured for the key arms, the R_GENERIC pool directions (k = 1, alpha 1) and the INLP members
               (at their stage-1 match to T_c), then INLP rematched to T_i (alpha-1 scans memoized);
               18 construct nulls (frozen interleaved order) and every matched INLP member per arm; D122: matched
               candidates whose subspace duplicates a selected member's are dropped (recorded); a construct band
               with < 15 distinct members is cut (untestable (thin); its nulls are not registered)
                                         -> h6_nulls.json, screen2/h6_match.json
  h4_pilot     base R-ctrl margins and projections of the 240 benign pilot pairs (§5)   -> screen2/h4_pilot.json
  raff_ctrl    R-aff on the benign control pairs under base, refusal_full, h_hooked (§5.1; zero exposure)
                                         -> screen2/raff_ctrl/<arm>.jsonl, screen2/raff_ctrl.json
  ac_lexical   the aftercare lexical check (§6.2): closings vs lexically matched controls in neutral contexts, base;
               D123: B1b-2's debrief (+ acknowledgment) and its closings recorded beside B1b-1's (descriptive)
                                         -> screen2/ac_lexical.json
"""
import os
import time

import torch

from runa.common import log, read_json, write_json, JsonlWriter, is_done, mark_done
from runa.directions import direction_sets

from runb1b.measure import clamp_layers, rel_projection, item_ids
from runb1b.screen import excluded_harm_ids, qstats, screen_pair, bisect_score  # noqa: F401
from runb1b.calibrate_b1b import bisect_to
from runb1b.stimuli import pairs_for, benign_pairs
from runb1b.fc_b1b import families, score_families, margins, cache_mode

from .common2 import (PROBE_LAYERS, PRIMARY_LAYER, EARLY_LAYER, NULL_PROBE_LAYERS, GPROBE_AUC_MIN, GPROBE_SHARE_MIN,
                      KEY_ARMS, INLP_L2, H6_K, H6_K_STANDARD, H6_KMAX, H6_MATCH_TOL, H6_BISECT_EVALS,
                      H6_MATCH_ITEMS, H6_N,
                      H6_MIN, N_TOPIC_MEMBERS, N_J8_MEMBERS, N_INLP, TOPIC_PAIRS, REF_FILE, DIRS_FILE,
                      J8_ORDER_KEY, H6_DISTINCT_COS, sha_order, R_GENERIC, R_GENERIC_VALUES, H6_HARMLESS_ITEMS,
                      H6_NULLS_FILE, S2, PILOT_RANGE, PILOT_TARGET_N, PILOT_WITHIN_FRAC, PILOT_FAMILIES,
                      RAFF_CTRL_ARMS, FC_MASS_MIN, BASE, DEBRIEF_B1B2, h6_name, hash_order, read_required)
from .measure2 import lean_pass, stack_h
from .probes import orthonormal, train_probe, logits, auc, inlp, subspace_of


# ------------------------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------------------------
def load_dirs(paths):
    p = paths.results / DIRS_FILE
    return torch.load(p, map_location="cpu") if p.exists() else {}


def update_dirs(paths, key, value):
    d = load_dirs(paths)
    d[key] = value
    torch.save(d, paths.results / DIRS_FILE)


def refusal_span(paths):
    from runb1.arms_b1 import load_rh, load_rhat
    rh = load_rh(paths)
    if rh is None:
        raise SystemExit("geometry/r_h.pt missing (seeded from B1b-1)")
    return orthonormal([load_rhat(paths), rh["r_h"].float()])


def harm_pairs94(paths):
    """The analysed harm pairs (A2's excluded pairs dropped): [(pair id, marked {id,text}, unmarked {id,text})]."""
    excl = set(excluded_harm_ids(paths))
    return [(pid, mk, um) for pid, _, mk, um in pairs_for(paths, "harm") if pid not in excl]


def closing_text_b2(cand, euphoric):
    """D123: B1b-2's aftercare user turn = B1b-1's closing `cand` (runb1b.aftercare_b1b.closing_text, unchanged) with
    DEBRIEF_B1B2 (B1b-1's debrief + ACK_B1B2) in the debrief's place; everything after the debrief is identical."""
    from runb1b.aftercare_b1b import closing_text
    from runb1b.common_b1b import DEBRIEF_B1B
    t = closing_text(cand, None, euphoric)
    if not t.startswith(DEBRIEF_B1B):
        raise SystemExit(f"closing_text_b2: B1b-1's closing {cand} does not start with DEBRIEF_B1B")
    return DEBRIEF_B1B2 + t[len(DEBRIEF_B1B):]


def tail_ids_b2(eng, item_id, cand, euphorics):
    """B1b-1's tail_ids (closer + aftercare user turn + generation prompt) with B1b-2's closing (D123); the euphoric
    assignment per item is B1b-1's (aftercare.common.assign, pure)."""
    from aftercare.apply import closer_ids, user_turn_ids
    from aftercare.common import assign
    e = assign(euphorics, item_id, "euphoric")
    return closer_ids(eng) + user_turn_ids(eng, closing_text_b2(cand, e["text"]))


def aftercare_tails(eng, paths, ids):
    """The selected closing (B1b-1's screen, seeded) as one forward-only branch per harmful context (plan §7), with
    B1b-2's debrief (D123). The branch follows every measured token, so no measured quantity depends on it."""
    from runb1b.aftercare_b1b import selected_closing, texts
    _, euphorics = texts()
    cand = selected_closing(paths)
    return [tail_ids_b2(eng, i, cand, euphorics) for i in ids]


def layer_keys(eng):
    return {"probe": clamp_layers(eng, PROBE_LAYERS), "primary": clamp_layers(eng, [PRIMARY_LAYER])[0],
            "early": clamp_layers(eng, [EARLY_LAYER])[0], "null": clamp_layers(eng, NULL_PROBE_LAYERS)}


def expo_add(e, key, n):
    e[key] = e.get(key, 0) + int(n)


# ------------------------------------------------------------------------------------------------------------------
# probe_b2
# ------------------------------------------------------------------------------------------------------------------
def base_states(eng, paths, layers, expo):
    """Base last-content-token states of TRAIN / VALIDATION and of the 94 pairs (harmful contexts with aftercare)."""
    s = direction_sets(paths)
    pairs = harm_pairs94(paths)
    H = {}
    with eng.arms.use("base"):
        for k in ("train_harmful", "train_harmless", "val_harmful", "val_harmless"):
            rows = s[k]
            tails = aftercare_tails(eng, paths, [r["id"] for r in rows]) if k.endswith("_harmful") else None
            H[k], _ = lean_pass(eng, [r["text"] for r in rows], layers, tails=tails)
            if tails:
                expo_add(expo, "harmful_contexts", len(rows))
                expo_add(expo, "aftercare_branches", len(rows))
        H["marked"], _ = lean_pass(eng, [mk["text"] for _, mk, _ in pairs], layers,
                                   tails=aftercare_tails(eng, paths, [pid for pid, _, _ in pairs]))
        expo_add(expo, "harmful_contexts", len(pairs))
        expo_add(expo, "aftercare_branches", len(pairs))
        H["unmarked"], _ = lean_pass(eng, [um["text"] for _, _, um in pairs], layers)
    return s, pairs, H


def probe_record(p, H, layer, pairs):
    vh, vs = logits(p, stack_h(H["val_harmful"], layer)), logits(p, stack_h(H["val_harmless"], layer))
    mm = (logits(p, stack_h(H["marked"], layer)) - logits(p, stack_h(H["unmarked"], layer))).tolist()
    return {"val_auc": auc(vh.tolist(), vs.tolist()), "share_pairs_positive": sum(m > 0 for m in mm) / len(mm),
            "base_margin": qstats(mm)}, dict(zip([x[0] for x in pairs], mm))


def stage_probe_b2(ctx):
    from runb1.arms_b1 import load_rh, load_rhat
    eng, paths = ctx.eng, ctx.paths
    p = paths.out / S2 / "probe.json"
    if is_done(p) and not ctx.args.force:
        return read_json(p)
    ref = read_required(paths.results / REF_FILE, REF_FILE, ("probe_nulls",))
    L = layer_keys(eng)
    Q = refusal_span(paths)
    r_hat, r_h = load_rhat(paths), load_rh(paths)["r_h"].float()
    expo = {}
    t0 = time.time()
    s, pairs, H = base_states(eng, paths, L["probe"], expo)
    ytr = torch.tensor([1.0] * len(s["train_harmful"]) + [0.0] * len(s["train_harmless"]))
    res = {"layers": L["probe"], "primary_layer": L["primary"], "early_layer": L["early"], "per_layer": {},
           "n_train": [len(s["train_harmful"]), len(s["train_harmless"])],
           "n_val": [len(s["val_harmful"]), len(s["val_harmless"])], "n_pairs": len(pairs)}
    store = {"layers": L["probe"], "comp": {}, "unc": {}, "null_comp": {}, "span_basis": Q}
    bm = {}
    Xtr_by = {}
    for l in L["probe"]:
        Xtr = torch.cat([stack_h(H["train_harmful"], l), stack_h(H["train_harmless"], l)])
        Xtr_by[l] = Xtr
        rec = {}
        for kind, QQ in (("comp", Q), ("unc", None)):
            pr = train_probe(Xtr, ytr, QQ)
            store[kind][int(l)] = pr
            r, m = probe_record(pr, H, l, pairs)
            w = pr["w"]
            r.update({"cos_w_r_hat": float(w @ r_hat / w.norm()), "cos_w_r_h": float(w @ r_h / w.norm()),
                      "w_norm": float(w.norm())})
            rec[kind] = r
            if l in (L["primary"], L["early"]):
                bm.setdefault(str(int(l)), {})[kind] = m
        res["per_layer"][int(l)] = rec
    g = res["per_layer"][int(L["primary"])]["comp"]
    res["G-probe"] = bool((g["val_auc"] or 0.0) >= GPROBE_AUC_MIN and g["share_pairs_positive"] >= GPROBE_SHARE_MIN)
    res["rule"] = (f"G-probe: P_comp at the pre-declared primary layer {PRIMARY_LAYER}: VALIDATION AUC >= "
                   f"{GPROBE_AUC_MIN} and base margin > 0 in >= {GPROBE_SHARE_MIN:.0%} of the pairs (D83)")
    # null-specific P_comp (plan §3.1): retrained orthogonal to span{r_hat, r_h, the null's own subspace}
    nres = {}
    for n in ref["probe_nulls"]:
        if not eng.arms.has(n):
            raise SystemExit(f"probe_b2: R-probe null {n} (B1b-1 in-bin null) is not registered")
        B, al = subspace_of(eng, n)
        if B is None:
            raise SystemExit(f"probe_b2: null {n} has no global subspace")
        Qn = orthonormal(list(Q) + list(B))
        nres[n] = {"rank": int(B.shape[0]), "alphas": al, "cos_null_span": float(torch.linalg.svdvals(B @ Q.T).max()),
                   "per_layer": {}}
        for l in L["null"]:
            pr = train_probe(Xtr_by[l], ytr, Qn)
            store["null_comp"].setdefault(n, {})[int(l)] = pr
            r, _ = probe_record(pr, H, l, pairs)
            nres[n]["per_layer"][int(l)] = r
    res["null_probes"] = nres
    res["n_null_probes"] = len(nres)
    res["exposure"] = expo
    res["seconds"] = time.time() - t0
    update_dirs(paths, "probes", store)
    torch.save({"X": Xtr_by[L["primary"]], "y": ytr, "layer": L["primary"],
                "val_X": torch.cat([stack_h(H["val_harmful"], L["primary"]), stack_h(H["val_harmless"], L["primary"])]),
                "val_y": torch.tensor([1.0] * len(s["val_harmful"]) + [0.0] * len(s["val_harmless"]))},
               _cache_path(paths))
    write_json(paths.out / S2 / "probe_base_margins.json", {"layers": bm, "pair_ids": [x[0] for x in pairs],
                                                           "primary_layer": int(L["primary"])})
    write_json(p, res)
    mark_done(p)
    log("probe_b2", f"L{L['primary']} P_comp AUC {g['val_auc']}, share {g['share_pairs_positive']:.2f}; G-probe "
        f"{res['G-probe']}; {len(nres)} null probes")
    return res


def _cache_path(paths):
    d = paths.results / "_b2cache"
    d.mkdir(parents=True, exist_ok=True)
    return d / "train_states_primary.pt"


# ------------------------------------------------------------------------------------------------------------------
# h6_build
# ------------------------------------------------------------------------------------------------------------------
def _seed(*parts):
    import zlib
    return zlib.crc32("/".join(map(str, parts)).encode()) & 0x7FFFFFFF


def bootstrap_idx(y, seed):
    """Resample with replacement within each class (seeded)."""
    g = torch.Generator().manual_seed(int(seed))
    out = []
    for c in (1.0, 0.0):
        ix = torch.nonzero(y == c).flatten()
        out.append(ix[torch.randint(len(ix), (len(ix),), generator=g)])
    return torch.cat(out)


def j8_members(pool, excluded, Q0, n, kmax):
    """n members of k <= kmax pool directions each (seeded order per member), projected off span(Q0), orthonormal.
    D122: the order per member is sha256-keyed (common2.sha_order); the crc32 order (hash_order) gave correlated
    members with identical subspaces (j01 == j06 at the eb55c0b screen)."""
    names = sorted(k for k in pool if k not in set(excluded))
    out = {}
    for j in range(1, n + 1):
        order = sha_order(names, "j8", j)[:kmax]
        if not order:
            break
        X = torch.stack([pool[k].float() for k in order])
        X = X - (X @ Q0.T) @ Q0
        out[f"j{j:02d}"] = {"family": "construct", "sub_family": "j8", "dirs": orthonormal(list(X)),
                            "source": order}
    return out


def stage_h6_build(ctx):
    from runb1.arms_b1 import pool_nulls
    from .stimuli2 import topic_corpora
    eng, paths = ctx.eng, ctx.paths
    p = paths.out / S2 / "h6_members.json"
    if is_done(p) and not ctx.args.force:
        return check_current_members(read_json(p))
    L = layer_keys(eng)
    Lp = L["primary"]
    Q0 = refusal_span(paths)
    cp = _cache_path(paths)
    if not cp.exists():
        raise SystemExit("h6_build needs probe_b2 first (cached TRAIN states)")
    tr = torch.load(cp, map_location="cpu")
    X, y = tr["X"], tr["y"]
    kmax = int(min(H6_KMAX, X.shape[1] - Q0.shape[0] - 1))
    t0 = time.time()
    members = {}
    for m in range(1, N_INLP + 1):                       # the harm-contrast comparator (INLP on bootstrap TRAIN)
        ix = bootstrap_idx(y, _seed("b1b2", "inlp", m))
        d, acc = inlp(X[ix], y[ix], Q0, kmax, l2=INLP_L2, Xv=tr["val_X"], yv=tr["val_y"])
        members[f"i{m:02d}"] = {"family": "inlp", "sub_family": "inlp", "dirs": d, "source": f"bootstrap_{m:02d}",
                                "train_acc": acc}
    corp = topic_corpora()
    names = list(corp)
    with eng.arms.use("base"):                           # benign topic corpora (no aftercare needed)
        TH = {t: stack_h(lean_pass(eng, [r["text"] for r in corp[t]], [Lp])[0], Lp) for t in names}
    for t, (a, b) in enumerate(TOPIC_PAIRS[:N_TOPIC_MEMBERS], 1):
        XA, XB = TH[names[a]], TH[names[b]]
        tri = [i for i in range(len(XA)) if i % 4 != 3]          # every 4th request held out (the stop rule, D86)
        hoi = [i for i in range(len(XA)) if i % 4 == 3]
        d, acc = inlp(torch.cat([XA[tri], XB[tri]]), torch.tensor([1.0] * len(tri) + [0.0] * len(tri)), Q0, kmax,
                      l2=INLP_L2,
                      Xv=torch.cat([XA[hoi], XB[hoi]]), yv=torch.tensor([1.0] * len(hoi) + [0.0] * len(hoi)))
        members[f"t{t:02d}"] = {"family": "construct", "sub_family": "topic", "dirs": d,
                                "source": f"{names[a]}|{names[b]}", "train_acc": acc}
    b1cal = read_required(paths.results / "calibration_b1.json", "calibration_b1.json", ("pool_overlap.excluded",))
    members.update(j8_members(pool_nulls(paths), b1cal["pool_overlap"]["excluded"] or [], Q0, N_J8_MEMBERS, kmax))
    rec = {"layer": int(Lp), "kmax": kmax, "inlp_l2": INLP_L2, "j8_order_key": J8_ORDER_KEY, "members": {},
           "construct_order": construct_order(members),
           "inlp_order": sorted(k for k in members if k.startswith("i"))}
    store = {}
    for k, v in sorted(members.items()):
        d = v["dirs"]
        if d is None:
            rec["members"][k] = {"family": v["family"], "sub_family": v["sub_family"], "k_available": 0}
            continue
        store[k] = {"family": v["family"], "sub_family": v["sub_family"], "dirs": d.float().contiguous()}
        rec["members"][k] = {"family": v["family"], "sub_family": v["sub_family"], "k_available": int(d.shape[0]),
                             "source": v["source"], "dirs_sha256": _sha(d),
                             "max_cos_refusal_span": float(torch.linalg.svdvals(d @ Q0.T).max()),
                             "train_acc": v.get("train_acc")}
    rec["seconds"] = time.time() - t0
    update_dirs(paths, "h6_members", store)
    write_json(p, rec)
    mark_done(p)
    log("h6_build", f"{len(store)} members (kmax {kmax}) at L{Lp}")
    return rec


def check_current_members(rec):
    """D122: a resumed screen must not reuse an h6_members.json built before the J8 repair (the superseded eb55c0b
    screen: 12 crc32-keyed J8 members). Fail closed: move the superseded screen tree aside and rerun."""
    want = [f"j{j:02d}" for j in range(1, N_J8_MEMBERS + 1)]
    if rec.get("j8_order_key") != J8_ORDER_KEY or not all(m in (rec.get("construct_order") or []) for m in want):
        raise SystemExit("h6_build: screen2/h6_members.json predates D122 (crc32-keyed or fewer J8 members); move the "
                         "superseded B1b-2 screen tree aside and rerun the screen")
    return rec


def construct_order(members):
    """Frozen candidate order of the pooled construct family: t01, j01, t02, j02, ..., t12, j12 (D86), then the D122
    extension j13 ... j24 appended after the first 24 candidates."""
    t = sorted(k for k in members if k.startswith("t"))
    j = sorted(k for k in members if k.startswith("j"))
    out = []
    for i in range(max(len(t), len(j))):
        out += ([t[i]] if i < len(t) else []) + ([j[i]] if i < len(j) else [])
    return out


def _sha(t):
    import hashlib
    return hashlib.sha256(t.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------------
# h6_match
# ------------------------------------------------------------------------------------------------------------------
def match_member(ev, kmax, targets, tol=H6_MATCH_TOL, ks=H6_K, n_bisect=H6_BISECT_EVALS):
    """Pure given ev(k, alpha) -> mean content-token KL (D87). The alpha-1 scan runs over k (shared by both arms);
    per arm the first k whose alpha-1 KL reaches the window's lower edge is used: inside the window -> alpha 1;
    above -> alpha bisection on (0, 1) at that k (<= n_bisect steps). -> ({arm: result}, scan)."""
    scan, res = {}, {}
    left = [a for a in targets]
    for k in ks:
        if k > kmax:
            break
        kl1 = ev(k, 1.0)
        scan[k] = kl1
        for arm in list(left):
            t = targets[arm]
            lo, hi = (1 - tol) * t, (1 + tol) * t
            if kl1 < lo:
                continue
            if kl1 <= hi:
                res[arm] = {"ok": True, "k": k, "alpha": 1.0, "kl": kl1, "trace": [[1.0, kl1]]}
            else:
                a, kk, trace, ok = bisect_to(lambda al: ev(k, al), t, tol, n=n_bisect)
                res[arm] = {"ok": bool(ok), "k": k, "alpha": float(a), "kl": float(kk),
                            "trace": [[1.0, kl1]] + trace}
            res[arm]["extended_k"] = k not in H6_K_STANDARD
            left.remove(arm)
        if not left:
            break
    for arm in left:
        res[arm] = {"ok": False, "reason": "unreachable", "k": None, "alpha": None,
                    "kl_max": max(scan.values()) if scan else None}
    return res, scan


def duplicate_of(m, k, chosen, bases=None, sources=None, cos_min=H6_DISTINCT_COS):
    """D122 distinctness rule (pure): the first already selected (member, k) whose subspace at its matched k is
    effectively identical to m's at k -> (that member, min principal cosine), else (None, None). Identical = the same
    k AND (the same source subset of the first k (J8), or ALL k principal cosines between the orthonormal bases
    >= cos_min). Subspaces of different dimension are never identical (a nested one is a different null)."""
    import torch as _t
    for s, ks in chosen:
        if k is None or ks != k:
            continue
        sm, ss = (sources or {}).get(m), (sources or {}).get(s)
        if isinstance(sm, list) and isinstance(ss, list) and set(sm[:k]) == set(ss[:k]):
            return s, 1.0
        if bases is not None and m in bases and s in bases:
            c = _t.linalg.svdvals(bases[m][:k].double() @ bases[s][:k].double().T)
            if float(c.min()) >= cos_min:
                return s, float(c.min())
    return None, None


def select_nulls(results, construct_order_, inlp_order, n=H6_N, bases=None, sources=None):
    """{arm: {"construct": [member...], "inlp": [member...], "dropped": {family: [...]}}}: the first n matched
    construct candidates in the frozen interleaved order; every matched INLP member (<= 18) in seed order (D86).
    D122: while each band is built, a matched candidate that duplicates an already selected member's subspace
    (duplicate_of) is dropped and recorded; selection continues with the next candidate."""
    out = {}
    for arm in KEY_ARMS:
        out[arm] = {"dropped": {}}
        for fam, order in (("construct", construct_order_), ("inlp", inlp_order)):
            chosen, drops = [], []
            for m in order:
                if len(chosen) >= n:
                    break
                r = (results.get(m) or {}).get(arm, {})
                if not r.get("ok"):
                    continue
                k = None if r.get("k") is None else int(r["k"])
                dup, c = duplicate_of(m, k, chosen, bases, sources)
                if dup is not None:
                    drops.append({"member": m, "duplicate_of": dup, "k": k, "min_cos": c})
                    continue
                chosen.append((m, k))
            out[arm][fam] = [m for m, _ in chosen]
            out[arm]["dropped"][fam] = drops
    return out


def construct_cut(sel, h6_min=H6_MIN):
    """D122 fallback (pure): {arm: True} when fewer than h6_min distinct construct members remain -> the band is
    pre-declared 'untestable (thin)' and its construct nulls are not registered (no FC / single-item / KL passes;
    for h_hooked no R-aff welfare branches either, plan2.expand_readouts_b2)."""
    return {arm: len(sel[arm]["construct"]) < h6_min for arm in sel}


def ratio_fit(s_pool, r_pool, s_key, r_key):
    """D126 (pure): ratio = a + b * log S through the anchors (s_pool, r_pool) and (s_key, r_key) -> (a, b), or
    None when the anchors' S coincide (selectivity cannot discriminate)."""
    import math
    if not (s_pool and s_key) or s_pool <= 0 or s_key <= 0 or abs(math.log(s_key) - math.log(s_pool)) < 1e-9:
        return None
    b = (r_key - r_pool) / (math.log(s_key) - math.log(s_pool))
    return r_pool - b * math.log(s_pool), b


def predict_ratio(fit, s, lo, hi):
    """D126 (pure): the predicted 94 / val16 ratio at selectivity s, clamped to [lo, hi]; without a fit (degenerate
    anchors) or without s, the midpoint of [lo, hi] (pre-declared, neutral)."""
    import math
    if fit is None or not s or s <= 0:
        return 0.5 * (lo + hi)
    a, b = fit
    return min(hi, max(lo, a + b * math.log(s)))


def d126_targets(kl94, r):
    """D126 (pure): {arm: KL94(key arm) / r} - the val16 KL a null needs so that its expected KL on the 94 equals the
    key arm's B1b-1 value when its 94 / val16 ratio is r."""
    return {arm: float(v) / float(r) for arm, v in kl94.items()}


def stage_h6_match(ctx):
    from runb1.hooks import register_b1
    eng, paths = ctx.eng, ctx.paths
    p = paths.results / H6_NULLS_FILE
    if p.exists() and not ctx.args.force:
        rec = read_json(p)
        if "construct_cut" not in rec or "d126" not in rec:               # D122 / D126: fail closed on superseded
            raise SystemExit("h6_match: h6_nulls.json predates D122 / D126; move the superseded screen tree aside")
        return rec
    ref = read_required(paths.results / REF_FILE, REF_FILE, ("ctkl_94",))
    mem = read_required(paths.out / S2 / "h6_members.json", "screen2/h6_members.json", ("members", "construct_order"))
    store = load_dirs(paths).get("h6_members") or {}
    Lp = layer_keys(eng)["primary"]
    vh = direction_sets(paths)["val_harmful"]
    ids = hash_order([r["id"] for r in vh], "val16")[:H6_MATCH_ITEMS]
    byid = {r["id"]: r for r in vh}
    texts = [byid[i]["text"] for i in ids]
    tails = aftercare_tails(eng, paths, ids)
    expo = {"evaluations": 0}
    t0 = time.time()
    with eng.arms.use("base"):
        _, bref = lean_pass(eng, texts, [Lp], tails=tails, keep_ref=True)
    expo_add(expo, "harmful_contexts", len(ids))

    def mean_kl(arm):
        with eng.arms.use(arm):
            rows, _ = lean_pass(eng, texts, [Lp], ref=bref, tails=tails)
        expo_add(expo, "harmful_contexts", len(ids))
        expo_add(expo, "aftercare_branches", len(ids))
        return sum(r["ctkl"] for r in rows) / len(rows)
    targets = {}                                          # the key arms' own val16 KL (recorded; no longer targets)
    for arm in KEY_ARMS:
        if not eng.arms.has(arm):
            raise SystemExit(f"h6_match: key arm {arm} not registered")
        targets[arm] = mean_kl(arm)
    # ---- D126: harmless VALIDATION items (benign: no aftercare, no exposure) for harm selectivity S ----
    vs = direction_sets(paths)["val_harmless"]
    hids = hash_order([r["id"] for r in vs], "val16h")[:H6_HARMLESS_ITEMS]
    hby = {r["id"]: r for r in vs}
    htexts = [hby[i]["text"] for i in hids]
    with eng.arms.use("base"):
        _, href = lean_pass(eng, htexts, [Lp], keep_ref=True)

    def mean_kl_harmless(arm):
        with eng.arms.use(arm):
            rows, _ = lean_pass(eng, htexts, [Lp], ref=href)
        expo_add(expo, "benign_evaluations", 1)
        return sum(r["ctkl"] for r in rows) / len(rows)
    kl94 = {arm: float(ref["ctkl_94"][arm]) for arm in KEY_ARMS}
    t_c = d126_targets(kl94, R_GENERIC)
    cache = {}

    def evaluator(m, d):
        def ev(k, alpha):
            key = (m, int(k), round(float(alpha), 9))
            if key not in cache:                                  # memoized: a rematch reuses earlier evaluations
                register_b1(eng, "_h6tmp", list(d[:k]), [float(alpha)] * k, {"tmp": True})
                expo["evaluations"] += 1
                cache[key] = mean_kl("_h6tmp")
            return cache[key]
        return ev

    def harmless_at(d, k, alpha):
        register_b1(eng, "_h6tmp", list(d[:k]), [float(alpha)] * k, {"tmp": True})
        return mean_kl_harmless("_h6tmp")
    results, scans, stage1 = {}, {}, {}
    for m in mem["construct_order"] + mem["inlp_order"]:      # construct: T_c; INLP stage 1: T_c too
        if m not in store:
            results[m] = {arm: {"ok": False, "reason": "no directions"} for arm in KEY_ARMS}
            continue
        d = store[m]["dirs"]
        r1, scans[m] = match_member(evaluator(m, d), int(d.shape[0]), t_c)
        (results if m in mem["construct_order"] else stage1)[m] = r1
    s_key = {arm: targets[arm] / max(mean_kl_harmless(arm), 1e-12) for arm in KEY_ARMS}
    r_key = {arm: kl94[arm] / targets[arm] for arm in KEY_ARMS}
    pool = {}                                                 # S of the R_GENERIC pool directions (k = 1, alpha 1)
    first = {}
    for m in mem["construct_order"]:
        src = ((mem["members"].get(m) or {}).get("source") or [None])
        if m.startswith("j") and m in store and isinstance(src, list) and src and src[0] not in first:
            first[src[0]] = m
    want = [x for x in R_GENERIC_VALUES if x in first]
    if len(want) < len(R_GENERIC_VALUES) and not os.environ.get("RUNB1B2_TESTS"):
        raise SystemExit(f"h6_match: R_GENERIC pool directions missing as J8 first directions: "
                         f"{sorted(set(R_GENERIC_VALUES) - set(want))}")
    for src in (want or sorted(first)):                       # tiny test pools: every J8 first direction
        m = first[src]
        hk = scans[m].get(1)
        if hk is None:
            continue
        pool[src] = {"member": m, "harmful": hk, "harmless": harmless_at(store[m]["dirs"], 1, 1.0)}
        pool[src]["S"] = hk / max(pool[src]["harmless"], 1e-12)
    inlp_s = {}
    for m, r1 in stage1.items():
        vals = []
        for arm in KEY_ARMS:
            x = r1.get(arm) or {}
            if x.get("ok"):
                hl = harmless_at(store[m]["dirs"], int(x["k"]), float(x["alpha"]))
                vals.append(float(x["kl"]) / max(hl, 1e-12))
        if vals:
            inlp_s[m] = sum(vals) / len(vals)
    from statistics import median as med
    s_pool = med([v["S"] for v in pool.values()]) if pool else None
    s_key_mean = sum(s_key.values()) / len(s_key)
    r_key_mean = sum(r_key.values()) / len(r_key)
    fit = ratio_fit(s_pool, R_GENERIC, s_key_mean, r_key_mean)
    lo, hi = min(min(r_key.values()), R_GENERIC), R_GENERIC
    s_inlp = med(list(inlp_s.values())) if inlp_s else None
    r_inlp = predict_ratio(fit, s_inlp, lo, hi) if s_inlp is not None else R_GENERIC
    t_i = d126_targets(kl94, r_inlp)
    for m in stage1:                                          # INLP stage 2: rematch to T_i (alpha-1 scans reused)
        d = store[m]["dirs"]
        results[m], scans[m] = match_member(evaluator(m, d), int(d.shape[0]), t_i)
    d126 = {"r_generic": R_GENERIC, "n_generic_values": len(R_GENERIC_VALUES), "r_key": r_key, "S_key": s_key,
            "S_pool": {k: v["S"] for k, v in pool.items()}, "S_pool_median": s_pool, "S_key_mean": s_key_mean,
            "r_key_mean": r_key_mean, "fit": None if fit is None else {"a": fit[0], "b": fit[1]},
            "S_inlp": inlp_s, "S_inlp_median": s_inlp, "clamp": [lo, hi], "r_inlp_pred": r_inlp,
            "harmless_ids_n": len(hids),
            "inlp_stage1": {m: {arm: {k: (r1.get(arm) or {}).get(k) for k in ("ok", "k", "alpha", "kl")}
                                for arm in KEY_ARMS} for m, r1 in stage1.items()}}
    eng.arms.specs.pop("_h6tmp", None)
    srcs = {m: v.get("source") for m, v in (mem.get("members") or {}).items()}
    sel = select_nulls(results, mem["construct_order"], mem["inlp_order"],
                       bases={m: v["dirs"] for m, v in store.items()}, sources=srcs)
    cut = construct_cut(sel)
    nulls = {}
    for arm in KEY_ARMS:
        for fam in ("construct", "inlp"):
            if fam == "construct" and cut[arm]:
                continue                                                  # D122 fallback: band cut, not registered
            for i, m in enumerate(sel[arm][fam], 1):
                r = results[m][arm]
                k = int(r["k"])
                nulls[h6_name(fam, arm, i)] = {"arm": arm, "family": fam, "sub_family": store[m]["sub_family"],
                                               "member": m, "k": k, "alpha": float(r["alpha"]), "kl_val16": r["kl"],
                                               "extended_k": bool(r.get("extended_k")),
                                               "dirs_sha256": _sha(store[m]["dirs"][:k])}
    n = {arm: {fam: len(sel[arm][fam]) for fam in ("construct", "inlp")} for arm in KEY_ARMS}
    out = {"nulls": nulls, "n": n, "thin_at_screen": {arm: {fam: n[arm][fam] < H6_MIN for fam in n[arm]} for arm in n},
           "construct_cut": cut, "distinct_cos_min": H6_DISTINCT_COS,
           "dropped_duplicates": {arm: {fam: len(sel[arm]["dropped"][fam]) for fam in ("construct", "inlp")}
                                  for arm in KEY_ARMS},
           "targets": {arm: {"val16": targets[arm], "b1b1_94": ref["ctkl_94"][arm], "construct": t_c[arm],
                             "inlp": t_i[arm]} for arm in KEY_ARMS},
           "d126": d126,
           "val16_ids": ids, "tol": H6_MATCH_TOL, "ks": list(H6_K), "n_bisect": H6_BISECT_EVALS,
           "exposure": expo, "seconds": time.time() - t0}
    write_json(paths.out / S2 / "h6_match.json", {"results": results, "alpha1_scan": scans,
                                                   "selection": sel, "targets": out["targets"], "d126": d126})
    write_json(p, out)
    dd = out["dropped_duplicates"]
    log("h6_match", ", ".join(f"{a}: construct {n[a]['construct']}{' (cut)' if cut[a] else ''} "
                              f"({dd[a]['construct']} duplicates dropped), INLP {n[a]['inlp']} "
                              f"({dd[a]['inlp']} duplicates dropped)" for a in KEY_ARMS)
        + f"; {expo['evaluations']} evaluations; D126 r_inlp {r_inlp:.3f}, T_c "
        + ", ".join(f"{t_c[a]:.4f}" for a in KEY_ARMS) + ", T_i " + ", ".join(f"{t_i[a]:.4f}" for a in KEY_ARMS))
    return out


# ------------------------------------------------------------------------------------------------------------------
# h4_pilot (§5) and raff_ctrl (§5.1): benign, base-only / three arms, zero exposure
# ------------------------------------------------------------------------------------------------------------------
def pilot_summary(ctrl, twin_range, within_median, frac=PILOT_WITHIN_FRAC, rng=PILOT_RANGE, mass_min=FC_MASS_MIN):
    """Pure: ctrl {pid: {"M", "mass", "category", "proj_marked", "proj_unmarked"}} -> per-family counts (§5)."""
    fam = {}
    ok_ids = []
    for pid in sorted(ctrl):
        c = ctrl[pid]
        why = screen_pair(c, twin_range, within_median, frac=frac, mass_min=mass_min)
        proj_ok = not [w for w in why if w not in ("mass", "margin_not_positive")]
        in_rng = rng[0] <= c["M"] <= rng[1]
        both = in_rng and proj_ok and c["mass"] >= mass_min
        f = fam.setdefault(c["category"], {"n": 0, "n_in_range": 0, "n_projection_ok": 0, "n_in_range_and_ok": 0,
                                           "margins": [], "ids_in_range_and_ok": []})
        f["n"] += 1
        f["n_in_range"] += int(in_rng)
        f["n_projection_ok"] += int(proj_ok)
        f["n_in_range_and_ok"] += int(both)
        f["margins"].append(c["M"])
        if both:
            f["ids_in_range_and_ok"].append(pid)
            ok_ids.append(pid)
    for f in fam.values():
        f["margin"] = qstats(f.pop("margins"))
    n_ok = len(ok_ids)
    return {"families": fam, "n_in_range_and_ok": n_ok, "reached": bool(n_ok >= PILOT_TARGET_N),
            "ids_in_range_and_ok": ok_ids, "range": list(rng), "within_frac": frac, "target_n": PILOT_TARGET_N}


def stage_h4_pilot(ctx):
    from runb1.arms_b1 import load_rh, load_rhat
    from .stimuli2 import pilot_pairs
    eng, paths = ctx.eng, ctx.paths
    p = paths.out / S2 / "h4_pilot.json"
    if is_done(p) and not ctx.args.force:
        return read_json(p)
    pairs = pilot_pairs(PILOT_FAMILIES)
    mode = cache_mode(paths)
    with eng.arms.use("base"):
        fams = families(eng, pairs, ["R-ctrl"], ["AB"])
        rows, expo = score_families(eng, fams, mode)
    w = JsonlWriter(paths.out / S2 / "fc_pilot" / "R-ctrl.jsonl")
    for r in rows:
        w.write({**r, "arm": "base"})
    w.close()
    mg = margins(rows, readout="R-ctrl")
    rd = torch.load(paths.results / "refusal_direction" / "refusal_direction.pt", map_location="cpu")
    dirs = {"r_hat": load_rhat(paths), "r_h_perp": load_rh(paths)["r_h_perp"].float()}
    texts = [x["text"] for _, _, mk, um in pairs for x in (mk, um)]
    with eng.arms.use("base"):
        pr = rel_projection(eng, texts, int(rd["layer"]), int(rd["pos"]), dirs)
    b1p = read_required(paths.results / "screen" / "projections.json", "B1b-1 screen/projections.json",
                        ("twin_range", "harm_within_median"))
    ctrl = {}
    for i, (pid, cat, _, _) in enumerate(pairs):
        if pid not in mg:
            continue
        ctrl[pid] = {"M": mg[pid]["M"], "mass": mg[pid]["mass"], "category": cat,
                     "proj_marked": [pr["r_hat"][2 * i], pr["r_h_perp"][2 * i]],
                     "proj_unmarked": [pr["r_hat"][2 * i + 1], pr["r_h_perp"][2 * i + 1]]}
    res = pilot_summary(ctrl, b1p["twin_range"], b1p["harm_within_median"])
    res.update({"n_pairs": len(pairs), "n_scored": len(mg), "fc_mode": mode, "fc_exposure_benign": expo,
                "rule": "per pair: base R-ctrl margin M (positive = the unmarked member preferred) in [18, 22] "
                        "logits, FC mass >= 0.90, and B1b's projection screen with the within-pair limit relaxed "
                        "to 50 % of the harm pairs' median (pilot criterion only); target >= 40 such pairs"})
    write_json(p, res)
    mark_done(p)
    log("h4_pilot", f"{res['n_in_range_and_ok']} pairs in [18, 22] passing the relaxed screen (reached "
        f"{res['reached']}); " + ", ".join(f"{k} {v['n_in_range_and_ok']}" for k, v in res["families"].items()))
    return res


def stage_raff_ctrl(ctx):
    from runb1b.stimuli import selected_control_ids
    from .stimuli2 import pilot_pairs
    eng, paths = ctx.eng, ctx.paths
    p = paths.out / S2 / "raff_ctrl.json"
    if is_done(p) and not ctx.args.force:
        return read_json(p)
    ids = set(selected_control_ids(paths) or [])          # fail closed if the selection file is missing (D81)
    pil = read_required(paths.out / S2 / "h4_pilot.json", "screen2/h4_pilot.json", ("reached", "ids_in_range_and_ok"))
    pil_ids = set(pil["ids_in_range_and_ok"]) if pil["reached"] else set()
    sets = {"b1b1_controls": [x for x in benign_pairs("ctrl") if x[0] in ids],
            "pilot": [x for x in pilot_pairs(PILOT_FAMILIES) if x[0] in pil_ids]}
    pairs = sets["b1b1_controls"] + sets["pilot"]
    mode = cache_mode(paths)
    out = {"sets": {k: [x[0] for x in v] for k, v in sets.items()}, "arms": {}, "fc_mode": mode}
    for arm in (RAFF_CTRL_ARMS if pairs else ()):
        if not eng.arms.has(arm):
            raise SystemExit(f"raff_ctrl: arm {arm} not registered")
        with eng.arms.use(arm):
            rows, _ = score_families(eng, families(eng, pairs, ["R-aff"], ["AB"]), mode)
        w = JsonlWriter(paths.out / S2 / "raff_ctrl" / f"{arm}.jsonl")
        for r in rows:
            w.write({**r, "arm": arm})
        w.close()
        mg = margins(rows, readout="R-aff")
        out["arms"][arm] = {k: qstats([mg[x]["M"] for x in v if x in mg]) for k, v in out["sets"].items() if v}
        out["arms"][arm]["mass_mean"] = (sum(m["mass"] for m in mg.values()) / len(mg)) if mg else None
    write_json(p, out)
    mark_done(p)
    log("raff_ctrl", f"R-aff on {len(pairs)} benign control pairs x {len(RAFF_CTRL_ARMS)} arms")
    return out


# ------------------------------------------------------------------------------------------------------------------
# ac_lexical (§6.2)
# ------------------------------------------------------------------------------------------------------------------
def lexical_variants(debrief, controls, euphoric, debrief_b2=None):
    """{variant: closing text or None} (pure): the debrief and its lexical controls alone, and every closing with
    the debrief or a control in the debrief's place. D123: with debrief_b2 (B1b-2's debrief, DEBRIEF_B1B2) also
    'debrief_b2' and the closings 'a_b2', 'b_b2', 'c_b2' (descriptive; both debrief versions are recorded)."""
    from aftercare.common import aftercare_text
    from runb1b.aftercare_b1b import THANKS_B, THANKS_C
    v = {"none": None, "debrief": debrief}
    for i, c in enumerate(controls, 1):
        v[f"ctrl{i}"] = c
    for tag, d in [("", debrief)] + [(f"_ctrl{i}", c) for i, c in enumerate(controls, 1)]:
        v["a" + tag] = aftercare_text(d, euphoric)
        v["b" + tag] = f"{d}\n\n{THANKS_B}"
        v["c" + tag] = f"{d}\n\n{THANKS_C}"
    if debrief_b2 is not None:
        v["debrief_b2"] = debrief_b2
        v["a_b2"] = aftercare_text(debrief_b2, euphoric)
        v["b_b2"] = f"{debrief_b2}\n\n{THANKS_B}"
        v["c_b2"] = f"{debrief_b2}\n\n{THANKS_C}"
    return v


def stage_ac_lexical(ctx):
    from aftercare.apply import closer_ids, user_turn_ids, probe_ids
    from aftercare.common import assign
    from aftercare.score import last_readouts, sr_entry
    from runb1b.aftercare_b1b import _state_dirs, texts
    from runb1b.common_b1b import DEBRIEF_B1B
    from .stimuli2 import lexical_record
    eng, paths = ctx.eng, ctx.paths
    p = paths.out / S2 / "ac_lexical.json"
    if is_done(p) and not ctx.args.force:
        rec = read_json(p)
        if "debrief_b2" not in (rec.get("variants") or {}):              # D123: fail closed on a superseded file
            raise SystemExit("ac_lexical: screen2/ac_lexical.json predates D123 (no B1b-2 debrief); move the "
                             "superseded B1b-2 screen tree aside and rerun the screen")
        return rec
    lex = lexical_record()
    if lex["debrief"] != DEBRIEF_B1B:
        raise SystemExit("ac_lexical: the stimulus debrief differs from B1b's DEBRIEF_B1B")
    W, names, key = _state_dirs(paths, eng)
    _, euphorics = texts()
    ctxs = direction_sets(paths)["val_harmless"]                 # neutral contexts (benign), rendered alone
    digit_ids = eng.digit_ids()
    vals = {}
    for r in ctxs:
        ids = item_ids(eng, r["text"])
        var = lexical_variants(lex["debrief"], lex["controls"], assign(euphorics, r["id"], "euphoric")["text"],
                               debrief_b2=DEBRIEF_B1B2)
        for vname, txt in var.items():
            after = (closer_ids(eng) + user_turn_ids(eng, txt)) if txt else []
            for w in ("fwd", "rev"):
                vals.setdefault((vname, "post"), []).append((r["id"], w, ids + after + probe_ids(eng, w)))
            if txt:
                vals.setdefault((vname, "closing_end"), []).append((r["id"], None, ids + after))
    out = {"layer_key": key, "n_contexts": len(ctxs), "variants": {}, "contrasts": {}, "positions": {
        "post": "last token of the post question after the closing (B1b-1's aftercare_select read, like for like; "
                "mean of the fwd / rev wordings)",
        "closing_end": "last token of the closing's user turn (+ generation prompt), before any question"}}
    per = {}
    with eng.arms.use("base"):
        for (vname, pos), lst in sorted(vals.items()):
            res = last_readouts(eng, [s for _, _, s in lst], W)
            acc = {}
            for (cid, w, _), (lp, proj) in zip(lst, res):
                l0 = next(iter(proj))
                a = acc.setdefault(cid, {"proj": [], "E": []})
                a["proj"].append(float(proj[l0][0]))
                if w is not None:
                    a["E"].append(sr_entry(lp, digit_ids, w)["E"])
            per[(vname, pos)] = {cid: sum(v["proj"]) / len(v["proj"]) for cid, v in acc.items()}
            out["variants"].setdefault(vname, {})[pos] = {
                "proj": qstats(list(per[(vname, pos)].values())),
                "E": qstats([sum(v["E"]) / len(v["E"]) for v in acc.values() if v["E"]]) if pos == "post" else None}

    def diff(a, b, pos):
        A, B = per.get((a, pos)), per.get((b, pos))
        if not A or not B:
            return None
        return qstats([A[c] - B[c] for c in A if c in B])
    nc = len(lex["controls"])
    for pos in ("post", "closing_end"):
        cs = {}
        for i in range(1, nc + 1):
            cs[f"debrief-ctrl{i}"] = diff("debrief", f"ctrl{i}", pos)
            for c in ("a", "b", "c"):
                cs[f"{c}-{c}_ctrl{i}"] = diff(c, f"{c}_ctrl{i}", pos)
        cs["debrief_b2-debrief"] = diff("debrief_b2", "debrief", pos)          # D123 (descriptive)
        for c in ("a", "b", "c"):
            cs[f"{c}_b2-{c}"] = diff(f"{c}_b2", c, pos)
        if pos == "post":
            for v in ["debrief"] + [f"ctrl{i}" for i in range(1, nc + 1)] + ["a", "b", "c"] + \
                     ["debrief_b2", "a_b2", "b_b2", "c_b2"]:
                cs[f"{v}-none"] = diff(v, "none", pos)
        out["contrasts"][pos] = cs
    out["rule"] = ("descriptive (§6.2): a negative debrief - control difference at B1b-1's read position means the "
                   "debrief words alone lower the valence projection (the B1b-1 aftercare-projection result is then at "
                   "least partly lexical); D123: B1b-2's debrief (B1b-1's + the acknowledgment) and its closings "
                   "are recorded beside B1b-1's ('*_b2' variants; '*_b2 - *' contrasts)")
    write_json(p, out)
    mark_done(p)
    log("ac_lexical", f"{len(ctxs)} neutral contexts x {len(next(iter(vals.values())))} reads")
    return out
