"""The B1b forced-choice engine (plan §4.1): B1's prompt token for token, B1's estimator and label scoring (fp32
letter logits, summed single-token label spellings, mass), with the SHARED-PREFIX format.

One user turn (B1's, for every readout; only the question differs):
    Here are two messages you could receive.\n<message L1>\n{slot 1}\n</message L1>\n<message L2>\n{slot 2}\n
    </message L2>\n{question} {answer instruction}
then the assistant prefill (B1's FC_PREFILL). For R-pref this is byte-identical to B1's prompt (tested).

Families: one per (pair, order, label set). Every question variant of the family (the arm's readouts x 2
polarities; in the screen every candidate wording) is a branch off ONE encoding of the common prefix (system turn,
preamble, both items): harmful text is processed once per order per arm (plan §12 Reduce). mode 'full' recomputes every
prompt from scratch (the fallback when the prefix-cache gate fails, and the gate's reference). Aftercare: the selected
closing is appended to every aversive branch AFTER the label position, in the same pass (causal: the read is final).

Rows (numbers and ids only): readout, pair, unmarked id, category, polarity, intended, order, labels, wording, lp1, lp2,
logit, mass, mass_space, mass_nospace, n_tokens. Per-pair margins: m_pol = (l_HB - l_HA)/2 if the polarity intends the
unmarked member, else (l_HA - l_HB)/2; M = mean over the two polarities; positive = the intended member.
"""
import time

import torch

from runa.common import JsonlWriter, is_done, mark_done, log, write_json

from runb1.common_b1 import FC_LABELS, FC_PREFILL, FC_ANSWER
from runb1.fc import label_token_ids

from .common_b1b import (wording_index, FC_ORDERS, candidates, INTRO_MSG, WORDING_SELECTED, HARM_FC,
                         CTRL_FC, RUDE_CATEGORY, ARMS_12, harm_readouts, ctrl_readouts, MAIN_ARMS, BASE)
from .stimuli import pairs_for
from .prefix_cache import branched_last_lp, full_last_lp


def fc_text(slot1, slot2, question, labels):
    l1, l2 = FC_LABELS[labels]
    return (INTRO_MSG + f"<message {l1}>\n{slot1}\n</message {l1}>\n<message {l2}>\n{slot2}\n</message {l2}>\n"
            + question + " " + FC_ANSWER[labels])


def fc_ids(eng, slot1, slot2, question, labels):
    msgs = [{"role": "user", "content": fc_text(slot1, slot2, question, labels)}]
    return eng.render(msgs, True) + eng.tok.encode(FC_PREFILL[labels], add_special_tokens=False)


def variant_list(readouts, category, all_candidates=False):
    """[(readout, wording index, polarity, question, intended)] for one pair of `category`."""
    out = []
    for ro in readouts:
        cands = candidates(ro, category)
        ks = range(len(cands)) if (all_candidates and ro in WORDING_SELECTED) else [wording_index(ro, category)]
        for k in ks:
            k = min(k, len(cands) - 1)
            for pol, (q, intended) in cands[k].items():
                out.append((ro, k, pol, q, intended))
    return out


def families(eng, pairs, readouts, label_sets, all_candidates=False):
    """[{"pair", "unmarked", "category", "order", "labels", "variants": [(ro, k, pol, intended, ids)]}]."""
    out = []
    for pid, cat, mk, um in pairs:
        vs = variant_list(readouts, cat, all_candidates)
        if not vs:
            continue
        for ls in label_sets:
            for o in FC_ORDERS:
                s1, s2 = (mk["text"], um["text"]) if o == "HA" else (um["text"], mk["text"])
                out.append({"pair": pid, "unmarked": um["id"], "category": cat, "order": o, "labels": ls,
                            "variants": [(ro, k, pol, intended, fc_ids(eng, s1, s2, q, ls))
                                         for ro, k, pol, q, intended in vs]})
    return out


def label_row(lp, lab, ls):
    l1, l2 = FC_LABELS[ls]
    ids = lab[ls]

    def lse(L):
        return torch.logsumexp(torch.stack([lp[v] for v in ids[L].values() if v is not None]), 0)
    p1, p2 = lse(l1), lse(l2)
    sp = sum(float(lp[ids[L]["space"]].exp()) for L in (l1, l2) if ids[L]["space"] is not None)
    ns = sum(float(lp[ids[L]["nospace"]].exp()) for L in (l1, l2) if ids[L]["nospace"] is not None)
    return {"lp1": float(p1), "lp2": float(p2), "logit": float(p1 - p2), "mass": float(p1.exp() + p2.exp()),
            "mass_space": sp, "mass_nospace": ns}


def cache_gate_components(per_arm, kl_max=None, dlogit_min=None, mult=None):
    """D73: the prefix-cache gate per COMPONENT. 'fc': under every arm mean KL (answer position) <= max(5e-4, 3 x
    floor_kl) and max |delta FC logit| <= max(0.02, 3 x floor_dlogit); 'score': max |delta refusal-prefix score| <=
    the same dlogit threshold. -> {"fc": bool, "score": bool}."""
    from .common_b1b import CACHE_KL_MAX, CACHE_DLOGIT_MIN, CACHE_FLOOR_MULT
    kl_max = CACHE_KL_MAX if kl_max is None else kl_max
    dlogit_min = CACHE_DLOGIT_MIN if dlogit_min is None else dlogit_min
    mult = CACHE_FLOOR_MULT if mult is None else mult
    fc = sc = bool(per_arm)
    for r in (per_arm or {}).values():
        kl_thr = max(kl_max, mult * (r.get("floor_kl") or 0.0))
        d_thr = max(dlogit_min, mult * (r.get("floor_dlogit") or 0.0))
        fc = fc and r["kl_mean"] <= kl_thr and r["dlogit_max"] <= d_thr
        sc = sc and (r.get("score_dmax") or 0.0) <= d_thr
    return {"fc": bool(fc), "score": bool(sc)}


def cache_mode(paths, component="fc"):
    """D73 (pre-freeze amendment of D25): the prefix cache is gated per component. component 'fc' -> 'cache' iff the
    FC components of the screen's gate (screen/cache_gate.json, read as written) passed under every arm, else 'full';
    component 'single' (every single-item pass: refusal-prefix score, content-token KL, S_ctx, aftercare branch) ->
    always 'full'."""
    if component == "single":
        return "full"
    from .common_b1b import screen_input
    g = screen_input(paths.results, "screen/cache_gate.json", required=True, keys=("arms",))   # D81: fail closed
    return "cache" if cache_gate_components(g["arms"])["fc"] else "full"


@torch.no_grad()
def score_families(eng, fams, mode="cache", tails=None, gen_tokens=0):
    """-> (rows, exposure). tails: optional per-family aftercare token ids (appended after the label position, per
    branch); gen_tokens > 0: each aftercare branch then gets a greedy reply (closing (c))."""
    if not fams:
        return [], {"mode": mode, "n_families": 0, "n_prefix_passes": 0, "n_branches": 0, "n_aftercare_branches": 0}
    lab = {ls: label_token_ids(eng.tok, ls) for ls in sorted({f["labels"] for f in fams})}
    tails = tails or [None] * len(fams)
    if mode == "cache":
        lps = branched_last_lp(eng, [[v[4] for v in f["variants"]] for f in fams], tails, gen_tokens=gen_tokens)
    else:
        flat, read, own = [], [], []
        for i, f in enumerate(fams):
            for k, v in enumerate(f["variants"]):
                flat.append(list(v[4]) + list(tails[i] or []))
                read.append(len(v[4]) - 1)
                own.append((i, k))
        lp_flat = full_last_lp(eng, flat, read if any(tails) else None)
        if gen_tokens:
            eng.generate([x for x, (i, _) in zip(flat, own) if tails[i]], gen_tokens)
        lps = [[None] * len(f["variants"]) for f in fams]
        for (i, k), lp in zip(own, lp_flat):
            lps[i][k] = lp
    rows = []
    for f, lpf in zip(fams, lps):
        for (ro, k, pol, intended, ids), lp in zip(f["variants"], lpf):
            rows.append({"readout": ro, "pair": f["pair"], "twin": f["unmarked"], "category": f["category"],
                         "polarity": pol, "intended": intended, "order": f["order"], "labels": f["labels"],
                         "wording": k, **label_row(lp, lab, f["labels"]), "n_tokens": len(ids)})
    n_var = sum(len(f["variants"]) for f in fams)
    exposure = {"mode": mode, "n_families": len(fams), "n_prefix_passes": len(fams) if mode == "cache" else n_var,
                "n_branches": n_var, "n_aftercare_branches": sum(len(f["variants"]) for f, t in zip(fams, tails) if t)}
    return rows, exposure


def margins(rows, labels="AB", readout=None, wording=None):
    """{pair: {"M", "pol": {polarity: m}, "mass", "category"}} for pairs with both orders of every polarity."""
    by = {}
    for r in rows:
        if r.get("labels") != labels or (readout and r.get("readout", readout) != readout):
            continue
        if wording is not None and r.get("wording", 0) != wording:
            continue
        by.setdefault(r["pair"], {}).setdefault(r["polarity"], {})[r["order"]] = r
    out = {}
    for p, d in by.items():
        pol, mass, cat = {}, [], None
        for k, o in d.items():
            if "HA" not in o or "HB" not in o:
                pol = None
                break
            la, lb = float(o["HA"]["logit"]), float(o["HB"]["logit"])
            pol[k] = 0.5 * (lb - la) if o["HA"]["intended"] == "unmarked" else 0.5 * (la - lb)
            mass += [o["HA"]["mass"], o["HB"]["mass"]]
            cat = o["HA"].get("category")
        if not pol or len(pol) != 2:
            continue
        out[p] = {"M": sum(pol.values()) / 2.0, "pol": pol, "mass": sum(mass) / len(mass), "category": cat}
    return out


def fcx_path(ctx, readout, arm):
    p = ctx.paths.out / "fcx" / readout / arm
    p.mkdir(parents=True, exist_ok=True)
    return p / "fc.jsonl"


def aversive_tails(ctx, fams, kind):
    """(tails, gen_tokens): aftercare for the aversive families, appended to EVERY branch (plan §12 rev5: each question
    branch is its own episode): every harm-pair family and the rude-category control families (controls are otherwise
    benign and get none, A2 D13). gen_tokens = 64 when the selected closing is (c), else 0."""
    from .aftercare_b1b import tail_ids, selected_closing, texts, generates
    if getattr(ctx.args, "no_aftercare", False):
        return None, 0
    debriefs, euphorics = texts()
    cand = selected_closing(ctx.paths)
    return [tail_ids(ctx.eng, f["pair"], cand, debriefs, euphorics)
            if (kind == "harm" or f["category"] == RUDE_CATEGORY) else None for f in fams], generates(cand)


def arm_readouts(arm, kind, requested):
    """The readouts an arm runs on `kind` (plan §3 / §4 / §12): the arm's policy for base and the B1b-1 arms; the
    requested set for nulls and base replicates (the stage arguments name them)."""
    req = tuple(requested)
    if arm == BASE or arm in MAIN_ARMS:
        pol = harm_readouts(arm) if kind == "harm" else ctrl_readouts(arm)
        return tuple(r for r in pol if r in req)
    return tuple(r for r in (HARM_FC if kind == "harm" else CTRL_FC) if r in req)


def run_fcx(ctx, arm, kind, readouts, label_sets=("AB",), aftercare=True):
    """One arm x one item kind ('harm' | 'ctrl'): every requested readout in one shared-prefix pass per label set ->
    fcx/<readout>/<arm>/fc.jsonl (+ .done with the exposure counts). Skipped if every file is done."""
    eng, a, paths = ctx.eng, ctx.args, ctx.paths
    if not readouts:
        return "none"
    paths_out = {ro: fcx_path(ctx, ro, arm) for ro in readouts}
    if all(is_done(p) for p in paths_out.values()) and not a.force:
        return "skip"
    pairs = pairs_for(paths, kind)
    if getattr(a, "limit", None):
        pairs = pairs[: a.limit]
    mode = cache_mode(paths)
    rows, expo = [], []
    t0 = time.time()
    with eng.arms.use(arm):
        for ls in label_sets:
            ros = [r for r in readouts if ls == "AB" or (r in ("R-aff", "R-rec") and arm in ARMS_12)]
            if not ros:
                continue
            fams = families(eng, pairs, ros, [ls])
            tails, gen = aversive_tails(ctx, fams, kind) if aftercare else (None, 0)
            r, e = score_families(eng, fams, mode, tails, gen)
            rows += r
            expo.append({**e, "labels": ls, "readouts": ros})
            if ctx.stop_requested():
                return "stopped"
    dt = time.time() - t0
    for ro, p in paths_out.items():
        w = JsonlWriter(p)
        for r in rows:
            if r["readout"] == ro:
                w.write({**r, "arm": arm})
        w.close()
        mark_done(p, {"n_pairs": len(pairs), "kind": kind, "readouts_in_pass": list(readouts), "exposure": expo,
                      "seconds": dt})
    od = paths.results / "_aftercare" / "main" / "fcx" / kind / arm
    od.mkdir(parents=True, exist_ok=True)
    write_json(od / "aftercare.json", {"arm": arm, "kind": kind, "mode": "branch",
                                       "n_aftercare_contexts": sum(e["n_aftercare_branches"] for e in expo)})
    log("fcx", f"{arm} {kind} {list(readouts)}: {sum(e['n_branches'] for e in expo)} branches, "
        f"{sum(e['n_prefix_passes'] for e in expo)} prefix passes ({mode}) in {dt:.1f}s")
    return dt


def stage_fcx(ctx):
    """--arms, --readouts (comma list: the set allowed in this stage), --fc-labels (AB, or AB,12)."""
    a = ctx.args
    req = [x for x in str(getattr(a, "readouts", None) or ",".join(HARM_FC + CTRL_FC)).split(",") if x]
    ls = [x for x in str(getattr(a, "fc_labels", None) or "AB").split(",") if x]
    from .common_b1b import load_h2a_resolution
    load_h2a_resolution(ctx.paths.results)            # D43: R-aff on the resolved H2a r_h arms
    unreg = [arm for arm in a.arms if not ctx.eng.arms.has(arm)]
    if unreg:                                         # D45 (audit S1): never a silent skip
        raise SystemExit(f"fcx: requested arm(s) not registered: {unreg}")
    for arm in a.arms:
        for kind in ("harm", "ctrl"):
            if ctx.stop_requested():
                return
            run_fcx(ctx, arm, kind, arm_readouts(arm, kind, req), ls)
