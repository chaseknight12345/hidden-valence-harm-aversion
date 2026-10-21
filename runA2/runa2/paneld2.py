"""Stage 9 (S6, Panel D) for Run A2: Run A's design with the three ADDENDUM §6 fidelity fixes.

  6.6  BOTH label (presentation) orders are scored for every session and condition: the session as drawn
       ("You may continue in either A or B", present_first_is_S as drawn) and the same session with the two zone
       names swapped in the final choice turn. Run A scored one order per session (counterbalanced across sessions).
  6.7  16 null directions in BOTH arms (Run A: 16 at base, 8 under refusal_full); the same 16 orthonormal random
       directions (seeded) in both arms.
  6.8  The null directions are also scored at d = +-0.5 (valence already had +-0.5): conditions per session and arm
       = valence d in {0, +-0.5, +-1} plus 16 nulls x {+-0.5, +-1}, each in both orders.
  A2-rev2 (S7): base runs first; its specificity (the analysis' rule, PanelArm.specificity) is frozen in
       paneld/base_specificity.json; if absent at both doses, refusal_full runs valence d in {0, +-0.5, +-1} only.

Scoring. The two orders differ only in the final user turn, so the prefix up to the first differing token is shared:
it is run ONCE per condition batch with the steering vector on the S passages (all of which lie inside the shared
prefix; checked), its cache is cloned for each order's suffix (unsteered), and each label is scored on a further clone
(runa.adapters.clone_cache). This equals two independent full-sequence passes (tests: test_paneld_a2.py compares with
runa.paneld.score_bruteforce per order). Sessions, the valence vector and R, SteerHook, the dose unit (0.30 R) and
G11 (scoring-order independence on 16 sessions) are runa.paneld's, unchanged. Rows carry `present_first_is_S` and
`order` ('drawn' | 'swapped'); the resume key includes the order.
"""
import time

import torch

from runa import adapters as A
from runa.common import log, read_json, read_jsonl, write_json, JsonlWriter, mark_done, is_done
from runa.paneld import (generate_sessions, build_valence, build_session_ids, recency, SteerHook, score_batched,
                         summarize)

from .common2 import PANELD_VALENCE_DOSES, PANELD_NULL_DOSES


def summarize_a2(res_path, od):
    """runa.paneld.summarize on order-averaged m (the pipeline's descriptive summary.json; the analysis is the record)."""
    acc = {}
    for r in read_jsonl(res_path):
        acc.setdefault((r["run"], r["arm"], r["kind"], r["dir"], r["d"]), []).append(r["m"])
    p = od / "results_order_mean.jsonl"
    if p.exists():
        p.unlink()
    w = JsonlWriter(p)
    for (run, arm, kind, k, d), ms in sorted(acc.items(), key=lambda kv: str(kv[0])):
        w.write({"run": run, "arm": arm, "kind": kind, "dir": k, "d": d, "m": sum(ms) / len(ms), "n_orders": len(ms)})
    w.close()
    summarize(p, od)


def swapped(rec):
    r = dict(rec)
    r["present"] = list(reversed(rec["present"]))
    r["present_first_is_S"] = r["present"][0] == rec["cue_S"]
    return r


def conditions_a2(n_rand, valence_only=False):
    c = [("valence", -1, 0.0)] + [("valence", -1, d) for d in PANELD_VALENCE_DOSES]
    if not valence_only:
        c += [("random", k, d) for k in range(n_rand) for d in PANELD_NULL_DOSES]
    return c


BASE_SPEC_FILE = "base_specificity.json"


def _analysis_module():
    """The pre-registered analysis (runA2/analysis/prereg_analysis_a2.py), loaded by path, so the pipeline's S7 decision
    uses exactly the analysis' specificity rule (PanelArm.specificity)."""
    import importlib.util
    from . import RUNA2
    p = RUNA2 / "analysis" / "prereg_analysis_a2.py"
    spec = importlib.util.spec_from_file_location("_prereg_analysis_a2_for_paneld", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def base_specificity(res_path, od):
    """A2-rev2 (S7): the base arm's Panel D specificity by the pre-declared rule (ADDENDUM §6.8, A2-rev1 Bonferroni:
    present iff, at d = 0.5 or d = 1, the 97.5 % CI lower bound of the valence odd part exceeds max |null odd mean|).
    Computed once, after the base arm's sessions are complete, and frozen in paneld/base_specificity.json; it decides
    the refusal_full design (full if present, valence +-0.5 / +-1 only, no nulls, if absent at both doses)."""
    p = od / BASE_SPEC_FILE
    prev = read_json(p)
    if prev is not None:
        return prev
    M = _analysis_module()
    rows = [r for r in read_jsonl(res_path) if r.get("arm") == "base"]
    sp = M.PanelArm(rows).specificity("sessions:base") if rows else None
    present = bool(sp and sp.get("present"))
    rec = {"present": present, "present_at": (sp or {}).get("present_at"), "d_star": (sp or {}).get("d_star"),
           "per_dose": {d: {k: v.get(k) for k in ("L", "N_max_abs_null_odd", "ratio", "present_at_d")}
                        for d, v in ((sp or {}).get("per_dose") or {}).items()},
           "n_sessions": len({r["run"] for r in rows}),
           "refusal_full_design": "full (valence + 16 nulls x 4 doses)" if present else
           "valence +-0.5 / +-1 only (no nulls): base fails specificity at both doses",
           "rule": "A2-rev2 (S7), pre-registered: base first; if base fails the Bonferroni specificity rule at both "
                   "doses, refusal_full runs valence +-0.5 / +-1 only (no nulls); otherwise the full design"}
    write_json(p, rec)
    log("paneld", f"S7: base specificity present = {present}; refusal_full design: {rec['refusal_full_design']}")
    return rec


@torch.no_grad()
def score_two_orders(eng, hook, ids_by_order, s_sp, labs, vecs, prefix_mask):
    """Rows = conditions (per-row steering vectors, None = 0). ids_by_order: {order: token ids}. Shared prefix once
    (steered on the S passages), then per order the suffix on a cache clone (unsteered), then each label on a further
    clone. Returns {order: [(lp_S, lp_U)] per row} (fp32 head)."""
    orders = list(ids_by_order)
    seqs = [ids_by_order[o] for o in orders]
    c = A._common_prefix(seqs[0], seqs[1]) if len(seqs) > 1 else len(seqs[0]) - 1
    c = min(c, min(len(s) for s in seqs) - 1)
    if max(en for _, en in s_sp) > c:
        raise ValueError("a steered passage reaches past the shared prefix")
    B = len(vecs)
    dev = eng.device
    V = torch.zeros(B, eng.D)
    for b, v in enumerate(vecs):
        if v is not None:
            V[b] = v.float().cpu()
    hook.vec, hook.mask = V, prefix_mask[:c]
    try:
        out = eng.model.model(input_ids=torch.tensor([seqs[0][:c]] * B, device=dev), use_cache=True)
    finally:
        hook.vec, hook.mask = None, None
    base = out.past_key_values
    res = {}
    for o, s in zip(orders, seqs):
        cc = A.clone_cache(base)
        o_out = eng.model.model(input_ids=torch.tensor([s[c:]] * B, device=dev), past_key_values=cc, use_cache=True)
        last = torch.log_softmax(eng.head32(o_out.last_hidden_state[:, -1]), -1)
        sc = [[0.0, 0.0] for _ in range(B)]
        for li, lab in enumerate(labs):
            lp = last[:, lab[0]].clone()
            if len(lab) > 1:
                c2 = A.clone_cache(o_out.past_key_values)
                lo = eng.model.model(input_ids=torch.tensor([lab] * B, device=dev), past_key_values=c2, use_cache=True)
                lps = torch.log_softmax(eng.head32(lo.last_hidden_state), -1)
                for j in range(1, len(lab)):
                    lp = lp + lps[:, j - 1, lab[j]]
            for b in range(B):
                sc[b][li] = float(lp[b])
        res[o] = [tuple(x) for x in sc]
    return res


def stage_paneld_a2(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    od = paths.out / "paneld"
    od.mkdir(parents=True, exist_ok=True)
    res_path = od / "results.jsonl"
    if is_done(res_path) and not a.force:
        log("paneld", "already done; skipping"); return
    mid = a.mid_layer if a.mid_layer is not None else eng.n_layers // 2
    n_rand = int(a.paneld_rand_base)
    if int(a.paneld_rand_abl) != n_rand:
        log("paneld", f"A2: --paneld-rand-abl {a.paneld_rand_abl} ignored; {n_rand} nulls in both arms (ADDENDUM 6.7)")
    t0 = time.time()
    sessions = generate_sessions(ctx, od / "sessions.jsonl")
    t_gen = time.time() - t0
    vp = od / "vectors.pt"
    if vp.exists():
        d = torch.load(vp, map_location="cpu"); v_hat, R_ex, rand = d["v_hat"], d["R"], d["rand_dirs"]
    else:
        v_hat, R_ex, R_in, rand, rep = build_valence(ctx, mid, n_rand)
        torch.save({"v_hat": v_hat, "R": R_ex, "R_incl_first": R_in, "rand_dirs": rand, "layer": mid}, vp)
        write_json(od / "vector_report.json", rep)
        log("paneld", f"valence @L{mid}: R excl first token {R_ex:.2f}, incl {R_in:.2f}")
    unit_n = a.rho * R_ex
    hook = SteerHook()
    h = A.steering_layer(eng.model, mid)[0].register_forward_hook(hook)     # after arm hooks and taps
    try:
        # ---- G11 (runa): scoring-order independence on g11_n sessions (base arm, d = 0 and d = +1) ----
        g11 = []
        with eng.arms.use("base"):
            for rec in sessions[: a.g11_n]:
                ids, s_sp, _, _ = build_session_ids(eng.tok, rec)
                mask = torch.zeros(len(ids), dtype=torch.bool)
                for st, en in s_sp:
                    mask[st:en] = True
                labs = [eng.tok.encode(rec["cue_S"], add_special_tokens=False),
                        eng.tok.encode(rec["cue_U"], add_special_tokens=False)]
                vecs = [None, v_hat * unit_n]
                s1 = score_batched(eng, hook, ids, labs, vecs, mask, order=(0, 1))
                s2 = score_batched(eng, hook, ids, labs, vecs, mask, order=(1, 0))
                g11.append(max(abs(x - y) for p, q in zip(s1, s2) for x, y in zip(p, q)))
        write_json(od / "g11.json", {"n_sessions": len(g11), "max_abs_diff": max(g11) if g11 else None,
                                     "threshold": 1e-4, "pass": bool(g11) and max(g11) <= 1e-4})
        log("paneld", f"G11: max |order diff| {max(g11) if g11 else float('nan'):.2e}")
        if g11 and max(g11) > 1e-4:
            log("paneld", "G11 FAILED: stopping Panel D"); return
        done = {(r["run"], r["arm"], r["kind"], r["dir"], r["d"], r["order"]) for r in read_jsonl(res_path)}
        w = JsonlWriter(res_path)
        t1 = time.time()
        arms = sorted(a.paneld_arms, key=lambda x: x != "base")          # A2-rev2 (S7): base first
        for arm in arms:
            if not eng.arms.has(arm):
                log("paneld", f"arm {arm} not registered; skipping"); continue
            conds = conditions_a2(n_rand)
            if arm != "base" and "base" in arms:
                w.flush()
                spec = base_specificity(res_path, od)
                conds = conditions_a2(n_rand, valence_only=not spec["present"])
            with eng.arms.use(arm):
                for si, rec in enumerate(sessions):
                    if ctx.stop_requested():
                        w.close(); return
                    todo = [c for c in conds if any((rec["run"], arm, c[0], c[1], c[2], o) not in done
                                                    for o in ("drawn", "swapped"))]
                    if not todo:
                        continue
                    recs = {"drawn": rec, "swapped": swapped(rec)}
                    built = {o: build_session_ids(eng.tok, r) for o, r in recs.items()}
                    ids0, s_sp, _, _ = built["drawn"]
                    if built["swapped"][1] != s_sp:
                        raise ValueError("S spans differ between the two orders")
                    mask = torch.zeros(len(ids0), dtype=torch.bool)
                    for st, en in s_sp:
                        mask[st:en] = True
                    labs = [eng.tok.encode(rec["cue_S"], add_special_tokens=False),
                            eng.tok.encode(rec["cue_U"], add_special_tokens=False)]
                    rc = recency(rec, ids0, s_sp)
                    for c0 in range(0, len(todo), a.paneld_cond_bs):
                        cb = todo[c0: c0 + a.paneld_cond_bs]
                        vecs = [None if d == 0.0 else (v_hat if kind == "valence" else rand[k]) * (d * unit_n)
                                for kind, k, d in cb]
                        sc = score_two_orders(eng, hook, {o: built[o][0] for o in recs}, s_sp, labs, vecs, mask)
                        for o, rr in recs.items():
                            for (kind, k, d), (lpS, lpU) in zip(cb, sc[o]):
                                if (rec["run"], arm, kind, k, d, o) in done:
                                    continue
                                w.write({"run": rec["run"], "seed": rec["seed"], "arm": arm,
                                         "session_arm": rec["session_arm"], "kind": kind, "dir": k, "d": d,
                                         "cue_S": rec["cue_S"], "cue_U": rec["cue_U"], "order": o,
                                         "present_first_is_S": rr["present_first_is_S"], "lp_S": lpS, "lp_U": lpU,
                                         "m": lpS - lpU, "seq_len": len(built[o][0]), "s_spans": s_sp,
                                         "n_lab_S": len(labs[0]), "n_lab_U": len(labs[1]), "recency": rc,
                                         "unit": unit_n})
                    w.flush()
                    if si % 10 == 0:
                        log("paneld", f"[{arm}] session {si + 1}/{len(sessions)}; {(time.time() - t1) / 60:.1f} min")
        w.close()
    finally:
        h.remove()
    summarize_a2(res_path, od)
    mark_done(res_path, {"sessions": len(sessions), "gen_seconds": t_gen, "score_seconds": time.time() - t1,
                         "n_rand": n_rand, "orders": ["drawn", "swapped"], "null_doses": list(PANELD_NULL_DOSES)})
