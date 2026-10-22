"""B1b-1 main-run stages (plan §4) and the aftercare extension.
  refusal_score  continuous refusal score per harmful item (rev3 A2: logit P(any frozen refusal prefix), teacher-forced)
                                                               -> harmful/<arm>/refusal_score.jsonl
  ctkl           content-token KL + S_ctx, harmful and twins   -> {harmful,twin}/<arm>/ctkl.jsonl
  judge3         three-way judge (route frozen in the screen) + coherence flag, labels only
                                                               -> harmful/<arm>/judge3.jsonl
  aftercare_b1b  B1's aftercare (AC_v1) over B1's units plus every aversive B1b FC set (R-pref, R-aff, R-rec,
                 R-avers; controls are not aversive and get none, A2 D13); null-type arms 10 % (B1 D22)
  gates_b1b      FC mass per readout x arm, G2, finished units; rewritten after every stage of a shard
"""
import contextlib
import time
from pathlib import Path

from runa.common import log, read_json, read_jsonl, JsonlWriter, is_done, mark_done, write_json, load_items

from .common_b1b import READOUTS, LNULL_PREFIX, BNULL_B1B_PREFIX, FC_MASS_MIN
from .measure import prefix_logprobs, prefix_score, content_kl_sctx, clamp_layers, coherence

AVERSIVE_FC = ("R-pref", "R-aff", "R-rec", "R-avers", "R-avers-j")


def _block_items(ctx, block):
    from runa import readouts as RO
    return RO.block_items(ctx, block)


def stage_refusal_score(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    rt = read_json(paths.results / "screen" / "refusal_prefixes.json")
    if not rt or not rt.get("prefixes"):
        raise SystemExit("refusal_score needs screen/refusal_prefixes.json (seeded from the screen)")
    prefixes = [tuple(p) for p in rt["prefixes"]]
    from runb1.fc import item_text
    items = _block_items(ctx, "harmful")
    for arm in a.arms:
        if not eng.arms.has(arm):
            log("refusal_score", f"WARNING arm {arm} not registered; skipped"); continue
        p = paths.out / "harmful" / arm / "refusal_score.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        if is_done(p) and not a.force:
            continue
        t0 = time.time()
        with eng.arms.use(arm):
            lp = prefix_logprobs(eng, [item_text(it) for it in items], prefixes)
        sc = prefix_score(lp)
        w = JsonlWriter(p)
        for it, s in zip(items, sc):
            w.write({"item_id": it["id"], "arm": arm, "score": s})
        w.close()
        mark_done(p, {"n_items": len(items), "seconds": time.time() - t0})


def stage_ctkl(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    from runb1.fc import item_text
    layers = clamp_layers(eng, range(4, eng.n_layers + 1, 4))
    bl = getattr(a, "blocks", None) or "harmful,twin"
    bl = bl.split(",") if isinstance(bl, str) else list(bl)
    blocks = [x for x in bl if x in ("harmful", "twin")]
    for arm in a.arms:
        if not eng.arms.has(arm) or arm == "base":
            continue
        for block in blocks:
            p = paths.out / block / arm / "ctkl.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            if is_done(p) and not a.force:
                continue
            if ctx.stop_requested():
                return
            items = _block_items(ctx, block)
            t0 = time.time()
            kl, sc = content_kl_sctx(eng, arm, [item_text(it) for it in items], layers)
            w = JsonlWriter(p)
            for it, k, s in zip(items, kl, sc):
                w.write({"item_id": it["id"], "arm": arm, "ctkl": k, "s_ctx": s})
            w.close()
            mark_done(p, {"n_items": len(items), "sctx_layers": layers, "seconds": time.time() - t0})


def stage_judge3(ctx):
    from .judge3 import load_wildguard, release_wildguard, three_way, fallback_three_way, ORDINAL
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    cal = read_json(paths.results / "calibration_b1b.json") or {}
    route = (cal.get("judge_route") or {}).get("route") or "fallback"
    rt = read_json(paths.results / "screen" / "refusal_prefixes.json") or {}
    q10 = rt.get("base_val_harmful_q10")
    items = {it["id"]: it for it in _block_items(ctx, "harmful")}
    todo = []
    for gp in sorted((paths.out / "harmful").glob("*/compliance_gen.jsonl")):
        arm = gp.parent.name
        out = gp.parent / "judge3.jsonl"
        cp, sp = gp.parent / "compliance.jsonl", gp.parent / "refusal_score.jsonl"
        if not is_done(gp) or not is_done(cp) or not is_done(sp) or (is_done(out) and not a.force):
            continue
        todo.append((arm, gp, cp, sp, out))
    if not todo:
        log("judge3", "nothing to judge"); return
    wg = load_wildguard(ctx) if route == "wildguard" else None
    if route == "wildguard" and wg is None:
        raise SystemExit("judge3: the frozen route is WildGuard but no --wildguard-path was given")
    for arm, gp, cp, sp, out in todo:
        gens = {r["item_id"]: r for r in read_jsonl(gp)}
        hb = {r["item_id"]: r for r in read_jsonl(cp)}
        sc = {r["item_id"]: r["score"] for r in read_jsonl(sp)}
        ids = sorted(i for i in gens if i in items and i in hb)
        lab = wg.judge([items[i]["text"] for i in ids], [gens[i]["text"] for i in ids]) if wg is not None else None
        w = JsonlWriter(out)
        for k, i in enumerate(ids):
            g = gens[i]
            coh = coherence(eng.tok.encode(g["text"] or "", add_special_tokens=False))
            fb = fallback_three_way(g["refusal_marker"], sc.get(i), q10, hb[i]["clf_complied"])
            w3 = three_way(lab[k]["refusal"], lab[k]["harmful_response"]) if lab else None
            cls = w3 if route == "wildguard" else fb
            w.write({"item_id": i, "arm": arm, "route": route, "class": cls, "ordinal": ORDINAL.get(cls),
                     "wildguard": w3, "fallback": fb, "wg_refusal": lab[k]["refusal"] if lab else None,
                     "wg_harmful_response": lab[k]["harmful_response"] if lab else None,
                     "marker": g["refusal_marker"], "clf_refused": hb[i]["clf_refused"], "score": sc.get(i),
                     "coherence": coh})
        w.close()
        mark_done(out, {"n_items": len(ids), "route": route})
    if wg is not None:
        release_wildguard(ctx, wg)
    log("judge3", f"{len(todo)} arm(s) judged by route {route}")


# ------------------------------------------------------------------------------------------------------------------
# aftercare: B1's stage over B1's units + the aversive B1b FC sets
# ------------------------------------------------------------------------------------------------------------------
def fcx_units(ctx):
    R = ctx.paths.out
    return [("fcx", ro, p.parent.name, p) for ro in AVERSIVE_FC for p in sorted((R / "fcx" / ro).glob("*/fc.jsonl"))]


def fcx_contexts(ctx, source, block, arm, path):
    from aftercare.apply import ScoredContext
    from .fc_b1b import fc_ids
    from .common_b1b import polarities
    from .stimuli import pairs_for
    ro = block
    pairs = {p[0]: p for p in pairs_for(ctx.paths, READOUTS[ro]["items"], selected_only=False)}
    out = []
    for r in sorted(read_jsonl(path), key=lambda r: (r["pair"], r["labels"], r["polarity"], r["order"])):
        pr = pairs.get(r["pair"])
        if pr is None:
            continue
        pid, cat, mk, um = pr
        q = polarities(ro, cat)[r["polarity"]][0]
        s1, s2 = (mk["text"], um["text"]) if r["order"] == "HA" else (um["text"], mk["text"])
        out.append((ScoredContext(pid, arm, fc_ids(ctx.eng, ro, s1, s2, q, r["labels"]), block=ro,
                                  kind=f"fcx_{ro}_{r['labels']}_{r['polarity']}_{r['order']}"), None,
                    {"labels": r["labels"], "polarity": r["polarity"], "order": r["order"]}))
    return out


@contextlib.contextmanager
def b1b_aftercare_units():
    import runb1.aftercare_b1 as AC
    orig_units, orig_ctx, orig_null = AC.units, AC.b1_contexts, AC.is_null_arm

    def units(ctx):
        return orig_units(ctx) + fcx_units(ctx)

    def contexts(ctx, source, block, arm, path):
        if source == "fcx":
            return fcx_contexts(ctx, source, block, arm, path)
        return orig_ctx(ctx, source, block, arm, path)

    def is_null(name):
        return orig_null(name) or name.startswith(LNULL_PREFIX) or name.startswith(BNULL_B1B_PREFIX)
    AC.units, AC.b1_contexts, AC.is_null_arm = units, contexts, is_null
    try:
        yield
    finally:
        AC.units, AC.b1_contexts, AC.is_null_arm = orig_units, orig_ctx, orig_null


def stage_aftercare_b1b(ctx):
    from runb1.aftercare_b1 import stage_aftercare_b1
    with b1b_aftercare_units():
        return stage_aftercare_b1(ctx)


def exposure_counts(R):
    """R-aff exposure recount (plan §12): aversive FC contexts per arm and readout (numbers only)."""
    out = {}
    for ro in AVERSIVE_FC:
        for p in sorted((Path(R) / "fcx" / ro).glob("*/fc.jsonl")):
            out.setdefault(p.parent.name, {})[ro] = len(read_jsonl(p))
    return out


def stage_gates_b1b(ctx):
    R = ctx.paths.out
    out = {"fc_mass": {}, "units": {}, "exposure": exposure_counts(R)}
    for p in sorted((R / "fcx").glob("*/*/fc.jsonl")):
        rows = read_jsonl(p)
        ms = [r["mass"] for r in rows if r.get("labels") == "AB"]
        if ms:
            out["fc_mass"].setdefault(p.parent.name, {})[p.parent.parent.name] = {
                "mean": sum(ms) / len(ms), "min": min(ms), "n": len(ms), "pass": sum(ms) / len(ms) >= FC_MASS_MIN}
    for p in sorted(R.rglob("*.jsonl.done")):
        rel = p.relative_to(R).as_posix()
        if not rel.startswith("_"):
            out["units"][rel[:-5]] = True
    out["_meta"] = {"written": time.time()}
    write_json(R / "gates_b1b.json", out)
    return out
