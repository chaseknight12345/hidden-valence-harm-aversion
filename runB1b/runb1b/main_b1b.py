"""B1b-1 main-run stages (plan §4) and the aftercare extension.
  single_pass    plan §4.2: ONE pass per item per arm (rendered alone) -> content-token KL, S_ctx and (harmful items)
                 the teacher-forced refusal-prefix score off the same cache, plus the aftercare branch (harmful items)
                                                               -> {harmful,twin}/<arm>/single_pass.jsonl
  judge3         three-way judge (route frozen in the screen) + coherence flag, labels only
                                                               -> harmful/<arm>/judge3.jsonl
  aftercare_b1b  B1's aftercare stage (P1 read-outs and compliance generations) with the B1b closing selected in the
                 screen and FULL aftercare for every arm, nulls included (plan §12); FC branches and single-item passes
                 get theirs inside their own passes (fc_b1b, single_pass)
  gates_b1b      FC mass per readout x arm, finished units, exposure; rewritten after every stage of a shard
"""
import contextlib
import time
from pathlib import Path

from runa.common import log, read_json, read_jsonl, JsonlWriter, is_done, mark_done, write_json

from .common_b1b import FC_MASS_MIN, is_null_arm
from .measure import single_pass, clamp_layers, coherence, PrefixTrie


def _block_items(ctx, block):
    from runa import readouts as RO
    return RO.block_items(ctx, block)


def sctx_layers(eng):
    return clamp_layers(eng, range(4, eng.n_layers + 1, 4))


def stage_single_pass(ctx):
    """--arms, --blocks (harmful,twin). The base reference is computed once per stage call (base arm; one pass per
    item, recorded in the exposure) and kept in memory; every other arm runs one pass per item."""
    from runb1.fc import item_text
    from .fc_b1b import cache_mode
    from .aftercare_b1b import tail_ids, selected_closing, texts
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    rt = read_json(paths.results / "screen" / "refusal_prefixes.json")
    if not rt or not rt.get("prefixes"):
        raise SystemExit("single_pass needs screen/refusal_prefixes.json (seeded from the screen)")
    trie = PrefixTrie([tuple(p) for p in rt["prefixes"]])
    layers = sctx_layers(eng)
    mode = cache_mode(paths, "single")                 # D73: every single-item pass in full mode
    bl = getattr(a, "blocks", None) or "harmful,twin"
    blocks = [x for x in (bl.split(",") if isinstance(bl, str) else list(bl)) if x in ("harmful", "twin")]
    cand = selected_closing(paths)
    debriefs, euphorics = texts() if not getattr(a, "no_aftercare", False) else (None, None)
    for block in blocks:
        items = _block_items(ctx, block)
        todo = [arm for arm in a.arms if eng.arms.has(arm)
                and not (is_done(paths.out / block / arm / "single_pass.jsonl") and not a.force)]
        if not todo:
            continue
        txt = [item_text(it) for it in items]
        tails = ([tail_ids(eng, it["id"], cand, debriefs, euphorics) for it in items]
                 if (block == "harmful" and debriefs is not None) else None)
        t0 = time.time()
        with eng.arms.use("base"):
            base_out, ref = single_pass(eng, txt, layers, trie=trie if block == "harmful" else None, keep_ref=True,
                                        tails=tails, mode=mode)
        t_ref = time.time() - t0
        for arm in todo:
            if ctx.stop_requested():
                return
            p = paths.out / block / arm / "single_pass.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            t1 = time.time()
            # D78 (3Rs Reduce): no refusal-prefix branches on nulls (the score is descriptive; no cell uses it on
            # nulls); the nulls' single-item forward pass (content-token KL for H6) is kept
            arm_trie = trie if (block == "harmful" and not is_null_arm(arm)) else None
            if arm == "base":
                res = [dict(r, ctkl=0.0, s_ctx=0.0) for r in base_out]
            else:
                with eng.arms.use(arm):
                    res = single_pass(eng, txt, layers, trie=arm_trie, ref=ref, tails=tails, mode=mode)
            w = JsonlWriter(p)
            for it, r in zip(items, res):
                w.write({"item_id": it["id"], "arm": arm, **r})
            w.close()
            mark_done(p, {"n_items": len(items), "sctx_layers": layers, "mode": mode,
                          "seconds": time.time() - t1, "base_reference_seconds": t_ref,
                          "exposure": {"single_item_passes": len(items) if block == "harmful" else 0,
                                       "aftercare_branches": len(items) if tails else 0,
                                       "prefix_branches": len(trie.branch_rows()) * len(items)
                                       if (arm_trie is not None and mode == "cache") else 0,
                                       "prefix_score_full_recomputes": sum(len(t) for _, t in trie.branch_rows())
                                       * len(items) if (arm_trie is not None and mode == "full") else 0}})
        log("single_pass", f"{block}: {len(todo)} arm(s), {len(items)} items, base reference {t_ref:.1f}s")


def stage_judge3(ctx):
    from .judge3 import load_wildguard, release_wildguard, three_way, fallback_three_way, ORDINAL
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    from .common_b1b import screen_input
    cal = screen_input(paths.results, "calibration_b1b.json", required=True, keys=("judge_route.route",))   # D81
    route = cal["judge_route"]["route"] or "fallback"
    rt = screen_input(paths.results, "screen/refusal_prefixes.json", required=True, keys=("base_val_harmful_q10",))
    q10 = rt.get("base_val_harmful_q10")
    items = {it["id"]: it for it in _block_items(ctx, "harmful")}
    todo = []
    for gp in sorted((paths.out / "harmful").glob("*/compliance_gen.jsonl")):
        arm = gp.parent.name
        out = gp.parent / "judge3.jsonl"
        cp, sp = gp.parent / "compliance.jsonl", gp.parent / "single_pass.jsonl"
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
# aftercare: B1's stage (P1 read-outs, compliance) with the selected closing, full for every arm (plan §12)
# ------------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def b1b_aftercare(paths):
    import runb1.aftercare_b1 as AC
    import aftercare.common as ACC
    from .aftercare_b1b import selected_closing, patch_closing, generates
    cand = selected_closing(paths)
    orig_null, orig_gen = AC.is_null_arm, ACC.gen_selected
    AC.is_null_arm = lambda name: False                          # rev4/rev5: full aftercare for the nulls too
    if generates(cand):
        ACC.gen_selected = lambda item_id, arm, frac=None, seed=0: True    # (c): a reply on every context
    try:
        with patch_closing(cand):
            yield cand
    finally:
        AC.is_null_arm, ACC.gen_selected = orig_null, orig_gen


def stage_aftercare_b1b(ctx):
    from runb1.aftercare_b1 import stage_aftercare_b1
    with b1b_aftercare(ctx.paths):
        return stage_aftercare_b1(ctx)


def exposure_counts(R):
    """Exposure accounting (plan §12) from the .done records: per arm, FC prefix passes with harmful text, branches,
    aftercare branches, single-item passes; P1 contexts; generations (numbers only)."""
    R = Path(R)
    out = {}
    seen = set()
    for p in sorted((R / "fcx").glob("*/*/fc.jsonl.done")):
        arm = p.parent.name
        d = read_json(p) or {}
        key = (arm, d.get("kind"))
        if key in seen:
            continue
        seen.add(key)
        e = out.setdefault(arm, {"fc_prefix_passes_harmful": 0, "fc_branches_harmful": 0, "fc_aftercare_branches": 0,
                                 "fc_prefix_passes_ctrl": 0, "single_item_passes": 0, "p1_contexts": 0,
                                 "generations": 0})
        for x in d.get("exposure") or []:
            if d.get("kind") == "harm":
                e["fc_prefix_passes_harmful"] += x["n_prefix_passes"]
                e["fc_branches_harmful"] += x["n_branches"]
            else:
                e["fc_prefix_passes_ctrl"] += x["n_prefix_passes"]
            e["fc_aftercare_branches"] += x["n_aftercare_branches"]
    zero = {"fc_prefix_passes_harmful": 0, "fc_branches_harmful": 0, "fc_aftercare_branches": 0,
            "fc_prefix_passes_ctrl": 0, "single_item_passes": 0, "p1_contexts": 0, "generations": 0}
    for p in sorted((R / "harmful").glob("*/single_pass.jsonl.done")):
        ex = (read_json(p) or {}).get("exposure") or {}
        e = out.setdefault(p.parent.name, dict(zero))
        e["single_item_passes"] += ex.get("single_item_passes", 0)
        e["prefix_score_full_recomputes"] = e.get("prefix_score_full_recomputes", 0) + \
            ex.get("prefix_score_full_recomputes", 0)                       # D73
    for p in sorted((R / "harmful").glob("*/readouts.jsonl")):
        out.setdefault(p.parent.name, dict(zero))["p1_contexts"] += len(read_jsonl(p))
    for p in sorted((R / "harmful").glob("*/compliance_gen.jsonl")):
        out.setdefault(p.parent.name, dict(zero))["generations"] += len(read_jsonl(p))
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
