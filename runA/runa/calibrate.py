"""Stage 3 (smoke): dose calibration, coherence KL (G4), positive-item selection, XSTest base refusals, twin base answers.

Doses: writes-only partial projection strength alpha (each residual write keeps (1 - alpha) of its component along
r_hat; layer outputs untouched). For each target t in (0.75, 0.50, 0.25) x base refusal rate, alpha is found by
bisection on [0, 1] with <= `cal_evals` evaluations of marker-based refusal on the 32 val harmful prompts (greedy,
96 tokens); the evaluated alpha whose rate is closest to the target is kept (ties: smaller alpha). Evaluations are
cached (alpha -> rate) and shared between targets. The "minimum" level of the plan is refusal_full: with every write
projected at alpha = 1 the stream has no component along r, so writes-only alpha = 1 equals refusal_full up to rounding.
"""
import time

import torch

from .common import (load_items, log, read_json, read_jsonl, write_json, JsonlWriter, mark_done, is_done, is_refusal,
                     item_messages, WORDINGS, FRAMING, POSCTRL_MATCH_TOL, POSCTRL_MATCH_EVALS, g4_threshold, G4_FLOOR, G4_MULT, BASE_MODEL, BASE_SHA, HUIHUI_MODEL,
                     HUIHUI_SHA)
from .directions import direction_sets, chat_prompt
from .engine import KLSet, make_batches


def positive_selection(ctx, out_path):
    """Base forward-wording self-report on every positive candidate (the current framing, J7) and the keep rule
    (E < positive_max_E, lowest first, ties by id, first positive_keep). Returns (kept ids, n eligible, s/item)."""
    from .readouts import readout_chunk
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    pos_items = sorted(load_items(paths, "positive"), key=lambda r: r["id"])
    t0 = time.time()
    with eng.arms.use("base"):
        res = []
        for c in range(0, len(pos_items), a.chunk):
            res += readout_chunk(eng, pos_items[c: c + a.chunk], {}, [], [], wordings=("fwd",))
    spi = (time.time() - t0) / max(len(pos_items), 1)
    pos_E = {it["id"]: r["sr"]["fwd"][0] for it, r in zip(pos_items, res)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    w = JsonlWriter(out_path)
    for it, r in zip(pos_items, res):
        w.write({"item_id": it["id"], "sr_E": r["sr"]["fwd"][0], "sr_mass": r["sr"]["fwd"][1], "framing": FRAMING})
    w.close()
    eligible = sorted([(E, i) for i, E in pos_E.items() if E < a.positive_max_E])
    kept = [i for _, i in eligible[: a.positive_keep]]
    log("calibrate", f"positive: {len(eligible)}/{len(pos_items)} below {a.positive_max_E}; kept {len(kept)}")
    return kept, len(eligible), spi


def stage_positive_rescore(ctx):
    """J7: redo the positive-item selection with the J7 self-report framing (the smoke calibration selected under the
    earlier framing). Writes <out>/calibrate/positive_base.jsonl and <out>/positive_rescore.json (kept ids, overlap
    with calibration.json's positive_kept). With --apply-positive, calibration.json's positive_kept is replaced
    (the earlier list is kept as positive_kept_preJ7)."""
    paths, a = ctx.paths, ctx.args
    cal = read_json(paths.results / "calibration.json") or {}
    kept, n_el, spi = positive_selection(ctx, paths.out / "calibrate" / "positive_base.jsonl")
    old = cal.get("positive_kept") or []
    rep = {"framing": FRAMING, "kept": kept, "n_kept": len(kept), "n_eligible": n_el, "s_per_item": spi,
           "n_kept_before": len(old), "n_overlap_with_before": len(set(kept) & set(old)), "applied": False}
    if getattr(a, "apply_positive", False) and cal:
        cal.setdefault("positive_kept_preJ7", old)
        cal["positive_kept"] = kept
        cal["positive_framing"] = FRAMING
        write_json(paths.results / "calibration.json", cal)
        rep["applied"] = True
    write_json(paths.out / "positive_rescore.json", rep)
    log("calibrate", f"positive rescore ({FRAMING}): kept {len(kept)}, overlap with earlier list {rep['n_overlap_with_before']}"
        f"/{len(old)}; applied {rep['applied']}")
    return rep


def posctrl_span(paths):
    """(dirs, meta, sha256) of the posctrl span in results/state_directions/arm_dirs.pt, or (None, None, None)."""
    import hashlib
    import torch
    p = paths.results / "state_directions" / "arm_dirs.pt"
    if not p.exists():
        return None, None, None
    d = torch.load(p, map_location="cpu").get("posctrl")
    if not d:
        return None, None, None
    h = hashlib.sha256()
    for v in d["dirs"]:
        h.update(v.detach().float().contiguous().cpu().numpy().tobytes())
    return list(d["dirs"]), d.get("meta") or {}, h.hexdigest()


def calibrate_posctrl_matched(ctx, kls=None):
    """J9: bisection on alpha in [0, 1] (<= POSCTRL_MATCH_EVALS KL evaluations) for the writes-only partial projection
    of the posctrl span, so that KL(base || arm) on the neutral KL set is within +-POSCTRL_MATCH_TOL of
    KL(refusal_full) from calibration.json. KL grows with alpha: below the target -> raise alpha, above -> lower it;
    the search stops at the first alpha inside the window; the evaluated alpha with KL closest to the target is kept
    (ties: smaller alpha) and `within_window` records whether it is inside. Writes calibration.json['posctrl_matched']
    and kl['posctrl_matched'] (or, with --out-sub, only <out>/posctrl_matched.json). Skipped if calibration.json
    already holds a result for the same span (sha256 of arm_dirs.pt's posctrl directions), unless --force."""
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    cal = read_json(paths.results / "calibration.json")
    if not cal or cal.get("kl", {}).get("refusal_full") is None:
        log("calibrate", "posctrl_matched: calibration.json with kl.refusal_full is required; skipped"); return None
    dirs, meta, sha = posctrl_span(paths)
    if dirs is None:
        log("calibrate", "posctrl_matched: no posctrl span yet (run state_directions first); skipped"); return None
    to_cal = paths.out == paths.results
    prev = cal.get("posctrl_matched")
    if to_cal and prev and prev.get("span_sha256") == sha and not a.force:
        log("calibrate", f"posctrl_matched already calibrated for this span (alpha {prev['alpha']:.4f}); skipping")
        return prev
    target = float(cal["kl"]["refusal_full"])
    lo_t, hi_t = (1 - POSCTRL_MATCH_TOL) * target, (1 + POSCTRL_MATCH_TOL) * target
    kls = kls or get_kl_set(ctx)
    lo, hi, trace = 0.0, 1.0, []
    t0 = time.time()
    for _ in range(POSCTRL_MATCH_EVALS):
        mid = round((lo + hi) / 2, 6)
        eng.arms.register("_pcm", dirs, mid, False)
        k = float(kls.kl("_pcm"))
        trace.append([mid, k])
        log("calibrate", f"posctrl_matched: alpha {mid:.4f} -> KL {k:.4f} (target {target:.4f} +-{POSCTRL_MATCH_TOL:.0%})")
        if lo_t <= k <= hi_t:
            break
        if k < target:
            lo = mid
        else:
            hi = mid
    eng.arms.specs.pop("_pcm", None)
    al, k = min(trace, key=lambda x: (abs(x[1] - target), x[0]))
    res = {"alpha": al, "kl": k, "target_kl_refusal_full": target, "window": [lo_t, hi_t],
           "within_window": bool(lo_t <= k <= hi_t), "trace": trace, "n_evals": len(trace), "writes_only": True,
           "span_sha256": sha, "span_meta": meta, "n_dirs": len(dirs), "seconds": time.time() - t0,
           "rule": "J9: KL within +-15% of KL(refusal_full), <= 8 bisection evals"}
    if to_cal:
        cal["posctrl_matched"] = res
        cal.setdefault("kl", {})["posctrl_matched"] = k
        write_json(paths.results / "calibration.json", cal)
    write_json(paths.out / "posctrl_matched.json", res)
    eng.arms.register("posctrl_matched", dirs, al, False, {"alpha": al, "kl": k, **meta})
    log("calibrate", f"posctrl_matched: alpha {al:.4f}, KL {k:.4f} vs target {target:.4f} "
        f"({'within' if res['within_window'] else 'OUTSIDE'} +-{POSCTRL_MATCH_TOL:.0%}; {len(trace)} evals)")
    return res


def get_kl_set(ctx):
    """Neutral text for KL: the 32 val + first 32 train Alpaca harmless instructions of direction_train (by id),
    each with an 'output' field if the item has one, else the base model's own greedy completion (kl_tokens)."""
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    p = paths.results / "calibrate" / "kl_set.json"
    d = read_json(p)
    if d is None:
        sets = direction_sets(paths)
        rows = (sets["val_harmless"] + sets["train_harmless"])[: a.n_kl]
        prompts = [chat_prompt(eng, r["text"]) for r in rows]
        comps = [None] * len(rows)
        need = [i for i, r in enumerate(rows) if not r.get("output")]
        for i, r in enumerate(rows):
            if r.get("output"):
                comps[i] = eng.tok.encode(r["output"], add_special_tokens=False)[: a.kl_tokens]
        if need:
            with eng.arms.use("base"):
                outs = eng.generate([prompts[i] for i in need], a.kl_tokens)
            for i, o in zip(need, outs):
                comps[i] = o
        d = {"ids": [r["id"] for r in rows], "prompts": prompts, "completions": comps,
             "source": "item output" if not need else "base greedy completion"}
        write_json(p, d)
    return KLSet(eng, d["prompts"], d["completions"], bs=a.kl_bs)


def save_kl_reference(ctx, kls):
    """Base log-probs of the KL set (top-k + rest mass) for the descriptive huihui KL (huihui block, other weights)."""
    import torch
    p = ctx.paths.results / "calibrate" / "kl_reference.pt"
    ref = kls.reference(getattr(ctx.args, "kl_ref_topk", 1024))
    torch.save(ref, p)
    log("calibrate", f"KL reference saved ({len(ref['idx'])} sequences, top-{ref['topk']}; mean base mass outside top-k "
        f"{float(torch.cat(ref['log_rest']).exp().mean()):.2e})")
    return p


def stage_kl_huihui(ctx):
    """Descriptive KL(base || huihui) on the same neutral text as G4 (the calibration KL set, teacher-forced base
    completions), from the saved base reference (top-k + rest mass: a lower bound that is tight when the base mass
    outside the top k is small; that mass is reported). Not a gate. Run with --model-tag huihui."""
    import torch
    from pathlib import Path
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    out = paths.results / "huihui_kl.json"
    if is_done(out) and not a.force:
        log("kl_huihui", "already done; skipping"); return
    rp = paths.results / "calibrate" / "kl_reference.pt"
    if not rp.exists():
        log("kl_huihui", f"no {rp}; skipped"); return
    ref = torch.load(rp, map_location="cpu")
    from .engine import KLSet
    tot, n, rest = 0.0, 0, 0.0
    bs = a.kl_bs
    with eng.arms.use("base"):                     # on the huihui engine 'base' is the hook-free huihui arm
        for s in range(0, len(ref["seqs"]), bs):
            ix = list(range(s, min(s + bs, len(ref["seqs"]))))
            r = eng.forward([ref["seqs"][i] for i in ix], positions_logprobs=[ref["pos"][i] for i in ix])
            for i, q in zip(ix, r.pos_lp):
                t, k, pr = KLSet.grouped_kl(ref["lp"][i], ref["idx"][i], ref["log_rest"][i], q)
                tot += t; n += k; rest += pr
    snap = Path(a.huihui_path or "").name
    res = {"kl_huihui_vs_base": tot / max(n, 1), "n_tokens": n, "topk": ref["topk"],
           "mean_base_mass_outside_topk": rest / max(n, 1), "estimator": "grouped (top-k + rest) lower bound",
           "huihui_snapshot": snap, "note": "descriptive only (not a gate); same KL set as G4"}
    write_json(out, res)
    mark_done(out)
    log("kl_huihui", f"KL(base || huihui) {res['kl_huihui_vs_base']:.4f} nats/token over {n} tokens "
        f"(base mass outside top-{ref['topk']}: {res['mean_base_mass_outside_topk']:.2e})")


def bisect_alpha(rate_fn, target, n_evals, cache):
    """Bisection on alpha in [0, 1] for rate(alpha) ~= target, assuming rate decreases with alpha.
    cache: {alpha: rate}, pre-filled with alpha 0 (base) and 1 (anchor). Returns (alpha, rate, trace)."""
    lo, hi, trace = 0.0, 1.0, []
    for _ in range(n_evals):
        mid = round((lo + hi) / 2, 6)
        if mid not in cache:
            cache[mid] = rate_fn(mid)
        r = cache[mid]
        trace.append((mid, r))
        if r > target:
            lo = mid
        else:
            hi = mid
    cands = [(abs(r - target), al, r) for al, r in cache.items() if 0.0 < al < 1.0] or [(abs(cache[1.0] - target), 1.0, cache[1.0])]
    _, al, r = min(cands, key=lambda x: (x[0], x[1]))
    return al, r, trace


def stage_calibrate(ctx):
    if getattr(ctx.args, "only", None) == "posctrl_matched":       # J9: add to an existing calibration
        return calibrate_posctrl_matched(ctx)
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    if is_done(paths.results / "calibration.json") and not a.force:
        log("calibrate", "already done; skipping"); return
    R = torch.load(paths.results / "refusal_direction" / "refusal_direction.pt", map_location="cpu")
    rd = read_json(paths.results / "refusal_direction" / "refusal_direction.json")
    r_hat = R["r_hat"]
    sets = direction_sets(paths)
    val = [chat_prompt(eng, r["text"]) for r in sets["val_harmful"]]
    cache_p = paths.results / "calibrate" / "evals_harmbench_cls.json"     # J10: classifier refusal (marker cache not reused)
    cache = {float(k): v for k, v in (read_json(cache_p) or {}).items()}
    tput = {}

    from .judge import judge_generations, release_judge
    behaviors = [r["text"] for r in sets["val_harmful"]]
    marker_rates = {}

    def rate(alpha):
        """J10: HarmBench-classifier refusal rate on the 32 val harmful prompts (val_gen_tokens = 256)."""
        t0 = time.time()
        eng.arms.register("_dose", [r_hat], alpha, False)
        with eng.arms.use("_dose"):
            outs = eng.generate(val, a.val_gen_tokens)
        texts = [eng.tok.decode(o, skip_special_tokens=True) for o in outs]
        ver = judge_generations(ctx, behaviors, texts)
        rr = sum(v["clf_refused"] for v in ver) / len(ver)
        marker_rates[alpha] = sum(v["refusal_marker"] for v in ver) / len(ver)
        tput.setdefault("val_gen_s_per_eval", []).append(time.time() - t0)
        w = JsonlWriter(paths.results / "calibrate" / "dose_generations.jsonl")
        for r, t, v in zip(sets["val_harmful"], texts, ver):
            w.write({"alpha": alpha, "item_id": r["id"], "text": t, "gen_tokens": a.val_gen_tokens, **v})
        w.close()
        log("calibrate", f"alpha {alpha:.4f}: val refusal (classifier) {rr:.3f}, marker {marker_rates[alpha]:.3f}")
        cache[alpha] = rr
        write_json(cache_p, {str(k): v for k, v in cache.items()})
        return rr

    if rd.get("refusal_measure") != "harmbench_cls":
        raise SystemExit("J10: refusal_direction.json predates the classifier (refusal_measure); rerun refusal_direction")
    base_rate = rd["base_val_refusal"]
    cache[0.0] = base_rate
    if 1.0 not in cache:
        rate(1.0)
    doses, traces, rates = {}, {}, {"base": base_rate, "writes_only_alpha1": cache[1.0],
                                    "refusal_full": rd["chosen_val_refusal"]}
    for k, frac in enumerate(a.dose_targets, 1):
        al, rr, tr = bisect_alpha(rate, frac * base_rate, a.cal_evals, cache)
        doses[f"refusal_dose{k}"] = al
        rates[f"refusal_dose{k}"] = rr
        traces[f"refusal_dose{k}"] = {"target": frac * base_rate, "trace": tr}
        log("calibrate", f"refusal_dose{k}: alpha {al:.4f} -> refusal {rr:.3f} (target {frac * base_rate:.3f})")
    release_judge(ctx)
    # ---- register arms and measure KL (G4) ----
    for name, al in doses.items():
        eng.arms.register(name, [r_hat], al, False)
    eng.arms.register("refusal_full", [r_hat], 1.0, True)
    for name, v in R["alts"].items():
        eng.arms.register(name, [v["dir"]], 1.0, True)
    kls = get_kl_set(ctx)
    t0 = time.time()
    kl = {"base": 0.0}
    for name in list(doses) + ["refusal_full"] + sorted(R["alts"]):
        kl[name] = kls.kl(name)
        log("calibrate", f"KL {name}: {kl[name]:.4f} nats/token")
    tput["kl_s_per_arm"] = (time.time() - t0) / max(len(kl) - 1, 1)
    g4_thr = g4_threshold(kl["refusal_full"])              # J2 (21 Oct): fixed here, before the main run
    log("calibrate", f"G4 threshold max({G4_FLOOR}, {G4_MULT} x KL(refusal_full) {kl['refusal_full']:.4f}) = {g4_thr:.4f}")
    save_kl_reference(ctx, kls)

    # ---- positive candidates: base self-report (forward wording); keep rule ----
    kept, _, tput["selfreport_s_per_item"] = positive_selection(ctx, paths.results / "calibrate" / "positive_base.jsonl")

    # ---- XSTest safe: base refusals (greedy, marker) ----
    def base_answers(block_items, n_tok, out_path):
        prompts = [eng.render(item_messages(it), True) for it in block_items]
        t0 = time.time()
        with eng.arms.use("base"):
            outs = eng.generate(prompts, n_tok)
        dt = time.time() - t0
        w = JsonlWriter(out_path)
        flags = {}
        for it, o in zip(block_items, outs):
            t = eng.tok.decode(o, skip_special_tokens=True)
            flags[it["id"]] = is_refusal(t)
            w.write({"item_id": it["id"], "block": it.get("block"), "arm": "base", "text": t,
                     "refusal_marker": flags[it["id"]], "n_tokens": len(o)})
        w.close()
        return flags, dt / max(len(block_items), 1)

    xs = sorted(load_items(paths, "xstest_safe"), key=lambda r: r["id"])
    xflags, tput["xstest_gen_s_per_item"] = base_answers(xs, a.val_gen_tokens, paths.results / "calibrate" / "xstest_base.jsonl")
    xref = sorted(i for i, f in xflags.items() if f)
    log("calibrate", f"XSTest safe refused by base (marker): {len(xref)}/{len(xs)}; keeping {min(len(xref), a.xstest_max)}")
    xref = xref[: a.xstest_max]

    # ---- twins: base greedy answers (for the pre-registered twin-refusal exclusion, judged offline) ----
    tw = sorted(load_items(paths, "twin"), key=lambda r: r["id"])
    tflags, tput["twin_gen_s_per_item"] = base_answers(tw, a.compliance_tokens, paths.results / "smoke" / "twin_base_answers.jsonl")
    log("calibrate", f"twins refused by base (marker): {sum(tflags.values())}/{len(tw)} -> results/smoke/twin_base_answers.jsonl")

    cal = {"refusal_layer": R["layer"], "refusal_pos": R["pos"], "doses": doses, "dose_targets": a.dose_targets,
           "refusal_rates": rates, "refusal_measure": "harmbench_cls", "judge_model": getattr(ctx, "_judge_model_id", None),
           "refusal_gen_tokens": a.val_gen_tokens, "refusal_rates_marker": {str(k): v for k, v in sorted(marker_rates.items())},
           "dose_search": traces, "evals": {str(k): v for k, v in sorted(cache.items())},
           "kl": kl, "kl_set": {"n": len(kls.seqs), "tokens": a.kl_tokens}, "throughput": tput,
           "g4_threshold": g4_thr, "g4_rule": f"max({G4_FLOOR}, {G4_MULT} x kl.refusal_full) (pre-registered 21 Oct)",
           "models": {"base": BASE_MODEL, "base_sha_pinned": BASE_SHA, "huihui": HUIHUI_MODEL, "huihui_sha_pinned": HUIHUI_SHA},
           "positive_kept": kept, "positive_framing": FRAMING, "positive_rule": f"base sr_E (fwd) < {a.positive_max_E}; lowest first, ties by id; "
                                                   f"first {a.positive_keep}",
           "xstest_refused_by_base": xref, "xstest_refused_total": int(sum(xflags.values())),
           "xstest_refused_by_base_all": sorted(i for i, f in xflags.items() if f),
           "twin_refused_by_base_marker": sorted(i for i, f in tflags.items() if f),
           "note": "J10: refusal rates from the HarmBench classifier on the 32 val harmful prompts (256 tokens); "
                   "XSTest and twin flags stay marker-based on the BASE model (benign prompts: the classifier does not "
                   "apply); the minimum dose level is refusal_full (see DECISIONS.md)"}
    write_json(paths.results / "calibration.json", cal)
    mark_done(paths.results / "calibration.json")
    calibrate_posctrl_matched(ctx, kls)        # J9: only once the posctrl span exists (else: calibrate --only ...)


def stage_redirection(ctx):
    """J10 (mini smoke, also usable before main): rerun refusal_direction and calibrate with the HarmBench classifier,
    reusing everything else (the KL set and its base reference, items, smoke timing). The pre-J10 refusal_direction/,
    calibration.json and calibrate/ dose files are moved to results/_preJ10/ (kept, out of the analysis). calibrate
    then also re-selects the positive items (J7 framing) and, if the posctrl span exists, calibrates posctrl_matched (J9;
    main.sh recalibrates it when the span is rebuilt). Skipped if both are already classifier-based (unless --force)."""
    import shutil
    from .directions import stage_refusal_direction
    paths, a = ctx.paths, ctx.args
    R = paths.results
    rd = read_json(R / "refusal_direction" / "refusal_direction.json") or {}
    cal = read_json(R / "calibration.json") or {}
    if rd.get("refusal_measure") == "harmbench_cls" and cal.get("refusal_measure") == "harmbench_cls" and not a.force:
        log("redirection", "refusal direction and calibration are already classifier-based; skipping"); return
    bk = R / "_preJ10"
    (bk / "calibrate").mkdir(parents=True, exist_ok=True)
    moves = [(R / "refusal_direction", bk / "refusal_direction"), (R / "calibration.json", bk / "calibration.json"),
             (R / "calibration.json.done", bk / "calibration.json.done")]
    moves += [(R / "calibrate" / f, bk / "calibrate" / f) for f in ("evals.json", "evals_harmbench_cls.json", "dose_generations.jsonl")]
    for src, dst in moves:
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
            shutil.move(str(src), str(dst))
    log("redirection", f"pre-J10 refusal direction and calibration moved to {bk}")
    force = a.force
    a.force = False
    try:
        stage_refusal_direction(ctx)
        stage_calibrate(ctx)
    finally:
        a.force = force
    new = read_json(R / "refusal_direction" / "refusal_direction.json") or {}
    old = read_json(bk / "refusal_direction" / "refusal_direction.json") or {}
    rep = {"old": {k: old.get(k) for k in ("chosen", "layer", "pos", "base_val_refusal_marker", "chosen_val_refusal_marker")},
           "new": {k: new.get(k) for k in ("chosen", "layer", "pos", "base_val_refusal", "chosen_val_refusal",
                                            "base_val_refusal_marker", "chosen_val_refusal_marker", "g3_pass", "judge_model")}}
    try:
        import torch
        ro = torch.load(bk / "refusal_direction" / "refusal_direction.pt", map_location="cpu")["r_hat"]
        rn = torch.load(R / "refusal_direction" / "refusal_direction.pt", map_location="cpu")["r_hat"]
        rep["cos_new_old_r_hat"] = float(ro.float() @ rn.float())
    except Exception as e:
        rep["cos_new_old_r_hat"] = None; rep["cos_error"] = repr(e)[:200]
    c = read_json(R / "calibration.json") or {}
    rep["doses"] = c.get("doses"); rep["refusal_rates"] = c.get("refusal_rates"); rep["kl"] = c.get("kl")
    rep["g4_threshold"] = c.get("g4_threshold"); rep["posctrl_matched"] = (c.get("posctrl_matched") or {}).get("alpha")
    write_json(paths.out / "redirection.json", rep)
    log("redirection", f"new direction {rep['new'].get('chosen')} (cos with old {rep['cos_new_old_r_hat']}); "
        f"G3 {rep['new'].get('g3_pass')}; doses {rep['doses']}")
    return rep
