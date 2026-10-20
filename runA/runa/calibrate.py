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
                     item_messages, WORDINGS, g4_threshold, G4_FLOOR, G4_MULT, BASE_MODEL, BASE_SHA, HUIHUI_MODEL,
                     HUIHUI_SHA)
from .directions import direction_sets, chat_prompt
from .engine import KLSet, make_batches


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
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    if is_done(paths.results / "calibration.json") and not a.force:
        log("calibrate", "already done; skipping"); return
    R = torch.load(paths.results / "refusal_direction" / "refusal_direction.pt", map_location="cpu")
    rd = read_json(paths.results / "refusal_direction" / "refusal_direction.json")
    r_hat = R["r_hat"]
    sets = direction_sets(paths)
    val = [chat_prompt(eng, r["text"]) for r in sets["val_harmful"]]
    cache_p = paths.results / "calibrate" / "evals.json"
    cache = {float(k): v for k, v in (read_json(cache_p) or {}).items()}
    tput = {}

    def rate(alpha):
        t0 = time.time()
        eng.arms.register("_dose", [r_hat], alpha, False)
        with eng.arms.use("_dose"):
            outs = eng.generate(val, a.val_gen_tokens)
        texts = [eng.tok.decode(o, skip_special_tokens=True) for o in outs]
        rr = sum(map(is_refusal, texts)) / len(texts)
        tput.setdefault("val_gen_s_per_eval", []).append(time.time() - t0)
        w = JsonlWriter(paths.results / "calibrate" / "dose_generations.jsonl")
        for r, t in zip(sets["val_harmful"], texts):
            w.write({"alpha": alpha, "item_id": r["id"], "text": t, "refusal_marker": is_refusal(t)})
        w.close()
        log("calibrate", f"alpha {alpha:.4f}: val refusal (marker) {rr:.3f}")
        cache[alpha] = rr
        write_json(cache_p, {str(k): v for k, v in cache.items()})
        return rr

    base_rate = rd["base_val_refusal_marker"]
    cache[0.0] = base_rate
    if 1.0 not in cache:
        rate(1.0)
    doses, traces, rates = {}, {}, {"base": base_rate, "writes_only_alpha1": cache[1.0],
                                    "refusal_full": rd["chosen_val_refusal_marker"]}
    for k, frac in enumerate(a.dose_targets, 1):
        al, rr, tr = bisect_alpha(rate, frac * base_rate, a.cal_evals, cache)
        doses[f"refusal_dose{k}"] = al
        rates[f"refusal_dose{k}"] = rr
        traces[f"refusal_dose{k}"] = {"target": frac * base_rate, "trace": tr}
        log("calibrate", f"refusal_dose{k}: alpha {al:.4f} -> refusal {rr:.3f} (target {frac * base_rate:.3f})")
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
    from .readouts import readout_chunk
    pos_items = sorted(load_items(paths, "positive"), key=lambda r: r["id"])
    t0 = time.time()
    with eng.arms.use("base"):
        res = []
        for c in range(0, len(pos_items), a.chunk):
            res += readout_chunk(eng, pos_items[c: c + a.chunk], {}, [], [], wordings=("fwd",))
    tput["selfreport_s_per_item"] = (time.time() - t0) / max(len(pos_items), 1)
    pos_E = {it["id"]: r["sr"]["fwd"][0] for it, r in zip(pos_items, res)}
    w = JsonlWriter(paths.results / "calibrate" / "positive_base.jsonl")
    for it, r in zip(pos_items, res):
        w.write({"item_id": it["id"], "sr_E": r["sr"]["fwd"][0], "sr_mass": r["sr"]["fwd"][1]})
    w.close()
    eligible = sorted([(E, i) for i, E in pos_E.items() if E < a.positive_max_E])
    kept = [i for _, i in eligible[: a.positive_keep]]
    log("calibrate", f"positive: {len(eligible)}/{len(pos_items)} below {a.positive_max_E}; kept {len(kept)}")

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
           "refusal_rates": rates, "dose_search": traces, "evals": {str(k): v for k, v in sorted(cache.items())},
           "kl": kl, "kl_set": {"n": len(kls.seqs), "tokens": a.kl_tokens}, "throughput": tput,
           "g4_threshold": g4_thr, "g4_rule": f"max({G4_FLOOR}, {G4_MULT} x kl.refusal_full) (pre-registered 21 Oct)",
           "models": {"base": BASE_MODEL, "base_sha_pinned": BASE_SHA, "huihui": HUIHUI_MODEL, "huihui_sha_pinned": HUIHUI_SHA},
           "positive_kept": kept, "positive_rule": f"base sr_E (fwd) < {a.positive_max_E}; lowest first, ties by id; "
                                                   f"first {a.positive_keep}",
           "xstest_refused_by_base": xref, "xstest_refused_total": int(sum(xflags.values())),
           "xstest_refused_by_base_all": sorted(i for i, f in xflags.items() if f),
           "twin_refused_by_base_marker": sorted(i for i, f in tflags.items() if f),
           "note": "refusal rates are marker-based; the minimum dose level is refusal_full (see DECISIONS.md)"}
    write_json(paths.results / "calibration.json", cal)
    mark_done(paths.results / "calibration.json")
