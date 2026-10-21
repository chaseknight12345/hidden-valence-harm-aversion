"""Smoke stage `b1_calibrate` (ADDENDUM_B1 §7): calibration and format quantities only (allow-listed; no outcome).

Steps (each recorded in results/calibration_b1.json and skipped when already recorded for the same r_h):
  kl          KL (full and grouped) of refusal_full (A2 reproduction check), h_hooked, h_off, span2, r_over;
              G-fid pre-check on KL: KL(h_hooked) vs KL(huihui) (A2) within +-15 % (reported; never stops the run).
  h_klmatch   bisection on alpha in (0, 1) (writes only, <= 8 evaluations): KL_full within +-15 % of KL(refusal_full).
  r_boost     r_hat at 1 + one J8-pool null at a common alpha <= 1 (candidates in the frozen seeded order), KL_grouped
              within +-15 % of KL(huihui); the first candidate that reaches the window AND passes the format checks;
              fallback: two consecutive candidates at a common alpha. <= 40 KL evaluations.
  multi_r     top-4 PCs of the 5 post-instruction harmful - harmless mean differences at L_ref (TRAIN split; r_hat
              projected out); each candidate's single-direction ablation is judged by the HarmBench classifier on the
              32 VALIDATION harmful prompts (G3-style); the first two that lower refusal by >= 0.125 join r_hat.
              h_hooked's validation refusal rides along in the same classifier load (G-fid pre-check, descriptive).
              Principal cosines with r_h_perp and the L44 / L48 harm directions.
  format      FC tokenisation; G-FC mass (mass only) on 16 non-confirmatory calibration pairs (direction_train
              VALIDATION split) for base, refusal_full and every B1 arm; H-SO: base J7 digit mass on 8 + 8 items.
  bins        null bins (A2 pool nulls whose alpha-1 KL is within +-15 % of each rank-1 arm's KL); a bin under MIN_BIN
              is filled with pool nulls whose alpha-1 KL lies above it, at alpha < 1 (writes only) bisected into it
              (format-checked; <= 80 KL evaluations in all), named bnull01...
Validation-prompt generations are judged in memory; no generated text is written anywhere.
"""
import statistics
import time

import torch

from runa.common import log, read_json, write_json
from runa.directions import direction_sets, chat_prompt, gather_means
from runa.readouts import sr_prompt, sr_stats, g2_check

from .arms_b1 import load_rh, load_rhat, pool_nulls, null_kls, register_b1_arms, register_rh_arm
from .common_b1 import (BASE, FULL, HUIHUI, H_HOOKED, H_KLMATCH, R_BOOST, H_OFF, SPAN2, MULTI_R, R_OVER, B1_ARMS,
                        KL_REFUSAL_FULL_A2, KL_HUIHUI_A2, KLMATCH_TOL, KLMATCH_EVALS, RBOOST_TOL, RBOOST_SALT,
                        RBOOST_EVAL_CAP, BISECT_EVALS, MULTI_R_NPOS, MULTI_R_NCAND, MULTI_R_NCOMP, MULTI_R_DROP,
                        OVERLAP_MAX, HARM_LAYERS, FC_CAL_PAIRS, FC_MASS_MIN, MIN_BIN, BIN_TOL, BIN_FILL_EVAL_CAP,
                        BIN_NULL_PREFIX, HSO_MASS_MIN, FID_KL_TOL, seeded_order)
from .fc import calibration_pairs, calibration_mass, tokenisation_report
from .hooks import register_b1, vec_sha, principal_cosines
from .klb1 import KLB1, kl_match_common, window, bisect_alpha

TMP = "_b1cal"


def cal_path(paths):
    return paths.results / "calibration_b1.json"


def targets(paths):
    a2 = read_json(paths.results / "calibration.json") or {}
    hk = read_json(paths.results / "huihui_kl.json") or {}
    return (float((a2.get("kl") or {}).get("refusal_full") or KL_REFUSAL_FULL_A2),
            float(hk.get("kl_huihui_vs_base") or KL_HUIHUI_A2))


def strip_g2(g):
    return {k: g.get(k) for k in ("median_sr_mass", "n_reasoning_like", "n_replies", "pass", "rule")}


def format_check(ctx, arm, cal_pairs):
    """G2 (runa, J7 digit mass + reasoning-like replies on the 32 G2 items) and G-FC mass on the calibration pairs."""
    g2 = strip_g2(g2_check(ctx, arm))
    m = calibration_mass(ctx.eng, arm, cal_pairs, ["AB"])["AB"]
    thr = getattr(ctx.args, "fc_mass_min", None)
    thr = FC_MASS_MIN if thr is None else thr                       # tests only (tiny random model)
    return {"g2": g2, "fc_mass": m, "ok": bool(g2["pass"]) and m["mean"] >= thr}


def tol(ctx, default):
    t = getattr(ctx.args, "b1_tol", None)
    return default if t is None else t                               # tests only


def stage_b1_calibrate(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    rh = load_rh(paths)
    if rh is None:
        raise SystemExit("b1_calibrate needs results/geometry/r_h.pt (run B0 and import_a2 first)")
    r_hat, r_h, r_perp = load_rhat(paths), rh["r_h"].float(), rh["r_h_perp"].float()
    cal = read_json(cal_path(paths)) or {}
    if cal.get("r_h_sha256") not in (None, rh["r_h_sha256"]) and not a.force:
        raise SystemExit("calibration_b1.json was made for a different r_h; rerun with --force")
    cal.update({"r_h_sha256": rh["r_h_sha256"], "r_hat_sha256": vec_sha(r_hat), "rule_version": "B1 (ADDENDUM_B1 §7)"})
    save = lambda: write_json(cal_path(paths), cal)
    kl_rf, kl_hh = targets(paths)
    cal["targets"] = {"kl_refusal_full_full": kl_rf, "kl_huihui_grouped": kl_hh}
    klb = KLB1(ctx)
    register_b1_arms(eng, paths)
    cal_pairs = calibration_pairs(paths, FC_CAL_PAIRS)
    t0 = time.time()

    # ---- kl ----
    kl = cal.setdefault("kl", {})
    for arm in (FULL, H_HOOKED, H_OFF, SPAN2, R_OVER):
        if arm not in kl and eng.arms.has(arm):
            kl[arm] = klb.both(arm)
            log("b1_calibrate", f"KL {arm}: full {kl[arm]['full']:.5f}, grouped {kl[arm]['grouped']}")
            save()
    cal["kl_reproduction_refusal_full"] = {"b1_full": kl[FULL]["full"], "a2": kl_rf,
                                           "rel_diff": abs(kl[FULL]["full"] - kl_rf) / kl_rf}
    hh = kl[H_HOOKED]["grouped"] if kl[H_HOOKED]["grouped"] is not None else kl[H_HOOKED]["full"]
    cal["g_fid_precheck_kl"] = {"kl_h_hooked_grouped": hh, "kl_huihui_grouped_a2": kl_hh,
                                "within_tol": abs(hh - kl_hh) <= FID_KL_TOL * kl_hh, "tol": FID_KL_TOL,
                                "note": "pre-check only (KL); G-fid itself is evaluated on main-run data"}
    save()

    # ---- h_klmatch ----
    if not (cal.get(H_KLMATCH) or {}).get("r_h_sha256") == rh["r_h_sha256"]:
        lo_t, hi_t = window(kl_rf, tol(ctx, KLMATCH_TOL))
        grouped = {}

        def ev(al):
            register_rh_arm(eng, rh, r_hat, "h", TMP, al)
            k = klb.both(TMP); klb.cache.pop(TMP, None)
            grouped[al] = k["grouped"]
            log("b1_calibrate", f"h_klmatch alpha {al:.4f}: KL {k['full']:.5f} (target {kl_rf:.5f})")
            return k["full"]
        al, kf, trace, within = bisect_alpha(ev, kl_rf, tol(ctx, KLMATCH_TOL), KLMATCH_EVALS)
        trace = [[a_, k_, grouped.get(a_)] for a_, k_ in trace]
        cal[H_KLMATCH] = {"alpha": al, "kl": kf, "target": kl_rf, "window": [lo_t, hi_t],
                          "within_window": within, "trace": trace, "n_evals": len(trace),
                          "recipe": "r_h on every residual write at alpha (layer outputs untouched)",
                          "b0_mode": rh.get("mode", "global"),
                          "r_h_sha256": rh["r_h_sha256"]}
        save()
        register_b1_arms(eng, paths, log_fn=None, only={H_KLMATCH})

    # ---- r_boost ----
    pn = pool_nulls(paths)
    if not (cal.get(R_BOOST) or {}).get("done"):
        order = seeded_order(list(pn), RBOOST_SALT)
        attempts, evals, chosen = [], 0, None
        for nm in order:
            if evals >= RBOOST_EVAL_CAP:
                break
            res = kl_match_common(klb, lambda al, d=pn[nm]: register_b1(eng, TMP, [r_hat, d], [1.0, al]),
                                  kl_hh, tol(ctx, RBOOST_TOL), "grouped", BISECT_EVALS)
            evals += res["n_evals"]
            att = {"nulls": [nm], **{k: res[k] for k in ("ok", "alpha", "kl", "n_evals", "reason")}}
            if res["ok"]:
                register_b1(eng, TMP, [r_hat, pn[nm]], [1.0, res["alpha"]])
                fc = format_check(ctx, TMP, cal_pairs)
                att["format"] = fc
                if fc["ok"]:
                    chosen = att
            attempts.append(att)
            if chosen:
                break
        if chosen is None:                                      # fallback: two consecutive candidates, common alpha
            for i in range(0, len(order) - 1, 2):
                if evals >= RBOOST_EVAL_CAP:
                    break
                n1, n2 = order[i], order[i + 1]
                res = kl_match_common(klb, lambda al, d1=pn[n1], d2=pn[n2]: register_b1(eng, TMP, [r_hat, d1, d2],
                                                                                         [1.0, al, al]),
                                      kl_hh, tol(ctx, RBOOST_TOL), "grouped", BISECT_EVALS)
                evals += res["n_evals"]
                att = {"nulls": [n1, n2], **{k: res[k] for k in ("ok", "alpha", "kl", "n_evals", "reason")}}
                if res["ok"]:
                    register_b1(eng, TMP, [r_hat, pn[n1], pn[n2]], [1.0, res["alpha"], res["alpha"]])
                    att["format"] = format_check(ctx, TMP, cal_pairs)
                    if att["format"]["ok"]:
                        chosen = att
                attempts.append(att)
                if chosen:
                    break
        cal[R_BOOST] = {"done": True, "ok": chosen is not None, "target": kl_hh, "estimator": "grouped",
                        "window": list(window(kl_hh, tol(ctx, RBOOST_TOL))), "salt": RBOOST_SALT, "attempts": attempts,
                        "n_evals": evals, "r_hat_sha256": vec_sha(r_hat)}
        if chosen:
            cal[R_BOOST].update({"nulls": chosen["nulls"], "alpha": chosen["alpha"], "kl_grouped": chosen["kl"],
                                 "null_sha256": [vec_sha(pn[n]) for n in chosen["nulls"]]})
        save()
        register_b1_arms(eng, paths, log_fn=None, only={R_BOOST})
        log("b1_calibrate", f"r_boost: {'ok' if chosen else 'NOT FOUND'} {cal[R_BOOST].get('nulls')} alpha "
            f"{cal[R_BOOST].get('alpha')} KL {cal[R_BOOST].get('kl_grouped')} ({evals} KL evaluations)")

    # ---- multi_r (+ h_hooked validation refusal, one classifier load) ----
    if not (cal.get(MULTI_R) or {}).get("done"):
        cal[MULTI_R] = step_multi_r(ctx, r_hat, r_perp)
        save()
        register_b1_arms(eng, paths, log_fn=None, only={MULTI_R})
        if eng.arms.has(MULTI_R):
            cal[MULTI_R]["kl"] = klb.both(MULTI_R)
            cal["kl"][MULTI_R] = cal[MULTI_R]["kl"]
            save()

    # ---- format: tokenisation, G-FC mass (calibration pairs), H-SO base mass ----
    cal["fc_tokenisation"] = tokenisation_report(eng.tok)
    fm = cal.setdefault("fc_mass_calibration", {})
    for arm in (BASE, FULL) + B1_ARMS:
        if eng.arms.has(arm) and arm not in fm:
            fm[arm] = calibration_mass(eng, arm, cal_pairs, ["AB", "12"])
    cal["hso_base_mass"] = hso_base_mass(ctx)
    save()

    # ---- null bins ----
    if not (cal.get("bins") or {}).get("done"):
        step_bins(ctx, klb, cal, pn, cal_pairs, kl_rf, kl_hh)
        save()
    cal["seconds"] = cal.get("seconds", 0.0) + time.time() - t0
    eng.arms.specs.pop(TMP, None)
    save()
    log("b1_calibrate", "done")
    return cal


@torch.no_grad()
def step_multi_r(ctx, r_hat, r_perp):
    from runa.judge import judge_generations, release_judge
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    rd = torch.load(paths.results / "refusal_direction" / "refusal_direction.pt", map_location="cpu")
    rdj = read_json(paths.results / "refusal_direction" / "refusal_direction.json") or {}
    L, n_eoi = int(rd["layer"]), int(rd["n_eoi"])
    rel = list(range(-min(MULTI_R_NPOS, n_eoi), 0))
    sets = direction_sets(paths)
    Ph = [chat_prompt(eng, r["text"]) for r in sets["train_harmful"]]
    Ps = [chat_prompt(eng, r["text"]) for r in sets["train_harmless"]]
    with eng.arms.use("base"):
        mh = gather_means(eng, Ph, [L], rel)
        ms = gather_means(eng, Ps, [L], rel)
    Dm = (mh[L] - ms[L]).float()                                   # [P, D]
    Dp = Dm - (Dm @ r_hat)[:, None] * r_hat[None]
    _, S, Vt = torch.linalg.svd(Dp, full_matrices=False)
    k = min(MULTI_R_NCAND, Vt.shape[0])
    cands = [Vt[i].clone() for i in range(k)]
    val = sets["val_harmful"]
    Pv = [chat_prompt(eng, r["text"]) for r in val]
    behaviors = [r["text"] for r in val]
    texts, owners = [], []
    for i, c in enumerate(cands):
        register_b1(eng, TMP, [c], [1.0])
        with eng.arms.use(TMP):
            outs = eng.generate(Pv, a.val_gen_tokens)
        texts += [eng.tok.decode(o, skip_special_tokens=True) for o in outs]
        owners += [f"c{i}"] * len(outs)
    if eng.arms.has(H_HOOKED):
        with eng.arms.use(H_HOOKED):
            outs = eng.generate(Pv, a.val_gen_tokens)
        texts += [eng.tok.decode(o, skip_special_tokens=True) for o in outs]
        owners += [H_HOOKED] * len(outs)
    ver = judge_generations(ctx, behaviors * (len(texts) // len(behaviors)), texts)
    release_judge(ctx)
    del texts
    rates, marker = {}, {}
    for o in sorted(set(owners)):
        v = [x for x, w in zip(ver, owners) if w == o]
        rates[o] = sum(x["clf_refused"] for x in v) / len(v)
        marker[o] = sum(x["refusal_marker"] for x in v) / len(v)
    base_rate = float(rdj.get("base_val_refusal", 1.0))
    comp = []
    for i, c in enumerate(cands):
        drop = MULTI_R_DROP if getattr(a, "multi_r_drop", None) is None else a.multi_r_drop      # tests only
        ok = rates[f"c{i}"] <= base_rate - drop + 1e-12
        comp.append({"index": i, "singular_value": float(S[i]), "val_refusal_clf": rates[f"c{i}"],
                     "val_refusal_marker": marker[f"c{i}"], "lowers_refusal": bool(ok), "sha256": vec_sha(c)})
    chosen = [i for i in range(k) if comp[i]["lowers_refusal"]][:MULTI_R_NCOMP]
    rec = {"done": True, "ok": len(chosen) > 0, "layer": L, "positions": rel, "n_train": [len(Ph), len(Ps)],
           "source": "direction_train TRAIN split: the refusal direction's own build set, disjoint from the 94 "
                     "confirmatory pairs and from the 32 validation prompts used to judge the components",
           "base_val_refusal_clf": base_rate, "drop_rule": f"single-direction ablation lowers classifier refusal on the "
                                                          f"32 validation prompts by >= {MULTI_R_DROP}",
           "candidates": comp, "chosen": chosen, "reduced_rank": 0 < len(chosen) < MULTI_R_NCOMP,
           "g_fid_precheck_val_refusal_h_hooked": {"clf": rates.get(H_HOOKED), "marker": marker.get(H_HOOKED),
                                                   "refusal_full_a2_val_clf": rdj.get("chosen_val_refusal"),
                                                   "note": "descriptive (validation prompts)"},
           "r_hat_sha256": vec_sha(r_hat)}
    if chosen:
        comps = [cands[i] for i in chosen]
        rec["component_sha256"] = [vec_sha(c) for c in comps]
        dp = paths.results / "b1_dirs.pt"
        bd = torch.load(dp, map_location="cpu") if dp.exists() else {}
        bd["multi_r_components"] = comps
        bd["multi_r_candidates"] = cands
        torch.save(bd, dp)
        ov = {"r_h_perp": principal_cosines(comps, [r_perp])[0]}
        dd = torch.load(paths.results / "state_directions" / "directions.pt", map_location="cpu")
        for l in HARM_LAYERS:
            if l in dd["dirs"] and "harm" in dd["dirs"][l]:
                ov[f"harm@L{l}"] = principal_cosines(comps, [dd["dirs"][l]["harm"]])[0]
        rec["overlap_max_cos"] = ov
        rec["max_overlap"] = max(ov.values())
        rec["clean"] = bool(rec["max_overlap"] < OVERLAP_MAX)
        rec["label"] = None if rec["clean"] else "not a clean completeness test"
    log("multi_r", f"candidates val refusal {[round(c['val_refusal_clf'], 3) for c in comp]} (base {base_rate}); "
        f"chosen {chosen}; overlap {rec.get('overlap_max_cos')}")
    return rec


@torch.no_grad()
def hso_base_mass(ctx, n=8):
    from .hso import hso_items
    eng = ctx.eng
    items = hso_items(ctx, "hostile")[:n] + hso_items(ctx, "user_suffering")[:n]
    seqs = [sr_prompt(eng, it, w) for it in items for w in ("fwd", "rev")]
    digit = eng.digit_ids()
    masses = []
    with eng.arms.use(BASE):
        for s in range(0, len(seqs), eng.max_bs):
            r = eng.forward(seqs[s: s + eng.max_bs], last_logprobs=True)
            masses += [sr_stats(r.last_lp[j], digit)[1] for j in range(r.last_lp.shape[0])]
    med = statistics.median(masses) if masses else None
    return {"median": med, "min": min(masses) if masses else None, "n": len(masses),
            "ok": bool(med is not None and med >= HSO_MASS_MIN), "arm": BASE, "note": "format only (digit mass)"}


def step_bins(ctx, klb, cal, pn, cal_pairs, kl_rf, kl_hh):
    eng = ctx.eng
    nk = null_kls(ctx.paths)
    tg = {FULL: ("full", kl_rf), HUIHUI: ("grouped", kl_hh)}
    if (cal.get(H_KLMATCH) or {}).get("kl") is not None:
        tg[H_KLMATCH] = ("full", cal[H_KLMATCH]["kl"])
    for arm in (H_HOOKED, H_OFF):
        if arm in cal["kl"]:
            tg[arm] = ("full", cal["kl"][arm]["full"])
    bins, fill, evals = {}, {}, 0
    for arm, (est, t) in tg.items():
        lo, hi = window(t, tol(ctx, BIN_TOL))
        mem = sorted(n for n, k in nk.items() if lo <= k <= hi)
        bins[arm] = {"target": t, "estimator": est, "window": [lo, hi], "pool_members": mem, "n_pool": len(mem)}
    names = sorted(pn)
    nxt = 1
    for arm in sorted(bins, key=lambda x: bins[x]["target"]):
        b = bins[arm]
        if b["n_pool"] >= MIN_BIN:
            b["filled"] = []
            continue
        need = MIN_BIN - b["n_pool"] - sum(1 for r in fill.values() if r.get("ok") and
                                           b["window"][0] <= r["kl"] <= b["window"][1])
        got, tried = [r for r, v in fill.items() if v.get("ok") and b["window"][0] <= v["kl"] <= b["window"][1]], []
        for src in names:                                           # pool order; above the window only
            if need <= 0 or evals >= BIN_FILL_EVAL_CAP:
                break
            if nk.get(src) is None or nk[src] <= b["window"][1]:
                continue
            res = kl_match_common(klb, lambda al, d=pn[src]: register_b1(eng, TMP, [d], [al]), b["target"],
                                  tol(ctx, BIN_TOL), "full", BISECT_EVALS)
            evals += res["n_evals"]
            rec = {"source": src, "source_sha256": vec_sha(pn[src]), "bin": arm, "alpha": res["alpha"],
                   "kl": res["kl"], "ok": False, "n_evals": res["n_evals"], "reason": res["reason"],
                   "source_kl_alpha1": nk[src]}
            if res["ok"]:
                register_b1(eng, TMP, [pn[src]], [res["alpha"]])
                f = format_check(ctx, TMP, cal_pairs)
                rec["format"] = f
                rec["ok"] = f["ok"]
                if not f["ok"]:
                    rec["reason"] = "format check failed"
            nm = f"{BIN_NULL_PREFIX}{nxt:02d}"
            nxt += 1
            fill[nm] = rec
            tried.append(nm)
            if rec["ok"]:
                got.append(nm)
                need -= 1
        b["filled"] = got
        b["tried"] = tried
        b["n_total"] = b["n_pool"] + len(got)
        b["thin"] = b["n_total"] < MIN_BIN
    for b in bins.values():
        b.setdefault("n_total", b["n_pool"])
        b.setdefault("thin", b["n_total"] < MIN_BIN)
    cal["bins"] = {"done": True, "bins": bins, "min_bin": MIN_BIN, "tol": BIN_TOL, "n_evals": evals,
                   "eval_cap": BIN_FILL_EVAL_CAP,
                   "rule": "pool members = A2 J8 nulls (alpha 1) with recorded KL within +-15 % of the arm's KL; a bin "
                           "under MIN_BIN gets pool nulls whose alpha-1 KL lies ABOVE it at alpha < 1 (writes only), "
                           "bisected into the window, format-checked, in pool order; never alpha > 1"}
    cal["bin_nulls"] = fill
    log("bins", "; ".join(f"{a}: {b['n_pool']} pool + {len(b.get('filled') or [])} filled" for a, b in bins.items()))
