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

from runa.common import log, read_json, read_jsonl, write_json
from runa.directions import direction_sets, chat_prompt, gather_means
from runa.readouts import sr_prompt, sr_stats, g2_check

from .arms_b1 import load_rh, load_rhat, pool_nulls, null_kls, register_b1_arms, register_rh_arm
from .common_b1 import (BASE, FULL, HUIHUI, H_HOOKED, H_KLMATCH, R_BOOST, H_OFF, SPAN2, MULTI_R, R_OVER, B1_ARMS,
                        KL_REFUSAL_FULL_A2, KL_HUIHUI_A2, KLMATCH_TOL, KLMATCH_EVALS, RBOOST_TOL, RBOOST_SALT,
                        RBOOST_EVAL_CAP, BISECT_EVALS, MULTI_R_NPOS, MULTI_R_NCAND, MULTI_R_NCOMP, MULTI_R_DROP,
                        OVERLAP_MAX, HARM_LAYERS, FC_CAL_PAIRS, FC_MASS_MIN, MIN_BIN, BIN_TOL, BIN_FILL_EVAL_CAP,
                        BIN_NULL_PREFIX, HSO_MASS_MIN, FID_KL_TOL, seeded_order, POOL_OVERLAP_MAX, BIN_RUN_TOL,
                        BIN_FILL_EVAL_CAP_RAISED, BIN_FILL_SCAN_CAP, BIN_FILL_SCAN_CAP_EXT,
                        BIN_FILL_TIER3_CAP)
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


def resolve_recipe(geo_rec, override, prev, out_of_range):
    """Audit M1(a)/(b), re-audit N4 (pure): the fidelity arm's recipe = the coordinator's override if given, else the
    previous calibration's, else B0's. 'measured' is refused (blocked -> 'unit', STOP POINT) when any per-writer alpha
    lies outside (0, 3]. Returns (recipe, source, blocked)."""
    want = override or prev or geo_rec
    if override:
        src = "coordinator override at the smoke stop point (audit M1(b))"
    elif prev and prev != geo_rec:
        src = "coordinator override at the smoke stop point (audit M1(b))"
    else:
        src = "B0 rule (audit M1(a))"
    blocked = bool(want == "measured" and out_of_range)
    if blocked:
        want, src = "unit", "unit: measured recipe unusable (alpha outside (0, 3]; re-audit N4 STOP POINT)"
    return want, src, blocked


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
    # audit M1(a)/(b): the fidelity arm's recipe = B0's mechanical rule, unless the coordinator applied the stop-point
    # override (--h-hooked-recipe measured, recorded here before the freeze)
    want_rec, src, blocked = resolve_recipe(rh.get("h_hooked_recipe") or "unit", getattr(a, "h_hooked_recipe", None),
                                            cal.get("h_hooked_recipe"), rh.get("alpha_out_of_range") or [])
    if cal.get("h_hooked_recipe") not in (None, want_rec):
        for k in ("kl", "bins", "bin_nulls", "fc_mass_calibration"):    # everything that depends on h_hooked
            cal.pop(k, None)
        if isinstance(cal.get(MULTI_R), dict):                          # re-audit N5: h_hooked's validation refusal
            cal[MULTI_R].pop("g_fid_precheck_val_refusal_h_hooked", None)
    cal["h_hooked_recipe"] = want_rec
    cal["h_hooked_recipe_source"] = src
    cal["h_hooked_recipe_blocked"] = blocked
    if blocked:
        log("b1_calibrate", "STOP POINT: the measured recipe was requested but B0 found per-writer alphas outside "
            f"(0, 3] ({len(rh.get('alpha_out_of_range') or [])} writers); h_hooked stays on the unit recipe")
    save()
    register_b1_arms(eng, paths)
    cal_pairs = calibration_pairs(paths, FC_CAL_PAIRS)
    t0 = time.time()
    pn_all = pool_nulls(paths)
    cal["pool_overlap"] = pool_overlap(paths, pn_all, r_perp)
    excluded = set(cal["pool_overlap"]["excluded"])
    save()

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
    within = abs(hh - kl_hh) <= FID_KL_TOL * kl_hh
    cal["g_fid_precheck_kl"] = {"kl_h_hooked_grouped": hh, "kl_huihui_grouped_a2": kl_hh, "within_tol": within,
                                "tol": FID_KL_TOL, "recipe": want_rec, "stop_point": not within,
                                "note": "audit M1(b): a miss is a STOP POINT for the coordinator (apply the measured "
                                        "recipe with --h-hooked-recipe measured and record it before the freeze)"}
    # audit m7: refusal_full by B1's writes-only alpha-1 recipe vs runa's recipe, in bf16 on this GPU
    if "bf16_recipe_check" not in cal:
        cal["bf16_recipe_check"] = recipe_check(eng, klb, r_hat)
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
    pn = {k: v for k, v in pn_all.items() if k not in excluded}          # audit M3(c): overlap screen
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
        cal[MULTI_R] = step_multi_r(ctx, r_hat, r_perp, klb, kl_rf)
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
        step_bins(ctx, klb, cal, pn, cal_pairs, kl_rf, kl_hh, cal["pool_overlap"])
        save()
    cal["seconds"] = cal.get("seconds", 0.0) + time.time() - t0
    eng.arms.specs.pop(TMP, None)
    save()
    log("b1_calibrate", "done")
    return cal


@torch.no_grad()
def step_multi_r(ctx, r_hat, r_perp, klb=None, kl_rf=None, keep_gfid=None):
    """multi_r (D87, post-smoke pre-freeze amendment A1 of D17 / audit M6). Candidates: the top MULTI_R_NCAND (6) PCs of
    the harmful - harmless mean differences at L_ref (r_hat projected out; direction_train TRAIN split). Incremental and
    CONDITIONAL ON r_hat: the current set starts as {r_hat} (its validation refusal = the baseline, measured in this
    step); in PC order, candidate c joins iff clf_refusal(r_hat + chosen + c) <= clf_refusal(r_hat + chosen) - 0.125
    AND the cumulative KL_full of r_hat + chosen + c <= 1.5 x KL(refusal_full); at most MULTI_R_NCOMP (2) join; the
    marker rate is reported for every evaluation. All components at alpha = 1 (D2 recipe). Implementation: each round
    judges, in ONE classifier load, every remaining candidate (KL-budget-passing ones only are generated) given the
    current set; the first passing candidate in PC order joins and the next round starts after it, which is exactly
    the sequential rule. h_hooked's validation refusal (G-fid pre-check, descriptive) is generated in round 1 unless
    `keep_gfid` (the record from an earlier run under the same recipe) is passed."""
    from runa.judge import judge_generations, release_judge
    from .common_b1 import COMPLETE_KL_MULT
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
    drop = MULTI_R_DROP if getattr(a, "multi_r_drop", None) is None else a.multi_r_drop          # tests only
    budget = COMPLETE_KL_MULT * kl_rf if (klb is not None and kl_rf) else None
    no_budget = bool(getattr(a, "b1_tol", None))                                                  # tests only

    def gen(dirs):
        if dirs is None:
            with eng.arms.use(H_HOOKED):
                outs = eng.generate(Pv, a.val_gen_tokens)
        else:
            register_b1(eng, TMP, dirs, [1.0] * len(dirs))
            with eng.arms.use(TMP):
                outs = eng.generate(Pv, a.val_gen_tokens)
        return [eng.tok.decode(o, skip_special_tokens=True) for o in outs]

    def judge(jobs):
        """jobs: [(owner, dirs)] -> {owner: (clf rate, marker rate)} with one classifier load; no text kept."""
        texts, owners = [], []
        for o, dirs in jobs:
            t = gen(dirs)
            texts += t
            owners += [o] * len(t)
        if not texts:
            return {}
        ver = judge_generations(ctx, behaviors * (len(texts) // len(behaviors)), texts)
        release_judge(ctx)
        del texts
        out = {}
        for o in dict.fromkeys(owners):
            v = [x for x, w in zip(ver, owners) if w == o]
            out[o] = (sum(x["clf_refused"] for x in v) / len(v), sum(x["refusal_marker"] for x in v) / len(v))
        return out

    def kl_of_set(idx):
        register_b1(eng, TMP, [r_hat] + [cands[j] for j in idx], [1.0] * (1 + len(idx)))
        kf = klb.both(TMP)["full"]
        klb.cache.pop(TMP, None)
        return kf

    evals, chosen, start, current, rnd, baseline = [], [], 0, None, 0, None
    gfid = keep_gfid
    while len(chosen) < MULTI_R_NCOMP and start < k:
        rnd += 1
        jobs, pend = [], []
        if current is None:
            jobs.append(("rhat", [r_hat]))
        if rnd == 1 and gfid is None and eng.arms.has(H_HOOKED):
            jobs.append((H_HOOKED, None))
        for i in range(start, k):
            e = {"round": rnd, "index": i, "singular_value": float(S[i]), "with": list(chosen), "sha256": vec_sha(cands[i])}
            if budget is not None:
                e["cumulative_kl_full"] = kl_of_set(chosen + [i])
                e["within_kl_budget"] = bool(e["cumulative_kl_full"] <= budget * (1 + 1e-12) or no_budget)
            else:
                e["within_kl_budget"] = True
            if e["within_kl_budget"]:
                jobs.append((f"c{i}", [r_hat] + [cands[j] for j in chosen + [i]]))
            else:
                e["skipped_kl_budget"] = True
            pend.append(e)
        res = judge(jobs)
        if "rhat" in res:
            current = res["rhat"][0]
            baseline = {"clf": res["rhat"][0], "marker": res["rhat"][1]}
        if H_HOOKED in res:
            gfid = {"clf": res[H_HOOKED][0], "marker": res[H_HOOKED][1],
                    "refusal_full_a2_val_clf": rdj.get("chosen_val_refusal"),
                    "recipe": (read_json(cal_path(paths)) or {}).get("h_hooked_recipe")}
        acc = None
        for e in pend:
            if f"c{e['index']}" in res:
                c_, m_ = res[f"c{e['index']}"]
                e.update({"val_refusal_clf": c_, "val_refusal_marker": m_, "current_val_refusal_clf": current,
                          "lowers_refusal": bool(c_ <= current - drop + 1e-12)})
            e["accepted"] = False
            if acc is None and e.get("lowers_refusal") and e["within_kl_budget"]:
                acc = e
        evals += pend
        if acc is None:
            break
        acc["accepted"] = True
        chosen.append(acc["index"])
        current = acc["val_refusal_clf"]
        start = acc["index"] + 1
    rec = {"done": True, "ok": len(chosen) > 0, "layer": L, "positions": rel, "n_train": [len(Ph), len(Ps)],
           "rule_version": "D87 (post-smoke, pre-freeze amendment A1): incremental, conditional on r_hat",
           "source": "direction_train TRAIN split: the refusal direction's own build set, disjoint from the 94 "
                     "confirmatory pairs and from the 32 validation prompts used to judge the components",
           "base_val_refusal_clf": float(rdj.get("base_val_refusal", 1.0)),
           "rhat_val_refusal_clf": baseline["clf"] if current is not None else None,
           "rhat_val_refusal_marker": baseline["marker"] if current is not None else None,
           "drop": drop, "kl_budget": budget, "n_candidates": k, "n_rounds": rnd,
           "candidates": evals, "chosen": chosen, "reduced_rank": 0 < len(chosen) < MULTI_R_NCOMP,
           "g_fid_precheck_val_refusal_h_hooked": gfid, "r_hat_sha256": vec_sha(r_hat)}
    if rec["g_fid_precheck_val_refusal_h_hooked"] is None:
        rec.pop("g_fid_precheck_val_refusal_h_hooked")
    dp = paths.results / "b1_dirs.pt"
    bd = torch.load(dp, map_location="cpu") if dp.exists() else {}
    bd["multi_r_candidates"] = cands
    if chosen:
        comps = [cands[i] for i in chosen]
        rec["component_sha256"] = [vec_sha(c) for c in comps]
        bd["multi_r_components"] = comps
        ov = {"r_h_perp": principal_cosines(comps, [r_perp])[0]}
        dd = torch.load(paths.results / "state_directions" / "directions.pt", map_location="cpu")
        for l in HARM_LAYERS:
            if l in dd["dirs"] and "harm" in dd["dirs"][l]:
                ov[f"harm@L{l}"] = principal_cosines(comps, [dd["dirs"][l]["harm"]])[0]
        rec["overlap_max_cos"] = ov
        rec["max_overlap"] = max(ov.values())
        rec["clean"] = bool(rec["max_overlap"] < OVERLAP_MAX)
        rec["label"] = None if rec["clean"] else "not a clean completeness test"
    else:
        bd.pop("multi_r_components", None)
    torch.save(bd, dp)
    eng.arms.specs.pop(TMP, None)
    log("multi_r", f"r_hat val refusal {rec['rhat_val_refusal_clf']}; evaluations "
        f"{[(e['round'], e['index'], e.get('val_refusal_clf'), e.get('cumulative_kl_full')) for e in evals]}; "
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


def pool_overlap(paths, pn, r_perp):
    """Audit M3(c) / M8 (frozen before any selection): |cos| of every A2 pool null with r_h_perp and with the harm
    direction at L44 and L48; a null above POOL_OVERLAP_MAX on any of them is excluded from r_boost, every rank family
    and every bin."""
    dd = torch.load(paths.results / "state_directions" / "directions.pt", map_location="cpu")
    harm = {l: dd["dirs"][l]["harm"].float() for l in HARM_LAYERS if l in dd["dirs"] and "harm" in dd["dirs"][l]}
    rows, excl = {}, []
    for n, d in sorted(pn.items()):
        d = d / d.norm()
        r = {"r_h_perp": abs(float(d @ r_perp))}
        for l, h in harm.items():
            r[f"harm@L{l}"] = abs(float(d @ (h / h.norm())))
        r["max"] = max(r.values())
        rows[n] = r
        if r["max"] > POOL_OVERLAP_MAX:
            excl.append(n)
    return {"rule": f"exclude pool nulls with |cos| > {POOL_OVERLAP_MAX} to r_h_perp or harm (L{HARM_LAYERS})",
            "per_null": rows, "excluded": excl, "n_excluded": len(excl), "n_pool": len(pn),
            "harm_layers_present": sorted(harm)}


def recipe_check(eng, klb, r_hat):
    """Audit m7: refusal_full through runa's recipe vs B1's writes-only alpha-1 recipe on the KL set: mean per-token
    KL between the two and max |delta log-prob| (expected: A2's G13 floor)."""
    from .hooks import register_b1_per_module
    register_b1_per_module(eng, "_b1wo", {m: [r_hat] for m in eng._b1_write_modules}, [1.0])
    kls = klb.kls
    tot, n, mx = 0.0, 0, 0.0
    for b in kls.batches:
        with eng.arms.use("refusal_full"):
            P = kls._lps(b)
        with eng.arms.use("_b1wo"):
            Q = kls._lps(b)
        for p, q in zip(P, Q):
            kl = (p.exp() * (p - q)).sum(-1)
            tot += float(kl.sum()); n += int(kl.numel())
            mx = max(mx, float((p - q).abs().max()))
    eng.arms.specs.pop("_b1wo", None)
    return {"kl_mean_per_token": tot / max(n, 1), "max_abs_dlogprob": mx, "n_tokens": n,
            "expected": "A2 G13 floor (hooked vs hooked) KL 0.00032 / token"}


def step_bins(ctx, klb, cal, pn, cal_pairs, kl_rf, kl_hh, overlap=None):
    """Bins around every rank-1 arm's KL (full estimator, the pool's own): refusal_full, h_klmatch, h_hooked (also
    huihui's bin, audit m1 / B3: huihui is classed against the bin at h_hooked's full KL), h_off. `pn` is already
    overlap-screened (audit M3(c)). Thin-bin remedy (re-audit N9, frozen, automatic): pass 1 fills each bin under
    MIN_BIN with screened pool nulls whose alpha-1 KL lies above it, at alpha < 1, within BIN_FILL_EVAL_CAP (150) KL
    evaluations; if a bin is still thin the cap is raised ONCE to BIN_FILL_EVAL_CAP_RAISED (300, total) and pass 2
    continues with the untried candidates; if a bin is still thin, the A2-rev6 tier-1 scan: J8 candidates that are not
    among the 99 pool nulls (recorded alpha-1 KL, or scanned at alpha 1 up to BIN_FILL_SCAN_CAP evaluations for
    candidates the J8 search never reached), in pool order, whose alpha-1 KL lies inside the bin's window, that pass the
    overlap screen and the format checks, at alpha 1."""
    eng = ctx.eng
    nk = {k: v for k, v in null_kls(ctx.paths).items() if k in pn}
    tg = {FULL: ("full", kl_rf)}
    if (cal.get(H_KLMATCH) or {}).get("kl") is not None:
        tg[H_KLMATCH] = ("full", cal[H_KLMATCH]["kl"])
    for arm in (H_HOOKED, H_OFF):
        if arm in cal["kl"]:
            tg[arm] = ("full", cal["kl"][arm]["full"])
    tcap = getattr(ctx.args, "bin_fill_cap", None)                  # tests only: force the remedies
    caps = (BIN_FILL_EVAL_CAP, BIN_FILL_EVAL_CAP_RAISED) if tcap is None else (tcap, tcap)
    bins, fill = {}, {}
    st = {"evals": 0, "nxt": 1}
    ov = (overlap or {}).get("per_null") or {}
    for arm, (est, t) in tg.items():
        lo, hi = window(t, tol(ctx, BIN_TOL))
        mem = sorted(n for n, k in nk.items() if lo <= k <= hi)
        bins[arm] = {"target": t, "estimator": est, "window": [lo, hi], "pool_members": mem, "n_pool": len(mem),
                     "tried": [], "filled": [], "n_filled_raised_cap": 0, "n_tier1": 0, "n_tier3": 0}
    names = sorted(pn)

    def have(b):
        return [r for r, v in fill.items() if v.get("ok") and b["window"][0] <= v["kl"] <= b["window"][1]]

    def new_name():
        nm = f"{BIN_NULL_PREFIX}{st['nxt']:02d}"
        st["nxt"] += 1
        return nm

    def fill_pass(cap, raised):
        for arm in sorted(bins, key=lambda x: bins[x]["target"]):
            b = bins[arm]
            need = MIN_BIN - b["n_pool"] - len(have(b))
            done_src = {fill[x]["source"] for x in b["tried"]}
            for src in names:                                       # pool order; above the window only
                if need <= 0 or st["evals"] >= cap:
                    break
                if src in done_src or nk.get(src) is None or nk[src] <= b["window"][1]:
                    continue
                res = kl_match_common(klb, lambda al, d=pn[src]: register_b1(eng, TMP, [d], [al]), b["target"],
                                      tol(ctx, BIN_TOL), "full", BISECT_EVALS)
                st["evals"] += res["n_evals"]
                rec = {"source": src, "source_sha256": vec_sha(pn[src]), "bin": arm, "alpha": res["alpha"],
                       "kl": res["kl"], "ok": False, "n_evals": res["n_evals"], "reason": res["reason"],
                       "source_kl_alpha1": nk[src], "tier": 2, "raised_cap": raised}
                if res["ok"]:
                    register_b1(eng, TMP, [pn[src]], [res["alpha"]])
                    f = format_check(ctx, TMP, cal_pairs)
                    rec["format"] = f
                    rec["ok"] = f["ok"]
                    if not f["ok"]:
                        rec["reason"] = "format check failed"
                nm = new_name()
                fill[nm] = rec
                b["tried"].append(nm)
                if rec["ok"]:
                    b["filled"].append(nm)
                    b["n_filled_raised_cap"] += int(raised)
                    need -= 1

    def thin_bins():
        return [a for a, b in bins.items() if b["n_pool"] + len(have(b)) < MIN_BIN]

    fill_pass(caps[0], False)
    remedy = []
    if thin_bins():
        remedy.append(f"eval cap raised once to {caps[1]}")
        fill_pass(caps[1], True)
    tier1 = tier3 = None
    if thin_bins():
        remedy.append("A2-rev6 tier-1 scan of unused J8 candidates at alpha 1")
        tier1 = tier1_scan(ctx, klb, cal_pairs, bins, fill, have, thin_bins, new_name)
    if thin_bins():
        remedy.append("D90 tier 3: J8 candidates outside the pool above the window, at alpha < 1")
        tier3 = tier3_fill(ctx, klb, cal_pairs, bins, fill, have, thin_bins, new_name, tier1=tier1)
    for arm, b in bins.items():
        got = have(b)
        b["n_total"] = b["n_pool"] + len(got)
        b["thin"] = b["n_total"] < MIN_BIN
        srcs = b["pool_members"] + [fill[g]["source"] for g in got]
        b["overlap_max_cos"] = max([ov.get(x, {}).get("max", 0.0) for x in srcs] +
                                   [fill[g].get("overlap_max", 0.0) for g in got], default=None)
    # audit M2 / M9, re-audit N8: the pool nulls that get FC + P1 in s2 = screened pool nulls within +-30 % of any
    # smoke target (always a superset of every bin's pool members)
    run = sorted(set(n for n, k in nk.items() if any(abs(k - t) <= BIN_RUN_TOL * t for _, t in tg.values()))
                 | set(m for b in bins.values() for m in b["pool_members"]))
    cal["bins"] = {"done": True, "bins": bins, "min_bin": MIN_BIN, "tol": BIN_TOL, "n_evals": st["evals"],
                   "eval_cap": caps[0], "eval_cap_raised": caps[1], "remedy": remedy, "tier1": tier1, "tier3": tier3,
                   "run_pool_nulls": run, "run_tol": BIN_RUN_TOL,
                   "huihui_bin": "the h_hooked bin (target KL_full(h_hooked); audit m1 / B3)",
                   "rule": "pool members = overlap-screened A2 J8 nulls (alpha 1) with recorded KL within +-15 % of the "
                           "arm's KL; a bin under MIN_BIN gets pool nulls whose alpha-1 KL lies ABOVE it at alpha < 1 "
                           "(writes only), bisected into the window, format-checked, in pool order; never alpha > 1; "
                           "still thin: the cap raised once, then the tier-1 scan (re-audit N9)"}
    cal["bin_nulls"] = fill
    log("bins", "; ".join(f"{a}: {b['n_pool']} pool + {b['n_total'] - b['n_pool']} filled"
                          f"{' THIN' if b['thin'] else ''}" for a, b in bins.items())
        + f"; {len(run)} pool nulls to run in s2" + (f"; remedies: {remedy}" if remedy else ""))


def scan_allowed(n_evals, thin, cap=BIN_FILL_SCAN_CAP, cap_ext=BIN_FILL_SCAN_CAP_EXT):
    """D88 (pure): may the tier-1 scan spend one more alpha-1 KL evaluation? Up to `cap` (30) always; past it only while
    a bin is still thin, up to `cap_ext` (90) in total. Returns (allowed, in_extension)."""
    if n_evals < cap:
        return True, False
    return bool(thin and n_evals < cap_ext), bool(thin)


def tier1_scan(ctx, klb, cal_pairs, bins, fill, have, thin_bins, new_name, prev=None):
    """Re-audit N9 step 2 (A2-rev6 tier 1, frozen) as amended by D88 (post-smoke A2): J8 candidates not among the
    selected pool nulls, in pool order; recorded alpha-1 KL reused (a recorded G2 failure is skipped), unreached
    candidates scanned at alpha 1 up to BIN_FILL_SCAN_CAP (30) KL evaluations, and, if a bin is still thin then, the
    same scan continues up to BIN_FILL_SCAN_CAP_EXT (90) evaluations in total; a candidate whose alpha-1 KL lies inside
    a thin bin's window must pass the overlap screen and the format checks; accepted directions are saved in
    b1_dirs.pt['bin_fill_tier1']. `prev` = an earlier record of this scan on the same tree (recalibration): its scanned
    KLs, accepted and rejected candidates are reused, its evaluation count carries over, and the scan resumes."""
    from runa2.hostile_dir import NullPool
    eng, paths = ctx.eng, ctx.paths
    rows = read_jsonl(paths.results / "state_directions" / "null_candidates.jsonl")
    selected = {int(r["k"]) for r in rows if r.get("selected")}
    known = {int(r["k"]): float(r["kl"]) for r in rows if not r.get("selected") and r.get("g2_pass") is not False}
    failed = {int(r["k"]) for r in rows if not r.get("selected") and r.get("g2_pass") is False}
    pool = NullPool(ctx)
    r_perp = load_rh(paths)["r_h_perp"].float()
    rec = {"scan_cap": BIN_FILL_SCAN_CAP, "scan_cap_ext": BIN_FILL_SCAN_CAP_EXT, "scan_evals": 0, "scanned": {},
           "considered": 0, "accepted": [], "rejected": {}, "pool_size": len(pool.order)}
    if prev:
        rec.update({k: prev[k] for k in ("scan_evals", "considered") if k in prev})
        rec["scanned"] = dict(prev.get("scanned") or {})
        rec["accepted"] = list(prev.get("accepted") or [])
        rec["rejected"] = dict(prev.get("rejected") or {})
        rec["resumed_from_evals"] = rec["scan_evals"]
        for kk, v in rec["scanned"].items():
            known[int(kk)] = float(v)
    done_src = {v.get("source") for v in fill.values()} | set(rec["rejected"])
    dp = paths.results / "b1_dirs.pt"
    bd = torch.load(dp, map_location="cpu") if dp.exists() else {}
    saved = bd.setdefault("bin_fill_tier1", {})
    for k in range(len(pool.order)):
        if not thin_bins():
            break
        if k in selected or k in failed or f"j8k{k:04d}" in done_src:
            continue
        if k not in known:
            allowed, extended = scan_allowed(rec["scan_evals"], bool(thin_bins()))
            if extended:
                rec["scan_cap_extended"] = True                  # D88: continue up to 90 while a bin is thin
            if not allowed:                                      # unreached candidates come after every evaluated one
                rec["scan_cap_hit"] = True
                break
            d = pool.direction(k)
            register_b1(eng, TMP, [d / d.norm()], [1.0])
            kv = klb.both(TMP)["full"]; klb.cache.pop(TMP, None)
            known[k] = float(kv)
            rec["scan_evals"] += 1
            rec["scanned"][str(k)] = known[k]
        kl1 = known[k]
        hit = [a for a in thin_bins() if bins[a]["window"][0] <= kl1 <= bins[a]["window"][1]]
        if not hit:
            continue
        rec["considered"] += 1
        d = pool.direction(k)
        d = d / d.norm()
        src = f"j8k{k:04d}"
        ovr = pool_overlap(paths, {src: d}, r_perp)
        if ovr["excluded"]:
            rec["rejected"][src] = "overlap screen"
            continue
        register_b1(eng, TMP, [d], [1.0])
        f = format_check(ctx, TMP, cal_pairs)
        if not f["ok"]:
            rec["rejected"][src] = "format check failed"
            continue
        nm = new_name()
        fill[nm] = {"source": src, "source_sha256": vec_sha(d), "bin": hit[0], "alpha": 1.0, "kl": kl1, "ok": True,
                    "n_evals": 0 if str(k) not in rec["scanned"] else 1, "reason": "tier-1 (alpha 1 in the window)",
                    "source_kl_alpha1": kl1, "tier": 1, "candidate_index": k, "format": f,
                    "overlap_max": ovr["per_null"][src]["max"]}
        saved[src] = d.clone()
        rec["accepted"].append(nm)
        for a in hit:
            bins[a]["n_tier1"] += 1
    torch.save(bd, dp)
    eng.arms.specs.pop(TMP, None)
    return rec


def tier3_fill(ctx, klb, cal_pairs, bins, fill, have, thin_bins, new_name, tier1=None, prev=None):
    """D90 (post-smoke, pre-freeze amendment A3): for a bin still thin after the alpha-1 tier-1 scan, J8 candidates
    outside the 99 selected pool nulls whose recorded (or tier-1-scanned) alpha-1 KL lies ABOVE the bin's window, in
    pool order (thin bins in order of their target), at alpha < 1 bisected into the window by D16's rule
    (`kl_match_common`: alpha = 1 first, then J9-style bisection, never alpha > 1), after the overlap screen, with the
    format checks (G2 + G-FC mass); until the bin reaches MIN_BIN or BIN_FILL_TIER3_CAP (40) KL evaluations are spent
    in all; members are tagged tier 3. A recorded G2 failure at alpha 1 does not exclude a candidate (alpha < 1 is a
    different arm; G2 is re-run at the final alpha). `prev` = an earlier record (recalibration): tried candidates are not
    retried and its evaluation count carries over."""
    from runa2.hostile_dir import NullPool
    eng, paths = ctx.eng, ctx.paths
    rows = read_jsonl(paths.results / "state_directions" / "null_candidates.jsonl")
    selected = {int(r["k"]) for r in rows if r.get("selected")}
    known = {int(r["k"]): float(r["kl"]) for r in rows if not r.get("selected")}
    for kk, v in ((tier1 or {}).get("scanned") or {}).items():
        known[int(kk)] = float(v)
    rec = {"eval_cap": BIN_FILL_TIER3_CAP, "evals": 0, "tried": {}, "accepted": []}
    if prev:
        rec.update({"evals": prev.get("evals", 0), "tried": dict(prev.get("tried") or {}),
                    "accepted": list(prev.get("accepted") or []), "resumed_from_evals": prev.get("evals", 0)})
    overlap_rej = {s_ for s_, why in ((tier1 or {}).get("rejected") or {}).items() if why == "overlap screen"}
    pool = NullPool(ctx)
    r_perp = load_rh(paths)["r_h_perp"].float()
    dp = paths.results / "b1_dirs.pt"
    bd = torch.load(dp, map_location="cpu") if dp.exists() else {}
    saved = bd.setdefault("bin_fill_tier1", {})                  # the J8-candidate directions used by any bin fill
    for arm in sorted(thin_bins(), key=lambda x: bins[x]["target"]):
        b = bins[arm]
        for k in sorted(known):
            if arm not in thin_bins():
                break
            left = BIN_FILL_TIER3_CAP - rec["evals"]
            if left < 2:                                          # alpha 1 + at least one bisection step
                rec["cap_hit"] = True
                break
            src = f"j8k{k:04d}"
            used = {v.get("source") for v in fill.values()}
            if k in selected or k >= len(pool.order) or src in used or src in rec["tried"] or src in overlap_rej:
                continue
            if known[k] <= b["window"][1]:
                continue
            d = pool.direction(k)
            d = d / d.norm()
            ovr = pool_overlap(paths, {src: d}, r_perp)
            if ovr["excluded"]:
                rec["tried"][src] = {"bin": arm, "reason": "overlap screen"}
                continue
            res = kl_match_common(klb, lambda al, d=d: register_b1(eng, TMP, [d], [al]), b["target"],
                                  tol(ctx, BIN_TOL), "full", min(BISECT_EVALS, left - 1))
            rec["evals"] += res["n_evals"]
            t = {"bin": arm, "alpha": res["alpha"], "kl": res["kl"], "n_evals": res["n_evals"], "reason": res["reason"]}
            if res["ok"]:
                register_b1(eng, TMP, [d], [res["alpha"]])
                f = format_check(ctx, TMP, cal_pairs)
                if f["ok"]:
                    nm = new_name()
                    fill[nm] = {"source": src, "source_sha256": vec_sha(d), "bin": arm, "alpha": res["alpha"],
                                "kl": res["kl"], "ok": True, "n_evals": res["n_evals"],
                                "reason": "tier 3 (alpha < 1, bisected into the window; D90)",
                                "source_kl_alpha1": known[k], "tier": 3, "candidate_index": k, "format": f,
                                "overlap_max": ovr["per_null"][src]["max"]}
                    saved[src] = d.clone()
                    rec["accepted"].append(nm)
                    for a_ in bins:
                        if bins[a_]["window"][0] <= res["kl"] <= bins[a_]["window"][1]:
                            bins[a_]["n_tier3"] = bins[a_].get("n_tier3", 0) + 1
                    t["accepted_as"] = nm
                else:
                    t["reason"] = "format check failed"
            rec["tried"][src] = t
    torch.save(bd, dp)
    eng.arms.specs.pop(TMP, None)
    return rec


RECALIBRATE_STEPS = ("multi_r", "bins")


def resume_bins(ctx, klb, cal, cal_pairs):
    """D88 on an existing smoke tree: every bin keeps its pool members and fills; a bin still thin continues the tier-1
    scan from where it stopped (its scanned KLs, accepted and rejected candidates and its evaluation count carry over)
    up to BIN_FILL_SCAN_CAP_EXT evaluations in total, then D90's tier 3 (resuming its own record); bin counts, thin
    flags and overlaps are then recomputed."""
    B, fill = cal["bins"], cal.setdefault("bin_nulls", {})
    bins = B["bins"]
    ov = (cal.get("pool_overlap") or {}).get("per_null") or {}

    def have(b):
        return [r for r, v in fill.items() if v.get("ok") and b["window"][0] <= v["kl"] <= b["window"][1]]

    def thin_bins():
        return [a for a, b in bins.items() if b["n_pool"] + len(have(b)) < MIN_BIN]
    thin0 = thin_bins()
    rec = {"thin_before": thin0, "n_total_before": {a: b.get("n_total") for a, b in bins.items()}}
    if thin0:
        st = {"nxt": 1 + max([int(n[len(BIN_NULL_PREFIX):]) for n in fill] or [0])}

        def new_name():
            nm = f"{BIN_NULL_PREFIX}{st['nxt']:02d}"
            st["nxt"] += 1
            return nm
        for b in bins.values():
            b.setdefault("n_tier1", 0)
        t1_before = (B.get("tier1") or {}).get("scan_evals", 0)
        B["tier1"] = tier1_scan(ctx, klb, cal_pairs, bins, fill, have, thin_bins, new_name, prev=B.get("tier1"))
        rem = B.setdefault("remedy", [])
        msg = f"D88 (post-smoke amendment A2): tier-1 scan continued up to {BIN_FILL_SCAN_CAP_EXT} evaluations"
        if msg not in rem and B["tier1"].get("scan_evals", 0) > t1_before:
            rem.append(msg)
        if thin_bins():
            for b in bins.values():
                b.setdefault("n_tier3", 0)
            B["tier3"] = tier3_fill(ctx, klb, cal_pairs, bins, fill, have, thin_bins, new_name, tier1=B["tier1"],
                                    prev=B.get("tier3"))
            msg = "D90 (post-smoke amendment A3): tier 3, J8 candidates outside the pool above the window, at alpha < 1"
            if msg not in rem:
                rem.append(msg)
        rec["tier1_evals"] = B["tier1"].get("scan_evals")
        rec["tier3_evals"] = (B.get("tier3") or {}).get("evals")
        for a, b in bins.items():
            got = have(b)
            b["n_total"] = b["n_pool"] + len(got)
            b["thin"] = b["n_total"] < MIN_BIN
            srcs = b["pool_members"] + [fill[g]["source"] for g in got]
            b["overlap_max_cos"] = max([ov.get(x, {}).get("max", 0.0) for x in srcs] +
                                       [fill[g].get("overlap_max", 0.0) for g in got], default=None)
    rec["thin_after"] = thin_bins()
    rec["n_total_after"] = {a: b.get("n_total") for a, b in bins.items()}
    return rec


def stage_b1_recalibrate(ctx):
    """D87 / D88 (post-smoke, pre-freeze amendments A1 / A2): re-run ONLY the named calibration steps on an existing
    smoke tree (`--recalibrate multi_r,bins`), leaving every other calibration record untouched. multi_r: the
    incremental rule (D87); its KL and G-FC mass on the calibration pairs are (re)computed; h_hooked's validation
    refusal is carried over when it was measured under the current recipe. bins: D88's continued tier-1 scan and D90's
    tier 3 for bins that are still thin. The superseded multi_r record is kept under cal['amendments']. Then rerun plan_b1 and
    smoke_summary_b1 (artefact shas are recomputed there)."""
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    steps = [x.strip() for x in str(getattr(a, "recalibrate", None) or "").split(",") if x.strip()]
    bad = [x for x in steps if x not in RECALIBRATE_STEPS]
    if not steps or bad:
        raise SystemExit(f"b1_recalibrate needs --recalibrate with steps from {RECALIBRATE_STEPS} (got {steps})")
    cal = read_json(cal_path(paths))
    if not cal or not (cal.get("bins") or {}).get("done"):
        raise SystemExit("b1_recalibrate needs a finished smoke calibration (results/calibration_b1.json)")
    rh = load_rh(paths)
    if rh is None or cal.get("r_h_sha256") != rh["r_h_sha256"]:
        raise SystemExit("b1_recalibrate: geometry/r_h.pt does not match the calibration")
    r_hat, r_perp = load_rhat(paths), rh["r_h_perp"].float()
    save = lambda: write_json(cal_path(paths), cal)
    kl_rf, _ = targets(paths)
    klb = KLB1(ctx)
    register_b1_arms(eng, paths)
    cal_pairs = calibration_pairs(paths, FC_CAL_PAIRS)
    amend = cal.setdefault("amendments", {})
    t0 = time.time()
    if "multi_r" in steps:
        old = cal.get(MULTI_R) or {}
        if "A1_multi_r" not in amend:
            amend["A1_multi_r"] = {"decision": "D87", "superseded_record": old}
        g = old.get("g_fid_precheck_val_refusal_h_hooked")
        keep = g if (g and g.get("recipe") == cal.get("h_hooked_recipe")) else None
        cal[MULTI_R] = step_multi_r(ctx, r_hat, r_perp, klb, kl_rf, keep_gfid=keep)
        save()
        eng.arms.specs.pop(MULTI_R, None)
        register_b1_arms(eng, paths, log_fn=None, only={MULTI_R})
        fm = cal.setdefault("fc_mass_calibration", {})
        if eng.arms.has(MULTI_R):
            cal[MULTI_R]["kl"] = klb.both(MULTI_R)
            cal["kl"][MULTI_R] = cal[MULTI_R]["kl"]
            fm[MULTI_R] = calibration_mass(eng, MULTI_R, cal_pairs, ["AB", "12"])
        else:
            cal["kl"].pop(MULTI_R, None)
            fm.pop(MULTI_R, None)
        amend["A1_multi_r"]["rerun_seconds"] = time.time() - t0
        save()
    if "bins" in steps:
        t1 = time.time()
        r = resume_bins(ctx, klb, cal, cal_pairs)
        r["decision"] = "D88" if "A2_bins" not in amend else "D88 + D90"
        r["rerun_seconds"] = time.time() - t1
        amend["A2_bins" if "A2_bins" not in amend else "A3_bins"] = r
        save()
    eng.arms.specs.pop(TMP, None)
    log("b1_recalibrate", f"steps {steps} done: multi_r chosen {(cal.get(MULTI_R) or {}).get('chosen')}; bins "
        f"{ {k: (v.get('n_total'), v.get('thin')) for k, v in cal['bins']['bins'].items()} }")
    return cal
