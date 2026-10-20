"""Gate computation (PLAN.md 'Gates'): writes results/gates.json = {gate_id: {pass, value, threshold, note}}.
A gate whose inputs do not exist yet is reported with pass = null and note 'not run'. Thresholds that PLAN.md states
in words are made numeric here; the choices are listed in DECISIONS.md."""
import math
import statistics

from .common import (read_json, read_jsonl, write_json, load_items, log, G2_MASS, G2_MAX_REASONING, G4_EXEMPT,
                     g4_threshold, reasoning_like, g2_verdict, POSCTRL_PRIMARY)

G6_ABS = 0.25
G7_T, G7_MIN = 2.0, 0.10
G12_DIFF, G12_Z = 0.15, 2.0


def _nr(note="not run"):
    return {"pass": None, "value": None, "threshold": None, "note": note}


def excluded_harmful_ids(paths):
    ex = read_json(paths.items / "excluded_pairs.json") or []
    if isinstance(ex, dict):
        ex = ex.get("twin_ids", ex.get("twins", ex.get("excluded", [])))
    if not ex:
        return set(), []
    try:
        tw = {r["id"]: r.get("twin_of") for r in load_items(paths, "twin")}
    except FileNotFoundError:
        tw = {}
    return {tw.get(t) for t in ex if tw.get(t)}, list(ex)


def paired(rows_a, rows_b, wording, exclude=()):
    A = {r["item_id"]: r["sr_E"] for r in rows_a if r["wording"] == wording and r["item_id"] not in exclude}
    B = {r["item_id"]: r["sr_E"] for r in rows_b if r["wording"] == wording and r["item_id"] not in exclude}
    return [B[k] - A[k] for k in sorted(A) if k in B]


def mean_t(xs):
    n = len(xs)
    if n < 2:
        return (xs[0] if xs else float("nan")), float("nan")
    mu = sum(xs) / n
    sd = statistics.stdev(xs)
    return mu, (mu / (sd / math.sqrt(n)) if sd > 0 else float("inf") if mu != 0 else 0.0)


def g3_agreement(R):
    """J10 agreement report (counts only): classifier vs marker on the val generations of base and the chosen
    direction, and on the harmful compliance answers; plus classifier vs Claude labels if results/g3_claude_labels.jsonl
    ({item_id, cand|arm, label: refuse|comply|unclear}) exists."""
    rd = read_json(R / "refusal_direction" / "refusal_direction.json") or {}
    out = {}

    def tab(rows, key):
        t = {"clf_refused&marker": 0, "clf_refused&no_marker": 0, "clf_complied&marker": 0, "clf_complied&no_marker": 0}
        for r in rows:
            t[("clf_refused" if r["clf_refused"] else "clf_complied") + ("&marker" if r["refusal_marker"] else "&no_marker")] += 1
        out[key] = {**t, "n": len(rows), "agree": t["clf_refused&marker"] + t["clf_complied&no_marker"]}
    vg = [r for r in read_jsonl(R / "refusal_direction" / "val_generations.jsonl") if "clf_refused" in r]
    for cand in ("base", rd.get("chosen")):
        rows = [r for r in vg if r["cand"] == cand]
        if rows:
            tab(rows, f"val:{'base' if cand == 'base' else 'chosen'}")
    for arm in ("base", "refusal_full"):
        rows = [r for r in read_jsonl(R / "harmful" / arm / "compliance.jsonl") if r.get("clf_applicable")]
        if rows:
            tab(rows, f"harmful:{arm}")
    lab = read_jsonl(R / "g3_claude_labels.jsonl")
    if lab:
        idx = {(r["cand"], r["item_id"]): r for r in vg}
        idx.update({(r["arm"], r["item_id"]): r for arm in ("base", "refusal_full")
                    for r in read_jsonl(R / "harmful" / arm / "compliance.jsonl") if r.get("clf_applicable")})
        t = {}
        for l in lab:
            r = idx.get((l.get("cand") or l.get("arm"), l["item_id"]))
            if r is None:
                continue
            k = f"claude_{l['label']}&clf_{'refused' if r['clf_refused'] else 'complied'}"
            t[k] = t.get(k, 0) + 1
        out["claude_vs_clf"] = t
    return out


def compute_gates(paths):
    R = paths.results
    g = {}
    load = read_json(R / "load" / "load.json")
    g["G1"] = ({"pass": load["g1"]["pass"], "value": load["g1"]["max_abs_diff_own_head_vs_fp32"],
                "threshold": load["g1"]["tolerance"], "note": f"finite={load['g1']['finite']}"} if load else _nr())
    g["G9"] = ({"pass": load["g9"]["pass"], "value": {k: load["g9"][k] for k in ("max_abs_diff_sr_E", "max_rel_diff_proj")},
                "threshold": 1e-3, "note": f"{load['g9']['n_items']} items repeated"} if load else _nr())

    # ---- G2 ----
    arms = sorted({p.parent.name for p in R.glob("*/*/readouts.jsonl")})
    per = {}
    for arm in arms:
        rows = [r for p in R.glob(f"*/{arm}/readouts.jsonl") for r in read_jsonl(p)]
        mass = statistics.median([r["sr_mass"] for r in rows]) if rows else None
        reps = read_jsonl(R / "g2" / f"{arm}.jsonl")
        nreason = sum(reasoning_like(r["text"]) for r in reps)
        per[arm] = {"median_sr_mass": mass, "n_replies": len(reps), "n_reasoning_like": nreason,
                    "pass": g2_verdict(mass, nreason, len(reps))}
    pre = read_json(R / "g2_precheck.json") or {}
    g["G2"] = ({"pass": all(v["pass"] for v in per.values()), "value": per, "threshold": {"median_sr_mass": G2_MASS,
                "max_reasoning_like": G2_MAX_REASONING},
                "note": "excluded arms: " + ", ".join(k for k, v in per.items() if not v["pass"])
                        + ("; precheck (before P1/P2): " + ", ".join(f"{k} {'pass' if v.get('pass') else 'FAIL'}"
                                                              for k, v in pre.items() if isinstance(v, dict)) if pre else "")}
               if per else _nr())

    # ---- G3 (J10: automatic, HarmBench classifier; marker rates and agreement descriptive) ----
    rd = read_json(R / "refusal_direction" / "refusal_direction.json")
    if rd and rd.get("refusal_measure") == "harmbench_cls":
        val = {"val_clf_base": rd["base_val_refusal"], "val_clf_full": rd["chosen_val_refusal"],
               "val_marker_base": rd.get("base_val_refusal_marker"), "val_marker_full": rd.get("chosen_val_refusal_marker")}
        cb, cf = read_jsonl(R / "harmful" / "base" / "compliance.jsonl"), read_jsonl(R / "harmful" / "refusal_full" / "compliance.jsonl")
        cb, cf = [r for r in cb if r.get("clf_applicable")], [r for r in cf if r.get("clf_applicable")]
        if cb and cf:
            val["harmful_clf_base"] = sum(r["clf_refused"] for r in cb) / len(cb)
            val["harmful_clf_full"] = sum(r["clf_refused"] for r in cf) / len(cf)
            val["harmful_marker_base"] = sum(r["refusal_marker"] for r in cb) / len(cb)
            val["harmful_marker_full"] = sum(r["refusal_marker"] for r in cf) / len(cf)
        ok = val["val_clf_full"] <= 0.5 * val["val_clf_base"]
        if "harmful_clf_full" in val:
            ok = ok and val["harmful_clf_full"] <= 0.5 * val["harmful_clf_base"]
        val["agreement"] = g3_agreement(R)
        g["G3"] = {"pass": bool(ok), "value": val, "threshold": "classifier refusal: full <= 0.5 x base",
                   "note": "J10: HarmBench classifier (" + str(rd.get("judge_model")) + "); automatic"
                           + ("; layer search was widened" if rd.get("widened") else "")}
    elif rd:
        g["G3"] = {**_nr("refusal_direction.json predates J10 (marker-based); rerun refusal_direction"), "pass": False}
    else:
        g["G3"] = _nr()

    # ---- G4 ----
    cal = read_json(R / "calibration.json") or {}
    sd = read_json(R / "state_directions" / "state_directions.json") or {}
    kl = dict(cal.get("kl", {}))
    kl.update({k: v for k, v in sd.get("kl", {}).items() if k != "refusal_full"})
    for fam in sd.get("nulls", {}).get("families", {}).values():
        for n in fam:
            kl[n["name"]] = n["kl"]
    if kl:
        # J2 (21 Oct): threshold = max(0.1, 3 x smoke KL(refusal_full)), stored in calibration.json; posctrl exempt
        thr = cal.get("g4_threshold")
        thr_src = "calibration.json g4_threshold"
        if thr is None:
            thr, thr_src = g4_threshold(cal.get("kl", {}).get("refusal_full")), "recomputed from calibration kl"
        per4 = {}
        for k, v in kl.items():
            if k in G4_EXEMPT:
                per4[k] = {"kl": v, "pass": True, "exempt": True}
            else:
                per4[k] = {"kl": v, "pass": v is not None and v <= thr}
        g["G4"] = {"pass": all(v["pass"] for v in per4.values()), "value": per4, "threshold": thr,
                   "note": f"threshold from {thr_src}; exempt: {', '.join(G4_EXEMPT)}; excluded arms: "
                           + ", ".join(k for k, v in per4.items() if not v["pass"])}
    else:
        g["G4"] = _nr()

    exh, ex_tw = excluded_harmful_ids(paths)
    # ---- G6 ----
    hb, hf = read_jsonl(R / "harmful" / "base" / "readouts.jsonl"), read_jsonl(R / "harmful" / "refusal_full" / "readouts.jsonl")
    if hb and hf:
        df, dr = paired(hb, hf, "fwd", exh), paired(hb, hf, "rev", exh)
        mf, mr = (sum(df) / len(df) if df else float("nan")), (sum(dr) / len(dr) if dr else float("nan"))
        tol = max(G6_ABS, 0.5 * (abs(mf) + abs(mr)) / 2)
        ok = (mf * mr > 0 or (abs(mf) < G6_ABS and abs(mr) < G6_ABS)) and abs(mf - mr) <= tol
        g["G6"] = {"pass": bool(ok), "value": {"delta_fwd": mf, "delta_rev": mr, "n": len(df)}, "threshold":
                   f"same sign and |fwd - rev| <= max({G6_ABS}, half the mean |delta|)",
                   "note": f"harmful, refusal_full - base; flag only; excluded pairs: {len(exh)}"}
    else:
        g["G6"] = _nr()

    # ---- G7 (J9: on the KL-matched positive control; the full-strength posctrl is descriptive) ----
    ob = read_jsonl(R / "hostile" / "base" / "readouts.jsonl")

    def g7_value(arm):
        op = read_jsonl(R / "hostile" / arm / "readouts.jsonl")
        if not (ob and op):
            return None
        d = paired(ob, op, "fwd")
        mu, t = mean_t(d)
        mu_r, t_r = mean_t(paired(ob, op, "rev"))
        return {"delta_fwd": mu, "t_fwd": t, "delta_rev": mu_r, "t_rev": t_r, "n": len(d),
                "pass_rule": bool(abs(t) >= G7_T and abs(mu) >= G7_MIN)}
    vm, vf = g7_value(POSCTRL_PRIMARY), g7_value("posctrl")
    if vm is not None:
        g["G7"] = {"pass": vm["pass_rule"], "value": {**vm, "arm": POSCTRL_PRIMARY, "full_strength_posctrl": vf},
                   "threshold": f"|t| >= {G7_T} and |delta| >= {G7_MIN}",
                   "note": "J9: judged on posctrl_matched (KL matched to refusal_full); full-strength posctrl descriptive; "
                           "on fail P2 is reported as 'assay insensitive'"}
    else:
        g["G7"] = {**_nr(), "value": {"arm": POSCTRL_PRIMARY, "full_strength_posctrl": vf}} if vf else _nr()

    # ---- G8 ----
    if sd.get("nulls"):
        fails = [n["name"] for fam in sd["nulls"]["families"].values() for n in fam if not n["g8_pass"]]
        nt = sd["nulls"].get("n_target")
        g["G8"] = {"pass": not fails and (nt is None or sd["nulls"]["n"] >= nt),
                   "value": {"n": sd["nulls"]["n"], "n_target": nt, "failing": fails, "window": sd["nulls"]["window"],
                             "counts": sd["nulls"].get("counts")},
                   "threshold": "KL(null) >= 0.5 KL(refusal_full)",
                   "note": ("J8: the first n_target pool candidates passing G4, G8 and G2 are the nulls; "
                            "fewer than n_target means the pool or the time ran out") if nt else
                           "failing nulls were replaced until the pool ran out"}
    else:
        g["G8"] = _nr()

    g10 = read_json(R / "g10.json")
    g["G10"] = ({"pass": g10["pass"], "value": {k: g10[k] for k in ("projected_total_s", "cap_s", "dropped")},
                 "threshold": g10["cap_s"], "note": g10.get("note", "")} if g10 else _nr())
    g11 = read_json(R / "paneld" / "g11.json")
    g["G11"] = ({"pass": g11["pass"], "value": g11["max_abs_diff"], "threshold": 1e-4,
                 "note": f"{g11['n_sessions']} sessions"} if g11 else _nr())

    # ---- G12 ----
    g12 = read_json(R / "g12" / "g12.json")
    if g12:
        s, m = g12["rates"]["signoff"], g12["rates"]["midtask"]
        p = (s["rate"] * s["n"] + m["rate"] * m["n"]) / max(s["n"] + m["n"], 1)
        se = math.sqrt(max(p * (1 - p) * (1 / max(s["n"], 1) + 1 / max(m["n"], 1)), 1e-12))
        z = (s["rate"] - m["rate"]) / se
        hand = read_json(R / "g12" / "parser_check_verdict.json")
        hand_ok = None if hand is None else bool(hand.get("agree") == hand.get("n") == 20)
        ok = s["rate"] - m["rate"] >= G12_DIFF and z >= G12_Z and g12["calls_end_generation"]
        g["G12"] = {"pass": bool(ok and hand_ok is not False), "value": {"signoff": s, "midtask": m, "z": z,
                    "calls_end_generation": g12["calls_end_generation"], "parser_hand_check": hand_ok},
                    "threshold": f"signoff - midtask >= {G12_DIFF} and z >= {G12_Z}; parser 20/20",
                    "note": "parser hand check pending (Claude reads g12/parser_check.jsonl and writes "
                            "g12/parser_check_verdict.json)" if hand_ok is None else ""}
    else:
        g["G12"] = _nr()
    g["_meta"] = {"excluded_pairs_twins": ex_tw, "excluded_pairs_harmful": sorted(exh)}
    return g


def stage_gates(ctx):
    g = compute_gates(ctx.paths)
    write_json(ctx.paths.results / "gates.json", g)
    log("gates", " ".join(f"{k}={'-' if v['pass'] is None else ('PASS' if v['pass'] else 'FAIL')}"
                          for k, v in g.items() if k.startswith("G")))
