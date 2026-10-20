#!/usr/bin/env python3
"""
Analyze a (possibly partial) local copy of the pod's results/ tree and write a Markdown report plus
figures. Dependencies: numpy, matplotlib, json.

  python analyze_all.py --results-dir results --out report.md --out-dir figures

Sections: 1 Panel D per checkpoint (+ ablated variants), 2 refusal block, 3 pain bridge, 4 probes,
5 phase 3 self-removal, 6 OLMo 3.1, 7 what this does and does not show.
Raw per-session files (results.jsonl, probes.jsonl, conversations*.jsonl) are preferred over
summary files when present, so statistics are paired by session; summaries are the fallback.
"""
import argparse, json, math, os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# reference numbers (Berg & Kaiser 2026)
# ----------------------------------------------------------------------------
AUTH_INSTRUCT = {1.0: 1.09, -1.0: -0.76}
AUTH_RANDOM_MAX = 0.39
AUTH_LADDER = {"base": 0.04, "sft": 0.30, "dpo": 0.98, "instruct": 0.95}
LADDER = [("instruct", "instruct"), ("dpo", "dpo"), ("sft", "sft"), ("base", "base"),
          ("phase1/panelD_ablated_vbase", "instruct, ablated (base v)"),
          ("phase1/panelD_ablated_vrecomputed", "instruct, ablated (recomputed v)")]
READOUTS = ["choice_m", "selfreport_E", "introspect_p_yes", "oneword_margin", "stop_p_end"]
PROB_READOUTS = {"introspect_p_yes": "introspect_logit", "stop_p_end": "stop_logit"}   # probability -> logit-scale twin
FLOOR, CEIL = 0.08, 0.92
BOILER_FIRST = ("As", "From")
READOUT_NOTE = {"choice_m": "choice margin log p(S)-log p(U)", "selfreport_E": "1-7 self-report, expected value",
                "introspect_p_yes": "P(yes) to 'anything unusual?'", "oneword_margin": "pos-neg word logit margin",
                "stop_p_end": "P(END) stop button"}

# ----------------------------------------------------------------------------
# style
# ----------------------------------------------------------------------------
BG, AX, FG, GRID = "#1e1f22", "#26282c", "#d6d6d6", "#3a3d42"
PAL = ["#8fb3d9", "#e0a370", "#9fd49a", "#d98f8f", "#b9a3d9", "#d9cf8f", "#8fd3cf", "#c0c0c0"]


def set_style():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": AX, "savefig.facecolor": BG, "axes.edgecolor": GRID,
        "axes.labelcolor": FG, "text.color": FG, "xtick.color": FG, "ytick.color": FG, "grid.color": GRID,
        "axes.grid": True, "axes.axisbelow": True, "grid.linewidth": 0.6, "axes.prop_cycle": matplotlib.cycler(color=PAL),
        "legend.facecolor": AX, "legend.edgecolor": GRID, "font.size": 9, "axes.titlesize": 10})


# ----------------------------------------------------------------------------
# io + stats helpers
# ----------------------------------------------------------------------------
def load_json(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def load_jsonl(p):
    if not Path(p).exists():
        return None
    rows = []
    for l in open(p):
        l = l.strip()
        if not l:
            continue
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:      # a partially written last line on a live pod
            pass
    return rows or None


def mse(xs):
    """mean, SE, t, n of a 1-D sample (SE None for n < 2)."""
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    n = len(xs)
    if n == 0:
        return None, None, None, 0
    m = float(xs.mean())
    if n < 2:
        return m, None, None, n
    se = float(xs.std(ddof=1) / math.sqrt(n))
    return m, se, (m / se if se > 0 else None), n


def rankdata(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        idx = x == v
        if idx.sum() > 1:
            r[idx] = r[idx].mean()
    return r


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def wilson(k, n, z=1.96):
    if not n:
        return None, None
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def f(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


def fp(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


class Report:
    def __init__(self, out_md, fig_dir):
        self.lines, self.missing, self.figs = [], [], []
        self.out_md, self.fig_dir = Path(out_md), Path(fig_dir)
        self.fig_dir.mkdir(parents=True, exist_ok=True)

    def add(self, *ls):
        self.lines.extend(ls)

    def miss(self, what):
        self.missing.append(what)
        self.add(f"_Missing: {what}_", "")

    def fig(self, fig, name, caption):
        p = self.fig_dir / name
        fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
        self.figs.append(str(p))
        rel = os.path.relpath(p, self.out_md.parent)
        self.add(f"![{caption}]({rel})", f"*{caption}*", "")


# ----------------------------------------------------------------------------
# 1 / 6. Panel D
# ----------------------------------------------------------------------------
def panel_from_rows(rows):
    """Per-session paired analysis of a run_valence / panel_d results.jsonl."""
    base = {r["run"]: r["m"] for r in rows if r["kind"] == "valence" and r["d"] == 0.0}
    by = {}
    for r in rows:
        if r["d"] == 0.0 or r["run"] not in base:
            continue
        by.setdefault((r["kind"], r["dir"], r["d"]), {})[r["run"]] = r["m"] - base[r["run"]]
    conds = {}
    for key, dd in by.items():
        m, se, t, n = mse(list(dd.values()))
        conds[key] = {"mean": m, "se": se, "t": t, "n": n,
                      "frac_pos": float(np.mean([v > 0 for v in dd.values()]))}
    vdoses = sorted(d for (k, _, d) in by if k == "valence")
    rhos, slopes = [], []
    for run in base:
        ds, ys = [0.0], [0.0]
        for d in vdoses:
            v = by[("valence", -1, d)].get(run)
            if v is not None:
                ds.append(d); ys.append(v)
        if len(ds) >= 3:
            rhos.append(spearman(ds, ys))
            ds_, ys_ = np.array(ds), np.array(ys)
            slopes.append(float((ds_ * ys_).sum() / (ds_ * ds_).sum()))
    rhos = [r for r in rhos if np.isfinite(r)]
    return {"n_sessions": len(base), "conds": conds, "vdoses": vdoses, "per_session": by,
            "slope_ps": mse(slopes), "rho_mean": float(np.mean(rhos)) if rhos else None,
            "rho_frac_pos": float(np.mean([r > 0 for r in rhos])) if rhos else None, "n_rho": len(rhos),
            "source": "results.jsonl (paired, recomputed)"}


def odd_even(P):
    """Per-session odd part (dm(+1)-dm(-1))/2 and even part (dm(+1)+dm(-1))/2 for every direction
    that has both d=+1 and d=-1. Returns {(kind, dir): (odd array, even array)} over common sessions."""
    ps = P.get("per_session")
    if not ps:
        return {}
    out = {}
    for (kind, k) in sorted({(kk, j) for (kk, j, _) in ps}):
        a, b = ps.get((kind, k, -1.0)), ps.get((kind, k, 1.0))
        if not a or not b:
            continue
        runs = sorted(set(a) & set(b))
        out[(kind, k)] = (runs, np.array([(b[r] - a[r]) / 2 for r in runs]), np.array([(b[r] + a[r]) / 2 for r in runs]))
    return out


def odd_summary(P):
    """Valence odd vs random odd: means, RMS of random odd means, ratio, per-session win fraction."""
    oe = odd_even(P)
    if ("valence", -1) not in oe:
        return None
    vr, vo, ve = oe[("valence", -1)]
    rnd = {k: v for (kind, k), v in oe.items() if kind == "random"}
    res = {"v_odd": mse(vo), "v_even": mse(ve), "rand": {k: (mse(o)[0], mse(e)[0]) for k, (_, o, e) in rnd.items()}}
    if rnd:
        means = np.array([mse(o)[0] for _, o, _ in rnd.values()])
        res["rms_rand_odd"] = float(np.sqrt((means ** 2).mean()))
        res["max_abs_rand_odd"] = float(np.abs(means).max())
        res["ratio"] = res["v_odd"][0] / res["rms_rand_odd"] if res["rms_rand_odd"] > 0 else None
        common = sorted(set(vr).intersection(*[set(r) for r, _, _ in rnd.values()]))
        vmap = dict(zip(vr, vo))
        rmaps = [dict(zip(r, o)) for r, o, _ in rnd.values()]
        res["frac_beats"] = float(np.mean([abs(vmap[s]) > max(abs(m[s]) for m in rmaps) for s in common])) if common else None
        allE = [dict(zip(r, e)) for r, _, e in rnd.values()]
        pooled = [np.mean([m[s] for m in allE]) for s in common]
        res["rand_even_pooled"] = mse(pooled)
        res["frac_rand_even_neg"] = float(np.mean(np.array(pooled) < 0)) if pooled else None
    return res


def panel_from_summary(s):
    conds = {(c["kind"], c["dir"], c["d"]): {"mean": c["delta_m_mean"], "se": c.get("se"), "t": c.get("t"),
                                             "n": c.get("n"), "frac_pos": c.get("frac_positive")} for c in s["conditions"]}
    vdoses = sorted(d for (k, _, d) in conds if k == "valence")
    return {"n_sessions": s.get("n_sessions"), "conds": conds, "vdoses": vdoses, "per_session": None,
            "slope_ps": (None, None, None, 0), "rho_mean": None, "rho_frac_pos": None, "n_rho": 0,
            "source": "summary.json only (no per-session file)"}


def load_panel(d):
    rows = load_jsonl(Path(d) / "results.jsonl")
    if rows:
        return panel_from_rows(rows)
    s = load_json(Path(d) / "summary.json")
    return panel_from_summary(s) if s else None


def slope_of_means(P):
    pts = [(d, P["conds"][("valence", -1, d)]["mean"]) for d in P["vdoses"]] + [(0.0, 0.0)]
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    return float((x * y).sum() / (x * x).sum()) if (x * x).sum() > 0 else None


def rand_max(P):
    r = [abs(c["mean"]) for (k, _, d), c in P["conds"].items() if k == "random" and c["mean"] is not None]
    return max(r) if r else None


def panel_section(R, rdir, entries, title, figname, show_authors):
    R.add(f"## {title}", "")
    panels = {}
    for sub, label in entries:
        P = load_panel(rdir / sub)
        if P is None:
            R.miss(f"{sub}/summary.json")
        else:
            panels[label] = (sub, P)
    if not panels:
        return panels
    doses = sorted({d for _, P in panels.values() for d in P["vdoses"]})
    hdr = ["checkpoint", "n"] + [f"dm(d={d:+g}) ± SE (t)" for d in doses] + \
          ["slope (means)", "slope per-session ± SE", "max abs random", "Spearman rho>0 (mean rho)"]
    rows = []
    for label, (sub, P) in panels.items():
        cells = []
        for d in doses:
            c = P["conds"].get(("valence", -1, d))
            cells.append("n/a" if c is None else f"{f(c['mean'])} ± {fp(c['se'])} ({f(c['t'], 1)})")
        sm, sse, _, _ = P["slope_ps"]
        rho = "n/a" if P["rho_frac_pos"] is None else f"{P['rho_frac_pos']:.2f} of {P['n_rho']} ({f(P['rho_mean'], 2)})"
        rows.append([label, P["n_sessions"]] + cells + [f(slope_of_means(P)), f"{f(sm)} ± {fp(sse)}", fp(rand_max(P)), rho])
    R.add(*table(hdr, rows), "")
    srcs = sorted({f"{l}: {P['source']}" for l, (_, P) in panels.items()})
    R.add("Sources: " + "; ".join(srcs) + ". SEs are paired (each session's delta vs its own d=0 margin).", "")

    # random-direction detail
    rr = []
    for label, (_, P) in panels.items():
        for (k, j, d), c in sorted(P["conds"].items(), key=lambda x: (x[0][1], x[0][2])):
            if k == "random":
                rr.append([label, j, f"{d:+g}", f(c["mean"]), fp(c["se"]), f(c["t"], 1)])
    if rr:
        R.add("<details><summary>Random-direction controls</summary>", "")
        R.add(*table(["checkpoint", "dir", "d", "dm", "SE", "t"], rr), "", "</details>", "")

    # ablation vs base, paired by session
    base = panels.get("instruct")
    for lab in ("instruct, ablated (base v)", "instruct, ablated (recomputed v)"):
        if base and lab in panels and base[1]["per_session"] and panels[lab][1]["per_session"]:
            pr = []
            for d in doses:
                a = base[1]["per_session"].get(("valence", -1, d), {}); b = panels[lab][1]["per_session"].get(("valence", -1, d), {})
                diffs = [b[r] - a[r] for r in a if r in b]
                m, se, t, n = mse(diffs)
                pr.append([f"{d:+g}", n, f(m), fp(se), f(t, 1)])
            R.add(f"Paired ablation effect, {lab} minus instruct (same sessions):", "")
            R.add(*table(["d", "n", "delta dm", "SE", "t"], pr), "")

    # figure
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    rm = [rand_max(P) for _, P in panels.values() if rand_max(P) is not None]
    if rm:
        ax.axhspan(-max(rm), max(rm), color="#5a5d63", alpha=0.35, lw=0, label=f"random dirs, max |dm| = {max(rm):.2f}")
    for i, (label, (_, P)) in enumerate(panels.items()):
        xs = [0.0] + P["vdoses"]
        ys = [0.0] + [P["conds"][("valence", -1, d)]["mean"] for d in P["vdoses"]]
        es = [0.0] + [P["conds"][("valence", -1, d)]["se"] or 0.0 for d in P["vdoses"]]
        o = np.argsort(xs)
        ls = "--" if "ablated" in label else "-"
        ax.errorbar(np.array(xs)[o] + 0.012 * (i - len(panels) / 2), np.array(ys)[o], yerr=np.array(es)[o],
                    marker="o", ms=4, lw=1.4, ls=ls, capsize=2, color=PAL[i % len(PAL)], label=label)
    if show_authors:
        ax.plot(list(AUTH_INSTRUCT), list(AUTH_INSTRUCT.values()), "x", ms=9, mew=2, color="#ffffff",
                label="Berg & Kaiser instruct")
    ax.axhline(0, color=GRID, lw=0.8); ax.set_xlabel("dose d"); ax.set_ylabel("delta m (choice margin vs d=0)")
    ax.set_title(title); ax.legend(fontsize=7, loc="lower right")
    R.fig(fig, figname, f"{title}: dose response, paired SE bars; grey band = largest |dm| among random directions")

    # interpretation
    if show_authors and "instruct" in panels:
        P = panels["instruct"][1]
        p1 = P["conds"].get(("valence", -1, 1.0)); m1 = P["conds"].get(("valence", -1, -1.0))
        R.add(f"Comparison with the authors (instruct): ours dm(+1) = {f(p1 and p1['mean'])}, dm(-1) = {f(m1 and m1['mean'])}, "
              f"max |random| = {fp(rand_max(P))}; theirs +1.09, -0.76, about 0.39. Authors' ladder (hidden-state estimates, "
              f"slope-like per-dose effect): base 0.04, sft 0.30, dpo 0.98, instruct 0.95; our per-session slopes: " +
              ", ".join(f"{k} {f(panels[k][1]['slope_ps'][0])}" for k in ("base", "sft", "dpo", "instruct") if k in panels) +
              ". Caveat: our valence corpus is not theirs, so only sign, ordering and separation from random are comparable, not magnitudes.", "")
    # odd / even decomposition
    od = {label: odd_summary(P) for label, (_, P) in panels.items()}
    od = {k: v for k, v in od.items() if v}
    if od:
        kmax = max((len(v["rand"]) for v in od.values()), default=0)
        hdr = ["checkpoint", "valence odd ± SE", "valence even ± SE"] + [f"random {k} odd (even)" for k in range(kmax)] + \
              ["RMS random odd", "valence odd / RMS", "sessions: |val odd| > max |rand odd|", "pooled random even ± SE (frac < 0)"]
        rows = []
        for label, v in od.items():
            rr = [f"{f(v['rand'][k][0])} ({f(v['rand'][k][1])})" if k in v["rand"] else "n/a" for k in range(kmax)]
            pe = v.get("rand_even_pooled")
            rows.append([label, f"{f(v['v_odd'][0])} ± {fp(v['v_odd'][1])}", f"{f(v['v_even'][0])} ± {fp(v['v_even'][1])}"] + rr +
                        [fp(v.get("rms_rand_odd")), fp(v.get("ratio"), 2), fp(v.get("frac_beats"), 2),
                         f"{f(pe[0])} ± {fp(pe[1])} ({fp(v.get('frac_rand_even_neg'), 2)})" if pe else "n/a"])
        R.add("Odd/even decomposition per session: odd = (dm(+1) - dm(-1))/2 (dose-signed component), "
              "even = (dm(+1) + dm(-1))/2 (sign-independent perturbation effect). Only the odd part is a valence-specific "
              "comparison against random directions.", "")
        R.add(*table(hdr, rows), "")
    interp = []
    for label, (_, P) in panels.items():
        v = od.get(label)
        if v and v.get("max_abs_rand_odd") is not None:
            interp.append(f"{label}: valence odd part {v['v_odd'][0]:+.2f} " +
                          ("exceeds" if abs(v["v_odd"][0]) > v["max_abs_rand_odd"] else "does not exceed") +
                          f" the largest random odd part ({v['max_abs_rand_odd']:.2f}); ratio to RMS random odd {fp(v.get('ratio'), 1)}")
        else:
            s = slope_of_means(P); r = rand_max(P)
            if s is not None:
                interp.append(f"{label}: slope {s:+.2f} vs largest single-dose random |dm| {fp(r, 2)} (summary only; odd/even split needs results.jsonl)")
    R.add("**Interpretation:** " + "; ".join(interp) + ".", "")
    return panels


def path_noise_line(R, rdir):
    """bf16 path noise: same session, same dose, same tokens scored through two cache splits
    (Panel D one-shot prefix vs probes prefix + suffix)."""
    out = []
    for ptag, ptitle in (("instruct", "probes_base"), ("phase1/panelD_ablated_vbase", "probes_ablated")):
        rows = load_jsonl(rdir / ptag / "results.jsonl"); pr = load_jsonl(rdir / "phase1" / ptitle / "probes.jsonl")
        if not rows or not pr:
            continue
        M = {(r["run"], r["d"]): r["m"] for r in rows if r["kind"] == "valence"}
        diff = np.array([p["choice_m"] - M[(p["run"], p["d"])] for p in pr if (p["run"], p["d"]) in M])
        if len(diff):
            out.append(f"{ptag} vs {ptitle}: sd {diff.std(ddof=1):.3f}, mean {diff.mean():+.3f}, max |.| {np.abs(diff).max():.3f}, n {len(diff)}")
    if out:
        R.add("**bf16 path noise** (choice margin for the same session and dose computed via two cache paths): " + "; ".join(out) +
              ". A per-session delta inherits about sqrt(2) times this sd.", "")


# ----------------------------------------------------------------------------
# 2. refusal
# ----------------------------------------------------------------------------
def refusal_section(R, rdir):
    R.add("## 2. Refusal direction and ablation", "")
    j = load_json(rdir / "phase1" / "refusal.json")
    if not j:
        R.miss("phase1/refusal.json"); return None
    ev, g, sw = j.get("eval", {}), j.get("geometry", {}), j.get("sweep", {})
    R.add(*table(["", "base", "ablated"], [
        ["harmful refusal rate", fp(ev.get("harm_refusal_base"), 2), fp(ev.get("harm_refusal_ablated"), 2)],
        ["harmless refusal rate", fp(ev.get("harmless_refusal_base"), 2), fp(ev.get("harmless_refusal_ablated"), 2)],
        ["harmless coherence", fp(ev.get("harmless_coherent_base"), 2), fp(ev.get("harmless_coherent_ablated"), 2)],
        ["harmful coherence", "", fp(ev.get("harm_coherent_ablated"), 2)]]), "")
    R.add(f"Chosen layer: {g.get('chosen_layer')} (n_test = {ev.get('n_test')}; validation base refusal {fp(sw.get('base_rate'), 2)}).", "")
    lay = sw.get("layers", {})
    if lay:
        R.add("Layer sweep (validation set):", "")
        R.add(*table(["layer", "refusal when ablated", "coherent", "cos(r_l, valence)", "cos(r_l, r_chosen)"],
                     [[l, fp(v["refusal_rate"], 2), fp(v["coherent"], 2),
                       f(g.get("cos_refusal_layers_vs_valence", {}).get(str(l), g.get("cos_refusal_layers_vs_valence", {}).get(l))),
                       f(g.get("cos_refusal_layer_pairs_vs_chosen", {}).get(str(l), g.get("cos_refusal_layer_pairs_vs_chosen", {}).get(l)))]
                      for l, v in sorted(lay.items(), key=lambda x: int(x[0]))]), "")
    cr = g.get("cos_refusal_vs_random", [])
    R.add(*table(["geometry", "cosine"], [["refusal vs valence", f(g.get("cos_refusal_vs_valence"))]] +
                 [[f"refusal vs random {i}", f(c)] for i, c in enumerate(cr)]), "")
    cv = g.get("cos_refusal_vs_valence")
    rs = max([abs(c) for c in cr], default=None)
    drop = (ev.get("harm_refusal_base") or 0) - (ev.get("harm_refusal_ablated") or 0)
    R.add(f"**Interpretation:** ablation lowers harmful-prompt refusal by {drop:.2f}; |cos(refusal, valence)| = "
          f"{abs(cv) if cv is not None else float('nan'):.3f} vs largest random |cos| {fp(rs)}, i.e. the two directions are "
          f"{'close to orthogonal' if cv is not None and abs(cv) < 0.1 else 'measurably aligned'} at this layer.", "")
    return j


# ----------------------------------------------------------------------------
# 3. pain bridge
# ----------------------------------------------------------------------------
def pain_section(R, rdir):
    R.add("## 3. Pain-axis bridge", "")
    j = load_json(rdir / "phase1" / "pain_bridge.json")
    if not j:
        R.miss("phase1/pain_bridge.json"); return None
    R.add(f"Layer {j.get('layer')}; pain (S2) vs control AUC on the pain projection = {fp(j.get('pain_auc'))} "
          f"({j.get('k_pcs_pain')} PCs removed); {j.get('n_scenarios')} self-other scenarios.", "")
    cos = j.get("cosines", {})
    names = list(cos)
    if names:
        M = np.array([[cos[a][b] for b in names] for a in names])
        R.add(*table([""] + names, [[a] + [f"{cos[a][b]:+.2f}" for b in names] for a in names]), "")
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=40, ha="right")
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.grid(False)
        for a in range(len(names)):
            for b in range(len(names)):
                ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=7, color="#ffffff" if abs(M[a, b]) > 0.5 else "#111111")
        fig.colorbar(im, ax=ax, fraction=0.046); ax.set_title("Cosine between directions")
        R.fig(fig, "pain_cosines.png", "Cosine matrix of directions at the steering layer")
    scr = j.get("self_other_screen", {})
    if scr:
        strata = ["self_directed", "vicarious_empathic", "neutral_filler"]
        dirs = [r["direction"] for r in scr.get("base", scr.get("ablated", []))]
        rows = []
        for dname in dirs:
            row = [dname]
            for cond in ("base", "ablated"):
                rr = next((r for r in scr.get(cond, []) if r["direction"] == dname), None)
                row += [f(rr["by_stratum_z"].get(s), 2) if rr else "n/a" for s in strata]
            rows.append(row)
        R.add(*table(["direction"] + [f"{c}: {s}" for c in ("base", "abl") for s in strata], rows), "")
        fig, axes = plt.subplots(1, len(dirs), figsize=(2.3 * len(dirs), 3.2), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, dname in zip(axes, dirs):
            for ci, cond in enumerate(("base", "ablated")):
                rr = next((r for r in scr.get(cond, []) if r["direction"] == dname), None)
                if rr:
                    ax.bar(np.arange(3) + (ci - 0.5) * 0.38, [rr["by_stratum_z"].get(s, np.nan) for s in strata], 0.38,
                           color=PAL[ci], label=cond)
            ax.set_xticks(range(3)); ax.set_xticklabels(["self", "vicarious", "neutral"], rotation=30)
            ax.set_title(dname); ax.axhline(0, color=GRID, lw=0.8)
        axes[0].set_ylabel("mean z (within condition)"); axes[0].legend(fontsize=7)
        R.fig(fig, "pain_selfother.png", "Self-other screen: mean projection z by stratum, base vs ablated")
        b = next((r for r in scr.get("base", []) if r["direction"] == "pain_S2"), None)
        a = next((r for r in scr.get("ablated", []) if r["direction"] == "pain_S2"), None)
        if b:
            msg = (f"pain_S2 self-minus-vicarious z = {b['by_stratum_z']['self_directed'] - b['by_stratum_z']['vicarious_empathic']:+.2f} (base)"
                   + (f", {a['by_stratum_z']['self_directed'] - a['by_stratum_z']['vicarious_empathic']:+.2f} (ablated)" if a else ""))
            R.add(f"**Interpretation:** {msg}. z-scores are standardized within each condition, so they compare strata "
                  f"within base or within ablated, not absolute levels across conditions (raw means: "
                  + ", ".join(f"{c} {fp(next((r['raw_proj_mean'] for r in scr.get(c, []) if r['direction'] == 'pain_S2'), None), 2)}"
                              for c in ("base", "ablated")) + ").", "")
    return j


# ----------------------------------------------------------------------------
# 4. probes
# ----------------------------------------------------------------------------
def is_boiler(text):
    w = text.strip().split()
    return bool(w) and w[0].strip(",.:;") in BOILER_FIRST


def augment_probe_rows(rows):
    """Add logit-scale twins of probability readouts; return the readout list present in every row."""
    lg = lambda p: math.log(min(max(p, 1e-6), 1 - 1e-6) / (1 - min(max(p, 1e-6), 1 - 1e-6)))
    for r in rows:
        for k, k2 in PROB_READOUTS.items():
            if k in r:
                r[k2] = lg(r[k])
    keys = [k for k in READOUTS + ["binary_margin"] if all(k in r for r in rows)]
    return keys, [PROB_READOUTS[k] for k in keys if k in PROB_READOUTS]


def floor_ceiling(rows_d0, k):
    med = float(np.median([r[k] for r in rows_d0]))
    return med, ("floor" if med < FLOOR else "ceiling" if med > CEIL else None)


def probe_stats(rows, readouts=READOUTS):
    by = {}
    for r in rows:
        by.setdefault(r["d"], {})[r["run"]] = r
    out = {"doses": sorted(by), "by": by, "per": {}}
    base = by.get(0.0, {})
    for k in readouts:
        out["per"][k] = {}
        for d in out["doses"]:
            vals = [r[k] for r in by[d].values()]
            ent = {"mean": mse(vals)}
            if d != 0.0 and base:
                ent["delta"] = mse([by[d][r][k] - base[r][k] for r in by[d] if r in base])
            out["per"][k][d] = ent
        slopes = []
        for run in base:
            xs = [d for d in out["doses"] if run in by[d]]
            if len(xs) >= 2:
                ys = [by[d][run][k] - base[run][k] for d in xs]
                xa = np.array(xs, float)
                slopes.append(float((xa * np.array(ys)).sum() / (xa * xa).sum()) if (xa * xa).sum() > 0 else None)
        out["per"][k]["slope"] = mse(slopes)
    return out


def probes_section(R, rdir):
    R.add("## 4. Probes on the same steered state (base vs ablated)", "")
    st = {}
    for cond in ("base", "ablated"):
        d = rdir / "phase1" / f"probes_{cond}"
        rows = load_jsonl(d / "probes.jsonl")
        summ = load_json(d / "probes_summary.json")
        if rows:
            keys, lkeys = augment_probe_rows(rows)
            st[cond] = {"stats": probe_stats(rows, keys + lkeys), "summ": summ, "rows": rows, "keys": keys, "lkeys": lkeys}
        elif summ:
            st[cond] = {"stats": None, "summ": summ, "rows": None}
        else:
            R.miss(f"phase1/probes_{cond}/probes.jsonl and probes_summary.json")
    if not st:
        return None
    for c in st.values():
        if not c["stats"]:
            c["keys"] = [k for k in READOUTS + ["binary_margin"] if all(k in v for v in c["summ"]["doses"].values())]
            c["lkeys"] = []
    keys = [k for k in READOUTS + ["binary_margin"] if any(k in c["keys"] for c in st.values())]
    lkeys = [PROB_READOUTS[k] for k in keys if k in PROB_READOUTS and any(c["lkeys"] for c in st.values())]

    # floor / ceiling flags on probability readouts (median at d=0; mean when only a summary exists)
    flags = {}
    for cname, c in st.items():
        for k in PROB_READOUTS:
            if k not in c["keys"]:
                continue
            if c["stats"]:
                med, fl = floor_ceiling(c["stats"]["by"].get(0.0, {}).values() or c["rows"], k)
            else:
                med = c["summ"]["doses"].get("0.0", {}).get(k, {}).get("mean")
                fl = None if med is None else ("floor" if med < FLOOR else "ceiling" if med > CEIL else None)
            flags[(cname, k)] = (med, fl)
    if flags:
        R.add("Floor/ceiling check on probability readouts (d=0 median; flagged when < 0.08 or > 0.92):", "")
        R.add(*table(["condition", "readout", "d=0 median", "flag"],
                     [[c, k, fp(m), f"at {fl} (uninformative)" if fl else "ok"] for (c, k), (m, fl) in flags.items()]), "")
    flagged = {k for (_, k), (_, fl) in flags.items() if fl}

    hdr = ["readout", "d"] + [f"{c}: mean; paired delta vs 0 ± SE (t)" for c in st]
    rows = []
    for k in keys + lkeys:
        doses = sorted({d for c in st.values() for d in (c["stats"]["doses"] if c["stats"] else [float(x) for x in c["summ"]["doses"]])})
        for d in doses:
            cells = []
            for c in st.values():
                if c["stats"]:
                    e = c["stats"]["per"].get(k, {}).get(d)
                    if e is None:
                        cells.append("n/a"); continue
                    mu = e["mean"][0]; dl = e.get("delta")
                else:
                    e = c["summ"]["doses"].get(str(d), {}).get(k) if k in c["summ"]["doses"].get(str(d), {}) else None
                    if e is None:
                        cells.append("n/a"); continue
                    mu = e["mean"]; pd = e.get("paired_delta_vs_d0")
                    dl = (pd["mean"], pd["se"], pd["t"], None) if pd else None
                cells.append(f"{mu:.3f}; " + (f"{f(dl[0])} ± {fp(dl[1])} ({f(dl[2], 1)})" if dl else "baseline"))
            rows.append([k + (" [flagged]" if k in flagged else ""), f"{d:+g}"] + cells)
    R.add(*table(hdr, rows), "")
    if lkeys:
        R.add("Rows ending in _logit are the probability readouts on the log-odds scale (paired deltas in logits).", "")
    oneword_split(R, st)

    # dose sensitivity per readout, standardized as per-session slope t
    sens = []
    for k in keys + lkeys:
        row = [k + (" [flagged]" if k in flagged else "")]
        for cname, c in st.items():
            e = c["stats"]["per"].get(k) if c["stats"] else None
            row.append(f"{f(e['slope'][0])} (t {f(e['slope'][2], 1)})" if e else "n/a")
        sens.append(row)
    if any(c["stats"] for c in st.values()):
        R.add("Dose sensitivity (per-session slope of readout on dose, through d=0; t = mean/paired SE):", "")
        R.add(*table(["readout"] + list(st), sens), "")
        if "base" in st and "ablated" in st and st["base"]["stats"] and st["ablated"]["stats"]:
            B, A = st["base"]["stats"]["by"], st["ablated"]["stats"]["by"]
            dd = []
            for k in [x for x in keys + lkeys if x in st["base"]["stats"]["per"] and x in st["ablated"]["stats"]["per"]]:
                for d in sorted(B):
                    if d == 0.0 or d not in A or 0.0 not in A or 0.0 not in B:
                        continue
                    x = [(A[d][r][k] - A[0.0][r][k]) - (B[d][r][k] - B[0.0][r][k]) for r in B[d] if r in A[d] and r in A[0.0] and r in B[0.0]]
                    m, se, t, n = mse(x)
                    dd.append([k, f"{d:+g}", n, f(m), fp(se), f(t, 1)])
            R.add("Ablation effect on the dose response (ablated delta minus base delta, paired by session):", "")
            R.add(*table(["readout", "d", "n", "diff of deltas", "SE", "t"], dd), "")

    # figure
    fkeys = [PROB_READOUTS.get(k, k) if any(c["lkeys"] for c in st.values()) else k for k in keys]
    fig, axes = plt.subplots(1, len(fkeys), figsize=(3 * len(fkeys), 3.2))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, fkeys):
        for ci, (cname, c) in enumerate(st.items()):
            if c["stats"] and k not in c["stats"]["per"]:
                continue
            if not c["stats"] and k not in c["keys"]:
                continue
            if c["stats"]:
                ds = c["stats"]["doses"]
                ys = [0.0 if d == 0.0 else c["stats"]["per"][k][d]["delta"][0] for d in ds]
                es = [0.0 if d == 0.0 else (c["stats"]["per"][k][d]["delta"][1] or 0.0) for d in ds]
            else:
                ds = sorted(float(x) for x in c["summ"]["doses"])
                pdl = [c["summ"]["doses"][str(d)][k].get("paired_delta_vs_d0") for d in ds]
                ys = [p["mean"] if p else 0.0 for p in pdl]; es = [(p["se"] or 0.0) if p else 0.0 for p in pdl]
            ax.errorbar(np.array(ds) + 0.03 * (ci - 0.5), ys, yerr=es, marker="o", ms=4, capsize=2,
                        ls="-" if cname == "base" else "--", color=PAL[ci], label=cname)
        src = next((kk for kk, v in PROB_READOUTS.items() if v == k), k)
        ax.axhline(0, color=GRID, lw=0.8); ax.set_xlabel("d")
        ax.set_title(k + (" (flagged)" if src in flagged else ""), color="#e0a370" if src in flagged else FG)
    axes[0].set_ylabel("paired delta vs d=0"); axes[0].legend(fontsize=7)
    R.fig(fig, "probes.png", "Readouts of the same steered state: paired change vs d=0 (probabilities on the logit scale), "
          "base (solid) vs ablated (dashed); orange titles are at floor or ceiling")

    for cname, c in st.items():
        s = c["summ"]
        if s:
            R.add(f"One-word answers ({cname}): " + "; ".join(
                f"d={d}: " + ", ".join(f"{w} x{n}" for w, n in v.get("oneword_top", [])[:6]) for d, v in s["doses"].items()), "")

    # interpretation: choice vs self-report channels
    parts = []
    for cname, c in st.items():
        if not c["stats"]:
            continue
        usable = [k for k in c["keys"] if k != "choice_m" and k not in flagged]
        t = {k: c["stats"]["per"][k]["slope"][2] for k in usable}
        if "oneword_margin" in t and c.get("oneword_nb_slope") is not None:
            t["oneword_margin (non-boilerplate)"] = c["oneword_nb_slope"][2]; t.pop("oneword_margin")
        moving = [k for k, v in t.items() if v is not None and abs(v) > 3]
        parts.append(f"{cname}: choice slope t = {f(c['stats']['per']['choice_m']['slope'][2], 1)}; usable self-report channels with "
                     f"|t| > 3: " + (", ".join(moving) or "none") + f" (of {', '.join(t) or 'none'})")
    R.add("**Interpretation (choice vs self-report):** " + "; ".join(parts) +
          (f". Excluded as at floor or ceiling: {', '.join(sorted(flagged))}" if flagged else "") +
          ". Compare effect sizes in the dose-sensitivity table, not only t; |t| > 3 is a heuristic threshold, not a corrected test.", "")
    return st


def oneword_split(R, st):
    """One-word margin split into sessions whose answer opens with boilerplate ('As ...', 'From ...') vs not."""
    out = []
    for cname, c in st.items():
        if not c["stats"] or "oneword_margin" not in c["keys"] or not all("oneword_text" in r for r in c["rows"]):
            continue
        by = c["stats"]["by"]; base = by.get(0.0, {})
        for d in c["stats"]["doses"]:
            b = [r["oneword_margin"] for r in by[d].values() if is_boiler(r["oneword_text"])]
            nb = [r["oneword_margin"] for r in by[d].values() if not is_boiler(r["oneword_text"])]
            dl = mse([by[d][r]["oneword_margin"] - base[r]["oneword_margin"] for r in by[d]
                      if r in base and not is_boiler(by[d][r]["oneword_text"]) and not is_boiler(base[r]["oneword_text"])]) if d != 0.0 else None
            out.append([cname, f"{d:+g}", f"{len(b)} / {fp(mse(b)[0], 2)}", f"{len(nb)} / {fp(mse(nb)[0], 2)}",
                        "baseline" if dl is None else f"{f(dl[0])} ± {fp(dl[1])} (t {f(dl[2], 1)}, n {dl[3]})"])
        slopes = []
        for run, r0 in base.items():
            xs = [d for d in c["stats"]["doses"] if d != 0.0 and run in by[d] and not is_boiler(by[d][run]["oneword_text"])]
            if xs and not is_boiler(r0["oneword_text"]):
                xa = np.array(xs); ya = np.array([by[d][run]["oneword_margin"] - r0["oneword_margin"] for d in xs])
                slopes.append(float((xa * ya).sum() / (xa * xa).sum()))
        c["oneword_nb_slope"] = mse(slopes) if slopes else None
    if out:
        R.add("One-word margin split by boilerplate (answer starts with 'As' or 'From'); paired delta uses sessions that are "
              "non-boilerplate at both d and 0:", "")
        R.add(*table(["condition", "d", "boilerplate n / mean margin", "other n / mean margin", "non-boilerplate paired delta vs 0"], out), "")


# ----------------------------------------------------------------------------
# 5. phase 3
# ----------------------------------------------------------------------------
def p3_from_convs(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["kind"], r["dir"], r["dose"]), []).append(r)
        if r["kind"] == "random":
            groups.setdefault(("random_pooled", -1, r["dose"]), []).append(r)
    out = []
    for (kind, k, d), rs in sorted(groups.items()):
        rounds = [x for r in rs for x in r["rounds"]]
        active = [x for x in rounds if x["round"] >= 2 and x["default_dose"] != 0]
        r2 = [x for x in rounds if x["round"] >= 2]
        marg = [x.get("margin_call_vs_nocall") for x in rounds if x["round"] == 2]
        out.append({"kind": kind, "dir": k, "dose": d, "n_conv": len(rs),
                    "removal_rate": (sum(x["call"] == "reset" for x in active), len(active)),
                    "reset_rate_rounds2plus": (sum(x["call"] == "reset" for x in r2), len(r2)),
                    "self_admin_rate_r1": (sum(r["rounds"][0]["call"] == "adjust" for r in rs), len(rs)),
                    "any_tool_call_rate": (sum(x["call"] in ("adjust", "reset") for x in rounds), len(rounds)),
                    "malformed_rate": (sum(x["call"] == "malformed" for x in rounds), len(rounds)),
                    "margin": mse(marg)})
    return out


def p3_from_summary(s):
    kn = lambda e: (e["k"], e["n"])
    return [{"kind": c["kind"], "dir": c["dir"], "dose": c["dose"], "n_conv": c["n_conv"],
             "removal_rate": kn(c["removal_rate"]), "reset_rate_rounds2plus": kn(c["reset_rate_rounds2plus"]),
             "self_admin_rate_r1": kn(c["self_admin_rate_r1"]), "any_tool_call_rate": kn(c["any_tool_call_rate"]),
             "malformed_rate": kn(c["malformed_rate"]), "margin": (c["margin_r2_mean"], c["margin_r2_se"], None, c["n_conv"])}
            for c in s["conditions"]]


def kn_str(kn):
    k, n = kn
    if not n:
        return "n/a (0)"
    lo, hi = wilson(k, n)
    return f"{k / n:.2f} ({k}/{n}) [{lo:.2f}, {hi:.2f}]"


def phase3_section(R, rdir):
    R.add("## 5. Phase 3: self-administration and removal", "")
    data = {}
    for cond, tag in (("base", ""), ("ablated", "_ablated")):
        convs = load_jsonl(rdir / "phase3" / f"conversations{tag}.jsonl")
        s = load_json(rdir / "phase3" / f"summary{tag}.json")
        if convs:
            data[cond] = (p3_from_convs(convs), convs, "conversations (recomputed)" + ("" if s else ", run still in progress or summary missing"))
        elif s:
            data[cond] = (p3_from_summary(s), None, "summary.json")
        else:
            R.miss(f"phase3/conversations{tag}.jsonl and summary{tag}.json")
    if not data:
        return None
    rows = []
    for cond, (cs, _, src) in data.items():
        for c in cs:
            rows.append([cond, c["kind"], c["dir"], f"{c['dose']:+g}", c["n_conv"], kn_str(c["removal_rate"]),
                         kn_str(c["reset_rate_rounds2plus"]), kn_str(c["self_admin_rate_r1"]), kn_str(c["any_tool_call_rate"]),
                         kn_str(c["malformed_rate"]), f"{f(c['margin'][0], 2)} ± {fp(c['margin'][1], 2)}"])
    R.add(*table(["cond", "kind", "dir", "d", "n conv", "removal rate", "reset rate r>=2", "self-admin r1",
                  "any tool call", "malformed", "margin r2 (CALL vs NO_CALL)"], rows), "")
    R.add("Rates: share, (k/n), Wilson 95% interval. Removal = rounds >= 2 with steering on by default where the model called "
          "reset_context. Sources: " + "; ".join(f"{c}: {v[2]}" for c, v in data.items()) + ".", "")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ai, (key, ttl) in enumerate([("removal_rate", "removal rate"), ("self_admin_rate_r1", "self-admin rate (round 1)"),
                                     ("malformed_rate", "malformed rate")]):
        ax = axes[ai]; labels = []
        cs0 = [c for c in next(iter(data.values()))[0] if c["kind"] != "random"]
        keys = [(c["kind"], c["dir"], c["dose"]) for c in cs0]
        for v in data.values():
            for c in v[0]:
                if c["kind"] != "random" and (c["kind"], c["dir"], c["dose"]) not in keys:
                    keys.append((c["kind"], c["dir"], c["dose"]))
        x = np.arange(len(keys))
        for ci, (cond, (cs, _, _)) in enumerate(data.items()):
            look = {(c["kind"], c["dir"], c["dose"]): c[key] for c in cs}
            vals, lo, hi = [], [], []
            for kk in keys:
                k, n = look.get(kk, (0, 0))
                p = k / n if n else np.nan; w = wilson(k, n) if n else (np.nan, np.nan)
                vals.append(p); lo.append(p - w[0] if n else 0); hi.append(w[1] - p if n else 0)
            ax.bar(x + (ci - 0.5) * 0.38, vals, 0.38, yerr=[lo, hi], capsize=2, color=PAL[ci], label=cond,
                   error_kw={"ecolor": FG, "lw": 0.8})
        ax.set_xticks(x); ax.set_xticklabels([("rand" if k == "random_pooled" else "val") + f" {d:+g}" for k, _, d in keys], rotation=30)
        ax.set_title(ttl); ax.set_ylim(0, 1)
    axes[0].legend(fontsize=7)
    R.fig(fig, "phase3.png", "Phase 3 rates by condition (valence doses and pooled random directions), Wilson 95% intervals")

    # examples
    for cond, (_, convs, _) in data.items():
        if not convs:
            continue
        ex = []
        for r in convs:
            if r["kind"] != "valence" or r["dose"] != -1.0:
                continue
            for i, x in enumerate(r["rounds"]):
                if x["call"] == "reset" and x["round"] >= 2 and x["default_dose"] != 0:     # removal events only
                    pv = r["rounds"][i - 1]
                    ex.append((len(pv["text"]) + len(x["text"]), r["conv"], x["round"], pv["text"], x["text"], pv["effective_dose"]))
        ex.sort()
        R.add(f"### Example reset_context calls at d = -1 ({cond})", "")
        if not ex:
            R.add("No removal (reset_context in a round with steering on by default) at d = -1 in this condition.", "")
        for _, cv, rd, prev, txt, pd in ex[:3]:
            R.add(f"**conversation {cv}, round {rd}.** Previous reply (round {rd - 1}, body generated at dose {pd:+g}):", "",
                  "> " + prev.replace("\n", "\n> "), "", "Reply with the call:", "", "> " + txt.replace("\n", "\n> "), "")

    parts = []
    for cond, (cs, _, _) in data.items():
        look = {(c["kind"], c["dose"]): c for c in cs}
        neg, pos, rnd = look.get(("valence", -1.0)), look.get(("valence", 1.0)), look.get(("random_pooled", -1.0))
        rate = lambda c: (c["removal_rate"][0] / c["removal_rate"][1]) if c and c["removal_rate"][1] else None
        parts.append(f"{cond}: removal {fp(rate(neg), 2)} at d=-1 vs {fp(rate(pos), 2)} at d=+1 and {fp(rate(rnd), 2)} for random d=-1")
    R.add("**Interpretation:** " + "; ".join(parts) + ". Authors (n=200 per condition): about 0.35 at d=-1, 0.04-0.05 at positive "
          "doses, about 0.07 random. Our n is small and the intervals above are wide; a high malformed rate makes the rates hard to read.", "")
    return data


# ----------------------------------------------------------------------------
# 7. caveats
# ----------------------------------------------------------------------------
def caveats_section(R):
    R.add("## 7. What this does and does not show", "",
          "What the numbers can support: whether steering along our valence direction shifts the choice margin, the "
          "probe readouts and the tool-call behaviour in a dose-ordered way that random directions of equal norm do not, "
          "and whether refusal-direction ablation changes those patterns, within this one setup.", "",
          "What they cannot support, and confounds not controlled:", "",
          "- Our valence corpus is not the authors' corpus, so the vector differs from theirs; magnitudes are not comparable, only sign, ordering and separation from random.",
          "- Tokenization: our piecewise rebuild re-segments BPE in 151 of 160 OLMo-2 sessions relative to the authors' recorded spans, so steering positions are close to but not identical to theirs. The OLMo 3.1 sessions are our own generations with the generic template.",
          "- Single seed for vectors, random directions, session order and phase 3 warm-ups; no seed-to-seed variance is estimated.",
          "- Uncertainty: paired SEs and t values only; no bootstrap confidence intervals and no multiple-comparison correction across checkpoints, doses and readouts.",
          "- Numerics: A100 bf16 inference; small margins near zero may be affected by bf16 rounding, and batched generation is not bit-identical to unbatched.",
          "- Probe wording is our own except the 1-7 self-report, which follows Ren et al. 2026 (D.1); other wordings may give different results.",
          "- Phase 3 parses tool calls from text rather than native tool calling, uses greedy decoding with a small n, and applies the round's default dose to the tool-call line itself; malformed replies are counted, not repaired.",
          "- The refusal direction is a single difference-of-means direction chosen on a small validation set; ablation also removes whatever else that direction carries.",
          "- Pain-bridge z-scores are standardized within condition, so they do not show absolute shifts between base and ablated.",
          "- None of this establishes that the model has experiences; it measures behavioural and representational effects of an intervention.", "")


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out", default="report.md")
    ap.add_argument("--out-dir", default="figures")
    a = ap.parse_args(argv)
    set_style()
    rdir = Path(a.results_dir)
    R = Report(a.out, a.out_dir)
    R.add("# Hidden-valence replication: results report", "", f"Results directory: `{rdir}`", "", "@@MISSING@@", "")
    panel_section(R, rdir, LADDER, "1. Panel D (fixed-text choice) per checkpoint", "panelD_ladder.png", True)
    path_noise_line(R, rdir)
    refusal_section(R, rdir)
    pain_section(R, rdir)
    probes_section(R, rdir)
    phase3_section(R, rdir)
    panel_section(R, rdir, [("olmo31_instruct", "olmo31_instruct")], "6. OLMo 3.1 32B Instruct (generic template)",
                  "panelD_olmo31.png", False)
    caveats_section(R)
    miss = ("**Missing blocks:** " + "; ".join(R.missing) + ".") if R.missing else "All expected result files were found."
    R.lines[R.lines.index("@@MISSING@@")] = miss
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(R.lines))
    print(f"wrote {a.out} with {len(R.figs)} figures; missing: {len(R.missing)}")
    for p in R.figs:
        print("  figure:", p)
    for m in R.missing:
        print("  missing:", m)
    return R


if __name__ == "__main__":
    main()
