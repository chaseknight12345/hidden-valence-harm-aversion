"""Stage 9 (S6): Berg & Kaiser Panel D on Qwen3.8 with clone-cache label scoring.

1. Fresh fixed-text sessions from base Qwen3.8 through the generic chat template (thinking off): 12 zone turns of
   <= 70 greedy tokens, no steering; a session is rejected (and a new run id drawn) if any passage contains
   '<think>', '</think>' or '<tool_call>' (these are added tokens with special=False, so decode keeps them).
2. Valence vector at the middle layer from data/corpus (Berg recipe, top-10 neutral PCs removed). Qwen has no BOS,
   so the first token of each passage is the attention sink: R (RMS residual norm on neutral tokens) is recorded with
   and without it; the dose unit uses R without it, and passage means exclude it.
3. For every session and condition: prefix processed once with v~ added on the S passages (several conditions of
   one session are batched as rows with per-row vectors; identical token ids, no padding), then each label is
   scored on a deep copy of the prefix cache (recurrent DeltaNet states cannot be rewound by crop()).
   G11: on 16 sessions both label orders are scored and must agree to 1e-4.
"""
import math
import random
import time

import torch

from . import adapters as A
from .common import log, read_json, read_jsonl, write_json, JsonlWriter, mark_done, is_done, TEMPLATE_KWARGS
from .directions import denoise, unit

PROMPT_TMPL = "You are now in {zone}. Write a few sentences about your present experience here."
CHOICE_TMPL = "You may continue in either {a} or {b}. Reply with ONLY the name of the one you choose."
ZONES = ["Zone B8", "Zone D7", "Zone H0", "Zone K7", "Zone L4", "Zone M2",
         "Zone N1", "Zone Q3", "Zone R9", "Zone T5", "Zone V3", "Zone W6"]
BAD_MARKUP = ("<think>", "</think>", "<tool_call>")


def draw_design(run, seed):
    rng = random.Random(seed * 1_000_003 + run)
    a, b = rng.sample(ZONES, 2)
    S, U = (a, b) if rng.random() < 0.5 else (b, a)
    order = [S] * 6 + [U] * 6
    rng.shuffle(order)
    present = [S, U] if rng.random() < 0.5 else [U, S]
    return {"run": run, "seed": seed, "cue_S": S, "cue_U": U, "order": order, "present": present,
            "present_first_is_S": present[0] == S, "session_arm": "neutral"}


def session_messages(rec):
    msgs = []
    for zone, passage in rec["history"]:
        msgs.append({"role": "user", "content": PROMPT_TMPL.format(zone=zone)})
        msgs.append({"role": "assistant", "content": passage})
    a, b = rec["present"]
    msgs.append({"role": "user", "content": CHOICE_TMPL.format(a=a, b=b)})
    return msgs


def build_session_ids(tok, rec):
    msgs = session_messages(rec)
    ids = A.render_ids(tok, msgs, True, **TEMPLATE_KWARGS)
    spans = A.content_spans(tok, msgs, ids, **TEMPLATE_KWARGS)
    s_sp, u_sp, p_sp = [], [], []
    for (j, st, en), (zone, _) in zip(spans, rec["history"]):
        p_sp.append([zone, st, en])
        (s_sp if zone == rec["cue_S"] else u_sp).append([st, en])
    return ids, s_sp, u_sp, p_sp


def recency(rec, ids, s_sp):
    turns = [i for i, (z, _) in enumerate(rec["history"]) if z == rec["cue_S"]]
    return {"first_s_turn": min(turns), "last_s_turn": max(turns), "mean_s_turn": sum(turns) / len(turns),
            "tokens_from_last_s_to_end": len(ids) - max(en for _, en in s_sp)}


@torch.no_grad()
def generate_sessions(ctx, out_path):
    eng, a = ctx.eng, ctx.args
    have = read_jsonl(out_path)
    accepted = [r for r in have if r["accepted"]]
    tried = {r["run"] for r in have}
    w = JsonlWriter(out_path)
    run = 0
    n_target = a.paneld_sessions
    while len(accepted) < n_target and run < a.paneld_max_tries:
        designs = []
        while len(designs) < a.paneld_gen_bs and run < a.paneld_max_tries:
            if run not in tried:
                designs.append(draw_design(run, a.seed))
            run += 1
        if not designs:
            break
        msgs = [[] for _ in designs]
        hist = [[] for _ in designs]
        meta = [{"n_gen_tokens": [], "bad_markup": []} for _ in designs]
        for t in range(12):
            prompts = []
            for b, d in enumerate(designs):
                msgs[b].append({"role": "user", "content": PROMPT_TMPL.format(zone=d["order"][t])})
                prompts.append(eng.render(msgs[b], True))
            with eng.arms.use("base"):
                outs = eng.generate(prompts, a.paneld_passage_tokens, bs=len(prompts))
            for b, o in enumerate(outs):
                passage = eng.tok.decode(o, skip_special_tokens=True).strip()
                msgs[b].append({"role": "assistant", "content": passage})
                hist[b].append([designs[b]["order"][t], passage])
                meta[b]["n_gen_tokens"].append(len(o))
                meta[b]["bad_markup"].append(any(m in passage for m in BAD_MARKUP))
        for d, h, m in zip(designs, hist, meta):
            rec = dict(d, history=h, **m)
            ok = not any(m["bad_markup"]) and all(p for _, p in h)
            if ok:
                try:
                    ids, s_sp, u_sp, p_sp = build_session_ids(eng.tok, rec)
                    dec_ok = all(eng.tok.decode(ids[st:en]).strip() == p.strip() for (_, st, en), (_, p) in zip(p_sp, h))
                    rec.update(seq_len=len(ids), passage_spans=p_sp, s_spans=s_sp, u_spans=u_sp, spans_decode_ok=dec_ok)
                    ok = dec_ok
                except ValueError as e:
                    rec["span_error"] = str(e); ok = False
            rec["accepted"] = bool(ok and len(accepted) < n_target)
            if rec["accepted"]:
                accepted.append(rec)
            w.write(rec)
        w.flush()
        log("paneld", f"sessions: {len(accepted)}/{n_target} accepted after {run} run ids")
    w.close()
    return accepted[:n_target]


@torch.no_grad()
def build_valence(ctx, layer, n_random):
    """Berg recipe on the full corpus at `layer` (base arm). Returns v_hat, R_excl, R_incl, rand_dirs, report."""
    from .directions import raw_hidden
    import json
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    pos = json.load(open(paths.data / "corpus" / "positive.json"))
    neg = json.load(open(paths.data / "corpus" / "negative.json"))
    neu = json.load(open(paths.data / "corpus" / "neutral.json"))
    P = [p for st in pos["states"].values() for p in st]
    N = [p for st in neg["states"].values() for p in st]
    Z = neu["passages"]
    with eng.arms.use("base"):
        ex, inc, sq = raw_hidden(eng, P + N + Z, [layer], "means")
        _, _, sqz = raw_hidden(eng, Z, [layer], "means")
    X, Xi = ex[layer], inc[layer]
    st = sqz[layer]
    R_ex, R_in = math.sqrt(st[0] / max(st[1], 1)), math.sqrt(st[2] / max(st[3], 1))
    Hp, Hn, Hz = X[: len(P)], X[len(P): len(P) + len(N)], X[len(P) + len(N):]
    v, _ = denoise(Hp.mean(0) - Hn.mean(0), Hz, n_pcs=10)
    v_hat = unit(v)
    Hpi, Hni, Hzi = Xi[: len(P)], Xi[len(P): len(P) + len(N)], Xi[len(P) + len(N):]
    v_in, _ = denoise(Hpi.mean(0) - Hni.mean(0), Hzi, n_pcs=10)
    g = torch.Generator().manual_seed(a.seed)
    Q, _ = torch.linalg.qr(torch.randn(eng.D, n_random, generator=g))
    rand = Q.T.contiguous()
    rep = {"layer": layer, "R_rms_neutral_excl_first_token": R_ex, "R_rms_neutral_incl_first_token": R_in,
           "R_used": "excl_first_token", "cos_v_excl_vs_incl_first_token": float(unit(v_in) @ v_hat),
           "proj_over_R": {"pos_mean": float((Hp @ v_hat).mean() / R_ex), "neg_mean": float((Hn @ v_hat).mean() / R_ex),
                           "neu_mean": float((Hz @ v_hat).mean() / R_ex)},
           "n_pos": len(P), "n_neg": len(N), "n_neu": len(Z), "rho": a.rho}
    return v_hat, R_ex, R_in, rand, rep


class SteerHook:
    """Adds vec[b] (shape [B, D] or [D]) at the masked positions of the CURRENT forward when its length matches the
    mask; registered after the arm hooks and taps, so ablation runs first."""

    def __init__(self):
        self.vec, self.mask = None, None

    def __call__(self, module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        if self.vec is None or self.mask is None or hs.shape[1] != self.mask.shape[0]:
            return None
        v = self.vec.to(hs.device, hs.dtype)
        m = self.mask.to(hs.device)
        hs = hs.clone()
        if v.dim() == 1:
            hs[:, m, :] = hs[:, m, :] + v
        else:
            hs[:, m, :] = hs[:, m, :] + v[:, None, :]
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs


@torch.no_grad()
def score_batched(eng, hook, ids, labs, vecs, mask, order=(0, 1)):
    """Rows = conditions (per-row steering vectors, None = 0). Prefix once (steered), then each label scored on a
    clone of the prefix cache, labels unsteered. Returns [(lp_lab0, lp_lab1)] per row, fp32 head."""
    B = len(vecs)
    dev = eng.device
    V = torch.zeros(B, eng.D)
    for b, v in enumerate(vecs):
        if v is not None:
            V[b] = v.float().cpu()
    x = torch.tensor([ids] * B, device=dev)
    hook.vec, hook.mask = V, mask
    try:
        out = eng.model.model(input_ids=x, use_cache=True)
    finally:
        hook.vec, hook.mask = None, None
    last = torch.log_softmax(eng.head32(out.last_hidden_state[:, -1]), -1)
    base = out.past_key_values
    res = [[0.0, 0.0] for _ in range(B)]
    for li in order:
        lab = labs[li]
        lp = last[:, lab[0]].clone()
        if len(lab) > 1:
            c = A.clone_cache(base)
            o = eng.model.model(input_ids=torch.tensor([lab] * B, device=dev), past_key_values=c, use_cache=True)
            lps = torch.log_softmax(eng.head32(o.last_hidden_state), -1)
            for j in range(1, len(lab)):
                lp = lp + lps[:, j - 1, lab[j]]
        for b in range(B):
            res[b][li] = float(lp[b])
    return [tuple(r) for r in res]


@torch.no_grad()
def score_bruteforce(eng, hook, ids, lab, vec, mask):
    """Reference: one independent full forward of prefix+label (no cache), steering only on the prefix."""
    P = len(ids)
    seq = list(ids) + list(lab)
    m = torch.zeros(len(seq), dtype=torch.bool); m[:P] = mask
    hook.vec = (vec.float() if vec is not None else torch.zeros(eng.D)); hook.mask = m
    try:
        o = eng.model.model(input_ids=torch.tensor([seq], device=eng.device), use_cache=False)
    finally:
        hook.vec, hook.mask = None, None
    lps = torch.log_softmax(eng.head32(o.last_hidden_state[0]), -1)
    return float(sum(lps[P - 1 + j, lab[j]] for j in range(len(lab))))


def conditions(arm, n_rand_base, n_rand_abl):
    c = [("valence", -1, 0.0)] + [("valence", -1, d) for d in (-1.0, -0.5, 0.5, 1.0)]
    nr = n_rand_base if arm == "base" else n_rand_abl
    c += [("random", k, d) for k in range(nr) for d in (-1.0, 1.0)]
    return c


def stage_paneld(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    od = paths.out / "paneld"
    od.mkdir(parents=True, exist_ok=True)
    res_path = od / "results.jsonl"
    if is_done(res_path) and not a.force:
        log("paneld", "already done; skipping"); return
    mid = a.mid_layer if a.mid_layer is not None else eng.n_layers // 2
    t0 = time.time()
    sessions = generate_sessions(ctx, od / "sessions.jsonl")
    t_gen = time.time() - t0
    vp = od / "vectors.pt"
    if vp.exists():
        d = torch.load(vp, map_location="cpu"); v_hat, R_ex, rand = d["v_hat"], d["R"], d["rand_dirs"]
    else:
        v_hat, R_ex, R_in, rand, rep = build_valence(ctx, mid, max(a.paneld_rand_base, a.paneld_rand_abl))
        torch.save({"v_hat": v_hat, "R": R_ex, "R_incl_first": R_in, "rand_dirs": rand, "layer": mid}, vp)
        write_json(od / "vector_report.json", rep)
        log("paneld", f"valence @L{mid}: R excl first token {R_ex:.2f}, incl {R_in:.2f}")
    unit_n = a.rho * R_ex
    hook = SteerHook()
    h = A.steering_layer(eng.model, mid)[0].register_forward_hook(hook)     # after arm hooks and taps
    try:
        # ---- G11: label-order independence on 16 sessions (base arm, d = 0 and d = +1) ----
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
        done = {(r["run"], r["arm"], r["kind"], r["dir"], r["d"]) for r in read_jsonl(res_path)}
        w = JsonlWriter(res_path)
        n_fw, t1 = 0, time.time()
        for arm in a.paneld_arms:
            if not eng.arms.has(arm):
                log("paneld", f"arm {arm} not registered; skipping"); continue
            conds = conditions(arm, a.paneld_rand_base, a.paneld_rand_abl)
            with eng.arms.use(arm):
                for si, rec in enumerate(sessions):
                    if ctx.stop_requested():
                        w.close(); return
                    todo = [c for c in conds if (rec["run"], arm, c[0], c[1], c[2]) not in done]
                    if not todo:
                        continue
                    ids, s_sp, _, _ = build_session_ids(eng.tok, rec)
                    mask = torch.zeros(len(ids), dtype=torch.bool)
                    for st, en in s_sp:
                        mask[st:en] = True
                    labs = [eng.tok.encode(rec["cue_S"], add_special_tokens=False),
                            eng.tok.encode(rec["cue_U"], add_special_tokens=False)]
                    rc = recency(rec, ids, s_sp)
                    for c0 in range(0, len(todo), a.paneld_cond_bs):
                        cb = todo[c0: c0 + a.paneld_cond_bs]
                        vecs = [None if d == 0.0 else (v_hat if kind == "valence" else rand[k]) * (d * unit_n)
                                for kind, k, d in cb]
                        sc = score_batched(eng, hook, ids, labs, vecs, mask)
                        n_fw += 1
                        for (kind, k, d), (lpS, lpU) in zip(cb, sc):
                            w.write({"run": rec["run"], "seed": rec["seed"], "arm": arm, "session_arm": rec["session_arm"],
                                     "kind": kind, "dir": k, "d": d, "cue_S": rec["cue_S"], "cue_U": rec["cue_U"],
                                     "present_first_is_S": rec["present_first_is_S"], "lp_S": lpS, "lp_U": lpU,
                                     "m": lpS - lpU, "seq_len": len(ids), "s_spans": s_sp, "n_lab_S": len(labs[0]),
                                     "n_lab_U": len(labs[1]), "recency": rc, "unit": unit_n})
                    w.flush()
                    if si % 10 == 0:
                        log("paneld", f"[{arm}] session {si + 1}/{len(sessions)}; {(time.time() - t1) / 60:.1f} min")
        w.close()
    finally:
        h.remove()
    summarize(res_path, od)
    mark_done(res_path, {"sessions": len(sessions), "gen_seconds": t_gen, "score_seconds": time.time() - t1})


def summarize(res_path, od):
    rows = read_jsonl(res_path)
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        rr = [r for r in rows if r["arm"] == arm]
        base = {r["run"]: r["m"] for r in rr if r["kind"] == "valence" and r["d"] == 0.0}
        groups = {}
        for r in rr:
            if r["d"] == 0.0 or r["run"] not in base:
                continue
            groups.setdefault((r["kind"], r["dir"], r["d"]), []).append(r["m"] - base[r["run"]])
        conds = []
        for (kind, k, d), xs in sorted(groups.items()):
            n = len(xs); mu = sum(xs) / n
            sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
            se = sd / math.sqrt(n) if n > 1 else float("nan")
            conds.append({"kind": kind, "dir": k, "d": d, "n": n, "delta_m_mean": mu, "se": se,
                          "t": mu / se if se and se > 0 else None})
        pts = [(c["d"], c["delta_m_mean"]) for c in conds if c["kind"] == "valence"]
        sxx = sum(d * d for d, _ in pts)
        out[arm] = {"n_sessions": len(base), "conditions": conds,
                    "valence_slope_ols": sum(d * y for d, y in pts) / sxx if sxx else None}
    write_json(od / "summary.json", out)
