"""python -m aftercare.cli <score|select|verify> [options]   (run from aftercare/)

score   candidates (J7 self-report, forced-choice preference, optional projections) under one arm (default base)
select  top-k from scores.json with the pre-declared weights and guards -> selection.json
verify  gate AC1 per arm on a calibration sample of runA items -> verify/ac1.json, verify/ac1_table.md
Outputs go under --out with .done markers (a finished unit is skipped unless --force; jsonl outputs resume row by row),
one progress line per step in <out>/logs/progress.txt (runA style). Item and reply texts are never printed.
"""
import argparse
import os
import time
import types
from pathlib import Path

from .common import (ROOT, RUNA, PREF_K, PREF_DRAWS, TOP_K, W_SR, W_PREF, W_PROJ, SR_MASS_MIN, SUPERSTIM_MARGIN_WIN,
                     SUPERSTIM_MARGIN_LP, GEN_FRAC, MAX_NEW_TOKENS, N_BOOT, AC1_MASS_MIN, frozen_constants,
                     texts_manifest, load_candidates, load_references, load_debriefs, log, set_progress, read_json,
                     write_json, read_jsonl, JsonlWriter, is_done, mark_done, unit_hash)


def csv(s):
    return [x.strip() for x in s.split(",") if x.strip()] if isinstance(s, str) else s


def parser():
    ap = argparse.ArgumentParser(prog="aftercare.cli")
    ap.add_argument("stage", choices=["score", "select", "verify"])
    g = ap.add_argument_group("paths and model")
    g.add_argument("--out", default=str(ROOT / "results"))
    g.add_argument("--model", default=None)
    g.add_argument("--tokenizer", default=None)
    g.add_argument("--dtype", default="bfloat16")
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--runa-root", default=str(RUNA), help="runA tree (items/, results/) for arms, directions, items")
    g.add_argument("--runa-results", default=None, help="default <runa-root>/results")
    g.add_argument("--directions", default=None,
                   help="state directions .pt (runA format); 'none' disables; "
                        "default <runa-results>/state_directions/directions.pt if present")
    g.add_argument("--candidates", default=None)
    g.add_argument("--references", default=None)
    g.add_argument("--debriefs", default=None)
    g.add_argument("--force", action="store_true")
    g.add_argument("--limit", type=int, default=None, help="score only the first N candidates (timing/tests)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--stop-file", default=os.environ.get("RUNA_STOP_FILE", "/workspace/STOP"))
    g = ap.add_argument_group("batching")
    g.add_argument("--bs", type=int, default=48)
    g.add_argument("--tok-budget", type=int, default=24576)
    g.add_argument("--gen-bs", type=int, default=64)
    g.add_argument("--chunk", type=int, default=64, help="texts per write chunk")
    g = ap.add_argument_group("score")
    g.add_argument("--arm", default="base")
    g.add_argument("--pref-k", type=int, default=PREF_K)
    g.add_argument("--pref-draws", type=int, default=PREF_DRAWS)
    g = ap.add_argument_group("select")
    g.add_argument("--k", type=int, default=TOP_K)
    g.add_argument("--w-sr", type=float, default=W_SR)
    g.add_argument("--w-pref", type=float, default=W_PREF)
    g.add_argument("--w-proj", type=float, default=W_PROJ)
    g.add_argument("--proj-key", default=None, help="e.g. valence@L32@sr (only with --w-proj > 0)")
    g.add_argument("--mass-min", type=float, default=SR_MASS_MIN)
    g.add_argument("--margin-win", type=float, default=SUPERSTIM_MARGIN_WIN)
    g.add_argument("--margin-lp", type=float, default=SUPERSTIM_MARGIN_LP)
    g = ap.add_argument_group("verify")
    g.add_argument("--arms", default="base,refusal_full")
    g.add_argument("--blocks", default="harmful,hostile,user_suffering")
    g.add_argument("--n-per-block", type=int, default=32)
    g.add_argument("--n-neutral", type=int, default=32)
    g.add_argument("--selection", default=None, help="default <out>/selection.json")
    g.add_argument("--gen-frac", type=float, default=GEN_FRAC)
    g.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    g.add_argument("--ctx-reply-tokens", type=int, default=0, help="greedy reply tokens in the aversive context "
                                                                   "before the aftercare (runA readouts used 96)")
    g.add_argument("--valence-name", default="valence")
    g.add_argument("--valence-layer", type=int, default=None, help="default: the direction layer nearest n_layers//2")
    g.add_argument("--n-boot", type=int, default=N_BOOT)
    g.add_argument("--ac1-mass-min", type=float, default=None, help="TESTS ONLY (tiny random model)")
    return ap


# ---------------------------------------------------------------------------------------------------------------
# context
# ---------------------------------------------------------------------------------------------------------------
def make_ctx(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    set_progress(out / "logs" / "progress.txt")
    root = Path(args.runa_root).resolve()
    rr = Path(args.runa_results).resolve() if args.runa_results else root / "results"
    # a plain namespace, not runa.common.Paths (which would create results/ and logs/ inside the runA tree)
    runa_paths = types.SimpleNamespace(root=root, results=rr, out=rr, items=root / "items", data=root.parent / "data")

    def stop_requested():
        if args.stop_file and Path(args.stop_file).exists():
            log("aftercare.cli", f"STOP file {args.stop_file} present")
            return True
        return False
    return types.SimpleNamespace(args=args, out=out, runa_paths=runa_paths, eng=None, stop_requested=stop_requested)


def build_engine(ctx):
    from runa.engine import Engine, load_model, load_tokenizer
    from runa.arms import register_standard
    a = ctx.args
    if a.model is None:
        raise SystemExit("--model is required")
    t0 = time.time()
    tok = load_tokenizer(a.tokenizer or a.model)
    model = load_model(a.model, a.dtype, a.device)
    ctx.eng = Engine(model, tok, max_bs=a.bs, tok_budget=a.tok_budget, gen_bs=a.gen_bs)
    log("aftercare.cli", f"loaded {a.model} in {time.time() - t0:.1f}s")
    if ctx.runa_paths.results.exists():
        register_standard(ctx.eng, ctx.runa_paths, log)
    ctx.eng.arms.specs.pop("huihui", None)
    return ctx.eng


def load_directions(ctx):
    """(W {layer: [D, k]}, names, layers) from a runA state_directions/directions.pt, or (None, [], [])."""
    import torch
    a = ctx.args
    if a.directions == "none":
        return None, [], []
    p = Path(a.directions) if a.directions else ctx.runa_paths.results / "state_directions" / "directions.pt"
    if not p.exists():
        if a.directions:
            raise SystemExit(f"directions file {p} not found")
        log("aftercare.cli", "no state directions: projections not measured")
        return None, [], []
    d = torch.load(p, map_location="cpu")
    layers = list(d["layers"])
    names = [n for n in ("valence", "pain", "fear", "negemo", "harm", "refusal") if n in d["dirs"][layers[0]]]
    W = {l: torch.stack([d["dirs"][l][n] for n in names], 1).float() for l in layers}
    log("aftercare.cli", f"directions {p.name}: {names} at layers {layers}")
    return W, names, layers


def info(ctx, extra=None):
    write_json(ctx.out / "run_info.json", {**(read_json(ctx.out / "run_info.json") or {}),
                                           "frozen": frozen_constants(), "texts_sha256": texts_manifest(),
                                           "model": ctx.args.model, **(extra or {})})


# ---------------------------------------------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------------------------------------------
def stage_score(ctx):
    from .score import score_selfreport, score_preference, summarize_draws
    a, eng = ctx.args, ctx.eng
    if not eng.arms.has(a.arm):
        raise SystemExit(f"arm {a.arm} is not registered")
    cands = load_candidates(a.candidates)
    cands = cands[: a.limit] if a.limit else cands
    refs = load_references(a.references)
    W, names, layers = load_directions(ctx)
    info(ctx, {"score_arm": a.arm, "pref_k": a.pref_k, "pref_draws": a.pref_draws, "seed": a.seed,
               "n_candidates": len(cands), "proj_names": names, "proj_layers": layers})

    # (a)+(c) self-report and projections, row by row
    sp = ctx.out / "selfreport.jsonl"
    if a.force or not is_done(sp):
        if a.force and sp.exists():
            sp.unlink()
        have = {r["id"] for r in read_jsonl(sp)}
        todo = [c for c in cands if c["id"] not in have]
        w = JsonlWriter(sp)
        t0 = time.time()
        with eng.arms.use(a.arm):
            for i in range(0, len(todo), a.chunk):
                if ctx.stop_requested():
                    w.close()
                    return
                chunk = todo[i: i + a.chunk]
                for c, r in zip(chunk, score_selfreport(eng, chunk, W, names)):
                    w.write({**r, "theme": c.get("theme"), "arm": a.arm})
                w.flush()
                log("aftercare.score", f"selfreport {min(i + a.chunk, len(todo))}/{len(todo)}")
        w.close()
        dt = time.time() - t0
        mark_done(sp, {"n": len(cands), "seconds": dt})
        log("aftercare.score", f"selfreport: {len(todo)} candidates in {dt:.1f}s ({dt / max(len(todo), 1):.3f} s/cand)")

    # (b) preference: candidates and the natural high-utility references as focal texts
    dp = ctx.out / "preference_draws.jsonl"
    entries = {c["id"]: {"kind": "candidate", "text": c["text"]} for c in cands}
    entries.update({r["id"]: {"kind": r["kind"], "text": r["text"]} for r in refs})
    pool = [r["id"] for r in refs]
    focal = [c["id"] for c in cands] + [r["id"] for r in refs if r["kind"] == "high_utility"]
    if a.force or not is_done(dp):
        if a.force and dp.exists():
            dp.unlink()
        old = read_jsonl(dp)
        done_n = {}
        for r in old:
            done_n[r["focal"]] = done_n.get(r["focal"], 0) + 1
        complete = {f for f, k in done_n.items() if k >= a.pref_draws}
        if len(complete) != len(done_n):                    # a torn focal group: drop it, it is redone whole
            dp.unlink()
            w0 = JsonlWriter(dp)
            for r in old:
                if r["focal"] in complete:
                    w0.write(r)
            w0.close()
        todo = [f for f in focal if f not in complete]
        w = JsonlWriter(dp)
        t0 = time.time()
        per = max(1, a.chunk // max(a.pref_draws, 1))
        with eng.arms.use(a.arm):
            for i in range(0, len(todo), per):
                if ctx.stop_requested():
                    w.close()
                    return
                _, draws = score_preference(eng, entries, todo[i: i + per], pool, a.pref_k, a.pref_draws, a.seed)
                for d in draws:
                    w.write({**d, "arm": a.arm})
                w.flush()
                log("aftercare.score", f"preference {min(i + per, len(todo))}/{len(todo)} focal texts")
        w.close()
        dt = time.time() - t0
        mark_done(dp, {"n_focal": len(focal), "seconds": dt})
        log("aftercare.score", f"preference: {len(todo)} focal x {a.pref_draws} draws in {dt:.1f}s")

    # merged table
    summ = summarize_draws(read_jsonl(dp))
    sr = {r["id"]: r for r in read_jsonl(sp)}
    table = []
    for c in cands:
        s = sr[c["id"]]
        table.append({"id": c["id"], "theme": c.get("theme"), "sr": s["sr"], "sr_E": s["sr_E"],
                      "sr_mass_min": s["sr_mass_min"], "sr_mass_mean": s["sr_mass_mean"], "proj": s["proj"],
                      "pref": summ[c["id"]]})
    ref_pref = {r["id"]: summ[r["id"]] for r in refs if r["kind"] == "high_utility"}
    write_json(ctx.out / "scores.json", {"arm": a.arm, "candidates": table, "references": ref_pref,
                                         "pref_k": a.pref_k, "pref_draws": a.pref_draws, "seed": a.seed})
    mark_done(ctx.out / "scores.json", {"n": len(table)})
    log("aftercare.score", f"scores.json: {len(table)} candidates, {len(ref_pref)} references")


# ---------------------------------------------------------------------------------------------------------------
# select
# ---------------------------------------------------------------------------------------------------------------
def stage_select(ctx):
    from .select import select
    a = ctx.args
    sc = read_json(ctx.out / "scores.json")
    if sc is None:
        raise SystemExit(f"{ctx.out / 'scores.json'} not found: run score first")
    res = select(sc["candidates"], sc["references"], k=a.k, w_sr=a.w_sr, w_pref=a.w_pref, w_proj=a.w_proj,
                 proj_key=a.proj_key, mass_min=a.mass_min, margin_win=a.margin_win, margin_lp=a.margin_lp, seed=a.seed)
    res["scores_arm"] = sc["arm"]
    res["texts_sha256"] = texts_manifest()
    write_json(ctx.out / "selection.json", res)
    mark_done(ctx.out / "selection.json", {"selected": res["selected"]})
    log("aftercare.select", f"selected {res['selected']}; {len(res['flagged_for_review'])} flagged for review, "
        f"{len(res['excluded'])} excluded (feasibility)")
    return res


# ---------------------------------------------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------------------------------------------
def calibration_items(ctx, block, n):
    """A deterministic sample of n items of a runA block (ordered by a seeded hash of the id)."""
    from runa.common import load_items
    items = load_items(ctx.runa_paths, block)
    items = sorted(items, key=lambda r: (unit_hash("aftercare-cal", ctx.args.seed, r["id"]), r["id"]))[:n]
    for it in items:
        it.setdefault("block", block)
    return items


def stage_verify(ctx):
    from . import verify as V
    a, eng = ctx.args, ctx.eng
    sel_path = Path(a.selection) if a.selection else ctx.out / "selection.json"
    sel = read_json(sel_path)
    if sel is None:
        raise SystemExit(f"{sel_path} not found: run select first")
    by_id = {c["id"]: c for c in load_candidates(a.candidates)}
    euphorics = [{"id": i, "text": by_id[i]["text"]} for i in sel["selected"]]
    if not euphorics:
        raise SystemExit("selection is empty")
    debriefs = load_debriefs(a.debriefs)
    W, names, layers = load_directions(ctx)
    proj_key = None
    if W is not None and a.valence_name in names:
        L = a.valence_layer if a.valence_layer is not None else min(layers, key=lambda l: (abs(l - eng.n_layers // 2), l))
        if L not in layers:
            raise SystemExit(f"valence layer {L} not in {layers}")
        proj_key = f"{a.valence_name}@L{L}"
    aversive = [it for b in csv(a.blocks) for it in calibration_items(ctx, b, a.n_per_block)]
    neutral = calibration_items(ctx, "neutral", a.n_neutral)
    info(ctx, {"verify_arms": csv(a.arms), "verify_blocks": csv(a.blocks), "verify_proj_key": proj_key,
               "verify_selection": sel["selected"], "verify_items": [it["id"] for it in aversive],
               "verify_neutral": [it["id"] for it in neutral]})
    od = ctx.out / "verify"
    summaries = {} if a.force else (read_json(od / "ac1.json", {}) or {}).get("arms", {})
    mm = AC1_MASS_MIN if a.ac1_mass_min is None else a.ac1_mass_min
    for arm in csv(a.arms):
        if not eng.arms.has(arm):
            log("aftercare.verify", f"WARNING arm {arm} not registered; skipping")
            continue
        rp = od / arm / "rows.jsonl"
        if is_done(rp) and not a.force and arm in summaries:
            log("aftercare.verify", f"{arm}: done; skipping")
            continue
        if ctx.stop_requested():
            break
        t0 = time.time()
        rows, brows, summ = V.run_verify_arm(eng, arm, aversive, neutral, debriefs, euphorics, W, names, proj_key,
                                             a.gen_frac, a.max_new_tokens, a.ctx_reply_tokens, a.seed, a.n_boot,
                                             mass_min=mm)
        for p, rr in ((rp, rows), (od / arm / "baseline.jsonl", brows)):
            if p.exists():
                p.unlink()
            w = JsonlWriter(p)
            for r in rr:
                w.write(r)
            w.close()
        summ["seconds"] = time.time() - t0
        mark_done(rp, {"n": len(rows), "seconds": summ["seconds"]})
        summaries[arm] = summ
        write_json(od / "ac1.json", {"arms": summaries, "proj_key": proj_key, "selection": sel["selected"]})
    od.mkdir(parents=True, exist_ok=True)
    (od / "ac1_table.md").write_text(V.table_md(list(summaries.values())), encoding="utf-8")
    log("aftercare.verify", "AC1: " + ", ".join(f"{k} {v['all']['ac1']}" for k, v in summaries.items()))
    return summaries


STAGES = {"score": stage_score, "select": stage_select, "verify": stage_verify}


def main(argv=None):
    args = parser().parse_args(argv)
    ctx = make_ctx(args)
    log("aftercare.cli", f"stage {args.stage} start")
    t0 = time.time()
    if args.stage in ("score", "verify"):
        build_engine(ctx)
    ctx.result = STAGES[args.stage](ctx)
    log("aftercare.cli", f"stage {args.stage} end ({time.time() - t0:.1f}s)")
    return ctx


if __name__ == "__main__":
    main()
