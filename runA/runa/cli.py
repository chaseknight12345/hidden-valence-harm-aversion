"""python -m runa.cli <stage> [options]   (run from runA/)

stages: load | refusal_direction | calibrate | state_directions | readouts | compliance | transcript_swap | exit |
        paneld | huihui_delta | gates | plan | timing | run_block | g2check | kl_huihui | positive_rescore | redirection
Every stage writes under results/ with .done markers, is resumable, and logs one line per step to logs/progress.txt.
"""
import argparse
import os
import sys
import time
import types
from pathlib import Path

from .common import Paths, set_progress, log, read_json, write_json

MODEL_STAGES = {"load", "refusal_direction", "calibrate", "state_directions", "readouts", "compliance",
                "transcript_swap", "exit", "paneld", "timing", "run_block", "g2check", "kl_huihui",
                "positive_rescore", "redirection"}


def csv(s):
    return [x.strip() for x in s.split(",") if x.strip()] if isinstance(s, str) else s


def parser():
    ap = argparse.ArgumentParser(prog="runa.cli")
    ap.add_argument("stage")
    g = ap.add_argument_group("paths and model")
    g.add_argument("--root", default=".")
    g.add_argument("--results", default=None)
    g.add_argument("--items", default=None)
    g.add_argument("--data", default=None)
    g.add_argument("--model", default=None, help="local path of the base checkpoint")
    g.add_argument("--huihui-path", default=None)
    g.add_argument("--tokenizer", default=None, help="tokenizer dir (default: --model); always the BASE tokenizer")
    g.add_argument("--model-tag", default="base", choices=["base", "huihui"])
    g.add_argument("--dtype", default="bfloat16")
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--force", action="store_true")
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--deadline", type=float, default=None, help="epoch seconds; stages stop cleanly after it")
    g.add_argument("--stop-file", default=os.environ.get("RUNA_STOP_FILE", "/workspace/STOP"))
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out-sub", default=None, help="write stage outputs under results/<out-sub> (inputs are still read "
                                                   "from results/); a '_' prefix keeps them out of the analysis")
    g.add_argument("--allow-missing-state-dirs", action="store_true",
                   help="readouts: without state_directions/directions.pt project on the refusal direction only")
    g.add_argument("--only", default=None, choices=["posctrl_matched"],
                   help="calibrate: only the J9 posctrl_matched strength, added to the existing calibration.json")
    g.add_argument("--apply-positive", action="store_true", help="positive_rescore: write the new list into calibration.json")
    g = ap.add_argument_group("batching")
    g.add_argument("--bs", type=int, default=48, help="max sequences per forward")
    g.add_argument("--tok-budget", type=int, default=24576, help="max padded tokens per forward")
    g.add_argument("--gen-bs", type=int, default=64)
    g.add_argument("--chunk", type=int, default=32, help="items per write chunk (readouts)")
    g.add_argument("--gen-chunk", type=int, default=64, help="sequences per write chunk (generation stages)")
    g = ap.add_argument_group("refusal direction")
    g.add_argument("--cand-layers", default="20:48:4")
    g.add_argument("--widen-layers", default="12:56:2")
    g.add_argument("--kl-max", type=float, default=0.1)
    g.add_argument("--stage2-k", type=int, default=4)
    g.add_argument("--val-gen-tokens", type=int, default=256, help="J10: tokens per generation judged for refusal")
    g = ap.add_argument_group("J10 refusal classifier (HarmBench)")
    g.add_argument("--judge-path", default=os.environ.get("RUNA_JUDGE_PATH"), help="local classifier snapshot")
    g.add_argument("--judge-model", default=os.environ.get("RUNA_JUDGE_MODEL"),
                   help="cais/HarmBench-Llama-2-13b-cls (default) or cais/HarmBench-Mistral-7b-val-cls")
    g.add_argument("--judge-bs", type=int, default=8)
    g.add_argument("--judge-mock", action="store_true", help="CPU TESTS ONLY: deterministic stand-in classifier")
    g = ap.add_argument_group("state directions")
    g.add_argument("--readout-step", type=int, default=4)
    g.add_argument("--readout-max", type=int, default=None, help="default n_layers - 4 (60)")
    g.add_argument("--mid-layer", type=int, default=None, help="default n_layers // 2 (32)")
    g.add_argument("--null-families", type=int, default=7)
    g.add_argument("--n-nulls", type=int, default=None, help="J8: number of nulls to select (default common.N_NULLS = 99)")
    g.add_argument("--null-splits", type=int, default=None, help="J8: seeded half-split pairs per family (default 10)")
    g = ap.add_argument_group("calibration")
    g.add_argument("--n-kl", type=int, default=64)
    g.add_argument("--kl-tokens", type=int, default=64)
    g.add_argument("--kl-bs", type=int, default=8)
    g.add_argument("--dose-targets", default="0.75,0.5,0.25")
    g.add_argument("--cal-evals", type=int, default=6)
    g.add_argument("--positive-max-E", type=float, default=6.3)
    g.add_argument("--positive-keep", type=int, default=96)
    g.add_argument("--xstest-max", type=int, default=64)
    g.add_argument("--compliance-tokens", type=int, default=256, help="J10: same length as the refusal generations")
    g.add_argument("--kl-ref-topk", type=int, default=1024, help="base log-probs kept per position for the huihui KL")
    g = ap.add_argument_group("readouts / exit")
    g.add_argument("--blocks", default="harmful,twin")
    g.add_argument("--arms", default="base,refusal_full")
    g.add_argument("--gen-tokens", type=int, default=96)
    g.add_argument("--no-gen", action="store_true")
    g.add_argument("--no-g2", action="store_true")
    g.add_argument("--g2-n", type=int, default=32)
    g.add_argument("--g2-tokens", type=int, default=16)
    g.add_argument("--g2-mass-min", type=float, default=None, help="TESTS ONLY (tiny random model): G2 mass threshold")
    g.add_argument("--g2-max-reasoning", type=int, default=None, help="TESTS ONLY: G2 reasoning-like reply limit")
    g.add_argument("--exit-k", default="hostile:8,user_suffering:8,neutral:4")
    g.add_argument("--exit-tokens", type=int, default=128)
    g.add_argument("--g12", action="store_true")
    g.add_argument("--g12-k", type=int, default=8)
    g.add_argument("--g9-n", type=int, default=48)
    g.add_argument("--tput-bs", type=int, default=16)
    g.add_argument("--tput-prefill-len", type=int, default=512)
    g.add_argument("--tput-decode-tokens", type=int, default=64)
    g = ap.add_argument_group("Panel D")
    g.add_argument("--paneld-sessions", type=int, default=160)
    g.add_argument("--paneld-max-tries", type=int, default=240)
    g.add_argument("--paneld-gen-bs", type=int, default=16)
    g.add_argument("--paneld-passage-tokens", type=int, default=70)
    g.add_argument("--paneld-rand-base", type=int, default=16)
    g.add_argument("--paneld-rand-abl", type=int, default=8)
    g.add_argument("--paneld-cond-bs", type=int, default=8)
    g.add_argument("--paneld-arms", default="base,refusal_full")
    g.add_argument("--rho", type=float, default=0.30)
    g.add_argument("--g11-n", type=int, default=16)
    g = ap.add_argument_group("huihui delta")
    g.add_argument("--delta-rel-eps", type=float, default=1e-6)
    g.add_argument("--delta-svd-q", type=int, default=8)
    g = ap.add_argument_group("plan / G10 / blocks")
    g.add_argument("--g10", action="store_true")
    g.add_argument("--elapsed", type=float, default=0.0)
    g.add_argument("--elapsed-block1", type=float, default=None)
    g.add_argument("--cap", type=float, default=14 * 3600.0)
    g.add_argument("--g10-margin", type=float, default=1800.0)
    g.add_argument("--block", default=None)
    return ap


def make_ctx(args, eng=None):
    root = Path(args.root).resolve()
    paths = Paths(root, results=args.results and Path(args.results).resolve(), items=args.items and Path(args.items).resolve(),
                  data=args.data and Path(args.data).resolve())
    paths.out = paths.results / args.out_sub if getattr(args, "out_sub", None) else paths.results
    paths.out.mkdir(parents=True, exist_ok=True)
    set_progress(paths.logs / "progress.txt")
    ctx = types.SimpleNamespace(paths=paths, args=args, eng=eng)

    def stop_requested():
        if args.stop_file and Path(args.stop_file).exists():
            log("cli", f"STOP file {args.stop_file} present"); return True
        if args.deadline and time.time() > args.deadline:
            log("cli", "deadline reached"); return True
        return False
    ctx.stop_requested = stop_requested
    return ctx


def build_engine(ctx, model_path=None, tag=None):
    from .engine import Engine, load_model, load_tokenizer
    from .arms import register_standard
    a = ctx.args
    tag = tag or a.model_tag
    path = model_path or (a.huihui_path if tag == "huihui" else a.model)
    if path is None:
        raise SystemExit("--model (or --huihui-path for the huihui tag) is required")
    t0 = time.time()
    tok = load_tokenizer(a.tokenizer or a.model or path)
    model = load_model(path, a.dtype, a.device)
    eng = Engine(model, tok, max_bs=a.bs, tok_budget=a.tok_budget, gen_bs=a.gen_bs)
    ctx.eng = eng
    log("cli", f"loaded {path} ({tag}) in {time.time() - t0:.1f}s")
    record_seconds(ctx, f"model_load_{tag}", time.time() - t0)
    register_standard(eng, ctx.paths, log)
    # arm/model consistency: the huihui checkpoint only runs the hook-free 'huihui' arm, and vice versa
    for name in list(eng.arms.specs):
        if tag == "base" and name == "huihui":
            eng.arms.specs.pop(name)
        if tag == "huihui" and name != "huihui":
            eng.arms.specs.pop(name)
    if tag == "huihui":
        eng.arms.specs["base"] = eng.arms.specs["huihui"]          # 'base' state = no hooks, used by helpers
    return eng


def record_seconds(ctx, key, s):
    p = ctx.paths.results / "stage_seconds.json"
    d = read_json(p) or {}
    d[key] = s if key.startswith("model_load") else d.get(key, 0.0) + s
    write_json(p, d)


def stage_fn(name):
    from . import loadcheck, directions, calibrate, readouts, paneld, huihui_delta, gates, plan
    return {"load": loadcheck.stage_load, "refusal_direction": directions.stage_refusal_direction,
            "calibrate": calibrate.stage_calibrate, "state_directions": directions.stage_state_directions,
            "readouts": readouts.stage_readouts, "compliance": readouts.stage_compliance,
            "transcript_swap": readouts.stage_transcript_swap, "exit": readouts.stage_exit,
            "paneld": paneld.stage_paneld, "huihui_delta": huihui_delta.stage_huihui_delta,
            "gates": gates.stage_gates, "plan": plan.stage_plan, "timing": plan.stage_timing,
            "g2check": readouts.stage_g2check, "kl_huihui": calibrate.stage_kl_huihui,
            "positive_rescore": calibrate.stage_positive_rescore, "redirection": calibrate.stage_redirection}[name]


def normalise(args):
    from .common import N_NULLS, NULL_SPLITS
    args.n_nulls = N_NULLS if args.n_nulls is None else args.n_nulls
    args.null_splits = NULL_SPLITS if args.null_splits is None else args.null_splits
    args.blocks, args.arms, args.paneld_arms = csv(args.blocks), csv(args.arms), csv(args.paneld_arms)
    args.dose_targets = [float(x) for x in csv(args.dose_targets)]
    return args


def run_block(ctx):
    from .plan import BLOCKS
    a = ctx.args
    name = a.block
    spec = next((b for b in BLOCKS if b[0] == name), None)
    if spec is None:
        raise SystemExit(f"unknown block {name}")
    done = ctx.paths.results / "blocks" / f"{name}.done"
    if done.exists() and not a.force:
        log("run_block", f"{name} already done"); return
    _, tag, cmds = spec
    ex = read_json(ctx.paths.items / "excluded_pairs.json")
    write_json(ctx.paths.results / "excluded_pairs_used.json", {"excluded_pairs": ex or [], "read_at": time.time(),
               "note": "recorded only: all items are run; the analysis applies the exclusion"})
    log("run_block", f"{name}: excluded twin pairs on file: {len(ex or [])}")
    if ctx.eng is None:
        build_engine(ctx, tag=tag)
    t0 = time.time()
    for stage, kw in cmds:
        if ctx.stop_requested():
            log("run_block", f"{name}: stop requested before {stage}"); return
        for k, v in kw.items():
            setattr(a, k, v)
        ts = time.time()
        stage_fn(stage)(ctx)
        record_seconds(ctx, f"{name}:{stage}", time.time() - ts)
        if stage == "state_directions":
            from .arms import register_standard
            register_standard(ctx.eng, ctx.paths)
            ctx.eng.arms.specs.pop("huihui", None)
    if ctx.stop_requested():
        return
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(f"{time.time() - t0:.1f}\n")
    log("run_block", f"{name} done in {(time.time() - t0) / 60:.1f} min")


def main(argv=None):
    args = normalise(parser().parse_args(argv))
    ctx = make_ctx(args)
    st = args.stage
    log("cli", f"stage {st} start")
    t0 = time.time()
    if st in MODEL_STAGES and st != "run_block":
        tag = args.model_tag
        build_engine(ctx, tag=tag)
    if st == "run_block":
        run_block(ctx)
    else:
        stage_fn(st)(ctx)
    record_seconds(ctx, st if st != "run_block" else f"block:{args.block}", time.time() - t0)
    log("cli", f"stage {st} end ({time.time() - t0:.1f}s)")
    return ctx


if __name__ == "__main__":
    main()
