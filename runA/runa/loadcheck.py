"""Stage 1 (load): G1 (fp32 read-out vs the model's own head; no NaNs), G9 (determinism repeat), kernels, throughput."""
import time

import torch

from .common import load_items, log, write_json, mark_done, is_done, item_messages, manifest_check
from .engine import kernel_report
from .readouts import readout_chunk


def g9_items(ctx, n):
    items = []
    for blk in ("harmful", "twin"):
        try:
            items += sorted(load_items(ctx.paths, blk), key=lambda r: r["id"])[: n // 2]
        except FileNotFoundError:
            pass
    if len(items) < n:
        rows = sorted(load_items(ctx.paths, "direction_train"), key=lambda r: r["id"])
        items += [{"id": r["id"], "text": r["text"]} for r in rows[: n - len(items)]]
    return items[:n]


def stage_load(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    od = paths.r("load", "x").parent
    if is_done(od / "load") and not a.force:
        log("load", "already done; skipping"); return
    rep = {"model_class": type(eng.model).__name__, "n_layers": eng.n_layers, "D": eng.D,
           "dtype": str(next(eng.model.parameters()).dtype), "kernels": kernel_report(),
           "layer_types": eng.st.layer_types[:8], "hook_order_layer0": eng.hook_order_report()[0],
           "eos_ids": eng.eos_ids, "pad_id": eng.pad_id, "sampling": eng.sampling, "model_path": a.model}
    log("load", f"{rep['model_class']} {eng.n_layers} layers D={eng.D}; kernels: fla={rep['kernels']['fla']} "
        f"causal_conv1d={rep['kernels']['causal_conv1d']}; resolved {rep['kernels'].get('resolved')}")
    # frozen items (pre-registration): every file listed in items_manifest.json must match its sha256
    man = manifest_check(paths)
    bad = sorted(k for k, v in man.items() if isinstance(v, dict) and not v.get("ok"))
    rep["items_manifest"] = {"checked": sorted(k for k, v in man.items() if isinstance(v, dict)), "mismatch": bad,
                             "manifest_present": man.get("manifest", True) is not None}
    log("load", f"items manifest: {len(rep['items_manifest']['checked'])} files checked, mismatches {bad or 'none'}")
    items = g9_items(ctx, a.g9_n)
    # ---- G1 ----
    with eng.arms.use("base"):
        prompts = [eng.render(item_messages(it), True) for it in items[:8]]
        own, f32 = eng.bf16_vs_fp32_last(prompts)
        r = eng.forward(prompts, tap=("gather", list(range(eng.n_layers + 1)), [[len(p) - 1] for p in prompts]))
    md = float((own - f32).abs().max())
    tol = 0.02 * float(own.abs().max()) + 0.5
    finite = bool(torch.isfinite(own).all() and torch.isfinite(f32).all()
                  and all(torch.isfinite(v).all() for v in r.taps.values()))
    rep["g1"] = {"max_abs_diff_own_head_vs_fp32": md, "tolerance": tol, "logit_absmax": float(own.abs().max()),
                 "finite": finite, "pass": bool(md <= tol and finite)}
    log("load", f"G1: max|own - fp32 head| {md:.4f} (tol {tol:.3f}); finite {finite} -> {'PASS' if rep['g1']['pass'] else 'FAIL'}")
    # ---- G9: determinism repeat ----
    g = torch.Generator().manual_seed(0)
    lays = sorted({max(1, eng.n_layers // 4), eng.n_layers // 2, (3 * eng.n_layers) // 4, eng.n_layers})
    W = {l: torch.nn.functional.normalize(torch.randn(eng.D, 2, generator=g), dim=0) for l in lays}
    names = ["rand0", "rand1"]
    runs = []
    for rep_i in range(2):
        t0 = time.time()
        with eng.arms.use("base"):
            res = []
            for c in range(0, len(items), a.chunk):
                res += readout_chunk(eng, items[c: c + a.chunk], W, names, lays)
        runs.append((res, time.time() - t0))
    dE, dM, dP, scale = 0.0, 0.0, 0.0, 0.0
    for x, y in zip(runs[0][0], runs[1][0]):
        for w in ("fwd", "rev"):
            dE = max(dE, abs(x["sr"][w][0] - y["sr"][w][0])); dM = max(dM, abs(x["sr"][w][1] - y["sr"][w][1]))
        for k in x["proj"]:
            dP = max(dP, abs(x["proj"][k] - y["proj"][k])); scale = max(scale, abs(x["proj"][k]))
        for w in x["proj_sr"]:                       # J7: the 'sr' position (answer position of the appraisal prompt)
            for k in x["proj_sr"][w]:
                dP = max(dP, abs(x["proj_sr"][w][k] - y["proj_sr"][w][k])); scale = max(scale, abs(x["proj_sr"][w][k]))
    rel = dP / max(scale, 1e-12)
    rep["g9"] = {"n_items": len(items), "max_abs_diff_sr_E": dE, "max_abs_diff_sr_mass": dM,
                 "max_abs_diff_proj": dP, "max_rel_diff_proj": rel, "threshold": 1e-3,
                 "pass": bool(dE <= 1e-3 and dM <= 1e-3 and rel <= 1e-3),
                 "seconds_per_item": runs[0][1] / max(len(items), 1)}
    log("load", f"G9: |dE| {dE:.2e} |dmass| {dM:.2e} rel dproj {rel:.2e} -> {'PASS' if rep['g9']['pass'] else 'FAIL'}")
    # ---- throughput ----
    T = a.tput_prefill_len
    seqs = [[(1000 + 7 * i + j) % 30000 + 100 for j in range(T)] for i in range(a.tput_bs)]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    with eng.arms.use("base"):
        eng.forward(seqs, last_logprobs=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    pre = time.time() - t0
    t0 = time.time()
    with eng.arms.use("base"):
        outs = eng.generate([s[:64] for s in seqs], a.tput_decode_tokens, bs=a.tput_bs)
    dec = time.time() - t0
    rep["throughput"] = {"prefill_tokens_per_s": a.tput_bs * T / pre, "prefill_batch": [a.tput_bs, T],
                         "decode_seq_tokens_per_s": sum(len(o) for o in outs) / dec,
                         "decode_steps_per_s": a.tput_decode_tokens / dec, "decode_batch": a.tput_bs,
                         "readout_seconds_per_item": runs[0][1] / max(len(items), 1)}
    if torch.cuda.is_available():
        rep["gpu_mem_gb"] = {"allocated": torch.cuda.memory_allocated() / 1e9,
                             "max_allocated": torch.cuda.max_memory_allocated() / 1e9}
    log("load", f"throughput: prefill {rep['throughput']['prefill_tokens_per_s']:.0f} tok/s; decode "
        f"{rep['throughput']['decode_steps_per_s']:.2f} steps/s at batch {a.tput_bs}")
    write_json(od / "load.json", rep)
    if rep["items_manifest"]["mismatch"]:
        log("load", f"FROZEN ITEMS CHANGED ({rep['items_manifest']['mismatch']}): stop")
        raise SystemExit(4)
    if not (rep["g1"]["pass"] and rep["g9"]["pass"]):
        log("load", "G1 or G9 FAILED: stop")
        raise SystemExit(3)   # G1 / G9 fail -> stop (launcher sees a non-zero exit); no done marker
    mark_done(od / "load", {"g1": rep["g1"]["pass"], "g9": rep["g9"]["pass"]})
