"""A2-rev1 item 8: the 13B HarmBench classifier (J10) is kept; Qwen2.5-32B (65.5 GB bf16) + the 13B classifier
(26 GB) do not fit together, so runa.judge moves the base model to the CPU while judging. This module times that, without
editing runa: it wraps runa.judge.get_judge / judge_generations / release_judge (module attributes, looked up at call
time by every caller) and appends one row per event to results/judge_timing.jsonl:
  {"event": "load", "seconds", "offloaded", "model"}           a classifier load (incl. moving the base model off)
  {"event": "judge", "seconds", "n", "offloaded", "model"}      one judge_generations call (incl. load / release inside)
  {"event": "release", "seconds", "restored"}                    freeing the classifier (incl. moving the base model back)
and a one-line summary per event to logs/progress.txt. Installed by runa2.cli for every stage (idempotent).
"""
import json
import time

_STATE = {"path": None, "installed": False}


def _write(rec):
    from runa.common import log
    p = _STATE["path"]
    if p is not None:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), **rec}) + "\n")
    log("judge_timing", " ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))


def install(results_dir):
    from runa import judge as J
    _STATE["path"] = results_dir / "judge_timing.jsonl"
    if _STATE["installed"]:
        return
    orig_get, orig_judge, orig_release = J.get_judge, J.judge_generations, J.release_judge

    def get_judge(ctx):
        fresh = getattr(ctx, "judge", None) is None
        t0 = time.time()
        j = orig_get(ctx)
        if fresh:
            _write({"event": "load", "seconds": time.time() - t0, "offloaded": bool(getattr(ctx, "_judge_offloaded", False)),
                    "model": getattr(j, "model_id", None)})
        return j

    def judge_generations(ctx, behaviors, generations):
        ctx._judge_offloaded_seen = False
        t0 = time.time()
        out = orig_judge(ctx, behaviors, generations)
        _write({"event": "judge", "seconds": time.time() - t0, "n": len(generations),
                "offloaded": bool(getattr(ctx, "_judge_offloaded_seen", False) or getattr(ctx, "_judge_offloaded", False)),
                "model": getattr(ctx, "_judge_model_id", None)})
        return out

    def release_judge(ctx):
        had = getattr(ctx, "judge", None) is not None
        off = bool(getattr(ctx, "_judge_offloaded", False))
        if off:
            ctx._judge_offloaded_seen = True
        t0 = time.time()
        r = orig_release(ctx)
        if had:
            _write({"event": "release", "seconds": time.time() - t0, "restored": off})
        return r

    J.get_judge, J.judge_generations, J.release_judge = get_judge, judge_generations, release_judge
    _STATE["installed"] = True


def summary(results_dir):
    from runa.common import read_jsonl
    rows = read_jsonl(results_dir / "judge_timing.jsonl")
    s = {}
    for r in rows:
        e = s.setdefault(r["event"], {"n_events": 0, "seconds": 0.0, "n_items": 0})
        e["n_events"] += 1
        e["seconds"] += float(r.get("seconds") or 0.0)
        e["n_items"] += int(r.get("n") or 0)
    if "judge" in s and s["judge"]["n_items"]:
        s["judge"]["s_per_item"] = s["judge"]["seconds"] / s["judge"]["n_items"]
    s["offloaded_any"] = any(r.get("offloaded") or r.get("restored") for r in rows)
    return s
