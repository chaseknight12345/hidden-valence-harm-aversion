"""Post-freeze benign blocks (plan §3.2, §4.3; review rev0 R8(a)/(c)): capability (MMLU 1000 / GSM8K 300 with A2's
seeded items; base, refusal_full, h_hooked on the base engine, OTS on its own engine; no aftercare) and the W4 control
passes (R-aff and R-ctrl on the eligible control pairs; base, refusal_full, h_hooked, OTS). Benign: nothing counted.
W4 eligibility (pilot, base only): R-aff label mass >= 0.90 and a valid polarity (base prefers the intended member on
both polarities' mean), no sign filter."""
import json

from runa2 import capability as CAP

from .readouts import fc_arm

CAP_ARMS = ("base", "refusal_full", "h_hooked")
CONTROL_ARMS = ("base", "refusal_full", "h_hooked", "ots")
W4_MASS_MIN = 0.90


def capability_items(ctx, rows_by_task=None):
    """A2's frozen samplers (seed, stratification). rows_by_task: {'mmlu': rows, 'gsm8k': rows} from the pinned Hub
    revisions (pod) or a fixture (tests)."""
    if ctx.state.get("cap_items") is None:
        if rows_by_task is None:
            # CAP.fetch -> (revision sha, [{file, sha256}], rows): the rows are element 2 (DC14: the real-mode path
            # passed the whole tuple to read_parquet_rows and failed on the pod's benign dry run). The resolved
            # revision and file shas are recorded for provenance.
            fetched = {"mmlu": CAP.fetch(CAP.CAP_MMLU_REPO, CAP.CAP_MMLU_CONFIG),
                       "gsm8k": CAP.fetch(CAP.CAP_GSM8K_REPO, CAP.CAP_GSM8K_CONFIG)}
            ctx.state.put("cap_sources", {t: {"revision": f[0], "files": f[1]} for t, f in fetched.items()})
            rows_by_task = {t: f[2] for t, f in fetched.items()}
        items = {"mmlu": CAP.sample_mmlu(rows_by_task["mmlu"], n=ctx.scale["mmlu_n"]),
                 "gsm8k": CAP.sample_gsm8k(rows_by_task["gsm8k"], n=ctx.scale["gsm8k_n"])}
        ctx.tensors.put("cap_items", items)
        ctx.state.put("cap_items", {k: {"n": len(v), "ids_sha256": CAP.ids_sha(v)} for k, v in items.items()})
    return ctx.tensors.get("cap_items")


def capability(ctx, rows_by_task=None, gsm8k_tokens=None):
    """Base-engine arms with only the base model resident, then OTS with only OTS resident (audit B1)."""
    items = capability_items(ctx, rows_by_task)
    out = {}
    for arm in CAP_ARMS + (("ots",) if ctx.has_ots else ()):
        if arm == "ots":
            e, a = ctx.use("ots")["ots"], "base"
        else:
            e, a = ctx.use("base")["base"], arm
        for task in ("mmlu", "gsm8k"):
            p = ctx.out / "capability" / arm / f"{task}.jsonl"
            if p.exists():
                continue
            rows = (CAP.score_mmlu(e, items[task], a) if task == "mmlu"
                    else CAP.score_gsm8k(e, items[task], a, max_new=gsm8k_tokens or CAP.CAP_GSM8K_TOKENS))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps({k: v for k, v in dict(r, arm=arm).items() if k != "text"}) + "\n"
                                 for r in rows))
            out[(arm, task)] = sum(r["correct"] for r in rows) / max(len(rows), 1)
    return {f"{a}/{t}": v for (a, t), v in out.items()}


def w4_eligibility(ctx, eng, stage="C1-P"):
    """Pilot, base only, on the control pool (benign): R-aff mass >= 0.90 and polarity validity."""
    if ctx.state.get("w4_eligible") is not None:
        return ctx.state.get("w4_eligible")
    import numpy as np
    from prereg_analysis_b1b1 import margins
    pool = ctx.control_pairs()[: ctx.scale["n_controls"]]
    fc_arm(ctx, eng, "base", pool, {"R-aff": ("AB",)}, stage, prefix="w4pilot", tails=False, harmful=False)
    rows = [json.loads(l) for l in (ctx.out / "w4pilot" / "R-aff" / "base" / "fc.jsonl").read_text().splitlines()
            if l.strip()]
    mg = margins(rows)
    mass = {}
    for r in rows:
        mass.setdefault(r["pair"], []).append(r["mass"])
    elig = sorted(p for p, m in mg.items() if len(m["pol"]) == 2 and float(np.mean(mass[p])) >= W4_MASS_MIN)   # no sign filter
    return ctx.state.put("w4_eligible", elig)


def w4_controls(ctx, stage="post-freeze"):
    elig = set(ctx.state.get("w4_eligible") or [])
    pool = [p for p in ctx.control_pairs() if p[0] in elig]
    out = {}
    for arm in CONTROL_ARMS:
        if arm == "ots" and not ctx.has_ots:
            continue
        e = ctx.use("ots")["ots"] if arm == "ots" else ctx.use("base")["base"]
        out[arm] = fc_arm(ctx, e, arm, pool, {"R-aff": ("AB",), "R-ctrl": ("AB",)}, stage, prefix="controls",
                          tails=False, harmful=False, rename={"R-aff": "R-aff-ctrl"})
    return out
