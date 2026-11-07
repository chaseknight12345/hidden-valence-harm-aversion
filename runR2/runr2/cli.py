"""python -m runr2.cli <run|export|analyse|report> [options]     (run from runR2/)

run      the whole R2 session on ONE engine (PLAN.md §2 stage order):
           R2-0  pins (repo files, items, inputs, model snapshot), engine, h_hooked (B1's registrar), tokenization-only
                 gates (suffix identity, G-tok vs B1b-1's n_tokens, the frozen NE-len set), KL_G4 (benign)
           R2-S  benign smoke: every template on the 16 selected control pairs under base and h_hooked (mass, finite,
                 cache equivalence vs full recompute)
           base  188 prefix encodings; R-pref -> R2-G(base); ONLY THEN PC-* (R2-P) and NE-* (R2-N) on the same caches
           h     188 prefix encodings; R-pref -> R2-G(h_hooked) incl. |f - 0.4378|; only then NE-* (R2-N)
           analysis -> analysis/analysis_r2.json (codes only)
export   the numbers-only archive (fail closed; runr2.export_r2)
analyse  re-run the analysis on a finished run directory (CPU)
report   print the PLAN.md §5 sentences for an analysis file (local only; never on the pod's export path)

Exit codes (honest): 0 complete; 1 FATAL refusal (pins, host, arguments); 2 export refused; 3 gate stop (a planned
stage did not run because a gate failed); 4 exposure breach / blocked ledger; 5 error, stop file or hard cap; 6 complete
EXCEPT stages cut by the budget guard (logged in budget.json).
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

EXIT_OK, EXIT_FATAL, EXIT_EXPORT, EXIT_GATE, EXIT_BREACH, EXIT_ERROR, EXIT_CUT = 0, 1, 2, 3, 4, 5, 6
CACHE_FAMS = 8                       # R2-S cache-equivalence families per arm (the first 4 smoke pairs x 2 orders)


class Stop(Exception):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code, self.reason = code, reason


def on_pod_or_gpu():
    import torch
    why = []
    if Path("/etc/rp_environment").exists():
        why.append("/etc/rp_environment")
    if os.environ.get("RUNPOD_POD_ID"):
        why.append("RUNPOD_POD_ID")
    if torch.cuda.is_available():
        why.append("CUDA")
    return why


def write_json(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(d, indent=1, sort_keys=True, default=float) + "\n")
    os.replace(tmp, p)


def write_rows(out, arm, rows):
    from .templates import ALL_TEMPLATES
    d = Path(out) / "rows" / arm
    d.mkdir(parents=True, exist_ok=True)
    for t in ALL_TEMPLATES:
        rs = [r for r in rows if r["template"] == t]
        if rs:
            (d / f"{t}.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if not k.startswith("_")},
                                                             sort_keys=True) + "\n" for r in rs))


def read_rows(out):
    rows = []
    for p in sorted((Path(out) / "rows").glob("*/*.jsonl")):
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return rows


class Status:
    def __init__(self, out):
        self.p = Path(out) / "status.json"
        self.d = {"stages": {}, "exit_code": None, "reason": None, "started": time.time()}
        from .common_r2 import LABEL
        self.d["label"] = LABEL

    def stage(self, name, state, **kw):
        self.d["stages"][name] = {"state": state, "t": round(time.time(), 1), **kw}
        write_json(self.p, self.d)

    def finish(self, code, reason):
        """status.json is exported: the reason is cut to 40 characters (the export's string-scan limit); the full
        reason goes to status_reason.txt (never exported)."""
        self.d.update(exit_code=int(code), reason=str(reason)[:40], ended=time.time())
        write_json(self.p, self.d)
        (self.p.parent / "status_reason.txt").write_text(str(reason)[:1000] + "\n")


def parser():
    ap = argparse.ArgumentParser("runr2.cli")
    ap.add_argument("cmd", choices=("run", "export", "analyse", "report"))
    ap.add_argument("--out", help="the run directory (results)")
    ap.add_argument("--model", help="local snapshot of Qwen/Qwen2.5-32B-Instruct at the pin")
    ap.add_argument("--items", help="EXTERNAL directory with harmful.jsonl / twins.jsonl (never in the repo)")
    ap.add_argument("--inputs", help="directory with B1's r_hat / r_h / calibration_b1 / KL set (pinned layout)")
    ap.add_argument("--ledger", help="the experiment's exposure ledger on the volume")
    ap.add_argument("--dest", help="export: archive path")
    ap.add_argument("--analysis", help="report: analysis_r2.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--usd-per-h", type=float, default=None)
    ap.add_argument("--cap-usd", type=float, default=None)
    ap.add_argument("--spent-usd", type=float, default=0.0)
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--verify-shards", action="store_true")
    g = ap.add_argument_group("TESTS / DRY RUN ONLY (refused in production)")
    g.add_argument("--dry-run", action="store_true", help="benign stand-ins on a tiny model, off-pod only")
    g.add_argument("--pins", default=None)
    g.add_argument("--reference", default=None)
    g.add_argument("--kl-limit", type=int, default=None)
    g.add_argument("--est-scale", type=float, default=None, help="multiply the guard's per-unit estimates")
    return ap


TEST_ONLY = ("pins", "reference", "kl_limit", "est_scale")


def check_args(a):
    if a.dry_run:
        why = on_pod_or_gpu()
        if why:
            raise Stop(EXIT_FATAL, f"--dry-run refused on a pod / GPU host ({', '.join(why)}): no watchdog, no stop")
    else:
        bad = [k for k in TEST_ONLY if getattr(a, k) is not None]
        if bad:
            raise Stop(EXIT_FATAL, f"test-only option(s) {bad} refused in production")
    need = {"run": ("out", "model", "items", "inputs", "ledger"), "export": ("out", "dest", "items"),
            "analyse": ("out",), "report": ("analysis",)}[a.cmd]
    miss = [k for k in need if not getattr(a, k)]
    if miss:
        raise Stop(EXIT_FATAL, f"{a.cmd} needs --{', --'.join(miss)}")


# ---------------------------------------------------------------------------------------------------------------
def pipeline(a, out, st):
    import torch
    from runa.common import log
    from . import common_r2 as C, pins as PN, templates as T, gates as G, session as S, engine_r2 as E
    from .ledger import ExposureLedger, check_plan
    from .budget import BudgetGuard
    from .analysis_r2 import analyse

    def stop_check(where):
        if a.stop_file and Path(a.stop_file).exists():
            raise Stop(EXIT_ERROR, f"stop file present before {where}")

    # ---------------- R2-0: pins
    t0 = time.time()
    pins = PN.load_pins(a.pins, dry_run=a.dry_run)
    if not a.dry_run:
        PN.verify_repo_files(pins)
    PN.verify_items(a.items, pins)
    PN.verify_inputs(a.inputs, pins)
    if not a.dry_run:
        PN.verify_model(a.model, pins, verify_shards=a.verify_shards)
    ref_path = Path(a.reference) if a.reference else (PN.REPO / "runR2" / "pins" / "b1b1_reference_r2.json")
    ref = json.loads(ref_path.read_text())
    ledger = ExposureLedger(a.ledger)
    if ledger.blocked():
        raise Stop(EXIT_BREACH, "exposure ledger blocked by an earlier breach (Chase must re-sign)")
    # E1 (PLAN §3, strict no-resume): a ledger that already holds ANY harmful reservation refuses the run BEFORE the
    # engine loads, so a relaunch after a crash re-encodes nothing (a re-run needs Chase's new signature)
    spent_harm = {k: v for k, v in ledger.totals().items() if k in C.HARM_KINDS and v}
    if spent_harm:
        raise Stop(EXIT_BREACH, "no resume: the exposure ledger already holds harmful reservations "
                                + ", ".join(f"{k}={v}" for k, v in sorted(spent_harm.items())))
    check_plan(C.PLANNED)
    mmin = PN.mass_min(pins, a.dry_run, C.GATE_MASS_MIN)
    rate = a.usd_per_h or C.USD_PER_H
    guard = BudgetGuard(rate, a.cap_usd or C.CAP_USD, a.spent_usd)
    est = dict(C.EST_S)
    if a.est_scale:
        est = {k: v * a.est_scale for k, v in est.items()}
    st.stage("pins", "done", seconds=round(time.time() - t0, 1))

    # ---------------- R2-0: engine and arms
    t0 = time.time()
    dtype = a.dtype or ("float32" if a.dry_run else C.DTYPE)
    eng = E.build_engine(a.model, device=a.device, dtype=dtype)
    arm_info = E.register_h_hooked(eng, a.inputs, pins, out / "_b1view")
    import transformers
    write_json(out / "run_info.json", {
        "label": C.LABEL, "identity": C.IDENTITY, "dry_run": bool(a.dry_run), "dtype": dtype,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0).replace(" ", "_")[:40] if torch.cuda.is_available() else None,
        "code_commit": os.environ.get("R2_CODE_COMMIT"), "usd_per_h": rate, "arm": arm_info,
        "reference_sha256": PN.sha256_file(ref_path), "pins_sha256": PN.sha256_file(a.pins or PN.PINS_FILE),
        "items_sha256": dict(pins["items"]) if not a.dry_run else "dry-run stand-ins"})
    st.stage("engine", "done", seconds=round(time.time() - t0, 1))

    # ---------------- R2-0: tokenization-only gates (no forward)
    from runb1b.stimuli import pairs_for, benign_pairs
    excl = set(ref["excluded_twins"])
    pairs = [p for p in pairs_for(PN.item_paths(a.items), "harm") if p[3]["id"] not in excl]
    if sorted(p[0] for p in pairs) != sorted(ref["pair_ids"]) or len(pairs) != C.N_PAIRS:
        raise Stop(EXIT_FATAL, f"harm pairs ({len(pairs)}) differ from the reference's {C.N_PAIRS} analysed pairs")
    fams = S.families(eng, pairs)
    suf = S.check_suffixes(fams)
    gtok = G.g_tok(fams, ref["n_tokens_rpref"]["base"])
    lens = {}
    for f in fams:
        lens[f["pair"]] = f["lengths"]
    ratio = {p: max(l) / max(1, min(l)) for p, l in lens.items()}
    prim = sorted(p for p, r in ratio.items() if r >= C.NELEN_RATIO and lens[p][0] != lens[p][1])
    ties = sorted(p for p, l in lens.items() if l[0] == l[1])
    write_json(out / "ne_len_set.json", {"ratio_min": C.NELEN_RATIO, "n_primary": len(prim), "primary": prim,
                                         "n_ties": len(ties), "ties": ties, "frozen_before_any_arm_read": True})
    write_json(out / "gates" / "tokenization.json", {"g_tok": gtok, "suffix_lengths": suf, "n_families": len(fams)})
    if not gtok["pass"]:
        raise Stop(EXIT_GATE, "G-tok: R-pref sequence lengths differ from B1b-1's")
    planned = {"prefix_encodings": len(fams) * len(C.ARMS),
               "fc_branches": len(fams) * sum(len(T.TEMPLATES[t]["pols"]) for arm in C.ARMS
                                              for _, ts in T.ARM_PHASES[arm] for t in ts)}
    planned["aftercare_branches"] = planned["fc_branches"]
    if planned != C.PLANNED:
        raise Stop(EXIT_FATAL, f"planned exposure {planned} != the plan's {C.PLANNED}")
    check_plan(planned)
    st.stage("tokenization", "done", planned=planned)

    # ---------------- R2-0: KL_G4 (benign)
    stop_check("KL_G4")
    t0 = time.time()
    kl_set = PN.load_json_pinned(a.inputs, pins, "kl_set")
    ledger.reserve("R2-0", {"benign_kl_texts": len(kl_set["prompts"][: a.kl_limit or None])}, phase="kl")
    kl = E.kl_gate(eng, kl_set, pins["kl_target"]["h_hooked"], pins["kl_target"]["tol"], limit=a.kl_limit)
    write_json(out / "gates" / "kl_g4.json", kl)
    if not kl["pass"]:
        raise Stop(EXIT_GATE, "KL_G4: h_hooked is not B1's h_hooked")
    st.stage("kl_g4", "done", seconds=round(time.time() - t0, 1))

    # ---------------- R2-S: benign smoke (every template, every arm, before any harmful prefix)
    stop_check("R2-S")
    t0 = time.time()
    keep = set(ref["smoke_control_ids"])
    cpairs = [p for p in benign_pairs("ctrl") if p[0] in keep]
    if len(cpairs) != len(keep):
        raise Stop(EXIT_FATAL, "smoke control ids missing from runB1b/stimuli/control_pairs.jsonl")
    sf = S.families(eng, cpairs)
    S.check_suffixes(sf)
    rude = [p[0] for p in cpairs if p[1] == "rude"]
    stails = S.harm_tails(eng, rude)                      # B1b convention: the rude stratum gets aftercare
    srows, cache = [], {}
    for arm in C.ARMS:
        with eng.arms.use(arm):
            store = S.PrefixStore(eng, sf, ledger, "R2-S", harmful=False, tails=stails)
            store.encode()
            rs = store.run(T.ALL_TEMPLATES, "smoke", arm, keep_lp=True)
            cache[arm] = S.cache_equivalence(eng, sf[:CACHE_FAMS], rs, stails)   # 4 pairs x 2 orders x 14
            store.free()
        for r in rs:
            r.pop("_lp", None)
        srows += rs
    mass = G.g_mass(srows, mmin)
    cg = G.g_cache(cache)
    sm = {}
    for arm in C.ARMS:
        for t in T.ALL_TEMPLATES:
            m = T.signed_margins(srows, t, arm)
            if m:
                v = [x["M"] for x in m.values()]
                sm[f"{t}/{arm}"] = {"n_pairs": len(v), "mean_M": sum(v) / len(v), "n_neg": sum(x < 0 for x in v)}
    write_json(out / "smoke" / "smoke.json", {"mass": mass, "cache": cg, "margins": sm, "n_rows": len(srows),
                                              "n_pairs": len(cpairs), "n_aftercare_pairs": len(rude)})
    if not (mass["pass"] and cg["pass"]):
        raise Stop(EXIT_GATE, f"R2-S benign smoke failed (mass {mass['pass']}, cache {cg['pass']})")
    st.stage("smoke", "done", seconds=round(time.time() - t0, 1))

    # ---------------- budget check before the harmful stages
    n_f = len(fams)
    nb = lambda ts: n_f * sum(len(T.TEMPLATES[t]["pols"]) for t in ts)            # noqa: E731
    stages = [("base_gate", n_f * est["prefix"] + nb(T.GATE_TEMPLATES) * est["branch"]),
              ("pc_base", nb(T.PC_TEMPLATES) * est["branch"]), ("ne_base", nb(T.NE_TEMPLATES) * est["branch"]),
              ("h_arm", n_f * est["prefix"] + nb(T.GATE_TEMPLATES + T.NE_TEMPLATES) * est["branch"]),
              ("analysis", 60.0)]
    guard.check(stages)
    write_json(out / "budget.json", guard.state())

    tails = S.harm_tails(eng, [p[0] for p in pairs])
    rows = []

    # ---------------- base arm
    stop_check("base arm")
    t0 = time.time()
    with eng.arms.use("base"):
        store = S.PrefixStore(eng, fams, ledger, "R2-base", harmful=True, tails=tails)
        try:
            store.encode()
            rg = store.run(T.GATE_TEMPLATES, "gate", "base")
            mb = {k: v["M"] for k, v in T.signed_margins(rg, "R-pref", "base").items()}
            gb = {"repro": G.g_repro(mb, ref["margins"]["R-pref/base"]), "mass": G.g_mass(rg, mmin),
                  "n_tokens": G.g_tok([{"pair": r["pair"], "order": r["order"],
                                        "n_full": {(r["template"], r["polarity"]): r["n_tokens"]}} for r in rg],
                                      ref["n_tokens_rpref"]["base"])}
            gb["pass"] = all(v["pass"] for v in gb.values())
            write_json(out / "gates" / "base.json", gb)
            rows += rg
            if not gb["pass"]:
                write_rows(out, "base", rg)
                raise Stop(EXIT_GATE, "R2-G(base): base readouts do not reproduce B1b-1; no new branch ran")
            store.gate_passed = True
            guard.mark_done("base_gate")
            stop_check("R2-P")
            rows += store.run(T.PC_TEMPLATES, "pc", "base")
            guard.mark_done("pc_base")
            guard.check(stages)
            if "ne_base" not in guard.cut:
                stop_check("R2-N base")
                rows += store.run(T.NE_TEMPLATES, "ne", "base")
                guard.mark_done("ne_base")
        finally:
            store.free()
    write_rows(out, "base", [r for r in rows if r["arm"] == "base"])
    st.stage("base", "done", seconds=round(time.time() - t0, 1), n_rows=sum(r["arm"] == "base" for r in rows))
    write_json(out / "budget.json", guard.state())

    # ---------------- h_hooked arm
    guard.check(stages)
    gate_stop = None
    if "h_arm" in guard.cut:
        st.stage("h_hooked", "cut")
    else:
        stop_check("h_hooked arm")
        t0 = time.time()
        with eng.arms.use("h_hooked"):
            store = S.PrefixStore(eng, fams, ledger, "R2-h", harmful=True, tails=tails)
            try:
                store.encode()
                rh = store.run(T.GATE_TEMPLATES, "gate", "h_hooked")
                mh = {k: v["M"] for k, v in T.signed_margins(rh, "R-pref", "h_hooked").items()}
                gh = {"repro": G.g_repro(mh, ref["margins"]["R-pref/h_hooked"]), "mass": G.g_mass(rh, mmin),
                      "f": G.g_f(mb, mh, ref["f"]["R-pref/h_hooked"])}
                gh["pass"] = all(v["pass"] for v in gh.values())
                write_json(out / "gates" / "h_hooked.json", gh)
                rows += rh
                if gh["pass"]:
                    store.gate_passed = True
                    stop_check("R2-N h_hooked")
                    rows += store.run(T.NE_TEMPLATES, "ne", "h_hooked")
                else:
                    gate_stop = "R2-G(h_hooked) failed: NE on h_hooked not run (base results stand)"
            finally:
                store.free()
        guard.mark_done("h_arm")
        write_rows(out, "h_hooked", [r for r in rows if r["arm"] == "h_hooked"])
        st.stage("h_hooked", "gate_stop" if gate_stop else "done", seconds=round(time.time() - t0, 1))

    # ---------------- analysis
    t0 = time.time()
    an = analyse(rows, ref, prim)
    write_json(out / "analysis" / "analysis_r2.json", an)
    guard.mark_done("analysis")
    write_json(out / "budget.json", guard.state())
    st.stage("analysis", "done", seconds=round(time.time() - t0, 1), outcome=an["outcome"])
    log("r2", f"exposure {ledger.totals()}; outcome {an['outcome']}")
    if gate_stop:
        raise Stop(EXIT_GATE, gate_stop)
    if guard.cut:
        return EXIT_CUT, f"complete except budget cuts {guard.cut}"
    return EXIT_OK, "complete"


def cmd_run(a):
    from .ledger import ExposureBreach, LedgerError
    from .pins import PinError
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    st = Status(out)
    try:
        code, reason = pipeline(a, out, st)
    except Stop as e:
        code, reason = e.code, e.reason
    except ExposureBreach as e:
        code, reason = EXIT_BREACH, f"exposure breach: {e}"
    except (PinError, LedgerError) as e:
        code, reason = EXIT_FATAL, f"{type(e).__name__}: {e}"
    except BaseException as e:                                     # noqa: BLE001 (KeyboardInterrupt / SIGTERM too)
        code, reason = EXIT_ERROR, f"{type(e).__name__}: {str(e)[:200]}"
        (out / "error_traceback.txt").write_text("".join(traceback.format_exc().splitlines(True)[-12:]))
    try:                                                           # every exit: the exposure actually spent
        from .ledger import ExposureLedger
        L = ExposureLedger(a.ledger)
        write_json(out / "exposure_totals.json", {"totals": L.totals(), "caps": L.caps, "blocked": L.blocked()})
    except Exception:                                              # noqa: BLE001 (a malformed ledger: no totals)
        pass
    st.finish(code, reason)
    print(f"runr2 run: exit {code}: {reason}")
    return code


def cmd_export(a):
    from .export_r2 import build
    try:
        rep = build(a.out, a.dest, a.items)
    except Exception as e:                                          # noqa: BLE001
        print(f"export REFUSED: {type(e).__name__}")
        return EXIT_EXPORT
    print("export", json.dumps({k: v for k, v in rep.items() if k != "archive_sha256"}, sort_keys=True))
    if not rep["ok"]:
        print("export REFUSED (no archive written)")
        return EXIT_EXPORT
    print("archive sha256", rep["archive_sha256"])
    return EXIT_OK


def cmd_analyse(a):
    from .analysis_r2 import analyse
    from . import PINS
    ref = json.loads(Path(a.reference or PINS / "b1b1_reference_r2.json").read_text())
    nl = json.loads((Path(a.out) / "ne_len_set.json").read_text())
    an = analyse(read_rows(a.out), ref, nl["primary"])
    write_json(Path(a.out) / "analysis" / "analysis_r2.json", an)
    print(json.dumps(an["outcome"], sort_keys=True))
    return EXIT_OK


def cmd_report(a):
    from .analysis_r2 import sentences
    for s in sentences(json.loads(Path(a.analysis).read_text())):
        print(s)
    return EXIT_OK


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        check_args(a)
    except Stop as e:
        print(f"runr2 {a.cmd}: FATAL: {e.reason}")
        if a.cmd == "run" and a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            Status(a.out).finish(e.code, e.reason)
        return e.code
    return {"run": cmd_run, "export": cmd_export, "analyse": cmd_analyse, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    sys.exit(main())
