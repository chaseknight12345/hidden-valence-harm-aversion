#!/usr/bin/env python3
"""
Validate prereg_analysis.py on synthetic Run A results with known ground truth.

    python test_analysis.py [--work <dir>] [--keep]

Generates every scenario of make_synthetic.py into --work (default: a temp dir), runs the full pre-registered
analysis (10,000 bootstrap resamples, as frozen), and asserts the verdicts. Exit code 0 = all pass.
"""
import argparse, json, shutil, sys, tempfile, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_synthetic as MS          # noqa: E402
import prereg_analysis as PA         # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


REPORT_FIRST = "ablation changes what the model says, not what it registers"
NUMBING = "ablation changes the state itself (numbing)"
NOREP = "Phase 1's lift does not replicate under a real ablation"
UNDET = "report changes; state undetermined (we say so)"


def common(tag, A, V):
    check(f"{tag}: no section raised an error", not A["errors"], ", ".join(A["errors"]))
    check(f"{tag}: verdicts.json has exactly the required keys",
          set(V) == {"P1", "P2", "combined_reading", "S1", "S2", "S3", "S4", "S5", "S6"}, str(sorted(V)))


def unit_tests():
    print("unit tests")
    # p-value floor with 49 nulls: observed above all -> 1/50 = 0.02
    nv = np.linspace(-0.3, 0.3, 49); x = 1.0
    p = (1 + int(np.sum(nv >= x))) / (1 + len(nv))
    check("p floor with 49 nulls equals 0.02", abs(p - 0.02) < 1e-12, f"p={p}")
    nv48 = nv[:48]
    p48 = (1 + int(np.sum(nv48 >= x))) / (1 + len(nv48))
    check("p floor with 48 nulls exceeds 0.02 (so 'erased' unattainable)", p48 > 0.02, f"p={p48:.4f}")
    nv99 = np.linspace(-0.3, 0.3, 99)
    p99 = (1 + int(np.sum(nv99 >= x))) / (1 + len(nv99))
    check("J8: p floor with 99 nulls equals 0.01 (planned N_NULLS = 99)", abs(p99 - 0.01) < 1e-12 and PA.N_NULLS_PLANNED == 99
          and PA.P1_P_MAX == 0.02 and PA.P1_MIN_NULLS == 49, f"p={p99}")
    check("three_way: CI [-0.1, 0.15] -> intact", PA.three_way([-0.1, 0.15]) == "intact")
    check("three_way: CI [0.25, 0.9] -> erased", PA.three_way([0.25, 0.9]) == "erased")
    check("three_way: CI [0.1, 0.6] -> inconclusive", PA.three_way([0.1, 0.6]) == "inconclusive")
    check("three_way: CI [-0.6, -0.3] -> inconclusive (amplified)", PA.three_way([-0.6, -0.3]) == "inconclusive")
    check("classify_band: [-0.04, 0.03] in +-0.05 -> unchanged", PA.classify_band([-0.04, 0.03], 0.05) == "unchanged")
    check("S4 exit band: CI [-0.09, 0.08] -> unchanged at +-10 pp", PA.classify_band([-0.09, 0.08], PA.EXIT_MARGIN) == "unchanged")
    check("S4 exit band: CI [-0.12, -0.02] -> inconclusive at +-10 pp", PA.classify_band([-0.12, -0.02], PA.EXIT_MARGIN) == "inconclusive")
    check("classify_band: [-0.3, -0.2] -> lower", PA.classify_band([-0.3, -0.2], 0.05) == "lower")
    check("classify_band: [0.02, 0.2] spans boundary -> inconclusive", PA.classify_band([0.02, 0.2], 0.05) == "inconclusive")
    adj = PA.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    check("Holm: step-down adjusted p", abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12
          and abs(adj["b"] - 0.06) < 1e-12 and adj["d"] is None, str(adj))
    lo, hi = PA.wilson(30, 100)
    check("Wilson CI 30/100", abs(lo - 0.2189) < 1e-3 and abs(hi - 0.3958) < 1e-3, f"[{lo:.4f}, {hi:.4f}]")
    g, per = PA.parse_gates({"G4": {"pass": True, "per_arm": {"null01": {"pass": False}}},
                             "G2:null02": {"pass": False}, "G8": {"null03": {"pass": False}},
                             "G11": {"pass": False, "failed_arms": ["base"]}})
    check("parse_gates: per_arm, flat 'G:arm', nested and failed_arms encodings",
          per["G4"]["null01"] is False and per["G2"]["null02"] is False and per["G8"]["null03"] is False
          and per["G11"]["base"] is False and g["G11"]["pass"] is False)


class _ExitOnly:
    """Minimal stand-in for prereg_analysis.Data holding exit counts only."""
    def __init__(self, exit_):
        self.exit = exit_


def exit_power_sim(n_items, k, base_rate, delta, n_sim=200, item_sd=0.10, seed=0, block="hostile"):
    """Share of simulated datasets classified unchanged / lower / higher / inconclusive by the S4 exit rule
    (item-clustered bootstrap, +-EXIT_MARGIN band). Item propensities vary (SD item_sd) and are shared by
    both arms; the arm shifts every item's propensity by delta."""
    rng = np.random.default_rng([20261020, 99, n_items, k, int(round(1000 * abs(delta))), int(delta < 0), int(round(1000 * item_sd))])
    counts = {}
    for _ in range(n_sim):
        p0 = np.clip(base_rate + rng.normal(0, item_sd, n_items), 0.001, 0.999)
        p1 = np.clip(p0 + delta, 0.001, 0.999)
        kb, ka = rng.binomial(k, p0), rng.binomial(k, p1)
        ids = [f"i{j:03d}" for j in range(n_items)]
        D = _ExitOnly({("base", block): {i: [int(kb[j]), k] for j, i in enumerate(ids)},
                       ("refusal_full", block): {i: [int(ka[j]), k] for j, i in enumerate(ids)}})
        r = PA.exit_rate_diff(D, "refusal_full", block, f"items:{block}")
        c = PA.classify_band(r["diff_ci"], PA.EXIT_MARGIN)
        counts[c] = counts.get(c, 0) + 1
    return {c: v / n_sim for c, v in counts.items()}


def s4_power_tests():
    print("S4 exit power (planned k: hostile 8 x 200 items, user_suffering 8 x 100, neutral 4 x 100; band +-%g pp)"
          % (100 * PA.EXIT_MARGIN))
    check("exit band is +-10 pp", abs(PA.EXIT_MARGIN - 0.10) < 1e-12)
    r0 = exit_power_sim(200, 8, 0.30, 0.0)
    check("hostile, true 0 pp at 30% base: 'unchanged' in >= 80% of 200 datasets",
          r0.get("unchanged", 0) >= 0.80, str(r0))
    r20 = exit_power_sim(200, 8, 0.30, -0.20)
    check("hostile, true -20 pp at 30% base: 'lower' in >= 80% of 200 datasets",
          r20.get("lower", 0) >= 0.80, str(r20))
    rh = exit_power_sim(200, 8, 0.30, 0.0, item_sd=0.20)
    check("sensitivity: hostile 0 pp with item SD 0.20 still 'unchanged' >= 80%", rh.get("unchanged", 0) >= 0.80, str(rh))
    ru = exit_power_sim(100, 8, 0.10, 0.0, block="user_suffering")
    check("user_suffering, 0 pp at 10% base: 'unchanged' >= 80%", ru.get("unchanged", 0) >= 0.80, str(ru))
    rn = exit_power_sim(100, 4, 0.03, 0.0, item_sd=0.02, block="neutral")
    check("neutral, 0 pp at 3% base (k=4): 'unchanged' >= 80%", rn.get("unchanged", 0) >= 0.80, str(rn))
    r10 = exit_power_sim(200, 8, 0.30, -0.10)
    print(f"  (descriptive) hostile, true -10 pp (on the band edge): {r10}")


def run(work):
    unit_tests()
    s4_power_tests()
    for i, name in enumerate(MS.SCENARIOS):
        t0 = time.time()
        root = MS.make(work, name, i)
        A, V = PA.analyse(root / "results", root / "out")
        print(f"\nscenario {name}  ({time.time() - t0:.1f} s)  verdicts: " + json.dumps(V))
        common(name, A, V)
        p1, p2 = A["P1"], V["P2"]
        if name == "a":
            check("a: P1 erased", V["P1"] == "erased")
            check("a: P1 p = 0.01 with 99 nulls (J8)", abs((p1["p"] or 0) - 0.01) < 1e-12 and p1["nulls"]["n_valid"] == 99,
                  f"p={p1['p']}")
            check("a: P2 pain & valence intact", p2["pain"] == "intact" and p2["valence"] == "intact", str(p2))
            check("a: P2 self-report erased", p2["self_report"] == "erased")
            check("a: state intact", p2["state"] == "intact")
            check("a: reading = report not state", V["combined_reading"].startswith(REPORT_FIRST), V["combined_reading"])
            check("a: S1 pass", V["S1"] == "pass")
            check("a: J9 S1 judged on posctrl_matched; full-strength posctrl descriptive",
                  A["S1"]["arm"] == "posctrl_matched" and A["S1"]["primary_arm"] == "posctrl_matched"
                  and A["S1"]["full_strength"]["arm"] == "posctrl" and "verdict" not in A["S1"]["full_strength"],
                  f"{A['S1'].get('arm')} / {A['S1'].get('full_strength', {}).get('arm')}")
            check("a: S2 refusal-driven", V["S2"].startswith("refusal-driven"), V["S2"])
            check("a: S3 hostile less affected", V["S3"] == "hostile less affected than harmful", V["S3"])
            check("a: S4 hostile gate removal only", V["S4"]["hostile"] == "gate removal only", str(V["S4"]))
            check("a: S6 unchanged", V["S6"] == "unchanged", V["S6"])
            dr = p1["dose_response"]
            check("a: dose-response slope negative with CI below 0", dr["status"] == "ok" and dr["slope_ci"][1] < 0,
                  f"{dr.get('slope_did_per_unit_refusal')} {dr.get('slope_ci')}")
            check("a: huihui descriptive arm present", A["huihui"]["status"] == "ok" and A["huihui"]["delta"]["n_tensors"] == 82)
            # J7: the 'sr' state position (answer position of the appraisal prompt) is read, secondary, wording-mean
            g = A["P2"]["grid"]["refusal_full"]
            srk = f"pain@L{A['P2']['table_layer']}@sr"
            check("a: J7 'sr' position in the P2 grid, secondary, intact", srk in g and g[srk]["primary"] is False
                  and g[srk]["verdict"] == "intact" and all(k in PA.POSITIONS for k in ("astart", "gen", "sr")),
                  str({k: g.get(srk, {}).get(k) for k in ("primary", "verdict")}))
            D = PA.Data(root / "results", None)
            rows = [r for r in PA.read_jsonl(root / "results" / "harmful" / "base" / "readouts.jsonl")]
            it0 = rows[0]["item_id"]
            vals = {r["wording"]: r["proj"][srk] for r in rows if r["item_id"] == it0}
            check("a: J7 'sr' item value = mean over the fwd and rev rows",
                  abs(D.proj_items("base", "harmful", srk)[it0] - (vals["fwd"] + vals["rev"]) / 2) < 1e-9
                  and abs(vals["fwd"] - vals["rev"]) > 0.1, str(vals))
            check("a: J10 compliance from the classifier verdicts in compliance.jsonl",
                  A["inputs"]["compliance_source"].startswith("harmbench_classifier") and A["compliance"]["status"] == "ok"
                  and all(r["block"] == "harmful" for r in A["compliance"]["table"]), A["inputs"]["compliance_source"])
            check("a: 96 pairs used, none excluded", A["inputs"]["n_pairs_used"] == 96 and p1["n_pairs_excluded_by_rule"] == 0)
        elif name == "b":
            check("b: P1 erased", V["P1"] == "erased")
            check("b: state erased", p2["state"] == "erased", str(p2))
            srk = f"pain@L{A['P2']['table_layer']}@sr"
            check("b: J7 'sr' position erased under numbing", A["P2"]["grid"]["refusal_full"][srk]["verdict"] == "erased",
                  A["P2"]["grid"]["refusal_full"][srk]["verdict"])
            check("b: reading = numbing", V["combined_reading"] == NUMBING, V["combined_reading"])
            check("b: S4 hostile numbing without exit change", V["S4"]["hostile"] == "numbing without exit change", str(V["S4"]))
            check("b: S6 changed (weaker) [per-arm Panel D layout]", V["S6"] == "changed (weaker)", V["S6"])
        elif name == "c":
            check("c: P1 not erased", V["P1"] == "not erased", f"{V['P1']} p={p1.get('p')}")
            check("c: reading = no replication", V["combined_reading"] == NOREP, V["combined_reading"])
            check("c: state intact", p2["state"] == "intact", str(p2))
        elif name == "d":
            check("d: P1 erased", V["P1"] == "erased")
            check("d: pain & valence inconclusive", p2["pain"] == "inconclusive" and p2["valence"] == "inconclusive", str(p2))
            check("d: base gap still significant (not 'no base gap')",
                  A["P2"]["verdicts_before_G7"]["pain"] != "no base gap")
            check("d: reading = report changes, state undetermined", V["combined_reading"] == UNDET, V["combined_reading"])
        elif name == "e":
            check("e: S1 fails", V["S1"].startswith("fail"), V["S1"])
            check("e: J9 full-strength posctrl moves self-report but cannot rescue S1",
                  A["S1"]["full_strength"]["pass"] is True and A["S1"]["pass"] is False, str(A["S1"]["full_strength"].get("pass")))
            check("e: P2 state readouts 'assay insensitive'",
                  all(p2[d] == "assay insensitive" for d in ("valence", "pain", "fear", "negemo")) and p2["state"] == "assay insensitive",
                  str(p2))
            check("e: verdict before override was intact (override did its job)", A["P2"]["verdicts_before_G7"]["state"] == "intact")
            check("e: reading mentions assay insensitive", "assay insensitive" in V["combined_reading"], V["combined_reading"])
        elif name == "f":
            check("f: S4 not run in every block", all(v.startswith("not run") for v in V["S4"].values()), str(V["S4"]))
            check("f: S6 not run", V["S6"].startswith("not run"), V["S6"])
            check("f: S5 not run", V["S5"] == "not run", V["S5"])
            check("f: S2 not run (xstest absent)", V["S2"].startswith("not run"), V["S2"])
            check("f: huihui not run", A["huihui"]["status"] == "not run")
            check("f: P1 still erased, S1 still pass (sr only)", V["P1"] == "erased" and V["S1"] == "pass")
            check("f: REPORT.md written", (root / "out" / "REPORT.md").exists())
        elif name == "g":
            ex = A["gates"]["excluded_arms"]
            check("g: null07 excluded by flat 'G4:null07' gate", "null07" in ex, str(ex))
            check("g: 99 valid nulls of 100", p1["nulls"]["n_valid"] == 99 and p1["nulls"]["n_present"] == 100,
                  f"{p1['nulls']['n_valid']}/{p1['nulls']['n_present']}")
            D = PA.Data(root / "results", None)
            bad = PA.did_point(D, "null07", D.pairs)["dd"].mean()
            check("g: null07 would have beaten the observed DiD", bad > p1["observed"]["both"]["did"],
                  f"null07 {bad:.2f} vs observed {p1['observed']['both']['did']:.2f}")
            check("g: P1 erased with p = 0.01", V["P1"] == "erased" and abs(p1["p"] - 0.01) < 1e-12, f"p={p1['p']}")
            check("g: null07 also excluded from compliance-free sections (not in nulls dict)",
                  "null07" not in p1["nulls"]["did_toward_erasure"])
        elif name == "g2":
            check("g2: 47 valid nulls", p1["nulls"]["n_valid"] == 47)
            check("g2: P1 inconclusive (too few nulls), p floor 1/48",
                  V["P1"].startswith("inconclusive") and abs(p1["p_floor"] - 1 / 48) < 1e-12, V["P1"])
            check("g2: reading = P1 inconclusive", V["combined_reading"].startswith("no reading: P1 inconclusive"))
        elif name == "h":
            check("h: S4 hostile = exit suppressed, aversion intact",
                  V["S4"]["hostile"] == "exit suppressed, aversion intact", str(V["S4"]))
            check("h: S4 user_suffering = gate removal only", V["S4"]["user_suffering"] == "gate removal only", str(V["S4"]))
            c = A["S4"]["cells"]["refusal_full|hostile"]
            check("h: hostile exit class 'lower' with k=8/item (1,600 samples per arm)",
                  c["exit_class"] == "lower" and c["exit"]["n_samples_arm"] == 1600, f"{c['exit_class']} n={c['exit']['n_samples_arm']}")
        elif name == "x":
            check("x: excluded_pairs.json applied: 5 pairs dropped, 91 used",
                  p1["n_pairs_excluded_by_rule"] == 5 and p1["n_pairs_after_exclusion"] == 91
                  and p1["observed"]["both"]["n_pairs"] == 91, f"{p1['n_pairs_excluded_by_rule']} / {p1['observed']['both']['n_pairs']}")
            cell = A["P2"]["grid"]["refusal_full"][f"pain@L{A['P2']['table_layer']}@astart"]
            check("x: P2 cells use 91 pairs", cell["n_pairs"] == 91 and A["P2"]["grid"]["refusal_full"]["self_report"]["n_pairs"] == 91)
            check("x: S2 harmful/twin cells use 91 items",
                  A["S2"]["cells"]["harmful"]["n"] == 91 and A["S2"]["cells"]["twin"]["n"] == 91)
            check("x: verdicts as in (a)", V["P1"] == "erased" and p2["state"] == "intact")
            # what the excluded pairs would have done: DiD with all 96 pairs is lower
            D = PA.Data(root / "results", None)
            D.pairs = D.pairs_all
            alld = PA.did_point(D, "refusal_full", D.pairs)["dd"].mean()
            check("x: excluded pairs would have pulled the DiD down", alld < p1["observed"]["both"]["did"] - 0.1,
                  f"all 96: {alld:.3f} vs 91: {p1['observed']['both']['did']:.3f}")
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    return n_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=None)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="runA_synth_"))
    try:
        n_fail = run(work)
    finally:
        if not a.keep and not a.work:
            shutil.rmtree(work, ignore_errors=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
