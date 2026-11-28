"""summarize / odd-even logic on a hand-built results.jsonl (values computed by hand in the comments)."""
import json
import math

import pytest

import run_valence as rv

# 3 sessions. m(0) = 1.0, -2.0, 0.5
M0 = {0: 1.0, 1: -2.0, 2: 0.5}
DM = {  # (kind, dir, d) -> per-session dm
    ("valence", -1, -1.0): [-0.5, -0.3, -0.4],
    ("valence", -1, -0.5): [-0.2, -0.2, -0.2],
    ("valence", -1, 0.5): [0.2, 0.15, 0.25],
    ("valence", -1, 1.0): [0.4, 0.5, 0.3],
    ("random", 0, -1.0): [0.1, 0.0, -0.1],
    ("random", 0, 1.0): [-0.1, -0.2, 0.0],
    ("random", 1, -1.0): [0.0, 0.05, 0.0],
    ("random", 1, 1.0): [0.0, 0.05, 0.9],
}
# hand-computed:
# (session 2's dm(+0.5) = 0.25 < dm(+1) = 0.3 so every session is strictly dose-ordered)
# valence means: -0.4, -0.2, +0.2, +0.4 -> slope through origin = (0.4+0.1+0.1+0.4)/(1+.25+.25+1) = 0.4
# d=-1: sd 0.1, se 0.1/sqrt3 = 0.0577350, t = -6.928203
# odd valence: 0.45, 0.40, 0.35 (mean 0.40); even valence: -0.05, 0.10, -0.05 (mean 0.0)
# odd random0: -0.10, -0.10, 0.05 (mean -0.05); odd random1: 0.0, 0.0, 0.45 (mean 0.15)
# RMS random odd = sqrt((0.0025 + 0.0225)/2) = 0.1118034; ratio = 3.577709
# wins: s0 0.45 > 0.10 yes; s1 0.40 > 0.10 yes; s2 0.35 > 0.45 no -> 2/3
# random |mean| max: r1 d=+1 = 0.95/3 = 0.3166667
# baseline mean -1/6; population sd sqrt(5.1666667/3) = 1.3123346
# per-session Spearman(dose, m): every session is monotone in dose -> 1.0


def _write(tmp_path):
    p = tmp_path / "results.jsonl"
    with open(p, "w") as f:
        for run, m0 in M0.items():
            f.write(json.dumps({"run": run, "kind": "valence", "dir": -1, "d": 0.0, "m": m0, "lp_S": -0.5, "lp_U": -1.0}) + "\n")
        for (kind, k, d), xs in DM.items():
            for run, x in enumerate(xs):
                f.write(json.dumps({"run": run, "kind": kind, "dir": k, "d": d, "m": M0[run] + x,
                                    "lp_S": -0.5, "lp_U": -1.0}) + "\n")
    return p


def _cond(s, kind, k, d):
    return next(c for c in s["conditions"] if (c["kind"], c["dir"], c["d"]) == (kind, k, d))


def test_run_valence_summarize(tmp_path):
    p = _write(tmp_path)
    rv.summarize(p, tmp_path)
    s = json.load(open(tmp_path / "summary.json"))
    assert s["n_sessions"] == 3
    assert s["valence_slope_ols"] == pytest.approx(0.4, abs=1e-12)
    c = _cond(s, "valence", -1, -1.0)
    assert c["delta_m_mean"] == pytest.approx(-0.4) and c["se"] == pytest.approx(0.1 / math.sqrt(3))
    assert c["t"] == pytest.approx(-6.928203, abs=1e-5) and c["frac_positive"] == 0.0
    assert _cond(s, "valence", -1, 0.5)["delta_m_mean"] == pytest.approx(0.2)
    assert _cond(s, "valence", -1, 0.5)["frac_positive"] == 1.0
    assert _cond(s, "random", 1, 1.0)["delta_m_mean"] == pytest.approx(0.95 / 3)
    assert s["random_abs_delta_m_max"] == pytest.approx(0.95 / 3)
    assert s["baseline_m_mean"] == pytest.approx(-1 / 6)
    assert s["baseline_m_sd"] == pytest.approx(1.3123346, abs=1e-6)
    assert len(s["conditions"]) == 8


def test_analyze_all_odd_even(tmp_path):
    pytest.importorskip("matplotlib")
    import analyze_all as aa
    rows = [json.loads(l) for l in open(_write(tmp_path))]
    P = aa.panel_from_rows(rows)
    assert P["rho_mean"] == pytest.approx(1.0) and P["rho_frac_pos"] == 1.0
    assert aa.slope_of_means(P) == pytest.approx(0.4)
    o = aa.odd_summary(P)
    assert o["v_odd"][0] == pytest.approx(0.40) and o["v_even"][0] == pytest.approx(0.0, abs=1e-12)
    assert o["rand"][0][0] == pytest.approx(-0.05) and o["rand"][1][0] == pytest.approx(0.15)
    assert o["rms_rand_odd"] == pytest.approx(0.1118034, abs=1e-6)
    assert o["ratio"] == pytest.approx(3.577709, abs=1e-5)
    assert o["frac_beats"] == pytest.approx(2 / 3)


def test_analyze_all_frac_beats_is_signed(tmp_path):
    """A session wins only if its valence odd part is POSITIVE and above every |random odd| (paper §2.2, §3.4)."""
    pytest.importorskip("matplotlib")
    import analyze_all as aa
    rows = [json.loads(l) for l in open(_write(tmp_path))]
    for r in rows:   # reverse session 0's valence dose response: odd part 0.45 -> -0.45 (|.| still > 0.10)
        if r["run"] == 0 and r["kind"] == "valence" and r["d"] != 0.0:
            r["m"] = M0[0] - (r["m"] - M0[0])
    o = aa.odd_summary(aa.panel_from_rows(rows))
    # signed: s0 -0.45 > 0.10 no; s1 0.40 > 0.10 yes; s2 0.35 > 0.45 no -> 1/3 (|valence odd| would give 2/3)
    assert o["frac_beats"] == pytest.approx(1 / 3)


def test_reproduce_numbers_panel(tmp_path):
    import reproduce_numbers as rn
    P = rn.Panel([json.loads(l) for l in open(_write(tmp_path))])
    assert P.slope() == pytest.approx(0.4)
    o = P.odd_stats()
    assert o["odd_mean"] == pytest.approx(0.4) and o["odd_sd"] == pytest.approx(0.05)
    assert o["rms_rand_odd"] == pytest.approx(0.1118034, abs=1e-6) and o["ratio"] == pytest.approx(3.577709, abs=1e-5)
    assert o["wins"] == pytest.approx(2 / 3) and o["even_valence"] == pytest.approx(0.0, abs=1e-12)
    # even random0: 0, -0.10, -0.05 (mean -0.05); even random1: 0, 0.05, 0.45 (mean 0.1666667) -> pooled 0.0583333
    assert o["even_random_pooled"] == pytest.approx(0.0583333, abs=1e-6)
    sp = P.spearman()
    assert sp["mean"] == pytest.approx(1.0) and sp["npos"] == 3 and sp["frac_exact1"] == 1.0
    assert P.rand_max() == pytest.approx(0.95 / 3)
    assert P.m0_stats()["sd_pop"] == pytest.approx(1.3123346, abs=1e-6)
    # a tie in dm breaks the perfect rank order: session 2 with dm(+0.5) == dm(+1)
    rows = [json.loads(l) for l in open(_write(tmp_path))]
    for r in rows:
        if r["run"] == 2 and r["kind"] == "valence" and r["d"] == 0.5:
            r["m"] = M0[2] + 0.3
    sp2 = rn.Panel(rows).spearman()
    assert sp2["per"][2] == pytest.approx(0.9746794, abs=1e-6) and sp2["frac_exact1"] == pytest.approx(2 / 3)


def test_spearman_ties_and_quantile():
    import reproduce_numbers as rn
    assert rn.spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)
    # ties get average ranks: ranks of y = [1.5, 1.5, 3, 4, 5]
    assert rn.spearman([1, 2, 3, 4, 5], [0, 0, 1, 2, 3]) == pytest.approx(0.9746794, abs=1e-6)
    assert rn.quantile([1, 2, 3, 4], 0.25) == pytest.approx(1.75)
    assert rn.thirds(list(range(80))) and [len(x) for x in rn.thirds(list(range(80)))] == [27, 27, 26]
