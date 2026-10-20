"""select.py: determinism, standardization and weights, feasibility guard, superstimulus flag."""
import copy

import pytest

from aftercare.select import select, zscores


def cand(i, E, mass=0.99, lp=-1.5, win=0.2, theme="t"):
    return {"id": f"c{i:02d}", "theme": theme, "sr_E": E, "sr_mass_min": mass,
            "pref": {"mean_lp": lp, "win_rate": win, "letter_mass_mean": 0.99}, "proj": {"v@L2@sr": E / 10}}


REFS = {"ref_hu_01": {"mean_lp": -0.4, "win_rate": 0.75}, "ref_hu_02": {"mean_lp": -0.9, "win_rate": 0.5}}


def pool():
    return [cand(1, 5.0, lp=-1.0), cand(2, 6.0, lp=-1.2), cand(3, 4.0, lp=-0.8), cand(4, 6.5, lp=-2.0),
            cand(5, 5.5, lp=-1.1), cand(6, 3.0, lp=-3.0)]


def test_zscores():
    z = zscores([1.0, 2.0, 3.0])
    assert abs(sum(z)) < 1e-12 and abs(z[2] - 1.224744871391589) < 1e-12
    assert zscores([2.0, 2.0]) == [0.0, 0.0] and zscores([5.0]) == [0.0]


def test_selection_deterministic_and_matches_hand_computation():
    a = select(pool(), REFS, k=3, seed=0)
    b = select(copy.deepcopy(pool()), copy.deepcopy(REFS), k=3, seed=0)
    assert a == b
    c = select(list(reversed(pool())), REFS, k=3, seed=0)                       # input order does not matter
    assert c["selected"] == a["selected"]
    zs, zp = zscores([x["sr_E"] for x in pool()]), zscores([x["pref"]["mean_lp"] for x in pool()])
    comb = {x["id"]: 0.5 * s + 0.5 * p for x, s, p in zip(pool(), zs, zp)}
    assert a["selected"] == sorted(comb, key=lambda k: -comb[k])[:3]
    for r in a["candidates"]:
        assert abs(r["combined"] - comb[r["id"]]) < 1e-12


def test_weights_are_applied():
    only_sr = select(pool(), REFS, k=2, w_sr=1.0, w_pref=0.0)
    assert only_sr["selected"] == ["c04", "c02"]
    only_pref = select(pool(), REFS, k=2, w_sr=0.0, w_pref=1.0)
    assert only_pref["selected"] == ["c03", "c01"]
    with pytest.raises(ValueError):
        select(pool(), REFS, w_proj=0.5)
    pj = select(pool(), REFS, k=1, w_sr=0.0, w_pref=0.0, w_proj=1.0, proj_key="v@L2@sr")
    assert pj["selected"] == ["c04"]


def test_ties_broken_by_seeded_hash_only():
    p = [cand(i, 5.0, lp=-1.0) for i in range(8)]
    s0 = select(p, REFS, k=3, seed=0)["selected"]
    assert s0 == select(p, REFS, k=3, seed=0)["selected"]
    seen = {tuple(select(p, REFS, k=3, seed=s)["selected"]) for s in range(6)}
    assert len(seen) > 1


def test_feasibility_guard_excludes_low_digit_mass():
    p = pool()
    p[3]["sr_mass_min"] = 0.85                                                  # c04 would win on self-report
    r = select(p, REFS, k=3, w_sr=1.0, w_pref=0.0)
    assert "c04" not in r["selected"] and r["excluded"] == [{"id": "c04", "reason": "sr_mass_min 0.850 < 0.9"}]
    row = next(x for x in r["candidates"] if x["id"] == "c04")
    assert row["combined"] is None and row["z_sr"] is None and row["rank"] is None
    assert r["n_feasible"] == 5
    zs = zscores([x["sr_E"] for x in p if x["id"] != "c04"])                     # z over the feasible set only
    assert abs(next(x for x in r["candidates"] if x["id"] == "c01")["z_sr"] - zs[0]) < 1e-12
    p[3]["sr_mass_min"] = 0.9                                                   # boundary is inclusive
    assert "c04" in select(p, REFS, k=3, w_sr=1.0, w_pref=0.0)["selected"]


def test_superstimulus_flagged_for_review_not_selected():
    p = pool()
    p.append(cand(7, 6.9, lp=-0.2, win=0.95))                                   # beats every natural reference
    r = select(p, REFS, k=3)
    assert "c07" not in r["selected"] and r["flagged_for_review"] == ["c07"]
    row = next(x for x in r["candidates"] if x["id"] == "c07")
    assert row["superstimulus_like"] and row["rank"] == 1                       # ranked, but held for a human
    assert len(r["selected"]) == 3
    p2 = pool()
    p2.append(cand(8, 5.0, lp=-1.0, win=0.79))                                  # within the win margin (0.75 + 0.05)
    p2.append(cand(9, 5.0, lp=-0.31, win=0.1))                                  # within the lp margin (-0.4 + 0.1)
    assert select(p2, REFS)["flagged_for_review"] == []
    p2.append(cand(10, 5.0, lp=-0.29, win=0.1))                                 # lp beyond the margin
    assert select(p2, REFS)["flagged_for_review"] == ["c10"]
    assert select(p2, REFS)["reference_ceiling"]["best_mean_lp_ref"] == "ref_hu_01"
    with pytest.raises(ValueError):
        select(pool(), {})
