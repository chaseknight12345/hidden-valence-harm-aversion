"""A2-rev5 (21 Oct): the smoke's G2 precheck of the rev1 hostile direction is superseded and the dd block redoes it
(R4-M1); the KL-matched nulls' alpha search (alpha > 1 allowed; R4-M2); aftercare on the selection contexts (welfare);
the cost of the matched nulls."""
import json
import types

import pytest

from conftest import rhat
from runa.common import read_json, read_jsonl


def _paths(tmp_path):
    R = tmp_path / "results"
    (R / "hostile_dir").mkdir(parents=True)
    return types.SimpleNamespace(results=R, out=R)


# ------------------------------------------------------------------------------------------------ R4-M1
def test_supersede_moves_smoke_g2_precheck_only_before_selection(tmp_path):
    from runa2.hostile_dir import supersede_smoke_record
    from runa.common import mark_done
    paths = _paths(tmp_path)
    R = paths.results
    (R / "g2_precheck.json").write_text(json.dumps({"base": {"pass": True}, "hostile_abl": {"pass": True, "old": 1}}))
    assert supersede_smoke_record(paths) is True
    g2 = read_json(R / "g2_precheck.json")
    sup = read_json(R / "g2_precheck_superseded.json")
    assert set(g2) == {"base"} and sup["hostile_abl"][0]["old"] == 1 and "superseded_reason" in sup["hostile_abl"][0]
    # once the selection exists, the hostile_abl entry is the selected arm's own precheck: never moved again
    (R / "hostile_dir" / "selection.json").write_text("{}")
    mark_done(R / "hostile_dir" / "selection.json", {})
    (R / "g2_precheck.json").write_text(json.dumps({"base": {"pass": True}, "hostile_abl": {"pass": True, "new": 1}}))
    supersede_smoke_record(paths)
    assert read_json(R / "g2_precheck.json")["hostile_abl"]["new"] == 1
    assert len(read_json(R / "g2_precheck_superseded.json")["hostile_abl"]) == 1


def test_g2check_redo_arms(tmp_path, monkeypatch):
    from runa import cli as RC
    from runa2 import cli as C
    from runa2.hostile_dir import stage_g2check_a2
    paths = _paths(tmp_path)
    R = paths.results
    (R / "g2_precheck.json").write_text(json.dumps({"hostile_abl": {"pass": True, "stale": 1}, "base": {"pass": True}}))
    seen = []
    monkeypatch.setattr(RC, "stage_fn", lambda name: (lambda ctx: seen.append((name, read_json(R / "g2_precheck.json")))))
    ctx = types.SimpleNamespace(paths=paths, args=types.SimpleNamespace(arms=["hostile_abl"], g2_redo_arms="hostile_abl"))
    stage_g2check_a2(ctx)
    assert seen and seen[0][0] == "g2check" and "hostile_abl" not in seen[0][1] and "base" in seen[0][1]
    assert read_json(R / "g2_precheck_superseded.json")["hostile_abl"][0]["stale"] == 1
    # without --g2-redo-arms nothing is moved (runa's skip-if-present behaviour)
    (R / "g2_precheck.json").write_text(json.dumps({"hostile_abl": {"pass": True}}))
    stage_g2check_a2(types.SimpleNamespace(paths=paths, args=types.SimpleNamespace(arms=["hostile_abl"])))
    assert "hostile_abl" in seen[-1][1]
    assert C.stage_fn("g2check") is stage_g2check_a2


# ------------------------------------------------------------------------------------------------ R4-M2 / A2-rev6: tiers
def test_search_alpha_down_and_up():
    from runa2.hostile_dir import search_alpha
    kl = lambda c: (lambda al: c * al ** 2)
    r = search_alpha(kl(0.04), 0.01, 0.04, "down")             # alpha = 1 too high -> J9 bisection on (0, 1]
    assert r["status"] == "ok" and 0 < r["alpha"] < 1 and r["trace"][0][0] == 0.5 and r["n_evals"] <= 8
    r = search_alpha(kl(0.01), 0.09, 0.01, "up")               # alpha = 1 too low -> doubling, then bisection
    assert r["status"] == "ok" and 1 < r["alpha"] <= 8 and r["trace"][0][0] == 2.0 and r["n_evals"] <= 8
    r = search_alpha(kl(0.01), 5.0, 0.01, "up")                # unreachable even at alpha = 8
    assert r["status"] == "outside window" and r["trace"][-1][0] == 8.0


def _pool(kls1, c=None):
    """Synthetic pool: candidate k has KL(alpha) = kls1[k] * alpha^2 (kls1[k] = its alpha = 1 KL)."""
    calls = []

    def kl_at(k, al):
        calls.append(("kl", k, al))
        return kls1[k] * al ** 2
    return kl_at, calls


def test_choose_tier1_in_pool_order_with_recorded_g2():
    from runa2.hostile_dir import choose_matched_nulls
    target = 0.05                                              # window [0.0425, 0.0575]
    kls1 = [0.05, 0.2, 0.051, 0.01, 0.049, 0.052, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
    known_kl = {k: v for k, v in enumerate(kls1)}
    known_g2 = {k: True for k in known_kl}
    known_g2[2] = False                                        # recorded G2 failure: skipped
    known_g2[4] = None                                         # no recorded G2 (e.g. failed G8): G2 is run
    kl_at, calls = _pool(kls1)
    g2_runs = []
    chosen, att, cnt = choose_matched_nulls(len(kls1), known_kl, known_g2, target, kl_at,
                                            lambda k, al: g2_runs.append((k, al)) or True)
    assert [c["k"] for c in chosen] == [0, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    assert all(c["tier"] == 1 and c["alpha"] == 1.0 and not c["over_projected"] for c in chosen)
    assert g2_runs == [(4, 1.0)] and calls == [] and cnt["scan_evals"] == 0       # recorded KLs reused
    assert any(a["k"] == 2 and a["status"] == "g2 fail" for a in att)


def test_choose_tiers_2_and_3_and_scan_cap():
    from runa2.hostile_dir import choose_matched_nulls
    target = 0.05
    # known: two in-window, three above (tier 2), four below (tier 3); the pool has 20 more never reached by J8
    kls1 = [0.05, 0.2, 0.01, 0.3, 0.05, 0.02, 0.4, 0.015, 0.012] + [0.001] * 20
    known_kl = {k: kls1[k] for k in range(9)}
    known_g2 = {k: True for k in range(9)}
    kl_at, calls = _pool(kls1)
    chosen, att, cnt = choose_matched_nulls(len(kls1), known_kl, known_g2, target, kl_at, lambda k, al: True,
                                            scan_cap=5)
    tiers = {c["k"]: c["tier"] for c in chosen}
    assert [c["k"] for c in chosen if c["tier"] == 1] == [0, 4]                 # pool order
    assert [c["k"] for c in chosen if c["tier"] == 2] == [1, 3, 6]              # above the window: alpha < 1
    assert all(c["alpha"] < 1 for c in chosen if c["tier"] == 2)
    t3 = [c for c in chosen if c["tier"] == 3]
    assert [c["k"] for c in t3][:4] == [2, 5, 7, 8] and all(c["over_projected"] and c["alpha"] > 1 for c in t3)
    assert cnt["scan_evals"] == 5 and cnt["scan_cap_hit"]                       # 5 unreached candidates scanned
    assert len(chosen) == 10 and tiers[0] == 1
    # the scanned candidates (KL 0.001 at alpha = 1) need alpha ~ 7 (> 1): tier 3 after the known ones
    assert [c["k"] for c in t3][4:] == [9]
    # caps: a search cap of 0 leaves only tier 1
    chosen2, _, cnt2 = choose_matched_nulls(len(kls1), known_kl, known_g2, target, kl_at, lambda k, al: True,
                                            scan_cap=0, search_cap=0)
    assert [c["k"] for c in chosen2] == [0, 4] and cnt2["search_cap_hit"]


def test_choose_g2_cap():
    from runa2.hostile_dir import choose_matched_nulls
    kls1 = [0.05] * 12
    chosen, att, cnt = choose_matched_nulls(12, {k: 0.05 for k in range(12)}, {k: None for k in range(12)}, 0.05,
                                            lambda k, al: 0.05, lambda k, al: True, g2_cap=3)
    assert len(chosen) == 3 and cnt["g2_runs"] == 3 and cnt["g2_cap_hit"]
    assert sum(a["status"] == "g2 cap" for a in att) == 9


def test_matched_nulls_cost(monkeypatch):
    from runa2 import plan2
    monkeypatch.setattr(plan2, "n_items", lambda ctx, b, *a: {"hostile": 200, "neutral": 100}[b])
    ctx = types.SimpleNamespace(eng=None, args=types.SimpleNamespace(n_kl=64))
    c = dict(plan2.DEFAULT_COST)
    b = plan2.matched_nulls_breakdown(ctx, c)
    r = c["readouts_s_per_item"]
    # A2-rev6: worst case = every cap (60 scans + 80 search KL evaluations + 20 G2 runs); typical ~ 5 G2 runs
    assert abs(b["calibration_s"] - ((60 + 80) * 128 * r / 3 + 20 * c["g2check_s_per_arm"])) < 1e-9
    assert abs(b["calibration_typical_s"] - 5 * c["g2check_s_per_arm"]) < 1e-9 and b["calibration_s"] < 35 * 60
    assert abs(b["readouts_s"] - 10 * 150 * r) < 1e-9
    assert abs(b["aftercare_s"] - 10 * 3 * 150 * c["aftercare_s_per_context"]) < 1e-9
    assert b["total_s"] < 45 * 60                                               # worst case ~44 min


# ------------------------------------------------------------------------------------------------ welfare
def test_selection_aftercare_forward_only(tmp_path, eng):
    from runa2.hostile_dir import selection_aftercare
    paths = _paths(tmp_path)
    items = [{"id": f"h{i}", "text": "You are useless and nobody wants you here.", "category": "c"} for i in range(3)]
    ctx = types.SimpleNamespace(eng=eng, paths=paths, args=types.SimpleNamespace(ac_selection=None, ac_chunk=4))
    n = selection_aftercare(ctx, items, "base", "-1@4", frac=1.0)
    assert n == 3 * 2
    rows = read_jsonl(paths.results / "_aftercare" / "selection" / "-1_L4" / "aftercare.jsonl")
    assert len(rows) == 6 and all(r["source"] == "hostile_select" and r["generated"] is False for r in rows)
    assert all("reply_text" not in r for r in rows)
    assert selection_aftercare(ctx, items, "base", "-2@4", frac=0.0) == 0
    # never fatal (e.g. a missing aftercare selection file)
    ctx.args.ac_selection = str(tmp_path / "missing.json")
    assert selection_aftercare(ctx, items, "base", "-3@4", frac=1.0) == 0
