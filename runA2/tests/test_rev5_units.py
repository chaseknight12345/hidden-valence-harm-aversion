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


# ------------------------------------------------------------------------------------------------ R4-M2: alpha search
class _KLS:
    """KL grows with alpha^2 (alpha = the arm's layer_alpha)."""
    def __init__(self, eng, c):
        self.eng, self.c = eng, c

    def kl(self, name):
        return self.c * self.eng.arms.specs[name].layer_alpha ** 2


def test_kl_match_up_above_and_below_one(eng):
    from runa2.hostile_dir import kl_match_up
    d = rhat(eng.D, 41)
    kls = _KLS(eng, 0.01)
    r = kl_match_up(eng, kls, d, target=0.09)                  # needs alpha ~ 3 (> 1): doubling, then bisection
    assert r["status"] == "ok" and 1 < r["alpha"] <= 8 and 0.85 * 0.09 <= r["kl"] <= 1.15 * 0.09
    assert r["n_evals"] <= 8 and r["trace"][0][0] == 1.0
    r = kl_match_up(eng, kls, d, target=0.0025)                # alpha ~ 0.5 (< 1): bisection below 1
    assert r["status"] == "ok" and 0 < r["alpha"] < 1
    r = kl_match_up(eng, kls, d, target=5.0)                   # unreachable even at alpha = 8 (KL 0.64)
    assert r["status"] == "outside window" and r["alpha"] is None and r["trace"][-1][0] == 8.0 and r["n_evals"] <= 8
    assert "_knull" not in eng.arms.specs


def test_matched_nulls_cost(monkeypatch):
    from runa2 import plan2
    monkeypatch.setattr(plan2, "n_items", lambda ctx, b, *a: {"hostile": 200, "neutral": 100}[b])
    ctx = types.SimpleNamespace(eng=None, args=types.SimpleNamespace(n_kl=64))
    c = dict(plan2.DEFAULT_COST)
    b = plan2.matched_nulls_breakdown(ctx, c)
    r = c["readouts_s_per_item"]
    assert abs(b["calibration_s"] - 10 * 8 * 128 * r / 3) < 1e-9
    assert abs(b["readouts_s"] - 10 * 150 * r) < 1e-9
    assert abs(b["aftercare_s"] - 10 * 3 * 150 * c["aftercare_s_per_context"]) < 1e-9
    assert b["total_s"] < 25 * 60                                               # ~20 min at the fallback unit costs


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
