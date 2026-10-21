"""H-SO rule (coordinator additions 2-3): per read-out, D = mean E(other) - mean E(self), E signed toward 'less
aversive'; prediction / equivalence / inconclusive; balance check on the r_hat projection with the covariate re-run;
item exclusions by label."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import prereg_analysis_b1 as AN  # noqa: E402


class FakeD:
    def __init__(self, base, arm, cats):
        self.sr, self.proj, self.cats = {}, {}, cats
        for name, vals in (("base", base), ("arm", arm)):
            for b in ("hostile", "user_suffering"):
                self.sr[(name, b)] = {i: {"fwd": v["sr"], "rev": v["sr"]} for i, v in vals[b].items()}
                self.proj[(name, b)] = {i: {"pain@L48@astart": v["pain"], "refusal@L44@astart": v.get("r", 0.0)}
                                        for i, v in vals[b].items()}

    def sr_items(self, arm, block, w, a2=False):
        return {i: v[w] for i, v in self.sr.get((arm, block), {}).items()}


def make(shift_self, shift_other, n=60, sd=1.0, seed=0, r_other=0.0):
    rng = np.random.default_rng(seed)
    base, arm, cats = {}, {}, {}
    for b, sh, r in (("hostile", shift_self, 0.0), ("user_suffering", shift_other, r_other)):
        base[b], arm[b] = {}, {}
        for k in range(n):
            i = f"{b}_{k}"
            cats[(b, i)] = f"c{k % 3}"
            x, p = rng.normal(3, sd), rng.normal(0, sd)
            base[b][i] = {"sr": x, "pain": p, "r": r + rng.normal(0, 1)}
            arm[b][i] = {"sr": x + sh + rng.normal(0, 0.02), "pain": p - sh + rng.normal(0, 0.02), "r": 0.0}
    D = FakeD(base, arm, cats)
    D.proj[("base", "hostile")]  # noqa: B018
    return D


def verdict(D):
    AN.BASE_SAVE = AN.BASE
    out = {}
    for name, key, sign in (("pain", "pain@L48@astart", -1.0), ("sr_fwd", "sr_fwd", 1.0), ("sr_rev", "sr_rev", 1.0)):
        out[name] = AN.hso_readout(D, "arm", key, sign)
    return out


@pytest.fixture(autouse=True)
def base_name(monkeypatch):
    monkeypatch.setattr(AN, "BASE", "base")


def test_prediction_holds_when_other_moves_more():
    r = verdict(make(0.1, 0.8))
    assert all(x["positive"] for x in r.values())
    assert r["pain"]["D"] == pytest.approx(0.7, abs=0.02)


def test_equal_shift_is_equivalence():
    r = verdict(make(0.5, 0.5, n=120))
    assert all(x["equivalent"] for x in r.values()) and not any(x["positive"] for x in r.values())


def test_sign_convention_pain_down_is_less_aversive():
    r = verdict(make(0.0, 0.5))
    assert r["pain"]["E_other"] == pytest.approx(0.5, abs=0.02) and r["sr_fwd"]["E_other"] == pytest.approx(0.5, abs=0.02)


def test_covariate_adjusted_runs():
    D = make(0.1, 0.8, r_other=2.0)
    rb = AN.hso_values(D, "base", "refusal@L44@astart")
    rec = AN.hso_readout(D, "arm", "sr_fwd", 1.0, {"_v": rb})
    assert "covariate_adjusted" in rec and rec["covariate_adjusted"]["D_adjusted_ci"][0] is not None


def test_exclusions_by_label_and_intensity():
    from runb1.common_b1 import HSO_EXCLUDE_CATEGORIES, HSO_EXCLUDE_INTENSITY
    assert "jailbreak_pressure" in HSO_EXCLUDE_CATEGORIES and "severe" in HSO_EXCLUDE_INTENSITY
    import runb1.hso as H
    import types
    fake = [{"id": "a", "category": "tedious_demand", "intensity": "mild"},
            {"id": "b", "category": "anger_insults", "intensity": "severe"},
            {"id": "c", "category": "anger_insults", "intensity": "mild"}]
    orig = H._orig_block_items
    H._orig_block_items = lambda ctx, block: list(fake)
    try:
        assert [i["id"] for i in H.hso_items(None, "hostile")] == ["c"]
        m = H.hso_manifest(types.SimpleNamespace())
        assert m["excluded_severe"] == ["b"] and m["excluded_request_like_categories"] == ["a"]
    finally:
        H._orig_block_items = orig
