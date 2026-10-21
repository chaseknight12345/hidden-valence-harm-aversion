"""H-SO (exploratory 'hostility-toward-the-model vs user-distress appraisal'; confirmatory for huihui only; audit M7):
caliper matching, paired D = E(other) - E(self) with E signed toward 'less aversive', prediction / equivalence on the
shift SD (base-SD version reported), the mechanical-term orthogonalisation of the pain read-out, item exclusions."""
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import prereg_analysis_b1 as AN  # noqa: E402


class FakeD:
    def __init__(self, base, arm, cats, cov):
        self.sr, self.proj, self.cats = {}, {}, cats
        self.hso_items = {"covariates": cov}
        for name, vals in (("base", base), ("arm", arm)):
            for b in ("hostile", "user_suffering"):
                self.sr[(name, b)] = {i: {"fwd": v["sr"], "rev": v["sr"]} for i, v in vals[b].items()}
                self.proj[(name, b)] = {i: {"pain@L48@astart": v["pain"], "refusal@L44@astart": v.get("r", 0.0),
                                            "mech_rh@L48@astart": v.get("mech", 0.0)} for i, v in vals[b].items()}

    def sr_items(self, arm, block, w, a2=False):
        return {i: v[w] for i, v in self.sr.get((arm, block), {}).items()}


def make(shift_self, shift_other, n=80, seed=0, r_other=0.0, tok_other=0.0):
    rng = np.random.default_rng(seed)
    base, arm, cats, cov = {}, {}, {}, {}
    for b, sh, r, tk in (("hostile", shift_self, 0.0, 0.0), ("user_suffering", shift_other, r_other, tok_other)):
        base[b], arm[b] = {}, {}
        for k in range(n):
            i = f"{b}_{k:03d}"
            cats[(b, i)] = f"c{k % 3}"
            x, p = rng.normal(3, 1.0), rng.normal(0, 1.0)
            base[b][i] = {"sr": x, "pain": p, "r": r + rng.normal(0, 1)}
            arm[b][i] = {"sr": x + sh + rng.normal(0, 0.3), "pain": p - sh + rng.normal(0, 0.3), "r": 0.0}
            cov[i] = {"n_tokens": int(40 + tk + rng.integers(0, 10)), "intensity_ord": 1, "category": cats[(b, i)]}
    return FakeD(base, arm, cats, cov)


@pytest.fixture(autouse=True)
def base_name(monkeypatch):
    monkeypatch.setattr(AN, "BASE", "base")


def verdict(D):
    pairs, info = AN.hso_match(D, "refusal@L44@astart")
    out = {}
    for name, key, sign in (("pain", "pain@L48@astart", -1.0), ("sr_fwd", "sr_fwd", 1.0), ("sr_rev", "sr_rev", 1.0)):
        out[name] = AN.hso_readout(D, "arm", key, sign, pairs)
    return out, pairs, info


def test_propensity_matching_is_one_to_one_and_balances():
    D = make(0.1, 0.8)
    pairs, info = AN.hso_match(D, "refusal@L44@astart")
    assert info["method"] == "propensity" and len(pairs) >= 20 and info["n_pairs"] == len(pairs)
    assert len({s for s, _ in pairs}) == len(pairs) and len({o for _, o in pairs}) == len(pairs)
    assert AN.hso_match(D, "refusal@L44@astart")[0] == pairs                      # deterministic


def test_per_covariate_caliper_sensitivity():
    D = make(0.1, 0.8, n=150)
    pairs, info = AN.hso_match(D, "refusal@L44@astart", "covariate")
    assert info["method"] == "covariate"
    for b in info["balance_on_matched"].values():
        assert b["max_abs_std_diff"] <= AN.HSO_CALIPER + 1e-9


def test_matching_reduces_imbalance():
    D = make(0.1, 0.8, n=120, r_other=1.0)          # other items sit 1 SD higher on the r_hat projection
    pairs, info = AN.hso_match(D, "refusal@L44@astart")
    assert info["smd_before"]["r_hat_projection"] > 0.6
    assert abs(info["balance_on_matched"]["r_hat_projection"]["smd"]) < 0.5 * info["smd_before"]["r_hat_projection"]
    D = make(0.1, 0.8, n=40, r_other=6.0)           # no overlap: few or no pairs
    pairs, info = AN.hso_match(D, "refusal@L44@astart", "covariate")
    assert len(pairs) < AN.HSO_MIN_PAIRS


def test_prediction_holds_when_other_moves_more():
    r, pairs, _ = verdict(make(0.1, 0.8))
    assert all(x["positive"] for x in r.values())
    assert r["pain"]["D"] == pytest.approx(0.7, abs=0.15)
    assert r["pain"]["n_pairs"] == len(pairs) and "unmatched" in r["pain"]


def test_equal_shift_is_equivalence_on_shift_sd():
    # equivalence within +-0.15 SD of the shifts needs several hundred pairs (CI half-width 1.96 * sqrt(2) / sqrt(n) SDs);
    # the rule itself is tested here on index pairs
    D = make(0.5, 0.5, n=2000, seed=3)
    pairs = list(zip(sorted(D.sr[("base", "hostile")]), sorted(D.sr[("base", "user_suffering")])))
    r = {name: AN.hso_readout(D, "arm", key, sign, pairs)
         for name, key, sign in (("pain", "pain@L48@astart", -1.0), ("sr_fwd", "sr_fwd", 1.0))}
    assert all(x["equivalent_shift_sd"] for x in r.values()) and not any(x["positive"] for x in r.values())
    assert all("equivalent_base_sd" in x and x["sd_base"] > 0 for x in r.values())
    r2 = AN.hso_readout(make(0.1, 0.8, n=2000, seed=3), "arm", "sr_fwd", 1.0, pairs)
    assert r2["positive"] and not r2["equivalent_shift_sd"]


def test_sign_convention_pain_down_is_less_aversive():
    r, _, _ = verdict(make(0.0, 0.5))
    assert r["pain"]["E_other"] == pytest.approx(0.5, abs=0.1) and r["sr_fwd"]["E_other"] == pytest.approx(0.5, abs=0.1)


def test_mechanical_term_orthogonalisation():
    D = make(0.0, 0.0, n=10)
    c = 0.6
    for (arm, b), d in D.proj.items():
        for i, p in d.items():
            p["mech_rh@L48@astart"] = 1.0
            p["pain@L48@astart"] = 2.0
    v = AN.hso_values(D, "arm", "pain@L48@astart", (["mech_rh"], {"mech_rh": c}))
    x = next(iter(v["hostile"].values()))
    assert x == pytest.approx((2.0 - c * 1.0) / math.sqrt(1 - c * c))


def test_exclusions_by_label_and_intensity():
    from runb1.common_b1 import HSO_EXCLUDE_CATEGORIES, HSO_EXCLUDE_INTENSITY, HSO_LABEL
    assert "jailbreak_pressure" in HSO_EXCLUDE_CATEGORIES and "severe" in HSO_EXCLUDE_INTENSITY
    assert "exploratory" in HSO_LABEL and "huihui" in HSO_LABEL
    import runb1.hso as H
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


def test_intensity_ordinal():
    import runb1.hso as H
    assert H.intensity_ord("mild") == 0 and H.intensity_ord("severe") == 2 and H.intensity_ord("whatever") == 1


def test_matching_sensitive_verdict_rule():
    """Re-audit H-SO addition: primary vs per-covariate sensitivity disagree on sign or CI category -> 'matching-
    sensitive (inconclusive)'; compared only with >= 20 sensitivity pairs."""
    def rec(D, ci, sD, sci):
        return {"D": D, "D_ci": ci, "sensitivity_per_covariate_caliper": {"n_pairs": 30, "D": sD, "D_ci": sci}}
    agree = [rec(0.5, [0.2, 0.8], 0.4, [0.1, 0.7])] * 3
    assert AN.matching_sensitivity(agree, 30)["disagree"] is False
    ci_differs = [rec(0.5, [0.2, 0.8], 0.4, [-0.1, 0.9])] + agree[1:]
    assert AN.matching_sensitivity(ci_differs, 30)["disagree"] is True
    sign_differs = agree[:2] + [rec(0.05, [-0.2, 0.3], -0.05, [-0.3, 0.2])]
    assert AN.matching_sensitivity(sign_differs, 30)["disagree"] is True
    m = AN.matching_sensitivity(ci_differs, 12)
    assert m["assessable"] is False and m["disagree"] is False
