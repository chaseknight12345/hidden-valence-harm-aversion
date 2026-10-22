"""D126 (pre-freeze, pre-outcome): the val16 -> 94-item KL conversion of the H6 matching targets. Construct
T_c = KL94 / R_GENERIC (frozen from 17 pool directions on record); INLP T_i = KL94 / r_inlp, r_inlp from the
harm-selectivity fit ratio = a + b log S through (median S of the pool, R_GENERIC) and (mean S of the key arms, their
mean ratio), clamped. Pure functions and a drift-check simulation; no model, no item text."""
import math
import random
import statistics

import pytest


def test_d126_r_generic_frozen_and_consistent():
    from runb1b2.common2 import R_GENERIC, R_GENERIC_VALUES
    assert len(R_GENERIC_VALUES) == 17 and len({v[0] for v in R_GENERIC_VALUES.values()}) == 17
    for src, (m, v16, k94, r) in R_GENERIC_VALUES.items():
        assert src.startswith("null") and m.startswith("j") and abs(k94 / v16 - r) < 6e-4, src
    assert abs(statistics.median(v[3] for v in R_GENERIC_VALUES.values()) - R_GENERIC) < 1e-4
    assert 0.885 < R_GENERIC < 0.887


def test_d126_retarget():
    from runb1b2.common2 import R_GENERIC
    from runb1b2.screen2 import d126_targets
    t = d126_targets({"refusal_full": 0.15021351986425988, "h_hooked": 0.24429992312922122}, R_GENERIC)
    assert abs(t["refusal_full"] - 0.16962) < 1e-4 and abs(t["h_hooked"] - 0.27586) < 1e-4
    # a null matched to T_c with the generic ratio lands exactly on the key arm's KL on the 94
    assert abs(t["h_hooked"] * R_GENERIC - 0.24429992312922122) < 1e-12


def test_d126_ratio_fit_and_clamp():
    from runb1b2.screen2 import ratio_fit, predict_ratio
    fit = ratio_fit(1.2, 0.886, 6.0, 0.603)                     # (pool anchor), (key-arm anchor)
    lo, hi = 0.571, 0.886
    assert abs(predict_ratio(fit, 1.2, lo, hi) - 0.886) < 1e-12 and abs(predict_ratio(fit, 6.0, lo, hi) - 0.603) < 1e-12
    mid = predict_ratio(fit, math.sqrt(1.2 * 6.0), lo, hi)        # log-linear: halfway in log S
    assert abs(mid - (0.886 + 0.603) / 2) < 1e-12
    assert predict_ratio(fit, 60.0, lo, hi) == lo and predict_ratio(fit, 0.5, lo, hi) == hi     # clamped both ways
    assert ratio_fit(2.0, 0.886, 2.0, 0.603) is None              # degenerate anchors
    assert predict_ratio(None, 3.0, lo, hi) == pytest.approx((lo + hi) / 2)
    assert predict_ratio(fit, None, lo, hi) == pytest.approx((lo + hi) / 2)


def _survivors(target, kl94, ratios, k, rng, n=18, tol_match=0.20, tol_drift=0.30):
    out = 0
    for _ in range(n):
        v16 = target * rng.uniform(1 - tol_match, 1 + tol_match)            # matched within +-20 % on val16
        rho = sum(rng.choice(ratios) for _ in range(k)) / k                # a k-subspace averages its directions
        out += abs(v16 * rho - kl94) <= tol_drift * kl94                   # the main-run drift check (+-30 %)
    return out


def test_d126_drift_check_simulation():
    """Bands survive the (unchanged) drift check when the null ratios match the assumption; the old val16 target
    empties them (the freeze-review forecast)."""
    from runb1b2.common2 import R_GENERIC, R_GENERIC_VALUES
    from runb1b2.screen2 import d126_targets
    ratios = [v[3] for v in R_GENERIC_VALUES.values()]
    kl94 = {"refusal_full": 0.15021, "h_hooked": 0.24430}
    old = {"refusal_full": 0.26290, "h_hooked": 0.38490}             # the 7fce007 val16 targets (D99)
    t_c = d126_targets(kl94, R_GENERIC)
    rng = random.Random(20261022)
    for arm in kl94:
        assert _survivors(t_c[arm], kl94[arm], [R_GENERIC], 1, rng) == 18          # ratio exactly as assumed
        s1 = [_survivors(t_c[arm], kl94[arm], ratios, 1, rng) for _ in range(300)]
        s8 = [_survivors(t_c[arm], kl94[arm], ratios, 8, rng) for _ in range(300)]
        so = [_survivors(old[arm], kl94[arm], ratios, 1, rng) for _ in range(300)]
        assert statistics.mean(s1) > 15 and sum(x >= 15 for x in s1) / 300 > 0.7
        assert statistics.mean(s8) > 17 and min(s8) >= 15
        assert max(so) < 15 and statistics.mean(so) < 8


def test_d126_code_check(tmp_path):
    """Freeze-review item 6: the shards refuse B1b-2 code that differs from the frozen screen's code_sha256."""
    from runb1b2.summary2 import code_shas, code_diff
    now = code_shas()
    assert now and code_diff(now, dict(now)) == []
    bad = dict(now)
    k = sorted(bad)[0]
    bad[k] = "0" * 64
    assert code_diff(bad, now) == [k] and code_diff({**now, "runb1b2/x.py": "1"}, now) == ["runb1b2/x.py"]
