"""KL searches on toy KL curves: h_klmatch's bisection and the common-strength search (never alpha > 1)."""
import pytest

from runb1.klb1 import bisect_alpha, kl_match_common


def test_bisection_reaches_window_on_a_toy_curve():
    f = lambda a: 0.06 * a ** 2                     # KL grows with alpha; KL(1) = 0.06 (r_h at huihui's strength)
    a, k, trace, ok = bisect_alpha(f, 0.0208, 0.15, 8)
    assert ok and abs(k - 0.0208) <= 0.15 * 0.0208 and 0 < a < 1 and len(trace) <= 8
    assert all(0 < t[0] < 1 for t in trace)


def test_bisection_reports_closest_when_window_unreachable():
    a, k, trace, ok = bisect_alpha(lambda a: 0.001 * a, 0.0208, 0.15, 8)
    assert not ok and len(trace) == 8 and a == max(t[0] for t in trace)


class FakeKLB:
    def __init__(self, fn):
        self.fn, self.cache, self.alpha = fn, {}, None

    def both(self, arm):
        v = self.fn(self.alpha)
        return {"full": v, "grouped": v}


@pytest.mark.parametrize("k1,expect_ok,expect_alpha1", [(0.056, True, True), (0.2, True, False), (0.01, False, True)])
def test_common_strength_search(k1, expect_ok, expect_alpha1):
    klb = FakeKLB(lambda a: k1 * a ** 2)

    def reg(a):
        assert 0 < a <= 1.0                          # never alpha > 1
        klb.alpha = a
    r = kl_match_common(klb, reg, 0.0564, 0.15, "grouped", 6)
    assert r["ok"] == expect_ok
    assert (r["alpha"] == 1.0) == expect_alpha1
    if not expect_ok:
        assert r["reason"] == "below window at alpha 1" and r["n_evals"] == 1
