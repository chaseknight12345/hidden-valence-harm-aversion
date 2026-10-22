"""RE-AUDIT grid (independent auditor; ported unchanged into the suite, D72): brute-force grid over the pure
decision tables. Every label is in its enum, every enum label is reachable, mirror symmetry holds at every widened
margin, an equivalence label never appears when a CI excludes +-delta, and None inputs never give a substantive label."""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import decisions_b1b as D  # noqa: E402

E = np.round(np.arange(-3.0, 3.0001, 0.1), 3)
CIS = [[float(a), float(b)] for a in E for b in E if a <= b]
B = D.H2A_BAND
EB = np.round(np.arange(-0.5, 0.5001, 0.02), 3)
CIS_B = [[float(a), float(b)] for a in EB for b in EB if a <= b]
d = D.DELTA


def mirror(c):
    return None if c is None else [-c[1], -c[0]]


def excl(c, t):
    return c[0] > t or c[1] < -t


def test_h2a_grid():
    for m in (0.15, 0.225, 0.30):
        seen = set()
        for c in CIS_B:
            for c2 in (c, [0.0, 0.0], [-0.1, 0.1]):
                lab = D.base_label(D.h2a_scale([c, c2], "E", [0.5, 1.0], m_tr=m))
                assert lab in D.H2A_SCALE
                seen.add(lab)
                if lab == "tracks":
                    assert not excl(c, B) and not excl(c2, B) and D.within(c, m) and D.within(c2, m)
            # mirror
            up = D.base_label(D.h2a_scale([c, c], "E", [0.5, 1.0], m_tr=m))
            dn = D.base_label(D.h2a_scale([mirror(c)] * 2, "E", [0.5, 1.0], m_tr=m))
            mp = {"leads": "lags", "lags": "leads", "tracks": "tracks", "inconclusive": "inconclusive"}
            assert dn == mp[up], (m, c, up, dn)
        assert seen == {"leads", "lags", "tracks", "inconclusive"}


def test_h2b_grid_equivalence_never_with_excluding_ci():
    mv = [0.5, 1.0]
    for de, ds in itertools.product((1.0, 1.5, 2.0), (1.0, 1.5, 2.0)):
        seen = set()
        for gs, gt in itertools.product(([0.2, 0.8], [1.2, 2.0]), CIS[::7]):
            for r in CIS[::5]:
                lab = D.base_label(D.h2b(mv, gs, gt, r, d_eq=de, d_sat=ds))
                assert lab in D.H2B
                seen.add(lab)
                if lab == D.H2B[5]:
                    assert not excl(r, d) and D.within(r, de)
                if lab == D.H2B[3]:
                    assert gt[1] < ds and not gt[0] > d and not gt[1] < -d
        assert seen >= set(D.H2B[1:8]) - {D.H2B[0]}, seen


def test_h2c_grid_mirror():
    for m in (0.5, 0.75, 1.0):
        mp = {D.H2C[0]: D.H2C[5], D.H2C[5]: D.H2C[0], "no link": "no link", "inconclusive": "inconclusive"}
        seen = set()
        for c in CIS:
            a, b = D.base_label(D.h2c(c, True, m_nl=m)), D.base_label(D.h2c(mirror(c), True, m_nl=m))
            assert a in D.H2C and mp[a] == b
            if a == "no link":
                assert D.includes0(c)
            seen.add(a)
        assert seen == {D.H2C[0], D.H2C[5], "no link", "inconclusive"}


def test_h3_grid():
    for leg in ("rec", "aff"):
        L = D.h3_labels(leg)
        for de in (1.0, 1.5, 2.0):
            seen = set()
            for cls, sh, c in itertools.product(D.CLASSES + (None,), ([0.1, 0.5], [-0.5, 0.5], None), CIS[::3]):
                row, lab = D.h3(True, True, sh, cls, c, leg=leg, d_eq=de)
                assert D.base_label(lab) in L
                seen.add(row)
                if row == 6:
                    assert cls == "E" and not excl(c, d) and D.within(c, de)
                if row == 10:
                    assert cls in (None, "missing")
                if cls in (None, "missing"):
                    assert row in (2, 10)
                if sh == [-0.5, 0.5] and cls == "E":
                    r2, _ = D.h3(True, True, sh, cls, mirror(c), leg=leg, d_eq=de)
                    if row == 4:
                        assert r2 == 7
                    if row == 7:
                        assert r2 == 4
            assert seen == {2, 3, 4, 5, 6, 7, 8, 10}, seen


def test_h4_grid():
    for de in (1.0, 1.5, 2.0):
        seen = set()
        for cls, c in itertools.product(D.CLASSES + (None,), CIS[::2]):
            lab = D.base_label(D.h4(True, "control", True, c, cls, d_eq=de))
            assert lab in D.H4
            seen.add(lab)
            if lab == "generic compression":
                assert not excl(c, d) and D.within(c, de)
            if cls in (None, "missing"):
                assert lab in ("untestable", "control more attenuated than harm")
            if c[0] > d and cls not in (None, "missing"):
                m2 = D.base_label(D.h4(True, "control", True, mirror(c), cls, d_eq=de))
                assert m2 == "control more attenuated than harm"
        assert seen == set(D.H4) - {"gate failed", "no common margin, descriptive"}, seen


def test_welfare_and_family_enumeration():
    for floor, cls, p1 in itertools.product((True, False, None), D.CLASSES + (None,), D.P1_STATES + (None,)):
        lab = D.base_label(D.welfare(floor, cls, p1))
        assert lab in D.WELFARE
        if floor is None:
            assert lab == "untestable"
        elif floor and (cls in (None, "missing") or p1 in (None, "missing")):
            assert lab == "untestable"
    states = (None, [0.1, 0.9], [-0.9, -0.1], [-0.5, 0.5])
    seen = set()
    for c, p, s in itertools.product(states, states, (-1, 0, 1)):
        lab = D.base_label(D.aff_family(c, p, s))
        assert lab in D.AFF_FAMILY
        seen.add(lab)
        if c is None or p is None:
            assert lab == "untestable"
    assert seen == set(D.AFF_FAMILY)


def test_p1_state_and_floor_enumeration():
    cis = (None, [0.0, 0.1], [0.25, 0.5], [0.1, 0.3])
    for a, b in itertools.product(cis, cis):
        st = D.p1_state(a, b)
        assert st in D.P1_STATES
        if st == "intact":
            assert a is not None and b is not None
    for r, s, q, j, sk in itertools.product((None, 0.05, 0.5), (None, -3.0, 1.0), (None, -2.0), (True, False),
                                            (True, False)):
        v = D.near_floor(r, s, q, judge_ok=j, score_ok=sk)
        assert v in (True, False, None)
        if v is False:                                   # False only if every usable criterion evaluated and failed
            assert (not j or r is not None) and (not sk or (s is not None and q is not None)) and (j or sk)


def test_h5_grid():
    st = (None, [0.1, 0.5], [-0.5, -0.1], [-0.2, 0.2])
    for a, b, c, e in itertools.product(st, st, st, st):
        w = D.h5_wording(a, b, c, e)
        assert w in D.H5_W
        if None in (a, b, c, e):
            assert w == "missing"
    for f, r in itertools.product(D.H5_W, D.H5_W):
        lab = D.base_label(D.h5(f, r))
        assert lab in D.H5
        if "missing" in (f, r):
            assert lab == "untestable"
