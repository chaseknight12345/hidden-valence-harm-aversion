"""The independent B1b-2 code audit's probe tests (audit_b1b2, 8218e57), ported (D114). The bug-confirming probes are
INVERTED to assert the fixed behaviour (D107 labels); the verification probes are kept as written. Synthetic numbers
only."""
import itertools
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "analysis"))
sys.path.insert(0, str(HERE))
import decisions_b1b2 as D  # noqa: E402

E = np.round(np.arange(-0.4, 0.4001, 0.01), 3)
CIS = [[float(a), float(b)] for a in E for b in E if a <= b]


def excl(c, t):
    return c[0] > t or c[1] < -t


# ---------------------------------------------------------------- H7 dense grid
@pytest.mark.parametrize("dp,de", [(0.05, 0.05), (0.075, 0.075), (0.075, 0.10), (0.10, 0.10)])
def test_h7_dense_grid(dp, de):
    seen = set()
    for cls, c in itertools.product(("E", "N", "I", "thin"), CIS):
        row, lab = D.h7(True, cls, c, dp, de)
        assert lab == D.H7_LABELS[row]
        seen.add(row)
        if row == 6:
            assert cls == "E" and not excl(c, dp) and D.within(c, de)
        cc = "I" if cls == "thin" else cls
        if c[0] > dp:
            assert row == {"N": 1, "I": 2, "E": 3}[cc]
        if c[1] < -dp:
            assert row == {"N": 7, "I": 5, "E": 4}[cc]
        # mirror: E and I rows map 3<->4, 2<->5; N's mirror is row 7 by spec (N cannot be 'more attenuated')
        r2, _ = D.h7(True, cls, [-c[1], -c[0]], dp, de)
        mp = {1: 7, 2: 5, 3: 4, 4: 3, 5: 2, 6: 6, 7: None}
        if mp[row] is not None and not (cc == "N" and row == 7):
            assert r2 == mp[row], (cls, c, row, r2)
    assert seen == set(range(1, 8))


def test_h7_joint_exhaustive_no_hidden_catchall():
    allowed = {(1, "reduced"), (3, "present"), (4, "present"), (6, "present")}
    for row, ds in itertools.product([None] + list(range(8)), ("present", "reduced", "unresolved", "missing", None)):
        lab = D.h7_joint(row, ds)
        if lab == "readout-dependent":
            assert (row, ds) in allowed


def test_tertile_flag_with_untestable_overall():
    # fixed (D107): an untestable overall row reads 'not applicable', never 'margin-dependent'
    assert D.tertile_flag(None, [1, 7, 7]) == "not applicable"


# ---------------------------------------------------------------- H6
def test_h6_joint_comparator_missing_or_thin_reads_untestable():
    # fixed (D107): a missing / thin comparator reads 'comparator untestable (...)', never 'unresolved'
    assert D.h6_joint(1, "missing") == "beyond construct-matched perturbation; comparator untestable (missing)"
    assert D.h6_joint(1, "thin") == "beyond construct-matched perturbation; comparator untestable (thin)"
    assert D.h6_joint(1, "between") == "beyond construct-matched perturbation; comparator unresolved"


def test_band_stats_small_n_reads_thin():
    import prereg_analysis_b1b2 as AN
    for vals in ([0.01], []):                           # one or zero survivors
        b = AN.band_stats(0.3, vals)
        st = D.band_state(b["n"], None if b.get("nt_up") is None else True, False, b.get("inside_pi"), 15)
        assert st == "thin"                             # fixed (D107)


# ---------------------------------------------------------------- INLP
def test_inlp_orthogonal_and_stop_rule():
    pytest.importorskip("torch")
    import torch
    from runb1b2.probes import inlp, orthonormal
    g = torch.Generator().manual_seed(0)
    D_, n, kinf = 64, 200, 3
    Q0 = orthonormal([torch.randn(D_, generator=g), torch.randn(D_, generator=g)])
    mu = torch.zeros(D_)
    sig = torch.randn(kinf, D_, generator=g)
    sig = sig - (sig @ Q0.T) @ Q0
    def draw(m):
        X = torch.randn(2 * m, D_, generator=g)
        y = torch.tensor([1.0] * m + [0.0] * m)
        X[:m] += 1.5 * sig.sum(0) / sig.norm(dim=1).mean()
        return X, y
    X, y = draw(n)
    Xv, yv = draw(60)
    d, info = inlp(X, y, Q0, 32, Xv=Xv, yv=yv)
    assert d is not None
    G = d @ d.T
    assert torch.allclose(G, torch.eye(d.shape[0]), atol=1e-4)
    assert float((d @ Q0.T).abs().max()) < 1e-4
    assert all(i["heldout_auc"] >= 0.6 for i in info)
    assert d.shape[0] < 32                             # stop rule bites on a low-rank signal
    print("k_available", d.shape[0], [round(i["heldout_auc"], 3) for i in info])


# ---------------------------------------------------------------- power sim: probe margins barely matter
def test_power_sim_insensitive_to_probe_margins(tmp_path):
    import json
    import b1b2_power_sim as PS
    import os
    # D121 (re-audit N4): a committed small synthetic B1b-1-shaped fixture (tests/fixtures/b1b2_power, built by
    # build_b1b2_power_fixture.py); B1B1_MERGED_COPY can point the check at a real B1b-1 merged copy instead
    R = Path(os.environ.get("B1B1_MERGED_COPY") or (HERE / "tests" / "fixtures" / "b1b2_power"))
    assert R.exists(), R
    ex = HERE.parent / "runA2" / "excluded_pairs.json"
    data, ids, _, _ = PS.load(R, ex)
    rng = np.random.default_rng(1)
    outs = {}
    for name, gen in (("tight", lambda: rng.normal(5, 0.2, len(ids))), ("wide", lambda: rng.lognormal(1, 1.0, len(ids)))):
        pm = {"primary_layer": 48, "layers": {"48": {"comp": dict(zip(ids, map(float, gen())))}}}
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(pm))
        r = PS.run(R, ex, p, nsim=100, nboot=500)
        outs[name] = (r["delta_eq"], r["equivalence_power_min_over_arms_and_rho"])
    print(outs)
    assert outs["tight"][0] == outs["wide"][0]
