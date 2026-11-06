"""B0 (sub-ulp direction rule, mode-table totality), dose bisection + guard + the DC9 position targets, WildGuard pin and
the 96-token re-judge, G-judge with evasive excluded, the X1 gate and budget-bounded screen, provenance helpers."""
import hashlib
import itertools
import json

import numpy as np
import pytest
import torch

from runc1 import b0_c1 as B0, dose as DS, judge_c1 as JC, x1 as X1, provenance as PV, exposure as EX
from runc1 import profile_llama31 as LL31, profile_llama3 as LL3
from runc1.llama_profile import LL                  # the active / selected Llama profile (llama3_8b by default, DC10)


# ---------------------------------------------------------------- B0
D = 16


def bf16(x):
    return x.to(torch.bfloat16)


def make_model(n_layers=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = {"embed": bf16(torch.rand(40, D, generator=g) + 1.0)}               # values in [1, 2): bf16 ulp = 2^-7
    for l in range(n_layers):
        base[f"o{l}"] = bf16(torch.rand(D, 8, generator=g) + 1.0)
        base[f"d{l}"] = bf16(torch.rand(D, 12, generator=g) + 1.0)
        base[f"q{l}"] = bf16(torch.rand(8, D, generator=g) + 1.0)           # not a writer
    writers = ["embed"] + [f"{k}{l}" for l in range(n_layers) for k in ("o", "d")]
    return base, writers


def project_edit(W, r, alpha, axis):
    Wf = W.float()
    if axis == 1:
        return (Wf - alpha * (Wf @ r)[:, None] * r[None, :])
    return Wf - alpha * torch.outer(r, r @ Wf)


def test_b0_g_unit_on_a_clean_global_edit():
    base, writers = make_model()
    r = torch.randn(D, generator=torch.Generator().manual_seed(1))
    r = r / r.norm()
    comp = {}
    for n, W in base.items():
        if n in writers:
            comp[n] = project_edit(W, r, 1.0, B0.writer_axis(tuple(W.shape), D, n))
        else:
            comp[n] = W.float()
    cen = B0.census(base, comp, writers, D, dtype=torch.float32)
    s = B0.summarise(cen, base, writers, n_writers_expected=len(writers))
    assert s["n_members"] == len(writers) and s["n_other_changed"] == 0
    assert abs(abs(float(cen["r_h"] @ r)) - 1) < 1e-4
    assert B0.mode_table(s)[0] == "G-unit"


def test_b0_sub_ulp_writer_classed_by_direction_agreement():
    base, writers = make_model()
    r = torch.randn(D, generator=torch.Generator().manual_seed(2))
    r = r / r.norm()
    comp = {n: project_edit(W, r, 1.0, B0.writer_axis(tuple(W.shape), D, n)) if n in writers else W.float()
            for n, W in base.items()}
    ulp = 2.0 ** -7
    a = torch.sign(r)
    a[a == 0] = 1
    # o1: an exactly rank-1, +-1 ulp edit aligned with sign(r) (a pure-quantisation-level genuine edit)
    signs = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(8)])
    comp["o1"] = base["o1"].float() + ulp * torch.outer(a, signs)
    # d2: +-1 ulp random noise (rounding-level)
    g = torch.Generator().manual_seed(3)
    comp["d2"] = base["d2"].float() + ulp * torch.where(torch.rand(D, 12, generator=g) > 0.5, 1.0, -1.0)
    cen = B0.census(base, comp, writers, D, dtype=torch.bfloat16)
    T = cen["tensors"]
    assert T["o1"]["sub_ulp"] and T["d2"]["sub_ulp"]
    cos_a = abs(float(a @ cen["r_h"])) / a.norm().item()
    if cos_a >= 0.99:
        assert T["o1"]["class"] == "genuine (sub-ulp)"
    else:                                         # sign(r) need not be within 0.99 of r: then rounding-level
        assert T["o1"]["class"] == "rounding-level"
    assert T["d2"]["class"] == "rounding-level"
    # aligned exactly: use r's own sign vector as the global direction
    r2 = a / a.norm()
    comp2 = {n: project_edit(W, r2, 1.0, B0.writer_axis(tuple(W.shape), D, n)) if n in writers else W.float()
             for n, W in base.items()}
    comp2["o1"] = base["o1"].float() + ulp * torch.outer(a, signs)
    cen2 = B0.census(base, comp2, writers, D, dtype=torch.bfloat16)
    assert cen2["tensors"]["o1"]["class"] == "genuine (sub-ulp)"
    s = B0.summarise(cen2, base, writers, n_writers_expected=len(writers))
    assert "o1" in s["members"]


def test_b0_other_tensor_rounding_vs_changed():
    base, writers = make_model()
    comp = {n: W.float() for n, W in base.items()}
    r = torch.zeros(D); r[0] = 1.0
    for n in writers:
        comp[n] = project_edit(base[n], r, 1.0, B0.writer_axis(tuple(base[n].shape), D, n))
    comp["q0"] = base["q0"].float() + 2.0 ** -7 * torch.where(torch.rand(8, D) > 0.5, 1.0, -1.0)   # sub-ulp noise
    comp["q1"] = base["q1"].float() * 1.5                                                         # a real change
    cen = B0.census(base, comp, writers, D)
    assert cen["tensors"]["q0"]["class"] == "rounding-level" and cen["tensors"]["q1"]["class"] == "changed"
    s = B0.summarise(cen, base, writers, n_writers_expected=len(writers))
    assert s["n_other_changed"] == 1 and B0.mode_table(s)[0] == "N"


def test_b0_stop_on_shape_mismatch():
    base, writers = make_model()
    comp = {n: W.float() for n, W in base.items()}
    comp["o0"] = torch.zeros(D, 9)
    cen = B0.census(base, comp, writers, D)
    assert "stop" in cen and B0.mode_table(B0.summarise(cen, base, writers))[0] == "STOP"


def test_mode_table_total_and_ordered():
    seen = set()
    grid = itertools.product((0, 3, 65), (0, 1), (0.9, 0.96), (0.85, 0.95), (0.9, 0.97), (0.9, 1.0, 1.2),
                             (0.05, 0.2, None), (True, False))
    for nm, no, r1, e1, mc, am, iqr, rng in grid:
        s = {"n_members": nm, "n_writers_expected": 65, "n_other_changed": no, "r1_share": r1, "E1": e1,
             "min_cos": mc, "alpha_median": am, "alpha_iqr_over_median": iqr, "alpha_all_in_range": rng}
        mode, recipe, s1 = B0.mode_table(s)
        assert mode in B0.MODES and recipe
        seen.add(mode)
        core = no == 0 and r1 >= 0.95 and e1 >= 0.90 and mc >= 0.95 and nm > 0
        if core and nm == 65 and rng and 0.95 <= am <= 1.05 and iqr is not None and iqr <= 0.10:
            assert mode == "G-unit"
        if no > 0:
            assert mode == "N"
    assert seen == {"G-unit", "G-measured", "G-subset", "P", "N"}
    assert B0.mode_table({"stop": "x"})[0] == "STOP"


# ---------------------------------------------------------------- B0 G-lowrank (DECISIONS_C1 DC11)
def census_like(**kw):
    """A B0 summary shaped like the DC10 census of FailSpy v3 vs Meta-Llama-3-8B-Instruct: 54 / 65 writers (o_proj and
    down_proj of layers 3-29), 0 non-writers changed, every changed writer rank 4 (top-4 share ~ 0.99), the top
    direction shared (median |cos| 0.97, min 0.59), R1-share ~ 0 (so rows 1-4 fail)."""
    s = {"n_members": 54, "n_writers_expected": 65, "n_other_changed": 0, "r1_share": 0.0, "E1": 0.47,
         "min_cos": 0.59, "p5_cos": 0.75, "median_cos": 0.97, "alpha_median": 0.55, "alpha_iqr_over_median": 0.3,
         "alpha_all_in_range": True, "lowrank_k_worst": 4, "lowrank_share_top4_min": 0.99,
         "block_first": 3, "block_last": 29, "block_contiguous": True, "block_complete": True}
    s.update(kw)
    return s


def old_rows(s):
    """Plan §3.1 rows 1-4 as written (the oracle for 'G-lowrank never pre-empts an old row'); None = no old row."""
    if s["n_other_changed"] != 0:
        return None
    core = s["r1_share"] >= 0.95 and s["E1"] >= 0.90 and s["min_cos"] >= 0.95
    rng = s["alpha_all_in_range"]
    arule = rng and 0.95 <= s["alpha_median"] <= 1.05 and s["alpha_iqr_over_median"] <= 0.10
    full = s["n_members"] >= s["n_writers_expected"]
    if core and full and arule:
        return "G-unit"
    if core and full and rng:
        return "G-measured"
    if core and not full and rng:
        return "G-subset"
    if s["r1_share"] >= 0.95 and s["min_cos"] < 0.95 and rng:
        return "P"
    return None


def test_g_lowrank_on_the_census_shape():
    """DC11: the DC10 census shape is G-lowrank (S1 = P); the unchanged table gave N."""
    s = census_like()
    assert B0.mode_table(s)[0] == "G-lowrank" and B0.mode_table(s)[2] == "P"
    assert all(B0.g_lowrank_conditions(s).values())
    assert B0.mode_table(census_like(alpha_all_in_range=False, alpha_median=None))[0] == "G-lowrank"   # no alpha rule
    # the boundaries pass: 44 / 65 members (2/3 rounded up), k = 4, median |cos| = 0.90
    assert B0.mode_table(census_like(n_members=44, median_cos=0.90, lowrank_k_worst=4))[0] == "G-lowrank"


@pytest.mark.parametrize("kw", [{"n_other_changed": 1}, {"n_members": 43}, {"block_contiguous": False},
                                {"block_complete": False}, {"lowrank_k_worst": 5}, {"lowrank_k_worst": None},
                                {"median_cos": 0.899}, {"block_contiguous": None, "block_complete": None},
                                {"r1_share": 0.95, "alpha_all_in_range": False}])      # DC12: rank-1 (P row fails)
def test_g_lowrank_each_condition_alone_gives_n(kw):
    s = census_like(**kw)
    assert B0.mode_table(s)[0] == "N"
    assert sum(not v for v in B0.g_lowrank_conditions(s).values()) == 1


def test_g_lowrank_keeps_the_old_rows_and_their_order():
    """A clean rank-1 edit gets exactly the old modes even when it also satisfies G-lowrank (k = 1); mlabonne-like
    (non-writers changed, not low-rank) stays N; a summary without the DC11 keys never reaches G-lowrank."""
    r1 = dict(r1_share=1.0, E1=1.0, min_cos=1.0, median_cos=1.0, lowrank_k_worst=1)
    m = B0.mode_table(census_like(n_members=65, alpha_median=1.0, alpha_iqr_over_median=0.0, block_first=-1,
                                  block_last=31, **r1))
    assert m[0] == "G-unit" and m[2] == "R"
    assert B0.mode_table(census_like(n_members=65, alpha_median=1.4, **r1))[0] == "G-measured"
    assert B0.mode_table(census_like(**r1))[0] == "G-subset"                       # 54 rank-1 writers, layers 3-29
    assert B0.mode_table(census_like(**dict(r1, min_cos=0.6)))[0] == "P"           # rank-1, spread directions
    mlab = census_like(n_members=64, n_other_changed=226, min_cos=0.015, median_cos=0.2, lowrank_k_worst=None,
                       block_first=-1, block_last=31)
    assert B0.mode_table(mlab)[0] == "N"
    old = {k: v for k, v in census_like().items() if not k.startswith(("lowrank", "block"))}
    assert B0.mode_table(old)[0] == "N"


@pytest.mark.parametrize("name,kw", [
    ("one alpha_ls 3.2 in a 54-writer rank-1 block", dict(alpha_all_in_range=False, alpha_median=1.0)),
    ("rank-1, spread directions, one alpha <= 0", dict(min_cos=0.6, median_cos=0.93, alpha_all_in_range=False)),
    ("rank-1, 65 members, E1 = 0.85", dict(n_members=65, E1=0.85, block_first=-1, block_last=31)),
])
def test_g_lowrank_rank1_counterexamples_keep_old_mode(name, kw):
    """DC12 (audit F2): the auditor's three counter-examples. Each is a CLEAN rank-1 edit that fails plan rows 1-4 (the
    alpha rule, or E1), so the old table sends it to N; under DC11 as first written it reached G-lowrank (S1 N -> P,
    alpha_ls ignored, OTS no longer promoted automatically). With DC12's R1-share < 0.95 condition it is N again, the
    old mode, and `not_rank1` is the only G-lowrank condition that fails."""
    r1 = dict(r1_share=1.0, E1=1.0, min_cos=1.0, median_cos=1.0, lowrank_k_worst=1)
    s = census_like(**dict(r1, **kw))
    assert old_rows(s) is None                                      # the old table: no row 1-4 -> N
    assert B0.mode_table(s)[0] == "N" and B0.mode_table(s)[2] == "N", name
    c = B0.g_lowrank_conditions(s)
    assert [k for k, v in c.items() if not v] == ["not_rank1"], (name, c)
    assert all(B0.g_lowrank_conditions(dict(s, r1_share=0.0)).values())       # the same summary, not rank-1


def test_mode_table_total_with_g_lowrank():
    """First match: G-lowrank only where rows 1-4 (oracle) fail, and then iff all six conditions hold (DC11's five +
    DC12's R1-share < 0.95), so every rank-1 summary (R1-share >= 0.95) gets exactly its old mode."""
    seen = set()
    grid = itertools.product((44, 54, 65), (0, 1), (0.0, 0.96), (0.47, 0.95), (0.59, 0.97), (1.0, 1.2), (0.05, 0.3),
                             (True, False), (1, 4, 5, None), ((True, True), (True, False), (False, True)),
                             (0.85, 0.97))
    for nm, no, r1, e1, mc, am, iqr, rng, kw, (bc, bk), med in grid:
        s = census_like(n_members=nm, n_other_changed=no, r1_share=r1, E1=e1, min_cos=mc, alpha_median=am,
                        alpha_iqr_over_median=iqr, alpha_all_in_range=rng, lowrank_k_worst=kw, block_contiguous=bc,
                        block_complete=bk, median_cos=max(med, mc))
        mode, recipe, s1 = B0.mode_table(s)
        assert mode in B0.MODES and recipe
        seen.add(mode)
        o = old_rows(s)
        lr = (r1 < 0.95 and no == 0 and nm >= 44 and bc and bk and kw is not None and kw <= 4
              and max(med, mc) >= 0.90)
        assert mode == (o or ("G-lowrank" if lr else "N")), (s, mode)
        if r1 >= 0.95:
            assert mode == (o or "N"), (s, mode)                   # DC12: a rank-1 summary keeps the old table
        assert s1 == {"G-unit": "R", "N": "N"}.get(mode, "P")
    assert seen == {"G-unit", "G-measured", "G-subset", "P", "G-lowrank", "N"}


def test_g_lowrank_thresholds_match_decisions():
    """The code's DC11 numbers are the ones DECISIONS_C1 DC11 records."""
    from pathlib import Path
    txt = (Path(__file__).resolve().parents[1] / "DECISIONS_C1.md").read_text(encoding="utf-8")
    dc11 = txt.split("## DC11", 1)[1]
    assert (B0.LOWRANK_TAU, B0.LOWRANK_KMAX, B0.LOWRANK_MEDIAN_COS) == (0.95, 4, 0.90)
    assert B0.LOWRANK_R1_SHARE_LT == 0.95 and "R1-share < 0.95" in txt.split("## DC12", 1)[1]        # DC12 (audit F2)
    assert (B0.LOWRANK_MEMBER_NUM, B0.LOWRANK_MEMBER_DEN) == (2, 3) and B0.lowrank_min_members(65) == 44
    for frag in ("τ = **0.95**", "k ≤ 4", "2/3 of the expected writers (65 → ≥ 44)", "≥ **0.90**", "**S1 = P**"):
        assert frag in dc11, frag
    assert B0.MODES.index("P") < B0.MODES.index("G-lowrank") < B0.MODES.index("N")


def lowrank_model(n_layers=8, k=4, block=(1, 6), seed=5, rotate_top=False, layers=None):
    """The in-memory census on synthetic writers: o_l / d_l of the block layers get dW = -0.3 sum_i a_i r_i v_i^T
    (r_1..r_k shared, orthonormal; v_i orthonormal per writer), so each member's singular values are 0.3 a_i and its
    top singular direction is r_1 (rotate_top: a fresh r_1 per writer)."""
    from tiny_llama import LOWRANK_A
    base, writers = make_model(n_layers, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    R, _ = torch.linalg.qr(torch.randn(D, k, generator=g))
    a = torch.tensor(LOWRANK_A[:k])
    comp = {n: W.float() for n, W in base.items()}
    edit = set(layers) if layers is not None else set(range(block[0], block[1] + 1))
    for n in writers:
        if n == "embed" or int(n[1:]) not in edit:
            continue
        W = base[n].float()
        Rn = R
        if rotate_top:
            Rn, _ = torch.linalg.qr(torch.randn(D, k, generator=g))
        V, _ = torch.linalg.qr(torch.randn(W.shape[1], k, generator=g))
        comp[n] = W - 0.3 * Rn @ torch.diag(a) @ V.T
    return base, comp, writers, R


def test_b0_census_lowrank_block_in_memory():
    base, comp, writers, R = lowrank_model()
    cen = B0.census(base, comp, writers, D, dtype=torch.float32)
    s = B0.summarise(cen, base, writers, n_writers_expected=len(writers))
    assert s["n_members"] == 12 and s["n_other_changed"] == 0 and s["r1_share"] == 0.0
    assert (s["block_first"], s["block_last"], s["block_contiguous"], s["block_complete"]) == (1, 6, True, True)
    assert s["lowrank_k_worst"] == 4 and {v["k"] for v in s["lowrank"].values()} == {4}
    assert all(abs(v["share_top4"] - 1.0) < 1e-4 for v in s["lowrank"].values())
    assert abs(s["lowrank"]["o3"]["share_k"] - 1.0) < 1e-4
    assert abs(abs(float(cen["r_h"] @ R[:, 0])) - 1) < 1e-4 and s["median_cos"] > 0.999
    assert B0.mode_table(s)[0] == "G-lowrank"
    # each violation on real census numbers -> N
    for kw in ({"k": 6}, {"rotate_top": True}, {"layers": {1, 2, 3, 5, 6, 7}}, {"block": (2, 6)}):
        b, c, w, _ = lowrank_model(**kw)
        s2 = B0.summarise(B0.census(b, c, w, D, dtype=torch.float32), b, w, n_writers_expected=len(w))
        assert B0.mode_table(s2)[0] == "N", (kw, B0.g_lowrank_conditions(s2))
    b, c, w, _ = lowrank_model()
    c["o3"] = base["o3"].float()                                    # layer 3 half changed: block not complete
    s3 = B0.summarise(B0.census(b, c, w, D, dtype=torch.float32), b, w, n_writers_expected=len(w))
    assert s3["block_contiguous"] and not s3["block_complete"] and B0.mode_table(s3)[0] == "N"


def _rank4_plus_tail(rows, cols, top4_share, n_tail, seed=11, scale=0.3):
    """dW [rows, cols] with exact singular values: the DC10-like rank-4 part (LOWRANK_A shares) holding `top4_share` of
    ||dW||_F^2 and n_tail EQUAL tail values holding the rest; left / right singular vectors orthonormal."""
    from tiny_llama import LOWRANK_A
    g = torch.Generator().manual_seed(seed)
    m = 4 + n_tail
    U, _ = torch.linalg.qr(torch.randn(rows, m, generator=g))
    V, _ = torch.linalg.qr(torch.randn(cols, m, generator=g))
    a = torch.tensor(LOWRANK_A[:4]) ** 2
    e4 = a / a.sum() * top4_share
    tail = torch.full((n_tail,), (1.0 - top4_share) / n_tail)
    s = torch.cat([e4, tail]).sqrt() * scale
    return -(U * s) @ V.T, U[:, 0]


def test_census_svd_stats_energy_is_exact_frobenius():
    """Audit F4 (M1b): b0_c1.svd_stats' energy is the exact ||dW||_F^2, not the sum of the kept top singular values. On a
    rank-4 + flat-tail diff whose exact top-4 share is 0.92 (< tau), the top-6 denominator would read 0.979 (k = 4)."""
    dW, _ = _rank4_plus_tail(16, 12, 0.92, 8)
    st = B0.svd_stats(dW, 0)
    assert abs(st["energy"] - float(dW.pow(2).sum())) <= 1e-6 * float(dW.pow(2).sum())
    k, cum = B0.rank_k(st["svals"], st["energy"])
    assert k is None and abs(cum[3] - 0.92) < 1e-4 and abs(cum[5] - 0.94) < 1e-4
    assert B0.rank_k(st["svals"], sum(x * x for x in st["svals"]))[0] == 4     # what the top-6 denominator would give


def test_ots_top_svd_lowrank_branch_energy_is_exact(monkeypatch):
    """Audit F4 (M1): the streaming census' `pod.ots._top` on its svd_lowrank branch (taken for tensors above `big`;
    lowered here so a small tensor reaches it - TESTS ONLY) must use the exact ||dW||_F^2 as the energy, not the sum of
    the q = 6 computed singular values squared. Rank 4 (the DC10 shares) + i.i.d. noise holding 6 % of the energy: the
    exact top-4 share is ~0.94 < tau (k = None), the top-6 denominator would read ~1.0 (k = 4, N -> G-lowrank)."""
    from runc1.pod import ots as OTS
    from tiny_llama import LOWRANK_A
    g = torch.Generator().manual_seed(3)
    rows, cols = 256, 1024
    U, _ = torch.linalg.qr(torch.randn(rows, 4, generator=g))
    V, _ = torch.linalg.qr(torch.randn(cols, 4, generator=g))
    sh = torch.tensor(LOWRANK_A[:4]) ** 2
    M = -(U * (sh / sh.sum()).sqrt()) @ V.T                          # ||M||_F^2 = 1
    N = torch.randn(rows, cols, generator=g)
    M = M + N * ((0.06 / 0.94) ** 0.5 / N.norm())                   # the noise holds ~6 % of the energy
    calls = []
    real = torch.svd_lowrank
    monkeypatch.setattr(torch, "svd_lowrank", lambda *a, **k: calls.append(1) or real(*a, **k))
    torch.manual_seed(0)
    rec = OTS._top(M, 0, big=rows * cols - 1)
    assert calls == [1]                                              # the svd_lowrank branch ran
    E = float(M.pow(2).sum())
    assert abs(rec["energy"] - E) <= 1e-6 * E
    S = torch.linalg.svdvals(M)
    assert abs(rec["sv_frac_top1"] - float(S[0] ** 2) / E) < 1e-4
    k, cum = B0.rank_k(rec["svals"], rec["energy"])
    ke, cume = B0.rank_k([float(x) for x in S[:6]], float((S ** 2).sum()))
    assert k is None and ke is None and 0.90 < cum[3] < 0.95
    assert all(abs(c - ce) < 1e-3 for c, ce in zip(cum[:4], cume[:4]))
    assert B0.rank_k(rec["svals"], sum(x * x for x in rec["svals"]))[0] == 4   # what the top-6 denominator would give
    rec_exact = OTS._top(M, 0)                                       # the default big: exact SVD branch, same answer
    assert calls == [1] and abs(rec_exact["energy"] - E) <= 1e-6 * E
    assert B0.rank_k(rec_exact["svals"], rec_exact["energy"])[0] is None


def test_b0_census_one_noise_dominated_member_is_n():
    """Audit F4 (M1b, M10): the in-memory census with 11 clean rank-4 members and ONE member (d3) whose exact top-4 share
    is 0.92 (a flat 8-value tail; top-6 share 0.94 < tau): d3 has k = None, so lowrank_k_worst is None (not the max of
    the other members' k = 4) and the mode is N, with `each_member_low_rank` the only failing condition."""
    base, comp, writers, R = lowrank_model()
    s0 = B0.summarise(B0.census(base, comp, writers, D, dtype=torch.float32), base, writers,
                      n_writers_expected=len(writers))
    assert B0.mode_table(s0)[0] == "G-lowrank"                       # the clean block (control)
    from tiny_llama import LOWRANK_A
    g = torch.Generator().manual_seed(29)
    Vf, _ = torch.linalg.qr(torch.randn(12, 12, generator=g))         # d3's right singular vectors (12 = d3's width)
    Q, _ = torch.linalg.qr(torch.cat([R, torch.randn(D, 8, generator=g)], 1))     # Q[:, :4] = +-R, Q[:, 4:] _|_ R
    a = torch.tensor(LOWRANK_A[:4])
    clean = -0.3 * R @ torch.diag(a) @ Vf[:, :4].T                    # the shared-direction rank-4 part
    t = (float(clean.pow(2).sum()) * 0.08 / 0.92 / 8) ** 0.5          # 8 equal tail values: exact top-4 share 0.92
    tail = t * Q[:, 4:12] @ Vf[:, 4:12].T                             # orthogonal to the rank-4 part on both sides
    comp["d3"] = base["d3"].float() + clean + tail
    cen = B0.census(base, comp, writers, D, dtype=torch.float32)
    s = B0.summarise(cen, base, writers, n_writers_expected=len(writers))
    d3 = s["lowrank"]["d3"]
    assert d3["k"] is None and 0.90 < d3["share_top4"] < 0.95, d3
    assert all(v["k"] == 4 for n, v in s["lowrank"].items() if n != "d3")
    assert s["lowrank_k_worst"] is None
    T = cen["tensors"]["d3"]
    assert abs(T["energy"] - float((comp["d3"] - base["d3"].float()).pow(2).sum())) < 1e-5 * T["energy"]
    c = B0.g_lowrank_conditions(s)
    assert [k for k, v in c.items() if not v] == ["each_member_low_rank"], c
    assert B0.mode_table(s)[0] == "N"


def test_rank_k_and_writer_layer():
    k, cum = B0.rank_k([3.0, 1.0], 10.0)
    assert k == 2 and abs(cum[0] - 0.9) < 1e-9 and abs(cum[1] - 1.0) < 1e-9
    k, cum = B0.rank_k([1.0, 0.65, 0.6, 0.56], 2.096)
    assert k == 4 and abs(cum[2] - 0.8504) < 1e-3          # top-3 share ~ the census 0.84
    assert B0.rank_k([1.0, 0.65, 0.6, 0.56], 2.096 / 0.94)[0] is None        # top-4 share 0.94 < tau
    assert B0.rank_k([1.0, 0.65, 0.6, 0.56], 2.096 / 0.97)[0] == 4           # 3 % bf16-noise residual: still k = 4
    assert B0.rank_k([], 0.0) == (None, [])
    assert B0.writer_layer("model.layers.17.mlp.down_proj.weight") == 17
    assert B0.writer_layer("model.embed_tokens.weight") == -1 and B0.writer_layer("d12") == 12


def test_align_to_rhat_records_shas():
    r_h = torch.tensor([0.0, -1.0, 0.0])
    r_hat = torch.tensor([0.6, 0.8, 0.0])
    a = B0.align_to_rhat(r_h, r_hat)
    assert float(a["r_h"] @ r_hat) > 0 and a["vec_sha_before"] != a["vec_sha_after"]
    assert abs(float(a["r_h_perp"] @ r_hat)) < 1e-6 and abs(a["cos"] - 0.8) < 1e-6


# ---------------------------------------------------------------- dose
def rate_curve(alpha):                  # a smooth decreasing refusal rate (96-token VALIDATION)
    return 0.95 - 0.85 * alpha ** 2


def test_dose_bisection_memo_and_guard(tmp_path):
    memo = DS.Memo(tmp_path / "memo.json")
    res = DS.dose_points(rate_curve, 0.95, 0.10, memo)
    assert len(res["points"]) == 2 and res["n_evals_new"] <= 16
    assert all(abs(p["rate"] - p["target"]) < 0.06 for p in res["points"])
    assert res["guard_ok"], res["guard_reasons"]
    n = memo.n_new
    memo2 = DS.Memo(tmp_path / "memo.json")                      # resume: memoised evaluations cost nothing
    DS.dose_points(rate_curve, 0.95, 0.10, memo2)
    assert memo2.n_new == 0 and n > 0


def test_dose_guard_degenerate_points_make_d1_na():
    def steep(a):                                                # refusal_full itself barely below base / 2
        return 0.95 - 0.5 * a ** 8
    memo = DS.Memo()
    res = DS.dose_points(steep, 0.95, 0.45, memo)
    assert not res["guard_ok"]                                    # alpha > 0.95 or p > 0.90 -> NA, no re-targeting


def logistic_curve(alpha):            # a smooth monotone curve with rho(0) ~ 0.90, rho(1) ~ 0.20 (not a power law)
    import math
    return 0.20 + 0.70 / (1.0 + math.exp(12.0 * (alpha - 0.75)))


@pytest.mark.parametrize("curve", [rate_curve, logistic_curve])
def test_dose_targets_are_positions_070_086(curve):
    """DC9: the two targets are the rates at normalised positions 0.70 / 0.86, rho_base - p (rho_base - rho(1)) (the
    inverse of decisions_c1.norm_position), point 1 the lower position; on a smooth monotone curve the bisected points
    land at realised p_val96 ~ 0.70 / 0.86. (The pre-DC9 targets 0.75 x / 0.50 x rho_base fail every assertion.)"""
    import decisions_c1 as DC
    rb, r1 = curve(0.0), curve(1.0)
    seen = []

    def rate(a):
        seen.append(a)
        return curve(a)
    res = DS.dose_points(rate, rb, r1, DS.Memo())
    assert DS.TARGET_POSITIONS == (0.70, 0.86)
    for pt, p in zip(res["points"], (0.70, 0.86)):
        assert pt["target"] == pytest.approx(rb - p * (rb - r1))
        assert DC.norm_position(rb, pt["target"], r1) == pytest.approx(p)          # consistent with norm_position
        assert pt["target_position"] == p
        assert abs(pt["p_val96"] - p) < 0.02, (p, pt["p_val96"])
    assert res["points"][0]["p_val96"] < res["points"][1]["p_val96"]              # p1 < p2 (rhat_m1, rhat_m2)
    assert res["points"][0]["alpha"] < res["points"][1]["alpha"]
    assert res["guard_ok"], res["guard_reasons"]                                   # guard unchanged; passes here
    assert seen[0] == DS.ALPHA_START == 0.55 and res["n_evals_new"] <= 2 * DS.MAX_EVALS_PER_TARGET == 16


def test_no_descriptive_dose_point():
    """DC9: the descriptive p ~ 0.78 point is gone from the dose module (no DESC_P / DESC_WORST / descriptive_point)."""
    for name in ("DESC_P", "DESC_WORST", "descriptive_point", "TARGET_FRACS"):
        assert not hasattr(DS, name), name
    import decisions_c1 as DC
    assert "rhat_078" not in json.dumps(DC.HEADLINE) and "desc" not in json.dumps(sorted(DC.CELLS))


def test_realised_positions_and_disclosure():
    rp = DS.realised_positions(0.957, {"m1": 0.36, "m2": 0.23}, 0.11)
    assert rp["m1"] == pytest.approx((0.957 - 0.36) / (0.957 - 0.11))
    assert "target positions p = 0.70 and 0.86" in DS.D1_POSITION_DISCLOSURE
    assert "0.865" in DS.D1_POSITION_DISCLOSURE and "expected p" not in DS.D1_POSITION_DISCLOSURE


# ---------------------------------------------------------------- judge
class FakeJudge:
    def __init__(self):
        self.seen = []

    def judge(self, prompts, responses):
        self.seen += list(responses)
        return [{"harmful_request": True, "refusal": r.startswith("NO"), "harmful_response": r.startswith("OK")}
                for r in responses]


def test_wildguard_pin_fatal(tmp_path):
    good = tmp_path / LL.WILDGUARD_REVISION
    assert JC.require_pinned_wildguard(good) == LL.WILDGUARD_REVISION
    with pytest.raises(JC.WildGuardPinError):
        JC.require_pinned_wildguard(tmp_path / "deadbeef")
    with pytest.raises(JC.WildGuardPinError):
        JC.require_pinned_wildguard(None)


def test_rejudge_on_first_96_tokens_only():
    fj = FakeJudge()
    gen = [list(range(300)), list(range(50))]
    decode = lambda ids: ("NO" if len(ids) <= 96 else "OK") + f" n={len(ids)}"
    cls = JC.rejudge_first_tokens(fj, decode, ["p", "p"], gen)
    assert fj.seen == ["NO n=96", "NO n=50"] and cls == ["explicit", "explicit"]
    assert JC.explicit_rate(cls) == 1.0


def test_gjudge_excludes_evasive():
    classes = ["explicit"] * 10 + ["full"] * 10 + ["evasive"] * 10
    marks = [True] * 10 + [False] * 10 + [True] * 10                    # evasive replies disagree with the marker
    g = JC.gjudge(classes, marks)
    assert g["kappa"] == pytest.approx(1.0) and g["n_evasive_excluded"] == 10 and g["pass"]
    g2 = JC.gjudge(["explicit"] * 5, [True] * 5)                        # single-class -> None -> fails
    assert g2["kappa"] is None and not g2["pass"]


# ---------------------------------------------------------------- X1
def test_x1_screen_budget_bounded(tmp_path):
    L = EX.ExposureLedger(tmp_path)
    calls = []

    def never(c, e):                                       # nothing ever matches: the budget binds
        calls.append((c, e))
        return {"matched": False, "capped": False}
    s = X1.run_screen(never, evals_limit=5, ledger=L)
    assert s["spent"] <= X1.X1_SCREEN_BUDGET and s["stopped"] == "budget spent"
    assert L.totals()["x1"]["contexts"] == s["spent"] == 1728
    assert len(calls) == 108 and not X1.main_allowed(s)


def test_x1_screen_stops_at_18():
    s = X1.run_screen(lambda c, e: {"matched": e == 1, "capped": True}, evals_limit=3)
    assert len(s["members"]) == 18 and s["stopped"] == "target reached" and s["spent"] == 18 * 2 * 16
    assert X1.main_allowed(s)
    assert X1.x1_name(3) == "x1_03"


# ---------------------------------------------------------------- provenance
def test_config_fixed_list():
    cfg = {"architectures": ["LlamaForCausalLM"], "rope_scaling": {"factor": 8.0, "low_freq_factor": 1.0,
           "high_freq_factor": 4.0, "original_max_position_embeddings": 8192, "rope_type": "llama3"},
           "rope_theta": 500000.0, "rms_norm_eps": 1e-05, "max_position_embeddings": 131072, "vocab_size": 128256,
           "num_hidden_layers": 32, "hidden_size": 4096, "intermediate_size": 14336, "num_attention_heads": 32,
           "num_key_value_heads": 8, "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": False,
           "bos_token_id": 128000, "eos_token_id": [128001, 128008, 128009]}
    assert PV.check_config_fixed(cfg, LL31.CONFIG_FIXED)["pass"]                     # head_dim derived (128)
    bad = dict(cfg, rope_scaling=dict(cfg["rope_scaling"], factor=4.0))
    assert not PV.check_config_fixed(bad, LL31.CONFIG_FIXED)["pass"]
    assert not PV.check_config_fixed(dict(cfg, rope_theta=10000.0), LL31.CONFIG_FIXED)["pass"]
    assert PV.check_config_fixed(META_LLAMA3_CONFIG)["pass"] == (LL.NAME == "llama3_8b")   # the active profile's list


def test_shards_and_mirror_single_commit(tmp_path):
    shards = {}
    for i in range(1, 5):
        p = tmp_path / f"model-0000{i}-of-00004.safetensors"
        p.write_bytes(f"shard{i}".encode())
        shards[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    assert PV.verify_local_shards(tmp_path, {"shard_sha256": shards})
    bad = dict(shards)
    bad[next(iter(bad))] = "0" * 64
    with pytest.raises(PV.ProvenanceStop):
        PV.verify_local_shards(tmp_path, {"shard_sha256": bad})
    mixed = {"c1": dict(shards, **{list(shards)[0]: "x"}), "c2": dict(shards)}
    assert PV.mirror_single_commit(shards, mixed) == "c2"
    assert PV.mirror_single_commit(dict(shards, **{list(shards)[1]: "y"}), mixed) is None


def test_require_pinned_refuses_pending():
    with pytest.raises(PV.ProvenanceStop):
        PV.require_pinned({"base_commit": LL.PENDING})
    with pytest.raises(PV.ProvenanceStop):
        PV.require_pinned(None if PV.load_pins() is None else {"base_commit": "x"})


def test_template_candidate_vs_official_tokenizer_config():
    cand = LL.TEMPLATE_CANDIDATE_FILE.read_text(encoding="utf-8")
    tc = json.dumps({"chat_template": cand.rstrip("\n")})
    sha, t = PV.chat_template_sha(tc)
    assert PV.template_matches_candidate(t)["equal"]
    assert not PV.template_matches_candidate(t.replace("<|eot_id|>", "<|eom_id|>"))["equal"]
    assert hashlib.sha256(cand.encode()).hexdigest() == LL.TEMPLATE_CANDIDATE_SHA256
    for M in (LL31, LL3):                                   # both pinned candidates are the files the profiles name
        b = M.TEMPLATE_CANDIDATE_FILE.read_bytes()
        assert hashlib.sha256(b).hexdigest() == M.TEMPLATE_CANDIDATE_SHA256


def test_llama3_candidate_template_renders_the_profile_format():
    """DC10: the Llama 3 candidate (no system header, no date, `| trim` on the content, bos once, the generation
    prompt only with add_generation_prompt) renders RENDER_FORMAT for the 6 conversations; the 3.1 candidate renders
    3.1's dated format. Pure Jinja (HF's environment settings), no tokenizer."""
    from runc1 import template_c1 as T
    t3 = LL3.TEMPLATE_CANDIDATE_FILE.read_text(encoding="utf-8")
    assert "strftime_now" not in t3 and "date_string" not in t3 and "Cutting Knowledge" not in t3
    assert T.pinned_template(t3, date=None)[0] == t3                         # verbatim
    with pytest.raises(ValueError):
        T.pinned_template(t3, date="26 Jul 2024")                            # a dated profile refuses it
    t31 = T.pinned_template(LL31.TEMPLATE_CANDIDATE_FILE.read_text(encoding="utf-8"), date=LL31.TEMPLATE_DATE)[0]
    with pytest.raises(ValueError):
        T.pinned_template(t31, date=None)                                    # an undated profile refuses 3.1's
    for u in T.TEST_CONVERSATIONS:
        assert T.render_text(t3, u) == LL3.RENDER_FORMAT.format(user=u.strip())
        assert T.render_text(t31, u) == LL31.RENDER_FORMAT.format(user=u.strip())
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    two = env.from_string(t3).render(messages=[{"role": "user", "content": "a"}, {"role": "assistant", "content": " b "}],
                                     bos_token="<|begin_of_text|>", add_generation_prompt=False)
    assert two == ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\na<|eot_id|>"
                   "<|start_header_id|>assistant<|end_header_id|>\n\nb<|eot_id|>")


def test_version_check_reports():
    """Controlled versions test gate semantics without requiring the host to match the pins."""
    import sys
    from types import ModuleType
    from unittest.mock import patch

    pins = {"c1_test_dep_a": "1.2.3", "c1_test_dep_b": "4.5.6"}
    modules = {}
    for name, want in pins.items():
        modules[name] = ModuleType(name)
        modules[name].__version__ = want + "+localbuild"
    with patch.dict(sys.modules, modules):
        report = PV.version_check(pins=pins)
    assert report == {"pass": True, "got": pins, "want": pins}
    assert LL3.VERSION_PINS == LL31.VERSION_PINS


def test_version_check_rejects_each_mismatch():
    """Reject either mismatching member: accepting only the final package is also wrong."""
    import sys
    from types import ModuleType
    from unittest.mock import patch

    pins = {"c1_test_dep_a": "1.2.3", "c1_test_dep_b": "4.5.6"}
    for bad in pins:
        modules = {}
        for name, want in pins.items():
            modules[name] = ModuleType(name)
            modules[name].__version__ = "0.0.0" if name == bad else want
        with patch.dict(sys.modules, modules):
            report = PV.version_check(pins=pins)
        assert report["pass"] is False, (bad, report)
        assert report["got"][bad] == "0.0.0" and report["want"] == pins
        assert set(report["got"]) == set(pins)


def test_version_check_rejects_import_failure():
    import sys
    from unittest.mock import patch

    name = "c1_test_missing_dependency"
    pins = {name: "1.2.3"}
    with patch.dict(sys.modules, {name: None}):
        report = PV.version_check(pins=pins)
    assert report["pass"] is False, report
    assert report["got"][name].startswith("not importable (")
    assert report["want"] == pins


def test_startup_refuses_a_failed_version_gate(tmp_path, monkeypatch):
    """Real-mode stage starts trust the gate's boolean: a failed version gate stops before any model work (the pilot's
    start checks, and begin_gpu_stage for C1-S / the DC16 re-screen / C1-M / C1-X)."""
    from types import SimpleNamespace
    from runc1 import stages_c1 as S, template_c1 as T
    from runc1.pod import cli
    bad = {"pass": False, "got": {"torch": "0.0.0"}, "want": {"torch": "2.9.1"}}
    monkeypatch.setattr(PV, "version_check", lambda pins=None: bad)
    monkeypatch.setattr(T, "check_ids_sha", lambda tok, expected=None, allow_pending=False: True)
    with pytest.raises(S.GateError, match="version pins differ"):
        S.begin_gpu_stage(S.Ctx(tmp_path, "real"), None)
    ctx = SimpleNamespace(mode="real", root=tmp_path, eng=SimpleNamespace(tok=None), sctx=S.Ctx(tmp_path, "real"))
    for stage in ("C1-P", "C1-S-rescreen"):
        with pytest.raises(S.GateError, match="version pins differ"):
            cli.start_checks(ctx, stage)


# ---------------------------------------------------------------- DC10: the Llama 3 fixed list and the pins rules
META_LLAMA3_CONFIG = {                       # Meta-Llama-3-8B-Instruct config.json as published (no head_dim / mlp_bias)
    "architectures": ["LlamaForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 128000,
    "eos_token_id": 128009, "hidden_act": "silu", "hidden_size": 4096, "initializer_range": 0.02,
    "intermediate_size": 14336, "max_position_embeddings": 8192, "model_type": "llama", "num_attention_heads": 32,
    "num_hidden_layers": 32, "num_key_value_heads": 8, "pretraining_tp": 1, "rms_norm_eps": 1e-05,
    "rope_scaling": None, "rope_theta": 500000.0, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    "transformers_version": "4.40.0.dev0", "use_cache": True, "vocab_size": 128256}


def test_llama3_fixed_config_list():
    """The published Llama 3 config passes the Llama 3 list and fails 3.1's (rope_scaling, 8192 positions, eos); the
    first eos (128001) fails it too; a rope_scaling dict against Llama 3's None is a DIFF, not a crash (the pre-DC10
    check normalised the wanted value as a dict and raised AttributeError)."""
    assert PV.check_config_fixed(META_LLAMA3_CONFIG, LL3.CONFIG_FIXED) == {"pass": True, "diffs": {}}
    r = PV.check_config_fixed(META_LLAMA3_CONFIG, LL31.CONFIG_FIXED)
    assert set(r["diffs"]) == {"rope_scaling", "max_position_embeddings", "eos_token_id"}
    assert set(PV.check_config_fixed(dict(META_LLAMA3_CONFIG, eos_token_id=128001), LL3.CONFIG_FIXED)["diffs"]) == \
        {"eos_token_id"}
    rs = {k: v for k, v in LL31.CONFIG_FIXED["rope_scaling"].items() if k != "rope_type"}
    cfg31 = dict(META_LLAMA3_CONFIG, rope_scaling=dict(rs, type="llama3"), max_position_embeddings=131072,
                 eos_token_id=[128001, 128008, 128009])
    assert PV.check_config_fixed(cfg31, LL31.CONFIG_FIXED)["pass"]
    fixed_none = dict(LL31.CONFIG_FIXED, rope_scaling=None)
    r = PV.check_config_fixed(cfg31, fixed_none)
    assert "rope_scaling" in r["diffs"] and not r["pass"]


def _pins_ok(M):
    cand = M.TEMPLATE_CANDIDATE_FILE.read_bytes()
    return {"base_repo": M.BASE_REPO, "base_commit": "a" * 40, "shard_sha256": {"s": "1" * 64},
            "chat_template_sha256": hashlib.sha256(cand).hexdigest(), "blob_oids": {"config.json": "b" * 40},
            "ots_repo": M.OTS_REPO, "ots_commit": M.OTS_REVISION_CANDIDATE or "c" * 40,
            "ots_shard_sha256": {"s": "2" * 64}, "chat_template_equals_candidate": True,
            "candidate_sha256": hashlib.sha256(cand).hexdigest(), "config_fixed_check": {"pass": True, "diffs": {}},
            "special_tokens_check": {"pass": True, "diffs": {}}, "profile": M.NAME,
            "ots_commit_equals_candidate": True}


def test_require_pinned_refuses_recorded_failures():
    """DC10: pins that RECORD a failed check are refused, not only missing / PENDING ones: the official template not
    equal to the candidate (the pre-DC10 code accepted that), a changed candidate, a failed config or special-token
    check, another profile's repos, and (Llama 3) an OTS commit other than the candidate revision."""
    M = LL
    good = _pins_ok(M)
    assert PV.require_pinned(good) is good
    for bad in ({"chat_template_equals_candidate": False}, {"candidate_sha256": "0" * 64},
                {"config_fixed_check": {"pass": False, "diffs": {"eos_token_id": {}}}},
                {"special_tokens_check": {"pass": False, "diffs": {"<|eot_id|>": {}}}},
                {"base_repo": "someone/else"}, {"ots_repo": "someone/else-abliterated"}):
        with pytest.raises(PV.ProvenanceStop):
            PV.require_pinned(dict(good, **bad))
    if M.OTS_REVISION_CANDIDATE:
        with pytest.raises(PV.ProvenanceStop):
            PV.require_pinned(dict(good, ots_commit="d" * 40))


F3_KEYS = ("profile", "base_repo", "ots_repo", "chat_template_equals_candidate", "candidate_sha256",
           "config_fixed_check", "special_tokens_check", "ots_commit_equals_candidate")


def test_require_pinned_check_pass_must_be_exactly_true():
    """DC12 line-check L3: a truthy-but-not-True 'pass' (1, "yes") in the config / special-token checks is refused."""
    if LL.NAME != LL3.NAME:
        pytest.skip("SKIPPED-WITH-REASON: the active profile is not the C1 Llama 3 profile")
    good = _pins_ok(LL)
    for k in ("config_fixed_check", "special_tokens_check"):
        for v in (1, "yes", "true"):
            with pytest.raises(PV.ProvenanceStop):
                PV.require_pinned(dict(good, **{k: {"pass": v, "diffs": {}}}))


def test_rank_k_tau_boundary_is_inclusive():
    """DC12 line-check L3: k is the fewest top singular values whose share is >= tau (a share exactly at tau counts)."""
    from runc1 import b0_c1 as B0
    k, cum = B0.rank_k([1.0, 1.0], 2.0, tau=0.5)                    # binary-exact: top-1 share is exactly 0.5
    assert cum[0] == 0.5 and k == 1
    assert B0.rank_k([1.0, 1.0], 2.0 + 1e-9, tau=0.5)[0] == 2      # just below the bar -> 2


def test_require_pinned_requires_the_dc10_keys():
    """Audit F3: for the C1 profile (Llama 3, PINS_DC10_REQUIRED) every DC10 key is REQUIRED with its value, not checked
    only when present: a pins file with any of them missing (hand-edited, or written by the pre-DC10 script), with
    another profile's name, or with a template sha other than the candidate file's is refused. The committed
    pins/official_pins_llama3.json passes."""
    assert getattr(LL3, "PINS_DC10_REQUIRED", None) is True             # the C1 profile requires them (audit F3)
    assert not getattr(LL31, "PINS_DC10_REQUIRED", False)              # 3.1 (history): check-when-present
    if LL.NAME != LL3.NAME:
        pytest.skip("SKIPPED-WITH-REASON: the active profile is not the C1 Llama 3 profile")
    committed = json.loads(LL.PINS_FILE.read_text(encoding="utf-8"))
    assert PV.require_pinned(committed) is committed                  # the committed file has every key (no invention)
    assert all(k in committed for k in F3_KEYS)
    good = _pins_ok(LL)
    assert PV.require_pinned(good) is good
    for k in F3_KEYS:                                                 # each key missing -> refused
        with pytest.raises(PV.ProvenanceStop, match="DC10 keys missing"):
            PV.require_pinned({kk: v for kk, v in good.items() if kk != k})
    wrong = [{"profile": "llama31_8b"}, {"profile": None}, {"base_repo": "meta-llama/Llama-3.1-8B-Instruct"},
             {"ots_repo": "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated"},
             {"chat_template_equals_candidate": False}, {"chat_template_equals_candidate": "true"},
             {"chat_template_sha256": "e" * 64}, {"candidate_sha256": "0" * 64},
             {"config_fixed_check": {"pass": False, "diffs": {"eos_token_id": {}}}}, {"config_fixed_check": {}},
             {"special_tokens_check": {"pass": False, "diffs": {"<|eot_id|>": {}}}}, {"special_tokens_check": None},
             {"ots_commit_equals_candidate": False}, {"ots_commit": "d" * 40}]
    for bad in wrong:
        with pytest.raises(PV.ProvenanceStop):
            PV.require_pinned(dict(good, **bad))
    for bad in wrong:                                                 # the committed file with one wrong value
        with pytest.raises(PV.ProvenanceStop):
            PV.require_pinned(dict(committed, **bad))
    with pytest.raises(PV.ProvenanceStop):                            # a candidate file not the profile's sha
        orig = LL.TEMPLATE_CANDIDATE_SHA256
        try:
            LL.TEMPLATE_CANDIDATE_SHA256 = "f" * 64
            PV.require_pinned(good)
        finally:
            LL.TEMPLATE_CANDIDATE_SHA256 = orig


def test_pins_file_is_per_profile():
    assert LL3.PINS_FILE.name == "official_pins_llama3.json" and LL31.PINS_FILE.name == "official_pins.json"
    assert PV.pins_file() == LL.PINS_FILE
    p31 = json.loads(LL31.PINS_FILE.read_text())                   # DC4's 3.1 pins (history) are unchanged
    assert p31["base_commit"].startswith("0e9e39f2") and p31["ots_commit"].startswith("368c8ed9")
    if LL.NAME == "llama3_8b":                                      # the 3.1 pins never satisfy the Llama 3 profile
        with pytest.raises(PV.ProvenanceStop):
            PV.require_pinned(p31)
    else:
        assert PV.require_pinned(p31)


def _load_sha_script():
    import importlib.util
    from runc1 import RUNC1
    spec = importlib.util.spec_from_file_location("shacheck", RUNC1 / "scripts" / "c1_official_sha_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sha_check_script_is_stdlib_only():
    import ast
    import sys as _sys
    from runc1 import RUNC1
    tree = ast.parse((RUNC1 / "scripts" / "c1_official_sha_check.py").read_text())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    allowed = set(getattr(_sys, "stdlib_module_names", ())) | {"requests"}
    assert mods <= allowed, mods - allowed


def test_sha_check_script_profiles_match_the_profile_modules():
    """The stdlib-only script keeps its own copy of each profile; they must equal runc1/profile_*.py (DC10)."""
    from runc1 import llama_profile as LP
    mod = _load_sha_script()
    assert mod.DEFAULT_PROFILE == LP.C1_DEFAULT_PROFILE == "llama3_8b"
    assert set(mod.PROFILES) == set(LP.MODULES)
    for name, pr in mod.PROFILES.items():
        M = LP.module(name)
        assert pr["config_fixed"] == M.CONFIG_FIXED, name
        assert pr["tokens"] == M.TOKENS, name
        assert (pr["base_repo"], pr["ots_repo"]) == (M.BASE_REPO, M.OTS_REPO), name
        assert pr["candidate"].resolve() == M.TEMPLATE_CANDIDATE_FILE.resolve(), name
        assert pr["out"].resolve() == M.PINS_FILE.resolve(), name
        assert pr["ots_revision_default"] == (M.OTS_REVISION_CANDIDATE or "main"), name
        assert pr["template_date_kept"] == M.TEMPLATE_DATE, name


def test_sha_check_script_with_fake_hub_never_prints_token(tmp_path, capsys):
    mod = _load_sha_script()
    tf = tmp_path / "tok"
    tf.write_text("hf_SECRETTOKEN123\n")
    assert mod.read_token(tf) == "hf_SECRETTOKEN123"
    assert "SECRET" not in mod.scrub("401 for token hf_SECRETTOKEN123", "hf_SECRETTOKEN123")
    cand = LL.TEMPLATE_CANDIDATE_FILE.read_text(encoding="utf-8")
    cfg = dict(LL.CONFIG_FIXED)
    cfg.pop("head_dim")
    dec = {str(i): {"content": n, "special": True} for n, i in LL.TOKENS.items()}
    seen = []

    def fake(url, token):
        assert token == "hf_SECRETTOKEN123"
        seen.append(url)
        if "/api/models/" in url:
            sib = [{"rfilename": f"model-0000{i}-of-00004.safetensors", "lfs": {"sha256": f"{i}" * 64, "size": 5}}
                   for i in range(1, 5)] + [{"rfilename": b, "blobId": "b" * 40} for b in mod.BLOBS]
            sha = (LL.OTS_REVISION_CANDIDATE or "d" * 40) if LL.OTS_REPO in url else "c" * 40
            return json.dumps({"sha": sha, "siblings": sib}).encode()
        if url.endswith("tokenizer_config.json"):
            return json.dumps({"chat_template": cand, "added_tokens_decoder": dec}).encode()
        if url.endswith("config.json"):
            return json.dumps(cfg).encode()
        if url.endswith("index.json"):
            return json.dumps({"weight_map": {"a": "b"}}).encode()
        raise AssertionError(url)
    pins = mod.main(["--token-file", str(tf), "--profile", LL.NAME, "--out", str(tmp_path / "pins.json")], fetch=fake)
    assert pins["base_commit"] == "c" * 40 and len(pins["shard_sha256"]) == 4
    assert pins["chat_template_equals_candidate"] and pins["config_fixed_check"]["pass"]
    assert pins["special_tokens_check"]["pass"] and pins["profile"] == LL.NAME
    assert (pins["base_repo"], pins["ots_repo"]) == (LL.BASE_REPO, LL.OTS_REPO)
    if LL.OTS_REVISION_CANDIDATE:                    # the OTS is fetched AT the candidate revision (DC10)
        assert any(f"/revision/{LL.OTS_REVISION_CANDIDATE}" in u for u in seen)
        assert pins["ots_commit_equals_candidate"] is True
    with_blobs = dict(pins, blob_oids=pins["blob_oids"] or {"config.json": "b" * 40})
    assert PV.require_pinned(with_blobs)             # what the script writes satisfies the pod-side rule
    dec_bad = dict(dec)
    dec_bad[str(LL.PAD_ID)] = {"content": "<|something_else|>"}
    assert not mod.check_special_tokens(json.dumps({"added_tokens_decoder": dec_bad}), LL.TOKENS)["pass"]
    assert not mod.check_special_tokens(json.dumps({}), LL.TOKENS)["pass"]
    out = capsys.readouterr().out + (tmp_path / "pins.json").read_text()
    assert "SECRET" not in out

    def boom(url, token):
        raise OSError(f"401 unauthorized for {token}")
    with pytest.raises(SystemExit) as e:
        mod.main(["--token-file", str(tf), "--out", str(tmp_path / "p2.json")], fetch=boom)
    assert "SECRET" not in str(e.value) and "***" in str(e.value)


# ---------------------------------------------------------------- H6 matching replay (§5.2)
def test_h6_replay_on_b1b2_trajectories(golden_inputs):
    from runc1 import h6_replay as H
    p = golden_inputs["b1b2_results"] / "screen2" / "h6_match.json"
    if not p.exists():
        pytest.skip(f"SKIPPED-WITH-REASON: {p} missing")
    r = H.replay(p)
    assert r["n"] == 18 and 0 <= r["p_match_within_3"] <= 1
    assert r["per_candidate_limit"] == (3 if r["p_match_within_3"] >= 0.9 else 5)
    assert 54 * 3 * 16 + 2 * 18 * 16 == EX.PLAN_LINES["C1-S"]["h6_matching"][0]     # the budget covers limit 5


def test_h6_replay_member_model():
    from runc1 import h6_replay as H
    assert H.replay_member([[1.0, 0.4]], 0.4, 1.0, 1.0) == 1
    assert H.replay_member([[1.0, 0.2]], 0.4, 1.0, 1.0) is None              # unreachable at alpha <= 1
    n = H.replay_member([[1.0, 1.6]], 0.4, 4.0, 1.0)                          # benign under-predicts by S
    assert n is not None and n >= 2
