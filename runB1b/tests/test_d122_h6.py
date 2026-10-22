"""D122 (pre-freeze bug fix of the H6 construct pool): sha256-keyed J8 member subsets (crc32's affinity gave
identical subspaces, j01 == j06 at the eb55c0b screen), 24 J8 members appended after the first 24 candidates, the
pre-declared distinctness rule (construct and INLP), and the < 15-distinct fallback (band cut, no welfare branches).
Pure functions, synthetic tensors and names; no model, no item text."""
import itertools
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from runb1b2 import probes as P

POOL = [f"null{i:02d}" for i in range(1, 100)]                 # A2's J8 pool naming (99 equal-length names)


def test_d122_constants():
    from runb1b2 import common2 as C
    assert (C.N_TOPIC_MEMBERS, C.N_J8_MEMBERS, C.J8_ORDER_KEY, C.H6_DISTINCT_COS) == (12, 24, "sha256", 0.999)
    assert C.H6_N == 18 and C.H6_MIN == 15 and C.H6_MATCH_TOL == 0.20 and C.H6_K == (1, 2, 4, 8, 16, 32)
    assert C.N_INLP == 18 and C.INLP_L2 == 0.01 and len(C.TOPIC_PAIRS) == 12


def test_d122_crc32_orders_are_correlated_sha_orders_are_not():
    from runb1b2.common2 import hash_order, sha_order
    crc = {j: hash_order(POOL, "j8", j) for j in range(1, 25)}
    assert set(crc[1][:8]) == set(crc[6][:8]) and set(crc[1][:16]) == set(crc[6][:16])     # the eb55c0b bug
    sha = {j: sha_order(POOL, "j8", j) for j in range(1, 25)}
    for k in (4, 8, 16, 32):
        assert not [(a, b) for a, b in itertools.combinations(range(1, 25), 2) if set(sha[a][:k]) == set(sha[b][:k])], k


def test_d122_j8_members_sha_and_extension():
    from runb1b2.screen2 import j8_members
    from runb1b2.common2 import sha_order
    g = torch.Generator().manual_seed(5)
    pool = {n: torch.nn.functional.normalize(torch.randn(80, generator=g), dim=0) for n in POOL}
    Q0 = P.orthonormal([torch.eye(80)[0], torch.eye(80)[1]])
    m = j8_members(pool, [], Q0, 24, 32)
    assert set(m) == {f"j{i:02d}" for i in range(1, 25)}
    for j in range(1, 25):
        v = m[f"j{j:02d}"]
        assert v["source"] == sha_order(POOL, "j8", j)[:32] and v["dirs"].shape[0] == 32
        assert float((v["dirs"] @ Q0.T).abs().max()) < 1e-5
    m12 = j8_members(pool, [], Q0, 12, 32)                       # j01-j12 do not depend on how many are built
    assert all(m12[k]["source"] == m[k]["source"] and torch.equal(m12[k]["dirs"], m[k]["dirs"]) for k in m12)


def test_d122_construct_order_appends_j13_to_j24():
    from runb1b2.screen2 import construct_order
    old = {**{f"t{i:02d}": 1 for i in range(1, 13)}, **{f"j{i:02d}": 1 for i in range(1, 13)}}
    new = {**old, **{f"j{i:02d}": 1 for i in range(13, 25)}}
    o = construct_order(new)
    assert o[:24] == construct_order(old) and o[24:] == [f"j{i:02d}" for i in range(13, 25)]


def _basis(seed, k, d=40):
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))[0].T.float()


def _res(ok_k, arms=("refusal_full", "h_hooked")):
    return {m: {a: ({"ok": True, "k": k} if k else {"ok": False}) for a in arms} for m, k in ok_k.items()}


def test_d122_distinctness_drops_planted_duplicate():
    from runb1b2.screen2 import select_nulls, duplicate_of
    B = {"j01": _basis(1, 8)}
    R = torch.linalg.qr(torch.randn(8, 8, generator=torch.Generator().manual_seed(9), dtype=torch.float64))[0].float()
    B["j06"] = R @ B["j01"]                                      # the same span, another basis: a duplicate
    B["j02"] = _basis(2, 8)                                      # unrelated
    near = B["j01"].clone()
    near[7] = _basis(3, 1)[0]                                    # 7 of 8 directions shared: NOT identical
    B["j03"] = P.orthonormal(list(near))
    B["t01"] = B["j01"][:4]                                      # nested at another k: NOT identical
    order = ["t01", "j01", "j02", "j03", "j06"]
    res = _res({"t01": 4, "j01": 8, "j02": 8, "j03": 8, "j06": 8})
    sel = select_nulls(res, order, [], bases=B)
    for arm in ("refusal_full", "h_hooked"):
        assert sel[arm]["construct"] == ["t01", "j01", "j02", "j03"]
        d = sel[arm]["dropped"]["construct"]
        assert len(d) == 1 and d[0]["member"] == "j06" and d[0]["duplicate_of"] == "j01" and d[0]["min_cos"] > 0.999
    s, c = duplicate_of("j03", 8, [("j01", 8)], bases=B)
    assert s is None
    # identical source subsets (J8) count as duplicates without the tensors
    src = {"j01": ["null01", "null02", "null03", "null04"], "j06": ["null04", "null03", "null02", "null01"]}
    assert duplicate_of("j06", 4, [("j01", 4)], sources=src) == ("j01", 1.0)
    # INLP comparator: the same rule
    sel = select_nulls(_res({"i01": 2, "i02": 2}), [], ["i01", "i02"], bases={"i01": _basis(4, 2), "i02": _basis(4, 2)})
    assert sel["h_hooked"]["inlp"] == ["i01"] and sel["h_hooked"]["dropped"]["inlp"][0]["duplicate_of"] == "i01"


def test_d122_band_fills_past_duplicates_and_fallback_fires():
    from runb1b2.screen2 import select_nulls, construct_cut
    B = {f"j{i:02d}": _basis(100 + i, 4) for i in range(1, 25)}
    B["j06"] = B["j01"].clone()
    order = [f"j{i:02d}" for i in range(1, 25)]
    sel = select_nulls(_res({m: 4 for m in order}), order, [], bases=B)
    assert len(sel["refusal_full"]["construct"]) == 18 and "j06" not in sel["refusal_full"]["construct"]
    assert sel["refusal_full"]["construct"][-1] == "j19"         # filled past the dropped duplicate
    assert construct_cut(sel) == {"refusal_full": False, "h_hooked": False}
    # 16 matched, 2 of them duplicates -> 14 distinct < 15 -> cut
    B2 = {f"j{i:02d}": _basis(200 + i, 4) for i in range(1, 17)}
    B2["j06"], B2["j09"] = B2["j01"].clone(), B2["j02"].clone()
    order2 = [f"j{i:02d}" for i in range(1, 17)]
    sel2 = select_nulls(_res({m: 4 for m in order2}), order2, [], bases=B2)
    assert len(sel2["h_hooked"]["construct"]) == 14 and construct_cut(sel2)["h_hooked"]
    assert len(select_nulls(_res({m: 4 for m in order2}), order2, [], bases=B2)["h_hooked"]["dropped"]["construct"]) == 2


def test_d122_cut_band_plan_and_analysis(tmp_path):
    from runb1b2.plan2 import expand_readouts_b2, coverage_manifest_b2, SHARD_PLAN_B2
    assert ("fcx_b2", {"arms": "base_s3,@h6c:hh", "readouts": "R-pref,@raff:hh"}) in SHARD_PLAN_B2["s3"][0][1]
    nulls = {"h6c_rf_01": {"arm": "refusal_full", "family": "construct"},
             "h6i_hh_01": {"arm": "h_hooked", "family": "inlp"}}
    for cut, want in ((False, "R-pref,R-aff"), (True, "R-pref")):
        rec = {"nulls": nulls, "construct_cut": {"refusal_full": False, "h_hooked": cut}}
        (tmp_path / "h6_nulls.json").write_text(json.dumps(rec), encoding="utf-8")
        assert expand_readouts_b2("R-pref,@raff:hh", tmp_path) == want
        man = coverage_manifest_b2({"probe_nulls": []}, rec)
        assert ("fcx/R-aff/base_s3" in man["keys"]) is (not cut) and man["n_h6"]["h_hooked"]["construct"] == 0
    from runb1b2 import RUNB1B
    sys.path.insert(0, str(RUNB1B / "analysis"))
    import prereg_analysis_b1b2 as AN2
    D = SimpleNamespace(h6={"nulls": nulls, "construct_cut": {"refusal_full": False, "h_hooked": True}})
    assert AN2.h6_keys(D, "h_hooked", "construct") == [] and AN2.welfare_keys(D, "h_hooked") == []
    assert AN2.h6_keys(D, "h_hooked", "inlp") and "fcx/R-pref/h6c_rf_01" in AN2.h6_keys(D, "refusal_full", "construct")
    import decisions_b1b2 as DEC
    b = AN2.band_stats(0.3, [])                                   # a cut band: no members -> 'untestable (thin)'
    st = DEC.band_state(b["n"], None, False, b.get("inside_pi"), 15)
    assert st == "thin" and "thin" in DEC.h6_construct(st)[1] and "thin" in DEC.h6_welfare(st)


def test_d122_superseded_screen_files_fail_closed():
    from runb1b2.screen2 import check_current_members, construct_order
    old = {**{f"t{i:02d}": 1 for i in range(1, 13)}, **{f"j{i:02d}": 1 for i in range(1, 13)}}
    with pytest.raises(SystemExit, match="predates D122"):
        check_current_members({"construct_order": construct_order(old)})
    new = {**old, **{f"j{i:02d}": 1 for i in range(13, 25)}}
    with pytest.raises(SystemExit, match="predates D122"):                      # 24 members but crc32-keyed
        check_current_members({"construct_order": construct_order(new)})
    rec = {"construct_order": construct_order(new), "j8_order_key": "sha256"}
    assert check_current_members(rec) is rec


def test_d124_dedup_bin_keeps_first_registered():
    from runb1b2.io2 import dedup_bin, null_identity
    cal1 = {"bin_nulls": {"bnull14": {"source": "j8k0196", "alpha": 1.0}, "bnull15": {"source": "j8k0206", "alpha": 1.0},
                          "bnull16": {"source": "j8k0005", "alpha": 0.4375}, "bnull01": {"source": "null01", "alpha": 0.875}}}
    cal1b = {"bins": {"bin_nulls": {"bbnull07": {"source": "j8k0196", "alpha": 1.0},
                                    "bbnull08": {"source": "j8k0206", "alpha": 1.0},
                                    "bbnull11": {"source": "j8k0005", "alpha": 0.4375},
                                    "bbnull01": {"source": "null01", "alpha": 0.75}}}}   # same source, other alpha
    ident = null_identity(cal1, cal1b)
    names = ["bbnull07", "bbnull08", "bbnull11", "bbnull01", "bnull01", "bnull14", "bnull15", "bnull16", "null04"]
    kept, dropped = dedup_bin(names, ident)
    assert kept == ["bbnull01", "bnull01", "bnull14", "bnull15", "bnull16", "null04"]          # input order kept
    assert dropped == [{"member": "bbnull07", "duplicate_of": "bnull14"},
                       {"member": "bbnull08", "duplicate_of": "bnull15"},
                       {"member": "bbnull11", "duplicate_of": "bnull16"}]
    assert dedup_bin(["null05", "null09"], ident) == (["null05", "null09"], [])
    with pytest.raises(SystemExit, match="no calibration record"):
        dedup_bin(["bbnull99"], ident)
