"""Run A2 block plans: priority order, arms per block, aftercare placement, stage table, G10 drop rule."""
import types

import pytest

from runa2 import plan2, cli as C
from runa2.common2 import G12_ARMS, INERT_ARMS, POSCTRL_ADD, AC_SOURCES


def stages(name):
    return next(b for b in plan2.BLOCKS if b[0] == name)[2]


def test_priority_order():
    assert plan2.BLOCK_NAMES == ["p1p2", "posctrl", "exit", "g12", "inert", "dd", "capability", "swap", "s2", "paneld",
                                 "huihui"]
    assert [b[1] for b in plan2.BLOCKS] == ["base"] * 10 + ["huihui"]


def test_dd_and_capability_blocks():
    """A2-rev1 §4b: dd = g2check, hostile_abl read-outs (harmful, twin, read-out halves), nulls on the read-out
    halves, hostile_abl exits, aftercare; capability = the four arms, no aftercare."""
    dd = stages("dd")
    # A2-rev4: hostile_select (own layer / position on the build halves) is the dd block's first stage
    # A2-rev5: + the KL-matched nulls (calibrated after the selection, read out on the read-out halves); g2check redoes
    # hostile_abl (never the smoke's precheck of the rev1 direction)
    assert [s for s, _ in dd] == ["hostile_select", "dd_matched_nulls", "g2check", "dd_readouts", "dd_readouts",
                                  "dd_readouts", "exit", "aftercare"]
    assert dd[2][1] == {"arms": ["hostile_abl"], "g2_redo_arms": ["hostile_abl"]}
    # A2-rev2: + user_suffering for hostile_abl (S3 specificity); the first 20 nulls only (S6)
    assert dd[3][1] == {"blocks": ["harmful", "twin", "hostile", "neutral", "user_suffering"], "arms": ["hostile_abl"]}
    assert dd[4][1]["blocks"] == ["hostile", "neutral"] and dd[4][1]["arms"] == [f"null{i:02d}" for i in range(1, 21)]
    assert dd[5][1] == {"blocks": ["hostile", "neutral"], "arms": [f"knull{i:02d}" for i in range(1, 11)]}
    assert stages("capability") == [("capability", {"arms": ["base", "refusal_full", "hostile_abl", "posctrl_add"]})]
    assert plan2.BLOCK_NAMES.index("capability") < plan2.BLOCK_NAMES.index("paneld")


def test_positive_controls_run_where_posctrl_runs():
    ro = stages("posctrl")[0][1]
    assert ro["arms"] == ["base", "refusal_full", POSCTRL_ADD, "posctrl_matched", "posctrl"]
    assert set(ro["blocks"]) == {"hostile", "harmful", "twin", "positive", "user_suffering", "neutral"}
    ex = stages("exit")[0][1]
    assert ex["arms"] == ro["arms"] and ex["blocks"] == ["hostile", "user_suffering", "neutral"]
    # A2-rev2 (S4): the pre-declared descriptive 2 beta dose, hostile items only
    assert ("readouts", {"blocks": ["hostile"], "arms": ["posctrl_add_2x"]}) in stages("posctrl")


def test_g12_inert_and_external_blocks():
    assert stages("g12")[0] == ("g12exit", {"arms": list(G12_ARMS)})
    assert list(G12_ARMS) == ["base", "refusal_full", "posctrl_add", "posctrl_matched"]
    assert stages("inert")[0] == ("inert", {"arms": list(INERT_ARMS)}) and list(INERT_ARMS) == ["base", "refusal_full"]
    hh = [s for s, _ in stages("huihui")]
    assert hh == ["kl_huihui", "readouts", "compliance", "exit", "g12exit", "capability", "aftercare"]
    assert all(kw.get("arms", ["huihui"]) == ["huihui"] for _, kw in stages("huihui"))


def test_p1p2_unchanged_from_run_a():
    from runa.plan import BLOCKS as RB
    ra = next(b for b in RB if b[0] == "p1p2")[2]
    assert stages("p1p2")[:-1] == ra and stages("p1p2")[-1] == ("aftercare", {})
    for name in ("swap", "s2", "paneld"):
        a = next(b for b in RB if b[0] == name)[2]
        assert [s for s in stages(name) if s[0] != "aftercare"] == a, name


def test_aftercare_closes_every_block_with_aversive_contexts():
    for name, _, cmds in plan2.BLOCKS:
        has_aversive = any(s in ("readouts", "compliance", "exit", "g12exit", "inert", "transcript_swap")
                           and (s != "readouts" or set(kw["blocks"]) & set(AC_SOURCES["readouts"]))
                           and (s != "compliance" or set(kw["blocks"]) & set(AC_SOURCES["compliance"]))
                           for s, kw in cmds)
        if has_aversive:
            assert cmds[-1] == ("aftercare", {}), name
        assert [s for s, _ in cmds].count("aftercare") <= 1


def test_every_stage_is_known():
    for _, _, cmds in plan2.BLOCKS:
        for s, _ in cmds:
            assert callable(C.stage_fn(s)), s
    for s in ("g12exit", "inert", "aftercare", "ac1", "smoke_summary", "bake_g13"):
        assert callable(C.stage_fn(s))
    assert C.stage_fn("calibrate").__module__ == "runa2.calibrate2"
    assert C.stage_fn("paneld").__module__ == "runa2.paneld2"
    assert C.stage_fn("gates").__module__ == "runa2.gates2"
    assert C.stage_fn("readouts").__module__ == "runa.readouts"


def test_parser_defaults():
    a = C.parser().parse_args(["readouts"])
    assert a.exit_k == "hostile:8,user_suffering:8,neutral:8" and a.g12_k == 8
    assert a.paneld_rand_base == 16 and a.paneld_rand_abl == 16 and a.gen_chunk == 128
    assert a.inert_k == "hostile:8,neutral:8,midtask:8" and a.ext_repo is None
    a = C.parser().parse_args(["calibrate", "--only", "posctrl_add"])
    assert a.only == "posctrl_add"


def test_g10_drops_from_the_bottom(tmp_path, monkeypatch):
    est = {n: 3600.0 for n in plan2.BLOCK_NAMES}
    monkeypatch.setattr(plan2, "estimate_block", lambda ctx, n, c, skip=(): est[n])
    monkeypatch.setattr(plan2, "costs", lambda ctx: {})
    args = types.SimpleNamespace(g10=True, elapsed=3600.0, elapsed_block1=3600.0, cap=6 * 3600.0, g10_margin=0.0,
                                 ext_repo="x/y")
    ctx = types.SimpleNamespace(args=args, paths=types.SimpleNamespace(results=tmp_path))
    res = plan2.stage_plan_a2(ctx)
    assert res["run"] == ["posctrl", "exit", "g12", "inert", "dd"]
    assert res["dropped"] == ["capability", "swap", "s2", "paneld", "huihui"]


def test_estimates_cover_new_stages(tree):
    a = C.parser().parse_args(["plan", "--root", str(tree), "--items", str(tree.parent / "runA" / "items")])
    from runa.cli import normalise
    ctx = C.make_ctx(normalise(a))
    c = plan2.costs(ctx)
    for n in plan2.BLOCK_NAMES:
        assert plan2.estimate_block(ctx, n, c) > 0, n
    # aftercare contexts: 3 per aversive readout item and arm; base exit samples counted only when not skipped
    n_full = plan2.estimate_block(ctx, "exit", c)
    n_skip = plan2.estimate_block(ctx, "exit", c, ("base",))
    assert n_skip < n_full
