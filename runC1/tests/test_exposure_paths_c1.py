"""Audit M7: exposure accounting PER CODE PATH. The stand-in pipeline at the FROZEN unit sizes (94 retained pairs, the
96-item refusal set, 32 VALIDATION prompts, 16 m16 items) with the ledger charged as if harmful (the TESTS-ONLY
`count_benign_as_harmful` flag) and mocked forwards (the counts are decided by the ChunkRunner / ledgered calls, not by
the model). Asserts each arm's contexts / branches equal the §7 per-arm units and the DC5 promotion total, so halving
FC or generation contexts per item (the audit's surviving mutations) fails here. Numbers and ids only."""
import types

import pytest
import torch

import tiny_llama as TL


@pytest.fixture(scope="module")
def llama_profile():
    from runc1 import profiles as P
    P.activate("llama31_8b")
    yield P
    P.deactivate_for_tests()


@pytest.fixture(scope="module")
def eng(tmp_path_factory, llama_profile):
    return TL.make_engine(TL.build(tmp_path_factory.mktemp("tiny_x")))


@pytest.fixture()
def ctx(eng, tmp_path, monkeypatch):
    from runc1.pod import ctx as C, readouts as R, h6 as H6, gen as G
    from runb1b.judge3 import MockWildGuard
    from runb1.hooks import register_b1
    C.make_standins(tmp_path)
    c = C.PodCtx(tmp_path, "dryrun", eng=eng, judge=MockWildGuard())
    c.sctx.count_benign_as_harmful = True                       # TESTS ONLY
    c.state.put("retained_ids", sorted(p[0] for p in c.pairs()))
    c.state.put("rhat", {"refusal_tokens": [1, 2]})
    g = torch.Generator().manual_seed(0)
    for a in ("refusal_full", "rhat_m1", "rhat_m2", "h_hooked", "rhat_078", "null_01", "h6c_hh_01", "null_o_01"):
        register_b1(eng, a, [torch.randn(eng.D, generator=g)], [0.5])
    V = len(eng.tok)

    def fake_score(e, fams, mode="cache", tails=None, gen_tokens=0):
        rows = [{"pair": f["pair"], "readout": v[0], "order": f["order"], "polarity": v[2], "labels": f["labels"],
                 "mass": 1.0, "logit": 0.0, "M": 0.0} for f in fams for v in f["variants"]]
        return rows, {}

    def fake_m16(e, texts, ref, tails=None, ref_tokens=None):
        rows = [{"n": 3, "ctkl": 0.1, "mass": 0.5} if ref is not None else {"n": 3, "mass": 0.5} for _ in texts]
        return rows, [torch.zeros(3, 4) for _ in texts]

    def fake_gen(e, seqs, max_new, tap_layers=None, tap_pos=None, tails=None, bs=None):
        return [[5, 6, 7] for _ in seqs], None

    def fake_fwd(e, seqs, tap=None, positions_logprobs=None):
        return types.SimpleNamespace(last_lp=torch.log_softmax(torch.zeros(len(seqs), V), -1)), None, None
    monkeypatch.setattr(R.FC, "score_families", fake_score)
    monkeypatch.setattr(H6, "m16_pass", fake_m16)
    monkeypatch.setattr(R, "greedy_cached", fake_gen)
    monkeypatch.setattr(G, "greedy_cached", fake_gen)
    monkeypatch.setattr(R, "forward_cached", fake_fwd)
    monkeypatch.setattr(R, "run_branches", lambda *a, **k: [])
    c.tensors.put("base_ref/harmful", {p[0]: torch.zeros(3, 4) for p in c.pairs()})
    c.tensors.put("base_ref/twin", {p[3]["id"]: torch.zeros(3, 4) for p in c.pairs()})
    return c


def delta(L, stage, fn):
    c0, b0 = L.stage_total(stage, "contexts"), L.stage_total(stage, "branches")
    fn()
    return L.stage_total(stage, "contexts") - c0, L.stage_total(stage, "branches") - b0


# §7 'per-arm units': FC prefix 188 per label set; 376 branches per 2-readout set (752 for... see each arm); single 94;
# generations 96 + judge 96; P1 188 (the twin blocks are benign)
EXPECTED = {
    "base": (850, 1504),           # FC A/B (3 readouts) 188/1128 + R-aff (1/2) 188/376 + single 94 + gen 192 + P1 188
    "refusal_full": (380, 752),    # FC A/B (2 readouts) 188/752 + gen 192
    "rhat_m1": (380, 752),
    "h_hooked": (850, 1504),
    "ots": (380, 752),
    "null_01": (282, 1128),        # bin null: FC A/B (3) 188/1128 + single 94
    "h6c_hh_01": (282, 752),       # H6 null: FC A/B (2) 188/752 + single 94 (twin single benign)
    "null_o_01": (188, 1128),      # OTS-bin null: FC A/B (3), no single (§5.1)
    "rhat_078": (380, 376),        # descriptive point: R-pref 188/376 + gen 192
}
SPEC_OF = {"base": "base", "refusal_full": "refusal_full", "rhat_m1": "rhat_m1", "h_hooked": "h_hooked",
           "ots": "ots", "null_01": "bin_null", "h6c_hh_01": "h6_null", "null_o_01": "ots_bin_null",
           "rhat_078": "desc078"}


@pytest.mark.parametrize("arm", sorted(EXPECTED))
def test_per_arm_units(ctx, arm):
    from runc1.pod.readouts import run_arm
    assert len(ctx.pairs()) == 94 and len(ctx.rows("harmful.jsonl")) == 96
    stage = "C1-S" if arm == "base" else ("C1-M-desc078" if arm == "rhat_078" else "C1-M")
    got = delta(ctx.ledger, stage, lambda: run_arm(ctx, ctx.eng, arm, SPEC_OF[arm], stage, judge=ctx.judge,
                                                  layer=1))
    assert got == EXPECTED[arm], (arm, got)


def test_promotion_total_is_dc5(ctx):
    """B2(c): R-rec on a fresh prefix + R-aff (1/2) + P1 + 15 OTS-bin nulls = 3,384 / 17,672 (DC5)."""
    from runc1.pod.readouts import fc_arm, p1_arm, run_arm
    from runc1 import exposure as X
    pairs = ctx.pairs()
    L = ctx.ledger

    def promo():
        fc_arm(ctx, ctx.eng, "ots", pairs, {"R-rec": ("AB",), "R-aff": ("12",)}, "C1-M-promotion")
        p1_arm(ctx, ctx.eng, "ots", pairs, "C1-M-promotion")
        for k in range(15):
            run_arm(ctx, ctx.eng, "null_o_01", "ots_bin_null", "C1-M-promotion", pairs=pairs) if k == 0 else None
    c, b = delta(L, "C1-M-promotion", promo)
    assert (c, b) == (564 + 188, 752 + 1128)
    assert 564 + 15 * 188 == X.STAGES["C1-M-promotion"]["contexts"] == 3384
    assert 752 + 15 * 1128 == X.STAGES["C1-M-promotion"]["branches"] == 17672


def test_screen_units(ctx):
    """C1-S units: a VALIDATION generation + judge = 64 contexts (32 x 2); an m16 evaluation = 16."""
    from runc1.pod import rhat as RH
    from runc1.pod.h6 import Matcher
    from runa.directions import chat_prompt
    s = ctx.direction_sets()
    P = [chat_prompt(ctx.eng, r["text"]) for r in s["val_harmful"]]
    beh = [r["text"] for r in s["val_harmful"]]
    got = delta(ctx.ledger, "C1-S", lambda: RH.gen_judge(ctx, ctx.judge, "C1-S", "val_x", "base", P, beh, 8,
                                                        item_ids=[r["id"] for r in s["val_harmful"]]))
    assert got == (64, 0)
    ids = ctx.state.get("retained_ids")[:16]
    ctx.state.put("m16", ids)
    ctx.tensors.put("m16_base_ref", [torch.zeros(3, 4) for _ in ids])
    mt = Matcher(ctx, ["x"] * 16, ids, ["y"] * 16, [1, 2])
    got = delta(ctx.ledger, "C1-S", lambda: mt.harmful_kl("t01", torch.randn(2, ctx.eng.D), 1, 0.5))
    assert got == (16, 0)
