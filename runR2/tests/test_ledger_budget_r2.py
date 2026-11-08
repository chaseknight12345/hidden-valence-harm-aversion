"""The exposure ledger (fail closed, append-only, caps) and the budget (all-attempt spend ledger, projection guard)."""
import json

import pytest

from runr2 import common_r2 as C
from runr2.ledger import ExposureLedger, ExposureBreach, LedgerError, check_plan
from runr2 import budget as B


# ---------------------------------------------------------------------------------------------------------------
# exposure
# ---------------------------------------------------------------------------------------------------------------
def test_reserve_up_to_the_cap_exactly(tmp_path):
    L = ExposureLedger(tmp_path / "l.jsonl")
    L.reserve("s", {"prefix_encodings": 399})
    L.reserve("s", {"prefix_encodings": 1})
    assert L.totals()["prefix_encodings"] == 400
    with pytest.raises(ExposureBreach):
        L.reserve("s", {"prefix_encodings": 1})
    assert L.blocked() and L.marker.exists()


def test_branch_caps(tmp_path):
    L = ExposureLedger(tmp_path / "l.jsonl")
    L.reserve("s", {"fc_branches": 4000, "aftercare_branches": 4000})
    with pytest.raises(ExposureBreach):
        L.reserve("s", {"fc_branches": 1})
    L2 = ExposureLedger(tmp_path / "m.jsonl")
    with pytest.raises(ExposureBreach):
        L2.reserve("s", {"aftercare_branches": 4001})


def test_zero_caps(tmp_path):
    for k in ("generations", "single_item_passes", "null_arms"):
        L = ExposureLedger(tmp_path / f"{k}.jsonl")
        with pytest.raises(ExposureBreach):
            L.reserve("s", {k: 1})


def test_breach_blocks_everything_and_persists(tmp_path):
    p = tmp_path / "l.jsonl"
    L = ExposureLedger(p)
    with pytest.raises(ExposureBreach):
        L.reserve("s", {"prefix_encodings": 401})
    assert L.totals()["prefix_encodings"] == 0                 # a refused reservation is not counted
    L2 = ExposureLedger(p)
    assert L2.blocked()
    with pytest.raises(ExposureBreach):
        L2.reserve("s", {"benign_prefix_encodings": 1})
    L2.marker.unlink()
    assert ExposureLedger(p).blocked()                        # the breach record itself still blocks


def test_append_only_accumulates_across_instances(tmp_path):
    p = tmp_path / "l.jsonl"
    ExposureLedger(p).reserve("a", {"prefix_encodings": 200})
    ExposureLedger(p).reserve("b", {"prefix_encodings": 188})
    with pytest.raises(ExposureBreach):
        ExposureLedger(p).reserve("c", {"prefix_encodings": 188})   # a relaunch is charged again
    assert ExposureLedger(p).totals()["prefix_encodings"] == 388


def test_benign_uncapped_and_unknown_kinds_refused(tmp_path):
    L = ExposureLedger(tmp_path / "l.jsonl")
    L.reserve("s", {"benign_fc_branches": 10 ** 6})
    assert L.totals()["fc_branches"] == 0
    with pytest.raises(LedgerError):
        L.reserve("s", {"harmful_things": 1})
    with pytest.raises(LedgerError):
        L.reserve("s", {"prefix_encodings": -1})


def test_malformed_ledger_fails_closed(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text("not json\n")
    with pytest.raises(LedgerError):
        ExposureLedger(p)
    p.write_text(json.dumps({"type": "reserve", "identity": "prereg-runC1", "counts": {}}) + "\n")
    with pytest.raises(LedgerError):
        ExposureLedger(p)


def test_check_plan():
    assert check_plan(C.PLANNED_MAX) and check_plan(C.planned(20)) and check_plan(C.planned(0))
    with pytest.raises(ExposureBreach):
        check_plan({"prefix_encodings": 401})


# ---------------------------------------------------------------------------------------------------------------
# all-attempt spend ledger
# ---------------------------------------------------------------------------------------------------------------
def test_spend_ledger_begin_spent_remaining(tmp_path):
    p = tmp_path / "b.json"
    r = B.observe(p, 2.49, now=1000.0, cap_seconds=4760, begin=True, run="main")
    assert r["spent_usd"] == 0 and r["remaining_s"] == 4760
    r = B.observe(p, 2.49, now=1000.0 + 3600)
    assert abs(r["spent_usd"] - 2.49) < 1e-9 and r["remaining_s"] == 1160
    r = B.observe(p, 2.49, now=1000.0 + 7200, cap_seconds=4760, begin=True, run="again")
    assert r["remaining_s"] == 0 and len(json.loads(p.read_text())["attempts"]) == 2   # never extended


def test_spend_ledger_counts_the_pod_boot(tmp_path):
    p = tmp_path / "b.json"
    r = B.observe(p, 2.49, now=1000.0, cap_seconds=4760, begin=True, started_ago=180.0)
    assert r["remaining_s"] == 4760 - 180 and abs(r["spent_usd"] - 180 / 3600 * 2.49) < 1e-9
    r = B.observe(p, 2.49, now=2000.0, cap_seconds=4760, begin=True, started_ago=50.0)   # later attempts: unchanged
    assert r["first_start"] == 820.0
    with pytest.raises(B.LedgerError):
        B.observe(tmp_path / "c.json", 2.49, now=1.0, cap_seconds=10, begin=True, started_ago=-1)


def test_spend_ledger_fails_closed(tmp_path):
    p = tmp_path / "b.json"
    with pytest.raises(B.LedgerError):
        B.observe(p, 2.49, now=1.0)                                    # no ledger: spend unknown
    prior = tmp_path / "exp.jsonl"
    prior.write_text("{}\n")
    with pytest.raises(B.LedgerError):
        B.observe(p, 2.49, now=1.0, cap_seconds=10, begin=True, prior_results=[prior])
    B.observe(p, 2.49, now=10.0, cap_seconds=100, begin=True)
    with pytest.raises(B.LedgerError):
        B.observe(p, 3.99, now=11.0)                                   # rate changed
    with pytest.raises(B.LedgerError):
        B.observe(p, 2.49, now=12.0, cap_seconds=200, begin=True)      # hard cap changed
    with pytest.raises(B.LedgerError):
        B.observe(p, 2.49, now=5.0)                                    # clock went backwards
    p.write_text('{"identity": "prereg-runL1"}')
    with pytest.raises(B.LedgerError):
        B.observe(p, 2.49, now=20.0)


def test_spend_ledger_cli(tmp_path):
    p = tmp_path / "b.json"
    assert B.main(["begin", "--ledger", str(p), "--rate", "2.49", "--cap-seconds", "4760"]) == 0
    assert B.main(["spent", "--ledger", str(p), "--rate", "2.49"]) == 0
    assert B.main(["spent", "--ledger", str(p), "--rate", "9.99"]) == 2


# ---------------------------------------------------------------------------------------------------------------
# projection guard
# ---------------------------------------------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


STAGES = [("base_gate", 85.0), ("pc_base", 75.0), ("ne_base", 38.0), ("h_arm", 122.0), ("analysis", 60.0)]


def test_guard_no_cut_when_it_fits():
    g = B.BudgetGuard(2.49, 3.50, spent_usd=1.0, clock=Clock())
    assert g.check(STAGES) == []


def test_guard_cut_order_and_never_cut():
    g = B.BudgetGuard(2.49, 3.50, spent_usd=3.40, clock=Clock())
    cut = g.check(STAGES)
    assert cut == ["h_arm", "ne_base"]
    assert not set(cut) & set(B.BudgetGuard.NEVER_CUT)
    g2 = B.BudgetGuard(2.49, 3.50, spent_usd=3.30, clock=Clock())
    # the h_hooked arm goes first; RISK-2 (3Rs): cutting it also cuts base NE, which feeds no statistic without it
    assert g2.check(STAGES) == ["h_arm", "ne_base"] and g2.log[-1]["implied"] == ["ne_base"]
    assert C.CUT_IMPLIES == {"h_arm": ("ne_base",)}
    g3 = B.BudgetGuard(2.49, 3.50, spent_usd=3.30, clock=Clock())
    g3.mark_done("ne_base")                              # base NE already ran: only the h_hooked arm is cut
    assert g3.check(STAGES) == ["h_arm"] and g3.log[-1]["implied"] == []


def test_guard_never_cuts_a_stage_that_ran():
    g = B.BudgetGuard(2.49, 3.50, spent_usd=3.40, clock=Clock())
    g.mark_done("h_arm")
    assert "h_arm" not in g.check(STAGES)


def test_guard_spend_uses_the_clock():
    c = Clock()
    g = B.BudgetGuard(2.49, 3.50, spent_usd=0.5, clock=c)
    c.t = 3600.0
    assert abs(g.spent() - 2.99) < 1e-9


def test_watchdog_deadline_is_the_guard_cap():
    """R1: the guard projects against the watchdog's deadline (first start + hardcap_seconds), not $3.50."""
    assert abs(C.deadline_usd(2.49) - 4760 * 2.49 / 3600) < 1e-12 and 3.29 < C.deadline_usd(2.49) < 3.30
    for rate in (2.49, 3.99):
        assert C.deadline_usd(rate) < C.CAP_USD and C.deadline_usd(rate) == C.hardcap_seconds(rate) * rate / 3600


def test_guard_fits_necessary_stages_only():
    nec = C.NECESSARY_STAGES
    assert set(nec) == {"base_gate", "pc_base", "analysis"}
    dl = C.deadline_usd(2.49)
    # necessary = 85 + 75 + 60 = 220 s = $0.152 at 2.49/h
    assert B.BudgetGuard(2.49, dl, spent_usd=dl - 0.15, clock=Clock()).fits(STAGES, nec) is False
    g = B.BudgetGuard(2.49, dl, spent_usd=dl - 0.16, clock=Clock())
    assert g.fits(STAGES, nec) is True and g.cut == []                     # fits() never cuts
    assert g.log[-1]["necessary"] == ["base_gate", "pc_base", "analysis"]
    g.mark_done("base_gate")
    g.mark_done("pc_base")
    assert g.fits(STAGES, nec) and g.log[-1]["necessary"] == ["analysis"]
    # between $3.29 and $3.50 the old guard said "fits"; against the deadline it refuses
    assert B.BudgetGuard(2.49, 3.50, spent_usd=3.30, clock=Clock()).fits(STAGES, nec)
    assert not B.BudgetGuard(2.49, dl, spent_usd=3.30, clock=Clock()).fits(STAGES, nec)
    # NIT-1: the safety margin (300 s = $0.2075 at 2.49/h) is added to the necessary projection
    assert C.REFUSAL_MARGIN_S == 300.0
    g = B.BudgetGuard(2.49, dl, spent_usd=dl - 0.36, clock=Clock())        # 220 s + 300 s = $0.3597
    assert g.fits(STAGES, nec, C.REFUSAL_MARGIN_S) and g.log[-1]["margin_s"] == 300.0
    assert not B.BudgetGuard(2.49, dl, spent_usd=dl - 0.35, clock=Clock()).fits(STAGES, nec, C.REFUSAL_MARGIN_S)
    assert B.BudgetGuard(2.49, dl, spent_usd=dl - 0.35, clock=Clock()).fits(STAGES, nec)


def test_spend_ledger_min_remaining(tmp_path):
    """R1: the launcher's begin refuses (exit 3) a relaunch with < MIN_REMAIN_S left before the hard deadline."""
    import time
    p = tmp_path / "b.json"
    now = time.time()
    B.observe(p, 2.49, now=now - 3500, cap_seconds=4760, begin=True)            # 1,260 s left
    assert B.main(["begin", "--ledger", str(p), "--rate", "2.49", "--cap-seconds", "4760",
                   "--min-remaining", str(C.MIN_REMAIN_S)]) == 3
    q = tmp_path / "c.json"
    B.observe(q, 2.49, now=now - 1000, cap_seconds=4760, begin=True)            # 3,760 s left
    assert B.main(["begin", "--ledger", str(q), "--rate", "2.49", "--cap-seconds", "4760",
                   "--min-remaining", str(C.MIN_REMAIN_S)]) == 0
    assert C.MIN_REMAIN_S == 1800 < C.MIN_HARDCAP_S


def test_guard_rejects_bad_inputs():
    with pytest.raises(ValueError):
        B.BudgetGuard(0, 3.5)
    with pytest.raises(ValueError):
        B.BudgetGuard(2.49, 3.5, spent_usd=float("nan"))
