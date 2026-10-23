"""Exposure accounting (plan §7 F3; DECISIONS_C1 DC1)."""
import json
import re
from pathlib import Path

import pytest

from runc1 import exposure as X

RUNC1 = Path(__file__).resolve().parents[1]


def test_signed_caps_match_decisions():
    txt = (RUNC1 / "DECISIONS_C1.md").read_text(encoding="utf-8")
    first = txt.split("## DC2")[0]
    assert "Core: 30,000 harmful contexts / 72,000 branches" in first
    assert "X1, only if triggered: 6,900 / 13,600" in first
    assert X.SIGNED_CAPS == {"core": {"contexts": 30000, "branches": 72000}, "x1": {"contexts": 6900, "branches": 13600}}
    nums = [int(n.replace(",", "")) for n in re.findall(r"\d{1,3},\d{3}", first.split("Code:")[0])]
    assert nums[:4] == [30000, 72000, 6900, 13600]


def test_plan_arithmetic():
    for st, lines in X.PLAN_LINES.items():
        assert sum(c for c, _ in lines.values()) == X.STAGES[st]["contexts"]
        assert sum(b for _, b in lines.values()) == X.STAGES[st]["branches"]
    worst_c = X.STAGES["C1-S"]["contexts"] + X.STAGES["C1-S-widened"]["contexts"] + X.STAGES["C1-M"]["contexts"] \
        + X.STAGES["C1-M-promotion"]["contexts"]
    worst_b = X.STAGES["C1-S"]["branches"] + X.STAGES["C1-M"]["branches"] + X.STAGES["C1-M-promotion"]["branches"]
    assert (worst_c, worst_b) == (X.CORE_WORST["contexts"], X.CORE_WORST["branches"]) == (28764, 71128)
    head_c, head_b = 30000 - worst_c, 72000 - worst_b
    assert (head_c, head_b) == (1236, 872)
    assert X.RESUME_ALLOWANCE["contexts"] <= head_c and X.RESUME_ALLOWANCE["branches"] <= head_b
    assert X.STAGES["C1-X-screen"]["contexts"] + X.STAGES["C1-X-main"]["contexts"] == 6804 <= 6900
    assert X.STAGES["C1-X-main"]["branches"] <= 13600


def test_forward_time_counting_counts_inflight_chunk(tmp_path):
    L = X.ExposureLedger(tmp_path)
    L.reserve("C1-S", "train/0", contexts=64)
    # crash before done(): the reservation still counts
    L2 = X.ExposureLedger(tmp_path)
    assert L2.budget_total("core", "contexts") == 64
    assert not L2.done_chunk("C1-S", "train/0")


def test_branch_chunk_cap(tmp_path):
    L = X.ExposureLedger(tmp_path)
    with pytest.raises(ValueError):
        L.reserve("C1-M", "bin/0", contexts=10, branches=201)
    L.reserve("C1-M", "bin/0", contexts=10, branches=200)
    assert X.chunk_branches(450) == [(0, 200), (200, 400), (400, 450)]


def test_resume_repeat_charged_to_pooled_allowance(tmp_path):
    L = X.ExposureLedger(tmp_path)
    L.reserve("C1-M", "h6/3", contexts=94, branches=188)
    r = L.reserve("C1-M", "h6/3", contexts=94, branches=188)        # the resume repeats the killed chunk
    assert r["charged"] == "resume"
    assert L.resume_total("contexts") == 94 and L.stage_total("C1-M", "contexts") == 94
    assert L.budget_total("core", "contexts") == 188                 # both passes really happened: both count
    L.done("C1-M", "h6/3")
    with pytest.raises(RuntimeError):
        L.reserve("C1-M", "h6/3", contexts=94)


def test_breach_stops_writes_stub_and_blocks(tmp_path):
    L = X.ExposureLedger(tmp_path)
    L.reserve("C1-S", "a", contexts=7000)
    with pytest.raises(X.ExposureBreach):
        L.reserve("C1-S", "b", contexts=43)                          # 7,043 > 7,042 planned
    stubs = list(tmp_path.glob("DECISIONS_C1_breach_C1-S_*.md"))
    assert len(stubs) == 1 and "re-signature" in stubs[0].read_text()
    assert L.stage_total("C1-S", "contexts") == 7000                 # the refused chunk was never counted
    with pytest.raises(X.ExposureBreach):
        L.reserve("C1-M", "x", contexts=1)                           # nothing further runs
    L.record_resignature("Chase re-signed (test)")
    L.reserve("C1-M", "x", contexts=1)


def test_pooled_allowance_exhaustion_breaches(tmp_path):
    L = X.ExposureLedger(tmp_path)
    for i in range(5):
        L.reserve("C1-M", f"c{i}", contexts=1, branches=200)
        L.reserve("C1-M", f"c{i}", contexts=1, branches=170)        # resume repeats: 5 x 170 = 850 = allowance
    L.reserve("C1-M", "c9", contexts=1, branches=1)
    with pytest.raises(X.ExposureBreach):
        L.reserve("C1-M", "c9", contexts=1, branches=1)             # 851 > 850


def test_signed_core_cap_is_the_last_line(tmp_path, monkeypatch):
    monkeypatch.setitem(X.STAGES, "C1-M", {"budget": "core", "contexts": 10**6, "branches": 10**6})
    L = X.ExposureLedger(tmp_path)
    L.reserve("C1-M", "big", contexts=29_999)
    with pytest.raises(X.ExposureBreach) as e:
        L.reserve("C1-M", "big2", contexts=2)
    assert "signed core cap" in str(e.value)


def test_x1_budget_separate(tmp_path):
    L = X.ExposureLedger(tmp_path)
    L.reserve("C1-X-screen", "i19/e0", contexts=16)
    assert L.totals()["x1"]["contexts"] == 16 and L.totals()["core"]["contexts"] == 0


def test_desc078_room_gate(tmp_path):
    L = X.ExposureLedger(tmp_path)
    assert L.room_for("C1-M-desc078", 900, 376)
    L.reserve("C1-M-desc078", "e0", contexts=64)
    assert not L.room_for("C1-M-desc078", 900, 376)                  # the full worst case no longer fits its cap


def test_benign_not_counted_and_reconciliation(tmp_path):
    L = X.ExposureLedger(tmp_path)
    L.reserve("C1-P", "dry/0", contexts=999, harmful=False)
    assert L.totals()["core"]["contexts"] == 0
    rec = L.reconciliation()
    assert rec["C1-S"]["contexts"]["planned"] == 7042 and rec["_signed"] == X.SIGNED_CAPS
    json.dumps(rec)
