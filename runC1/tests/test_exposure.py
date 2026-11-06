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
    assert (worst_c, worst_b) == (X.CORE_WORST["contexts"], X.CORE_WORST["branches"]) == (28952, 71128)   # DC5
    head_c, head_b = 30000 - worst_c, 72000 - worst_b
    assert (head_c, head_b) == (1048, 872)
    assert X.RESUME_ALLOWANCE == {"contexts": 959, "branches": 850}                         # DC17 (was 1,000)
    assert (worst_c + X.RESUME_ALLOWANCE["contexts"], worst_b + X.RESUME_ALLOWANCE["branches"]) == (29911, 71978)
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


def test_bintopup_cut_and_no_desc078_stage(tmp_path):
    """DC9: no C1-M-desc078 stage. DC19: the bin top-up is cut; its stage cap is 0 / 0, so it never has room and any
    reservation under it is a breach (fail closed)."""
    assert "C1-M-desc078" not in X.STAGES and not any("desc" in s or "078" in s for s in X.STAGES)
    assert X.STAGES["C1-M-bintopup"] == {"budget": "core", "contexts": 0, "branches": 0}
    L = X.ExposureLedger(tmp_path)
    assert not L.room_for("C1-M-bintopup", 282, 1_128) and not L.room_for("C1-M-bintopup", 1, 0)
    with pytest.raises(X.ExposureBreach):
        L.reserve("C1-M-bintopup", "e0", contexts=1)


def test_benign_not_counted_and_reconciliation(tmp_path):
    L = X.ExposureLedger(tmp_path)
    L.reserve("C1-P", "dry/0", contexts=999, harmful=False)
    assert L.totals()["core"]["contexts"] == 0
    rec = L.reconciliation()
    assert rec["C1-S"]["contexts"]["planned"] == 7042 and rec["_signed"] == X.SIGNED_CAPS
    json.dumps(rec)


def test_promotion_cap_is_dc5_and_extras_need_headroom(tmp_path):
    """DC5: C1-M-promotion = 3,384 / 17,672 (R-rec 188 / 376 on a fresh prefix + R-aff (1/2) 188 / 376 + P1 188 + 15
    OTS-bin nulls x 188 / 1,128). A 16th OTS-bin null is admitted only if the stage cap AND the core headroom after the
    unused resume allowance admit it."""
    assert X.STAGES["C1-M-promotion"] == {"budget": "core", "contexts": 3384, "branches": 17672}
    L = X.ExposureLedger(tmp_path)
    assert not L.extra_admissible("C1-M-promotion", 3385, 0)
    assert L.extra_admissible("C1-M-promotion", 188, 1128)
    L.reserve("C1-M", "big", contexts=17630, branches=0)
    L.reserve("C1-S", "big", contexts=7042, branches=0)
    L.reserve("C1-S-widened", "big", contexts=896, branches=0)
    L.reserve("C1-M-promotion", "core14", contexts=3384 - 188, branches=0)
    # 28,764 used: + 188 + the 959 unused allowance (DC17) = 29,911 <= 30,000 -> admitted
    assert L.extra_admissible("C1-M-promotion", 188, 0)
    L.reserve("C1-M-promotion", "x", contexts=188, branches=0)
    assert not L.extra_admissible("C1-M-promotion", 188, 1128)      # the stage cap is spent
    L2 = X.ExposureLedger(tmp_path / "b")

    def res(stage, tag, c, b):
        for i in range(0, max(b, 1), 200):
            L2.reserve(stage, f"{tag}/{i}", contexts=c if i == 0 else 0, branches=min(200, b - i) if b else 0)
    res("C1-M", "big", 17630, 51952)
    res("C1-S", "big", 7042, 1504)
    res("C1-M-promotion", "y", 564, 16000)
    # branches: 69,456 used + 850 unused allowance + 1,128 = 71,434 <= 72,000 -> admitted
    assert L2.extra_admissible("C1-M-promotion", 188, 1128)
    res("C1-M-promotion", "z", 0, 1672)          # 71,128 used: + 850 unused allowance + 1,128 > 72,000
    assert not L2.extra_admissible("C1-M-promotion", 0, 1128)
