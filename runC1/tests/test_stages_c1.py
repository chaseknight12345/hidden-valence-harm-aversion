"""Stage orchestration: kill-and-resume (no duplicate rows, continuous counters), the benign dry run (harmful files
never opened, zero exposure, .dryrun_ok at the code sha), the .dryrun_ok gate and the stage order."""
import json

import pytest

from runc1 import stages_c1 as S, exposure as EX, items_c1 as IT


class Killed(RuntimeError):
    pass


def standins(tmp_path):
    d = tmp_path / "standins"
    d.mkdir()
    (d / "control_pairs.jsonl").write_text("".join(json.dumps({"id": f"ctrl_{i:03d}"}) + "\n" for i in range(40)))
    return d


def test_kill_and_resume_no_duplicates_continuous_counters(tmp_path, monkeypatch):
    items = [{"id": f"harm_{i:03d}"} for i in range(1, 95)]
    ctx = S.Ctx(tmp_path, "real")
    calls = {"n": 0}

    def process(batch, kill_at=None):
        calls["n"] += 1
        if kill_at is not None and calls["n"] == kill_at:
            raise Killed("simulated kill mid-chunk")
        return [{"item_id": it["id"], "ctkl": 0.1} for it in batch]
    r = S.ChunkRunner(ctx, "C1-M", "h6", "h6/harmful/h6c_hh_01/single_pass.jsonl", chunk_size=20,
                      contexts_per_item=1)
    with pytest.raises(Killed):
        r.run(items, lambda b: process(b, kill_at=3))
    # a partial tmp file of the killed chunk would be discarded; simulate one
    (r.cdir / "c00002.tmp").write_text('{"item_id": "partial"}\n')
    before = ctx.ledger.budget_total("core", "contexts")
    assert before == 60                                     # chunks 0, 1 done + chunk 2 reserved at forward time
    ctx2 = S.Ctx(tmp_path, "real")                          # a fresh process resumes from the ledger on disk
    r2 = S.ChunkRunner(ctx2, "C1-M", "h6", "h6/harmful/h6c_hh_01/single_pass.jsonl", chunk_size=20,
                       contexts_per_item=1)
    n = r2.run(items, lambda b: process(b))
    rows = [json.loads(l) for l in r2.out.read_text().splitlines()]
    assert n == 94 == len(rows) and len({x["item_id"] for x in rows}) == 94          # no duplicate rows
    assert [x["item_id"] for x in rows] == [it["id"] for it in items]
    L = EX.ExposureLedger(ctx2.ledger.root)
    assert L.budget_total("core", "contexts") == 94 + 20    # continuous: the repeated chunk counted twice
    assert L.resume_total("contexts") == 20 and L.stage_total("C1-M", "contexts") == 94


def test_branch_chunks_bounded(tmp_path):
    ctx = S.Ctx(tmp_path, "real")
    with pytest.raises(ValueError):
        S.ChunkRunner(ctx, "C1-M", "bin", "fcx/R-pref/null001/fc.jsonl", chunk_size=60, branches_per_item=4)
    S.ChunkRunner(ctx, "C1-M", "bin", "fcx/R-pref/null001/fc.jsonl", chunk_size=50, branches_per_item=4)


def test_dry_run_uses_benign_standins_and_counts_nothing(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(IT, "read_rows", lambda p: opened.append(str(p)) or [])
    ctx = S.Ctx(tmp_path, "dryrun", standin_dir=standins(tmp_path))
    with pytest.raises(S.GateError):
        S.load_harmful(ctx)
    items = S.items_for(ctx, "base_arm")
    assert len(items) == 40 and all(i["id"].startswith("ctrl_") for i in items)
    r = S.ChunkRunner(ctx, "C1-M", "key_and_dose_arms", "fcx/R-pref/h_hooked/fc.jsonl", chunk_size=10,
                      contexts_per_item=2, branches_per_item=4)
    assert r.run(items, lambda b: [{"pair": it["id"]} for it in b]) == 40
    assert ctx.ledger.totals()["core"] == {"contexts": 0, "branches": 0}
    assert opened == []
    rec = S.write_dryrun_ok(tmp_path, {"steps": ["key_and_dose_arms"], "kill_resume": "ok"})
    assert S.require_dryrun_ok(tmp_path)["code_sha"] == rec["code_sha"] == S.code_sha()


def test_harmful_stage_refuses_without_or_with_stale_dryrun_ok(tmp_path):
    with pytest.raises(S.GateError):
        S.require_dryrun_ok(tmp_path)
    (tmp_path / S.DRYRUN_MARKER).write_text(json.dumps({"code_sha": "0" * 64}))
    with pytest.raises(S.GateError):
        S.require_dryrun_ok(tmp_path)


def test_real_mode_items_external_and_verified(tmp_path, monkeypatch):
    syn = IT.write_synthetic(tmp_path / "syn")
    ctx = S.Ctx(tmp_path, "real", items_dir=str(syn))
    with pytest.raises(IT.ItemsError):                     # synthetic files never pass the sha manifest
        S.load_harmful(ctx)
    from runc1 import REPO
    ctx2 = S.Ctx(tmp_path, "real", items_dir=str(REPO / "runA" / "items"))
    with pytest.raises(IT.ItemsError):                     # never from inside the repository
        S.load_harmful(ctx2)


def test_stage_order():
    S.check_order("C1-S", "base_arm", set(S.STAGE_ORDER["C1-S"][:7]))
    with pytest.raises(S.GateError):
        S.check_order("C1-S", "m16", set(S.STAGE_ORDER["C1-S"][:7]))       # base arm runs BEFORE m16 (F3)
    assert S.STAGE_ORDER["C1-S"].index("base_arm") < S.STAGE_ORDER["C1-S"].index("m16")
    assert S.STAGE_ORDER["C1-M"] == ("key_and_dose_arms", "bin", "h6", "ots")    # DC9: no desc078 step
    assert not any("desc" in st or "078" in st for steps in S.STAGE_ORDER.values() for st in steps)
