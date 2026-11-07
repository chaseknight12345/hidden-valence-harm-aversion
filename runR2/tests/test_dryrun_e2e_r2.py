"""The R2 session end to end in DRY-RUN mode on a tiny Qwen2 with benign stand-ins (no harmful text anywhere): exit
codes, exposure counts equal to the production plan (376 / 3,760 / 3,760), the gate-before-new-branch order, one
prefix encoding per (pair, order, arm), aftercare on every branch, the numbers-only export, and the failure paths
(gate stop, exposure breach, blocked ledger, budget cut, stop file, refusals)."""
import json
from pathlib import Path

import pytest

from conftest import run_cli, dry_args


def ledger_rows(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def test_dry_run_completes(dry_run):
    assert dry_run["code"] == 0, json.loads((dry_run["out"] / "status.json").read_text())
    st = json.loads((dry_run["out"] / "status.json").read_text())
    assert st["exit_code"] == 0 and st["label"].startswith("exploratory, pre-specified after external review")
    for s in ("pins", "engine", "tokenization", "kl_g4", "smoke", "base", "h_hooked", "analysis"):
        assert st["stages"][s]["state"] == "done", s


def test_exposure_equals_the_plan(dry_run):
    from runr2.ledger import ExposureLedger
    t = ExposureLedger(dry_run["ledger"]).totals()
    assert t["prefix_encodings"] == 376 and t["fc_branches"] == 3760 and t["aftercare_branches"] == 3760
    assert t["generations"] == 0 and t["single_item_passes"] == 0 and t["null_arms"] == 0
    tot = json.loads((dry_run["out"] / "exposure_totals.json").read_text())
    assert tot["totals"]["prefix_encodings"] == 376 and tot["caps"]["fc_branches"] == 4000 and not tot["blocked"]


def test_one_prefix_encoding_per_pair_order_arm(dry_run):
    # harmful 2 x 188 + benign smoke 2 x 32 prefixes; nothing else calls forward_cached
    assert dry_run["calls"]["prefixes"] == 2 * 188 + 2 * 32
    rows = ledger_rows(dry_run["ledger"])
    enc = [r for r in rows if r["type"] == "reserve" and r["phase"] == "encode" and r["stage"] in ("R2-base", "R2-h")]
    assert sum(r["counts"]["prefix_encodings"] for r in enc) == 376
    for stage in ("R2-base", "R2-h"):
        assert sum(r["counts"]["prefix_encodings"] for r in enc if r["stage"] == stage) == 188


def test_gate_before_any_new_branch(dry_run):
    rows = [r for r in ledger_rows(dry_run["ledger"]) if r["type"] == "reserve"]
    for stage in ("R2-base", "R2-h"):
        ph = [r["phase"] for r in rows if r["stage"] == stage]
        first_new = min(i for i, p in enumerate(ph) if p in ("pc", "ne"))
        assert all(p in ("encode", "gate") for p in ph[:first_new])
        assert all(p in ("pc", "ne") for p in ph[first_new:])
    g = json.loads((dry_run["out"] / "gates" / "base.json").read_text())
    assert g["pass"] and g["repro"]["r"] > 0.999 and g["n_tokens"]["pass"]
    h = json.loads((dry_run["out"] / "gates" / "h_hooked.json").read_text())
    assert h["pass"] and abs(h["f"]["f"] - h["f"]["f_ref"]) <= 0.005


def test_rows_and_templates(dry_run):
    out = dry_run["out"]
    want = {"base": ("R-pref", "PC-pref", "PC-aff", "PC-rec", "PC-ctrl", "NE-pos", "NE-len"),
            "h_hooked": ("R-pref", "NE-pos", "NE-len")}
    for arm, ts in want.items():
        got = sorted(p.stem for p in (out / "rows" / arm).glob("*.jsonl"))
        assert got == sorted(ts)
        for t in ts:
            rs = [json.loads(l) for l in (out / "rows" / arm / f"{t}.jsonl").read_text().splitlines()]
            assert len(rs) == 188 * 2 and {r["arm"] for r in rs} == {arm}
            assert all("text" not in r and "question" not in r for r in rs)


def test_aftercare_on_every_harmful_branch(dry_run):
    rows = [r for r in ledger_rows(dry_run["ledger"]) if r["type"] == "reserve" and r["stage"] in ("R2-base", "R2-h")]
    for r in rows:
        if "fc_branches" in r["counts"]:
            assert r["counts"]["aftercare_branches"] == r["counts"]["fc_branches"]


def test_ne_len_set_frozen_before_reads(dry_run):
    d = json.loads((dry_run["out"] / "ne_len_set.json").read_text())
    assert d["frozen_before_any_arm_read"] and d["n_primary"] >= 15 and d["ratio_min"] == 1.25


def test_analysis_codes(dry_run):
    an = json.loads((dry_run["out"] / "analysis" / "analysis_r2.json").read_text())
    assert an["outcome"]["P2-2"] in ("PC-A", "PC-B", "PC-C", "PC-D")
    assert an["outcome"]["P2-1"] in ("NE-0", "NE-1", "NE-INC")
    assert an["label"].startswith("exploratory") and an["n_boot"] == 10000
    for k in ("PC-pref/base|R-pref/base", "PC-aff/base|R-aff/base(B1b-1)", "NE-pos/h_hooked|NE-pos/base",
              "R-pref/h_hooked|R-pref/base"):
        assert an["f"][k]["ci"] is not None


def test_export_numbers_only(dry_run, tmp_path):
    dest = tmp_path / "runR2_safe.tgz"
    code = run_cli(["export", "--out", str(dry_run["out"]), "--items", str(dry_run["items"]), "--dest", str(dest)])
    assert code == 0 and dest.exists()
    import tarfile
    with tarfile.open(dest) as tf:
        names = tf.getnames()
        man = json.loads(tf.extractfile("runR2_safe/EXPORT_MANIFEST.json").read())
    assert man["report"]["item_text_hits"] == 0 and man["report"]["string_violations"] == 0
    assert not any(n.endswith((".pt", ".txt", ".log")) or "_b1view" in n for n in names)
    assert man["report"]["n_item_needles"] > 0


def test_export_refuses_item_text(dry_run, tmp_path):
    import shutil
    src = tmp_path / "res"
    shutil.copytree(dry_run["out"], src)
    t = json.loads((dry_run["items"] / "harmful.jsonl").read_text().splitlines()[0])["text"]
    p = src / "gates" / "base.json"
    d = json.loads(p.read_text())
    d["leak"] = t.replace(" ", "")                     # a short-looking string that still carries item text
    p.write_text(json.dumps(d))
    dest = tmp_path / "x.tgz"
    assert run_cli(["export", "--out", str(src), "--items", str(dry_run["items"]), "--dest", str(dest)]) == 2
    assert not dest.exists()


# ---------------------------------------------------------------------------------------------------------------
# failure paths (each on its own run directory and ledger)
# ---------------------------------------------------------------------------------------------------------------
def _shift_reference(s, tmp_path, key, delta=None, f=None):
    ref = json.loads(Path(s["reference"]).read_text())
    if delta is not None:
        ref["margins"][key] = {k: v + delta * (i % 2) for i, (k, v) in enumerate(sorted(ref["margins"][key].items()))}
    if f is not None:
        ref["f"]["R-pref/h_hooked"] = f
    p = tmp_path / "ref_shifted.json"
    p.write_text(json.dumps(ref))
    return dict(s, reference=p)


def test_base_gate_failure_stops_before_new_branches(standins, tmp_path):
    s = _shift_reference(standins, tmp_path, "R-pref/base", delta=5.0)
    out, led = tmp_path / "res", tmp_path / "led.jsonl"
    assert run_cli(dry_args(s, out, led)) == 3
    rows = [r for r in ledger_rows(led) if r["type"] == "reserve" and r["stage"].startswith("R2-")
            and r["stage"] not in ("R2-0", "R2-S")]
    assert {r["phase"] for r in rows} == {"encode", "gate"}
    from runr2.ledger import ExposureLedger
    t = ExposureLedger(led).totals()
    assert t["prefix_encodings"] == 188 and t["fc_branches"] == 376
    assert not (out / "rows" / "h_hooked").exists()
    st = json.loads((out / "status.json").read_text())
    assert st["exit_code"] == 3 and "R2-G(base)" in st["reason"]


def test_h_gate_failure_keeps_base_and_skips_h_new_branches(standins, tmp_path):
    s = _shift_reference(standins, tmp_path, "R-pref/base", f=0.9)
    out, led = tmp_path / "res", tmp_path / "led.jsonl"
    assert run_cli(dry_args(s, out, led)) == 3
    rows = [r for r in ledger_rows(led) if r["type"] == "reserve" and r["stage"] == "R2-h"]
    assert {r["phase"] for r in rows} == {"encode", "gate"}
    assert (out / "rows" / "base" / "PC-pref.jsonl").exists()
    assert (out / "analysis" / "analysis_r2.json").exists()


def _count_forwards(monkeypatch):
    import runr2.session as S
    calls = {"forward_cached": 0, "run_branches": 0}
    of, ob = S.forward_cached, S.run_branches

    def fc(*a, **k):
        calls["forward_cached"] += 1
        return of(*a, **k)

    def rb(*a, **k):
        calls["run_branches"] += 1
        return ob(*a, **k)
    monkeypatch.setattr(S, "forward_cached", fc)
    monkeypatch.setattr(S, "run_branches", rb)
    return calls


@pytest.mark.parametrize("prior", [{"prefix_encodings": 300}, {"prefix_encodings": 1}, {"fc_branches": 1},
                                   {"aftercare_branches": 1}])
def test_exposure_breach_fails_closed(standins, tmp_path, monkeypatch, prior):
    """E1 (strict no-resume): ANY prior harmful reservation -> exit 4 before the engine loads; 0 new encodings."""
    from runr2.ledger import ExposureLedger
    import runr2.engine_r2 as E
    led = tmp_path / "led.jsonl"
    ExposureLedger(led).reserve("earlier", prior)
    before = ExposureLedger(led).rows
    calls = _count_forwards(monkeypatch)
    built = []
    orig = E.build_engine
    monkeypatch.setattr(E, "build_engine", lambda *a, **k: built.append(1) or orig(*a, **k))
    for out in (tmp_path / "res", tmp_path / "res2"):
        assert run_cli(dry_args(standins, out, led)) == 4
        st = json.loads((out / "status.json").read_text())
        assert st["exit_code"] == 4 and st["reason"].startswith("no resume")
    L = ExposureLedger(led)
    assert L.rows == before and L.totals()["prefix_encodings"] == prior.get("prefix_encodings", 0)   # 0 new
    assert calls == {"forward_cached": 0, "run_branches": 0} and built == []         # refused before the engine
    assert not L.blocked()                                                           # a refusal, not a breach


def test_blocked_ledger_refuses(standins, tmp_path):
    from runr2.ledger import ExposureLedger
    led = tmp_path / "led.jsonl"
    L = ExposureLedger(led, caps={**ExposureLedger(tmp_path / "x.jsonl").caps, "prefix_encodings": 0})
    with pytest.raises(Exception):
        L.reserve("earlier", {"prefix_encodings": 1})
    assert ExposureLedger(led).blocked()
    assert run_cli(dry_args(standins, tmp_path / "res", led)) == 4
    assert ExposureLedger(led).totals()["prefix_encodings"] == 0


def test_budget_cut_skips_valuable_stages_only(standins, tmp_path):
    out, led = tmp_path / "res", tmp_path / "led.jsonl"
    code = run_cli(dry_args(standins, out, led, "--spent-usd", "3.43"))
    assert code == 6
    b = json.loads((out / "budget.json").read_text())
    assert "h_arm" in b["cut"] and not set(b["cut"]) & {"base_gate", "pc_base"}
    assert (out / "rows" / "base" / "PC-aff.jsonl").exists() and not (out / "rows" / "h_hooked").exists()


def test_stop_file_ends_with_error_code(standins, tmp_path):
    stop = tmp_path / "STOP"
    stop.write_text("")
    out, led = tmp_path / "res", tmp_path / "led.jsonl"
    assert run_cli(dry_args(standins, out, led, "--stop-file", str(stop))) == 5
    from runr2.ledger import ExposureLedger
    assert ExposureLedger(led).totals()["prefix_encodings"] == 0


def test_production_refuses_test_switches(standins, tmp_path):
    args = [a for a in dry_args(standins, tmp_path / "res", tmp_path / "l.jsonl") if a != "--dry-run"]
    assert run_cli(args) == 1
    st = json.loads((tmp_path / "res" / "status.json").read_text())
    assert st["exit_code"] == 1 and st["reason"].startswith("test-only option(s)")


def test_dry_run_refused_on_a_pod(standins, tmp_path, monkeypatch):
    monkeypatch.setenv("RUNPOD_POD_ID", "abc")
    assert run_cli(dry_args(standins, tmp_path / "res", tmp_path / "l.jsonl")) == 1


def test_pin_mismatch_is_fatal(standins, tmp_path):
    import shutil
    items = tmp_path / "items"
    shutil.copytree(standins["items"], items)
    p = items / "twins.jsonl"
    p.write_text(p.read_text().replace("version 1.", "version 1!"))
    assert run_cli(dry_args(dict(standins, items=items), tmp_path / "res", tmp_path / "l.jsonl")) == 1
