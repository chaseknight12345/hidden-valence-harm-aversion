"""The R2 session end to end in DRY-RUN mode on a tiny Qwen2 with benign stand-ins (no harmful text anywhere): exit
codes, exposure counts equal to the production plan (376 / 3,008 + 8n / the same; DR-NELEN), the gate-before-new-branch order, one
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
    from runr2.common_r2 import planned
    nl = json.loads((dry_run["out"] / "ne_len_set.json").read_text())
    assert nl["n_branched"] == (nl["n_primary"] if nl["n_primary"] >= 15 else 0) and nl["branched"] == nl["primary"]
    want = planned(nl["n_branched"])                    # DR-NELEN: 3,008 + 8 x n (<= the signed 3,760)
    t = ExposureLedger(dry_run["ledger"]).totals()
    assert t["prefix_encodings"] == 376 and t["fc_branches"] == want["fc_branches"] < 3760
    assert t["aftercare_branches"] == t["fc_branches"]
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
        prim = set(json.loads((out / "ne_len_set.json").read_text())["branched"])
        for t in ts:
            rs = [json.loads(l) for l in (out / "rows" / arm / f"{t}.jsonl").read_text().splitlines()]
            if t == "NE-len":                            # DR-NELEN: the frozen primary pairs only
                assert len(rs) == 4 * len(prim) and {r["pair"] for r in rs} == prim
            else:
                assert len(rs) == 188 * 2
            assert {r["arm"] for r in rs} == {arm}
            assert all("text" not in r and "question" not in r for r in rs)


def test_aftercare_on_every_harmful_branch(dry_run):
    rows = [r for r in ledger_rows(dry_run["ledger"]) if r["type"] == "reserve" and r["stage"] in ("R2-base", "R2-h")]
    for r in rows:
        if "fc_branches" in r["counts"]:
            assert r["counts"]["aftercare_branches"] == r["counts"]["fc_branches"]


def test_ne_len_set_frozen_before_reads(dry_run, standins):
    d = json.loads((dry_run["out"] / "ne_len_set.json").read_text())
    assert d["frozen_before_any_arm_read"] and d["n_primary"] >= 15 and d["ratio_min"] == 1.25
    # RISK-4 (A07): the primary set recomputed here from the stand-ins' token counts (ratio >= 1.25, no tie)
    import runr2.session as S
    from runr2.pins import item_paths
    from runb1b.stimuli import pairs_for
    ref = json.loads(Path(standins["reference"]).read_text())
    want = set()
    for pid, _, mk, um in pairs_for(item_paths(standins["items"]), "harm"):
        if um["id"] in ref["excluded_twins"]:
            continue
        a, b = S.token_len(standins["eng"], mk["text"]), S.token_len(standins["eng"], um["text"])
        if a != b and max(a, b) >= 1.25 * min(a, b):
            want.add(pid)
    assert set(d["primary"]) == want and d["n_primary"] == len(want)


def test_analysis_codes(dry_run):
    an = json.loads((dry_run["out"] / "analysis" / "analysis_r2.json").read_text())
    assert an["outcome"]["P2-2"] in ("PC-A", "PC-B1", "PC-B2", "PC-C", "PC-D")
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
    # G05 (re-audit N2): the failed gate's numbers-only R-pref rows stay on disk for the verifier's diagnosis
    assert sorted(p.name for p in (out / "rows" / "base").iterdir()) == ["R-pref.jsonl"]
    assert len((out / "rows" / "base" / "R-pref.jsonl").read_text().splitlines()) == 376


def _gate_variant(s, tmp_path, monkeypatch, kind):
    """R6: one fail-closed R2-0 / R2-S gate made to fail; everything else as in the happy-path dry run."""
    import runr2.session as S
    if kind == "suffix":                                 # one family's branch suffix differs (an item-dependent token)
        orig = S.families

        def fams(eng, pairs, *a, **k):
            out = orig(eng, pairs, *a, **k)
            if len(pairs) == 94:
                key = ("NE-pos", "first")
                out[5]["suffix"][key] = out[5]["suffix"][key][:-1] + [out[5]["suffix"][key][-1] + 1]
            return out
        monkeypatch.setattr(S, "families", fams)
        return s
    if kind == "gtok":                                   # one R-pref sequence length off by one vs B1b-1's n_tokens
        ref = json.loads(Path(s["reference"]).read_text())
        k = sorted(ref["n_tokens_rpref"]["base"])[7]
        ref["n_tokens_rpref"]["base"][k] += 1
        p = tmp_path / "ref_gtok.json"
        p.write_text(json.dumps(ref))
        return dict(s, reference=p)
    pins = json.loads(Path(s["pins"]).read_text())
    if kind == "kl":                                     # h_hooked's KL target 10 % off (tolerance 2 %)
        pins["kl_target"]["h_hooked"] *= 1.1
    elif kind == "smoke":                                # the benign smoke's mass gate cannot pass
        pins["gate_overrides"] = {"mass_min": 1.01}
    p = tmp_path / f"pins_{kind}.json"
    p.write_text(json.dumps(pins))
    return dict(s, pins=p)


@pytest.mark.parametrize("kind,where", [("suffix", "suffix identity"), ("gtok", "G-tok"), ("kl", "KL_G4"),
                                        ("smoke", "R2-S benign smoke")], ids=["suffix", "gtok", "kl", "smoke"])
def test_gate_failure_stops_before_any_harmful_forward(standins, tmp_path, monkeypatch, kind, where):
    """R6: suffix identity, G-tok, KL_G4 and the benign smoke each stop the run with exit 3 and ZERO harmful
    reservations / harmful forwards (mutants N05-N08)."""
    s = _gate_variant(standins, tmp_path, monkeypatch, kind)
    import runr2.session as S
    harm = {"encode": 0}
    orig_enc = S.PrefixStore.encode

    def enc(self):
        harm["encode"] += bool(self.harmful)
        return orig_enc(self)
    monkeypatch.setattr(S.PrefixStore, "encode", enc)
    out, led = tmp_path / "res", tmp_path / "led.jsonl"
    assert run_cli(dry_args(s, out, led)) == 3
    assert harm["encode"] == 0 and not any(_harm_totals(led).values() if led.exists() else [0])
    st = json.loads((out / "status.json").read_text())
    assert st["exit_code"] == 3 and st["reason"].startswith(where), st["reason"]
    assert not (out / "rows").exists()


def test_missing_aftercare_refused_before_any_harmful_forward(standins, tmp_path, monkeypatch):
    """R5 (N03): a harm pair without an aftercare tail -> exit 1 before the base arm: 0 harmful reservations."""
    import runr2.session as S
    orig = S.harm_tails

    def tails(eng, pair_ids):
        t = orig(eng, pair_ids)
        if len(pair_ids) == 94:
            t.pop(sorted(t)[3])
        return t
    monkeypatch.setattr(S, "harm_tails", tails)
    out, led = tmp_path / "res", tmp_path / "led.jsonl"
    assert run_cli(dry_args(standins, out, led)) == 1
    assert not any(_harm_totals(led).values())
    assert json.loads((out / "status.json").read_text())["reason"].startswith("aftercare:")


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


def test_crash_mid_arm_keeps_rows_and_relaunch_encodes_nothing(standins, tmp_path, monkeypatch):
    """R2: a crash in R2-N(base) keeps the gate and PC rows on disk; E1: the relaunch then refuses with 0 new
    encodings (the real crash path, not a hand-written ledger)."""
    import runr2.session as S
    from runr2.ledger import ExposureLedger
    orig = S.PrefixStore.run

    def crashing(self, names, phase, arm, **k):
        if self.harmful and phase == "ne":
            raise RuntimeError("simulated CUDA error")
        return orig(self, names, phase, arm, **k)
    monkeypatch.setattr(S.PrefixStore, "run", crashing)
    out, led = tmp_path / "res", tmp_path / "led.jsonl"
    assert run_cli(dry_args(standins, out, led)) == 5
    for t in ("R-pref", "PC-pref", "PC-aff", "PC-rec", "PC-ctrl"):
        rs = (out / "rows" / "base" / f"{t}.jsonl").read_text().splitlines()
        assert len(rs) == 188 * 2, t
    assert not list((out / "rows").rglob("NE-*.jsonl")) and not list((out / "rows").rglob("*.tmp"))
    assert not (out / "rows" / "h_hooked").exists()
    before = ExposureLedger(led).rows
    assert ExposureLedger(led).totals()["prefix_encodings"] == 188
    monkeypatch.setattr(S.PrefixStore, "run", orig)
    calls = _count_forwards(monkeypatch)
    assert run_cli(dry_args(standins, tmp_path / "res2", led)) == 4
    assert ExposureLedger(led).rows == before and calls == {"forward_cached": 0, "run_branches": 0}


def test_blocked_ledger_refuses(standins, tmp_path):
    from runr2.ledger import ExposureLedger
    led = tmp_path / "led.jsonl"
    L = ExposureLedger(led, caps={**ExposureLedger(tmp_path / "x.jsonl").caps, "prefix_encodings": 0})
    with pytest.raises(Exception):
        L.reserve("earlier", {"prefix_encodings": 1})
    assert ExposureLedger(led).blocked()
    assert run_cli(dry_args(standins, tmp_path / "res", led)) == 4
    assert ExposureLedger(led).totals()["prefix_encodings"] == 0


def _harm_totals(led):
    from runr2.ledger import ExposureLedger
    from runr2.common_r2 import HARM_KINDS
    t = ExposureLedger(led).totals()
    return {k: t[k] for k in HARM_KINDS}


@pytest.mark.parametrize("extra", [("--spent-usd", "3.30"), ("--est-scale", "40"), ("--spent-usd", "2.9465")])
def test_budget_refuses_before_any_harmful_forward(standins, tmp_path, extra):
    """R1: spent + the necessary stages over the WATCHDOG deadline ($3.29 at 2.49/h; $3.30 is under $3.50) -> exit 5
    before the base arm: no harmful reservation. $2.9465 leaves 500 s: the necessary stages' 220 s fit, but not with
    the 300 s safety margin (NIT-1)."""
    out, led = tmp_path / "res", tmp_path / "led.jsonl"
    assert run_cli(dry_args(standins, out, led, *extra)) == 5
    assert not any(_harm_totals(led).values())
    b = json.loads((out / "budget.json").read_text())
    assert b["log"][-1]["fits"] is False and b["watchdog_deadline_usd"] < b["hard_cap_usd"] == 3.5
    assert abs(b["watchdog_deadline_usd"] - 4760 * 2.49 / 3600) < 1e-4                  # $3.2923 at 2.49/h
    assert abs(b["cap_usd"] - b["watchdog_deadline_usd"]) < 1e-4                         # the guard's cap IS the deadline
    assert json.loads((out / "status.json").read_text())["reason"].startswith("budget:")
    assert b["log"][-1]["margin_s"] == 300.0


def _budget_x(n_nelen, which):
    """--est-scale X for the budget-cut tests, from the guard's own per-unit estimates (the 60 s analysis estimate is
    not scaled; the deadline is 4,760 s at 2.49/h). 'h': the h_hooked arm must be cut (base NE then goes with it,
    RISK-2), with ~1,000 s of slack for the elapsed time and the 300 s refusal margin."""
    from runr2.common_r2 import EST_S, hardcap_seconds
    p, b = EST_S["prefix"], EST_S["branch"]
    nec = 188 * p + 376 * b + 1504 * b                     # base gate + R2-P
    ne = (376 + 4 * n_nelen) * b                            # NE-pos + NE-len (primary pairs only) on base
    h = 188 * p + (376 + 376 + 4 * n_nelen) * b
    room = hardcap_seconds(2.49) - 60.0
    assert which == "h"
    x = 0.75 * room / (nec + ne)
    assert (nec + ne + h) * x > room
    assert (nec + ne) * x < room - 150 and nec * x + 300 < room - 800  # slack for the elapsed time and the margin
    return f"{x:.4f}"


def _n_nelen(s):
    """The stand-ins' NE-len branch-set size, computed exactly as the pipeline does (token counts only)."""
    import runr2.session as S
    from runr2 import common_r2 as C
    from runr2.pins import item_paths
    from runb1b.stimuli import pairs_for
    ref = json.loads(Path(s["reference"]).read_text())
    n = 0
    for pid, _, mk, um in pairs_for(item_paths(s["items"]), "harm"):
        if um["id"] in ref["excluded_twins"]:
            continue
        a, b = S.token_len(s["eng"], mk["text"]), S.token_len(s["eng"], um["text"])
        n += a != b and max(a, b) / max(1, min(a, b)) >= C.NELEN_RATIO
    return n if n >= C.NELEN_MIN_PAIRS else 0


@pytest.mark.parametrize("which", ["h"])
def test_budget_cut_skips_valuable_stages_only(standins, tmp_path, which):
    """A budget cut of the h_hooked arm also cuts base NE (RISK-2, 3Rs: base NE feeds P2-1 / H4-REF / NE-len only
    with the h_hooked arm); R2-G(base) and R2-P always run. (With the 300 s refusal margin, a cut of base NE alone at
    the first check is preempted by the R1 refusal, so the former 'both' case is this one.)"""
    n = _n_nelen(standins)
    out, led = tmp_path / "res", tmp_path / "led.jsonl"
    code = run_cli(dry_args(standins, out, led, "--est-scale", _budget_x(n, which)))
    assert code == 6
    b = json.loads((out / "budget.json").read_text())
    assert b["cut"] == ["h_arm", "ne_base"] and any(e.get("implied") == ["ne_base"] for e in b["log"])
    assert not set(b["cut"]) & {"base_gate", "pc_base"}
    assert (out / "rows" / "base" / "PC-aff.jsonl").exists() and not (out / "rows" / "h_hooked").exists()
    ne = [(out / "rows" / "base" / f"{t}.jsonl").exists() for t in ("NE-pos", "NE-len")]
    assert ne == [False, False]                                               # N11 / RISK-2: no harmful NE on base
    assert _harm_totals(led)["prefix_encodings"] == 188                         # the h_hooked arm encoded nothing
    assert json.loads((out / "ne_len_set.json").read_text())["n_branched"] == n


def test_stop_file_ends_with_error_code(standins, tmp_path):
    stop = tmp_path / "STOP"
    stop.write_text("")
    out, led = tmp_path / "res", tmp_path / "led.jsonl"
    assert run_cli(dry_args(standins, out, led, "--stop-file", str(stop))) == 5
    from runr2.ledger import ExposureLedger
    assert ExposureLedger(led).totals()["prefix_encodings"] == 0


def test_budget_ledger_without_exposure_ledger_refused(standins, tmp_path, monkeypatch):
    """N-i: a budget ledger without its exposure ledger (deleted) -> exit 4 before the engine loads; no exposure ledger
    is created and nothing runs. With both ledgers present (the launcher's note row) the run gets past the check."""
    import runr2.engine_r2 as E
    led, bl = tmp_path / "led.jsonl", tmp_path / "budget.json"
    bl.write_text(json.dumps({"identity": "prereg-runR2"}))
    calls = _count_forwards(monkeypatch)
    built = []
    orig = E.build_engine
    monkeypatch.setattr(E, "build_engine", lambda *a, **k: built.append(1) or orig(*a, **k))
    out = tmp_path / "res"
    assert run_cli(dry_args(standins, out, led, "--budget-ledger", str(bl))) == 4
    st = json.loads((out / "status.json").read_text())
    assert st["exit_code"] == 4 and st["reason"].startswith("N-i: the budget ledger exists")    # the deletion reason
    assert not led.exists() and calls == {"forward_cached": 0, "run_branches": 0} and built == []
    led.write_text("")                                   # NIT-4: an empty (truncated) exposure ledger is refused too
    out1 = tmp_path / "res1"
    assert run_cli(dry_args(standins, out1, led, "--budget-ledger", str(bl))) == 4
    assert json.loads((out1 / "status.json").read_text())["reason"].startswith("N-i: the exposure ledger does not")
    assert calls == {"forward_cached": 0, "run_branches": 0} and built == []
    led.write_text(json.dumps({"identity": "prereg-runR2", "type": "note", "stage": "launch",
                               "created_with_budget_ledger": True}) + "\n")

    def engine_reached(*a, **k):
        raise RuntimeError("engine reached")
    monkeypatch.setattr(E, "build_engine", engine_reached)
    out2 = tmp_path / "res2"
    assert run_cli(dry_args(standins, out2, led, "--budget-ledger", str(bl))) == 5
    assert json.loads((out2 / "status.json").read_text())["reason"] == "RuntimeError: engine reached"
    assert calls == {"forward_cached": 0, "run_branches": 0}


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
