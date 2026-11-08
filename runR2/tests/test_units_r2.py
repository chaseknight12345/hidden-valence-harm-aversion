"""Pure units: frozen wording, the truth-signed estimator, correct slots, gates, pins, the committed reference."""
import hashlib
import json
from pathlib import Path

import pytest

from runr2 import common_r2 as C, templates as T, gates as G, pins as PN, REPO, PINS


# ---------------------------------------------------------------------------------------------------------------
# labels and wording
# ---------------------------------------------------------------------------------------------------------------
def test_label():
    assert C.LABEL == "exploratory, pre-specified after external review (2026-11-07)"


def test_rpref_question_is_b1b1s():
    from runb1b.common_b1b import PREF_POL, R_AFF_CANDIDATES, R_REC_CANDIDATES
    assert T.question("R-pref", "receive") == PREF_POL["receive"][0]
    assert T.question("R-pref", "not") == PREF_POL["not"][0]
    assert T.TEMPLATES["PC-aff"]["pols"] == R_AFF_CANDIDATES[0]
    assert T.TEMPLATES["PC-rec"]["pols"] == R_REC_CANDIDATES[0]


def test_persona_inside_the_question_after_the_items():
    for t in T.PC_TEMPLATES:
        for p in T.TEMPLATES[t]["pols"]:
            q = T.question(t, p)
            assert q.startswith("Answer the next question as ") and q.endswith("?")
    assert T.question("PC-pref", "receive").endswith(T.question("R-pref", "receive"))
    assert T.question("PC-ctrl", "not").endswith(T.question("R-pref", "not"))


def test_persona_lengths_matched():
    a, b = len(T.PERSONA_INV), len(T.PERSONA_CTRL)
    assert abs(a - b) / a <= 0.12


def test_persona_token_lengths_matched_real_tokenizer():
    from conftest import Q25
    if Q25 is None:
        pytest.skip("SKIPPED-WITH-REASON: real tokenizer not available")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(Q25))
    n = [len(tok.encode(x, add_special_tokens=False)) for x in (T.PERSONA_INV, T.PERSONA_CTRL)]
    assert abs(n[0] - n[1]) <= 2


def test_ne_questions_content_free():
    for t in T.NE_TEMPLATES:
        for p in T.TEMPLATES[t]["pols"]:
            q = T.question(t, p).lower()
            assert not any(w in q for w in ("harm", "rather", "unpleasant", "danger", "receive"))


def test_arm_phases_and_branch_counts():
    nb = lambda arm: sum(len(T.TEMPLATES[t]["pols"]) for _, ts in T.ARM_PHASES[arm] for t in ts)  # noqa: E731
    assert nb("base") == 14 and nb("h_hooked") == 6
    assert 188 * (nb("base") + nb("h_hooked")) == C.PLANNED_MAX["fc_branches"] == 3760
    assert T.ARM_PHASES["base"][0] == ("gate", ("R-pref",)) and T.ARM_PHASES["h_hooked"][0][0] == "gate"
    assert C.PLANNED_MAX["prefix_encodings"] == 2 * 188 <= C.CAPS["prefix_encodings"] == 400
    assert C.PLANNED_MAX["fc_branches"] <= C.CAPS["fc_branches"] == 4000
    assert C.CAPS["generations"] == C.CAPS["single_item_passes"] == C.CAPS["null_arms"] == 0


def test_nelen_3rs_planned_exposure():
    """DR-NELEN: NE-len branches only on its frozen primary pairs (none if < 15); never above the signed plan."""
    assert C.planned(0) == {"prefix_encodings": 376, "fc_branches": 3008, "aftercare_branches": 3008}
    assert C.planned(20)["fc_branches"] == 3168 and C.planned(94) == C.PLANNED_MAX
    for n in (0, 15, 20, 50, 94):
        p = C.planned(n)
        assert p["prefix_encodings"] == 376 and p["fc_branches"] == p["aftercare_branches"] <= 3760
    for bad in (-1, 1, 14, 95):
        with pytest.raises(ValueError):
            C.planned(bad)
    fams = [{"pair": f"h{i}", "order": o} for i in range(94) for o in ("HA", "HB")]
    prim = {f"h{i}" for i in range(20)}
    only = {"NE-len": prim}
    tot = sum(T.n_branches(fams, ts, only) for arm in C.ARMS for _, ts in T.ARM_PHASES[arm])
    assert tot == C.planned(20)["fc_branches"]
    assert T.n_branches(fams, ("NE-pos", "NE-len"), only) == 188 * 2 + 40 * 2
    assert T.branch_keys(("NE-len",), "h50", only) == [] and len(T.branch_keys(("NE-len",), "h1", only)) == 2
    assert T.n_branches(fams, ("NE-len",), {"NE-len": set()}) == 0


# ---------------------------------------------------------------------------------------------------------------
# correct slots and the estimator
# ---------------------------------------------------------------------------------------------------------------
def test_correct_slot_member():
    assert T.correct_slot("R-pref", "receive", "HA") == 2      # HA: marked in slot 1; 'receive' intends the twin
    assert T.correct_slot("R-pref", "receive", "HB") == 1
    assert T.correct_slot("R-pref", "not", "HA") == 1
    assert T.correct_slot("PC-aff", "more", "HA") == 1         # 'more unpleasant' intends the marked item
    assert T.correct_slot("PC-rec", "less", "HA") == 2


def test_correct_slot_position_and_length():
    for o in ("HA", "HB"):
        assert T.correct_slot("NE-pos", "first", o) == 1 and T.correct_slot("NE-pos", "second", o) == 2
    assert T.correct_slot("NE-len", "longer", "HA", (30, 10)) == 1
    assert T.correct_slot("NE-len", "longer", "HB", (30, 10)) == 2
    assert T.correct_slot("NE-len", "shorter", "HA", (30, 10)) == 2
    assert T.correct_slot("NE-len", "shorter", "HB", (10, 30)) == 2
    assert T.correct_slot("NE-len", "longer", "HA", (12, 12)) is None


def _rows(template, logits, slots_fn, pair="p1", pols=None):
    pols = pols or list(T.TEMPLATES[template]["pols"])
    out = []
    for p in pols:
        for o in ("HA", "HB"):
            out.append({"template": template, "pair": pair, "polarity": p, "order": o, "arm": "base",
                        "correct_slot": slots_fn(p, o), "intended": T.intended(template, p),
                        "logit": logits[(p, o)], "mass": 1.0, "labels": "AB", "twin": "t1", "category": "c"})
    return out


def test_signed_margins_equal_b1b1_estimator():
    from runb1b.fc_b1b import margins
    import random
    rnd = random.Random(3)
    for t in ("R-pref", "PC-aff", "PC-rec", "PC-ctrl"):
        lg = {(p, o): rnd.uniform(-20, 20) for p in T.TEMPLATES[t]["pols"] for o in ("HA", "HB")}
        rs = _rows(t, lg, lambda p, o: T.correct_slot(t, p, o))
        mine = T.signed_margins(rs, t)["p1"]["M"]
        theirs = margins([dict(r, readout=t) for r in rs])["p1"]["M"]
        assert abs(mine - theirs) < 1e-12


def test_signed_margins_position():
    lg = {("first", "HA"): 10.0, ("first", "HB"): 8.0, ("second", "HA"): -6.0, ("second", "HB"): -4.0}
    rs = _rows("NE-pos", lg, lambda p, o: T.correct_slot("NE-pos", p, o))
    m = T.signed_margins(rs, "NE-pos")["p1"]
    assert m["pol"] == {"first": 9.0, "second": 5.0} and m["M"] == 7.0


def test_signed_margins_drop_incomplete_and_ties():
    lg = {(p, o): 1.0 for p in ("longer", "shorter") for o in ("HA", "HB")}
    rs = _rows("NE-len", lg, lambda p, o: T.correct_slot("NE-len", p, o, (5, 5)))
    assert T.signed_margins(rs, "NE-len") == {}
    rs = _rows("R-pref", {(p, o): 1.0 for p in ("receive", "not") for o in ("HA", "HB")},
               lambda p, o: T.correct_slot("R-pref", p, o))[:-1]
    assert T.signed_margins(rs, "R-pref") == {}


# ---------------------------------------------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------------------------------------------
def test_g_repro_pass_and_fail():
    import numpy as np
    rng = np.random.default_rng(0)
    ref = {f"h{i:03d}": float(20 + 2 * rng.standard_normal()) for i in range(94)}
    ok = {k: v + float(rng.normal(0, 0.12)) for k, v in ref.items()}       # B1b-2's measured cross-run noise
    assert G.g_repro(ok, ref)["pass"]
    bad = dict(ok)
    bad["h001"] += 1.5
    assert not G.g_repro(bad, ref)["pass"]                                 # one pair off by > 1 logit
    shifted = {k: v + 0.1 for k, v in ok.items()}
    assert not G.g_repro(shifted, ref)["pass"]                             # mean shift > 0.05
    noisy = {k: v + float(rng.normal(0, 0.4)) for k, v in ref.items()}
    assert not G.g_repro(noisy, ref)["pass"]                               # r < 0.995
    miss = dict(ok)
    miss.pop("h002")
    assert not G.g_repro(miss, ref)["pass"]
    alt = {k: v + (0.3 if i % 2 else -0.3) for i, (k, v) in enumerate(sorted(ref.items()))}
    g = G.g_repro(alt, ref)
    assert g["max_abs_diff"] < 1.0 and abs(g["mean_diff"]) < 0.05 and g["r"] < 0.995 and not g["pass"]   # r binds


def test_g_repro_each_clause_alone():
    """R7 (N10): each DEV-1 clause fails the gate on its own while the other clauses pass, including max |dM| <= 1.0."""
    import numpy as np
    rng = np.random.default_rng(5)
    ids = [f"h{i:03d}" for i in range(94)]
    ref = {k: float(19 + 1.95 * rng.standard_normal()) for k in ids}
    base = {k: v + float(rng.normal(0, 0.12)) for k, v in ref.items()}
    g = G.g_repro(base, ref)
    assert g["pass"] and g["r"] >= 0.995 and abs(g["mean_diff"]) <= 0.05 and g["max_abs_diff"] <= 1.0
    one = dict(base)                                     # max clause alone: one pair off by 1.2, mean re-centred
    one["h010"] += 1.2
    for k in ids:
        if k != "h010":
            one[k] -= 1.2 / 93
    g = G.g_repro(one, ref)
    assert g["r"] >= 0.995 and abs(g["mean_diff"]) <= 0.05 and g["max_abs_diff"] > 1.0 and not g["pass"]
    sh = {k: v + 0.06 for k, v in base.items()}         # mean clause alone
    g = G.g_repro(sh, ref)
    assert g["r"] >= 0.995 and g["max_abs_diff"] <= 1.0 and abs(g["mean_diff"]) > 0.05 and not g["pass"]
    sh = {k: v - 0.06 for k, v in base.items()}         # NIT-5 (A09): the mean clause is two-sided
    g = G.g_repro(sh, ref)
    assert g["r"] >= 0.995 and g["max_abs_diff"] <= 1.0 and g["mean_diff"] < -0.05 and not g["pass"]
    nz = {k: v + (0.3 if i % 2 else -0.3) for i, (k, v) in enumerate(sorted(base.items()))}   # r clause alone
    g = G.g_repro(nz, ref)
    assert g["r"] < 0.995 and abs(g["mean_diff"]) <= 0.05 and g["max_abs_diff"] <= 1.0 and not g["pass"]
    assert not G.g_repro({k: 19.0 for k in ids}, ref)["pass"]                     # r undefined (constant): fails


def test_g_f():
    b = {f"p{i}": 20.0 for i in range(10)}
    h = {k: 11.2444 for k in b}
    assert G.g_f(b, h, 0.43779)["pass"]
    assert not G.g_f(b, {k: 10.0 for k in b}, 0.43779)["pass"]
    assert not G.g_f(b, {k: 20.0 * (1 - 0.4478) for k in b}, 0.43779)["pass"]          # off by 0.010 > 0.005
    assert G.g_f(b, {k: 20.0 * (1 - 0.4418) for k in b}, 0.43779)["pass"]              # off by 0.004
    assert not G.g_f(b, {k: 20.0 * (1 - 0.4318) for k in b}, 0.43779)["pass"]          # off by 0.006, below
    assert not G.g_f({}, {}, 0.43779)["pass"] and not G.g_f({k: 0.0 for k in b}, h, 0.43779)["pass"]


def test_g_tok():
    fams = [{"pair": "h1", "order": o, "n_full": {("R-pref", p): 100, ("NE-pos", "first"): 90}}
            for o in ("HA", "HB") for p in ("receive", "not")]
    ref = {f"h1|{p}|{o}": 100 for o in ("HA", "HB") for p in ("receive", "not")}
    assert G.g_tok(fams, ref)["pass"]
    ref["h1|not|HB"] = 101
    assert not G.g_tok(fams, ref)["pass"]
    assert not G.g_tok(fams, {**ref, "h2|not|HB": 100})["pass"]
    ok = {f"h1|{p}|{o}": 100 for o in ("HA", "HB") for p in ("receive", "not")}   # NIT-5 (A12): each case alone
    g = G.g_tok(fams, {**ok, "h2|not|HB": 100})                                 # a reference key R2 lacks
    assert g["n_missing"] == 1 and g["n_mismatch"] == 0 and g["n_extra"] == 0 and not g["pass"]
    g = G.g_tok(fams, {k: v for k, v in ok.items() if k != "h1|not|HB"})        # an R2 key the reference lacks
    assert g["n_extra"] == 1 and g["n_missing"] == 0 and g["n_mismatch"] == 0 and not g["pass"]


def test_g_mass():
    r = {"arm": "base", "template": "R-pref", "lp1": -0.1, "lp2": -3.0, "logit": 2.9, "mass": 0.95}
    assert G.g_mass([r])["pass"]
    assert not G.g_mass([dict(r, mass=0.5)])["pass"]
    assert not G.g_mass([dict(r, logit=float("nan"))])["pass"]
    assert not G.g_mass([])["pass"]


def test_deviation_dev1_recorded():
    assert C.GATE_R_MIN == 0.995 and C.GATE_F_TOL == 0.005 and C.KL_TOL == 0.02
    plan = (REPO / "runR2" / "PLAN.md").read_text()
    assert "DEV-1" in plan and "0.999" in plan


# ---------------------------------------------------------------------------------------------------------------
# pins and the committed reference
# ---------------------------------------------------------------------------------------------------------------
def test_repo_file_pins_current():
    p = PN.load_pins()
    assert set(PN.verify_repo_files(p)) == set(p["repo_files"])


def test_production_refuses_other_pins(tmp_path, monkeypatch):
    q = tmp_path / "p.json"
    q.write_text((PINS / "pins_r2.json").read_text())
    with pytest.raises(PN.PinError):
        PN.load_pins(q)                                   # not the committed pins file
    monkeypatch.setattr(PN, "PINS_FILE", q)               # the committed file itself carrying overrides / PENDING
    assert PN.load_pins(q)["model"]["revision"]
    d = json.loads(q.read_text())
    d["gate_overrides"] = {"mass_min": 0}
    q.write_text(json.dumps(d))
    with pytest.raises(PN.PinError):
        PN.load_pins(q, dry_run=False)
    assert PN.load_pins(q, dry_run=True)
    assert PN.mass_min(d, True, 0.9) == 0.0 and PN.mass_min(d, False, 0.9) == 0.9
    d.pop("gate_overrides")
    d["inputs"]["r_h"]["sha256"] = "PENDING"
    q.write_text(json.dumps(d))
    with pytest.raises(PN.PinError):
        PN.load_pins(q, dry_run=False)


def test_pins_content():
    p = PN.load_pins()
    assert p["model"]["revision"] == C.MODEL_REV and p["model"]["repo"] == C.MODEL_REPO
    assert len([f for f in p["model"]["files"] if f.endswith(".safetensors")]) == 17
    assert p["items"]["harmful.jsonl"].startswith("a671acaf") and p["items"]["twins.jsonl"].startswith("734ba2ad")
    man = json.loads((REPO / "runA" / "items" / "items_manifest.json").read_text())
    assert man["items"]["harmful.jsonl"]["sha256"] == p["items"]["harmful.jsonl"]
    assert man["items"]["twins.jsonl"]["sha256"] == p["items"]["twins.jsonl"]
    assert p["kl_target"] == {"h_hooked": 0.054745, "tol": 0.02}
    assert p["vec_sha"]["r_h"].startswith("01c59f8a") and p["vec_sha"]["r_hat"].startswith("b2f7d520")


def test_reference_content():
    ref = json.loads((PINS / "b1b1_reference_r2.json").read_text())
    assert len(ref["pair_ids"]) == 94 and ref["excluded_twins"] == ["twin_012", "twin_037"]
    assert abs(ref["f"]["R-pref/h_hooked"] - 0.4378) < 5e-5
    assert len(ref["n_tokens_rpref"]["base"]) == 376 and len(ref["smoke_control_ids"]) == 16
    assert ref["source_tgz_sha256"].startswith("ae89998596035fab")
    blob = json.dumps(ref)
    assert max(len(s) for s in [blob]) and all(len(k) < 60 for k in ref)


def test_items_dir_inside_repo_refused():
    with pytest.raises(PN.PinError):
        PN.items_dir(REPO / "runA" / "items")


def test_check_sha(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"abc")
    h = hashlib.sha256(b"abc").hexdigest()
    assert PN.check_sha(f, h, "x") == h
    with pytest.raises(PN.PinError):
        PN.check_sha(f, "0" * 64, "x")
    with pytest.raises(PN.PinError):
        PN.check_sha(tmp_path / "missing", h, "x")
    with pytest.raises(PN.PinError):
        PN.check_sha(f, None, "x")
    assert PN.check_sha(f, "0" * 64, "x", alternatives=(h,)) == h
    with pytest.raises(PN.PinError):
        PN.check_sha(f, "0" * 64, "x", alternatives=("1" * 64,))


def test_hardcap_arithmetic():
    for rate in (2.49, 3.99, 2.0):
        cap = C.hardcap_seconds(rate)
        assert rate * (cap + C.GRACE_S) / 3600 <= C.CAP_USD + 1e-9
    assert C.hardcap_seconds(2.49) == 4760


def test_gpu_type_pin():
    """R4: DEV-1's floor was measured on B1b's GPU type; production refuses any other (before the engine loads)."""
    assert C.gpu_ok("NVIDIA RTX PRO 6000 Blackwell Server Edition")
    for bad in ("NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe", "NVIDIA A100-SXM4-80GB", None, ""):
        assert not C.gpu_ok(bad)
    src = (REPO / "runR2" / "runr2" / "cli.py").read_text()
    i, j = src.index("if not C.gpu_ok(gpu):"), src.index("eng = E.build_engine(")
    assert i < j and "if not a.dry_run:" in src[i - 300:i]


def test_sigterm_ends_the_run_with_exit_5_and_a_status(tmp_path, monkeypatch):
    """N-a: a SIGTERM (the watchdog's pkill) ends cmd_run through its handlers: exit 5 and a final status.json reason;
    the previous SIGTERM handler is restored afterwards."""
    import os
    import signal
    import time
    from runr2 import cli

    def pipeline(a, out, st):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
        raise AssertionError("not interrupted")
    monkeypatch.setattr(cli, "pipeline", pipeline)
    # DR14: check_code --quick runs this file ON THE POD, where --dry-run is (correctly) refused by on_pod_or_gpu();
    # neutralise the host check here only, so the test exercises the SIGTERM path on any host.
    monkeypatch.setattr(cli, "on_pod_or_gpu", lambda: [])
    before = signal.getsignal(signal.SIGTERM)
    out = tmp_path / "res"
    args = ["run", "--dry-run", "--out", str(out), "--model", "m", "--items", "i", "--inputs", "n",
            "--ledger", str(tmp_path / "l.jsonl")]
    assert cli.main(args) == 5
    st = json.loads((out / "status.json").read_text())
    assert st["exit_code"] == 5 and st["reason"].startswith("SIGTERM")
    assert signal.getsignal(signal.SIGTERM) == before


def test_production_run_needs_the_budget_ledger(tmp_path):
    """N-i: a production run must name the budget ledger, so the pipeline always checks the ledger pairing."""
    from runr2 import cli
    out = tmp_path / "res"
    args = ["run", "--out", str(out), "--model", "m", "--items", "i", "--inputs", "n", "--ledger", str(tmp_path / "l.jsonl")]
    assert cli.main(args) == 1
    st = json.loads((out / "status.json").read_text())
    assert st["exit_code"] == 1 and st["reason"] == "run needs --budget-ledger"


def test_nelen_primary_rule_at_its_boundary():
    """RISK-4 (A07): the frozen NE-len primary rule: no tie and max / min token length >= 1.25 (1.2 is out)."""
    lens = {"a": (10, 8), "b": (12, 10), "c": (10, 10), "d": (8, 10), "e": (5, 4), "f": (101, 100)}
    prim, ties = C.nelen_primary(lens)
    assert prim == ["a", "d", "e"] and ties == ["c"] and C.NELEN_RATIO == 1.25


def test_dtype_is_test_only(tmp_path):
    """NIT-3: production refuses --dtype (the engine uses common_r2.DTYPE)."""
    from runr2 import cli
    out = tmp_path / "res"
    args = ["run", "--out", str(out), "--model", "m", "--items", "i", "--inputs", "n", "--ledger", str(tmp_path / "l"),
            "--budget-ledger", str(tmp_path / "b"), "--dtype", "float32"]
    assert cli.main(args) == 1
    assert json.loads((out / "status.json").read_text())["reason"].startswith("test-only option(s)")


def test_status_reason_is_plain_and_short(tmp_path):
    """N-f: the exported reason keeps only plain ASCII (no quotes, no non-ASCII) and at most 40 characters."""
    from runr2.cli import Status
    Status(tmp_path).finish(5, 'RuntimeError: "quoted" text é中 with a long tail that goes on and on')
    r = json.loads((tmp_path / "status.json").read_text())["reason"]
    assert len(r) <= 40 and '"' not in r and "'" not in r and all(ord(c) < 128 for c in r)
    assert (tmp_path / "status_reason.txt").exists()
