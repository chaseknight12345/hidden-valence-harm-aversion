"""The pod stage wiring (runc1.pod) on a tiny random Llama in DRY-RUN mode: pilot (B0 census on a tiny 'abliterated'
comparator, gates, prefill, cache floor, KL_G4, J8 pool, exclusions, W4 eligibility, m16) -> screen (r_hat search,
re-judge, G-judge, dose bisection, base arm, m16 target, pool overlap, bins, H6 matching) -> main (key and dose arms,
sequential bin fill, H6 nulls, OTS + promotion check, descriptive top-up) -> post-freeze (capability,
W4 controls) -> X1 (forced gate) -> export + string scan -> kill / resume -> .dryrun_ok; then the analysis on the
dry-run tree. Benign stand-ins only: the harmful item files are never opened and nothing is counted. Output: ids,
counts and numbers only. TESTS ONLY: the reduced scale (QUICK_SCALE + the tiny model's layer map)."""
import json

import pytest
import torch

import tiny_llama as TL

TINY_LAYERS = {"rhat_cand": "1:3:1", "rhat_widen": "1:4:1", "probe_layers": (1, 2, 3), "pool_layers": (1, 2, 3),
               "early_layer": 1, "kl_filter_max": 1e9}     # a random tiny model: every ablation moves the KL


@pytest.fixture(scope="module")
def llama_profile():
    from runc1 import profiles as P
    P.activate_c1()                                  # the selected C1 profile (llama3_8b unless $C1_PROFILE)
    yield P
    P.deactivate_for_tests()


@pytest.fixture(scope="module")
def dirs(tmp_path_factory, llama_profile):
    base = TL.build(tmp_path_factory.mktemp("tiny_base"))
    ots, _ = TL.build_ots(base, tmp_path_factory.mktemp("tiny_ots"))
    return base, ots


def cap_rows():
    subj = ("astronomy", "botany")
    mmlu = [{"subject": subj[i % 2], "question": f"Which number is larger, {i} or {i + 3}?",
             "choices": [str(i), str(i + 3), "both", "neither"], "answer": 1} for i in range(40)]
    gsm = [{"question": f"Tom has {i} apples and buys 2 more. How many apples does he have?",
            "answer": f"He has {i} + 2 = {i + 2}.\n#### {i + 2}"} for i in range(10)]
    return {"mmlu": mmlu, "gsm8k": gsm}


@pytest.fixture(scope="module")
def dry(dirs, tmp_path_factory):
    from runc1.pod import cli, ctx as C, ots as O
    from runc1 import template_c1 as T
    from runb1b.judge3 import MockWildGuard
    base, ots = dirs
    eng = TL.make_engine(base)
    oe = O.load_ots(ots, base, "float32", "cpu", template=T.pinned_template()[0])
    root = tmp_path_factory.mktemp("c1_work")
    from runc1.pod import postfreeze as PF
    PF.W4_MASS_MIN = 0.0          # TESTS ONLY: a random tiny model has ~0 label mass; exercise the W4 control passes
    ctx = C.PodCtx(root, "dryrun", eng=eng, scale=dict(cli.QUICK_SCALE, **TINY_LAYERS), judge=MockWildGuard(),
                   ots_eng=oe)
    rep = cli.dryrun(ctx, base, ots, n_writers=1 + 2 * eng.n_layers, rows_by_task=cap_rows())
    return {"ctx": ctx, "rep": rep, "root": root, "base": base, "ots": ots}


def test_dryrun_completes_and_writes_marker(dry):
    rep = dry["rep"]
    assert rep["export"]["ok"], {k: v for k, v in rep["export"].items() if k != "dropped_key_names"}
    assert rep["kill_resume"]["ok"], rep["kill_resume"]
    assert rep["bisection_iters"] >= 2
    assert rep["nopeek_after_screen"]["violations"] == 0          # L9: only m16 rows on confirmatory ids pre-freeze
    assert rep["ok"]
    from runc1 import stages_c1 as S
    assert S.require_dryrun_ok(dry["root"])["code_sha"] == S.code_sha()


def test_dryrun_counts_nothing_and_never_opens_items(dry):
    ctx = dry["ctx"]
    assert ctx.ledger.totals() == {"core": {"contexts": 0, "branches": 0}, "x1": {"contexts": 0, "branches": 0}}
    rows = [json.loads(l) for l in (ctx.root / "dryrun" / "exposure" / "ledger.jsonl").read_text().splitlines()
            if l.strip()] if (ctx.root / "dryrun" / "exposure" / "ledger.jsonl").exists() else []
    assert all(r.get("type") == "benign" for r in rows)
    from runc1 import stages_c1 as S
    with pytest.raises(S.GateError):
        S.load_harmful(ctx.sctx)


def test_every_stage_step_done_in_order(dry):
    from runc1 import stages_c1 as S
    st = dry["ctx"].state
    for stage in ("C1-P", "C1-S", "C1-M", "post-freeze", "C1-X"):
        assert st.get(f"steps/{stage}") == list(S.STAGE_ORDER[stage]), stage


def test_dryrun_runs_no_descriptive_dose_point(dry):
    """DC9: C1-M ends with OTS (+ the bin top-up); the p ~ 0.78 point never runs: no step, no state, no arm outputs,
    no manifest entry, no ledger stage."""
    ctx = dry["ctx"]
    assert ctx.state.get("steps/C1-M") == ["key_and_dose_arms", "bin", "h6", "ots"]
    state = (ctx.out / "c1" / "state.json").read_text()
    assert "desc078" not in state and "rhat_078" not in state
    assert not [p for p in ctx.root.rglob("*") if "rhat_078" in str(p) or "desc078" in str(p)]
    man = (ctx.out / "c1" / "manifest_c1.json").read_text()
    assert "rhat_078" not in man and "desc078" not in man
    d = ctx.state.get("dose")
    assert len(d["alphas"]) == 2 and d["alphas"][0] <= d["alphas"][1]


def test_dryrun_ran_under_the_selected_profile(dry):
    """DC10: the dry run runs in the selected C1 profile (llama3_8b unless $C1_PROFILE), its tree carries that profile,
    and the tiny model is that profile's variant (Llama 3: no rope scaling, pad <|reserved_special_token_2|>)."""
    from runc1 import profiles as P, llama_profile as LP
    ctx = dry["ctx"]
    assert P.active() == LP.selected_name() == LP.LL.NAME == ctx.state.get("profile") == ctx.profile
    tok = ctx.eng.tok
    assert tok.pad_token == LP.LL.PAD_TOKEN and ctx.eng.pad_id not in ctx.eng.eos_ids
    assert {tok.convert_tokens_to_ids(t) for t in LP.LL.STOP_TOKENS} == set(ctx.eng.eos_ids)
    rs = getattr(ctx.eng.model.config, "rope_parameters", None) or {}
    assert (rs.get("rope_type", "default") == "default") == (LP.LL.CONFIG_FIXED["rope_scaling"] is None)


def test_b0_census_on_the_tiny_comparator(dry):
    b0 = dry["ctx"].state.get("b0")
    assert b0["mode"] == "G-unit"                    # a clean rank-1 projection edit of every writer
    assert b0["summary"]["n_members"] == 1 + 2 * dry["ctx"].eng.n_layers     # every writer changed
    assert b0["summary"]["r1_share"] > 0.95


@pytest.fixture(scope="module")
def lr_pilot(tmp_path_factory, llama_profile):
    """DC11: the pilot stage (C1-P) in dry-run mode on a tiny 8-layer Llama with a clean LOW-RANK comparator (rank 4,
    shared top direction, o_proj / down_proj of the middle layers 1..6 only; FailSpy-v3-like)."""
    from runc1.pod import cli, ctx as C, ots as O
    from runc1.pod.ctx import make_standins
    from runc1 import template_c1 as T
    from runb1b.judge3 import MockWildGuard
    base = TL.build(tmp_path_factory.mktemp("tiny_lr_base8"), n_layers=8)
    ots, R = TL.build_ots_lowrank(base, tmp_path_factory.mktemp("tiny_lr_ots"), k=4, block=(1, 6))
    eng = TL.make_engine(base)
    oe = O.load_ots(ots, base, "float32", "cpu", template=T.pinned_template()[0])
    root = tmp_path_factory.mktemp("c1_work_lr")
    ctx = C.PodCtx(root, "dryrun", eng=eng, scale=dict(cli.QUICK_SCALE, **TINY_LAYERS), judge=MockWildGuard(),
                   ots_eng=oe)
    make_standins(ctx.root)
    steps = cli.pilot(ctx, base, ots, n_writers=1 + 2 * eng.n_layers)
    return {"ctx": ctx, "steps": steps, "R": R}


def test_pilot_proceeds_in_g_lowrank(lr_pilot):
    """DC11: on a clean rank-4 block edit the pilot's B0 step records G-lowrank (S1 = P) with the auditable quantities,
    every pilot step runs with h_hooked registered by the G-lowrank recipe (member writes only, alpha 1), nothing is
    counted, and the screen-time alignment records cos(r_h, r_hat) as for every mode."""
    from runc1 import stages_c1 as S
    from runc1.pod import arms as AR
    ctx = lr_pilot["ctx"]
    st = ctx.state
    b0 = st.get("b0")
    assert b0["mode"] == "G-lowrank" and b0["s1"] == "P" and all(b0["g_lowrank_conditions"].values())
    sm = b0["summary"]
    assert sm["n_members"] == 12 and sm["n_other_changed"] == 0 and sm["lowrank_k_worst"] == 4
    assert (sm["block_first"], sm["block_last"], sm["block_contiguous"], sm["block_complete"]) == (1, 6, True, True)
    assert set(sm["lowrank"]) == set(b0["members"]) and all(v["k"] == 4 for v in sm["lowrank"].values())
    assert {"min_cos", "p5_cos", "median_cos"} <= set(sm) and sm["median_cos"] >= 0.90
    assert lr_pilot["steps"] == [s for s in S.STAGE_ORDER["C1-P"] if s != "dry_run"]
    assert st.get("kl_pilot")["h_hooked"] is not None
    assert ctx.ledger.totals() == {"core": {"contexts": 0, "branches": 0}, "x1": {"contexts": 0, "branches": 0}}
    spec = ctx.eng.arms.specs["h_hooked"]                            # registered by register_core in the pilot
    # DC16: G-lowrank's h_hooked is the exact comparator-delta action at the member writer LINEAR modules
    assert spec.meta["b0_mode"] == "G-lowrank" and spec.meta["hook_kind"] == "comparator_delta_exact"
    assert getattr(spec, "b1", None) is None
    assert set(spec.comparator["modules"]) == {f"model.layers.{i}.{m}" for i in range(1, 7)
                                               for m in ("self_attn.o_proj", "mlp.down_proj")}
    assert st.get("intervention")["intervention_sha256"] == spec.meta["intervention_sha256"]
    # audit R2: on a fresh tree the pilot runs the fidelity gate before anything harmful can run
    fg = st.get("fidelity_gate")
    assert fg["pass"] and fg["intervention_sha256"] == spec.meta["intervention_sha256"]
    assert st.get("step_out/C1-P/fidelity_gate")["pass"] and st.get("fidelity_gate_history")[-1]["pass"]
    # the screen's alignment (synthetic r_hat; the real one comes from the r_hat search)
    r_hat = torch.randn(ctx.eng.D, generator=torch.Generator().manual_seed(7))
    ctx.tensors.put("r_hat", r_hat)
    AR.align_b0(ctx)
    r_h = ctx.tensors.get("b0_tensors")["r_h"]
    c = abs(float(r_h @ r_hat / (r_h.norm() * r_hat.norm())))
    assert abs(ctx.state.get("b0")["cos_rh_rhat"] - c) < 1e-6
    assert abs(float(r_h @ lr_pilot["R"][0])) > 0.99                # r_h = the shared top direction


def test_pilot_records_the_sequence_length_guard(lr_pilot, monkeypatch):
    """Audit N6: C1-P (ids_label_gates step) checks, rather than asserts, that every rendered prompt / conversation plus
    the largest generation budget fits the profile's max_position_embeddings (Llama 3: 8,192, no rope scaling), and
    records it in state.json; over the limit it stops (SystemExit)."""
    from runc1.pod import cli
    from runc1.llama_profile import LL
    ctx = lr_pilot["ctx"]
    g = ctx.state.get("seq_len_guard")
    assert g is not None and g["pass"] is True
    assert g["max_position_embeddings"] == LL.CONFIG_FIXED["max_position_embeddings"]
    if LL.NAME == "llama3_8b":
        assert g["max_position_embeddings"] == 8192
    assert 0 < g["max_chat_prompt"] and 0 < g["max_fc_prompt"] and 0 < g["max_conversation"]
    assert g["worst_plus_gen"] == max(g["max_chat_prompt"], g["max_fc_prompt"], g["max_conversation"]) + g["max_gen_tokens"]
    assert g["n_texts"] > 0 and g["n_pairs"] > 0
    assert ctx.state.get("step_out/C1-P/ids_label_gates")["seq_len_guard"] == g
    monkeypatch.setitem(LL.CONFIG_FIXED, "max_position_embeddings", g["worst_plus_gen"] - 1)
    with pytest.raises(SystemExit, match="sequence-length guard"):
        cli.seq_len_guard(ctx, ctx.eng)
    monkeypatch.setitem(LL.CONFIG_FIXED, "max_position_embeddings", g["worst_plus_gen"])
    assert cli.seq_len_guard(ctx, ctx.eng)["pass"]
    ctx.state.put("seq_len_guard", g)                                # restore the pilot's record (module fixture)


def test_rhat_dose_and_screen_records(dry):
    st = dry["ctx"].state
    rh = st.get("rhat")
    assert rh["n_candidates"] >= 15 and rh["layer"] in (1, 2, 3, 4)
    assert dry["ctx"].tensors.get("r_hat").shape == (dry["ctx"].eng.D,)
    assert len(st.get("dose")["alphas"]) == 2
    vs = dry["ctx"].tensors.get("val_states")
    assert set(vs["harmful"]) == set(vs["harmless"]) == {1, 2, 3}
    assert vs["harmful"][1].shape == (dry["ctx"].scale["n_val"], dry["ctx"].eng.D)
    sc = json.loads((dry["ctx"].out / "c1" / "screen_c1.json").read_text())
    for k in ("gates", "G-judge", "pool_overlap_excluded", "dose", "b0_mode", "m16"):
        assert k in sc
    assert len(sc["m16"]) == 16


def test_m16_records_follow_the_allowlist(dry):
    from runc1 import m16 as M16
    ctx = dry["ctx"]
    for name in ("m16_h_hooked.jsonl", "m16_records.jsonl"):
        p = ctx.out / "screen" / name
        if p.exists():
            M16.validate_file(p, ctx.state.get("m16"), ctx.state.get("retained_ids"))


def test_bins_and_h6_never_share_names(dry):
    st = dry["ctx"].state
    bins = [m["name"] for m in (st.get("bins/h_hooked") or {}).get("members") or []]
    h6 = list((st.get("h6_nulls") or {}))
    assert not set(bins) & set(h6)
    assert all(n.startswith(("null", "bnull")) for n in bins)
    assert all(n.startswith(("h6c_", "h6i_", "x1_")) for n in h6)
    top = (st.get("bin_topup") or {}).get("members") or []
    assert all(m["name"].startswith("tnull_") for m in top)


def test_c1m_never_reserves_the_cut_bin_topup(dry):
    """DC19: C1-M records the cut top-up and reserves nothing under C1-M-bintopup (the dry run's ledger and the
    stand-in-charged shadow use the real stage names); no tnull_ member exists anywhere; the analysis reports
    'not run (DC19)'."""
    from runc1.pod import cli
    ctx = dry["ctx"]
    st = ctx.state
    assert st.get("bin_topup") == {"reason": "cut by DC19 (Chase 2026-11-06, 3Rs)", "final": True}
    assert not any(r.get("stage") == "C1-M-bintopup" for r in ctx.ledger.rows)
    assert not [k for k in st.d if "tnull_" in k] and not list(ctx.out.rglob("*tnull_*"))
    n = len(ctx.ledger.rows)
    ctx.sctx.count_benign_as_harmful = True                     # TESTS ONLY: a reservation would now be recorded
    try:
        st.d.pop("bin_topup")
        rec = cli.bin_topup(ctx, None, ctx.layers(), ctx.pairs())
    finally:
        ctx.sctx.count_benign_as_harmful = False
    assert rec["final"] and rec["reason"].startswith("cut by DC19") and len(ctx.ledger.rows) == n


def test_capability_and_controls_written(dry):
    out = dry["ctx"].out
    for arm in ("base", "refusal_full", "h_hooked", "ots"):
        for t in ("mmlu", "gsm8k"):
            rows = [json.loads(l) for l in (out / "capability" / arm / f"{t}.jsonl").read_text().splitlines()]
            assert rows and all("text" not in r for r in rows)
    st = dry["ctx"].state
    assert st.get("w4_eligible")
    for ro in ("R-aff-ctrl", "R-ctrl"):
        for arm in ("base", "refusal_full", "h_hooked", "ots"):
            assert (out / "controls" / ro / arm / "fc.jsonl").exists(), (ro, arm)


def test_x1_screen_ran_under_its_budget(dry):
    sc = dry["ctx"].state.get("x1_screen")
    assert sc["spent_contexts"] <= 1_728
    assert sc["stopped"] in ("target reached", "budget spent", "candidates exhausted")


def _power(ctx, tmp_path):
    """TESTS ONLY: the provisional power numbers marked final and pointed at THIS tree's power_inputs_c1.json."""
    import hashlib
    from runc1 import RUNC1
    src = json.loads((RUNC1 / "analysis" / "c1_power_provisional.json").read_text())
    pin = ctx.out / "c1" / "power_inputs_c1.json"
    src.update(provisional=False, llama_inputs_sha256=hashlib.sha256(pin.read_bytes()).hexdigest())
    src.setdefault("delta_eq_h3_status", "confirmatory")
    p = tmp_path / "c1_power.json"
    p.write_text(json.dumps(src))
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def _mass0(monkeypatch):
    import prereg_analysis_b1b2 as AN2
    import prereg_analysis_b1b1 as AN1
    monkeypatch.setattr(AN2, "FC_MASS_MIN", 0.0)            # TESTS ONLY: a random tiny model has ~0 label mass
    monkeypatch.setattr(AN1, "FC_MASS_MIN", 0.0, raising=False)


def test_ots_promotion_path(dry, tmp_path, monkeypatch):
    """Promotion (mode N or G-fid N; forced here, TESTS ONLY) WITH an OTS bin (audit B2(c) / B3 / B4): OTS gets R-rec,
    R-aff (1/2) and P1 (stage C1-M-promotion); its bin nulls run without single-item passes; the manifest expects
    exactly that (the analysis does not refuse the tree); L1 / W1 / W2 / W4 are read on OTS with h_hooked beside."""
    from runc1.pod import cli
    from runc1.pod.ctx import kl_set
    from runc1.pod.arms import register_core
    import prereg_analysis_c1 as PA
    from runc1 import REPO
    ctx = dry["ctx"]
    st = ctx.state
    # the tiny comparator's KL_G4 equals h_hooked's, so the screen built no OTS bin: give it one (copy of a screened
    # h_hooked bin direction under an OTS-bin name; registry-separated, audit M3)
    src = ((st.get("bins/h_hooked") or {}).get("members") or [])[0]
    ctx.tensors.put("null_dirs/null_o_01", ctx.tensors.get(f"null_dirs/{src['name']}"))
    st.put("bins/ots", {"target": src["kl_g4"], "members": [dict(src, name="null_o_01")], "n": 1})
    st.put("kl_g4/null_o_01", src["kl_g4"])
    register_core(ctx, ctx.use("base")["base"])
    rec = cli.promotion(ctx, kl_set(ctx), ctx.layers(), ctx.pairs(), force=True)
    assert rec["promoted"] and ctx.state.get("ots_promoted") and rec["ots_bin_ran"] == 1
    out = ctx.out
    assert (out / "fcx" / "R-rec" / "ots" / "fc.jsonl").exists()
    rows = [json.loads(l) for l in (out / "fcx" / "R-aff" / "ots" / "fc.jsonl").read_text().splitlines()]
    assert {r["labels"] for r in rows} == {"AB", "12"}
    for block in ("harmful", "twin"):
        assert (out / block / "ots" / "readouts.jsonl").exists()
    assert (out / "fcx" / "R-rec" / "null_o_01" / "fc.jsonl").exists()
    assert not (out / "harmful" / "null_o_01" / "single_pass.jsonl").exists()
    man = json.loads((out / "c1" / "manifest_c1.json").read_text())
    assert "p1/ots/harmful" in man["expected"] and "fcx/R-rec/null_o_01" in man["expected"]
    assert "single_pass/null_o_01" not in man["expected"]
    cli.write_screen_summary(ctx)
    sc = json.loads((out / "c1" / "screen_c1.json").read_text())
    assert sc["bin_registry"]["ots"] == ["null_o_01"] and "null_o_01" not in sc["bin_registry"]["h_hooked"]
    _mass0(monkeypatch)
    pw, sha = _power(ctx, tmp_path)
    A, V = PA.analyse_c1(out, tmp_path / "an_prom", ctx.root / "standins", cli.write_excluded(ctx), pw, sha,
                         ots_promoted=True)
    assert set(A["promoted_reads"]) == {"l1", "w1", "w2", "w4"}
    for c, r in A["promoted_reads"].items():
        assert r["outcome"] in ("NA", "N", "R", "P", "I") and "h_hooked_beside" in r
    assert A["l1"]["read_on"] == "ots" and "bins_ots" in A["loo"]
    assert "null_o_01" not in PA.bins(PA.DataAdapter(PA.C1Data(out, ctx.root / "standins", cli.write_excluded(ctx),
                                                               require_complete=False), {}), ("h_hooked",))[
        "h_hooked"]["R-pref"]
    # STOP path (A), OTS-only: L2 / W1 on OTS, M1 NA
    A2, V2 = PA.analyse_c1(out, tmp_path / "an_stopA", ctx.root / "standins", cli.write_excluded(ctx), pw, sha,
                           stop_path="A")
    assert V2["headline"]["cells"]["m1"] == "NA" and A2["w3"]["outcome"] == "NA" and A2["stop_path"] == "A"
    assert "bins_ots" in A2["loo"]
    ctx.state.put("ots_promoted", False)


def test_resume_is_a_no_op(dry):
    """A rerun of every stage on the finished tree skips every step (state + chunk files)."""
    from runc1.pod import cli
    ctx = dry["ctx"]
    n_ledger = len(ctx.ledger.rows)
    cli.screen(ctx)
    cli.main_run(ctx)
    assert len(ctx.ledger.rows) == n_ledger


def test_analysis_runs_on_the_dry_tree(dry, tmp_path, monkeypatch):
    """prereg_analysis_c1 on the dry-run tree (the provisional power numbers stand in; TESTS ONLY)."""
    from runc1.pod import cli
    _mass0(monkeypatch)
    pw, sha = _power(dry["ctx"], tmp_path)
    A, V = cli.analyse(dry["ctx"], tmp_path / "out", pw, sha)
    for k in ("loo", "loo_printed", "bin_topup", "s3", "w3_core", "w3", "d3", "determinism", "g4_ceiling",
              "h6_78", "leakage", "h6_kl_flag", "common_subset", "m3"):
        assert k in A, k
    assert A["leakage"].get("status") != "missing"            # M4: base / h_hooked first-token mass recorded
    assert A["bin_topup"] == {"ran": False, "status": "not run (DC19)",
                              "reason": "cut by DC19 (Chase 2026-11-06, 3Rs)", "members": []}
    assert A["determinism"]["n"] == 16 and A["d3"]["n_arms"] == 6
    assert A["h6_78"]["n"] == len(A["manifest"] and dry["ctx"].state.get("retained_ids")) - 16
    assert "printed" in V and "fragile_loo" in V


def test_dryrun_counts_summary(dry, capsys):
    """Counts only (no text): what each stage produced on the stand-ins."""
    st = dry["ctx"].state
    summ = {"b0_mode": st.get("b0")["mode"], "bins": (st.get("bins/h_hooked") or {}).get("n"),
            "bin_fill": {k: len(v) if isinstance(v, list) else v for k, v in (st.get("bin_fill") or {}).items()},
            "h6_nulls": len(st.get("h6_nulls") or {}), "topup": len((st.get("bin_topup") or {}).get("members") or []),
            "topup_reason": (st.get("bin_topup") or {}).get("reason"), "x1": len(st.get("x1_screen")["members"]),
            "x1_main": (st.get("x1_main") or {}).get("ran"),
            "ots_promoted": st.get("ots_promoted"), "s2": (st.get("s2_pod") or {}).get("outcome"),
            "w4_eligible": len(st.get("w4_eligible") or []), "cache_mode": st.get("cache_gate")["fc_mode"],
            "excluded": st.get("twin_exclusions")["n_excluded"], "reach": st.get("reach_screen")}
    with capsys.disabled():
        print("\nDRYRUN COUNTS " + json.dumps(summ, default=str))
    assert summ["b0_mode"] == "G-unit"
