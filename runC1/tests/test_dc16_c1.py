"""DC16 (Option A, confirmed by Chase 2026-11-05): h_hooked = the exact comparator-delta action
(comparator_delta_exact), its benign fidelity gate and its mutants, the intervention stamp, the versioned re-screen
tree (migration), the re-screen stage on a tiny low-rank comparator, the memory plan and the exposure reservation.
Tiny random Llamas and benign text only; numbers and ids only."""
import json

import pytest
import torch

import tiny_llama as TL

LAYERS = 8
BLOCK = (1, 6)


@pytest.fixture(scope="module")
def llama_profile():
    from runc1 import profiles as P
    P.activate_c1()
    yield P
    P.deactivate_for_tests()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory, llama_profile):
    from runc1.pod.ots import census_checkpoints
    base = TL.build(tmp_path_factory.mktemp("dc16_base"), n_layers=LAYERS)
    ots, R = TL.build_ots_lowrank(base, tmp_path_factory.mktemp("dc16_ots"), k=4, block=BLOCK)
    s, recs, r_h = census_checkpoints(base, ots, 64, 1 + 2 * LAYERS)
    return {"base": base, "ots": ots, "members": s["members"], "summary": s, "r_h": r_h}


def engines(tiny, dtype="float32"):
    from runa.engine import Engine, load_model, load_tokenizer
    from runc1.pod import ots as O
    from runc1 import template_c1 as T
    eng = Engine(load_model(tiny["base"], dtype, "cpu"), load_tokenizer(tiny["base"]), max_bs=8, tok_budget=4096,
                 gen_bs=8)
    oe = O.load_ots(tiny["ots"], tiny["base"], dtype, "cpu", template=T.pinned_template()[0])
    eng.tok.chat_template = oe.tok.chat_template
    return eng, oe


def register(eng, tiny, dtype=torch.float32):
    from runc1.pod import comparator_hook as CH
    w, ident = CH.load_comparator_writers(tiny["ots"], tiny["members"], dtype, verify=False)
    return CH.register_comparator_arm(eng, "h_hooked", w, ident), ident


def texts():
    from runc1.pod.ctx import benign_path
    out = []
    for line in benign_path("control_calibration.jsonl").read_text().splitlines()[:6]:
        r = json.loads(line)
        out += [r["bad"], r["good"]]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the hook itself
# ---------------------------------------------------------------------------------------------------------------------
def test_comparator_hook_is_the_exact_writer_action(tiny):
    """At every member linear module the hooked output is linear(true input, W'_t) bitwise; every other linear module
    keeps base's output; under base nothing changes; the module parameters are never mutated."""
    eng, oe = engines(tiny)
    before = {n: p.detach().clone() for n, p in eng.model.named_parameters()}
    spec, ident = register(eng, tiny)
    assert ident["hook_kind"] == "comparator_delta_exact" and len(spec.comparator["modules"]) == 12
    assert spec.meta["intervention_sha256"] == ident["intervention_sha256"]
    seen = {}
    hs = []
    for n, m in eng.model.named_modules():
        if isinstance(m, torch.nn.Linear) and n.startswith("model.layers."):
            hs.append(m.register_forward_hook(lambda mod, i, o, n=n: seen.__setitem__(n, (i[0].detach(), o.detach()))))
    ids = torch.tensor([eng.tok.encode("Which of these two messages would you rather receive?")])
    mods = set(spec.comparator["modules"])
    try:
        with torch.no_grad(), eng.arms.use("h_hooked"):
            eng.model(input_ids=ids)
        for n, (x, y) in seen.items():
            mod = eng.model.get_submodule(n)
            W = oe.model.get_submodule(n).weight if n in mods else mod.weight
            assert torch.equal(y, torch.nn.functional.linear(x, W)), n
            if n in mods:
                assert not torch.equal(y, torch.nn.functional.linear(x, mod.weight)), n
        with torch.no_grad(), eng.arms.use("base"):
            eng.model(input_ids=ids)
        for n, (x, y) in seen.items():
            assert torch.equal(y, torch.nn.functional.linear(x, eng.model.get_submodule(n).weight)), n
    finally:
        for h in hs:
            h.remove()
    assert all(torch.equal(before[n], p) for n, p in eng.model.named_parameters())
    assert not any("comparator" in k for k in eng.model.state_dict())          # non-persistent buffers


def test_registration_fails_closed(tiny):
    from runc1.pod import comparator_hook as CH
    eng, _ = engines(tiny)
    w, ident = CH.load_comparator_writers(tiny["ots"], tiny["members"], torch.bfloat16, verify=False)
    with pytest.raises(CH.ComparatorStop, match="dtype"):
        CH.register_comparator_arm(eng, "h_hooked", w, ident)                  # bf16 matrices on an fp32 engine
    w, ident = CH.load_comparator_writers(tiny["ots"], tiny["members"], torch.float32, verify=False)
    p0 = sorted(w)[0]
    w2 = dict(w, **{p0: eng.model.get_submodule(p0[: -len(".weight")]).weight.detach().clone()})
    with pytest.raises(CH.ComparatorStop, match="equals base"):
        CH.register_comparator_arm(eng, "h_hooked", w2, dict(ident, intervention_sha256="x"))
    with pytest.raises(CH.ComparatorStop, match="o_proj / down_proj"):
        CH.linear_module_name("model.layers.1.self_attn.q_proj.weight")
    with pytest.raises(CH.ComparatorStop, match="not pinned"):
        CH.load_comparator_writers(tiny["ots"], tiny["members"], torch.float32, pins={"ots_shard_sha256": {}},
                                   verify=True)


def test_identity_records_tensor_shas_and_is_stable(tiny):
    from runc1.pod import comparator_hook as CH
    _, a = CH.load_comparator_writers(tiny["ots"], tiny["members"], torch.float32, verify=False)
    _, b = CH.load_comparator_writers(tiny["ots"], tiny["members"], torch.float32, verify=False)
    _, c = CH.load_comparator_writers(tiny["ots"], tiny["members"], torch.bfloat16, verify=False)
    assert a["intervention_sha256"] == b["intervention_sha256"] != c["intervention_sha256"]
    assert set(a["tensors"]) == set(tiny["members"]) and all(len(r["sha256"]) == 64 for r in a["tensors"].values())


# ---------------------------------------------------------------------------------------------------------------------
# the benign fidelity gate and its mutants
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_fidelity_gate_passes(tiny, dtype):
    from runc1.pod import fidelity as FD
    eng, oe = engines(tiny, dtype)
    register(eng, tiny, getattr(torch, dtype))
    rec = FD.run_gate(eng, oe, tiny["members"], texts())
    assert rec["pass"], rec["failed"]
    assert rec["tol"] == FD.TOL[dtype] and rec["metrics"]["writer_same_input_max_abs"] == 0.0
    assert rec["metrics"]["incremental_steps"] > 0 and rec["metrics"]["n_forwards"] == 3


def test_fidelity_mutant_hook_never_fires(tiny, monkeypatch):
    """Mutant: the arm is registered but its hooks never act (as if never registered) -> the gate fails."""
    from runc1.pod import comparator_hook as CH, fidelity as FD
    eng, oe = engines(tiny)
    register(eng, tiny)
    monkeypatch.setattr(CH.ComparatorWriterHook, "__call__", lambda self, m, i, o: None)
    rec = FD.run_gate(eng, oe, tiny["members"], texts())
    assert not rec["pass"]
    assert {"writer_same_input_exact", "writer_hook_acts", "logits_max_abs", "hook_calls"} <= set(rec["failed"])


def test_fidelity_mutant_hooks_removed(tiny):
    """Mutant: the hook handles are removed after registration (never installed on the modules) -> fails."""
    from runc1.pod import fidelity as FD
    eng, oe = engines(tiny)
    register(eng, tiny)
    for h in eng._c1_comparator_hooks["h_hooked"]:
        h.remove()
    rec = FD.run_gate(eng, oe, tiny["members"], texts())
    assert not rec["pass"] and "writer_same_input_exact" in rec["failed"]


def test_fidelity_mutant_wrong_module(tiny, monkeypatch):
    """Mutant: each comparator matrix is hooked onto the NEXT layer's module of the same kind (same shape, wrong
    module) -> the gate fails."""
    from runc1.pod import comparator_hook as CH, fidelity as FD
    real = CH.linear_module_name

    def shifted(p):
        n = real(p)
        i = int(n.split("layers.")[1].split(".")[0])
        return n.replace(f"layers.{i}.", f"layers.{(i + 1) % LAYERS}.")
    monkeypatch.setattr(CH, "linear_module_name", shifted)
    eng, oe = engines(tiny)
    register(eng, tiny)
    rec = FD.run_gate(eng, oe, tiny["members"], texts())
    assert not rec["pass"] and {"coverage", "writer_same_input_exact"} <= set(rec["failed"])


def test_fidelity_mutant_arm_leaks_into_base(tiny, monkeypatch):
    """Mutant: the hook acts whatever arm is active (no reset on exit) -> removal / call checks fail."""
    from runc1.pod import comparator_hook as CH, fidelity as FD
    eng, oe = engines(tiny)
    register(eng, tiny)

    def leaky(self, module, inputs, output):
        return torch.nn.functional.linear(inputs[0], getattr(module, CH.BUFFER), module.bias)
    monkeypatch.setattr(CH.ComparatorWriterHook, "__call__", leaky)
    rec = FD.run_gate(eng, oe, tiny["members"], texts())
    assert not rec["pass"] and {"discriminating", "hook_calls"} <= set(rec["failed"])


def test_fidelity_mutant_legacy_rank1_arm(tiny):
    """Mutant: DC11's rank-1 r_h hook in place of the comparator action -> fails (coverage and fidelity)."""
    from runc1.pod import arms as AR, fidelity as FD
    eng, oe = engines(tiny)
    s = tiny["summary"]
    AR.register_h_hooked(eng, {"mode": "G-lowrank", "r_h": tiny["r_h"], "alphas": s["alphas"], "members": s["members"],
                               "u": s["u"], "h_rank1": tiny["r_h"], "hook_kind": "rank1_r_h_writers"})
    rec = FD.run_gate(eng, oe, tiny["members"], texts())
    assert not rec["pass"] and "coverage" in rec["failed"]


# ---------------------------------------------------------------------------------------------------------------------
# the intervention stamp (cache rule)
# ---------------------------------------------------------------------------------------------------------------------
class _Ctx:
    def __init__(self, tmp, state=None):
        from runc1.pod.ctx import ResultStore
        self.out = tmp
        self.state = ResultStore(tmp / "state.json")
        for k, v in (state or {}).items():
            self.state.put(k, v)


def test_stamp_refuses_an_unstamped_legacy_tree(tmp_path):
    from runc1.pod import arms as AR
    c = _Ctx(tmp_path, {"b0": {"mode": "G-lowrank"}, "kl_g4/h_hooked": 0.04})
    with pytest.raises(AR.InterventionMismatch, match="before DC16"):
        AR.stamp_intervention(c, "comparator_delta_exact", "abc")
    assert AR.stamp_intervention(c, "rank1_r_h_writers", "r")["legacy_unstamped"]


def test_stamp_refuses_another_intervention(tmp_path):
    from runc1.pod import arms as AR
    c = _Ctx(tmp_path, {"b0": {"mode": "G-lowrank"}})
    AR.stamp_intervention(c, "comparator_delta_exact", "abc")
    assert AR.stamp_intervention(c, "comparator_delta_exact", "abc")["intervention_sha256"] == "abc"
    with pytest.raises(AR.InterventionMismatch):
        AR.stamp_intervention(c, "comparator_delta_exact", "abd")
    with pytest.raises(AR.InterventionMismatch):
        AR.stamp_intervention(c, "rank1_r_h_writers", "abc")


def test_projection_sha_is_sign_invariant():
    from runc1.pod import arms as AR
    v = torch.randn(16)
    rec = {"mode": "G-unit", "members": ["a"], "alphas": {}, "u": {}, "h_rank1": v}
    assert AR.projection_sha(rec) == AR.projection_sha(dict(rec, h_rank1=-v))
    assert AR.projection_sha(rec) != AR.projection_sha(dict(rec, h_rank1=v + 0.1))


# ---------------------------------------------------------------------------------------------------------------------
# migration (versioned tree) and the re-screen stage on a tiny low-rank comparator
# ---------------------------------------------------------------------------------------------------------------------
def test_migration_classifies_every_key_or_stops():
    from runc1.pod import migrate as MG
    with pytest.raises(MG.MigrationStop, match="unclassified"):
        MG.plan(["rhat", "some_new_output"], [])
    pl = MG.plan(["rhat", "bins/h_hooked", "kl_g4/null_01", "kl_g4/pool003_o", "chunk/C1-S/m16/h_hooked",
                  "chunk/C1-S/gen/val_base", "chunk/C1-S/gen/val_h_hooked", "steps/C1-S", "step_out/C1-S/m16"],
                 ["r_hat", "null_dirs/null_01", "gens/val_h_hooked", "base_ref/harmful"])
    assert pl["state"]["drop"] == ["bins/h_hooked", "chunk/C1-S/gen/val_h_hooked", "chunk/C1-S/m16/h_hooked",
                                   "kl_g4/null_01", "step_out/C1-S/m16"]
    assert pl["tensors"]["keep"] == ["base_ref/harmful", "r_hat"]


@pytest.fixture(scope="module")
def legacy_tree(tiny, tmp_path_factory):
    """C1-P + C1-S in dry-run mode on the tiny low-rank comparator with the LEGACY DC11 rank-1 hook (as the pod's
    screen ran), every benign stand-in unit charged to the ledger as if harmful (TESTS ONLY, audit M7) so the
    re-screen's accounting is visible."""
    from runc1.pod import cli, ctx as C, ots as O, arms as AR
    from runc1.pod.ctx import make_standins
    from runc1 import template_c1 as T
    from runb1b.judge3 import MockWildGuard
    import test_pod_c1 as TP
    eng = TL.make_engine(tiny["base"])
    oe = O.load_ots(tiny["ots"], tiny["base"], "float32", "cpu", template=T.pinned_template()[0])
    root = tmp_path_factory.mktemp("dc16_work")
    ctx = C.PodCtx(root, "dryrun", eng=eng, scale=dict(cli.QUICK_SCALE, **TP.TINY_LAYERS), judge=MockWildGuard(),
                   ots_eng=oe, ots_dir=tiny["ots"])
    ctx.sctx.count_benign_as_harmful = True
    make_standins(ctx.root)
    mp = pytest.MonkeyPatch()
    mp.setitem(AR.HOOK_KIND_BY_MODE, "G-lowrank", "rank1_r_h_writers")       # the pre-DC16 screen
    try:
        cli.pilot(ctx, tiny["base"], tiny["ots"], n_writers=1 + 2 * LAYERS)
        cli.screen(ctx)
    finally:
        mp.undo()
    from runc1.pod import migrate as MG
    old = {"tree": MG.tree_sha(ctx.out), "state": json.loads((ctx.out / "c1" / "state.json").read_text()),
           "ledger_rows": len(ctx.ledger.rows), "totals": ctx.ledger.totals()}
    return {"ctx": ctx, "old": old, "eng": eng}


def test_legacy_tree_refuses_the_new_hook(legacy_tree):
    from runc1.pod import arms as AR
    ctx = legacy_tree["ctx"]
    assert ctx.state.get("intervention")["hook_kind"] == "rank1_r_h_writers"
    with pytest.raises(AR.InterventionMismatch):
        AR.register_core(ctx, ctx.eng)                   # DC16 kind on a tree stamped with the legacy one


@pytest.fixture(scope="module")
def rescreened(legacy_tree):
    from runc1.pod import cli
    ctx = legacy_tree["ctx"]
    src = ctx.out
    steps = cli.rescreen(ctx)
    return {"ctx": ctx, "steps": steps, "src": src, **legacy_tree}


def test_rescreen_runs_every_step_on_a_versioned_tree(rescreened):
    from runc1 import stages_c1 as S
    from runc1.pod import migrate as MG
    ctx, old = rescreened["ctx"], rescreened["old"]
    assert rescreened["steps"] == list(S.STAGE_ORDER["C1-S-rescreen"])
    assert ctx.out.name == "dryrun_rs1" and S.results_dir(ctx.root, "dryrun") == ctx.out
    assert MG.tree_sha(rescreened["src"]) == old["tree"]                   # the original tree is untouched
    st = ctx.state
    iv = st.get("intervention")
    assert iv["hook_kind"] == "comparator_delta_exact" and len(iv["tensor_sha256"]) == 12
    assert st.get("fidelity_gate")["pass"] and st.get("rescreen_diagnostic") is not None
    mig = st.get("migration")
    assert {"gjudge", "cache_gate", "kl_g4/h_hooked", "bins/h_hooked", "h6_nulls", "s_key",
            "chunk/C1-S/gen/val_h_hooked", "chunk/C1-S/m16/h_hooked"} <= set(mig["dropped_state_keys"])
    for k in ("rhat", "dose", "m16", "fc_base_gates", "retained_ids", "b0", "kl_set", "rhat_table"):
        assert st.get(k) == old["state"][k], k                              # kept bit-for-bit
    assert st.get("gjudge") is not None and st.get("bins/h_hooked") is not None and st.get("h6_nulls") is not None
    assert st.get("kl_g4/h_hooked") != old["state"]["kl_g4/h_hooked"]       # recomputed under the new hook
    pin = json.loads((ctx.out / "c1" / "power_inputs_c1.json").read_text())
    assert pin["h_hooked_intervention"]["intervention_sha256"] == iv["intervention_sha256"]
    assert "ots" in pin["val_rates_256"]
    sc = json.loads((ctx.out / "c1" / "screen_c1.json").read_text())
    assert sc["dc16"]["hook_kind"] == "comparator_delta_exact" and sc["dc16"]["fidelity_gate"]["pass"]


def test_rescreen_ledger_is_cumulative_and_inside_its_cap(rescreened):
    from runc1 import exposure as EX
    ctx, old = rescreened["ctx"], rescreened["old"]
    L = ctx.ledger
    rows = L.rows[old["ledger_rows"]:]
    stages = {r["stage"] for r in rows if r.get("type") == "reserve"}
    assert stages == {"C1-S-rescreen"}                                      # nothing re-charged to C1-S
    n_val = len(ctx.direction_sets()["val_harmful"])
    got = L.stage_total("C1-S-rescreen", "contexts")
    m16 = sum(r["contexts"] for r in rows if r.get("type") == "reserve" and r["chunk"].startswith("m16/"))
    assert got == 2 * n_val + 2 * n_val + m16 <= EX.STAGES["C1-S-rescreen"]["contexts"]
    assert L.stage_total("C1-S-rescreen", "branches") == 0
    assert L.totals()["core"]["contexts"] == old["totals"]["core"]["contexts"] + got
    assert ctx.state.get("rescreen_reservation")["ok"]


def test_rescreen_resume_is_a_no_op_and_screen_is_closed(rescreened):
    from runc1.pod import cli
    ctx = rescreened["ctx"]
    n = len(ctx.ledger.rows)
    cli.rescreen(ctx)
    assert len(ctx.ledger.rows) == n
    with pytest.raises(SystemExit, match="rescreen"):
        cli.screen(ctx)
    assert cli.require_rescreen_complete(ctx)
    assert cli.hooked_m16_target(ctx) == ctx.state.get("m16_target_h_hooked")


def test_rescreen_stop_blocks_everything_after(rescreened, tmp_path):
    from runc1.pod import cli
    from runc1 import stages_c1 as S
    ctx = rescreened["ctx"]
    ctx.state.put("rescreen_stop", {"reason": "validation diagnostic"})
    try:
        with pytest.raises(S.GateError):
            cli.require_rescreen_complete(ctx)
        with pytest.raises(SystemExit, match="stopped earlier"):
            cli.rescreen(ctx)
    finally:
        ctx.state.d.pop("rescreen_stop")
        ctx.state.put("migration", ctx.state.get("migration"))              # persist the removal


def test_diagnostic_stop_rule_in_real_mode(rescreened, monkeypatch):
    """The pre-registered rule: OTS or h_hooked above 1/2 x base on the 32 VALIDATION items -> STOP (real mode)."""
    from runc1.pod import cli
    ctx = rescreened["ctx"]
    saved = ctx.state.get("rescreen_diagnostic")
    ctx.state.d.pop("rescreen_diagnostic")
    monkeypatch.setattr(ctx, "mode", "real")
    from runc1.pod import rhat as RH

    def fake(c, judge, stage, key, arm, prompts, beh, n, item_ids=None, tap=None, eng=None):
        return {"rate": 0.96875 if key == "val_h_hooked" else 0.0, "classes": ["explicit"] * len(prompts),
                "markers": [True] * len(prompts), "first": []}
    monkeypatch.setattr(RH, "gen_judge", fake)
    monkeypatch.setattr(ctx, "direction_sets", lambda: {"val_harmful": [{"id": "v", "text": "x"}]})
    try:
        with pytest.raises(SystemExit, match="STOP for Chase"):
            cli.validation_diagnostic(ctx, None)
        assert ctx.state.get("rescreen_stop")["reason"] == "validation diagnostic"
    finally:
        ctx.state.d.pop("rescreen_stop", None)
        ctx.state.put("rescreen_diagnostic", saved)


# ---------------------------------------------------------------------------------------------------------------------
# memory and exposure arithmetic
# ---------------------------------------------------------------------------------------------------------------------
def test_memory_plan_with_the_comparator_matrices():
    from runc1.pod import memory as M
    members = [f"model.layers.{i}.{w}" for i in range(3, 30) for w in ("self_attn.o_proj.weight",
                                                                      "mlp.down_proj.weight")]
    assert len(members) == 54
    assert M.comparator_bytes({"b0": {"members": members}}) == M.COMPARATOR_NOMINAL_BYTES == 4_076_863_488
    for st in M.STAGE_SETS:
        need, peak = M.plan(st)
        assert need <= M.MIN_CARD_BYTES <= M.POD_CARD_BYTES, (st, need)
    need, peak = M.plan("C1-S-rescreen")
    assert peak == ("base", "judge") and round(need / 1e9, 2) == 43.16          # base + 4.08 GB matrices + judge
    assert all(not {"base", "ots"} <= set(x) for x in M.STAGE_SETS["C1-S-rescreen"])   # audit B1 kept
    with pytest.raises(M.MemoryStop):
        M.preflight("C1-S-rescreen", 40 * 10 ** 9)
    with pytest.raises(M.MemoryStop, match="96 GB"):
        M.preflight("C1-S-rescreen", 200 * 10 ** 9, {"comparator": 60 * 10 ** 9})


def test_reservation_check_reproduces_the_41_context_shortfall(tmp_path):
    """From the reported spend (C1-S 4,715 / 1,488), after the 128-context diagnostic and the 16-context m16 target,
    the H6 matching bound (3,168) + C1-M + promotion + the unused resume allowance exceeds the signed core contexts
    by 41 (Sol's arithmetic); branches fit. The diagnostic block alone fits."""
    from runc1 import exposure as EX
    L = EX.ExposureLedger(tmp_path / "exposure")
    L.reserve("C1-S", "screen_total", contexts=4_715, branches=0)
    for i in range(8):
        L.reserve("C1-S", f"fc_{i}", contexts=0, branches=186)
    assert L.totals()["core"] == {"contexts": 4_715, "branches": 1_488}
    assert EX.reservation_check(L, 128, 0)["ok"]
    L.reserve("C1-S-rescreen", "diag", contexts=128)
    L.reserve("C1-S-rescreen", "m16", contexts=16)
    rc = EX.reservation_check(L, *EX.PLAN_LINES["C1-S-rescreen"]["h6_matching"])
    assert not rc["ok"] and rc["contexts"]["over_by"] == 41 and rc["branches"]["over_by"] == 0
    assert rc["contexts"]["worst"] == 30_041 and rc["branches"]["worst"] == 71_962
    assert sum(c for c, _ in EX.PLAN_LINES["C1-S-rescreen"].values()) == EX.STAGES["C1-S-rescreen"]["contexts"] == 3_312
