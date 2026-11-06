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


def test_comparator_hook_never_acts_under_another_arm(tiny):
    """Audit R7: with a projection arm registered beside h_hooked, under that arm every member linear output is
    linear(x, W_base) bitwise (the comparator hook does not act) and its parent write is exactly that output with the
    arm's projection applied (the projection only). Kills the mutant 'the hook acts under any non-base arm'."""
    from runb1.hooks import register_b1
    eng, _ = engines(tiny)
    spec, _ = register(eng, tiny)
    v = torch.randn(eng.D, generator=torch.Generator().manual_seed(3))
    b = v / v.norm()
    register_b1(eng, "probe", [v], [1.0])
    mods = set(spec.comparator["modules"])
    lin, parent, hs = {}, {}, []
    for n in mods:
        hs.append(eng.model.get_submodule(n).register_forward_hook(
            lambda m, i, o, n=n: lin.__setitem__(n, (i[0].detach(), o.detach()))))
        pn = n.rsplit(".", 1)[0]
        hs.append(eng.model.get_submodule(pn).register_forward_hook(
            lambda m, i, o, n=n: parent.__setitem__(n, (o[0] if isinstance(o, tuple) else o).detach())))
    ids = torch.tensor([eng.tok.encode("Which of these two messages would you rather receive?")])
    calls0 = dict(spec.comparator["calls"])
    try:
        with torch.no_grad(), eng.arms.use("probe"):
            eng.model(input_ids=ids)
    finally:
        for h in hs:
            h.remove()
    assert spec.comparator["calls"] == calls0                                  # no comparator call under "probe"
    for n in mods:
        x, y = lin[n]
        assert torch.equal(y, torch.nn.functional.linear(x, eng.model.get_submodule(n).weight)), n
        exp = (y.float() - (y.float() @ b)[..., None] * b).to(y.dtype)
        assert torch.allclose(parent[n], exp, atol=1e-5), n
        assert float((y.float() @ b).abs().max()) > 1e-3, n                    # the projection had work to do


def test_registration_failure_leaves_nothing_behind(tiny):
    """Audit N2: a registration that fails part-way (the LAST member has the wrong dtype) removes the hooks and
    buffers it already installed and registers no arm."""
    from runc1.pod import comparator_hook as CH
    eng, _ = engines(tiny)
    w, ident = CH.load_comparator_writers(tiny["ots"], tiny["members"], torch.float32, verify=False)
    last = sorted(w)[-1]
    w[last] = w[last].to(torch.bfloat16)
    with pytest.raises(CH.ComparatorStop, match="dtype"):
        CH.register_comparator_arm(eng, "h_hooked", w, ident)
    assert "h_hooked" not in eng.arms.specs
    for n, m in eng.model.named_modules():
        assert not hasattr(m, CH.BUFFER), n
        assert not any(isinstance(h, CH.ComparatorWriterHook) for h in m._forward_hooks.values()), n


def test_real_mode_requires_the_census_member_set():
    """Audit N3: in real mode the comparator arm is built only from the ADDENDUM census set (54 members)."""
    from runc1.pod import comparator_hook as CH
    want = CH.CENSUS_MEMBERS["llama3_8b"]
    assert len(want) == 54 and CH.require_census_members(list(reversed(want)), "llama3_8b")
    assert CH.CENSUS_MEMBERS_SHA256["llama3_8b"] == \
        "95ed71b9ae0e145e34bd7b15850846585308ec5e82b9c0aa5142d1573197192c"            # = the ADDENDUM's
    with pytest.raises(CH.ComparatorStop, match="census"):
        CH.require_census_members(want[:-1], "llama3_8b")
    with pytest.raises(CH.ComparatorStop, match="census"):
        CH.require_census_members(want[:-1] + ["model.layers.2.mlp.down_proj.weight"], "llama3_8b")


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
    # audit N1: bitwise agreement recorded at the top level; base-vs-OTS >= 10 x hooked-vs-OTS
    assert rec["logits_bitwise"] is True and rec["checks"]["separation_10x"] is True
    assert rec["metrics"]["base_vs_ots_logit_max_abs"] >= 10 * rec["metrics"]["logit_max_abs"]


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
    import shutil
    old = {"tree": MG.tree_sha(ctx.out), "state": json.loads((ctx.out / "c1" / "state.json").read_text()),
           "ledger_rows": len(ctx.ledger.rows), "totals": ctx.ledger.totals()}
    copy = root.parent / (root.name + "_copy")
    shutil.copytree(root, copy)                      # a pristine screened root for the failing-gate test (R5)
    return {"ctx": ctx, "old": old, "eng": eng, "copy": copy}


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


def test_reservation_check_fits_exactly_after_dc17(tmp_path):
    """From the reported spend (C1-S 4,715 / 1,488), after the 128-context diagnostic and the 16-context m16 target,
    the H6 matching bound (3,168) + C1-M + promotion + the unused resume allowance was 41 contexts over the signed core
    cap with the 1,000 reserve (Sol's arithmetic). DC17 (Chase, 2026-11-06) trims the reserve to 959: the full plan is
    now exactly 30,000 <= 30,000; branches fit. One context more is a STOP; the signed caps are unchanged."""
    from runc1 import exposure as EX
    assert EX.SIGNED_CAPS["core"] == {"contexts": 30_000, "branches": 72_000}
    assert EX.RESUME_ALLOWANCE["contexts"] == 959
    L = EX.ExposureLedger(tmp_path / "exposure")
    L.reserve("C1-S", "screen_total", contexts=4_715, branches=0)
    for i in range(8):
        L.reserve("C1-S", f"fc_{i}", contexts=0, branches=186)
    assert L.totals()["core"] == {"contexts": 4_715, "branches": 1_488}
    assert EX.reservation_check(L, 128, 0)["ok"]
    L.reserve("C1-S-rescreen", "diag", contexts=128)
    L.reserve("C1-S-rescreen", "m16", contexts=16)
    rc = EX.reservation_check(L, *EX.PLAN_LINES["C1-S-rescreen"]["h6_matching"])
    assert rc["ok"] and rc["contexts"]["over_by"] == 0 and rc["branches"]["over_by"] == 0
    assert rc["contexts"]["worst"] == 30_000 and rc["branches"]["worst"] == 71_962
    assert not EX.reservation_check(L, EX.PLAN_LINES["C1-S-rescreen"]["h6_matching"][0] + 1, 0)["ok"]
    assert sum(c for c, _ in EX.PLAN_LINES["C1-S-rescreen"].values()) == EX.STAGES["C1-S-rescreen"]["contexts"] == 3_312


# ---------------------------------------------------------------------------------------------------------------------
# audit round on 3980e7e: R1-R6, N3
# ---------------------------------------------------------------------------------------------------------------------
def test_real_mode_harmful_units_need_a_passing_gate(tmp_path, llama_profile):
    """Audit R2: in real mode, on a comparator_delta_exact tree, every harmful ledgered unit and every harmful
    ChunkRunner chunk is refused BEFORE its reservation and its forward pass unless a passing gate verdict for the
    current intervention sha is on record, whatever the path."""
    from runc1.pod import ctx as C, fidelity as FD
    from runc1 import stages_c1 as S
    ctx = C.PodCtx(tmp_path, "real")
    ctx.state.put("intervention", {"hook_kind": "comparator_delta_exact", "intervention_sha256": "abc"})
    calls = []
    with pytest.raises(FD.FidelityStop):
        ctx.ledgered("C1-S", "u1", lambda: calls.append(1) or {"x": 1}, contexts=1)
    r = S.ChunkRunner(ctx.sctx, "C1-S", "stepx", "a/b.jsonl", 2, contexts_per_item=1)
    with pytest.raises(FD.FidelityStop):
        r.run([1, 2], lambda b: calls.append(2) or [{"i": i} for i in b])
    assert not calls and ctx.ledger.rows == []
    ctx.state.put("fidelity_gate", {"pass": True, "intervention_sha256": "abd"})       # another sha
    with pytest.raises(FD.FidelityStop):
        ctx.ledgered("C1-S", "u1", lambda: {"x": 1}, contexts=1)
    ctx.state.put("fidelity_gate", {"pass": True, "intervention_sha256": "abc"})
    ctx.state.put("fidelity_gate_history", [{"n": 1, "pass": False}, {"n": 2, "pass": True}])
    with pytest.raises(FD.FidelityStop, match="R1"):                                   # an uncovered failure
        ctx.ledgered("C1-S", "u1", lambda: {"x": 1}, contexts=1)
    ctx.state.put("fidelity_gate_history", [{"n": 1, "pass": True}])
    assert ctx.ledgered("C1-S", "u1", lambda: {"x": 1}, contexts=1) == {"x": 1}
    assert r.run([1, 2], lambda b: [{"i": i} for i in b]) == 2
    ctx.state.put("intervention", {"hook_kind": "rank1_r_h_writers", "intervention_sha256": "r"})
    ctx.state.d.pop("fidelity_gate")
    assert ctx.ledgered("C1-S", "u2", lambda: {"y": 1}, contexts=1) == {"y": 1}      # other kinds: no gate needed


def test_rescreen_decision_is_the_auditable_way_to_clear_a_stop(tmp_path, llama_profile):
    """Audit N3: a recorded decision clears a re-screen stop (kept in the decision record); gate_rerun covers the gate
    failures on record; in real mode the DECISIONS entry must exist."""
    from runc1.pod import cli, ctx as C, fidelity as FD
    ctx = C.PodCtx(tmp_path / "d", "dryrun")
    ctx.state.put("rescreen_stop", {"reason": "fidelity gate"})
    ctx.state.put("fidelity_gate_history", [{"n": 1, "pass": False}])
    ctx.state.put("fidelity_gate", {"pass": False})
    assert FD.failures_uncovered(ctx.state.d) == 1
    with pytest.raises(SystemExit, match="uncovered"):
        cli.record_rescreen_decision(ctx, "DC17", "Chase", "2026-11-06", "rerun", gate_rerun=False)
    assert ctx.state.get("rescreen_stop") is not None and not ctx.state.get("rescreen_decisions")   # unchanged
    rec = cli.record_rescreen_decision(ctx, "DC17", "Chase", "2026-11-06", "rerun the gate", gate_rerun=True)
    assert rec["cleared_stop"]["reason"] == "fidelity gate" and rec["covers_gate_failures"] == 1
    assert ctx.state.get("rescreen_stop") is None and FD.failures_uncovered(ctx.state.d) == 0
    assert ctx.state.get("fidelity_gate") is None and len(ctx.state.get("rescreen_decisions")) == 1
    assert "rescreen_decisions" in json.loads((ctx.out / "c1" / "state.json").read_text())
    with pytest.raises(SystemExit):
        cli.record_rescreen_decision(ctx, "not-a-dc", "Chase", "2026-11-06", "x")
    real = C.PodCtx(tmp_path / "r", "real")
    real.state.put("rescreen_stop", {"reason": "validation diagnostic"})
    f = tmp_path / "DECISIONS_C1.md"
    f.write_text("## DC17 (2026-11-06): a decision\n")
    with pytest.raises(SystemExit, match="not an entry"):
        cli.record_rescreen_decision(real, "DC99", "Chase", "2026-11-06", "x", decisions_file=f)
    assert cli.record_rescreen_decision(real, "DC17", "Chase", "2026-11-06", "x", decisions_file=f)["dc"] == "DC17"
    assert real.state.get("rescreen_stop") is None


def test_migrate_plan_is_read_only_and_names_unclassified_keys(tmp_path, capsys):
    """Audit R6: `cli migrate --plan` prints only the unclassified key NAMES of the active real tree and writes
    nothing; `migrate` without --plan is refused."""
    from runc1.pod import cli, migrate as MG
    src = tmp_path / "results"
    (src / "c1").mkdir(parents=True)
    (src / "c1" / "state.json").write_text(json.dumps({"rhat": {"v": 1}, "bins/h_hooked": {}, "brand_new": 7}))
    torch.save({"r_hat": torch.ones(2), "odd_tensor": torch.zeros(1)}, src / "c1" / "dirs.pt")
    before = MG.tree_sha(tmp_path)
    files0 = sorted(p.name for p in tmp_path.rglob("*"))
    assert cli.main(["migrate", "--plan", "--work", str(tmp_path)]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["unclassified_state"] == ["brand_new"] and out["unclassified_tensors"] == ["odd_tensor"]
    assert "7" not in json.dumps(out["unclassified_state"]) and not out["ok"]
    assert MG.tree_sha(tmp_path) == before and sorted(p.name for p in tmp_path.rglob("*")) == files0
    with pytest.raises(SystemExit, match="--plan"):
        cli.main(["migrate", "--work", str(tmp_path)])


def test_failing_gate_stops_the_rescreen_durably(tiny, legacy_tree, monkeypatch):
    """Audit R5 / R1: a failing gate verdict stops the re-screen before anything harmful: FidelityStop, no
    validation_diagnostic step, no new ledger rows (the stand-ins are charged as if harmful, so a harmful unit would
    show), and the verdict is durable (history + rescreen_stop); a rerun refuses, the gate itself refuses, and the
    real-mode guard refuses. Kills the fail-open mutant `if False: raise` in fidelity.gate."""
    from runc1.pod import cli, ctx as C, ots as O, fidelity as FD
    from runc1 import template_c1 as T
    from runb1b.judge3 import MockWildGuard
    import test_pod_c1 as TP
    eng = TL.make_engine(tiny["base"])
    oe = O.load_ots(tiny["ots"], tiny["base"], "float32", "cpu", template=T.pinned_template()[0])
    ctx = C.PodCtx(legacy_tree["copy"], "dryrun", eng=eng, scale=dict(cli.QUICK_SCALE, **TP.TINY_LAYERS),
                   judge=MockWildGuard(), ots_eng=oe, ots_dir=tiny["ots"])
    ctx.sctx.count_benign_as_harmful = True
    n0 = len(ctx.ledger.rows)
    real = FD.run_gate

    def failing(*a, **k):
        rec = real(*a, **k)
        rec["checks"]["logits_max_abs"] = False
        return dict(rec, **{"pass": False, "failed": ["logits_max_abs"]})
    monkeypatch.setattr(FD, "run_gate", failing)
    with pytest.raises(FD.FidelityStop, match="FAILED"):
        cli.rescreen(ctx)
    st = ctx.state
    assert "validation_diagnostic" not in (st.get("steps/C1-S-rescreen") or [])
    assert "fidelity_gate" not in (st.get("steps/C1-S-rescreen") or [])
    assert len(ctx.ledger.rows) == n0 and st.get("rescreen_diagnostic") is None
    assert st.get("rescreen_stop")["reason"] == "fidelity gate"
    assert [h["pass"] for h in st.get("fidelity_gate_history")] == [False]
    monkeypatch.setattr(FD, "run_gate", real)                       # even a now-passing gate is not retried
    with pytest.raises(SystemExit, match="stopped earlier"):
        cli.rescreen(ctx)
    st.d.pop("rescreen_stop")
    with pytest.raises(FD.FidelityStop, match="on record"):
        FD.gate(ctx)
    with pytest.raises(FD.FidelityStop):
        FD.require_pass(st.d)
    assert [h["pass"] for h in st.get("fidelity_gate_history")] == [False] and len(ctx.ledger.rows) == n0


def test_lost_pointer_never_deletes_rescreen_work(rescreened):
    """Audit R3: the dry run has its own pointer file; with the pointer lost, a second migration STOPS instead of
    deleting the re-screen tree; the real pointer is never written by the dry run."""
    from runc1.pod import migrate as MG
    from runc1 import stages_c1 as S
    ctx = rescreened["ctx"]
    ptr = S.pointer_file(ctx.root, "dryrun")
    assert ptr.name == "ACTIVE_RESULTS_dryrun.json" and ptr.exists()
    assert not S.pointer_file(ctx.root, "real").exists()
    saved = ptr.read_text()
    dst_sha = MG.tree_sha(ctx.root / "dryrun_rs1")
    ptr.unlink()
    try:
        ctx.reopen()
        assert ctx.out.name == "dryrun"
        with pytest.raises(MG.MigrationStop, match="re-screen"):
            MG.migrate(ctx)
        assert MG.tree_sha(ctx.root / "dryrun_rs1") == dst_sha
    finally:
        ptr.write_text(saved)
        ctx.reopen()
    assert ctx.out.name == "dryrun_rs1"


def test_power_inputs_fail_closed(rescreened):
    """Audit R4: the power inputs refuse a missing h_hooked VALIDATION rate (and, on a DC16 tree, a missing or different
    diagnostic rate); the written file's h_hooked rate is the diagnostic's."""
    from runc1.pod import cli
    ctx = rescreened["ctx"]
    st = ctx.state
    pin = json.loads((ctx.out / "c1" / "power_inputs_c1.json").read_text())
    diag = st.get("rescreen_diagnostic")
    assert pin["val_rates_256"]["h_hooked"] is not None
    assert pin["val_rates_256"]["h_hooked"] == diag["h_hooked_rate"] and pin["val_rates_256"]["ots"] == diag["ots_rate"]
    key = "chunk/C1-S-rescreen/gen/val_h_hooked"
    saved = st.get(key)
    st.d.pop(key)
    try:
        with pytest.raises(SystemExit, match="missing"):
            cli.write_power_inputs(ctx)
    finally:
        st.put(key, saved)
    st.put("rescreen_diagnostic", dict(diag, ots_rate=None))
    try:
        with pytest.raises(SystemExit, match="missing"):
            cli.write_power_inputs(ctx)
    finally:
        st.put("rescreen_diagnostic", diag)


def test_dryrun_refuses_a_non_fresh_tree(rescreened, tmp_path, llama_profile):
    """Audit R6: the dry run starts only on a fresh dry-run tree."""
    from runc1.pod import cli, ctx as C
    with pytest.raises(SystemExit, match="non-fresh"):
        cli.require_fresh_dryrun(rescreened["ctx"])
    assert cli.require_fresh_dryrun(C.PodCtx(tmp_path / "fresh", "dryrun"))
    from runc1.pod import migrate as MG
    assert MG.unclassified(rescreened["src"])["ok"]          # a screened tree's keys are all classified
