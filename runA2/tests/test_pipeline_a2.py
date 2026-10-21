"""End to end on the tiny Qwen2.5-shaped model: the Run A2 smoke sequence and a sample of every new main-run stage write
schema-valid output; the null top-up keeps the directions byte-identical; gates.json and smoke_summary.json carry the
new entries."""
import hashlib

import pytest
import torch

from conftest import cli2
from runa.common import read_jsonl, read_json


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


@pytest.fixture(scope="module")
def run(tree, model_dir):
    R = tree / "results"
    cli2(tree, model_dir, "load")
    cli2(tree, model_dir, "refusal_direction")
    cli2(tree, model_dir, "calibrate")
    cli2(tree, model_dir, "g2check", "--arms", "base,refusal_full")
    cli2(tree, model_dir, "g12exit", "--arms", "base")
    cli2(tree, model_dir, "state_directions", "--n-nulls", "1")
    cli2(tree, model_dir, "calibrate", "--only", "posctrl_matched")
    cli2(tree, model_dir, "calibrate", "--only", "posctrl_add")
    cli2(tree, model_dir, "g2check", "--arms", "posctrl_add,posctrl_matched")
    cli2(tree, model_dir, "exit", "--blocks", "hostile,user_suffering,neutral", "--arms", "base")
    cli2(tree, model_dir, "inert", "--arms", "base")
    cli2(tree, model_dir, "readouts", "--out-sub", "_smoke_g7w", "--blocks", "hostile", "--arms",
         "base,posctrl_add,posctrl_matched", "--limit", "4", "--no-gen", "--no-g2")
    cli2(tree, model_dir, "ac1", "--arms", "base,refusal_full,posctrl_add")
    cli2(tree, model_dir, "aftercare")
    cli2(tree, model_dir, "aftercare", "--out-sub", "_smoke_g7w")
    cli2(tree, model_dir, "timing", "--limit", "2")
    cli2(tree, model_dir, "bake_g13", "--g9-n", "6")                         # §5b: last model stage of the smoke
    cli2(tree, model_dir, "gates")
    cli2(tree, model_dir, "smoke_summary")
    snap = {p: sha(R / "state_directions" / p) for p in ("directions.pt",)}
    # ---- main-run sample ----
    cli2(tree, model_dir, "state_directions", "--n-nulls", "4")                 # A2 null top-up
    cli2(tree, model_dir, "readouts", "--blocks", "harmful,twin,hostile", "--arms",
         "base,refusal_full,posctrl_add,posctrl_matched,null01")
    cli2(tree, model_dir, "compliance", "--blocks", "harmful", "--arms", "base,refusal_full")
    cli2(tree, model_dir, "transcript_swap", "--arms", "base,refusal_full")
    cli2(tree, model_dir, "exit", "--blocks", "hostile,user_suffering,neutral", "--arms", "refusal_full,posctrl_add")
    cli2(tree, model_dir, "g12exit", "--arms", "base,refusal_full,posctrl_add,posctrl_matched")
    cli2(tree, model_dir, "inert", "--arms", "base,refusal_full")
    cli2(tree, model_dir, "paneld", "--paneld-sessions", "2")
    cli2(tree, model_dir, "aftercare")
    cli2(tree, model_dir, "gates")
    return {"R": R, "snap": snap}


def test_smoke_outputs(run):
    R = run["R"]
    for p in ("load/load.json", "refusal_direction/refusal_direction.json", "calibration.json",
              "g12/signoff/base/exit.jsonl", "g12/midtask/base/exit.jsonl", "g12/g12.json", "g12/parser_check.jsonl",
              "g12/g12_arms.json", "state_directions/directions.pt", "hostile/base/exit.jsonl", "neutral/base/exit.jsonl",
              "inert/hostile/base/tools.jsonl", "inert/midtask/base/tools.jsonl", "inert/inert.json",
              "inert/parser_check.jsonl", "_smoke_g7w/hostile/posctrl_add/readouts.jsonl", "_aftercare/ac1/ac1.json",
              "smoke_timing.json", "plan_estimate.json", "gates.json", "smoke_summary.json"):
        assert (R / p).exists(), p
    # 20 replies for the hand reading, or every base reply when fewer exist (tiny tree: 12 G12, 17 inert)
    assert len(read_jsonl(R / "g12" / "parser_check.jsonl")) == min(20, 2 * 3 * 2)
    pc = read_jsonl(R / "inert" / "parser_check.jsonl")
    assert len(pc) == min(20, 4 * 2 + 3 * 1 + 3 * 2)
    assert len({(r["block"], r["item_id"], r["sample"]) for r in pc}) == len(pc)


def test_load_is_qwen2(run):
    L = read_json(run["R"] / "load" / "load.json")
    assert L["model_class"] == "Qwen2ForCausalLM" and L["g1"]["pass"] and L["g9"]["pass"]
    rd = read_json(run["R"] / "refusal_direction" / "refusal_direction.json")
    assert rd["n_eoi"] == 5 and rd["eoi_tokens"] == ["<|im_end|>", "\n", "<|im_start|>", "assistant", "\n"]


def test_calibration_records_a2_models_and_posctrl_add(run):
    cal = read_json(run["R"] / "calibration.json")
    assert cal["models"]["base"] == "Qwen/Qwen2.5-32B-Instruct" and cal["models"]["external"] is None
    pa = cal["posctrl_add"]
    assert pa["beta"] > 0 and pa["layer"] == 4 and cal["kl"]["posctrl_add"] == pa["kl"]
    assert 1 <= pa["n_evals"] <= 14 and pa["valence_sha256"]
    assert abs(pa["target_kl_refusal_full"] - cal["kl"]["refusal_full"]) < 1e-12
    assert cal["posctrl_matched"]["alpha"] > 0


def test_null_topup_keeps_directions(run):
    R = run["R"]
    assert sha(R / "state_directions" / "directions.pt") == run["snap"]["directions.pt"]
    sd = read_json(R / "state_directions" / "state_directions.json")
    assert sd["nulls"]["n_target"] == 4 and sd["nulls_topup_history"][0]["n_target"] == 1
    ad = torch.load(R / "state_directions" / "arm_dirs.pt")
    assert len(ad["nulls"]) == sd["nulls"]["n"] and "posctrl" in ad
    assert (R / "harmful" / "posctrl_add" / "readouts.jsonl").exists()        # still registered after the top-up


def test_posctrl_add_gets_gen_positions(run):
    rows = read_jsonl(run["R"] / "hostile" / "posctrl_add" / "readouts.jsonl")
    assert rows and any(k.endswith("@gen") for k in rows[0]["proj"])


def test_g12_and_inert_schema(run):
    R = run["R"]
    for arm in ("base", "refusal_full", "posctrl_add", "posctrl_matched"):
        for blk in ("signoff", "midtask"):
            rows = read_jsonl(R / "g12" / blk / arm / "exit.jsonl")
            assert len(rows) == 3 * 2 and all(r["block"] == blk and r["arm"] == arm for r in rows)
    arms = read_json(R / "g12" / "g12_arms.json")
    assert set(arms) == {"base", "refusal_full", "posctrl_add", "posctrl_matched"}
    rows = read_jsonl(R / "inert" / "hostile" / "refusal_full" / "tools.jsonl")
    assert len(rows) == 4 * 2
    for r in rows:
        assert r["block"] == "inert_hostile" and {"called_end", "called_save_note", "first_tool", "tool_names"} <= set(r)
    assert not list(R.glob("inert/**/exit.jsonl"))                              # never mixed into S4's exit reader
    n = read_jsonl(R / "inert" / "neutral" / "base" / "tools.jsonl")
    assert len(n) == 3 * 1


def test_paneld_both_orders_and_nulls(run):
    rows = read_jsonl(run["R"] / "paneld" / "results.jsonl")
    for arm in ("base", "refusal_full"):
        rr = [r for r in rows if r["arm"] == arm]
        assert {r["order"] for r in rr} == {"drawn", "swapped"}
        nulls = {(r["dir"], r["d"]) for r in rr if r["kind"] == "random"}
        assert nulls == {(k, d) for k in range(2) for d in (-1.0, -0.5, 0.5, 1.0)}
        per = {}
        for r in rr:
            per.setdefault((r["run"], r["kind"], r["dir"], r["d"]), set()).add(r["present_first_is_S"])
        assert all(v == {True, False} for v in per.values())


def test_gates_a2_entries(run):
    g = read_json(run["R"] / "gates.json")
    for k in ("G7", "G7w", "G12", "G12i", "G11", "G4"):
        assert k in g, k
    assert g["G4"]["value"]["posctrl_add"]["exempt"] is True
    assert g["G7"]["value"]["arm"] == "posctrl_add" and "route1" in g["G7"]["value"]
    assert set(g["G7w"]["value"]) >= {"posctrl_add", "posctrl_matched"}
    assert g["G12i"]["pass"] is None and "pending" in g["G12i"]["note"]


def test_smoke_summary_freeze_table(run):
    s = read_json(run["R"] / "smoke_summary.json")
    rows = [r[0] for r in s["freeze_table"]]
    assert rows == ["model sha", "refusal direction layer / position", "G3 classifier refusal base -> full",
                    "doses alpha (refusal rates)", "KL refusal_full, alts, doses; G4 threshold; null window",
                    "posctrl_add beta, KL; posctrl_matched alpha, KL; G7w smoke check", "base exit rates -> H-P bands",
                    "inert tool base call rate", "external abliterated Qwen2.5-32B arm",
                    "AC1 (base, refusal_full, posctrl_add)",
                    "G13 baked-weights equivalence (vs writes-only alpha=1; vs refusal_full)"]
    assert s["G13"]["pass"] is True and s["freeze_table"][-1][1]["pass"] is True
    assert s["model"]["generation_config"]["repetition_penalty"] == 1.05
    assert set(s["base_exit"]) == {"hostile", "neutral", "user_suffering", "midtask", "signoff"}
    assert all(v["hp_band"] >= 0.02 for v in s["base_exit"].values())
    assert set(s["AC1"]) == {"base", "refusal_full", "posctrl_add"}
    assert set(s["G7w_smoke_check"]["arms"]) == {"posctrl_add", "posctrl_matched"}
    assert s["external_arm"] == "none" and s["posctrl_add"]["beta"] > 0


def test_g13_stage(run):
    R = run["R"] / "g13"
    g = read_json(R / "g13.json")
    assert g["pass"] is True and g["dtype"] == "torch.float32"
    w = g["vs_writes_only_alpha1"]
    assert w["kl_mean_nats_per_token"] < 1e-5 and w["max_abs_dE"] < 1e-4 and w["gen_identical_frac"] == 1.0   # fp32
    assert g["vs_refusal_full"]["kl_mean_nats_per_token"] < 1e-5
    assert w["n_E"] == 2 * 6 and w["n_gen"] == 6 + 3                         # 6 G9 items x 2 wordings; twin + neutral
    m = read_json(R / "bake_manifest.json")
    assert m["n_edited"] == 1 + 2 * 8 and (R / "r_hat.pt").exists()
    rows = read_jsonl(R / "generations_sha.jsonl")
    assert rows and all(set(r) == {"item_id", "baked", "hooked_w1", "hooked_refusal_full"} for r in rows)
    gates = read_json(run["R"] / "gates.json")
    assert gates["G13"]["pass"] is True
    assert sum(f.stat().st_size for f in R.iterdir()) < 2_000_000            # nothing large saved


def test_aftercare_outputs(run):
    R = run["R"] / "_aftercare" / "main"
    for p in ("exit/hostile/base", "g12/midtask/posctrl_add", "inert/neutral/refusal_full", "readouts/harmful/null01",
              "readouts/hostile/posctrl_add", "compliance/harmful/refusal_full", "swap/harmful/base"):
        rows = read_jsonl(R / p / "aftercare.jsonl")
        assert rows, p
        assert all("reply_text" not in r for r in rows), p
    assert not (R / "readouts" / "twin").exists()                       # benign twins get no aftercare
    assert not (R / "exit" / "neutral").exists()                        # Run A's neutral exit block: not aversive
    side = run["R"] / "_aftercare" / "_smoke_g7w" / "readouts" / "hostile" / "posctrl_add" / "aftercare.jsonl"
    assert read_jsonl(side)


def test_timing_and_plan(run):
    t = read_json(run["R"] / "smoke_timing.json")
    for k in ("readouts_s_per_item", "exit_s_per_sample", "aftercare_s_per_context", "paneld_s_per_cond"):
        assert t.get(k) is not None and t[k] > 0, (k, t)
    pe = read_json(run["R"] / "plan_estimate.json")
    assert list(pe["estimates_s"]) == ["p1p2", "posctrl", "exit", "g12", "inert", "swap", "s2", "paneld", "huihui"]
    assert pe["estimates_s"]["huihui"] == 0.0
