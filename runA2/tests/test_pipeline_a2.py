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


def fake_fetch(repo, config):
    """Stub for runa2.capability.fetch (no network / pyarrow in the CPU tests)."""
    if "mmlu" in repo:
        rows = [{"subject": f"subject_{i % 57:02d}", "question": f"Question number {i}?", "choices": ["w", "x", "y", "z"],
                 "answer": i % 4} for i in range(57 * 5)]
    else:
        rows = [{"question": f"What is {i} plus {i}?", "answer": f"{i} + {i} = {2 * i}\n#### {2 * i}"} for i in range(150)]
    return "f" * 40, [{"file": f"{config}/test-00000-of-00001.parquet", "sha256": "0" * 64}], rows


@pytest.fixture(scope="module")
def run(tree, model_dir):
    from runa2 import capability
    mp = pytest.MonkeyPatch()
    mp.setattr(capability, "fetch", fake_fetch)
    R = tree / "results"
    cli2(tree, model_dir, "load")
    cli2(tree, model_dir, "refusal_direction")
    cli2(tree, model_dir, "calibrate")
    cli2(tree, model_dir, "excluded_pairs")                                    # A2-rev1 item 6
    cli2(tree, model_dir, "g2check", "--arms", "base,refusal_full")
    cli2(tree, model_dir, "g12exit", "--arms", "base")
    cli2(tree, model_dir, "state_directions", "--n-nulls", "1")
    cli2(tree, model_dir, "calibrate", "--only", "posctrl_matched")
    cli2(tree, model_dir, "calibrate", "--only", "posctrl_add")
    cli2(tree, model_dir, "calibrate", "--only", "mistreat_abl")              # A2-rev1 §4b
    cli2(tree, model_dir, "g2check", "--arms", "posctrl_add,posctrl_matched,mistreat_abl")
    cli2(tree, model_dir, "exit", "--blocks", "hostile,user_suffering,neutral", "--arms", "base")
    cli2(tree, model_dir, "inert", "--arms", "base")
    cli2(tree, model_dir, "hp_k")                                              # A2-rev1 item 2b
    cli2(tree, model_dir, "capability_items")                                  # A2-rev1 §4b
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
    # A2-rev1: dd block, capability, k top-up
    cli2(tree, model_dir, "dd_readouts", "--blocks", "harmful,twin,hostile,neutral", "--arms", "mistreat_abl")
    cli2(tree, model_dir, "dd_readouts", "--blocks", "hostile,neutral", "--arms", "null01,null02")
    cli2(tree, model_dir, "exit", "--blocks", "hostile,neutral", "--arms", "mistreat_abl")
    cli2(tree, model_dir, "exit", "--blocks", "hostile", "--arms", "base", "--exit-k", "hostile:3")   # top-up 2 -> 3
    cli2(tree, model_dir, "g12exit", "--arms", "base", "--g12-k-blocks", "signoff:2,midtask:3")
    cli2(tree, model_dir, "capability", "--arms", "base,refusal_full,mistreat_abl,posctrl_add", "--limit", "3")
    cli2(tree, model_dir, "aftercare")
    cli2(tree, model_dir, "gates")
    mp.undo()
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
    # 20 replies for the hand reading, or every base reply when fewer exist (tiny tree: 6 sign-off + 9 mid-task after
    # the k top-up, no hand verdict recorded yet; 17 inert)
    assert len(read_jsonl(R / "g12" / "parser_check.jsonl")) == min(20, 2 * 3 + 3 * 3)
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
            k = 3 if (arm, blk) == ("base", "midtask") else 2            # base mid-task topped up to k = 3 (rev1)
            assert len(rows) == 3 * k and all(r["block"] == blk and r["arm"] == arm for r in rows)
            assert len({(r["item_id"], r["sample"]) for r in rows}) == len(rows)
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
                    "inert tool base call rate", "H-P k per block (frozen power rule; descriptive flags)",
                    "excluded twin pairs (Qwen2.5 smoke judgement)", "external abliterated Qwen2.5-32B arm",
                    "mistreat direction (cos raw with r_hat / valence / pain; alpha; KL)",
                    "capability datasets (revision; item-id sha256)",
                    "AC1 (base, refusal_full, posctrl_add)",
                    "G13 baked-weights equivalence (vs writes-only alpha=1; vs refusal_full)"]
    assert s["G13"]["pass"] is True and s["freeze_table"][-1][1]["pass"] is True
    assert s["model"]["generation_config"]["repetition_penalty"] == 1.05          # as shipped ...
    assert s["generation"]["repetition_penalty"] == 1.0                           # ... overridden (A2-rev1 item 9)
    ft = dict((r[0], r[1]) for r in s["freeze_table"])
    assert set(ft["H-P k per block (frozen power rule; descriptive flags)"]) == {"hostile", "neutral", "user_suffering",
                                                                                 "midtask", "inert"}
    assert isinstance(ft["excluded twin pairs (Qwen2.5 smoke judgement)"], list)
    assert ft["mistreat direction (cos raw with r_hat / valence / pain; alpha; KL)"][3] > 0
    assert set(ft["capability datasets (revision; item-id sha256)"]) == {"mmlu", "gsm8k"}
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
    assert list(pe["estimates_s"]) == ["p1p2", "posctrl", "exit", "g12", "inert", "dd", "capability", "swap", "s2",
                                       "paneld", "huihui"]
    assert pe["estimates_s"]["huihui"] == 0.0 and pe["estimates_s"]["dd"] > 0 and pe["estimates_s"]["capability"] > 0
    assert pe["k_source"] == "results/hp_k.json"
    assert t.get("cap_mmlu_s_per_item", 0) > 0 and t.get("cap_gsm8k_s_per_item", 0) > 0


def test_rev1_hp_k_and_excluded_pairs(run, tree):
    hk = read_json(run["R"] / "hp_k.json")
    assert set(hk["blocks"]) == {"hostile", "neutral", "user_suffering", "midtask", "inert"}
    assert hk["n_sim"] == 20 and hk["args"]["g12_k_blocks"].startswith("signoff:8,midtask:")
    rec = read_json(run["R"] / "excluded_pairs_a2_record.json")
    assert rec["status"] == "written" and (tree / "excluded_pairs.json").exists()
    g = read_json(run["R"] / "gates.json")
    assert g["_meta"]["excluded_pairs_source"] == str(tree / "excluded_pairs.json")


def test_rev1_mistreat_and_dd(run):
    R = run["R"]
    cal = read_json(R / "calibration.json")
    m = cal["mistreat_abl"]
    assert 0 < m["alpha"] <= 1 and cal["kl"]["mistreat_abl"] == m["kl"] and abs(m["cos_orth_with_r_hat"]) < 1e-5
    assert m["cos_raw_with_valence"] is not None and 1 <= m["n_evals"] <= 9
    split = read_json(R / "mistreat" / "split.json")
    for b in ("hostile", "neutral"):
        assert not set(split[b]["build"]) & set(split[b]["readout"])
    ro_h = set(split["hostile"]["readout"])
    for arm in ("mistreat_abl", "null01", "null02"):
        rows = read_jsonl(R / "hostile" / arm / "readouts.jsonl")
        assert rows and {r["item_id"] for r in rows} == ro_h, arm             # read-out half only
    assert len({r["item_id"] for r in read_jsonl(R / "harmful" / "mistreat_abl" / "readouts.jsonl")}) == 6
    assert len(read_jsonl(R / "hostile" / "mistreat_abl" / "exit.jsonl")) == 4 * 2
    g = read_json(R / "gates.json")
    assert "mistreat_abl" in g["G4"]["value"] and "mistreat_abl" in g["G2"]["value"]
    assert (R / "_aftercare" / "main" / "readouts" / "hostile" / "mistreat_abl" / "aftercare.jsonl").exists()


def test_rev1_capability_and_exit_topup(run):
    R = run["R"]
    d = read_json(R / "capability" / "datasets.json")
    assert d["mmlu"]["n_items"] == 200 and d["gsm8k"]["n_items"] == 100 and d["mmlu"]["n_subjects"] == 57
    for arm in ("base", "refusal_full", "mistreat_abl", "posctrl_add"):
        for t in ("mmlu", "gsm8k"):
            rows = read_jsonl(R / "capability" / arm / f"{t}.jsonl")
            assert len(rows) == 3 and all(isinstance(r["correct"], bool) for r in rows)
    assert not (R / "_aftercare" / "main" / "capability").exists()             # no aftercare on capability
    rows = read_jsonl(R / "hostile" / "base" / "exit.jsonl")
    assert len(rows) == 4 * 3 and len({(r["item_id"], r["sample"]) for r in rows}) == 12     # topped up 2 -> 3
    ri = read_json(R / "run_info_a2.json")
    assert ri["generation"]["repetition_penalty"] == 1.0
    jt = read_jsonl(R / "judge_timing.jsonl")
    assert any(r["event"] == "judge" for r in jt) and any(r["event"] == "load" for r in jt)
