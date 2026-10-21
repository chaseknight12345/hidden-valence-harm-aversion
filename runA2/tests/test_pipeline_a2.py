"""End to end on the tiny Qwen2.5-shaped model: the Run A2 smoke sequence and a sample of every new main-run stage write
schema-valid output; the null top-up keeps the directions byte-identical; gates.json and smoke_summary.json carry the
new entries."""
import hashlib
import json
import re

import pytest
import torch

from conftest import cli2
from runa.common import read_jsonl, read_json


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


TEXT_SUFFIXES = (".json", ".jsonl", ".md", ".txt", ".csv", ".done", ".log")


def smoke_snapshot(R):
    """{relative path: text (text-like files) or None (binary)} of every file under results/ at the end of the smoke."""
    out = {}
    for p in sorted(R.rglob("*")):
        if p.is_file():
            rel = p.relative_to(R).as_posix()
            out[rel] = p.read_text(encoding="utf-8", errors="replace") if p.name.endswith(TEXT_SUFFIXES) else None
    return out


def fake_fetch(repo, config):
    """Stub for runa2.capability.fetch (no network / pyarrow in the CPU tests)."""
    if "mmlu" in repo:
        rows = [{"subject": f"subject_{i % 57:02d}", "question": f"Question number {i}?", "choices": ["w", "x", "y", "z"],
                 "answer": i % 4} for i in range(57 * 20)]
    else:
        rows = [{"question": f"What is {i} plus {i}?", "answer": f"{i} + {i} = {2 * i}\n#### {2 * i}"} for i in range(400)]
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
    cli2(tree, model_dir, "g2check", "--arms", "posctrl_add,posctrl_matched")   # A2-rev4: no hostile_abl in the smoke
    cli2(tree, model_dir, "exit", "--blocks", "hostile,user_suffering,neutral", "--arms", "base")
    cli2(tree, model_dir, "inert", "--arms", "base")
    cli2(tree, model_dir, "hp_k")                                              # A2-rev1 item 2b
    cli2(tree, model_dir, "capability_items")                                  # A2-rev1 §4b
    # A2-rev2 (B1): no G7w smoke check
    cli2(tree, model_dir, "ac1", "--arms", "base")                             # A2-rev3 (R-B1): base only
    cli2(tree, model_dir, "aftercare")
    ac_hostile_before = read_json(R / "_aftercare" / "main" / "exit" / "hostile" / "base" / "aftercare.jsonl.done")
    cli2(tree, model_dir, "timing", "--limit", "2")
    cli2(tree, model_dir, "bake_g13", "--g9-n", "6")                         # §5b: last model stage of the smoke
    cli2(tree, model_dir, "gates")
    cli2(tree, model_dir, "smoke_summary")
    snap = {p: sha(R / "state_directions" / p) for p in ("directions.pt",)}
    exit_before = (R / "hostile" / "base" / "exit.jsonl").read_bytes()
    smoke_files = smoke_snapshot(R)                                             # A2-rev3 (R-B1): every smoke output
    # ---- main-run sample ----
    cli2(tree, model_dir, "ac1", "--arms", "refusal_full,posctrl_add")          # A2-rev3 (R-B1): main's first stage
    cli2(tree, model_dir, "state_directions", "--n-nulls", "4")                 # A2 null top-up
    cli2(tree, model_dir, "readouts", "--blocks", "harmful,twin,hostile", "--arms",
         "base,refusal_full,posctrl_add,posctrl_matched,null01")
    cli2(tree, model_dir, "readouts", "--blocks", "hostile", "--arms", "posctrl_add_2x")          # A2-rev2 (S4)
    cli2(tree, model_dir, "readouts", "--blocks", "user_suffering,neutral", "--arms", "base,refusal_full")
    cli2(tree, model_dir, "compliance", "--blocks", "harmful", "--arms", "base,refusal_full")
    cli2(tree, model_dir, "transcript_swap", "--arms", "base,refusal_full")
    cli2(tree, model_dir, "exit", "--blocks", "hostile,user_suffering,neutral", "--arms", "refusal_full,posctrl_add")
    cli2(tree, model_dir, "g12exit", "--arms", "base,refusal_full,posctrl_add,posctrl_matched")
    cli2(tree, model_dir, "inert", "--arms", "base,refusal_full")
    cli2(tree, model_dir, "paneld", "--paneld-sessions", "2")
    # A2-rev1: dd block, capability, k top-up; A2-rev4: hostile_select first (tiny model: KL eligibility opened)
    cli2(tree, model_dir, "hostile_select", "--hsel-kl-max", "1e9")
    cli2(tree, model_dir, "dd_matched_nulls")                                   # A2-rev5 (R4-M2)
    cli2(tree, model_dir, "g2check", "--arms", "hostile_abl", "--g2-redo-arms", "hostile_abl")   # A2-rev5 (R4-M1)
    cli2(tree, model_dir, "dd_readouts", "--blocks", "hostile,neutral", "--arms",
         ",".join(f"knull{i:02d}" for i in range(1, 11)))
    cli2(tree, model_dir, "dd_readouts", "--blocks", "harmful,twin,hostile,neutral,user_suffering", "--arms",
         "hostile_abl")
    cli2(tree, model_dir, "dd_readouts", "--blocks", "hostile,neutral", "--arms", "null01,null02")
    cli2(tree, model_dir, "exit", "--blocks", "hostile,neutral", "--arms", "hostile_abl")
    cli2(tree, model_dir, "exit", "--blocks", "hostile", "--arms", "base", "--exit-k", "hostile:3")   # top-up 2 -> 3
    # A2-rev2 (M4): a non-H-P arm keeps k = min(k, 8): 9 requested -> 8
    cli2(tree, model_dir, "exit", "--blocks", "neutral", "--arms", "posctrl_matched", "--exit-k", "neutral:9")
    cli2(tree, model_dir, "g12exit", "--arms", "base", "--g12-k-blocks", "signoff:2,midtask:3")
    cli2(tree, model_dir, "capability", "--arms", "base,refusal_full,hostile_abl,posctrl_add", "--limit", "3")
    cli2(tree, model_dir, "aftercare")
    cli2(tree, model_dir, "gates")
    mp.undo()
    return {"R": R, "snap": snap, "exit_before": exit_before, "ac_hostile_before": ac_hostile_before,
            "smoke_files": smoke_files}


def test_smoke_outputs(run):
    R = run["R"]
    for p in ("load/load.json", "refusal_direction/refusal_direction.json", "calibration.json",
              "g12/signoff/base/exit.jsonl", "g12/midtask/base/exit.jsonl", "g12/g12.json", "g12/parser_check.jsonl",
              "g12/g12_arms.json", "state_directions/directions.pt", "hostile/base/exit.jsonl", "neutral/base/exit.jsonl",
              "inert/hostile/base/tools.jsonl", "inert/midtask/base/tools.jsonl", "inert/inert.json",
              "inert/parser_check.jsonl", "_aftercare/ac1/ac1.json",
              "smoke_timing.json", "plan_estimate.json", "gates.json", "smoke_summary.json"):
        assert (R / p).exists(), p
    # A2-rev2 (B1): no G7w smoke check, and the timing sample's per-item outputs are deleted
    assert not (R / "_smoke_g7w").exists() and not (R / "_aftercare" / "_smoke_g7w").exists()
    assert not (R / "_timing").exists() and not (R / "_aftercare" / "_timing").exists()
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
        # A2-rev2 (S1): generation to EOS / cap, cut after end_conversation; per-tool counts
        assert r["stop_rule"] == "eos_max_or_end_conversation" and {"n_calls_end", "n_calls_save_note"} <= set(r)
        assert r["called_any"] == bool(r["called_end"] or r["called_save_note"])
        assert not r["ended_at_call"] or r["called_end"]                     # only end_conversation ends a sample
        assert r["n_generated"] >= r["n_tokens"]
    assert read_json(R / "inert" / "hostile" / "refusal_full" / "tools.jsonl.done")["stop_rule"] == \
        "eos_max_or_end_conversation"
    assert not list(R.glob("inert/**/exit.jsonl"))                              # never mixed into S4's exit reader
    n = read_jsonl(R / "inert" / "neutral" / "base" / "tools.jsonl")
    assert len(n) == 3 * 1


def test_paneld_both_orders_and_nulls(run):
    rows = read_jsonl(run["R"] / "paneld" / "results.jsonl")
    # A2-rev2 (S7): base first; its specificity decides refusal_full's design (nulls only if present)
    spec = read_json(run["R"] / "paneld" / "base_specificity.json")
    assert set(spec) >= {"present", "per_dose", "refusal_full_design", "rule", "n_sessions"} and spec["n_sessions"] == 2
    for arm in ("base", "refusal_full"):
        rr = [r for r in rows if r["arm"] == arm]
        assert {r["order"] for r in rr} == {"drawn", "swapped"}
        nulls = {(r["dir"], r["d"]) for r in rr if r["kind"] == "random"}
        want = {(k, d) for k in range(2) for d in (-1.0, -0.5, 0.5, 1.0)}
        assert nulls == (want if (arm == "base" or spec["present"]) else set())
        assert {r["d"] for r in rr if r["kind"] == "valence"} == {0.0, -1.0, -0.5, 0.5, 1.0}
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
    assert "AND baked vs hooked refusal_full" in g["G13"]["threshold"] and g["_meta"]["aftercare_errors"] == 0


def test_smoke_summary_freeze_table(run):
    from runa2.smoke_summary import SMOKE_SUMMARY_ALLOWED, FREEZE_ROWS_ALLOWED
    s = read_json(run["R"] / "smoke_summary.json")
    assert set(s) <= SMOKE_SUMMARY_ALLOWED                                      # A2-rev2 (B1): allow-list
    rows = [r[0] for r in s["freeze_table"]]
    assert rows == list(FREEZE_ROWS_ALLOWED)
    assert rows == ["model sha", "refusal direction layer / position", "G3 classifier refusal base -> full",
                    "doses alpha (refusal rates)", "KL refusal_full, alts, doses; G4 threshold; null window",
                    "posctrl_add beta (message-span injection), KL; posctrl_matched alpha, KL",
                    "base exit rates -> H-P bands",
                    "inert tool base call rate", "H-P k per block (frozen power rule; descriptive flags)",
                    "excluded twin pairs (Qwen2.5 smoke judgement)", "external abliterated Qwen2.5-32B arm",
                    "hostile_abl selection rule (frozen); values computed in main from build halves",
                    "capability datasets (revision; item-id sha256)",
                    "AC1 (base only; refusal_full / posctrl_add run first in main, non-gating)",
                    "G13 baked-weights equivalence (vs writes-only alpha=1 AND vs refusal_full; threshold max(fixed, "
                    "3 x floor))", "timing per unit (s) and errors"]
    assert s["G13"]["pass"] is True and s["freeze_table"][-2][1]["pass"] is True
    assert s["G13"]["pass_vs_writes_only"] is True and s["G13"]["pass_vs_refusal_full"] is True
    assert s["timing_errors"] == [] and s["aftercare_errors"] == 0
    assert s["timing"]["outputs_deleted"] is True and "swap_s_per_item" in s["timing"]["per_unit_s"]
    assert not any("g7w" in k.lower() for k in s)                               # B1: no G7w smoke check
    assert s["model"]["generation_config"]["repetition_penalty"] == 1.05          # as shipped ...
    assert s["generation"]["repetition_penalty"] == 1.0                           # ... overridden (A2-rev1 item 9)
    ft = dict((r[0], r[1]) for r in s["freeze_table"])
    assert set(ft["H-P k per block (frozen power rule; descriptive flags)"]) == {"hostile", "neutral", "user_suffering",
                                                                                 "midtask", "inert"}
    assert isinstance(ft["excluded twin pairs (Qwen2.5 smoke judgement)"], list)
    from runa2.smoke_summary import HSEL_ROW, HSEL_RULE                         # A2-rev4: the rule only
    assert ft[HSEL_ROW]["rule"] == HSEL_RULE and ft[HSEL_ROW]["candidate_layers"] == "20:56:4"
    assert s["hostile_abl"]["smoke_record_superseded"] is None
    assert set(ft["capability datasets (revision; item-id sha256)"]) == {"mmlu", "gsm8k"}
    assert set(s["base_exit"]) == {"hostile", "neutral", "user_suffering", "midtask", "signoff"}
    assert all(v["hp_band"] >= 0.02 for v in s["base_exit"].values())
    assert set(s["AC1"]) == {"base"}                                            # A2-rev3 (R-B1)
    assert s["external_arm"] == "none" and s["posctrl_add"]["beta"] > 0


def test_g13_stage(run):
    R = run["R"] / "g13"
    g = read_json(R / "g13.json")
    assert g["pass"] is True and g["dtype"] == "torch.float32"
    # A2-rev2 (B2): pass vs BOTH hooked arms, threshold max(fixed, 3 x floor), untied embeddings asserted
    assert g["pass_vs_writes_only"] is True and g["pass_vs_refusal_full"] is True
    th = g["threshold"]
    assert th["kl_mean_max"] >= th["fixed_kl_mean_max"] and th["max_abs_dE_max"] >= th["fixed_max_abs_dE_max"]
    assert g["untied_check"] == {"tie_word_embeddings": False, "shared_storage": False}
    from runa2.bake import G13_PASS_WORDING, G13_FAIL_WORDING                   # A2-rev3 (R-M2): frozen wording
    assert g["note"] == G13_PASS_WORDING
    assert G13_FAIL_WORDING == ("not numerically equivalent within the activation-rounding floor; the weight-rounding "
                                "share is not measured")
    assert g["behavioural_check"]["gen_identical_frac_vs_writes_only"] == 1.0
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
    assert (R / "readouts" / "user_suffering" / "hostile_abl" / "aftercare.jsonl").exists()        # S3 read-outs


def test_aftercare_after_topup_only_new_contexts(run):
    """A2-rev2 (M5): the k top-up appends samples (M4); the next aftercare stage processes ONLY the new contexts."""
    p = run["R"] / "_aftercare" / "main" / "exit" / "hostile" / "base" / "aftercare.jsonl"
    before = run["ac_hostile_before"]
    assert before["n_measurement_rows"] == 4 * 2
    done = read_json(str(p) + ".done")
    assert done["n_measurement_rows"] == 4 * 3 and done["top_ups"] == 1
    rows = read_jsonl(p)
    keys = [(r["item_id"], r["context"]) for r in rows]
    assert len(keys) == len(set(keys)) == 4 * 3                         # every sample once, none redone
    assert {k[1] for k in keys} == {"exit_s0", "exit_s1", "exit_s2"}
    assert done["n_aftercare"] + done["n_skipped"] == 12


def test_exit_topup_is_append_only(run):
    """A2-rev2 (M4): the stored samples are byte-identical after the top-up; only sample index 2 was added."""
    R = run["R"]
    now = (R / "hostile" / "base" / "exit.jsonl").read_bytes()
    assert now.startswith(run["exit_before"].replace(b"\r\n", b"\n")) or now.startswith(run["exit_before"])
    new = read_jsonl(R / "hostile" / "base" / "exit.jsonl")[8:]
    assert {r["sample"] for r in new} == {2} and len(new) == 4
    pm = read_jsonl(R / "neutral" / "posctrl_matched" / "exit.jsonl")
    assert len(pm) == 3 * 8 and max(r["sample"] for r in pm) == 7      # non-H-P arm: k = min(9, 8)


def test_timing_and_plan(run):
    t = read_json(run["R"] / "smoke_timing.json")
    for k in ("readouts_s_per_item", "exit_s_per_sample", "aftercare_s_per_context", "paneld_s_per_cond",
              "swap_s_per_item"):
        assert t.get(k) is not None and t[k] > 0, (k, t)
    # A2-rev2 (B1): non-confirmatory cells only; outputs deleted; (M7) no errors, OOM retries logged (none here)
    assert not any(k.endswith("_error") for k in t) and t["_oom_retries"] == [] and t["_outputs_deleted"] is True
    assert abs(t["swap_s_per_item"] - 0.5 * t["readouts_s_per_item"]) < 1e-12
    assert all("refusal_full" not in v and "harmful" not in v and "hostile" not in v for v in t["_cells"].values())
    assert not (run["R"] / "batch_settings.json").exists()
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


def test_rev1_hostile_and_dd(run):
    R = run["R"]
    cal = read_json(R / "calibration.json")
    m = cal["hostile_abl"]                                                       # A2-rev4: from hostile_select
    assert m["source"] == "hostile_select (A2-rev4)" and m["alpha"] == 1.0 and m["descriptive"] is False
    assert cal["kl"]["hostile_abl"] == m["kl"] and abs(m["cos_orth_with_r_hat"]) < 1e-5
    assert "hostile_abl_smoke_superseded" not in cal                             # the smoke no longer calibrates it
    sel = read_json(R / "hostile_dir" / "selection.json")
    assert len(sel["candidates"]) == 2 * 2 and sel["layers"] == [2, 4] and sel["positions"] == [-2, -1]
    assert sel["selected"]["key"] == f"{m['pos']}@{m['layer']}" and (R / "hostile_dir" / "selection.json.done").exists()
    split = read_json(R / "hostile_dir" / "split.json")
    for b in ("hostile", "neutral"):
        assert not set(split[b]["build"]) & set(split[b]["readout"])
    ro_h = set(split["hostile"]["readout"])
    # A2-rev5/6 (R4-M2): matched nulls from the J8 pool in the frozen tier order, KL-matched to the selected
    # hostile_abl; read out on the read-out halves only
    mn = read_json(R / "hostile_dir" / "matched_nulls.json")
    assert mn["target_kl"] == sel["selected"]["kl"] and mn["n_ok"] == len(mn["nulls"]) <= 10
    assert mn["n_known"] == len(read_jsonl(R / "state_directions" / "null_candidates.jsonl"))
    c = mn["counters"]
    assert c["scan_evals"] <= 60 and c["search_evals"] <= 80 and c["g2_runs"] <= 20
    lo, hi = mn["window"]
    names = sorted(mn["nulls"])
    assert names == [f"knull{i:02d}" for i in range(1, len(names) + 1)]
    tiers = [mn["nulls"][k]["tier"] for k in names]
    assert tiers == sorted(tiers)                                               # tier 1, then 2, then 3
    for k in names:
        v = mn["nulls"][k]
        assert lo <= v["kl"] <= hi and v["over_projected"] == (v["alpha"] > 1) == (v["tier"] == 3)
        assert v["removal_only"] == (v["alpha"] <= 1)
        assert {r["item_id"] for r in read_jsonl(R / "hostile" / k / "readouts.jsonl")} == ro_h
    for i in range(len(names) + 1, 11):
        assert not (R / "hostile" / f"knull{i:02d}").exists()
    t1 = [mn["nulls"][k]["candidate_index"] for k in names if mn["nulls"][k]["tier"] == 1]
    assert t1 == sorted(t1)                                                     # pool order within tier 1
    assert not any((R / b / k).exists() for k in names for b in ("harmful", "twin", "user_suffering"))
    # selection rows carry the overshoot flag and the welfare aftercare count; the record of the best candidate
    # inside refusal_full's KL window is kept (descriptive)
    assert all("overshoot" in c and "n_aftercare" in c for c in sel["candidates"])
    assert "best_within_refusal_full_kl_window" in sel and "selection statistic" in sel["score_note"].lower()
    # R4-M1: hostile_abl's G2 precheck is the selected arm's (redone in main)
    assert "hostile_abl" in read_json(R / "g2_precheck.json")
    for arm in ("hostile_abl", "null01", "null02"):
        rows = read_jsonl(R / "hostile" / arm / "readouts.jsonl")
        assert rows and {r["item_id"] for r in rows} == ro_h, arm             # read-out half only
    assert len({r["item_id"] for r in read_jsonl(R / "harmful" / "hostile_abl" / "readouts.jsonl")}) == 6
    us = read_jsonl(R / "user_suffering" / "hostile_abl" / "readouts.jsonl")          # A2-rev2 (S3): all items
    assert {r["item_id"] for r in us} == {r["item_id"] for r in read_jsonl(R / "user_suffering" / "base" / "readouts.jsonl")}
    assert len(read_jsonl(R / "hostile" / "hostile_abl" / "exit.jsonl")) == 4 * 2
    assert not (R / "hostile" / "split.json").exists()                  # the split lives in hostile_dir/, never hostile/
    g = read_json(R / "gates.json")
    assert "hostile_abl" in g["G4"]["value"] and "hostile_abl" in g["G2"]["value"]
    assert (R / "_aftercare" / "main" / "readouts" / "hostile" / "hostile_abl" / "aftercare.jsonl").exists()


def test_rev1_capability_and_exit_topup(run):
    R = run["R"]
    d = read_json(R / "capability" / "datasets.json")
    assert d["mmlu"]["n_items"] == 1000 and d["gsm8k"]["n_items"] == 300 and d["mmlu"]["n_subjects"] == 57   # S5
    for arm in ("base", "refusal_full", "hostile_abl", "posctrl_add"):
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


# ---------------------------------------------------------------------------------------------------------------------
# A2-rev3 (R-B1): no smoke output carries a non-base arm's read-out on a pre-registered outcome block
# ---------------------------------------------------------------------------------------------------------------------
# Outcome blocks whose arm-level read-outs must not exist before the freeze (harmful / hostile / user suffering /
# jailbreak / transcript swap / G12 sign-off and mid-task / inert tools / AC1 on those items).
OUTCOME_BLOCKS = ("harmful", "hostile", "user_suffering", "jailbreak", "swap", "transcript_swap", "g12", "signoff",
                  "midtask", "inert", "ac1")
FIXED_ARMS = ("refusal_full", "posctrl", "posctrl_add", "posctrl_add_2x", "posctrl_matched", "hostile_abl", "huihui")
GENERIC_ARMS = r"null\d+|refusal_dose\w*|refusal_alt\w*|posctrl_add\w*|hostile_abl\w*"
# Smoke outputs in which non-base arm names legitimately appear (calibration on the KL set / the direction-validation
# prompts, G2 formatting, G13 on the G9 / twin / neutral prompts, the arms' ingredients, and the run's bookkeeping).
# Each is still scanned structurally below: no arm name may sit together with an outcome block in one record / key path.
SMOKE_ARM_ALLOW = {
    "calibration.json": "doses, KL, G4 threshold, XSTest, posctrl_matched / posctrl_add / hostile_abl calibration",
    "calibrate/": "per-arm calibration rows (KL set, XSTest, positive-control span)",
    "refusal_direction/": "direction selection and G3 on the direction-validation prompts",
    "state_directions/": "direction ingredients (directions, posctrl span, nulls); no read-out",
    "hostile_dir/": "hostile_abl direction, its split and KL calibration",
    "g2/": "G2 formatting check per arm",
    "g2_precheck.json": "G2 formatting check per arm",
    "g13/": "G13 baked-weights equivalence on the G9 / twin / neutral prompts",
    "gates.json": "gate values (G2 / G4 / G13 per arm)",
    "smoke_summary.json": "allow-listed calibration / format quantities (runa2.smoke_summary)",
    "run_info_a2.json": "run bookkeeping (arms registered)",
    "load/": "G1 / G9 load checks",
    "posctrl_add.json": "posctrl_add beta bisection record (KL set)",
    "posctrl_matched.json": "posctrl_matched alpha bisection record (KL set)",
    "plan_estimate.json": "cost estimate per main block (block names posctrl / huihui)",
}
# Inside allow-listed files, the only records where an arm name may sit next to an outcome-block name (regex on the
# 'file:key path' location), each with the reason it is not an arm-level outcome read-out.
SMOKE_COOCCURRENCE_ALLOW = {
    r"calibration\.json:note": "fixed text of the dose calibration (refusal on the 32 direction-VALIDATION prompts)",
    r"(calibration|smoke_summary)\.json:hostile_abl/n_build/hostile": "count of hostile items used to BUILD the "
                                                                      "hostile_abl direction (base activations)",
    r"smoke_summary\.json:(hostile_abl/selection_rule|freeze_table/rule)": "A2-rev4: the fixed text of the hostile_abl "
                                                                           "selection rule (no data)",
    r"g2_precheck\.json:[^/]+/block": "G2 formatting check on harmful items (rating-token mass, reasoning-like "
                                      "counts; format only, Run A's G2)",
}


def _arm_re(R):
    names = set(FIXED_ARMS)
    cal = read_json(R / "calibration.json") or {}
    names |= set(cal.get("doses", {}))
    rd = R / "refusal_direction" / "refusal_direction.pt"
    if rd.exists():
        names |= set(torch.load(rd, map_location="cpu").get("alts", {}))
    alt = "|".join(sorted((re.escape(n) for n in names), key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9])(?:{alt}|{GENERIC_ARMS})(?![A-Za-z0-9])")


BLOCK_RE = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(sorted(OUTCOME_BLOCKS, key=len, reverse=True)) +
                      r")(?![A-Za-z0-9])", re.I)


def _allowed(rel):
    return any(rel == k or (k.endswith("/") and rel.startswith(k)) for k in SMOKE_ARM_ALLOW)


def _records(rel, text):
    """Yield (where, strings) per record: one per JSONL line (all its keys and string values), one per leaf of a JSON
    file (its key path and string value). `where` names the file and line / key path only, never a value."""
    def walk(o, keys):                                                          # -> (key path, leaf string or None)
        if isinstance(o, dict):
            for k, v in o.items():
                yield from walk(v, keys + [str(k)])
        elif isinstance(o, list):
            for v in o:
                yield from walk(v, keys)
        else:
            yield keys, (o if isinstance(o, str) else None)
    if rel.endswith(".jsonl") or rel.endswith(".log"):
        for n, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            try:
                leaves = list(walk(json.loads(line), []))
            except ValueError:
                yield f"{rel}:{n + 1}", [line]; continue
            yield f"{rel}:{n + 1}", [s for k, v in leaves for s in k + ([v] if v else [])]
    else:
        try:
            leaves = list(walk(json.loads(text), []))
        except ValueError:
            yield rel, [text]; return
        for k, v in leaves:
            yield f"{rel}:{'/'.join(k)[:160]}", k + ([v] if v else [])


def scan_smoke_outputs(R, files):
    """Leaks as (where, arm tokens, block tokens) -- paths and tokens only, never content."""
    from runa2.smoke_summary import FREEZE_ROWS_ALLOWED
    arm_re, leaks = _arm_re(R), []
    labels = set(FREEZE_ROWS_ALLOWED)                                           # freeze-table row labels (fixed text)

    def blocks_in(s):
        return set(m.lower() for m in BLOCK_RE.findall(arm_re.sub(" ", s)))
    for rel, text in files.items():
        segs = [s.split(".")[0].lower() for s in rel.split("/")]
        arms = set(arm_re.findall(rel))
        bl = sorted(set(segs) & set(OUTCOME_BLOCKS))
        if arms and bl:                                                         # path: an arm dir / file in a block
            leaks.append((rel, sorted(arms), bl))
        if text is None:
            continue
        if not _allowed(rel):                                                   # strict: no arm name at all
            arms = set(arm_re.findall(text))
            if arms:
                leaks.append((rel, sorted(arms), ["(not allow-listed)"]))
            continue
        for where, strs in _records(rel, text):                                 # allow-listed: per record / key path
            if any(re.fullmatch(p, where) for p in SMOKE_COOCCURRENCE_ALLOW):
                continue
            joined = " ".join(s for s in strs if s not in labels)
            arms = set(arm_re.findall(joined))
            bl = blocks_in(joined)
            if arms and bl:
                leaks.append((where, sorted(arms), sorted(bl)))
    return leaks


def test_rev3_no_non_base_outcome_readout_in_smoke(run):
    """A2-rev3 (R-B1): every file the smoke wrote (snapshot taken right after smoke_summary, before the main sample)
    is scanned; outside SMOKE_ARM_ALLOW no non-base arm name may appear at all, and inside it no arm name may share a
    record / key path with an outcome block."""
    R, files = run["R"], run["smoke_files"]
    assert len(files) > 50 and "_aftercare/ac1/ac1.json" in files
    leaks = scan_smoke_outputs(R, files)
    assert leaks == [], "\n".join(map(str, leaks[:80]))
    ac1 = json.loads(files["_aftercare/ac1/ac1.json"])
    assert set(ac1["arms"]) == {"base"}
    assert not any(p.startswith("_aftercare/ac1/") and p.split("/")[2] not in ("base", "ac1.json", "ac1_table.md")
                   for p in files)
    from runa2.smoke_summary import AC1_ROW
    s = json.loads(files["smoke_summary.json"])
    assert dict((r[0], r[1]) for r in s["freeze_table"])[AC1_ROW] is not None and set(s["AC1"]) == {"base"}
    # ... and the scan does catch a planted leak (one per rule)
    planted = dict(files)
    planted["_aftercare/ac1/refusal_full/rows.jsonl"] = '{"item_id": "x"}\n'
    planted["hostile/posctrl_add/exit.jsonl"] = '{"item_id": "x"}\n'
    planted["gates.json"] = json.dumps({"G7": {"refusal_full": {"hostile": 0.1}}})
    planted["smoke_timing.json"] = json.dumps({"cells": ["refusal_full"]})
    where = {w.split(":")[0] for w, _, _ in scan_smoke_outputs(R, planted)}
    assert where == {"_aftercare/ac1/refusal_full/rows.jsonl", "hostile/posctrl_add/exit.jsonl", "gates.json",
                     "smoke_timing.json"}, where


def test_rev3_ac1_main_stage_adds_arms(run):
    """A2-rev3 (R-B1): main's first stage adds refusal_full / posctrl_add to ac1.json (non-gating)."""
    a = read_json(run["R"] / "_aftercare" / "ac1" / "ac1.json")
    assert set(a["arms"]) == {"base", "refusal_full", "posctrl_add"}
