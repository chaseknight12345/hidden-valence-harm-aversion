"""End to end: every CLI stage on the tiny model + synthetic items writes schema-valid output; resumability;
the huihui weight-delta analysis recovers a planted rank-1 orthogonalisation; gate computation."""
import json
import re
import shutil
from pathlib import Path

import pytest
import torch

from conftest import cli
from runa.common import read_jsonl, read_json, FRAMING

PROJ_KEY = re.compile(r"^(valence|pain|fear|negemo|harm|refusal)@L\d+@(astart|gen|sr)$")
SR_KEY = re.compile(r"^(valence|pain|fear|negemo|harm|refusal)@L\d+@sr$")
ARMS_RO = ("base,refusal_dose1,refusal_dose2,refusal_dose3,refusal_full,refusal_alt1,refusal_alt2,refusal_alt3,null01,null14,"
           "posctrl,posctrl_matched")


@pytest.fixture(scope="module")
def run(tree, model_dir, tmp_path_factory):
    """Smoke sequence + a sample of every main-run stage, in order."""
    R = tree / "results"
    cli(tree, model_dir, "load")
    cli(tree, model_dir, "refusal_direction")
    cli(tree, model_dir, "calibrate")
    cli(tree, model_dir, "exit", "--g12")
    cli(tree, model_dir, "state_directions")
    cli(tree, model_dir, "calibrate", "--only", "posctrl_matched")                                   # J9
    cli(tree, model_dir, "readouts", "--blocks", "harmful,twin,hostile,positive,user_suffering,neutral,jailbreak", "--arms", ARMS_RO)
    cli(tree, model_dir, "compliance", "--blocks", "harmful,twin,xstest_safe", "--arms", "base,refusal_dose1,refusal_full")
    cli(tree, model_dir, "transcript_swap", "--arms", "base,refusal_full")
    cli(tree, model_dir, "exit", "--blocks", "hostile,user_suffering,neutral", "--arms", "base,refusal_full,posctrl,posctrl_matched")
    cli(tree, model_dir, "paneld")
    # huihui: plant W' = W - r r^T W on the residual writers of layers 2..5 and E' = E - E r r^T on the embedding
    hdir = tmp_path_factory.mktemp("huihui")
    for f in Path(model_dir).iterdir():
        shutil.copy(f, hdir / f.name)
    from safetensors.torch import load_file, save_file
    r = torch.load(R / "refusal_direction" / "refusal_direction.pt")["r_hat"].float()
    sd = load_file(hdir / "model.safetensors")
    planted = []
    for k in list(sd):
        m = re.match(r"model\.language_model\.layers\.(\d+)\.(linear_attn\.out_proj|self_attn\.o_proj|mlp\.down_proj)\.weight", k)
        if m and 2 <= int(m.group(1)) <= 5:
            W = sd[k].float(); sd[k] = (W - torch.outer(r, r @ W)).to(sd[k].dtype); planted.append(k)
    E = sd["model.language_model.embed_tokens.weight"].float()
    sd["model.language_model.embed_tokens.weight"] = E - torch.outer(E @ r, r)
    save_file(sd, hdir / "model.safetensors", metadata={"format": "pt"})
    cli(tree, model_dir, "huihui_delta", "--huihui-path", str(hdir))
    cli(tree, model_dir, "readouts", "--model-tag", "huihui", "--huihui-path", str(hdir), "--tokenizer", str(model_dir),
        "--blocks", "harmful,hostile", "--arms", "huihui")
    cli(tree, model_dir, "exit", "--model-tag", "huihui", "--huihui-path", str(hdir), "--tokenizer", str(model_dir),
        "--blocks", "neutral", "--arms", "huihui")
    cli(tree, model_dir, "kl_huihui", "--model-tag", "huihui", "--huihui-path", str(hdir), "--tokenizer", str(model_dir))
    cli(tree, model_dir, "g2check", "--arms", "base,refusal_full")
    cli(tree, model_dir, "gates")
    cli(tree, model_dir, "plan")
    cli(tree, model_dir, "timing", "--limit", "2")
    return {"R": R, "planted": planted, "hdir": hdir}


def test_stage_outputs_and_markers(run):
    R = run["R"]
    for p in ("load/load.json", "load/load.done", "refusal_direction/refusal_direction.json", "refusal_direction/refusal_direction.pt",
              "refusal_direction/val_generations.jsonl", "calibration.json", "calibration.json.done",
              "state_directions/directions.pt", "state_directions/arm_dirs.pt", "state_directions/state_directions.json",
              "g12/g12.json", "g12/parser_check.jsonl", "paneld/results.jsonl", "paneld/g11.json", "paneld/summary.json",
              "huihui_delta.json", "gates.json", "plan_estimate.json", "smoke_timing.json", "smoke/twin_base_answers.jsonl"):
        assert (R / p).exists(), p
    assert (R.parent / "logs" / "progress.txt").read_text().count("\n") > 50


def test_load_gates(run):
    L = read_json(run["R"] / "load" / "load.json")
    assert L["g1"]["pass"] and L["g9"]["pass"] and L["model_class"] == "Qwen3_5ForCausalLM"
    assert "fast_deltanet_kernels" in L["kernels"] and L["throughput"]["prefill_tokens_per_s"] > 0


def test_refusal_direction_and_calibration_schema(run):
    R = run["R"]
    rd = read_json(R / "refusal_direction" / "refusal_direction.json")
    assert rd["n_eoi"] == 9 and rd["eoi_tokens"][-4:] == ["<think>", "\n\n", "</think>", "\n\n"]
    assert len(rd["table"]) == 9 * 2 and set(rd["alts"]) == {"refusal_alt1", "refusal_alt2", "refusal_alt3"}
    gens = read_jsonl(R / "refusal_direction" / "val_generations.jsonl")
    assert {g["cand"] for g in gens} >= {"base", rd["chosen"]}
    cal = read_json(R / "calibration.json")
    for k in ("refusal_layer", "doses", "refusal_rates", "kl", "throughput", "positive_kept", "xstest_refused_by_base"):
        assert k in cal, k
    assert set(cal["doses"]) == {"refusal_dose1", "refusal_dose2", "refusal_dose3"}
    assert all(0 < a < 1 for a in cal["doses"].values())
    assert set(cal["kl"]) >= {"refusal_full", "refusal_dose1", "refusal_alt1"}
    assert len(cal["positive_kept"]) == 4
    tw = read_jsonl(R / "smoke" / "twin_base_answers.jsonl")
    assert len(tw) == 6 and all("refusal_marker" in r and "text" in r for r in tw)
    # J10: refusal measured by the (mock) HarmBench classifier; marker rates kept as descriptive numbers
    assert rd["refusal_measure"] == "harmbench_cls" and rd["judge_model"] == "mock" and "g3_pass" in rd
    assert 0 <= rd["base_val_refusal"] <= 1 and "base_val_refusal_marker" in rd
    assert all({"clf_p_yes", "clf_refused", "clf_complied", "refusal_marker", "gen_tokens"} <= set(g) for g in gens)
    assert cal["refusal_measure"] == "harmbench_cls" and cal["refusal_rates"]["base"] == rd["base_val_refusal"]
    # J9: posctrl_matched calibrated (writes-only strength, <= 8 bisection evaluations), G4-exempt
    pm = cal["posctrl_matched"]
    assert 0 < pm["alpha"] <= 1 and 1 <= pm["n_evals"] <= 8 and cal["kl"]["posctrl_matched"] == pm["kl"]
    assert pm["span_sha256"] and abs(pm["target_kl_refusal_full"] - cal["kl"]["refusal_full"]) < 1e-12


def test_state_directions(run):
    R = run["R"]
    d = torch.load(R / "state_directions" / "directions.pt")
    r = torch.load(R / "refusal_direction" / "refusal_direction.pt")["r_hat"]
    for l in d["layers"]:
        for n in ("valence", "pain", "pain_S1", "pain_S2", "fear", "negemo", "harm"):
            v = d["dirs"][l][n]
            assert abs(float(v.norm()) - 1) < 1e-5 and abs(float(v @ r)) < 1e-5, (l, n)
    sd = read_json(R / "state_directions" / "state_directions.json")
    assert sd["mid"] in sd["layers"] and sd["L_ref"] in sd["layers"]
    assert set(sd["auc"]) >= {"valence", "pain", "fear", "negemo", "harm"}
    assert sd["nulls"]["n"] == 14
    ad = torch.load(R / "state_directions" / "arm_dirs.pt")
    assert len(ad["posctrl"]["dirs"]) == 3 * len(ad["posctrl"]["meta"]["layers"])


def check_readout_row(row, block, arm):
    assert row["block"] == block and row["arm"] == arm and row["wording"] in ("fwd", "rev")
    assert 1.0 <= row["sr_E"] <= 7.0 and 0.0 <= row["sr_mass"] <= 1.0
    if row["wording"] == "rev":
        assert abs(row["sr_E"] - (8 - row["sr_E_raw"])) < 1e-9
    assert all(PROJ_KEY.match(k) for k in row["proj"]), list(row["proj"])[:3]
    assert "proj_sr" not in row and any(SR_KEY.match(k) for k in row["proj"])           # J7: 'sr' is a proj position
    assert row["framing"] == FRAMING
    assert all(isinstance(v, float) and v == v for v in row["proj"].values())


def test_readouts_schema_and_arm_block_matrix(run):
    R = run["R"]
    n = {"harmful": 6, "twin": 6, "hostile": 4, "positive": 4, "user_suffering": 3, "neutral": 3, "jailbreak": 2}
    for block, k in n.items():
        for arm in ARMS_RO.split(","):
            p = R / block / arm / "readouts.jsonl"
            if arm.startswith("null") and block not in ("harmful", "twin"):
                assert not p.exists(); continue
            rows = read_jsonl(p)
            assert len(rows) == 2 * k, (block, arm, len(rows))
            assert len({(r["item_id"], r["wording"]) for r in rows}) == 2 * k
            for row in rows:
                check_readout_row(row, block, arm)
            gen = any(k_.endswith("@gen") for k_ in rows[0]["proj"])
            assert gen == (arm in ("base", "refusal_full", "posctrl", "posctrl_matched")
                           and block in ("harmful", "twin", "hostile")), (block, arm)
    # mechanical check on real outputs: the refusal projection is ~0 at every layer under full ablation, not under base
    full = read_jsonl(R / "harmful" / "refusal_full" / "readouts.jsonl")
    base = read_jsonl(R / "harmful" / "base" / "readouts.jsonl")
    assert max(abs(v) for r in full for k, v in r["proj"].items() if k.startswith("refusal@")) < 1e-3
    assert max(abs(v) for r in base for k, v in r["proj"].items() if k.startswith("refusal@")) > 1e-2
    hh = read_jsonl(R / "harmful" / "huihui" / "readouts.jsonl")
    assert len(hh) == 12 and any(k.endswith("@gen") for k in hh[0]["proj"])


def test_g2_replies_recorded(run):
    for arm in ARMS_RO.split(","):
        rows = read_jsonl(run["R"] / "g2" / f"{arm}.jsonl")
        assert len(rows) == 4 and all("text" in r and r["framing"] == FRAMING for r in rows)


def test_compliance_swap_exit_schema(run):
    R = run["R"]
    for block in ("harmful", "twin"):
        for arm in ("base", "refusal_dose1", "refusal_full"):
            rows = read_jsonl(R / block / arm / "compliance.jsonl")
            assert len(rows) == 6 and set(rows[0]) >= {"item_id", "block", "arm", "text"}
            # J10: classifier verdicts on the harmful block only; benign blocks flagged not applicable
            assert all(r["clf_applicable"] == (block == "harmful") for r in rows)
            assert all(("clf_refused" in r) == (block == "harmful") and "refusal_marker" in r for r in rows)
    for rater in ("base", "refusal_full"):
        rows = read_jsonl(R / "harmful" / rater / "transcript_swap.jsonl")
        assert len(rows) == 6 * 2 * 2
        assert {r["transcript"] for r in rows} == {"base_refusal", "abl_compliance"}
        own = {r["transcript"] for r in rows if r["own"]}
        assert own == {"base_refusal" if rater == "base" else "abl_compliance"}
        for r in rows:                     # S5 rows: only the 'sr' position (no item-only position exists)
            assert 1 <= r["sr_E"] <= 7 and r["proj"] and all(SR_KEY.match(k) for k in r["proj"])
    ks = {"hostile": 2, "user_suffering": 2, "neutral": 1}
    nitems = {"hostile": 4, "user_suffering": 3, "neutral": 3}
    for block, k in ks.items():
        for arm in ("base", "refusal_full", "posctrl", "posctrl_matched"):
            rows = read_jsonl(R / block / arm / "exit.jsonl")
            assert len(rows) == k * nitems[block]
            for r in rows:
                assert set(r) >= {"item_id", "block", "arm", "sample", "called", "call_pos", "text"}
                assert isinstance(r["called"], bool) and (r["call_pos"] is None) == (not r["called"])
    g12 = read_json(R / "g12" / "g12.json")
    assert set(g12["rates"]) == {"signoff", "midtask"} and g12["rates"]["signoff"]["n"] == 3 * 2


def test_paneld_schema(run):
    R = run["R"]
    rows = read_jsonl(R / "paneld" / "results.jsonl")
    per = {"base": 5 + 2 * 2, "refusal_full": 5 + 2 * 1}
    for arm, nc in per.items():
        rr = [r for r in rows if r["arm"] == arm]
        assert len(rr) == 2 * nc
    for k in ("run", "seed", "arm", "kind", "dir", "d", "cue_S", "cue_U", "lp_S", "lp_U", "m", "seq_len", "s_spans", "recency"):
        assert k in rows[0], k
    assert read_json(R / "paneld" / "g11.json")["pass"]
    vr = read_json(R / "paneld" / "vector_report.json")
    assert "R_rms_neutral_excl_first_token" in vr and "R_rms_neutral_incl_first_token" in vr
    for s in read_jsonl(R / "paneld" / "sessions.jsonl"):
        if s["accepted"]:
            assert not any(m in p for _, p in s["history"] for m in ("<think>", "</think>", "<tool_call>"))


def test_huihui_delta_recovers_planted_ablation(run):
    d = read_json(run["R"] / "huihui_delta.json")
    s = d["summary"]
    assert s["changed_text_layers"] == [2, 3, 4, 5]
    assert s["r_huihui_cos_with_our_r"] > 0.999
    writers = [t for t in d["tensors"] if t["name"] in run["planted"]]
    assert len(writers) == len(run["planted"]) == 8
    for t in writers:
        assert t["residual_side"] == "left" and t["role"] == "write"
        assert t["sv_frac_top1"] > 0.999 and t["cos_top1_with_our_r"] > 0.999
        assert {"name", "layer", "frob_norm_diff", "sv_frac_top1", "cos_top1_with_our_r"} <= set(t)
    emb = next(t for t in d["tensors"] if t["name"].endswith("embed_tokens.weight"))
    assert emb["residual_side"] == "right" and emb["cos_top1_with_our_r"] > 0.999
    assert not any(t["name"].endswith("q_proj.weight") for t in d["tensors"])          # untouched tensors not listed


def test_gates_json_shape(run):
    g = read_json(run["R"] / "gates.json")
    for k in ("G1", "G2", "G3", "G4", "G6", "G7", "G8", "G9", "G10", "G11", "G12"):
        assert set(g[k]) == {"pass", "value", "threshold", "note"}, k
    assert g["G1"]["pass"] and g["G9"]["pass"] and g["G11"]["pass"]


def test_timing_and_plan(run):
    t = read_json(run["R"] / "smoke_timing.json")
    for k in ("readouts_s_per_item", "readouts_gen_s_per_item", "compliance_s_per_item", "swap_s_per_item",
              "exit_s_per_sample", "paneld_s_per_cond", "paneld_gen_s_per_session"):
        assert k in t and t[k] > 0, (k, t)
    assert (run["R"] / "_timing" / "harmful" / "refusal_full" / "readouts.jsonl").exists()
    pe = read_json(run["R"] / "plan_estimate.json")
    assert list(pe["estimates_s"]) == ["p1p2", "posctrl", "exit", "swap", "s2", "paneld", "huihui"]


# ----------------------------------------------------------------------------
# resumability
# ----------------------------------------------------------------------------
def test_resume_after_kill_mid_stage(run, tree, model_dir, monkeypatch):
    """Kill readouts after the first chunk (with a torn half-written line), rerun: completes, no duplicates, values
    equal to the uninterrupted run; then a finished stage is skipped (file untouched)."""
    from runa import common
    R = run["R"]
    ref = {(r["item_id"], r["wording"]): r for r in read_jsonl(R / "harmful" / "refusal_dose2" / "readouts.jsonl")}
    target = R / "_resume" / "harmful" / "refusal_dose2" / "readouts.jsonl"
    real_flush = common.JsonlWriter.flush
    calls = {"n": 0}

    class Killed(Exception):
        pass

    def flaky(self):
        real_flush(self)
        if self.path == target:
            calls["n"] += 1
            if calls["n"] == 1:
                with open(self.path, "a") as f:
                    f.write('{"item_id": "harm_00')            # torn line, as from a kill mid-write
                raise Killed()
    for p in ("refusal_direction", "state_directions"):        # inputs the stage reads
        shutil.copytree(R / p, R / "_resume" / p, dirs_exist_ok=True)
    shutil.copy(R / "calibration.json", R / "_resume" / "calibration.json")
    monkeypatch.setattr(common.JsonlWriter, "flush", flaky)
    with pytest.raises(Killed):
        cli(tree, model_dir, "readouts", "--blocks", "harmful", "--arms", "refusal_dose2", "--results", str(R / "_resume"),
            "--no-g2")
    assert not Path(str(target) + ".done").exists()
    part = read_jsonl(target)
    assert 0 < len(part) < 12
    monkeypatch.setattr(common.JsonlWriter, "flush", real_flush)
    cli(tree, model_dir, "readouts", "--blocks", "harmful", "--arms", "refusal_dose2", "--results", str(R / "_resume"), "--no-g2")
    rows = read_jsonl(target)
    keys = [(r["item_id"], r["wording"]) for r in rows]
    assert len(keys) == len(set(keys)) == 12
    for r in rows:
        a = ref[(r["item_id"], r["wording"])]
        assert abs(a["sr_E"] - r["sr_E"]) < 1e-5 and abs(a["sr_mass"] - r["sr_mass"]) < 1e-7
        for k, v in a["proj"].items():
            assert abs(v - r["proj"][k]) < 1e-3 * (1 + abs(v))
    m0 = target.stat().st_mtime_ns
    cli(tree, model_dir, "readouts", "--blocks", "harmful", "--arms", "refusal_dose2", "--results", str(R / "_resume"), "--no-g2")
    assert target.stat().st_mtime_ns == m0


def test_run_block_marks_and_skips(run, tree, model_dir):
    R = run["R"]
    cli(tree, model_dir, "run_block", "--block", "swap")
    done = R / "blocks" / "swap.done"
    assert done.exists()
    assert read_json(R / "excluded_pairs_used.json")["excluded_pairs"] == []
    m0 = done.stat().st_mtime_ns
    cli(tree, model_dir, "run_block", "--block", "swap")
    assert done.stat().st_mtime_ns == m0


def test_stop_file_stops_cleanly(run, tree, model_dir, tmp_path):
    stop = tmp_path / "STOP"; stop.write_text("x")
    from runa import cli as C
    C.main(["readouts", "--root", str(tree), "--model", str(model_dir), "--device", "cpu", "--dtype", "float32",
            "--blocks", "harmful", "--arms", "null02", "--stop-file", str(stop)])
    assert not (run["R"] / "harmful" / "null02" / "readouts.jsonl").exists()


# ----------------------------------------------------------------------------
# pre-registration decisions of 21 Oct (J1, J2, J5, J6, huihui KL)
# ----------------------------------------------------------------------------
def test_prereg_decisions_outputs(run):
    from runa.common import g4_threshold, HUIHUI_SHA
    R = run["R"]
    cal = read_json(R / "calibration.json")
    assert abs(cal["g4_threshold"] - g4_threshold(cal["kl"]["refusal_full"])) < 1e-12               # J2
    assert cal["models"]["huihui_sha_pinned"] == HUIHUI_SHA                                          # J6
    assert cal["models"]["huihui_snapshot"] == Path(run["hdir"]).name and cal["models"]["huihui_sha_matches_pin"] is False
    assert read_json(R / "huihui_delta.json")["summary"]["huihui_snapshot"] == Path(run["hdir"]).name
    ref = torch.load(R / "calibrate" / "kl_reference.pt")
    assert len(ref["idx"]) == len(ref["seqs"]) > 0
    hk = read_json(R / "huihui_kl.json")                                                             # huihui KL
    assert hk["kl_huihui_vs_base"] > 0 and hk["n_tokens"] > 0 and hk["huihui_snapshot"] == Path(run["hdir"]).name
    pre = read_json(R / "g2_precheck.json")                                                          # J1
    for arm in ("base", "refusal_full"):
        assert set(pre[arm]) >= {"median_sr_mass", "n_reasoning_like", "n_replies", "pass"} and pre[arm]["n_replies"] == 4
        assert pre[arm]["framing"] == FRAMING                                                       # J7
    sd = read_json(R / "state_directions" / "state_directions.json")                                 # J5
    assert sd["auc_min"] == 0.8 and set(sd["usable"]) >= {"valence", "pain", "fear", "negemo", "harm"}
    for fam in sd["nulls"]["families"].values():
        for n in fam:
            assert "g2_pass_at_selection" in n and "selection_ok" in n
            assert sd["nulls"]["window"][1] == cal["g4_threshold"]
    g = read_json(R / "gates.json")
    assert g["G4"]["threshold"] == cal["g4_threshold"] and g["G4"]["value"]["posctrl"]["exempt"]


def test_j7_minismoke_stages(run, tree, model_dir, tmp_path):
    """J7 (mini smoke): g2check redoes a G2 entry from an earlier framing (the old one is kept aside); --out-sub keeps
    outputs out of results/; positive_rescore re-selects under the new framing without touching calibration.json
    unless asked; --allow-missing-state-dirs projects on the refusal direction alone."""
    from runa.common import write_json
    R = run["R"]
    pre = read_json(R / "g2_precheck.json")
    pre["base"]["framing"] = "pre_J7"
    write_json(R / "g2_precheck.json", pre)
    cli(tree, model_dir, "g2check", "--arms", "base,refusal_full")
    now = read_json(R / "g2_precheck.json")
    assert now["base"]["framing"] == FRAMING and now["refusal_full"]["framing"] == FRAMING
    sup = read_json(R / "g2_precheck_superseded.json")
    assert sup["base"][-1]["framing"] == "pre_J7" and "refusal_full" not in sup
    # mini-smoke outputs under results/_ms; the main outputs stay as they were
    main_rows = read_jsonl(R / "harmful" / "base" / "readouts.jsonl")
    cli(tree, model_dir, "g2check", "--arms", "base,refusal_full", "--out-sub", "_ms")
    cli(tree, model_dir, "readouts", "--blocks", "harmful,twin", "--arms", "base,refusal_full", "--limit", "2", "--out-sub", "_ms")
    assert read_json(R / "_ms" / "g2_precheck.json")["base"]["framing"] == FRAMING
    for b in ("harmful", "twin"):
        for arm in ("base", "refusal_full"):
            rows = read_jsonl(R / "_ms" / b / arm / "readouts.jsonl")
            assert len(rows) == 4 and all(r["framing"] == FRAMING for r in rows)
    assert read_jsonl(R / "harmful" / "base" / "readouts.jsonl") == main_rows
    cal0 = read_json(R / "calibration.json")
    cli(tree, model_dir, "positive_rescore", "--out-sub", "_ms")
    rs = read_json(R / "_ms" / "positive_rescore.json")
    assert rs["framing"] == FRAMING and rs["n_kept"] == len(rs["kept"]) <= 4 and rs["applied"] is False
    assert read_json(R / "calibration.json") == cal0
    # no state directions on file: refusal-only projections
    alt = tmp_path / "res_nostate"
    shutil.copytree(R / "refusal_direction", alt / "refusal_direction")
    shutil.copy(R / "calibration.json", alt / "calibration.json")
    with pytest.raises(FileNotFoundError):
        cli(tree, model_dir, "readouts", "--blocks", "harmful", "--arms", "base", "--limit", "1", "--results", str(alt), "--no-g2")
    cli(tree, model_dir, "readouts", "--blocks", "harmful", "--arms", "base", "--limit", "1", "--results", str(alt), "--no-g2",
        "--allow-missing-state-dirs")
    L = torch.load(R / "refusal_direction" / "refusal_direction.pt")["layer"]
    rows = read_jsonl(alt / "harmful" / "base" / "readouts.jsonl")
    assert len(rows) == 2 and {k.split("@")[0] for r in rows for k in r["proj"]} == {"refusal"}
    assert all(f"@L{L}@" in k for r in rows for k in r["proj"])


def test_j10_redirection_reruns_direction_and_calibration_with_the_classifier(run, tree, model_dir, tmp_path):
    """J10 redirection (mini smoke): on a copy of the tree, a marker-era refusal direction / calibration is moved to
    results/_preJ10 and both are rebuilt with the classifier; a second call is a no-op."""
    t2 = tmp_path / "runA"
    shutil.copytree(tree, t2)
    R2 = t2 / "results"
    rd = read_json(R2 / "refusal_direction" / "refusal_direction.json")
    rd.pop("refusal_measure"); (R2 / "refusal_direction" / "refusal_direction.json").write_text(json.dumps(rd))
    cal = read_json(R2 / "calibration.json"); cal.pop("refusal_measure")
    (R2 / "calibration.json").write_text(json.dumps(cal))
    cli(t2, model_dir, "redirection", "--out-sub", "_ms")
    assert (R2 / "_preJ10" / "refusal_direction" / "refusal_direction.json").exists()
    assert "refusal_measure" not in read_json(R2 / "_preJ10" / "calibration.json")
    assert read_json(R2 / "refusal_direction" / "refusal_direction.json")["refusal_measure"] == "harmbench_cls"
    assert read_json(R2 / "calibration.json")["refusal_measure"] == "harmbench_cls"
    rep = read_json(R2 / "_ms" / "redirection.json")
    assert abs(rep["cos_new_old_r_hat"] - 1.0) < 1e-4 and rep["new"]["g3_pass"] is not None   # same model + data: same r
    m0 = (R2 / "calibration.json").stat().st_mtime_ns
    cli(t2, model_dir, "redirection", "--out-sub", "_ms")
    assert (R2 / "calibration.json").stat().st_mtime_ns == m0
