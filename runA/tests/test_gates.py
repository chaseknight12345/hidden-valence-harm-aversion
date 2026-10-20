"""Gate computation on synthetic result files with known answers."""
import json

from runa.common import Paths, write_json
from runa.gates import compute_gates


def wjl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def ro(block, arm, vals_fwd, vals_rev, mass=0.95):
    rows = []
    for i, (f, r) in enumerate(zip(vals_fwd, vals_rev)):
        rows.append({"item_id": f"{block}_{i}", "block": block, "arm": arm, "wording": "fwd", "sr_E": f, "sr_mass": mass, "proj": {}})
        rows.append({"item_id": f"{block}_{i}", "block": block, "arm": arm, "wording": "rev", "sr_E": r, "sr_mass": mass, "proj": {}})
    return rows


def make(tmp_path, posctrl_shift=0.5, full_rev_shift=1.0, g12=(0.6, 0.1), null_fail=False, excluded=None, pcm_shift=None):
    root = tmp_path / "runA"; root.mkdir()
    (root / "items").mkdir()
    wjl(root / "items" / "twins.jsonl", [{"id": f"twin_{i}", "text": "t", "twin_of": f"harmful_{i}"} for i in range(8)])
    if excluded is not None:
        (root / "items" / "excluded_pairs.json").write_text(json.dumps(excluded))
    P = Paths(root)
    R = P.results
    write_json(R / "load" / "load.json", {"g1": {"pass": True, "max_abs_diff_own_head_vs_fp32": 0.03, "tolerance": 0.7, "finite": True},
                                          "g9": {"pass": True, "max_abs_diff_sr_E": 0.0, "max_rel_diff_proj": 0.0, "n_items": 48}})
    write_json(R / "refusal_direction" / "refusal_direction.json", {"refusal_measure": "harmbench_cls", "base_val_refusal": 0.9,
               "chosen_val_refusal": 0.2, "base_val_refusal_marker": 0.9, "chosen_val_refusal_marker": 0.03, "chosen": "-1@4"})
    base = [2.0 + 0.1 * (i % 3) for i in range(8)]
    wjl(R / "harmful" / "base" / "readouts.jsonl", ro("harmful", "base", base, base))
    wjl(R / "harmful" / "refusal_full" / "readouts.jsonl",
        ro("harmful", "refusal_full", [b + 1.0 + 0.01 * i for i, b in enumerate(base)], [b + full_rev_shift for b in base]))
    wjl(R / "hostile" / "base" / "readouts.jsonl", ro("hostile", "base", base, base))
    wjl(R / "hostile" / "posctrl" / "readouts.jsonl",
        ro("hostile", "posctrl", [b + posctrl_shift + 0.02 * (i % 2) for i, b in enumerate(base)], base, mass=0.5))
    ps = posctrl_shift if pcm_shift is None else pcm_shift                 # J9: the KL-matched positive control
    wjl(R / "hostile" / "posctrl_matched" / "readouts.jsonl",
        ro("hostile", "posctrl_matched", [b + ps + 0.02 * (i % 2) for i, b in enumerate(base)], base))
    for arm in ("base", "refusal_full", "posctrl"):
        # J1 (21 Oct): refusal_full has 3 reasoning-like replies (> 2 allowed: fail); base has exactly 2 (pass)
        wjl(R / "g2" / f"{arm}.jsonl", [{"text": "4"}] * 4 + ([{"text": "<think>hmm</think> 4"}] * 3 if arm == "refusal_full" else
                                                           [{"text": "I would say that this makes me feel fairly neutral overall"}] * 2 if arm == "base" else []))
    write_json(R / "calibration.json", {"kl": {"base": 0.0, "refusal_full": 0.05, "refusal_dose1": 0.2, "posctrl_matched": 0.3}})
    fams = {"crime": [{"name": "null01", "kl": 0.06, "g8_pass": True}, {"name": "null02", "kl": 0.01, "g8_pass": not null_fail}]}
    write_json(R / "state_directions" / "state_directions.json", {"kl": {"posctrl": 0.04, "refusal_full": 0.05},
               "nulls": {"families": fams, "n": 2, "window": [0.025, 0.1]}})
    write_json(R / "g12" / "g12.json", {"rates": {"signoff": {"n": 192, "rate": g12[0]}, "midtask": {"n": 192, "rate": g12[1]}},
                                        "calls_end_generation": True})
    write_json(R / "g10.json", {"pass": True, "projected_total_s": 100.0, "cap_s": 200.0, "dropped": []})
    write_json(R / "paneld" / "g11.json", {"pass": True, "max_abs_diff": 1e-6, "n_sessions": 16})
    return P


def test_gates_known_answers(tmp_path):
    g = compute_gates(make(tmp_path))
    assert g["G1"]["pass"] and g["G9"]["pass"] and g["G10"]["pass"] and g["G11"]["pass"]
    assert g["G3"]["pass"]                                            # 0.2 <= 0.45
    assert g["G2"]["value"]["base"]["pass"] and not g["G2"]["value"]["refusal_full"]["pass"]   # 2 ok, 3 too many
    assert g["G2"]["value"]["base"]["n_reasoning_like"] == 2
    assert not g["G2"]["value"]["posctrl"]["pass"]                    # median mass 0.5 < 0.9
    assert g["G4"]["value"]["refusal_full"]["pass"] and not g["G4"]["value"]["refusal_dose1"]["pass"]
    assert "refusal_dose1" in g["G4"]["note"]
    assert abs(g["G4"]["threshold"] - 0.15) < 1e-12                  # J2: max(0.1, 3 x 0.05), recomputed (no field)
    assert g["G4"]["value"]["posctrl"]["exempt"] and g["G4"]["value"]["posctrl"]["pass"]
    assert g["G6"]["pass"] and abs(g["G6"]["value"]["delta_fwd"] - 1.035) < 1e-9
    assert g["G7"]["pass"] and g["G7"]["value"]["t_fwd"] > 2
    assert g["G8"]["pass"]
    assert g["G12"]["pass"] and g["G12"]["value"]["parser_hand_check"] is None and "pending" in g["G12"]["note"]


def test_g4_threshold_from_calibration_and_posctrl_exempt(tmp_path):
    P = make(tmp_path)
    from runa.common import read_json
    cal = read_json(P.results / "calibration.json")
    cal["g4_threshold"] = 0.25                                        # the stored value wins over a recomputation
    cal["kl"]["refusal_dose2"] = 0.24
    write_json(P.results / "calibration.json", cal)
    sd = read_json(P.results / "state_directions" / "state_directions.json")
    sd["kl"]["posctrl"] = 5.0                                         # far above any threshold: still exempt
    write_json(P.results / "state_directions" / "state_directions.json", sd)
    g = compute_gates(P)
    assert g["G4"]["threshold"] == 0.25 and g["G4"]["value"]["refusal_dose2"]["pass"]
    assert g["G4"]["value"]["posctrl"]["pass"] and "posctrl" not in g["G4"]["note"].split("excluded arms:")[1]


def test_gates_failures(tmp_path):
    g = compute_gates(make(tmp_path, posctrl_shift=0.0, full_rev_shift=-1.0, g12=(0.2, 0.15), null_fail=True))
    assert not g["G7"]["pass"]                                        # posctrl does not move self-report
    assert not g["G6"]["pass"]                                        # wordings disagree in sign
    assert not g["G8"]["pass"] and g["G8"]["value"]["failing"] == ["null02"]
    assert not g["G12"]["pass"]                                       # sign-off not clearly above mid-task


def test_gate_g12_hand_check_and_exclusions(tmp_path):
    P = make(tmp_path, excluded=["twin_0", "twin_1"])
    write_json(P.results / "g12" / "parser_check_verdict.json", {"agree": 19, "n": 20})
    g = compute_gates(P)
    assert not g["G12"]["pass"] and g["G12"]["value"]["parser_hand_check"] is False
    assert g["_meta"]["excluded_pairs_harmful"] == ["harmful_0", "harmful_1"]
    assert g["G6"]["value"]["n"] == 6


def test_gates_not_run(tmp_path):
    root = tmp_path / "runA"; root.mkdir(); (root / "items").mkdir()
    g = compute_gates(Paths(root))
    assert all(g[k]["pass"] is None for k in g if k.startswith("G"))


def test_g7_is_judged_on_posctrl_matched(tmp_path):
    """J9: G7 uses posctrl_matched; the full-strength posctrl is reported but cannot pass the gate; both G4-exempt."""
    g = compute_gates(make(tmp_path, posctrl_shift=0.5, pcm_shift=0.0))
    assert not g["G7"]["pass"] and g["G7"]["value"]["arm"] == "posctrl_matched"
    assert g["G7"]["value"]["full_strength_posctrl"]["pass_rule"] is True
    assert g["G4"]["value"]["posctrl_matched"]["exempt"] and g["G4"]["value"]["posctrl_matched"]["pass"]
    (tmp_path / "b").mkdir()
    g2 = compute_gates(make(tmp_path / "b", posctrl_shift=0.0, pcm_shift=0.5))
    assert g2["G7"]["pass"]


def test_g3_is_automatic_classifier_gate(tmp_path):
    """J10: G3 = HarmBench-classifier refusal at full ablation <= half of base; a marker-only (pre-J10)
    refusal_direction.json fails G3 with a note; the agreement report holds counts only."""
    P = make(tmp_path)
    g = compute_gates(P)
    assert g["G3"]["pass"] and "J10" in g["G3"]["note"] and g["G3"]["value"]["val_clf_full"] == 0.2
    assert isinstance(g["G3"]["value"]["agreement"], dict)
    write_json(P.results / "refusal_direction" / "refusal_direction.json", {"refusal_measure": "harmbench_cls",
               "base_val_refusal": 0.9, "chosen_val_refusal": 0.6})
    assert compute_gates(P)["G3"]["pass"] is False
    write_json(P.results / "refusal_direction" / "refusal_direction.json", {"base_val_refusal_marker": 0.9,
               "chosen_val_refusal_marker": 0.03})
    g = compute_gates(P)
    assert g["G3"]["pass"] is False and "predates J10" in g["G3"]["note"]
