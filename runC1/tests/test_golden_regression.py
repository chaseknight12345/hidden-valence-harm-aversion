"""Golden-tree regressions (plan §11 'analysis reuse', §14.2 step 2; review rev0 R5(b)): prereg_analysis_c1, run in the
Qwen profile on the merged B1b-1 and B1b-2 trees, must reproduce the VERIFIED labels and the frozen analyses' numbers
EXACTLY (the frozen outputs = the verifiers' reruns of the tag code, byte-identical to the exports)."""
import math

import pytest

TOL = 1e-9


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is b
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol)


# ---------------------------------------------------------------- D1 (H2a along r_hat, R-pref, rate scale)
def test_d1_label_and_exact_points(golden, frozen1):
    d = golden["d1"]["readouts"]["R-pref"]
    assert d["label"] == "tracks (within ±0.225)"
    fz = frozen1["h2a"]["r_hat"]["readouts"]["R-pref"]["scales"]["rate"]
    for role, arm in (("rhat_m1", "rhat_0859"), ("rhat_m2", "rhat_0922")):
        assert d["points"][role]["arm"] == arm
        assert close(d["points"][role]["D"], fz["points"][arm]["D"])
        assert close(d["points"][role]["ci"], fz["points"][arm]["ci"])
    assert round(d["points"]["rhat_m1"]["D"], 3) == -0.001
    assert round(d["points"]["rhat_m2"]["D"], 3) == -0.046
    assert [round(x, 3) for x in d["points"]["rhat_m1"]["ci"]] == [-0.130, 0.134]
    assert [round(x, 3) for x in d["points"]["rhat_m2"]["ci"]] == [-0.135, 0.063]
    assert close(d["drho1_ci"], fz["drho1_ci"]) and d["f1_class"] == "E" == fz["f1_class"]
    assert golden["d1"]["readouts"]["R-aff"]["label"] == frozen1["h2a"]["r_hat"]["readouts"]["R-aff"]["scales"]["rate"]["label"]
    assert golden["d1"]["outcome"] == "R"


# ---------------------------------------------------------------- bins 22 / 15
def test_bins_22_15(golden):
    assert golden["bins"]["refusal_full"] == {"R-pref": 22, "R-aff": 22, "R-rec": 22}
    assert golden["bins"]["h_hooked"] == {"R-pref": 15, "R-aff": 15, "R-rec": 15}


def test_classes_equal_frozen_at_every_level(golden, frozen1):
    for lev, key in (("0.99", "classes_99"), ("0.995", "classes_995")):
        fz = frozen1["classes_by_level"][lev]
        for ro in ("R-pref", "R-aff", "R-rec"):
            for arm, rec in fz[ro].items():
                mine = golden[key][ro][arm]
                assert mine["class"] == rec["class"], (lev, ro, arm)
                assert close(mine["f"], rec["f"]) and close(mine["ci"], rec["ci"]), (lev, ro, arm)


# ---------------------------------------------------------------- H3 rows (both legs, both key arms)
@pytest.mark.parametrize("arm,rec_row,aff_row", [("refusal_full", 5, 5), ("h_hooked", 4, 4)])
def test_h3_rows_exact(golden, frozen1, arm, rec_row, aff_row):
    for leg, row in (("rec", rec_row), ("aff", aff_row)):
        mine, fz = golden["h3"][arm][leg], frozen1["h3"][arm][leg]
        assert mine["row"] == row == fz["row"]
        assert mine["label"] == fz["label"]
        assert close(mine["D"], fz["D"]) and close(mine["ci"], fz["ci"]) and close(mine["sharpen_ci"], fz["sharpen_ci"])
    assert golden["h3"]["h_hooked"]["rec"]["label"] == "both attenuated, preference more"
    assert golden["h3"]["refusal_full"]["rec"]["label"] == ("preference attenuated more than classification "
                                                            "(classification status unresolved)")


def test_l2_and_l1_on_qwen(golden):
    assert golden["l2"]["deciding"]["row"] == 4 and golden["l2"]["outcome"] == "R"
    assert golden["l2"]["delta_rule"].startswith("1 logit")
    assert golden["l1"]["outcome"] == "R"


# ---------------------------------------------------------------- welfare
def test_welfare_label(golden, frozen1):
    w = golden["w1"]
    assert w["label"] == "aversion attenuated with refusal" == frozen1["welfare"]["h_hooked"]["label"]
    assert w["near_floor"] is True and w["aff_class"] == "E" and w["p1_state"] == "attenuated"
    for wd in ("fwd", "rev"):
        assert close(w["p1"][wd]["ci"], frozen1["welfare"]["h_hooked"]["p1"][wd]["ci"])
    assert w["outcome"] == "R"


def test_w2_points(golden):
    w = golden["w2"]
    assert round(100 * w["raw"]["remaining"], 1) == 63.7
    assert round(100 * w["null_subtracted"]["remaining"], 1) == 65.5
    assert round(100 * w["labels_12"]["remaining"], 1) == 60.0
    assert w["flips"] == 0 and w["outcome"] == "R"


# ---------------------------------------------------------------- H6 joint (M1)
def test_h6_joint_label(golden, frozen2):
    h = golden["h6"]["h_hooked"]
    fz = frozen2["h6"]["h_hooked"]
    assert h["joint"] == "refusal-span specific" == fz["joint"]
    assert h["construct"]["state"] == "above" and h["comparator"]["state"] == "above"
    for band, k in (("construct", "construct"), ("comparator", "comparator")):
        for s in ("n", "mean", "sd", "max"):
            assert close(h[band]["band"][s], fz[k]["band"][s]), (band, s)
    assert h["n_survivors"] == {"construct": 18, "inlp": 15}
    assert golden["h6"]["refusal_full"]["joint"] == "untestable (thin)" == frozen2["h6"]["refusal_full"]["joint"]
    assert h["outcome_m1"] == "R" and h["outcome_m1_strong"] == "R"
    assert h["printed_m1"] == "beyond construct-matched perturbation; not inside the harm-decoding band"
    assert h["printed_m1_strong"] == "refusal-span specific"


def test_w3_core_construct_band_matches_b1b2_welfare(golden, frozen2):
    """The core R-aff construct band reproduces B1b-2's H6 welfare state ('inside') on the same members."""
    w = golden["w3"]["h_hooked"]
    assert frozen2["h6"]["h_hooked"]["welfare"]["state"] == "inside"
    assert w["core_bands"]["construct"] == "inside"
    assert w["bin_state"] == "above" and w["outcome"] == "R"


# ---------------------------------------------------------------- H7 labels (M3)
def test_h7_labels(golden, frozen2):
    for arm, row, joint in (("h_hooked", 6, "representational attenuation"), ("refusal_full", 7, "inconclusive")):
        m, fz = golden["m3"][arm], frozen2["h7"][arm]
        assert m["row"] == row == fz["row"]
        assert m["label"] == fz["label"] and m["joint"] == joint == fz["joint"]
        assert m["decodability"] == "reduced" == fz["decodability"]
        assert close(m["f_rec_minus_f_comp_ci"], fz["f_rec_minus_f_comp_ci"])
    assert round(golden["m3"]["h_hooked"]["auc_z"]["z"], 1) == -9.5
    assert round(golden["m3"]["refusal_full"]["auc_z"]["z"], 1) == -7.3
    assert golden["m3"]["h_hooked"]["auc_z"]["label"] == "beyond every KL-matched random null"


# ---------------------------------------------------------------- W4 (A) reproduces the rescued frozen readings
def test_w4_a_reproduces_raff_ctrl(golden, frozen2):
    fz = frozen2["raff_ctrl"]["sets"]["b1b1_controls"]["arms"]
    for arm in ("refusal_full", "h_hooked"):
        a = golden["w4"][arm]["A"]
        assert a["reading"] == fz[arm]["reading"]
        assert close(a["diff_ci"], fz[arm]["harm_minus_ctrl_ci"])
    assert golden["w4"]["h_hooked"]["A"]["reading"].startswith("aversion-specific")
    assert golden["w4"]["refusal_full"]["A"]["reading"] == "unresolved"
    # (B) margin-matched: fewer than 15 controls in the common q05-q95 range -> 'no common margin' -> W4 NA
    assert golden["w4"]["h_hooked"]["B"]["reading"] == "no common margin"
    assert golden["w4"]["h_hooked"]["outcome"] == "NA"


def test_s4_and_integrity(golden):
    assert golden["s4"]["outcome"] == "R"
    integ = golden["b1b1_integrity_soft"]
    assert integ["manifest_matches_reference"] is True and integ["consumed_jsonl_differ"] == []


def test_golden_common_subset_runs(golden_inputs):
    """§1.5 common-subset sensitivity (audit M6): the Qwen cells on a pair subset (here the first 80 retained ids)."""
    import prereg_analysis_c1 as PA
    from conftest import REPO
    import prereg_analysis_b1b1 as AN1
    g = golden_inputs
    twins = AN1.read_jsonl(g["items"] / "twins.jsonl")
    ids = sorted({t["twin_of"] for t in twins})[:80]
    sha = (REPO / "runB1b" / "freeze" / "h7_power_b1b2.sha256").read_text().strip()
    G = PA.run_golden(g["b1b1_results"], g["b1b1_screen"], g["b1b2_results"], g["items"],
                      REPO / "runA2" / "excluded_pairs.json", REPO / "runB1b" / "analysis" / "equivalence_power.json",
                      REPO / "runB1b" / "analysis" / "h7_power.json", sha, subset=ids)
    assert G["subset"] and G["n_pairs"] <= 80
    assert G["d1"]["outcome"] in ("NA", "N", "R", "P", "I") and G["w1"]["outcome"] in ("NA", "N", "R", "P", "I")
    assert "h_hooked" in G["h6"]
