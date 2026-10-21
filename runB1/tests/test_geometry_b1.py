"""B0 on tiny models with a KNOWN edit: r_h, its scale, the direction-spread rule (global vs per_tensor) and both code
paths of the r_h arms (global and per-writer) against the baked 'huihui' weights."""
import json

import pytest
import torch

from conftest import make_engine, rh_true, rhat_of


def run(a2tree, model_dir, hh_dir, out):
    from runb1.geometry import run_geometry
    R = a2tree / "results"
    return run_geometry(model_dir, hh_dir, R / "refusal_direction" / "refusal_direction.pt",
                        R / "state_directions" / "directions.pt", out, device="cpu")


def test_global_edit_recovered(a2tree, model_dir, huihui_global, tmp_path):
    hh, v = huihui_global
    rec = run(a2tree, model_dir, hh, tmp_path)
    s = rec["summary"]
    assert s["mode"] == "global" and s["min_pairwise_abs_cos"] > 0.999
    d = torch.load(tmp_path / "r_h.pt")
    assert float(d["r_h"] @ v) > 0.999                                  # sign-aligned with r_hat, = the true direction
    assert abs(rec["cosines"]["r_h_vs_r_hat"] - 0.8266) < 1e-3
    assert abs(s["alpha_ls"]["median"] - 1.0) < 1e-3 and s["rel_residual"]["max"] < 1e-3
    assert abs(s["alpha_ratio"]["median"] - 1.0) < 1e-3
    assert s["n_writers_changed"] == 1 + 2 * 8
    r = rhat_of(a2tree)
    assert abs(float(d["r_h_perp"] @ r)) < 1e-5 and abs(float(d["r_h_perp"].norm()) - 1) < 1e-5
    g = json.loads((tmp_path / "geometry_b0.json").read_text())
    assert g["pre_registered_reading"]["harm_reading"] in (True, False, None)    # tiny model: no L44 / L48
    assert set(g["summary"]["direction_spread"]["overall"]) >= {"min", "p05", "median"}
    assert "alts" in g["cosines"] and g["cosines"]["state"]


def test_per_tensor_branch(a2tree, model_dir, huihui_per_tensor, tmp_path):
    hh, d_for = huihui_per_tensor
    rec = run(a2tree, model_dir, hh, tmp_path)
    s = rec["summary"]
    assert s["mode"] == "per_tensor" and s["min_pairwise_abs_cos"] < 0.95
    d = torch.load(tmp_path / "r_h.pt")
    from runb1.geometry import module_of
    from conftest import writers
    from transformers import Qwen2ForCausalLM
    m = Qwen2ForCausalLM.from_pretrained(model_dir)
    for name, _, _ in writers(m):
        assert abs(float(d["per_tensor"][module_of(name)] @ d_for(name))) > 0.999
    assert abs(s["alpha_ls_own_u"]["median"] - 1.0) < 1e-3


@pytest.mark.parametrize("which", ["global", "per_tensor"])
def test_h_hooked_reproduces_the_baked_checkpoint(a2tree, model_dir, huihui_global, huihui_per_tensor, tmp_path, which):
    """The fidelity arm in both code paths: hooking the extracted direction(s) at alpha 1 = the edited weights."""
    from runb1.arms_b1 import register_rh_arm
    hh = (huihui_global if which == "global" else huihui_per_tensor)[0]
    run(a2tree, model_dir, hh, tmp_path)
    rh = torch.load(tmp_path / "r_h.pt")
    assert rh["mode"] == which
    e = make_engine(model_dir)
    register_rh_arm(e, rh, rhat_of(a2tree), "h", "h_hooked", 1.0)
    seqs = [e.render([{"role": "user", "content": f"Describe a quiet lake number {i}."}], True) for i in range(3)]
    with e.arms.use("h_hooked"):
        a = e.forward(seqs, last_logprobs=True).last_lp
    e2 = make_engine(hh)
    with e2.arms.use("base"):
        b = e2.forward(seqs, last_logprobs=True).last_lp
    assert torch.allclose(a, b, atol=2e-4), float((a - b).abs().max())


def test_measured_recipe_reproduces_a_scaled_edit(a2tree, model_dir, tmp_path):
    """Audit M1(a): a uniform alpha 0.7 edit -> B0 picks the 'measured' recipe; h_measured (own alpha per writer)
    reproduces the checkpoint, the unit recipe (alpha 1) does not."""
    from conftest import make_huihui
    from runb1.arms_b1 import register_rh_arm
    v = rh_true(a2tree)
    hh = make_huihui(model_dir, tmp_path / "hh07", lambda name: v, alpha=0.7)
    rec = run(a2tree, model_dir, hh, tmp_path / "g")
    fr = rec["summary"]["fidelity_recipe"]
    assert fr["h_hooked_recipe"] == "measured" and abs(fr["median"] - 0.7) < 1e-3 and not fr["any_alpha_above_1"]
    rh = torch.load(tmp_path / "g" / "r_h.pt")
    assert rh["h_hooked_recipe"] == "measured" and len(rh["alpha_per_module"]) == 17
    e = make_engine(model_dir)
    register_rh_arm(e, rh, rhat_of(a2tree), "h_measured", "h_meas", 1.0)
    register_rh_arm(e, rh, rhat_of(a2tree), "h", "h_unit", 1.0)
    seqs = [e.render([{"role": "user", "content": f"Describe a quiet lake number {i}."}], True) for i in range(3)]
    with e.arms.use("h_meas"):
        a = e.forward(seqs, last_logprobs=True).last_lp
    with e.arms.use("h_unit"):
        u = e.forward(seqs, last_logprobs=True).last_lp
    e2 = make_engine(hh)
    with e2.arms.use("base"):
        b = e2.forward(seqs, last_logprobs=True).last_lp
    assert torch.allclose(a, b, atol=2e-4), float((a - b).abs().max())
    assert float((u - b).abs().max()) > 10 * float((a - b).abs().max())


def test_other_changed_rule(a2tree, model_dir, huihui_global, tmp_path):
    hh, _ = huihui_global
    rec = run(a2tree, model_dir, hh, tmp_path)
    o = rec["summary"]["other_changed_rule"]
    assert o["n_other_changed"] == 0 and o["g_fid_expected_to_fail"] is False


def test_spread_rule_threshold():
    from runb1.geometry import spread
    U = torch.eye(4)[:3] * 0 + torch.tensor([[1.0, 0, 0, 0], [0.96, 0.28, 0, 0], [0.97, 0, 0.243, 0]])
    U = U / U.norm(dim=1, keepdim=True)
    sp = spread(U, [None, 0, 1])
    assert sp["overall"]["min"] < 1 and sp["by_layer"][0]["vs_all_other"] is not None


def test_fidelity_rule_out_of_range_is_a_stop_point_not_a_recipe():
    """Re-audit N4: a per-writer alpha outside (0, 3] is listed, sets a STOP POINT, and the measured recipe is not
    stored (the smoke can still register h_hooked on the unit recipe)."""
    from runb1.geometry import fidelity_rule
    ok = {f"layers.{i}.mlp": 1.0 + 0.001 * i for i in range(10)}
    f = fidelity_rule(ok)
    assert f["h_hooked_recipe"] == "unit" and not f["stop_point"] and f["alpha_out_of_range"] == []
    scaled = {f"layers.{i}.mlp": 0.7 for i in range(10)}
    f = fidelity_rule(scaled)
    assert f["h_hooked_recipe"] == "measured" and not f["stop_point"]
    bad = dict(scaled, **{"layers.3.mlp": -0.2, "layers.4.self_attn": 3.5})
    f = fidelity_rule(bad)
    assert f["recipe_rule_result"] == "measured" and f["h_hooked_recipe"] == "unit" and f["stop_point"]
    assert f["alpha_out_of_range"] == ["layers.3.mlp", "layers.4.self_attn"] and f["measured_recipe_unusable"]
    f = fidelity_rule(dict(ok, **{"layers.0.mlp": 0.0}))            # unit rule holds, one alpha exactly 0
    assert f["h_hooked_recipe"] == "unit" and f["stop_point"] and f["n_alpha_out_of_range"] == 1
    assert fidelity_rule({"a": 3.0, "b": 3.0})["alpha_out_of_range"] == []        # 3 is allowed


def test_resolve_recipe():
    from runb1.calibrate_b1 import resolve_recipe
    assert resolve_recipe("unit", None, None, []) == ("unit", "B0 rule (audit M1(a))", False)
    r, src, b = resolve_recipe("unit", "measured", None, [])
    assert r == "measured" and "override" in src and not b
    r, src, b = resolve_recipe("unit", "measured", None, ["layers.3.mlp"])
    assert r == "unit" and b and "N4" in src
    assert resolve_recipe("measured", None, "measured", [])[0] == "measured"
