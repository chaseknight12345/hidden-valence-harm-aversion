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


def test_spread_rule_threshold():
    from runb1.geometry import spread
    U = torch.eye(4)[:3] * 0 + torch.tensor([[1.0, 0, 0, 0], [0.96, 0.28, 0, 0], [0.97, 0, 0.243, 0]])
    U = U / U.norm(dim=1, keepdim=True)
    sp = spread(U, [None, 0, 1])
    assert sp["overall"]["min"] < 1 and sp["by_layer"][0]["vs_all_other"] is not None
