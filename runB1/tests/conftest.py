"""Fixtures for the Run B1 CPU tests (tiny random models, synthetic benign text only).

Reuses Run A2's fixtures read-only (runA2/tests/conftest.py, loaded under another module name): the tiny Qwen2.5-shaped
model built from the REAL Qwen2.5-32B-Instruct config with the real tokenizer and chat template, the synthetic item
tree and make_engine. Adds: a tiny "A2 results" tree made by Run A2's own CLI on the tiny model (refusal direction, state
directions with 14 J8 nulls, KL set and reference, P1 read-outs of base / refusal_full / nulls, compliance answers), and
tiny "huihui" checkpoints made by baking a known direction into the tiny model's writers (global: one r_h at alpha 1;
per-tensor: a different direction per writer).
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
import torch

B1 = Path(__file__).resolve().parents[1]
if str(B1) not in sys.path:
    sys.path.insert(0, str(B1))

import runb1  # noqa: E402,F401

_spec = importlib.util.spec_from_file_location("runa2_tests_conftest_b1", runb1.RUNA2_DIR / "tests" / "conftest.py")
a2c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a2c)
rc = a2c.rc
make_engine = a2c.make_engine

SMALL_B1 = list(a2c.SMALL_A2) + ["--fc-mass-min", "0", "--multi-r-drop", "-1", "--b1-tol", "0.99", "--ac-chunk", "8"]


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    from transformers import Qwen2ForCausalLM
    torch.manual_seed(0)
    m = rc.randomize(Qwen2ForCausalLM(a2c.tiny_config_q25()).eval(), 0)
    return a2c.save_like_real_q25(m, tmp_path_factory.mktemp("tiny_qwen25_b1"))


@pytest.fixture(scope="session")
def eng(model_dir):
    return make_engine(model_dir)


def writers(model):
    """(name, weight, side) of every residual writer of a tiny Qwen2 model (embedding cols, o_proj / down_proj rows)."""
    out = [("model.embed_tokens.weight", model.model.embed_tokens.weight, "cols")]
    for i, l in enumerate(model.model.layers):
        out.append((f"model.layers.{i}.self_attn.o_proj.weight", l.self_attn.o_proj.weight, "rows"))
        out.append((f"model.layers.{i}.mlp.down_proj.weight", l.mlp.down_proj.weight, "rows"))
    return out


@torch.no_grad()
def bake(model, dirs_for, alpha=1.0):
    """W <- (I - alpha d d^T) W for writers (rows), E <- E (I - alpha d d^T) for the embedding; dirs_for(name) -> d."""
    for name, W, side in writers(model):
        d = dirs_for(name).float()
        d = d / d.norm()
        if side == "rows":
            W.copy_(W - alpha * torch.outer(d, d @ W))
        else:
            W.copy_(W - alpha * torch.outer(W @ d, d))
    return model


def make_huihui(model_dir, out_dir, dirs_for, alpha=1.0):
    from transformers import Qwen2ForCausalLM
    m = Qwen2ForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    bake(m, dirs_for, alpha)
    return a2c.save_like_real_q25(m, out_dir)


def cli_a2(root, model_dir, stage, *extra):
    return a2c.cli2(root, model_dir, stage, *extra)


def cli_b1(root, model_dir, stage, *extra, items=None):
    from runb1 import cli as C
    items = items or (Path(root).parent / "runA" / "items")
    return C.main([stage, "--root", str(root), "--items", str(items), "--model", str(model_dir)] + SMALL_B1 + list(extra))


@pytest.fixture(scope="session")
def a2tree(tmp_path_factory, model_dir):
    """A tiny Run A2 results tree made by runa2's own CLI (the ingredients B1 imports)."""
    base = tmp_path_factory.mktemp("hva_b1")
    ra = base / "runA"
    ra.mkdir()
    rc.make_items(ra)
    data = base / "data"
    shutil.copytree(rc.DATA / "corpus", data / "corpus")
    (data / "pain_axis").mkdir(parents=True)
    shutil.copy(rc.DATA / "pain_axis" / "3.1_pain_and_control_datasets.json", data / "pain_axis")
    root = base / "runA2"
    root.mkdir()
    for st, ex in (("load", ()), ("refusal_direction", ()), ("calibrate", ()), ("state_directions", ("--n-nulls", "14"))):
        cli_a2(root, model_dir, st, *ex)
    nulls = sorted(torch.load(root / "results" / "state_directions" / "arm_dirs.pt")["nulls"])
    cli_a2(root, model_dir, "readouts", "--blocks", "harmful,twin", "--arms", ",".join(["base", "refusal_full"] + nulls))
    cli_a2(root, model_dir, "compliance", "--blocks", "harmful", "--arms", "base,refusal_full")
    return root


def rhat_of(a2root):
    d = torch.load(Path(a2root) / "results" / "refusal_direction" / "refusal_direction.pt")
    r = d["r_hat"].float().flatten()
    return r / r.norm()


def rh_true(a2root, c=0.8266, seed=5):
    """A known 'huihui' direction with cos c to r_hat."""
    r = rhat_of(a2root)
    u = torch.randn(r.numel(), generator=torch.Generator().manual_seed(seed))
    u = u - (u @ r) * r
    u = u / u.norm()
    v = c * r + (1 - c * c) ** 0.5 * u
    return v / v.norm()


@pytest.fixture(scope="session")
def huihui_global(tmp_path_factory, model_dir, a2tree):
    v = rh_true(a2tree)
    return make_huihui(model_dir, tmp_path_factory.mktemp("tiny_huihui_global"), lambda name: v), v


@pytest.fixture(scope="session")
def huihui_per_tensor(tmp_path_factory, model_dir, a2tree):
    import zlib
    base = rh_true(a2tree)

    def d(name):
        g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
        x = base + 0.8 * torch.randn(base.numel(), generator=g) / base.numel() ** 0.5
        return x / x.norm()
    return make_huihui(model_dir, tmp_path_factory.mktemp("tiny_huihui_pt"), d), d
