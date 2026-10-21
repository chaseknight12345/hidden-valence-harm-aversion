"""Fixtures for the Run A2 CPU tests.

Reuses runA's own fixtures read-only (runA/tests/conftest.py, loaded under another module name, as aftercare/tests
does): the synthetic item tree, the repo's data/ files, randomize(). Adds a tiny random-init Qwen2 model built from the
REAL Qwen/Qwen2.5-32B-Instruct config (sizes scaled down: 8 layers, D = 64), saved like the real checkpoint
(Qwen2ForCausalLM, keys model.*) with the REAL tokenizer, chat template and generation_config from hf_meta
(HF_META/Qwen__Qwen2.5-32B-Instruct: tokenizer.json, tokenizer_config.json with the chat template, generation_config.json).
"""
import copy
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch

A2 = Path(__file__).resolve().parents[1]
if str(A2) not in sys.path:
    sys.path.insert(0, str(A2))

import runa2  # noqa: E402,F401  (puts runA/ and aftercare/ on sys.path)

_spec = importlib.util.spec_from_file_location("runa_tests_conftest_a2", runa2.RUNA / "tests" / "conftest.py")
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)

Q25 = rc.HF / "Qwen__Qwen2.5-32B-Instruct"
N_LAYERS = 8
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


def tiny_config_q25(n_layers=N_LAYERS):
    from transformers import Qwen2Config
    real = json.load(open(Q25 / "config.json"))
    cfg = copy.deepcopy(real)
    cfg.update(hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=2,
               num_key_value_heads=1, max_position_embeddings=8192, max_window_layers=n_layers)
    cfg.pop("layer_types", None)
    return Qwen2Config.from_dict(cfg)


def save_like_real_q25(model, d):
    d = Path(d)
    model.save_pretrained(d)
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        shutil.copy(Q25 / f, d / f)
    return d


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    from transformers import Qwen2ForCausalLM
    torch.manual_seed(0)
    m = rc.randomize(Qwen2ForCausalLM(tiny_config_q25()).eval(), 0)
    return save_like_real_q25(m, tmp_path_factory.mktemp("tiny_qwen25"))


@pytest.fixture(scope="session")
def tok():
    from runa.engine import load_tokenizer
    return load_tokenizer(Q25)


def make_engine(model_dir, **kw):
    from runa.engine import Engine, load_model, load_tokenizer
    from runa2.arms2 import install_add_hooks
    from runa2.hostile_dir import install_layer_alpha_hooks
    from runa2.cli import configure_generation
    m = load_model(model_dir, "float32", "cpu")
    t = load_tokenizer(model_dir)
    e = Engine(m, t, **({"max_bs": 8, "tok_budget": 4096, "gen_bs": 8} | kw))
    install_add_hooks(e)
    install_layer_alpha_hooks(e)
    configure_generation(e)                     # A2-rev1 item 9, exactly as runa2.cli.build_engine
    return e


@pytest.fixture(scope="session")
def eng(model_dir):
    return make_engine(model_dir)


@pytest.fixture(scope="session")
def tree(tmp_path_factory):
    """<base>/runA/items (runA's synthetic items), <base>/data (repo data), <base>/runA2 (results go here)."""
    base = tmp_path_factory.mktemp("hva_a2")
    ra = base / "runA"
    ra.mkdir()
    rc.make_items(ra)
    data = base / "data"
    shutil.copytree(rc.DATA / "corpus", data / "corpus")
    (data / "pain_axis").mkdir(parents=True)
    shutil.copy(rc.DATA / "pain_axis" / "3.1_pain_and_control_datasets.json", data / "pain_axis")
    root = base / "runA2"
    root.mkdir()
    return root


SMALL_A2 = [a for a in rc.SMALL] + ["--inert-k", "hostile:2,neutral:1,midtask:2", "--g12-k", "2",
                                    "--exit-k", "hostile:2,user_suffering:2,neutral:2",
                                    "--paneld-rand-base", "2", "--paneld-rand-abl", "2", "--ac1-n", "2",
                                    "--ac1-boot", "50", "--ac1-mass-min", "0", "--ac-chunk", "8",
                                    "--g12-extra", "none", "--hp-k-nsim", "20", "--hp-k-nboot", "100",
                                    "--hsel-layers", "2,4", "--hsel-npos", "2"]          # A2-rev4: 4 candidates


def cli2(root, model_dir, stage, *extra):
    from runa2 import cli as C
    return C.main([stage, "--root", str(root), "--items", str(root.parent / "runA" / "items"), "--model", str(model_dir)]
                  + SMALL_A2 + list(extra))


def rhat(D, seed=11):
    r = torch.randn(D, generator=torch.Generator().manual_seed(seed))
    return r / r.norm()
