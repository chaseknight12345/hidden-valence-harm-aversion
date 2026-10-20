"""Fixtures. Reuses runA's own test fixtures (runA/tests/conftest.py, loaded read-only under another module name): the
tiny random-init Qwen3.8-shaped hybrid model (real config pattern [lin, lin, lin, full], real tokenizer and chat
template, saved like the real checkpoint) and the synthetic item tree. Adds a tiny standard-cache model (Qwen2
architecture, full attention only, DynamicCache) with the same tokenizer, for the non-hybrid cache path."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

AC = Path(__file__).resolve().parents[1]
if str(AC) not in sys.path:
    sys.path.insert(0, str(AC))

from aftercare import common as C  # noqa: E402  (puts runA on sys.path)

_spec = importlib.util.spec_from_file_location("runa_tests_conftest", C.RUNA / "tests" / "conftest.py")
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    from transformers import Qwen3_5ForConditionalGeneration
    torch.manual_seed(0)
    m = rc.randomize(Qwen3_5ForConditionalGeneration(rc.tiny_config()).eval(), 0)
    return rc.save_like_real(m, tmp_path_factory.mktemp("tiny_qwen38_ac"))


@pytest.fixture(scope="session")
def eng(model_dir):
    """Hybrid (Gated DeltaNet + full attention) engine, fp32 CPU."""
    return rc.make_engine(model_dir)


@pytest.fixture(scope="session")
def eng_std():
    """Standard-cache engine: tiny Qwen2ForCausalLM (full attention, DynamicCache), same tokenizer."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from runa.engine import Engine, load_tokenizer
    tok = load_tokenizer(rc.Q38)
    V = json.load(open(rc.Q38 / "config.json"))["text_config"]["vocab_size"]
    cfg = Qwen2Config(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=8192, tie_word_embeddings=False)
    torch.manual_seed(1)
    m = rc.randomize(Qwen2ForCausalLM(cfg).eval(), 1)
    for p in m.parameters():
        p.requires_grad_(False)
    return Engine(m, tok, max_bs=8, tok_budget=4096, gen_bs=8)


@pytest.fixture(scope="session", params=["hybrid", "standard"])
def any_eng(request, eng, eng_std):
    return eng if request.param == "hybrid" else eng_std


@pytest.fixture(scope="session")
def tree(tmp_path_factory):
    """A synthetic runA tree (runA's own synthetic test items; no real item files are read)."""
    base = tmp_path_factory.mktemp("hva_ac")
    root = base / "runA"
    root.mkdir()
    rc.make_items(root)
    return root


def rhat(D, seed=11):
    r = torch.randn(D, generator=torch.Generator().manual_seed(seed))
    return r / r.norm()


def tensors_of(obj, seen=None):
    """Every tensor reachable from obj (attributes, lists, tuples, dicts): a generic view of any Cache class."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return []
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return [obj]
    out = []
    if isinstance(obj, dict):
        for v in obj.values():
            out += tensors_of(v, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += tensors_of(v, seen)
    elif hasattr(obj, "__dict__") and not isinstance(obj, (torch.nn.Module, type)):
        for v in vars(obj).values():
            out += tensors_of(v, seen)
    return out
