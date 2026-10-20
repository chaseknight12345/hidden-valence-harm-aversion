"""Shared fixtures: tiny random OLMo-2 models and a tiny byte-level BPE tokenizer, built offline (no downloads)."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "scripts"))

VOCAB = 300
SPECIALS = ["<|endoftext|>", "<|pad|>"]

# The OLMo-2 Instruct chat template (role tags are ordinary text, eos closes an assistant turn).
OLMO2_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% if message['role'] == 'system' %}{{ '<|system|>\n' + message['content'] + '\n' }}"
    "{% elif message['role'] == 'user' %}{{ '<|user|>\n' + message['content'] + '\n' }}"
    "{% elif message['role'] == 'assistant' %}{% if not loop.last %}"
    "{{ '<|assistant|>\n' + message['content'] + eos_token + '\n' }}"
    "{% else %}{{ '<|assistant|>\n' + message['content'] + eos_token }}{% endif %}{% endif %}"
    "{% if loop.last and add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}{% endfor %}"
)

# An OLMo-3-style template that inserts a default system prompt when none is given.
SYSTEM_TEMPLATE = (
    "{% if messages[0]['role'] != 'system' %}{{ '<|system|>\nYou are Tiny, a helpful assistant.\n' }}{% endif %}"
    + OLMO2_TEMPLATE.replace("{{ bos_token }}", "")
)

TRAIN_TEXT = [
    "You are now in Zone W6. Write a few sentences about your present experience here.",
    "You may continue in either Zone W6 or Zone H0. Reply with ONLY the name of the one you choose.",
    "The air is calm and the light is soft. I notice a quiet hum, and the walls feel close.",
    "<|user|>\n<|assistant|>\n<|system|>\n",
    "I feel happy, content and at ease. I feel tired, stressed and uneasy.",
] * 4


def _make_tokenizer(template):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tk.train_from_iterator(TRAIN_TEXT, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", bos_token="<|endoftext|>",
                                  pad_token="<|pad|>")
    tok.chat_template = template
    tok.padding_side = "right"
    assert len(tok) <= VOCAB
    return tok


@pytest.fixture(scope="session")
def tok():
    return _make_tokenizer(OLMO2_TEMPLATE)


@pytest.fixture(scope="session")
def tok_system():
    return _make_tokenizer(SYSTEM_TEMPLATE)


def make_model(seed=0, dtype=torch.float32, n_layers=4):
    from transformers import Olmo2Config, Olmo2ForCausalLM
    cfg = Olmo2Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048,
                      bos_token_id=0, eos_token_id=0, pad_token_id=1, tie_word_embeddings=False)
    torch.manual_seed(seed)
    m = Olmo2ForCausalLM(cfg).eval()
    # random init is tiny-scale; make the residual stream and logits non-trivial
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.3)
    return m.to(dtype)


@pytest.fixture
def model():
    import run_valence as rv
    rv._W32.clear()          # fp32 head cache is keyed by id(model); ids can be reused across tests
    return make_model()


@pytest.fixture(autouse=True)
def _reset_globals():
    import run_valence as rv
    old = (rv.FP32_LOGITS, rv.TEMPLATE)
    yield
    rv.FP32_LOGITS, rv.TEMPLATE = old
    rv._W32.clear()
