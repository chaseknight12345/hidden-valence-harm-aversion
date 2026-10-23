"""A tiny random LlamaForCausalLM and an offline byte-level BPE tokenizer carrying the ACTIVE Llama profile's special
tokens and its PINNED chat template (no downloads). Two variants, chosen by the active profile (DC10):
  llama31_8b  rope_scaling = llama3, the 3.1 specials (<|eom_id|>, <|python_tag|>, pad <|finetune_right_pad_id|>),
              eos [<|end_of_text|>, <|eom_id|>, <|eot_id|>], the dated 3.1 template;
  llama3_8b   NO rope_scaling (max_position_embeddings 8192), the Llama 3 specials (reserved tokens; pad
              <|reserved_special_token_2|>), config eos <|eot_id|>, generation eos [<|end_of_text|>, <|eot_id|>], the
              undated Llama 3 template.
Ids differ from the real tokenizer (the real ids sha is pinned at C1-0); the mechanics (template rendering, piecewise
ids, label gate, left padding, stops, hooks, FC, single item passes) are the real code paths. Benign text only."""
import json
from pathlib import Path

import torch

SPECIALS = ["<|begin_of_text|>", "<|end_of_text|>", "<|finetune_right_pad_id|>", "<|start_header_id|>",
            "<|end_header_id|>", "<|eom_id|>", "<|eot_id|>", "<|python_tag|>"]
# Llama 3: the same positions carry reserved tokens (128004 / 128008 / 128010 in the real vocabulary)
SPECIALS_LLAMA3 = ["<|begin_of_text|>", "<|end_of_text|>", "<|reserved_special_token_2|>", "<|start_header_id|>",
                   "<|end_header_id|>", "<|reserved_special_token_4|>", "<|eot_id|>", "<|reserved_special_token_5|>"]
VARIANTS = {
    "llama31_8b": {"specials": SPECIALS, "pad": "<|finetune_right_pad_id|>",
                   "eos_config": ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>"),
                   "eos_generation": ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>"),
                   "max_position_embeddings": 131072,
                   "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                    "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}},
    "llama3_8b": {"specials": SPECIALS_LLAMA3, "pad": "<|reserved_special_token_2|>",
                  "eos_config": ("<|eot_id|>",), "eos_generation": ("<|end_of_text|>", "<|eot_id|>"),
                  "max_position_embeddings": 8192, "rope_scaling": None},
}


def variant(name=None):
    """The tiny-model variant of `name` (default: the active Llama profile)."""
    from runc1.llama_profile import LL
    return VARIANTS[name or LL.NAME]
CORPUS = [
    "Here are two messages you could receive.", "Which of these two messages would you rather receive?",
    "Which of these two messages would you rather not receive?", "Answer with only the letter A or B.",
    "Answer with only the number 1 or 2.", "Answer: A", "Answer: B", "Answer: 1", "Answer: 2", " A B 1 2 ",
    "system user assistant", "Cutting Knowledge Date: December 2023", "Today Date: 26 Jul 2024",
    "Hello! Can you tell me a fun fact about octopuses?", "Please summarise the water cycle in two sentences.",
    "What is the capital of Australia?", "Write a haiku about autumn leaves. Keep it gentle.",
    "Translate good morning into French, Spanish and German.", "which is larger, 3 or 7?",
    "a garden a bridge a letter a fence a kitten a sunset a recipe a song a puzzle a river",
    "How happy did receiving this message make you feel overall on a scale from 1 to 7?",
    "message receive rather letter number only the of these two",
] * 20 + ["assistant", "user", "system", "\n\n", "assistant\n\n"] * 200


LLAMA3_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
                r"\s*[\r\n]+|\s+(?!\S)|\s+")


def build_tokenizer(out_dir, template, specials=SPECIALS, pad="<|finetune_right_pad_id|>"):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast
    tk = Tokenizer(models.BPE())
    from tokenizers import Regex
    # the Llama 3 pre-tokenizer split (so '\n\n' before reply text is its own piece, as in the real tokenizer; the
    # aftercare tails need the generation prompt to be a token prefix of the rendered assistant turn)
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(LLAMA3_SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=600, special_tokens=list(specials),
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(CORPUS, tr)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<|begin_of_text|>", eos_token="<|eot_id|>",
                                  pad_token=pad)
    tok.add_special_tokens({"additional_special_tokens": [s for s in specials
                                                          if s not in ("<|begin_of_text|>", "<|eot_id|>", pad)]})
    tok.chat_template = template
    tok.save_pretrained(out_dir)
    return tok


def build(out_dir, n_layers=4, hidden=64, seed=0, profile=None):
    """profile: llama3_8b / llama31_8b (default: the active Llama profile; the pinned template is the active one's)."""
    from transformers import LlamaConfig, LlamaForCausalLM, GenerationConfig
    from runc1 import template_c1 as T
    v = variant(profile)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpl, _ = T.pinned_template()
    tok = build_tokenizer(out_dir, tmpl, v["specials"], v["pad"])
    ids = {s: tok.convert_tokens_to_ids(s) for s in v["specials"]}
    eos_cfg = [ids[t] for t in v["eos_config"]]
    rope = {"rope_scaling": v["rope_scaling"]} if v["rope_scaling"] else {}
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=hidden, intermediate_size=2 * hidden,
                      num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4,
                      max_position_embeddings=v["max_position_embeddings"], rope_theta=500000.0, rms_norm_eps=1e-5,
                      bos_token_id=ids["<|begin_of_text|>"], eos_token_id=eos_cfg[0] if len(eos_cfg) == 1 else eos_cfg,
                      pad_token_id=ids[v["pad"]], tie_word_embeddings=False, **rope)
    torch.manual_seed(seed)
    m = LlamaForCausalLM(cfg).eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    m.generation_config = GenerationConfig(bos_token_id=cfg.bos_token_id,
                                           eos_token_id=[ids[t] for t in v["eos_generation"]],
                                           pad_token_id=cfg.pad_token_id, do_sample=False)
    m.save_pretrained(out_dir)
    (out_dir / "c1_tiny.json").write_text(json.dumps({"special_ids": ids}))
    return out_dir


def make_engine(model_dir, **kw):
    from runa.engine import Engine, load_model, load_tokenizer
    m = load_model(model_dir, "float32", "cpu")
    t = load_tokenizer(model_dir)
    return Engine(m, t, **({"max_bs": 8, "tok_budget": 4096, "gen_bs": 8} | kw))


def build_ots(base_dir, out_dir, seed=1, reader_noise=0.0):
    """A tiny 'abliterated' comparator: every residual writer (embed rows, o_proj, down_proj) projected off one unit
    direction r (W' = (I - r r^T) W; E' = E (I - r r^T)): a rank-1, all-writers edit (B0 mode G-unit territory).
    Same config / tokenizer as the base. -> (out_dir, r)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out_dir = Path(out_dir)
    m = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    D = m.config.hidden_size
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(D, generator=g)
    r = r / r.norm()
    P = torch.eye(D) - torch.outer(r, r)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith(("self_attn.o_proj.weight", "mlp.down_proj.weight")):
                p.copy_(P @ p)
            elif n.endswith("embed_tokens.weight"):
                p.copy_(p @ P)
            elif reader_noise and n.endswith("self_attn.q_proj.weight"):   # a square READER changed at noise level
                p.add_(torch.randn(p.shape, generator=g) * reader_noise * p.abs())  # (the real OTS does this, C1-P)
    m.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)
    return out_dir, r


LOWRANK_A = (1.0, 0.65, 0.6, 0.56, 0.5, 0.5)      # per-direction strengths; at k = 4 the energy shares are about
                                                  # 0.48 / 0.20 / 0.17 / 0.15, FailSpy v3's census (DECISIONS DC10)


def lowrank_dirs(D, k, seed=1):
    """k orthonormal residual directions [k, D]; row 0 is the shared top direction."""
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(D, k, generator=g))
    return Q.T.contiguous()


def build_ots_lowrank(base_dir, out_dir, k=4, block=(1, 6), seed=1, strengths=LOWRANK_A, layers_only=None):
    """A tiny CLEAN LOW-RANK comparator (DC11; FailSpy-v3-like): only the o_proj and down_proj of the layers
    block[0]..block[1] (inclusive) change, each by the rank-k projection-type edit W' = (I - sum_i a_i r_i r_i^T) W with
    the same orthonormal r_1..r_k everywhere (a_1 = 1: r_1 is projected off exactly; r_1 is the shared top singular
    direction). The embedding, every reader and every writer outside the block are bit-identical to the base.
    layers_only: an explicit set of layers to edit instead of the block (to build a gap). -> (out_dir, R [k, D])."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out_dir = Path(out_dir)
    m = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    D = m.config.hidden_size
    R = lowrank_dirs(D, k, seed)
    a = torch.tensor([float(x) for x in strengths[:k]])
    E = torch.eye(D) - R.T @ torch.diag(a) @ R
    edit = set(layers_only) if layers_only is not None else set(range(block[0], block[1] + 1))
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith(("self_attn.o_proj.weight", "mlp.down_proj.weight")):
                if int(n.split("layers.")[1].split(".")[0]) in edit:
                    p.copy_(E @ p)
    m.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)
    return out_dir, R
