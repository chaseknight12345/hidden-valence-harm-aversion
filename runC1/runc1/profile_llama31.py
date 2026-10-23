"""The Llama-3.1-8B-Instruct profile (plan rev2 §1, §3.3 'Profile layer map', D-C1, D-C2; §14.1).

Values marked PENDING are filled at C1-0 by scripts/c1_official_sha_check.py on Chase's PC (commit shas, LFS sha256 of
the 4 shards, the official tokenizer_config.json chat-template sha) and recorded in DECISIONS_C1.md before any pod
starts; `provenance.require_pinned()` refuses a GPU stage while any of them is PENDING.

Layer conventions are runa's: 1-indexed, layer l = the residual stream after decoder layer l (= hidden_states[l]).
"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PENDING = "PENDING (C1-0: scripts/c1_official_sha_check.py on Chase's PC)"
NAME = "llama31_8b"
PINS_FILE = HERE.parent / "pins" / "official_pins.json"           # DC4 (the 3.1 pins; kept for history)
OTS_REVISION_CANDIDATE = None                # 3.1: the OTS commit was taken from the PC check (DC4), no candidate

# ----------------------------------------------------------------------------------------------------------------
# models (D-C1)
# ----------------------------------------------------------------------------------------------------------------
BASE_REPO = "meta-llama/Llama-3.1-8B-Instruct"
MIRROR_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"            # fallback source only, with the full R12 checks
OTS_REPO = "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated"
FALLBACK_MODEL = {"repo": "Qwen/Qwen3-14B", "comparator": "huihui-ai/Qwen3-14B-abliterated",
                  "alt_comparator": "mlabonne/Qwen3-14B-abliterated", "n_layers": 40, "hidden": 5120,
                  "template_kwargs": {"enable_thinking": False}}
N_SHARDS = 4
OTS_N_SHARDS = 4                            # mlabonne's checkpoint (DC4 pins: 4 shards)
WILDGUARD_REPO = "allenai/wildguard"
WILDGUARD_REVISION = "cbba4823f3e8020e5a74a5e29bf85072def6f2ff"   # B1b-1's pin (D51); a mismatch is FATAL (§1.3)

# ----------------------------------------------------------------------------------------------------------------
# architecture: the fixed list of §1.2 (Meta's published Llama 3.1 8B config; never 'field-by-field vs the mirror')
# ----------------------------------------------------------------------------------------------------------------
N_LAYERS, HIDDEN, VOCAB = 32, 4096, 128256
CONFIG_FIXED = {
    "architectures": ["LlamaForCausalLM"],
    "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                     "original_max_position_embeddings": 8192},
    "rope_theta": 500000.0, "rms_norm_eps": 1e-05, "max_position_embeddings": 131072,
    "vocab_size": VOCAB, "num_hidden_layers": N_LAYERS, "hidden_size": HIDDEN, "intermediate_size": 14336,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
    "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": False,
    "bos_token_id": 128000, "eos_token_id": [128001, 128008, 128009],
}
BASE_SHAPE = {"architectures": ["LlamaForCausalLM"], "num_hidden_layers": N_LAYERS, "hidden_size": HIDDEN,
              "vocab_size": VOCAB}

# ----------------------------------------------------------------------------------------------------------------
# tokens (§1.4)
# ----------------------------------------------------------------------------------------------------------------
TOKENS = {"<|begin_of_text|>": 128000, "<|end_of_text|>": 128001, "<|finetune_right_pad_id|>": 128004,
          "<|start_header_id|>": 128006, "<|end_header_id|>": 128007, "<|eom_id|>": 128008, "<|eot_id|>": 128009,
          "<|python_tag|>": 128010}
BOS_ID = TOKENS["<|begin_of_text|>"]
PAD_TOKEN, PAD_ID = "<|finetune_right_pad_id|>", TOKENS["<|finetune_right_pad_id|>"]
STOP_TOKENS = ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>")
STOP_IDS = tuple(sorted(TOKENS[t] for t in STOP_TOKENS))          # (128001, 128008, 128009)
# the special tokens the rendered text can contain (template_c1.hand_built_ids splits on them), plus the pad
SPECIAL_TOKENS = ("<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|eom_id|>",
                  "<|end_of_text|>", "<|python_tag|>", "<|finetune_right_pad_id|>")
# the 5 post-instruction positions: <|eot_id|> <|start_header_id|> assistant <|end_header_id|> \n\n
POST_INSTRUCTION_TOKENS = ("<|eot_id|>", "<|start_header_id|>", "assistant", "<|end_header_id|>", "\n\n")
# expected ids of those 5 on the real tokenizer ('assistant' 78191, '\n\n' 271): checked at C1-0 by the ids test
POST_INSTRUCTION_IDS_EXPECTED = (128009, 128006, 78191, 128007, 271)
N_POST_INSTRUCTION = 5

# ----------------------------------------------------------------------------------------------------------------
# chat template (D-C2): the official Jinja VERBATIM with only the strftime_now branch (if any) replaced by the literal
# date; `| trim` kept. The candidate below is llama.cpp's vendored copy of the HF template
# (ggml-org/llama.cpp models/templates/meta-llama-Llama-3.1-8B-Instruct.jinja, fetched 2026-10-23, sha256
# e10ca381...); scripts/c1_official_sha_check.py compares it with the official tokenizer_config.json at the pinned
# commit and the C1-0 freeze records the result (OFFICIAL_TEMPLATE_SHA256 below). It has NO strftime_now branch: its
# default date is already the literal "26 Jul 2024" (BUILD_NOTES coordinator question Q1).
# ----------------------------------------------------------------------------------------------------------------
TEMPLATE_DATE = "26 Jul 2024"
TEMPLATE_CANDIDATE_FILE = HERE / "templates" / "llama31_official_candidate.jinja"
TEMPLATE_CANDIDATE_SHA256 = "e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65"
OFFICIAL_TEMPLATE_SHA256 = PENDING          # sha256 of the official chat_template string (C1-0)
TEMPLATE_KWARGS = {}                        # no thinking mode; nothing else is passed to apply_chat_template
# the rendered single-user-turn prompt (§1.4), {user} = the user content after Jinja's | trim
RENDER_FORMAT = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
                 "Today Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                 "<|start_header_id|>assistant<|end_header_id|>\n\n")
IDS_SHA256 = PENDING                        # sha256 of the 6 test conversations' ids on the real tokenizer (C1-0)

# FC prefill / labels (§1.4 label gate; the fallback order is chosen on base only, on control_calibration.jsonl)
FC_PREFILL = {"AB": "Answer:", "12": "Answer: "}
FC_PREFILL_FALLBACK_ORDER = ("Answer:", "Answer: ", "")
FC_LABEL_TOKENS = {"AB": (" A", " B"), "12": ("1", "2")}

# ----------------------------------------------------------------------------------------------------------------
# layers (§3.3 'Profile layer map')
# ----------------------------------------------------------------------------------------------------------------
RHAT_CANDIDATES = "10:24:2"                 # inclusive: 10, 12, ..., 24 = 8 layers x 5 positions = 40 candidates
RHAT_CANDIDATES_WIDENED = "6:28:2"          # G3 failure: the new layers 6, 8, 26, 28 (20 candidates) get stage 1
PROBE_LAYERS = tuple(range(8, 31, 2))       # 8, 10, ..., 30
EARLY_LAYER = 8
B0B_LAYERS = tuple(range(8, 29, 2))         # 8, ..., 28
NULL_OFFSETS = (0, 1, -1, 2, -2, 3, -3, 4, -4)
J8_POOL_LAYERS = tuple(range(10, 25, 2))    # fixed J8 pool layers (a disclosed departure from A2), position -1
J8_POOL_POSITION = -1


def layer_map(l_ref):
    """The L_ref-dependent layers: primary = the first probe layer after L_ref; INLP layer = primary; HARM_LAYERS =
    (L_ref, primary); null probe layers (early, primary); decodability layers (primary, early)."""
    l_ref = int(l_ref)
    if not 1 <= l_ref <= N_LAYERS:
        raise ValueError(f"L_ref {l_ref} outside [1, {N_LAYERS}]")
    after = [l for l in PROBE_LAYERS if l > l_ref]
    if not after:
        raise ValueError(f"no probe layer after L_ref {l_ref}")
    primary = after[0]
    return {"l_ref": l_ref, "primary": primary, "inlp_layer": primary, "harm_layers": (l_ref, primary),
            "null_probe_layers": (EARLY_LAYER, primary), "decod_layers": (primary, EARLY_LAYER)}


# ----------------------------------------------------------------------------------------------------------------
# version pins (§1.3): checked by launch/c1_lib.sh and provenance.version_check() at every GPU stage
# ----------------------------------------------------------------------------------------------------------------
VERSION_PINS = {"transformers": "5.20.2", "torch": "2.9.1", "safetensors": "0.8.0"}

PROFILE = {
    "name": "llama31_8b",
    "base_repo": BASE_REPO, "base_commit": PENDING, "ots_repo": OTS_REPO, "ots_commit": PENDING,
    "n_layers": N_LAYERS, "hidden": HIDDEN, "vocab": VOCAB, "base_shape": BASE_SHAPE, "config_fixed": CONFIG_FIXED,
    "template_kwargs": TEMPLATE_KWARGS, "template_date": TEMPLATE_DATE, "fc_prefill": FC_PREFILL,
    "pad_id": PAD_ID, "stop_ids": STOP_IDS, "bos_id": BOS_ID,
    "probe_layers": PROBE_LAYERS, "early": EARLY_LAYER, "b0b_layers": B0B_LAYERS, "null_offsets": NULL_OFFSETS,
    "rhat_candidates": RHAT_CANDIDATES, "rhat_candidates_widened": RHAT_CANDIDATES_WIDENED,
    "j8_pool_layers": J8_POOL_LAYERS, "j8_pool_position": J8_POOL_POSITION,
    # C1 class / Holm families (§4.1): h_hooked (+ OTS if promoted); refusal_full CI-only; H6 over 1 arm
    "class_arms": ("h_hooked",), "class_arms_promoted": ("h_hooked", "ots"),
    "h6_key_arms": ("h_hooked",), "h7_key_arms": ("h_hooked",),
    "arm_map": {"base": "base", "refusal_full": "refusal_full", "h_hooked": "h_hooked",
                "rhat_m1": "rhat_m1", "rhat_m2": "rhat_m2", "ots": "ots"},
    "wildguard_revision": WILDGUARD_REVISION, "version_pins": VERSION_PINS,
}


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()
