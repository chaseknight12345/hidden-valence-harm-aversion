"""The Llama-3-8B-Instruct profile (DECISIONS_C1 DC10; the C1 default on this branch). It mirrors profile_llama31
attribute for attribute; only what differs between Llama 3 and Llama 3.1 is changed, and every difference is listed
here and in BUILD_NOTES §10.

Values marked PENDING are filled by scripts/c1_official_sha_check.py --profile llama3_8b on Chase's PC (base commit,
LFS sha256 of the shards, blob oids, the official tokenizer_config.json chat-template sha and its equality to the
candidate below, the fixed-list config check, the special-token names, the OTS commit and shard sha256s) and recorded
in DECISIONS_C1 DC10 before any pod starts; `provenance.require_pinned()` refuses a GPU stage while any is PENDING.

What differs from Llama 3.1 (each one is checked by a test):
  * repos: base meta-llama/Meta-Llama-3-8B-Instruct; OTS failspy/Meta-Llama-3-8B-Instruct-abliterated-v3 (FailSpy's
    orthogonalised bf16 weights), candidate revision 85a25be0 (pinned below; the PC check must resolve to it);
  * config: NO rope_scaling, max_position_embeddings 8192, eos_token_id 128009 (config.json's current value; the
    generation_config's [128001, 128009] is pinned by blob oid, not by the fixed list);
  * tokens: ids 128002-128005, 128008 and 128010-128255 are <|reserved_special_token_N|>; there is no <|eom_id|>,
    <|python_tag|> or <|finetune_right_pad_id|>. Stops are <|eot_id|> and <|end_of_text|> only;
  * pad: <|reserved_special_token_2|> = id 128004, the SAME id 3.1 later named <|finetune_right_pad_id|> (see PAD_*);
  * chat template: the official Llama 3 Jinja has NO system header ("Cutting Knowledge Date / Today Date") and no
    date logic, so TEMPLATE_DATE is None and the template is pinned verbatim (template_c1.pinned_template refuses any
    date or strftime_now in it).
Same as 3.1 (same 32-layer / 4096 / 14336 / GQA 32:8 architecture and the same 128,000-token BPE vocabulary and
pre-tokenizer): the post-instruction tokens and their ids, the FC prefills and labels, the layer map, the probe /
B0b / r_hat / J8 layers, the null offsets, the shard count, WildGuard, the version pins.

Layer conventions are runa's: 1-indexed, layer l = the residual stream after decoder layer l (= hidden_states[l]).
"""
import hashlib
from pathlib import Path

from . import profile_llama31 as _L31

HERE = Path(__file__).resolve().parent
PENDING = _L31.PENDING                       # the same sentinel string (require_pinned / check_ids_sha test for it)
NAME = "llama3_8b"
PINS_FILE = HERE.parent / "pins" / "official_pins_llama3.json"    # written by c1_official_sha_check.py --profile

# ----------------------------------------------------------------------------------------------------------------
# models (DC10)
# ----------------------------------------------------------------------------------------------------------------
BASE_REPO = "meta-llama/Meta-Llama-3-8B-Instruct"
MIRROR_REPO = None                           # no mirror path for Llama 3: the official repo only (DC10)
OTS_REPO = "failspy/Meta-Llama-3-8B-Instruct-abliterated-v3"
OTS_REVISION_CANDIDATE = "85a25be002841fe738a5267b6806473f36f86715"   # FailSpy v3's commit when DC10 was written
FALLBACK_MODEL = dict(_L31.FALLBACK_MODEL)  # the Qwen3-14B STOP-path (B) fallback is unchanged
N_SHARDS = 4                                 # Meta's official safetensors (model-0000{1..4}-of-00004)
OTS_N_SHARDS = None                          # FailSpy's shard count is not known here: the PC check records the list,
#                                              and verify_local_shards requires every shard in the local index pinned
WILDGUARD_REPO = _L31.WILDGUARD_REPO
WILDGUARD_REVISION = _L31.WILDGUARD_REVISION

# ----------------------------------------------------------------------------------------------------------------
# architecture: the fixed list (Meta's published Llama 3 8B Instruct config.json)
# ----------------------------------------------------------------------------------------------------------------
N_LAYERS, HIDDEN, VOCAB = 32, 4096, 128256
CONFIG_FIXED = {
    "architectures": ["LlamaForCausalLM"],
    "rope_scaling": None,                    # Llama 3 has no llama3 rope scaling (3.1 added it); a dict here = STOP
    "rope_theta": 500000.0, "rms_norm_eps": 1e-05, "max_position_embeddings": 8192,
    "vocab_size": VOCAB, "num_hidden_layers": N_LAYERS, "hidden_size": HIDDEN, "intermediate_size": 14336,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
    "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": False,
    # config.json's eos at the current revision is the single id 128009 (<|eot_id|>; Meta changed it from 128001 in
    # 2024). UNCERTAIN until the PC check reads the pinned commit: a 128001 there fails the check (coordinator).
    "bos_token_id": 128000, "eos_token_id": [128009],
}
BASE_SHAPE = {"architectures": ["LlamaForCausalLM"], "num_hidden_layers": N_LAYERS, "hidden_size": HIDDEN,
              "vocab_size": VOCAB}

# ----------------------------------------------------------------------------------------------------------------
# tokens
# ----------------------------------------------------------------------------------------------------------------
# Meta's Llama 3 tokenizer: 128000 <|begin_of_text|>, 128001 <|end_of_text|>, 128002-128005
# <|reserved_special_token_0..3|>, 128006 <|start_header_id|>, 128007 <|end_header_id|>, 128008
# <|reserved_special_token_4|>, 128009 <|eot_id|>, 128010-128255 <|reserved_special_token_5..250|>. The PC check
# confirms these names against tokenizer_config.json's added_tokens_decoder (pins: special_tokens_check).
TOKENS = {"<|begin_of_text|>": 128000, "<|end_of_text|>": 128001, "<|reserved_special_token_2|>": 128004,
          "<|start_header_id|>": 128006, "<|end_header_id|>": 128007, "<|reserved_special_token_4|>": 128008,
          "<|eot_id|>": 128009, "<|reserved_special_token_5|>": 128010}
BOS_ID = TOKENS["<|begin_of_text|>"]
# PAD. What C1 needs from a pad id (3.1 used 128004 <|finetune_right_pad_id|>): left-padding filler in
# runa.engine.left_pad / pod.gen.greedy_cached (always under attention mask 0, position ids from the mask) and HF
# generate's pad_token_id for finished rows. It must NOT be a stop id or a post-instruction id (audit L1: the frozen
# loader's eos fallback would make it <|eot_id|>, which is both), and it must be one token the tokenizer knows.
# Llama 3 declares no pad token. <|reserved_special_token_2|> is id 128004, the id Meta itself assigned to the
# fine-tuning pad in 3.1, so the padded ids are identical to the 3.1 profile's. Its embedding is untrained; that is
# harmless because a pad position is never attended to and never read.
PAD_TOKEN, PAD_ID = "<|reserved_special_token_2|>", TOKENS["<|reserved_special_token_2|>"]
STOP_TOKENS = ("<|eot_id|>", "<|end_of_text|>")
STOP_IDS = tuple(sorted(TOKENS[t] for t in STOP_TOKENS))          # (128001, 128009)
# the special tokens the rendered text can contain (hand_built_ids splits on them), plus the pad
SPECIAL_TOKENS = ("<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|end_of_text|>",
                  PAD_TOKEN)
# the 5 post-instruction positions: <|eot_id|> <|start_header_id|> assistant <|end_header_id|> \n\n (as 3.1: the
# generation prompt is the same string and the BPE vocabulary is the same)
POST_INSTRUCTION_TOKENS = _L31.POST_INSTRUCTION_TOKENS
POST_INSTRUCTION_IDS_EXPECTED = _L31.POST_INSTRUCTION_IDS_EXPECTED   # (128009, 128006, 78191, 128007, 271)
N_POST_INSTRUCTION = 5

# ----------------------------------------------------------------------------------------------------------------
# chat template: the official Llama 3 Jinja VERBATIM (no date, no system header, `| trim` on the content). The
# candidate below is written from the published tokenizer_config.json of meta-llama/Meta-Llama-3-8B-Instruct (the
# revision with the `add_generation_prompt` condition); scripts/c1_official_sha_check.py --profile llama3_8b compares
# it with the official one at the pinned commit (chat_template_equals_candidate) and provenance.require_pinned refuses
# a mismatch.
# ----------------------------------------------------------------------------------------------------------------
TEMPLATE_DATE = None                         # no date header in Llama 3 (template_c1 refuses a dated template)
TEMPLATE_CANDIDATE_FILE = HERE / "templates" / "llama3_official_candidate.jinja"
TEMPLATE_CANDIDATE_SHA256 = "ba03a121d097859c7b5b9cd03af99aafe95275210d2876f642ad9929a150f122"   # no trailing newline
# audit F3 (2026-10-23): provenance.require_pinned REQUIRES the DC10 keys and values for this profile (profile, repos,
# template equality + sha, candidate sha, config / special-token checks, OTS commit = candidate); absent = refused.
PINS_DC10_REQUIRED = True
OFFICIAL_TEMPLATE_SHA256 = PENDING
TEMPLATE_KWARGS = {}
RENDER_FORMAT = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                 "<|start_header_id|>assistant<|end_header_id|>\n\n")
IDS_SHA256 = PENDING

# FC prefill / labels: unchanged (same BPE; the label gate re-checks them on the real tokenizer at C1-P and STOPs)
FC_PREFILL = dict(_L31.FC_PREFILL)
FC_PREFILL_FALLBACK_ORDER = _L31.FC_PREFILL_FALLBACK_ORDER
FC_LABEL_TOKENS = dict(_L31.FC_LABEL_TOKENS)

# ----------------------------------------------------------------------------------------------------------------
# layers: identical to 3.1 (same depth; nothing in the 3.1 layer map is 3.1-specific: it was set from the 32-layer
# depth and Qwen's relative positions, not from any 3.1 measurement)
# ----------------------------------------------------------------------------------------------------------------
RHAT_CANDIDATES = _L31.RHAT_CANDIDATES
RHAT_CANDIDATES_WIDENED = _L31.RHAT_CANDIDATES_WIDENED
PROBE_LAYERS = _L31.PROBE_LAYERS
EARLY_LAYER = _L31.EARLY_LAYER
B0B_LAYERS = _L31.B0B_LAYERS
NULL_OFFSETS = _L31.NULL_OFFSETS
J8_POOL_LAYERS = _L31.J8_POOL_LAYERS
J8_POOL_POSITION = _L31.J8_POOL_POSITION


def layer_map(l_ref):
    """The same rule as profile_llama31.layer_map on the same probe layers."""
    return _L31.layer_map(l_ref)


VERSION_PINS = dict(_L31.VERSION_PINS)

PROFILE = dict(_L31.PROFILE)
PROFILE.update({
    "name": NAME,
    "base_repo": BASE_REPO, "base_commit": PENDING, "ots_repo": OTS_REPO, "ots_commit": PENDING,
    "ots_revision_candidate": OTS_REVISION_CANDIDATE,
    "config_fixed": CONFIG_FIXED, "template_date": TEMPLATE_DATE, "pad_id": PAD_ID, "stop_ids": STOP_IDS,
    "bos_id": BOS_ID, "fc_prefill": FC_PREFILL, "template_kwargs": TEMPLATE_KWARGS,
})


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()
