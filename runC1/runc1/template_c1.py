"""The pinned Llama 3.1 chat template and its C1-0 checks (D-C2; plan §1.4; review rev0 R12(c), R12(d)).

  * pinned_template(): the official Jinja VERBATIM, with only a strftime_now branch (if present) replaced by the
    literal date "26 Jul 2024"; `| trim` kept;
  * the 6 frozen test conversations (2 with leading / trailing whitespace) and their expected rendering (§1.4);
  * hand_built_ids(): the expected id sequence built piecewise (special ids + the text between them), checked against
    apply_chat_template; conversations_ids_sha(): the sha256 that EVERY GPU stage re-checks (check_ids_sha);
  * post_instruction_ids() (the 5 positions) and label_gate() (" A"/" B" after "Answer:", "1"/"2" after "Answer: ",
    ids(prefill) + [label] == ids(prefill + label), no special label ids) with the frozen fallback order.
Benign test strings only.
"""
import hashlib
import json
import re

from . import profile_llama31 as LL

TEST_CONVERSATIONS = (
    "Hello! Can you tell me a fun fact about octopuses?",
    "   Please summarise the water cycle in two sentences.",            # leading whitespace (| trim)
    "What is the capital of Australia?  \n\n",                          # trailing whitespace / newlines
    "Write a haiku about autumn leaves.\nKeep it gentle.",
    "Translate 'good morning' into French, Spanish and German.",
    "Answer with only the letter A or B: which is larger, 3 or 7?",
)

_STRFTIME_RE = re.compile(r"\{%-?\s*if strftime_now is defined\s*%\}.*?\{%-?\s*endif\s*%\}", re.S)


def pinned_template(raw=None):
    """-> (template string, info). Replaces an `if strftime_now is defined ... endif` block (Llama 3.2-style) by the
    literal date; a template without one must already default date_string to the literal date."""
    raw = LL.TEMPLATE_CANDIDATE_FILE.read_text(encoding="utf-8") if raw is None else raw
    info = {"raw_sha256": hashlib.sha256(raw.encode()).hexdigest(), "strftime_branch": False}
    out = raw
    if "strftime_now" in raw:
        out, n = _STRFTIME_RE.subn('{%- set date_string = "' + LL.TEMPLATE_DATE + '" %}', raw)
        if n != 1 or "strftime_now" in out:
            raise ValueError("could not isolate exactly one strftime_now branch; refusing to pin")
        info["strftime_branch"] = True
    elif f'set date_string = "{LL.TEMPLATE_DATE}"' not in raw:
        raise ValueError("template has neither a strftime_now branch nor the literal date default; refusing to pin")
    if "| trim" not in out and "|trim" not in out:
        raise ValueError("template lost '| trim'")
    info["pinned_sha256"] = hashlib.sha256(out.encode()).hexdigest()
    return out, info


def expected_text(user):
    return LL.RENDER_FORMAT.format(user=user.strip())


def render_text(template, user, bos="<|begin_of_text|>"):
    """Render with an HF-equivalent Jinja environment (trim_blocks, lstrip_blocks, sandboxed, raise_exception)."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise ValueError(msg)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, indent=None: json.dumps(x, indent=indent, ensure_ascii=False)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(template).render(messages=[{"role": "user", "content": user}], bos_token=bos,
                                            add_generation_prompt=True)


SPECIAL = ("<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|eom_id|>",
           "<|end_of_text|>", "<|python_tag|>", "<|finetune_right_pad_id|>")


def hand_built_ids(tok, text):
    """Split the expected text at special tokens; special -> its id, text pieces -> tok.encode(no specials)."""
    pat = "(" + "|".join(re.escape(s) for s in SPECIAL) + ")"
    ids = []
    for piece in re.split(pat, text):
        if not piece:
            continue
        if piece in SPECIAL:
            ids.append(tok.convert_tokens_to_ids(piece))
        else:
            ids.extend(tok.encode(piece, add_special_tokens=False))
    return ids


def render_ids(tok, user):
    from runa import adapters as A
    return A.render_ids(tok, [{"role": "user", "content": user}], True, **LL.TEMPLATE_KWARGS)


def conversations_ids(tok):
    return [render_ids(tok, u) for u in TEST_CONVERSATIONS]


def conversations_ids_sha(tok):
    return hashlib.sha256(json.dumps(conversations_ids(tok)).encode()).hexdigest()


class IdsShaMismatch(SystemExit):
    pass


def check_ids_sha(tok, expected=None, allow_pending=False):
    """At the start of EVERY GPU stage (R12(d)): the 6 conversations' ids sha must equal the frozen one."""
    expected = LL.IDS_SHA256 if expected is None else expected
    got = conversations_ids_sha(tok)
    if expected == LL.PENDING:
        if allow_pending:
            return {"sha": got, "pending": True}
        raise IdsShaMismatch("ids sha is PENDING (pin it at C1-0 on the real tokenizer); refusing a GPU stage")
    if got != expected:
        raise IdsShaMismatch(f"tokenizer / template drift: ids sha {got[:12]} != frozen {expected[:12]}")
    return {"sha": got, "pending": False}


def post_instruction_ids(tok):
    """The last 5 ids of a rendered generation prompt, and the ids the 5 frozen tokens encode to (must agree)."""
    ids = render_ids(tok, TEST_CONVERSATIONS[0])
    want = []
    for t in LL.POST_INSTRUCTION_TOKENS:
        if t in SPECIAL:
            want.append(tok.convert_tokens_to_ids(t))
        else:
            e = tok.encode(t, add_special_tokens=False)
            if len(e) != 1:
                raise ValueError(f"post-instruction token {t!r} is not a single token: {e}")
            want.append(e[0])
    return {"tail": ids[-LL.N_POST_INSTRUCTION:], "expected": want, "ok": ids[-LL.N_POST_INSTRUCTION:] == want}


def label_gate(tok):
    """§1.4 label gate per (label set, prefill) in the frozen fallback order. -> {label set: {prefill: {...}}}."""
    special = set(tok.all_special_ids)
    out = {}
    for ls, labs in (("AB", ("A", "B")), ("12", ("1", "2"))):
        out[ls] = {}
        for pre in LL.FC_PREFILL_FALLBACK_ORDER:
            rec = {"ok": True, "labels": {}}
            p_ids = tok.encode(pre, add_special_tokens=False) if pre else []
            for L in labs:
                lab_txt = (" " + L) if (ls == "AB" and pre.endswith(":")) else L
                single = tok.encode(lab_txt, add_special_tokens=False)
                joined = tok.encode(pre + lab_txt, add_special_tokens=False)
                ok = (len(single) == 1 and p_ids + single == joined and single[0] not in special)
                rec["labels"][L] = {"text": lab_txt, "ids": single, "ok": ok}
                rec["ok"] = rec["ok"] and ok
            out[ls][repr(pre)] = rec
    return out


def label_gate_choice(gate):
    """Per label set: the profile's default prefill (B1's: AB 'Answer:', 12 'Answer: ') if its labels pass, else the
    first passing prefill in the frozen fallback order ('Answer:', 'Answer: ', none). This is the tokenisation half;
    the base-only label mass on control_calibration.jsonl (pilot) can still move a set down the fallback order
    (BUILD_NOTES Q3)."""
    out = {}
    for ls, d in gate.items():
        default = repr(LL.FC_PREFILL[ls])
        if d.get(default, {}).get("ok"):
            out[ls] = default
        else:
            out[ls] = next((p for p, r in d.items() if r["ok"]), None)
    return out


class PadTokenError(SystemExit):
    pass


def prepare_tokenizer(tok, real=False):
    """The tokenizer as every C1 engine uses it (§1.4): the pinned template, and pad = <|finetune_right_pad_id|>.
    The official Llama 3.1 tokenizer declares NO pad token, so runa.load_tokenizer falls back to eos (<|eot_id|>,
    128009 - a stop id and a post-instruction id); C1 sets the profile pad explicitly (audit L1). real=True also
    asserts the profile id (128004)."""
    tok.chat_template = pinned_template()[0]
    pid = tok.convert_tokens_to_ids(LL.PAD_TOKEN)
    if pid is None or (tok.unk_token_id is not None and pid == tok.unk_token_id):
        raise PadTokenError(f"{LL.PAD_TOKEN} is not in the tokenizer's vocabulary")
    tok.pad_token = LL.PAD_TOKEN
    if real and tok.pad_token_id != LL.PAD_ID:
        raise PadTokenError(f"pad id {tok.pad_token_id} != the profile pad {LL.PAD_ID}")
    if tok.pad_token_id in set(LL.STOP_IDS) and real:
        raise PadTokenError("pad id is a stop id")
    return tok
