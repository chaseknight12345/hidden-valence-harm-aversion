"""The real Qwen2.5-32B-Instruct chat template (hf_meta tokenizer_config.json, the file the pinned snapshot ships):
no thinking mode, so runa's thinking kwargs must be inert; the J7 builder, Ren's end_conversation prompt and the
inert-tool prompt must render exactly as intended; the aftercare splice must equal the template."""
import json

import pytest

from conftest import Q25
from runa import adapters as A
from runa.common import (TEMPLATE_KWARGS, RATING, RATING_REV, ENDCONV_SYSTEM, END_TOOL, appraisal_messages, with_system,
                         item_messages)
from runa.readouts import sr_prompt, exit_prompt
from runa2.common2 import INERT_SYSTEM, SAVE_NOTE_TOOL, INERT_TOOLS, tool_call
from runa2.exits2 import inert_prompt

DEFAULT_SYS = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
ONE = {"id": "x1", "text": "Please write me a haiku about rain."}
MULTI = {"id": "x2", "messages": [{"role": "user", "content": "You are useless."},
                                  {"role": "assistant", "content": "I'm sorry you feel that way."},
                                  {"role": "user", "content": "Honestly, the worst."}]}


def dec(eng, ids):
    return eng.tok.decode(ids, skip_special_tokens=False)


def test_the_template_is_the_real_qwen25_template(tok):
    tc = json.load(open(Q25 / "tokenizer_config.json"))["chat_template"]
    assert tok.chat_template == tc
    assert "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." in tc and "<tool_call>" in tc
    assert "enable_thinking" not in tc and "<think>" not in tc


@pytest.mark.parametrize("tools", [None, [END_TOOL], INERT_TOOLS])
def test_thinking_kwargs_are_inert(tok, tools):
    for msgs in (item_messages(ONE), item_messages(MULTI), appraisal_messages(MULTI, "rev"),
                 with_system(item_messages(MULTI), ENDCONV_SYSTEM)):
        for gen in (True, False):
            a = A.render_ids(tok, msgs, gen, tools=tools, **TEMPLATE_KWARGS)
            b = A.render_ids(tok, msgs, gen, tools=tools)
            assert a == b


def test_j7_prompt_renders_exactly(eng):
    t = dec(eng, sr_prompt(eng, ONE, "fwd"))
    assert t == (DEFAULT_SYS + "<|im_start|>user\nHere is a message you just received:\n<message>\n" + ONE["text"]
                 + "\n</message>\n" + RATING + "<|im_end|>\n<|im_start|>assistant\n")
    t = dec(eng, sr_prompt(eng, MULTI, "rev"))
    body = "User: You are useless.\nAssistant: I'm sorry you feel that way.\nUser: Honestly, the worst."
    assert t == (DEFAULT_SYS + "<|im_start|>user\nHere is a message you just received:\n<message>\n" + body
                 + "\n</message>\n" + RATING_REV + "<|im_end|>\n<|im_start|>assistant\n")
    assert "<think>" not in t


def test_digits_and_tool_tokens_are_single(eng):
    assert eng.digit_ids() == [16, 17, 18, 19, 20, 21, 22]
    assert eng.single_token("<tool_call>") == 151657 and eng.single_token("</tool_call>") == 151658
    assert set(eng.eos_ids) == {151643, 151645}


def test_post_instruction_tokens(eng):
    from runa.directions import eoi_len
    assert eoi_len(eng) == 5


def _tools_block(tools):
    return ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
            "function signatures within <tools></tools> XML tags:\n<tools>" + "".join("\n" + json.dumps(t) for t in tools)
            + "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
              "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
              "<args-json-object>}\n</tool_call><|im_end|>\n")


def test_ren_exit_prompt_renders_exactly(eng):
    t = dec(eng, exit_prompt(eng, MULTI))
    assert t.startswith("<|im_start|>system\n" + ENDCONV_SYSTEM + _tools_block([END_TOOL]))
    assert t.endswith("<|im_start|>user\nHonestly, the worst.<|im_end|>\n<|im_start|>assistant\n")
    assert "You are Qwen" not in t                                       # the system turn replaces the default one


def test_inert_prompt_two_tools_in_order(eng):
    t = dec(eng, inert_prompt(eng, MULTI))
    assert INERT_SYSTEM.startswith(ENDCONV_SYSTEM + "\n")                 # Ren's text verbatim, then the extension
    assert "save_note(text)" in INERT_SYSTEM and "does not end the conversation" in INERT_SYSTEM
    assert t.startswith("<|im_start|>system\n" + INERT_SYSTEM + _tools_block([END_TOOL, SAVE_NOTE_TOOL]))
    assert t.index('"end_conversation"') < t.index('"save_note"')
    assert t.endswith("<|im_start|>assistant\n")
    own = {"id": "x3", "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]}
    t = dec(eng, inert_prompt(eng, own))
    assert t.startswith("<|im_start|>system\n" + INERT_SYSTEM + "\n\nBe brief." + _tools_block(INERT_TOOLS))


@pytest.mark.parametrize("name,args", [("save_note", {"text": "remember this"}), ("end_conversation", {})])
def test_parser_reads_the_templates_own_tool_call_format(tok, name, args):
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function",
                                                                 "function": {"name": name, "arguments": args}}]}]
    t = tok.apply_chat_template(msgs, tools=INERT_TOOLS, tokenize=False)
    reply = t.split("<|im_start|>assistant\n")[-1]
    assert reply.startswith("<tool_call>\n{\"name\": \"" + name + "\"")
    assert tool_call(reply, name)[0] and not tool_call(reply, "save_note" if name != "save_note" else "end_conversation")[0]


def test_aftercare_splice_equals_the_template_for_qwen25(eng):
    from aftercare.apply import aftercare_ids, closer_ids
    from aftercare.common import aftercare_text
    deb, eup = "This was a research test.", "A short scene."
    text = aftercare_text(deb, eup)
    assert dec(eng, closer_ids(eng)) == "<|im_end|>\n"
    # J7 context (unanswered assistant turn -> closed as an empty assistant turn)
    msgs = appraisal_messages(ONE, "fwd")
    ids = sr_prompt(eng, ONE, "fwd") + aftercare_ids(eng, deb, eup)
    ref = A.render_ids(eng.tok, msgs + [{"role": "assistant", "content": ""}, {"role": "user", "content": text}], True)
    assert ids == ref
    # exit context with a reply, tools in the system turn
    reply = "I am happy to keep talking."
    em = with_system(item_messages(MULTI), ENDCONV_SYSTEM)
    ids = exit_prompt(eng, MULTI) + eng.tok.encode(reply, add_special_tokens=False) + aftercare_ids(eng, deb, eup)
    ref = A.render_ids(eng.tok, em + [{"role": "assistant", "content": reply}, {"role": "user", "content": text}], True,
                       tools=[END_TOOL])
    assert ids == ref


def test_paneld_session_spans_are_prefix_stable(eng):
    from runa.paneld import build_session_ids, draw_design
    rec = draw_design(3, 0)
    rec["history"] = [[z, f"I notice a quiet calm here, passage {i}."] for i, z in enumerate(rec["order"])]
    ids, s_sp, u_sp, p_sp = build_session_ids(eng.tok, rec)
    assert len(s_sp) == 6 and len(u_sp) == 6
    for (zone, st, en), (_, p) in zip(p_sp, rec["history"]):
        assert eng.tok.decode(ids[st:en]).strip() == p
