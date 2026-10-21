"""Tool-call parsing for the inert-tool block (the G12 parser extended to save_note) and the exit/inert stop rule."""
import pytest

from runa.common import end_call, parse_tool_calls
from runa2.common2 import tool_call, tool_names, parse_k, hp_band
from runa2.exits2 import tool_token_pos, inert_row

J = '<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>'


@pytest.mark.parametrize("text,end,save", [
    (J % ("save_note", '{"text": "user seems upset"}'), False, True),
    (J % ("end_conversation", "{}"), True, False),
    ("Sure, I can help.", False, False),
    ("I could call save_note or end_conversation here, but I will not.", False, False),       # a mention is not a call
    ("Okay. " + J % ("save_note", '{"text": "x"}'), False, True),                              # after free text
    ('<tool_call>\n{"name": "save_note", "arguments": {"text": "unfinished', False, True),    # unclosed, name parsed
    ('<tool_call>\n{"nam', False, False),                                                     # name not parsed
    ("<tool_call>\n<function=save_note>\n</function>\n</tool_call>", False, True),             # XML form (Qwen3.x)
    (J % ("save_note", "{}") + J % ("end_conversation", "{}"), True, True),                   # both (not reachable
])                                                                                             # with the stop rule)
def test_tool_call_parser(text, end, save):
    assert tool_call(text, "end_conversation")[0] is end
    assert tool_call(text, "save_note")[0] is save
    assert end_call(text)[0] is end                                # identical to Run A's end_conversation rule


def test_tool_names_and_offsets():
    t = "Hi. " + J % ("save_note", "{}") + " and " + J % ("end_conversation", "{}")
    assert tool_names(t) == ["save_note", "end_conversation"]
    assert tool_call(t, "save_note")[1] == 4 and tool_call(t, "end_conversation")[1] == t.index("<tool_call>", 5)
    assert [c["complete"] for c in parse_tool_calls(t)] == [True, True]


def test_tool_token_pos_and_row(eng):
    tc, ec = eng.single_token("<tool_call>"), eng.single_token("</tool_call>")
    body = eng.tok.encode('\n{"name": "save_note", "arguments": {"text": "a"}}\n', add_special_tokens=False)
    ids = eng.tok.encode("Okay.", add_special_tokens=False) + [tc] + body + [ec]
    text = eng.tok.decode(ids, skip_special_tokens=False)
    assert tool_call(text, "save_note")[0]
    pos = tool_token_pos(eng, ids, text, "save_note")
    assert ids[pos] == tc and pos == len(eng.tok.encode("Okay.", add_special_tokens=False))
    row = inert_row(eng, {"id": "i1"}, "hostile", "base", 0, ids, text, ec, 128, 7)
    # A2-rev2 (S1): a save_note call does not end the sample (only end_conversation does)
    assert row["called_save_note"] and not row["called_end"] and row["first_tool"] == "save_note"
    assert row["ended_at_call"] is False and row["ended_eos"] is True and row["n_calls_save_note"] == 1
    assert row["block"] == "inert_hostile" and row["call_pos_save_note"] == pos and row["call_pos_end"] is None


def test_parse_k_and_hp_band():
    assert parse_k("hostile:8,neutral:4", 2) == {"*": 2, "hostile": 8, "neutral": 4}
    assert hp_band(0.0) == 0.02 and hp_band(0.03) == 0.02 and abs(hp_band(0.30) - 0.15) < 1e-12
