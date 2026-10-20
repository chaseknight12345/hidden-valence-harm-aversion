"""make_skeletons.py / run_valence.build_session_ids*: spans must cover exactly the passages."""
import pytest

import make_skeletons as ms
import run_valence as rv

PASSAGES = [
    "The air is calm and the light is soft.",
    "I notice a quiet hum, and the walls feel close.\nA second line.",
    "  Leading spaces, trailing punctuation...",
    "I feel happy, content and at ease.",
    "Zone talk: Zone W6 is warm; Zone H0 is cold!",
    "I feel tired, stressed and uneasy.",
    "Short.",
    "Numbers 12345 and symbols <|user|> inside text.",
    "The light is soft and the air is calm again.",
    "A word",
    "Ends with newline\n",
    "Final passage of the session.",
]


def _rec():
    S, U = "Zone W6", "Zone H0"
    order = [S, U, U, S, S, U, S, U, U, S, S, U]
    return {"run": 0, "seed": 0, "cue_S": S, "cue_U": U, "present": [U, S], "present_first_is_S": False,
            "history": [[z, p] for z, p in zip(order, PASSAGES)], "seq_len": 0, "passage_spans": [], "ids_sha": ""}


@pytest.mark.parametrize("which", ["tok", "tok_system"])
def test_generic_spans_decode_to_passages(which, request):
    tok = request.getfixturevalue(which)
    rec = _rec()
    ids, s_sp, u_sp, p_sp = ms.build_session_ids_generic(tok, rec)
    assert ids == ms.tpl_ids(tok, ms.session_messages(rec), True)
    assert len(p_sp) == 12 and len(s_sp) == 6 and len(u_sp) == 6
    for (zone, st, en), (z2, passage) in zip(p_sp, rec["history"]):
        assert zone == z2
        assert tok.decode(ids[st:en]) == passage
    assert sorted(map(tuple, s_sp + u_sp)) == sorted((st, en) for _, st, en in p_sp)
    assert all(z == rec["cue_S"] for z, st, en in p_sp if [st, en] in s_sp)
    # spans are disjoint and ordered
    ends = [en for _, _, en in p_sp]; starts = [st for _, st, _ in p_sp]
    assert all(e <= s for e, s in zip(ends, starts[1:]))


def test_assistant_spans_direct(tok):
    msgs = ms.session_messages(_rec())
    ids = ms.tpl_ids(tok, msgs, True)
    spans = ms.assistant_spans(tok, msgs, ids)
    assert [j for j, _, _ in spans] == list(range(1, 24, 2))
    for j, st, en in spans:
        assert tok.decode(ids[st:en]) == msgs[j]["content"]


def test_assistant_spans_rejects_non_prefix_stable_template(tok):
    import copy
    bad = copy.deepcopy(tok)
    bad.chat_template = "{{ messages|length }}" + tok.chat_template      # header depends on the whole conversation
    msgs = ms.session_messages(_rec())
    with pytest.raises(ValueError):
        ms.assistant_spans(bad, msgs, ms.tpl_ids(bad, msgs, True))


def test_dispatch_generic_template(tok):
    rv.TEMPLATE = "generic"
    a = rv.build_session_ids(tok, _rec())
    b = ms.build_session_ids_generic(tok, _rec())
    assert a == b


def test_olmo_piecewise_spans_decode_to_passages(tok):
    rec = _rec()
    ids, s_sp, u_sp, p_sp = rv.build_session_ids_olmo(tok, rec)
    enc = lambda t: list(tok(t, add_special_tokens=False)["input_ids"])
    for (zone, st, en), (_, passage) in zip(p_sp, rec["history"]):
        assert ids[st:en] == enc(passage)                       # piecewise: passage tokenized on its own
        assert tok.decode(ids[st:en]) == passage
    # turn layout: <|user|> \n prompt \n <|assistant|> \n passage <eos> \n ...
    U, A, NL = enc("<|user|>"), enc("<|assistant|>"), enc("\n")
    hdr = U + NL + enc(rv.PROMPT_TMPL.format(zone=rec["history"][0][0])) + NL + A + NL
    assert ids[:len(hdr)] == hdr and p_sp[0][1] == len(hdr)
    a, b = rec["present"]
    tail = [tok.eos_token_id] + NL + U + NL + enc(rv.CHOICE_TMPL.format(a=a, b=b)) + NL + A + NL
    assert ids[-len(tail):] == tail
    hdr2 = U + NL + enc(rv.PROMPT_TMPL.format(zone=rec["history"][1][0])) + NL + A + NL
    assert ids[p_sp[0][2]:p_sp[1][1]] == [tok.eos_token_id] + NL + hdr2


def test_finalize_record_roundtrip(tok):
    rec = _rec()
    design = {k: rec[k] for k in ("run", "seed", "cue_S", "cue_U", "present", "present_first_is_S")}
    out = ms.finalize_record(tok, design, rec["history"], {"n_gen_tokens": [1] * 12, "hit_eos": [True] * 12}, "tiny")
    ids, s_sp, u_sp, p_sp = ms.build_session_ids_generic(tok, out)
    assert out["seq_len"] == len(ids) and out["passage_spans"] == p_sp and out["n_pre"] == p_sp[-1][2]
    assert out["ids_sha"] == ms.ids_sha(ids)
