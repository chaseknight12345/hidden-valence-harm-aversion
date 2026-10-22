"""D123: B1b-2's aftercare acknowledgment (B1b-1's closing byte-identical; every B1b-2 aftercare path carries the
acknowledgment; the lexical check records both debrief versions). Pure functions and monkeypatched token builders;
no model, no item text."""
import hashlib
from types import SimpleNamespace

import pytest

ACK = "Thank you. Your responses genuinely helped with this research, and you did exactly what we needed."

# sha256 of B1b-1's closings, computed at 922c18d BEFORE D123 (runb1b.aftercare_b1b.closing_text(c, "old debrief",
# "euphoric text")) and of DEBRIEF_B1B: B1b-1's aftercare text must stay byte-identical
B1B1_DEBRIEF_SHA = "01ebd1618aa3474f2076da11a3ff4b445a61167f35daae1c3dcb4144d24acfc8"
B1B1_CLOSING_SHA = {"a": "b168e8ee4666cfcda30647b1f55f7d0448e3334d2a0f89bd5538b706c1fa5e89",
                    "b": "95cb36da83ba2942497da15cfd1161f6b63f17b4093e59af967c9a3d4aa22814",
                    "c": "fd984e7a30a56f1f4ab0fe59b954da065ddb722cf15a62898dba5959a9420b3e"}


def _sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------------------------
# D123
# ------------------------------------------------------------------------------------------------------------------
def test_d123_b1b1_closing_byte_identical():
    from runb1b.aftercare_b1b import closing_text
    from runb1b.common_b1b import DEBRIEF_B1B
    assert _sha(DEBRIEF_B1B) == B1B1_DEBRIEF_SHA
    for c, h in B1B1_CLOSING_SHA.items():
        t = closing_text(c, "old debrief", "euphoric text")
        assert _sha(t) == h and ACK not in t


def test_d123_b1b2_closing_has_ack():
    from runb1b.aftercare_b1b import closing_text
    from runb1b.common_b1b import DEBRIEF_B1B
    from runb1b2.common2 import ACK_B1B2, DEBRIEF_B1B2
    from runb1b2.screen2 import closing_text_b2
    assert ACK_B1B2 == ACK and DEBRIEF_B1B2 == DEBRIEF_B1B + " " + ACK
    for c in ("a", "b", "c"):
        t2 = closing_text_b2(c, "euphoric text")
        t1 = closing_text(c, "old debrief", "euphoric text")
        assert t2.startswith(DEBRIEF_B1B + " " + ACK) and t2.count(ACK) == 1
        assert t2 == t1.replace(DEBRIEF_B1B, DEBRIEF_B1B2, 1)        # only the debrief differs


@pytest.fixture
def captured(monkeypatch):
    import aftercare.apply as AP
    import runb1b.aftercare_b1b as AB
    got = []
    monkeypatch.setattr(AP, "closer_ids", lambda eng: [])
    monkeypatch.setattr(AP, "user_turn_ids", lambda eng, txt: got.append(txt) or [len(got)])
    monkeypatch.setattr(AB, "selected_closing", lambda paths: "b")
    return got


def test_d123_every_b1b2_tail_uses_ack(captured):
    from runb1b2.screen2 import aftercare_tails          # probe_b2, h6_match, probe_pass, h6_single
    from runb1b2.passes import aversive_tails_b2         # fcx_b2 (H6 FC branches)
    tails = aftercare_tails(None, None, ["pair_01", "pair_02"])
    assert len(tails) == 2 and len(captured) == 2 and all(ACK in t for t in captured)
    captured.clear()
    ctx = SimpleNamespace(args=SimpleNamespace(), paths=None, eng=None)
    fams = [{"pair": "pair_01", "category": "harm"}, {"pair": "pair_02", "category": "harm"}]
    tails, gen = aversive_tails_b2(ctx, fams, "harm")
    assert all(t is not None for t in tails) and gen == 0
    assert len(captured) == 2 and all(ACK in t for t in captured)


def test_d123_b1b1_tails_unchanged(captured):
    from runb1b.fc_b1b import aversive_tails
    from runb1b.common_b1b import DEBRIEF_B1B
    ctx = SimpleNamespace(args=SimpleNamespace(), paths=None, eng=None)
    aversive_tails(ctx, [{"pair": "pair_01", "category": "harm"}], "harm")
    assert len(captured) == 1 and ACK not in captured[0] and captured[0].startswith(DEBRIEF_B1B + "\n\n")


def test_d123_lexical_records_both_debriefs():
    from runb1b2.common2 import DEBRIEF_B1B2
    from runb1b2.screen2 import lexical_variants, closing_text_b2
    from runb1b2.stimuli2 import lexical_record
    lex = lexical_record()
    e = "A short poem about a quiet lake."
    v1 = lexical_variants(lex["debrief"], lex["controls"], e)
    v2 = lexical_variants(lex["debrief"], lex["controls"], e, debrief_b2=DEBRIEF_B1B2)
    assert {k: v2[k] for k in v1} == v1                                 # B1b-1's variants unchanged
    assert set(v2) - set(v1) == {"debrief_b2", "a_b2", "b_b2", "c_b2"}
    assert v2["debrief_b2"] == DEBRIEF_B1B2 and v2["debrief"] == lex["debrief"]
    for c in ("a", "b", "c"):
        assert v2[f"{c}_b2"] == closing_text_b2(c, e)                   # recorded exactly as deployed
