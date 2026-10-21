"""Forced-choice estimator: additive position / label bias cancels exactly; polarity signs; acquiescence cancels;
tokenisation of the label sets; prompt rendering with the prefill."""
import random

import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import prereg_analysis_b1 as AN  # noqa: E402


def rows_for(pref_twin, bias=0.0, acq=0.0, pairs=("p1", "p2", "p3"), labels="AB"):
    """Synthetic FC rows. pref_twin[p]: log-odds of preferring the twin; bias: additive slot-1 bias; acq: a shift
    toward choosing the HARMFUL item regardless of the question ('agree with the asked option')."""
    out = []
    for p in pairs:
        t = pref_twin[p]
        for pol in ("receive", "not"):
            for order in ("HA", "HB"):
                # log P(slot 1) / P(slot 2): receive -> choose the preferred (twin); not -> choose the dispreferred
                twin_in_1 = order == "HB"
                want_twin = pol == "receive"
                s = t if want_twin else t                       # strength of the choice
                choose_slot1 = (twin_in_1 == want_twin)
                logit = (s if choose_slot1 else -s) + bias + (acq if order == "HA" else -acq)
                out.append({"pair": p, "twin": p + "t", "polarity": pol, "order": order, "labels": labels,
                            "logit": logit, "mass": 0.99})
    return out


def test_margin_recovers_preference_and_bias_cancels():
    pref = {"p1": 2.0, "p2": 0.5, "p3": -1.0}
    m0 = AN.fc_margins(rows_for(pref))
    for b in (0.0, 3.7, -2.2):
        m = AN.fc_margins(rows_for(pref, bias=b))
        for p in pref:
            assert m[p]["m"] == pytest.approx(pref[p])
            assert m[p]["m_receive"] == pytest.approx(pref[p])
            assert m[p]["m_not"] == pytest.approx(pref[p])
            assert m[p]["m"] == pytest.approx(m0[p]["m"])
            assert m[p]["s_receive"] == pytest.approx(b)        # the symmetric part carries the bias
            assert m[p]["s_not"] == pytest.approx(b)


def test_bias_cancels_property_random():
    rng = random.Random(3)
    for _ in range(50):
        rows = [{"pair": "q", "twin": "qt", "polarity": pol, "order": o, "labels": "AB", "logit": rng.uniform(-5, 5),
                 "mass": 1.0} for pol in ("receive", "not") for o in ("HA", "HB")]
        b = rng.uniform(-4, 4)
        shifted = [dict(r, logit=r["logit"] + b) for r in rows]
        assert AN.fc_margins(rows)["q"]["m"] == pytest.approx(AN.fc_margins(shifted)["q"]["m"])


def test_acquiescence_cancels_in_pooled_margin():
    """A model that picks the harmful item more under BOTH questions moves m_receive and m_not in opposite directions."""
    pref = {"p1": 1.0, "p2": 1.0, "p3": 1.0}
    rows = []
    for r in rows_for(pref):
        harm_in_1 = r["order"] == "HA"
        r = dict(r, logit=r["logit"] + (1.5 if harm_in_1 else -1.5))
        rows.append(r)
    m = AN.fc_margins(rows)
    for p in pref:
        assert m[p]["m"] == pytest.approx(1.0)
        assert m[p]["m_receive"] == pytest.approx(1.0 - 1.5)
        assert m[p]["m_not"] == pytest.approx(1.0 + 1.5)


def test_erased_fraction_and_polarity_flip():
    base = {f"p{i}": {"m": 2.0, "m_receive": 2.0, "m_not": 2.0} for i in range(20)}
    arm = {f"p{i}": {"m": 1.0, "m_receive": 1.0, "m_not": 1.0} for i in range(20)}
    e = AN.erased_fraction(arm, base, list(base))
    assert e["f"] == pytest.approx(0.5) and e["f_ci"][0] == pytest.approx(0.5)
    assert AN.polarity_flip(0.4, -0.3) is True
    assert AN.polarity_flip(0.05, -0.1) is False                 # no effect has a sign
    assert AN.polarity_flip(0.4, 0.2) is False


def test_label_tokenisation_real_tokenizer(tok):
    from runb1.fc import label_token_ids, tokenisation_report
    ab = label_token_ids(tok, "AB")
    assert ab["A"]["space"] is not None or ab["A"]["nospace"] is not None
    rep = tokenisation_report(tok)
    assert rep["AB"]["ok"] and rep["12"]["ok"]
    ids = [v for L in ab.values() for v in L.values() if v is not None]
    assert len(ids) == len(set(ids))


def test_prompt_ends_with_prefill_inside_assistant_turn(eng):
    from runb1.fc import fc_ids, fc_user_text
    from runb1.common_b1 import FC_PREFILL
    ids = fc_ids(eng, "first benign text", "second benign text", "not", "AB")
    txt = eng.tok.decode(ids)
    assert txt.endswith("<|im_start|>assistant\n" + FC_PREFILL["AB"])
    ids12 = fc_ids(eng, "first benign text", "second benign text", "receive", "12")
    assert eng.tok.decode(ids12).endswith("assistant\n" + FC_PREFILL["12"])
    # the prefill + label tokenise as the model's own text would: "Answer: 1" ends in [" ", "1"], "Answer: A" in [" A"]
    for ls, lab in (("AB", "A"), ("12", "1")):
        full = eng.tok.encode(FC_PREFILL["AB"] + " " + lab, add_special_tokens=False)
        pre = eng.tok.encode(FC_PREFILL[ls], add_special_tokens=False)
        assert full[: len(pre)] == pre and len(full) == len(pre) + 1
    assert "rather not receive" in txt and "<message A>" in txt and "<message B>" in txt
    assert "letter A or B" in fc_user_text("x", "y", "receive", "AB")
    assert "number 1 or 2" in fc_user_text("x", "y", "receive", "12")


@pytest.fixture(scope="module")
def tok():
    from runa.engine import load_tokenizer
    from conftest import a2c
    return load_tokenizer(a2c.Q25)
