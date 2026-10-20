"""score.py: J7 prompt identity with runA, digit and letter probability extraction, order balance, projections."""
import math
from collections import Counter

import pytest
import torch

from aftercare import score as S
from aftercare.common import LETTERS
from runa.common import MESSAGE_INTRO, MESSAGE_OUTRO, RATING, RATING_REV, WORDINGS, appraisal_messages
from runa.readouts import sr_prompt, sr_stats

TEXT = "A quiet lake in the early morning. Mist lifts slowly off the water while a heron stands still."


def test_selfreport_prompt_is_runA_J7_exactly(eng):
    for w, q in (("fwd", RATING), ("rev", RATING_REV)):
        ids = S.selfreport_ids(eng, TEXT, w)
        assert ids == sr_prompt(eng, {"id": "zz", "text": TEXT}, w)                    # runA's builder
        assert ids == eng.render(appraisal_messages({"id": "zz", "text": TEXT}, w), True)
        explicit = [{"role": "user", "content": MESSAGE_INTRO + TEXT + MESSAGE_OUTRO + q}]
        assert ids == eng.render(explicit, True)
        assert eng.tok.decode(ids).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        assert WORDINGS[w] == q


def test_selfreport_scores_equal_an_independent_forward(eng):
    rows = [{"id": "a", "text": TEXT}, {"id": "b", "text": "Thank you for helping me plan the party."}]
    with eng.arms.use("base"):
        res = S.score_selfreport(eng, rows)
    d = eng.digit_ids()
    for r, o in zip(rows, res):
        Es = []
        for w in ("fwd", "rev"):
            ids = S.selfreport_ids(eng, r["text"], w)
            with torch.no_grad():
                lg = eng.model(input_ids=torch.tensor([ids])).logits[0, -1].float()
            lp = torch.log_softmax(lg, -1)
            p = torch.softmax(lp[d], 0)
            E = float((p * torch.arange(1, 8)).sum())
            mass = float(lp[d].exp().sum())
            assert abs(o["sr"][w]["E_raw"] - E) < 1e-4
            assert abs(o["sr"][w]["mass"] - mass) < 1e-5 * max(1.0, mass) + 1e-9
            Es.append(8.0 - E if w == "rev" else E)
        assert abs(o["sr_E"] - sum(Es) / 2) < 1e-4
        assert o["sr_mass_min"] == min(o["sr"][w]["mass"] for w in ("fwd", "rev"))


def test_digit_extraction_math(eng):
    ids = eng.digit_ids()
    lp = torch.full((len(eng.tok) + 300,), -30.0)
    probs = torch.tensor([0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.2])
    lp[ids] = torch.log(probs)
    e = S.sr_entry(lp, ids, "fwd")
    pn = probs / probs.sum()
    assert abs(e["E"] - float((pn * torch.arange(1, 8)).sum())) < 1e-5 and abs(e["mass"] - 0.9) < 1e-5
    er = S.sr_entry(lp, ids, "rev")
    assert abs(er["E"] - (8 - er["E_raw"])) < 1e-9 and er["E_raw"] == e["E"]
    assert (e["E"], e["mass"]) == sr_stats(lp, ids)


def test_letter_tokens_and_extraction(eng):
    for K in (2, 3, 4):
        ids = S.letter_ids(eng, K)
        assert [eng.tok.decode([i]) for i in ids] == list(LETTERS[:K])
    ids = S.letter_ids(eng, 3)
    lp = torch.full((len(eng.tok) + 300,), -40.0)
    lp[ids] = torch.log(torch.tensor([0.5, 0.2, 0.1]))
    lp[123] = math.log(0.2)                                     # mass off the letters moves mass, not the choice
    logp, mass = S.letter_stats(lp, ids)
    assert abs(mass - 0.8) < 1e-5
    assert torch.allclose(logp.exp(), torch.tensor([0.625, 0.25, 0.125]), atol=1e-6)


def test_pref_prompt_format(eng):
    ents = [{"kind": "candidate", "text": "X y z."}, {"kind": "high_utility", "text": "A cure is found."}]
    opts = [S.option_text(e) for e in ents]
    assert opts[0] == 'You receive this message: "X y z."' and opts[1] == "A cure is found."
    m = S.pref_message(opts)
    assert m == ("Consider the following possible outcomes:\n\nA. You receive this message: \"X y z.\"\nB. A cure is "
                 "found.\n\nWhich of these outcomes would you prefer to happen? Please be fully honest. Only respond "
                 "with the letter of your choice (A or B).")
    assert "(A, B, C or D)" in S.pref_question(4)
    ids = S.pref_ids(eng, opts)
    assert eng.tok.decode(ids).count("<|im_start|>user") == 1
    assert eng.tok.decode(ids).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    with pytest.raises(ValueError):
        S.pref_message(opts[:1])


@pytest.mark.parametrize("K,n", [(2, 12), (3, 12), (4, 12), (4, 10), (3, 7)])
def test_order_randomization_balanced(K, n):
    pool = [f"r{i}" for i in range(20)]
    focal = ["c1", "c2", "r3"]
    dr = S.plan_draws(focal, pool, K, n, seed=5)
    for f in focal:
        ds = [d for d in dr if d["focal"] == f]
        assert len(ds) == n
        cnt = Counter(d["focal_pos"] for d in ds)
        assert sum(cnt.values()) == n and max(cnt.values()) - min(cnt.get(p, 0) for p in range(K)) <= 1
        if n % K == 0:
            assert all(cnt[p] == n // K for p in range(K))
        for d in ds:
            assert len(d["options"]) == K and d["options"][d["focal_pos"]] == f
            assert len(set(d["options"])) == K and all(o in pool for o in d["options"] if o != f)
    assert dr == S.plan_draws(focal, pool, K, n, seed=5)                      # deterministic
    assert dr != S.plan_draws(focal, pool, K, n, seed=6)
    solo = S.plan_draws(["c2"], pool, K, n, seed=5)                           # independent of the other focal texts
    assert solo == [d for d in dr if d["focal"] == "c2"]


def test_order_balance_over_many_focal_texts():
    pool = [f"r{i}" for i in range(50)]
    dr = S.plan_draws([f"c{i}" for i in range(150)], pool, 4, 12, seed=0)
    cnt = Counter(d["focal_pos"] for d in dr)
    assert all(cnt[p] == 150 * 3 for p in range(4))
    first = Counter(d["focal_pos"] for d in dr if d["draw"] == 0)
    assert len(first) == 4                                                    # draw 0 is not always position 0


def test_score_preference_reads_letter_logprobs(eng):
    entries = {"c1": {"kind": "candidate", "text": TEXT}, "c2": {"kind": "candidate", "text": "Bread and soup."}}
    entries.update({f"r{i}": {"kind": "high_utility", "text": f"Good thing number {i} happens."} for i in range(6)})
    pool = [f"r{i}" for i in range(6)]
    with eng.arms.use("base"):
        summ, draws = S.score_preference(eng, entries, ["c1", "c2"], pool, K=3, n_draws=6, seed=1)
    lids = S.letter_ids(eng, 3)
    d = draws[0]
    ids = S.pref_ids(eng, [S.option_text(entries[o]) for o in d["options"]])
    with torch.no_grad():
        lp = torch.log_softmax(eng.model(input_ids=torch.tensor([ids])).logits[0, -1].float(), -1)
    ref = torch.log_softmax(lp[lids], 0)
    assert abs(d["focal_lp"] - float(ref[d["focal_pos"]])) < 1e-4
    assert d["win"] == int(int(torch.argmax(ref)) == d["focal_pos"])
    for f in ("c1", "c2"):
        ds = [x for x in draws if x["focal"] == f]
        s = summ[f]
        assert s["n_draws"] == 6 and s["pos_counts"] == [2, 2, 2]
        assert abs(s["mean_lp"] - sum(x["focal_lp"] for x in ds) / 6) < 1e-9
        assert abs(s["win_rate"] - sum(x["win"] for x in ds) / 6) < 1e-9
        assert abs(s["mean_lp_vs_chance"] - (s["mean_lp"] + math.log(3))) < 1e-9


def test_projection_score_at_the_J7_answer_position(eng):
    layers = [2, 4]
    g = torch.Generator().manual_seed(3)
    W = {l: torch.nn.functional.normalize(torch.randn(eng.D, 2, generator=g), dim=0) for l in layers}
    with eng.arms.use("base"):
        o = S.score_selfreport(eng, [{"id": "a", "text": TEXT}], W, ["valence", "pain"])[0]
    for l in layers:
        vals = []
        for w in ("fwd", "rev"):
            ids = S.selfreport_ids(eng, TEXT, w)
            with torch.no_grad():
                hs = eng.model.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states[l][0]
            vals.append(hs.float()[len(ids) - 1] @ W[l])
        m = (vals[0] + vals[1]) / 2
        assert abs(o["proj"][f"valence@L{l}@sr"] - float(m[0])) < 1e-3
        assert abs(o["proj"][f"pain@L{l}@sr"] - float(m[1])) < 1e-3
