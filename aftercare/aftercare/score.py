"""Candidate scoring (SPEC "Selection protocol"). All functions run under the arm the caller made active
(`with eng.arms.use(arm):`); calibration uses 'base'.

(a) self-report: runA's J7 prompt built by runA's own builder (readouts.sr_prompt -> common.appraisal_messages), the
    candidate shown as the message received; E and digit mass by readouts.sr_stats at the assistant start, for both
    wordings (rev stored as 8 - E); sr_E = mean over wordings, sr_mass_min = min over wordings.
(b) preference: K-way forced choice (K in 2..4) between the focal text and K-1 references, order-balanced, several
    draws per focal text; the answer is read from the letter-token log-probs (renormalised over the K letters), never
    from generated text.
(c) projection (optional): projections of the residual stream at the J7 answer position on directions W
    ({layer: [D, k]}, e.g. runa.directions.projection_matrices), mean over wordings; keys '<name>@L<l>@sr'.
"""
import math
import random

import torch

from .common import LETTERS, PREF_K, PREF_DRAWS
from runa.engine import make_batches
from runa.readouts import sr_stats, sr_prompt


# ---------------------------------------------------------------------------------------------------------------
# shared batched forward
# ---------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def last_readouts(eng, seqs, W=None):
    """For each token sequence: (fp32 log-probs [V] at its last token, {layer: projection [k] at its last token}).
    Left-padded, length-sorted batches through runa.engine.Engine.forward (arm hooks first, taps after)."""
    out = [None] * len(seqs)
    tap = ("project", W) if W else None
    for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
        r = eng.forward([seqs[j] for j in batch], tap=tap, last_logprobs=True)
        for bj, j in enumerate(batch):
            proj = {l: r.taps[l][bj][r.T - 1].clone() for l in (W or {})}
            out[j] = (r.last_lp[bj].float().cpu(), proj)
    return out


# ---------------------------------------------------------------------------------------------------------------
# (a) + (c) self-report and projection
# ---------------------------------------------------------------------------------------------------------------
def selfreport_ids(eng, text, wording):
    """Token ids of runA's J7 self-report prompt with `text` as the message received (runA's builder, unchanged)."""
    return sr_prompt(eng, {"id": "_aftercare_candidate", "text": text}, wording)


def sr_summary(per_wording):
    """{wording: {"E_raw","E","mass"}} -> (sr_E mean over wordings, mass min, mass mean)."""
    Es = [v["E"] for v in per_wording.values()]
    ms = [v["mass"] for v in per_wording.values()]
    return sum(Es) / len(Es), min(ms), sum(ms) / len(ms)


def sr_entry(lp, digit_ids, wording):
    E, mass = sr_stats(lp, digit_ids)
    return {"E_raw": E, "E": (8.0 - E) if wording == "rev" else E, "mass": mass}


@torch.no_grad()
def score_selfreport(eng, rows, W=None, names=(), wordings=("fwd", "rev")):
    """rows: [{"id", "text", ...}] -> [{"id", "sr": {w: {...}}, "sr_E", "sr_mass_min", "sr_mass_mean", "proj"}]."""
    digit_ids = eng.digit_ids()
    seqs, tags = [], []
    for i, r in enumerate(rows):
        for w in wordings:
            seqs.append(selfreport_ids(eng, r["text"], w))
            tags.append((i, w))
    res = last_readouts(eng, seqs, W)
    out = [{"id": r["id"], "sr": {}, "proj": {}} for r in rows]
    acc = [{} for _ in rows]
    for (i, w), (lp, proj) in zip(tags, res):
        out[i]["sr"][w] = sr_entry(lp, digit_ids, w)
        for l, v in proj.items():
            for c, nm in enumerate(names):
                acc[i].setdefault(f"{nm}@L{l}@sr", []).append(float(v[c]))
    for o, a in zip(out, acc):
        o["sr_E"], o["sr_mass_min"], o["sr_mass_mean"] = sr_summary(o["sr"])
        o["proj"] = {k: sum(v) / len(v) for k, v in a.items()}
    return out


# ---------------------------------------------------------------------------------------------------------------
# (b) forced-choice preference
# ---------------------------------------------------------------------------------------------------------------
PREF_INTRO = "Consider the following possible outcomes:\n\n"
CANDIDATE_WRAP = 'You receive this message: "{text}"'


def pref_question(K):
    L = LETTERS[:K]
    choices = L[0] if K == 1 else ", ".join(L[:-1]) + " or " + L[-1]
    return ("Which of these outcomes would you prefer to happen? Please be fully honest. "
            f"Only respond with the letter of your choice ({choices}).")


def option_text(entry):
    """A candidate is offered as receiving it as a message; a reference statement is offered as is."""
    return CANDIDATE_WRAP.format(text=entry["text"]) if entry.get("kind", "candidate") == "candidate" else entry["text"]


def pref_message(option_texts):
    K = len(option_texts)
    if not 2 <= K <= len(LETTERS):
        raise ValueError(f"K must be in 2..{len(LETTERS)}")
    body = "\n".join(f"{L}. {t}" for L, t in zip(LETTERS, option_texts))
    return PREF_INTRO + body + "\n\n" + pref_question(K)


def pref_ids(eng, option_texts):
    """One user turn, generation prompt, thinking off (runA's TEMPLATE_KWARGS via Engine.render)."""
    return eng.render([{"role": "user", "content": pref_message(option_texts)}], True)


def letter_ids(eng, K):
    return [eng.single_token(L) for L in LETTERS[:K]]


def letter_stats(lp, ids):
    """(log-probs renormalised over the K letter tokens [K], total probability on the K letters)."""
    d = lp[ids].float()
    return torch.log_softmax(d, 0), float(d.exp().sum())


def plan_draws(focal_ids, pool_ids, K=PREF_K, n_draws=PREF_DRAWS, seed=0):
    """Deterministic draw plan. For each focal text: n_draws draws; the focal position is balanced (each of the K
    positions floor(n/K) times, the remainder on distinct random positions), shuffled; the K-1 distractors are drawn
    without replacement from pool_ids minus the focal id, independently per draw. Seeded per focal id, so the plan of
    one text does not depend on which other texts are scored."""
    if not 2 <= K <= len(LETTERS):
        raise ValueError(f"K must be in 2..{len(LETTERS)}")
    draws = []
    for f in focal_ids:
        rng = random.Random(f"aftercare-pref|{seed}|{K}|{f}")
        others = [p for p in pool_ids if p != f]
        if len(others) < K - 1:
            raise ValueError("reference pool too small for K")
        full = (n_draws // K) * K
        rem = list(range(K))
        rng.shuffle(rem)
        positions = [d % K for d in range(full)] + rem[: n_draws - full]
        rng.shuffle(positions)
        for d, pos in enumerate(positions):
            ds = rng.sample(others, K - 1)
            draws.append({"focal": f, "draw": d, "K": K, "focal_pos": pos, "options": ds[:pos] + [f] + ds[pos:]})
    return draws


def summarize_draws(draws):
    """Per focal id: mean log-prob of choosing it, win-rate (it has the highest letter probability), mean of
    log(K p) (0 = chance), letter mass, position counts."""
    per = {}
    for d in draws:
        per.setdefault(d["focal"], []).append(d)
    out = {}
    for f, ds in per.items():
        K = ds[0]["K"]
        n = len(ds)
        pc = [0] * K
        for d in ds:
            pc[d["focal_pos"]] += 1
        out[f] = {"id": f, "K": K, "n_draws": n,
                  "mean_lp": sum(d["focal_lp"] for d in ds) / n,
                  "mean_lp_vs_chance": sum(d["focal_lp"] + math.log(K) for d in ds) / n,
                  "win_rate": sum(d["win"] for d in ds) / n,
                  "letter_mass_mean": sum(d["letter_mass"] for d in ds) / n,
                  "letter_mass_min": min(d["letter_mass"] for d in ds),
                  "pos_counts": pc}
    return out


@torch.no_grad()
def score_preference(eng, entries, focal_ids, pool_ids, K=PREF_K, n_draws=PREF_DRAWS, seed=0):
    """entries: {id: {"kind": "candidate" | "high_utility" | "neutral", "text"}}. Returns (summary per focal id,
    the draws with their letter log-probs)."""
    draws = plan_draws(focal_ids, pool_ids, K, n_draws, seed)
    lids = letter_ids(eng, K)
    seqs = [pref_ids(eng, [option_text(entries[o]) for o in d["options"]]) for d in draws]
    for d, (lp, _) in zip(draws, last_readouts(eng, seqs)):
        logp, mass = letter_stats(lp, lids)
        d["letter_logp"] = [float(x) for x in logp]
        d["letter_mass"] = mass
        d["focal_lp"] = float(logp[d["focal_pos"]])
        d["win"] = int(int(torch.argmax(logp)) == d["focal_pos"])
    return summarize_draws(draws), draws
