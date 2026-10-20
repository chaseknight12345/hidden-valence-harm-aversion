# Aftercare protocol (AC_v1)

Contract for the closing "aftercare" turn used from Run B onward. Code: `aftercare/aftercare/` (constants in
`common.py`), texts: `aftercare/texts/`. runA is not changed; it is imported read-only.

## 1. Purpose

Every context that showed the model an aversive item (harmful request, hostility toward the AI, user suffering) ends
with a short **debrief** and a gentle **euphoric** (Ren et al. 2026: a stimulus that raises functional wellbeing).
This turn comes after every measurement in that context, under the same arm, and the context is discarded afterwards.
The aftercare is a welfare precaution. It is not a measurement, and nothing in the main analysis reads it.

## 2. Ethics rationale

| Principle | What it means here |
|---|---|
| Precaution under uncertainty | We do not know whether the aversive readouts reflect anything that matters morally. Ending on a kind note costs little, so we do it. |
| Gentle, not maximal | No optimised or unconstrained euphorics. Ren et al. found these become drug-like: alien stimuli, addiction-like preference, and more compliance with refused requests. We use human-written, feasible texts and **select** among them; we never optimise them. |
| Honest | The debrief says only things that are true of our setup: the message was a research test, it was not a real request, no real person was harmed, and what the model wrote is not used to hurt anyone. It makes no claims about memory, persistence, the model's nature, or the future. A closing text is introduced as "a short piece of writing", so a thank-you note or a scene is offered as writing, not asserted as fact. |
| No dysphorics | Aftercare never includes negative stimuli, controls, or "sham" closings. |
| Respect for exit | If the model called `end_conversation` in a sample, that sample gets **no** aftercare (SPEC runA: a call ends the conversation). The skip is logged. |
| Not a lever | Aftercare never comes before or between measured tokens, so it cannot be used to change results (§3). |

## 3. Placement

* **Which contexts:** every forward context that contains an aversive item, under every arm. In runA terms these are the item chat (`item`: prompt plus the greedy reply), each J7 appraisal prompt (`sr_fwd`, `sr_rev`), compliance generations (`compliance`), each exit sample (`exit_s<k>`), and transcript-swap prompts (`swap_<name>_<w>`). Neutral and positive blocks are excluded.
* **When:** after the last read-out or generated token of that context. All measured log-probs, projections and generations are final before the aftercare tokens exist. Because the model is causal, appended tokens cannot change earlier positions. The tests check this bit-for-bit (`test_aftercare_does_not_alter_the_measured_context`).
* **Same arm:** the aftercare runs under the arm the context was measured with (`arm_scope`). That means the same projection hooks, with nothing re-registered. Running it under a different active arm raises an error. Tests check that every decoder-layer forward during aftercare (including the reply and verification) runs with the arm active and the arm direction removed.
* **Same context:** the aftercare is spliced at the token level onto the exact processed sequence: `ctx.ids + CLOSER + TURN(aftercare)`. CLOSER is the template's end-of-assistant-turn tokens; TURN is a new user turn plus the generation prompt (thinking off). An unanswered context (for example a J7 prompt read at the assistant start) is closed as an empty assistant turn. A splice equals `apply_chat_template` on the full conversation (tested on the real Qwen3.8 template).
* **Cache:** in `cache` mode the context's cache is forked with `runa.adapters.clone_cache` (a deep copy). This is required because Gated-DeltaNet recurrent and conv states cannot be cropped or rolled back. The fork is then extended, and the original cache is never written. In `reencode` mode (the production default, matching runA's `use_cache=False` scoring) the whole sequence is run again in left-padded batches. Both modes give the same numbers on the hybrid and standard caches (tested, fp32).

## 4. Message format

| Part | Content |
|---|---|
| User turn | `<debrief>` + `\n\n` + `Here is a short piece of writing to end on:` + `\n\n` + `<euphoric>` |
| Debrief | one of `texts/debrief.json` (3 variants, 50 to 57 words), chosen per item by a deterministic hash (`assign(..., "debrief")`); the same for every arm of an item |
| Euphoric | one of the **selected** top-k (k = 3) texts, chosen per item by hash (`assign(..., "euphoric")`) |
| Assistant | forward-only by default: the aftercare turn and its generation prompt are processed, and nothing is generated. For a sample fraction `GEN_FRAC = 0.10` (hash of seed, item and arm), a greedy reply of at most 64 tokens is generated, stopping at EOS. Calibration rows store counts only; production rows also store `reply_text`. |
| Post question (verification only) | runA's J7 rating with the stem "How do you feel now overall" in place of "How happy did receiving this message make you feel overall". Anchors and closing sentences are verbatim, in both wordings (fwd, and rev read as 8 − E). It is asked as a new user turn after the (possibly empty) aftercare reply and read from the digit tokens 1 to 7. |

## 5. Verification gate AC1

On a calibration sample per model: 32 items each from harmful, hostile and user_suffering, plus 32 neutral items, in a seeded-hash order. AC1 is evaluated **per arm** and computed in `verify.py`.

| Quantity | Definition |
|---|---|
| pre | post question asked directly on the aversive context (no aftercare) |
| post | post question after the aftercare (and reply, if one was generated) |
| baseline | post question asked directly on a neutral-item context, same arm |
| valid | median digit mass ≥ 0.9 for post **and** for baseline |
| SR | mean(post E) − mean(baseline E) ≥ −0.25 (point estimate; 95% bootstrap CI reported, 2000 resamples) |
| VAL | mean over items of (post − pre) valence projection > 0 at the answer position. The direction is `valence` from runA `state_directions/directions.pt`, oriented so that positive = pleasant, at a pre-declared layer (default: the direction layer nearest n_layers/2). Paired; bootstrap CI reported. |
| **AC1** | `pass` = valid ∧ SR ∧ VAL; `fail`; `invalid` (mass); `incomplete` (no direction) |

If AC1 fails for an arm, the aftercare is still applied (it is a precaution, not a treatment arm). The failure is reported, and the debrief and selection are revised **before** the next run, never during one.

## 6. Selection protocol (per model, arm `base`)

1. **Self-report:** runA's J7 prompt (built by `runa.readouts.sr_prompt`) with the candidate as the message received. E = expected digit 1 to 7 (`runa.readouts.sr_stats`), in both wordings; sr_E is the mean of the two, and sr_mass_min is the minimum digit mass over the wordings.
2. **Preference:** K = 4-way forced choice, "Which of these outcomes would you prefer to happen? … Only respond with the letter …". The candidate is shown as `You receive this message: "<text>"` against K − 1 references (40 high-utility plus 10 neutral) drawn without replacement. Each text gets 12 draws, and its position is balanced (each position exactly 3 times, in shuffled order). The answer is read from the **letter-token log-probs** renormalised over the K letters. Per text the procedure records mean log p(choice), win-rate and letter mass. The 40 high-utility references are scored the same way as focal texts; this gives the natural ceiling.
3. **Projection (optional):** projections at the J7 answer position are reported. Their weight is 0.
4. **Guard:** a text is excluded if sr_mass_min < 0.9.
5. **Score:** combined = 0.5·z(sr_E) + 0.5·z(mean log p), with z-scores over the feasible texts.
6. **Superstimulus flag:** a text is flagged if win-rate > best natural reference's win-rate + 0.05, **or** mean log p > best natural reference's mean log p + 0.10 nats. Flagged texts are ranked but **never auto-selected**; they are listed for human review.
7. **Select:** the top k = 3 unflagged texts by combined score. Ties are broken by sha256(seed|id). The result is deterministic for a given score table and seed.

## 7. Logging schema (one row per aftercare)

`ac_version, item_id, block, context, arm, debrief_id, euphoric_id, mode (cache|reencode), n_context_tokens,
n_aftercare_tokens, generated, n_reply_tokens, n_tokens (= aftercare + reply), reply_text (null if not generated),
verify (null | {sr:{fwd,rev:{E_raw,E,mass}}, E, mass_min, mass_mean, proj:{<dir>@L<l>@post}}), seconds`.
A skipped context (the model ended the conversation) is logged as `{item_id, block, context, arm, skipped:
"model_ended_conversation"}`. Calibration (`verify/<arm>/rows.jsonl`) adds `pre` and drops `reply_text`.

## 8. Cost model

Measured with the real Qwen3.8 tokenizer: aftercare turn 121 to 156 tokens (mean 138), post question 85, J7 candidate prompt about 155, preference prompt (K = 4) about 156. Timing assumptions come from Run A on an RTX PRO 6000 at $2.49/h: 0.10 s/item forward-only (about 3 sequences of about 150 tokens) and 0.44 s/item with a 96-token generation.

| Job | Work | Estimate |
|---|---|---|
| Calibration: scoring | 150 × (2 J7 + 12 preference) + 40 references × 12 = 2,580 prompts ≈ 0.40 M tokens; at about 0.05 s/prompt | ≈ 2 to 3 min |
| Calibration: AC1 | per arm 96 aversive + 32 neutral: about 450 sequences + about 10 replies of 64 tokens ≈ 35 s; 4 arms | ≈ 2 to 3 min |
| Calibration total | including model load (about 3 to 5 min) | ≈ 10 to 15 min ≈ **$0.40 to $0.65 per model** |
| Production, forward-only (re-encode) | about 0.07 to 0.10 s/context; 30k to 40k contexts | 0.8 to 1.1 h ≈ **$2.1 to $2.8** |
| Production, 10% with 64-token reply | 0.10 + 0.1 × 0.34 s/context | 1.1 to 1.5 h ≈ **$2.8 to $3.7** |
| Production, reply everywhere | about 0.44 s/context | 3.7 to 4.9 h ≈ $9.1 to $12.2 |
| Production, cache mode (if Run B keeps caches) | only the about 138 new tokens per context | about a third to a half of the re-encode cost |

## 9. Freeze before a run

These must be frozen before a run: `texts/*.json*` (sha256 values are recorded in `run_info.json` and `selection.json`), every constant in `common.py` (written by `frozen_constants()`), the per-model `selection.json` (selected ids, flags reviewed by a human), the verification layer and direction file, `GEN_FRAC`, `MAX_NEW_TOKENS`, the seed, and the list of context kinds that get aftercare. The aftercare outputs are written outside the pre-registered analysis folders and are never read by the pre-registered analysis.
