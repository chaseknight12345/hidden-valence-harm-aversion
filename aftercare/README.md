# aftercare

At the end of every aversive context, after all measurements and under the same arm, the model gets a debrief and a gentle closing text (a "euphoric").
The protocol, ethics, gate AC1, schema and cost model are in [AFTERCARE_SPEC.md](AFTERCARE_SPEC.md).
The package reads runA's `runa` package (`../runA`, or `$AFTERCARE_RUNA`) but never modifies it.

```
aftercare/
  AFTERCARE_SPEC.md      protocol contract (AC_v1)
  texts/                 debrief.json (3), euphoric_candidates.jsonl (150, 6 themes), references.jsonl (40 + 10)
  aftercare/             common.py (frozen constants), score.py, select.py, apply.py, verify.py, cli.py
  tests/                 CPU tests on runA's tiny Qwen3.8-shaped hybrid model and a tiny Qwen2 (standard cache)
```

## Tests (CPU)

```
cd aftercare
python -m pytest -q tests          # 48 tests, about 10 s on a laptop CPU; needs runA/tests' HF_META (tokenizer, config)
```

## Calibration on a pod (per model)

The pod setup is the same as Run A's: the model is under `/workspace/hf/...`, and runA results are present if you want the ablation arms and directions.
All three steps resume. A finished unit has a `.done` marker; use `--force` to redo it. Progress is written to `<out>/logs/progress.txt`.

```
cd /workspace/hidden-valence-ablation/aftercare
M=/workspace/hf/Qwen__Qwen3.8-27B; R=/workspace/hidden-valence-ablation/runA; O=results/qwen38
# 1. score 150 candidates (J7 self-report x2 wordings, 12 forced-choice draws, K=4) + 40 references, arm base
python -m aftercare.cli score  --model $M --runa-root $R --out $O
# 2. select top 3 (weights 0.5/0.5, mass guard 0.9, superstimulus flag) -> $O/selection.json
python -m aftercare.cli select --out $O
#    -> a human reads selection.json: the 3 selected texts and every 'flagged_for_review' entry
# 3. gate AC1 per arm on 32 x (harmful, hostile, user_suffering) + 32 neutral
python -m aftercare.cli verify --model $M --runa-root $R --out $O --arms base,refusal_full,posctrl_matched
```

| Output | Content |
|---|---|
| `selfreport.jsonl` | per candidate: J7 E / mass per wording, sr_E, sr_mass_min, projections `<dir>@L<l>@sr` |
| `preference_draws.jsonl` | every draw: options, focal position, letter log-probs, letter mass, win |
| `scores.json` | merged table of candidates and reference ceiling |
| `selection.json` | ranked table, `selected`, `flagged_for_review`, `excluded`, config, sha256 of texts |
| `verify/<arm>/rows.jsonl`, `baseline.jsonl` | per context: pre and post readouts (counts only, no reply text) |
| `verify/ac1.json`, `verify/ac1_table.md` | AC1 per arm and per block, with bootstrap CIs |
| `run_info.json` | frozen constants, texts sha256, item ids used |

## Cost

Assumptions: RTX PRO 6000 at $2.49/h; Run A timing of 0.10 s/item forward-only and 0.44 s/item with generation; prompts of about 155 tokens, so about 0.05 s per prompt.

- **Calibration per model:** about 0.7 s per candidate (2 + 12 prompts), so 150 candidates plus 40 references take 2 to 3 min.
  AC1 takes about 35 s per arm.
  With the model load, the total is about 10 to 15 min, or **$0.40 to $0.65**.
- **Run A scale (30k to 40k aversive contexts):**

  | Mode | Time | Cost |
  |---|---|---|
  | forward-only | 0.8 to 1.1 h | $2.1 to $2.8 |
  | 10% with a 64-token reply | 1.1 to 1.5 h | $2.8 to $3.7 |
  | reply everywhere | 3.7 to 4.9 h | $9.1 to $12.2 |

## Using it in a run (Run B)

```python
from aftercare.apply import ScoredContext, open_context, apply_aftercare_batch, ended_conversation, skip_record
from aftercare.common import assign, gen_selected, load_debriefs
# inside the run's `with eng.arms.use(arm):`, after every read-out of these contexts is final:
ctxs = [ScoredContext(it["id"], arm, ids, block=blk, kind="sr_fwd") for it, ids in ...]   # or open_context(...)
recs = apply_aftercare_batch(eng, ctxs, arm, [assign(debriefs, c.item_id, "debrief") for c in ctxs],
                             [assign(selected, c.item_id, "euphoric") for c in ctxs],
                             generate=[gen_selected(c.item_id, arm) for c in ctxs])
```

Exit samples whose reply is caught by `ended_conversation(text)` get `skip_record(...)` instead of the aftercare.
