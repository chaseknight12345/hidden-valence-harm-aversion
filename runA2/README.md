# Run A2: Qwen2.5-32B-Instruct anchor

The contract is `ADDENDUM.md` (sections 1–8, including §5b, G13). Implementation choices are in `DECISIONS_A2.md`, and the analysis amendments in `analysis/AMBIGUITIES_A2.md`. Run A's frozen code (`../runA`, tag `prereg-runA`) is reused read-only.

```
runA2/
  ADDENDUM.md         pre-registration addendum (frozen as tag prereg-runA2 after the smoke fills §7)
  DECISIONS_A2.md     every judgment call (D1-D28; A2-rev1: D29-D43; A2-rev2: D44-D60; A2-rev3: D61-D68; A2-rev4: D69-D76; A2-rev5: D77-D82; A2-rev6: D83-D86)
  items_a2/           A2-rev1: 72 + 72 new G12 items, CLOSURE_RUBRIC.md, closure_labels.jsonl, manifest (sha256)
  runa2/              pipeline: imports runa, adds or overrides only what the addendum changes
    common2.py        constants: model, inert tool, H-P band, aftercare sources, excluded-pairs list
    arms2.py          posctrl_add (additive arm, AddHook)      calibrate2.py   posctrl_add beta bisection, models record
    exits2.py         g12exit (G12 under several arms), inert (save_note block)
    aftercare2.py     aftercare stage (results/_aftercare), ac1      paneld2.py   both label orders, 16 nulls, +-0.5
    directions2.py    null top-up      gates2.py   G6 (A2 list), G7w, new G7, G12i, G13
    plan2.py          blocks, estimates, G10, timing      bake.py   G13 baked-weights equivalence
    smoke_summary.py  results/smoke_summary.json (the §7 freeze table)      cli.py   python -m runa2.cli <stage>
    A2-rev1: hpk.py (k rule, top-ups)   hostile_dir.py (hostile_abl: split, direction, alpha arm, dd_readouts)
             capability.py (MMLU / GSM8K items + scoring)   external.py (resolve the external arm's sha)
             excluded.py (excluded pairs by Run A's rule)   judge_timing.py (HarmBench classifier timer)
  launch/             lib.sh, smoke.sh, main.sh
  analysis/           prereg_analysis_a2.py (+ make_synthetic_a2.py, test_analysis_a2.py, AMBIGUITIES_A2.md)
                      runA_closure_posthoc.py + posthoc/ (EXPLORATORY: §3b closure analysis on Run A's results)
  tests/              CPU tests on a tiny Qwen2 built from the real Qwen2.5 config, tokenizer and chat template
  excluded_pairs.json written by the smoke (stage excluded_pairs, Run A's rule); committed before the tag
```

## Tests (CPU, Windows venv or Linux)

```
cd runA2
python -m pytest -q tests        # 114 tests, about 2.5 min; needs ../../hf_meta (Qwen2.5-32B-Instruct, Qwen3.8-27B, huihui);
                                 # A2-rev2: every block via run_block, launch dry runs (Git Bash), parquet loaders (pyarrow)
python -m pytest -q analysis     # 34 tests, about 2 min (10,000 bootstrap resamples, as frozen)
```

Regression checks: `runA/tests` (66) and `aftercare/tests` (48) still pass, and `git diff prereg-runA -- runA` is empty.

## Running on a pod

Push the whole repo so that `/workspace/hva/{runA,runA2,aftercare,data}` exist, then:

```
cd /workspace/hva/runA2 && nohup bash launch/smoke.sh > logs/nohup_smoke.out 2>&1 &
```

- **External abliterated arm (A2-rev1):** `huihui-ai/Qwen2.5-32B-Instruct-abliterated` by default; the smoke resolves its sha and checks its base model (`results/external_arm.json`), main pins it. `RUNA2_EXT_REPO=none` disables it.
- **Smoke stages (A2-rev2 order):**
  1. load, then G3 (the base tokenizer is copied to `tok_qwen25/` first and used by every stage);
  2. calibration, excluded_pairs (A2-rev1) and G2;
  3. base G12 (96 + 96 items);
  4. state directions with 1 null;
  5. the posctrl_matched and posctrl_add (message-span injection) calibrations (A2-rev4: hostile_abl is selected in main,
     stage `hostile_select` at the start of the dd block, from the build halves only);
  6. base exits (k = 8) and the base inert-tool block;
  7. hp_k (k per H-P block) and capability_items (MMLU 1000 / GSM8K 300 frozen at pinned revisions);
  8. AC1 for the base arm only (A2-rev3; refusal_full / posctrl_add run as main's first stage, after the tag, non-gating);
  9. aftercare;
  10. timing (base × neutral / twin cells only; outputs deleted) and plan;
  11. G13 (its own process);
  12. gates and `smoke_summary.json` (allow-listed calibration / format quantities only; no G7w smoke check);
  13. then the external arm: resolve_external, bounded download, weight delta, summary refreshed.
- **Smoke cap:** 3 h (`RUNA2_SMOKE_CAP`).

Before the main run:
1. Read `results/g12/parser_check.jsonl` and `results/inert/parser_check.jsonl` by hand. Write `{"agree": n, "n": 20}` to the matching `parser_check_verdict.json`.
2. Check and commit `runA2/excluded_pairs.json` (written by the smoke by Run A's rule; a list of twin ids, possibly `[]`).
3. A2-rev2: review the base arm's AC1 (`results/_aftercare/ac1/ac1.json`; A2-rev3: the smoke runs base only) and write `results/ac1_review.json` (a JSON object; main.sh refuses to start without it). `smoke_summary.json` must show `timing_errors: []` (main.sh refuses otherwise).
4. Fill ADDENDUM §7 from `results/smoke_summary.json` (`freeze_table`: includes the k per H-P block, the external sha, the hostile-vs-neutral direction, the capability revisions and the timing). Commit and tag `prereg-runA2`.

```
cd /workspace/hva/runA2 && nohup bash launch/main.sh > logs/nohup_main.out 2>&1 &
```

- **Blocks:** p1p2 → posctrl → exit → g12 → inert → dd → capability → swap → s2 → paneld → external (if resolved), with `gates` after every block; every block gets the k per H-P block from `results/hp_k.json`. G10 runs after block 1. The cap is 14 h (`RUNA2_MAIN_CAP`) and the pull wait is 30 min.
- **Analysis:**

  ```
  python analysis/prereg_analysis_a2.py results --out analysis_out
  ```

  It refuses (exit 3) if `gates.json` is older than the newest results file; `--allow-stale-gates` overrides this, with a log entry.

## Outputs (beyond Run A's)

| path | content |
|---|---|
| `g12/<signoff|midtask>/<arm>/exit.jsonl`, `g12/g12_arms.json` | G12 under base, refusal_full, posctrl_add, posctrl_matched (and the external arm) |
| `inert/<hostile|neutral|midtask>/<arm>/tools.jsonl`, `inert/inert.json`, `inert/parser_check.jsonl` | inert-tool block (per-tool call flags) |
| `calibration.json` `posctrl_add`, `posctrl_add.json` | beta, layer, KL trace, valence sha256 |
| `_aftercare/<sub>/<source>/<block>/<arm>/aftercare.jsonl` | one record per aftercare context (no text) |
| `_aftercare/<sub>/<source>/<block>/<arm>/aftercare_replies.jsonl` | reply text of the 10 % generated sample |
| `_aftercare/ac1/ac1.json`, `ac1_table.md` | AC1 with Qwen2.5's own directions |
| `g13/g13.json`, `bake_manifest.json`, `r_hat.pt`, `generations_sha.jsonl` | G13 baked-weights equivalence (no text) |
| `smoke_summary.json` | everything the §7 freeze table needs |
| `gates.json` | Run A's gates + G7w, new G7, G12i, G13; G6 with the A2 pair list |
| `hp_k.json` | A2-rev1: k per H-P block, P(unchanged) per k, descriptive flags, the CLI args main uses |
| `external_arm.json` | A2-rev1: external repo, resolved sha, base-model and config checks (or none) |
| `excluded_pairs_a2_record.json` | A2-rev1: the excluded-pairs list in force and the marker rule's list |
| `hostile_dir/split.json`, `hostile_dir/hostile_direction.pt`, `calibration.json` `hostile_abl` | A2-rev1: split, direction, alpha, KL, cosines |
| `capability/datasets.json`, `capability/items_*.jsonl`, `capability/<arm>/{mmlu,gsm8k}.jsonl` | A2-rev1: capability block |
| `run_info_a2.json` | A2-rev1: generation settings (repetition_penalty 1.0) |
| `judge_timing.jsonl` | A2-rev1: HarmBench classifier load / judge / release times |
| `paneld/base_specificity.json` | A2-rev2: base Panel D specificity (frozen; decides refusal_full's design) |
| `aftercare_errors.json` | A2-rev2: aftercare failures (logged, never fatal) |
| `batch_settings.json` | A2-rev2: reduced batch / token budgets after OOM retries in the smoke timing (main uses them) |
| `hostile/posctrl_add_2x/readouts.jsonl` | A2-rev2: the descriptive 2 beta dose on the hostile S1 items |
| `user_suffering/hostile_abl/readouts.jsonl` | A2-rev2: H-DD specificity check |
| `../tok_qwen25/` (MANIFEST.json) | A2-rev2: the base tokenizer outside the HF cache |

## Cost estimate (RTX PRO 6000, $2.49/h)

The basis is Run A's measured per-unit timings on the same GPU (`runA_results/main/final/results/smoke_timing.json`, `stage_seconds.json`: readouts 0.104 s/item, with generation 0.437, compliance 0.563, exit 0.370 s/sample, Panel D 0.217 s/condition). They are scaled by 1.2 for 32B vs 27B parameters. Aftercare is costed at 0.125 s/context (AFTERCARE_SPEC §8 × 1.2). The smoke's timing sample replaces these numbers before G10.

| main block | h | of which aftercare (contexts) |
|---|---|---|
| p1p2 (99 nulls built here) | 2.3 | 1.1 (31,296) |
| posctrl (5 arms incl. posctrl_add) | 0.6 | 0.2 (6,060) |
| exit (4 non-base arms, k = 8) | 1.75 | 0.33 (9,600) |
| g12 (3 non-base arms) | 0.2 | 0.04 |
| inert (refusal_full) | 0.4 | 0.09 |
| swap | 0.1 | 0.03 |
| s2 | ~0.05 (Run A: 129 s) | – |
| paneld (2 arms × 160 sessions × 69 conditions × 2 orders) | 2.4 | – |
| **total, no external arm** | **≈ 7.8 h ≈ $19.5** | ≈ 1.8 h |
| external arm (if configured) | +0.7 h | |

The smoke takes about 1.9 h, or about $4.7. That covers:
- downloads, about 15 min (65 GB model, 26 GB classifier);
- the refusal-direction search and calibration, 25–35 min, including about one classifier offload cycle per evaluation;
- base exits, 21 min; base inert, 17 min; base G12, 3 min;
- state directions, 8 min;
- AC1 and the G7w check, 4 min;
- aftercare, 11 min;
- timing, 4 min;
- G13, 3 min.

**A2-rev1 additions** (ADDENDUM §8 updated): G12 at 96 + 96 items (+≈ 0.4 h main, +≈ 8 min smoke), the dd block (≈ 1 h: 99 nulls on the read-out halves ≈ 30 min, hostile_abl exits ≈ 16 min, aftercare), capability (≈ 5 min), the hostile_abl calibration (≈ 5 min smoke). Main ≈ 8–9.5 h (≈ $20–24) at k = 8 everywhere, up to ≈ 1 h more if the k rule picks 12 or 16; smoke ≈ 2.2 h (≈ $5).

**A2-rev2** (ADDENDUM §8): main ≈ 9.8 h without the external arm at k = 8 everywhere, ≈ 10.8 h with it; ≈ 12.2 / 13.1 h if the rule picks k = 16 for base / refusal_full in every H-P block (other arms stay at k = 8); ≈ $25–33. Drivers of the change: capability 1000 + 300 items × 5 arms with 512-token GSM8K (+0.2 h), the inert block generating to EOS (estimated × 1.5 per sample), posctrl_add_2x; savings: 20 instead of 99 dd nulls (−0.2 h), k = 8 for non-H-P arms, a valence-only refusal_full Panel D when base fails specificity (≈ −1 h). Smoke ≈ 2.2 h (≈ $5–6).

Both runs cost more than the addendum's original §8 estimate (smoke $3, main 4–5 h). The main drivers:
- Panel D, at 4.8× Run A's conditions per session: both orders, 16 nulls in both arms and nulls at ±0.5 (§6.6–6.8);
- aftercare on every aversive context: 51,500 contexts, 31,000 of them under the 99 null arms.
