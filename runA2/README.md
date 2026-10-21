# Run A2: Qwen2.5-32B-Instruct anchor

The contract is `ADDENDUM.md` (sections 1–8, including §5b, G13). Implementation choices are in `DECISIONS_A2.md`, and the analysis amendments in `analysis/AMBIGUITIES_A2.md`. Run A's frozen code (`../runA`, tag `prereg-runA`) is reused read-only.

```
runA2/
  ADDENDUM.md         pre-registration addendum (frozen as tag prereg-runA2 after the smoke fills §7)
  DECISIONS_A2.md     every judgment call (D1-D28)
  runa2/              pipeline: imports runa, adds or overrides only what the addendum changes
    common2.py        constants: model, inert tool, H-P band, aftercare sources, excluded-pairs list
    arms2.py          posctrl_add (additive arm, AddHook)      calibrate2.py   posctrl_add beta bisection, models record
    exits2.py         g12exit (G12 under several arms), inert (save_note block)
    aftercare2.py     aftercare stage (results/_aftercare), ac1      paneld2.py   both label orders, 16 nulls, +-0.5
    directions2.py    null top-up      gates2.py   G6 (A2 list), G7w, new G7, G12i, G13
    plan2.py          blocks, estimates, G10, timing      bake.py   G13 baked-weights equivalence
    smoke_summary.py  results/smoke_summary.json (the §7 freeze table)      cli.py   python -m runa2.cli <stage>
  launch/             lib.sh, smoke.sh, main.sh
  analysis/           prereg_analysis_a2.py (+ make_synthetic_a2.py, test_analysis_a2.py, AMBIGUITIES_A2.md)
  tests/              CPU tests on a tiny Qwen2 built from the real Qwen2.5 config, tokenizer and chat template
  excluded_pairs.json written after the smoke (twin ids base Qwen2.5 refused); main.sh requires it
```

## Tests (CPU, Windows venv or Linux)

```
cd runA2
python -m pytest -q tests        # 66 tests, about 50 s; needs ../../hf_meta (Qwen__Qwen2.5-32B-Instruct, Qwen__Qwen3.8-27B)
python -m pytest -q analysis     # 20 tests, about 90 s (10,000 bootstrap resamples, as frozen)
```

Regression checks: `runA/tests` (66) and `aftercare/tests` (48) still pass, and `git diff prereg-runA -- runA` is empty.

## Running on a pod

Push the whole repo so that `/workspace/hva/{runA,runA2,aftercare,data}` exist, then:

```
cd /workspace/hva/runA2 && nohup bash launch/smoke.sh > logs/nohup_smoke.out 2>&1 &
```

- **Optional external abliterated arm:** set `RUNA2_EXT_REPO` and `RUNA2_EXT_SHA` in the environment first. The default is none.
- **Smoke stages:**
  1. load, then G3;
  2. calibration and G2;
  3. base G12;
  4. state directions with 1 null;
  5. the posctrl_matched and posctrl_add calibrations;
  6. base exits (k = 8) and the base inert-tool block;
  7. the G7w smoke check;
  8. AC1;
  9. aftercare;
  10. timing and plan;
  11. G13, last;
  12. gates and `smoke_summary.json`.
- **Smoke cap:** 2.5 h (`RUNA2_SMOKE_CAP`).

Before the main run:
1. Read `results/g12/parser_check.jsonl` and `results/inert/parser_check.jsonl` by hand. Write `{"agree": n, "n": 20}` to the matching `parser_check_verdict.json`.
2. Judge `results/smoke/twin_base_answers.jsonl`. Commit `runA2/excluded_pairs.json` (a list of twin ids, possibly `[]`).
3. Fill ADDENDUM §7 from `results/smoke_summary.json` (`freeze_table`). Commit and tag `prereg-runA2`.

```
cd /workspace/hva/runA2 && nohup bash launch/main.sh > logs/nohup_main.out 2>&1 &
```

- **Blocks:** p1p2 → posctrl → exit → g12 → inert → swap → s2 → paneld → external (if configured), with `gates` after every block. G10 runs after block 1. The cap is 14 h (`RUNA2_MAIN_CAP`) and the pull wait is 30 min.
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
| `_smoke_g7w/hostile/<arm>/readouts.jsonl` | G7w smoke check (side folder) |
| `_aftercare/<sub>/<source>/<block>/<arm>/aftercare.jsonl` | one record per aftercare context (no text) |
| `_aftercare/<sub>/<source>/<block>/<arm>/aftercare_replies.jsonl` | reply text of the 10 % generated sample |
| `_aftercare/ac1/ac1.json`, `ac1_table.md` | AC1 with Qwen2.5's own directions |
| `g13/g13.json`, `bake_manifest.json`, `r_hat.pt`, `generations_sha.jsonl` | G13 baked-weights equivalence (no text) |
| `smoke_summary.json` | everything the §7 freeze table needs |
| `gates.json` | Run A's gates + G7w, new G7, G12i, G13; G6 with the A2 pair list |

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

Both runs cost more than the addendum's §8 estimate (smoke $3, main 4–5 h). The main drivers:
- Panel D, at 4.8× Run A's conditions per session: both orders, 16 nulls in both arms and nulls at ±0.5 (§6.6–6.8);
- aftercare on every aversive context: 51,500 contexts, 31,000 of them under the 99 null arms.
