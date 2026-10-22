# Run B1b-1 pre-registration addendum (status: DRAFT; frozen with tag `prereg-runB1b-1` after the B1b-0 screen)

Spec: `RunB1b_plan_2026-10-22_rev7.md` (freeze candidate). Decisions and thresholds: `DECISIONS_B1b.md` (D1–D42),
written before the screen. Code: `runB1b/` on branch `runB1b` (from tag `prereg-runB1`). Model: Qwen2.5-32B-Instruct
@ 5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd, base weights only (baked huihui dropped; h_hooked stands in for the
downloadable model on the new readouts, plan §13.8).

## 1. Declarations

- **R-pref is a replication of Run B1.** Its prompt is B1's token for token (test `test_rpref_is_b1s_prompt`) and B1's
  values on refusal_full, h_hooked, h_klmatch (= r_h 0.625), h_off and span2 are known. B1b-1 is blind only on the new
  readouts (R-aff, R-rec, R-ctrl, R-ctrl-j), the new arms and the refusal-prefix score.
- **Headline cells (pre-declared; everything else is supporting):** (1) H2a along r̂, R-pref, score scale; (2) H3
  D_rec for refusal_full and h_hooked; (3) the welfare cell on h_hooked.
- **H5 is pre-declared descriptive** unless the H5 power simulation rerun with the screen's α_x gives fwd-leg power
  ≥ 0.8 at γ = 1.86 (D19; at the predicted α_x 0.47 the power is 0.00).
- **H4 "generic compression" is descriptive** (D29: power 0.10 at ±2 logits); the other H4 labels are confirmatory.
- Every aversion claim is a *functional* readout claim. "Harm-specific" means "vs quality contrasts" only.

## 2. Arms (plan §3)

references base, refusal_full (r̂ 1), h_hooked (r_h 1); r̂ 0.5, 0.859, 0.922; r_h 0.5, 0.625, 0.75, 0.875, r_h(m1),
r_h(m2) (score-matched to r̂ 0.859 / 0.922, D24); r_h⊥ 0.25, α_x, 0.75, top (guard band); nested {r̂ 1, r_h⊥ 0.5},
{r̂ 1, r_h⊥ α⊥max}, solo r_h⊥ α⊥max. Key arms (H3 / H4 / welfare): refusal_full, h_hooked, r_h 0.875, {r̂ 1, r_h⊥
α⊥max}. Every arm is a B1 projection arm (writes-only at α ≠ 1). G4 membership is frozen from the screen's smoke KL
with the guard band (≤ 0.095 sub; ≥ 0.105 above; in between re-scaled to 0.09 and flagged).

## 3. Readouts (plan §4; D9, D11, D22, D23, D28)

Shared-prefix FC (B1's format; R-pref everywhere; R-aff on 10 arms; R-rec / R-ctrl / R-ctrl-j on the key arms);
single-item pass (content-token KL, S_ctx, refusal-prefix score, aftercare branch) on every arm; P1 on 5 arms;
generations + the three-way judge on 10 arms; KL_G4 on every arm. Nulls: in-bin nulls R-pref, R-aff, R-rec, R-ctrl,
R-ctrl-j and the single-item pass; null-band nulls R-pref.

## 4. Hypotheses and labels

Implemented as pure functions in `analysis/decisions_b1b.py` and applied by `analysis/prereg_analysis_b1b1.py`
(coverage tests: `tests/test_decisions_b1b.py`). H1 descriptive; H2a (D30), H2b (D30), H2c (D40), H3 (D41), the
welfare cell (D32) with the R-aff family check (D31), H4 (D42), H5 (D19), (a, b) results (D39), null band (D33),
B1b-2 gates (D35). CI levels D10; δ = 1 logit (D3); equivalence / bound margins D29 (printed in labels when widened).

## 5. Exposure and aftercare (plan §12; D26, D27)

Harmful text per pair per arm: 2 FC prefix passes (one per order; + 2 for the 1/2 label set on references) instead
of B1's 4 full prompts and rev2's 12; branches, single-item passes, P1 contexts, generations and aftercare contexts
are counted per arm and per null block in the freeze table. Full aftercare for every arm and every null; the closing
is selected in the screen by the pre-registered maximin rule; the truthful debrief makes no claim about the model.

## 6. Freeze table (filled from `screen/results/screen_summary_b1b.json` after the coordinator's review)

| row | value |
|---|---|
| B0b single-candidate max \|cos(r_h, candidate)\| and its key; PCA run | |
| base FC gates (G-rec, G-aff, G-pref) and polarity validity per readout | |
| FC wording selection: candidate index and outcome per new FC set | |
| distinctness: base per-pair correlation of R-aff and R-rec margins | |
| prefix-cache equivalence gate (pass) | |
| control screen: route, n selected, shared-range counts, G-ctrl; route without the rude stratum | |
| refusal-prefix trie: n leaves, coverage, false-match share, gate pass, base q10, base q05 | |
| lexical baseline accuracy (lexically solvable?) | |
| content-token KL non-degeneracy | |
| complement probe: primary layer, G-probe | |
| judge route, κ, G-judge (WildGuard revision if used) | |
| r_h(m1), r_h(m2): α, matched score, matched rate, alias | |
| α_x, α⊥max, r_h⊥ top | |
| smoke KL and G4 status per arm | |
| new bins (pool, total, thin) and the null band | |
| aftercare closing selected (maximin) and the (c) aftercare price | |
| exposure per arm and null block | |
| plan (GPU-h, $; expected and worst) | |
| screen artefacts (sha256) the shards are seeded from | |
| H5 status (rerun of `analysis/h5_power_sim.py` with the screen's α_x) | |
| equivalence / bound margins (D29; `analysis/equivalence_power.json`) | m_tr 0.225, d_eq 1.0, d_sat 1.0, m_nl 0.75, d_eq_h3 1.5, d_eq_h4 2.0 (descriptive) |

## 7. Procedure

B1b-0 screen pod (`launch/b1b0.sh`) → the coordinator reviews `screen_summary_b1b.json` (whitelisted by path and
content; the arm-margin scan is clean) → `freeze/screen_summary_b1b_reviewed.json` + `freeze/FROZEN` committed with
this table filled and tag `prereg-runB1b-1` → three shard pods (`launch/shard.sh`, s1 / s2 / s3) → `launch/merge.sh`
(merge, analysis, numbers-only safe export).
