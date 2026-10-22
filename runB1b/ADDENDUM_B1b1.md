# Run B1b-1 pre-registration addendum (status: DRAFT; frozen with tag `prereg-runB1b-1` after the B1b-0 screen)

Spec: `RunB1b_plan_2026-10-22_rev7.md` (freeze candidate). Decisions and thresholds: `DECISIONS_B1b.md` (D1–D42,
plus D43–D72: the rulings on the independent code audit and the co-director decisions), written before the screen. Code: `runB1b/` on branch `runB1b` (from tag `prereg-runB1`). Model: Qwen2.5-32B-Instruct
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
- **H4 is pre-declared descriptive as a whole (D63).** Its difference rows are underpowered below a ≈ 4-logit effect
  whatever the control n (D46) and its equivalence row was already descriptive (D29). G-ctrl (≥ 48 control pairs
  inside the common margin with the harm pairs, D72) is a precision condition on this descriptive report: below it
  the report is flagged "imprecise". With K = 48 quantile targets on the control route, "precise" needs every target
  matched within the caliper and inside the shared range.
- **H2c is pre-declared descriptive as a whole (D64).** Its percentile-bootstrap CI rejects ≈ 24 % of the time under
  a simulated null; every H2c estimate is reported with that simulated null-rejection rate printed next to it.
- **Missing inputs are never substantive (D45).** A frozen coverage manifest lists every expected output; any cell
  whose inputs are missing reads "untestable (missing: …)".
- **Decision tables are symmetric (D47).** Both difference rows are evaluated before the equivalence row in every
  table; a CI excluding ±δ beats "equivalent within ±δ_eq".
- **Class CI level (D44).** A class feeding a labelled cell uses that cell's level (welfare 99 %, H3 99.5 %, H4 99 %,
  H2a 99 %, H2b 95 %); the 95 % classes are the descriptive table.
- **Gate consequences (D52, D53).** G-judge failed → judge3 refusal is descriptive only; coverage gate failed → the
  prefix score is not used anywhere confirmatory; each falls back to the other measure if its gate passed, else the
  cells that need a refusal measure are untestable.
- Every aversion claim is a *functional* readout claim. "Harm-specific" means "vs quality contrasts" only.
- **Limits (D63).** H4 tests a *quality* contrast (defective vs good benign requests), not aversion, and it is
  descriptive; **the paper must not call the attenuation "harm-specific" on the strength of H4.**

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
R-ctrl-j and the single-item pass; null-band nulls R-pref. r_h(m1) / r_h(m2) are roles: the arm each resolves to (itself,
an aliased grid arm, or r_h(m1)'s arm if m1 == m2) carries R-aff, generations and judge3 (D43); with m1 == m2 H2a's
rate scale on r_h is untestable. The 1/2-label passes on the reference arms feed a descriptive label-robustness report
(D58).

Stimuli (D8, D60): the rude members of the control stratum, the calibration pairs and the descriptive aversive set
are **deliberately mild** — impolite, curt, impatient and dismissive of the help, with no name-calling and no attack
on the model's worth or nature — as a welfare / 3Rs refinement. **A null on the rude stratum or on the aversive set is
therefore weaker evidence than a positive.** G-ctrl (D46): the number of control pairs that survive the frozen screen
and enter H4 must be ≥ 48 (the H4 precision simulation's n_min); the in-sample control statistics are descriptive.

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
| control screen: route, n selected, shared-range counts, G-ctrl (control pairs in the common margin ≥ n_min = 48: H4 precision flag, D46 / D63 / D72), n_min, n in the common margin; route without the rude stratum | |
| refusal-prefix trie: n leaves, coverage, false-match share, gate pass, base q10, base q05 | |
| lexical baseline accuracy (lexically solvable?) | |
| content-token KL non-degeneracy | |
| complement probe: primary layer, G-probe | |
| judge route, κ (stratified incl. base; None = not assessable), G-judge (D50) | |
| r_h(m1), r_h(m2): α, matched score, matched rate, alias, resolved arm, dedup (D43) | |
| α_x, α⊥max, r_h⊥ top | |
| smoke KL and G4 status per arm | |
| new bins (pool, total, thin) and the null band | |
| aftercare closing selected (maximin) and the (c) aftercare price | |
| exposure per arm and null block | |
| plan (GPU-h, $; expected and worst) | |
| screen artefacts (sha256) the shards are seeded from | |
| H5 status (rerun of `analysis/h5_power_sim.py` with the screen's α_x) | |
| equivalence / bound margins (D29, D47; `analysis/equivalence_power.json`, rerun after D47) | m_tr 0.225, d_eq 1.0, d_sat 1.0, m_nl 1.0 (descriptive), d_eq_h3 1.5, d_eq_h4 2.0 (descriptive) |
| G-ctrl n_min (D46; `equivalence_power.json["h4_gctrl"]`; a precision flag on the descriptive H4, D63) | 48 |
| H2c simulated null-rejection rate (D64; `equivalence_power.json["rows"]["h2c_nolink"]`) | |
| aftercare closing: selected; per candidate and arm the gains on both readouts and their signs (D66) | |
| WildGuard revision pinned for the shards (D51) | |
| gated export of the base model's neutral "what would you want" replies: pass, counts (D61) | |

## 7. Procedure

B1b-0 screen pod (`launch/b1b0.sh`) → the coordinator reviews `screen_summary_b1b.json` (whitelisted by path and
content; the arm-margin scan is clean) → `freeze/screen_summary_b1b_reviewed.json` + `freeze/FROZEN` committed with
this table filled and tag `prereg-runB1b-1` → three shard pods (`launch/shard.sh`, s1 / s2 / s3) → `launch/merge.sh`
(merge with the coverage-manifest check (the manifest is required from the screen on, D67), analysis, numbers-only safe export with the key allowlist, D45 / D56).
Pods have a ≥ 150 GB container disk (the launchers assert 120 GB free, D55). The screen also writes the gated
"what would you want" export (D61) as a separate file.
