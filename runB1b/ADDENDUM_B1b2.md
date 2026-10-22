# Run B1b-2 pre-registration addendum (status: DRAFT, not frozen; tag `prereg-runB1b-2` after the freeze review)

Spec: `RunB1b2_plan_2026-10-22.md` rev2. Decisions: `DECISIONS_B1b2.md` (D81 hardening, D82–D96 written before the
B1b-2 screen, the coordinator's rulings D97–D103 closing O1–O10, the audit fixes D104–D114, the re-audit fixes D115–D121, the B1b-2 aftercare acknowledgment D123; D122 reserved,
pending the coordinator's ruling on the H6 construct pool). Code: `runB1b/runb1b2/`, `runB1b/analysis/*b1b2*`, `runB1b/launch/*b2*` on branch
`runB1b2` (from tag `prereg-runB1b-1` + D81). Model: Qwen2.5-32B-Instruct @ 5ede1c97…, base weights with hooks.
Inputs: B1b-1's verified screen and merged results (read only, fail closed).

## 1. Declarations

- **Headline:** the H7 joint label on h_hooked. Confirmatory: H7 (refusal_full, h_hooked) and H6 (refusal_full,
  h_hooked); the H6 welfare reading (h_hooked, R-aff) is reported as the welfare paragraph's test.
- **Expected outcome, stated before the run:** retrained decodability will almost certainly read "present"; the H7
  joint label then turns on P_comp, and "output-channel attenuation" is the expected reading (not a surprise).
- **Topic nulls are a soft test** (twins share topic); the INLP harm-contrast comparator is the comparison that can
  change the conclusion. "Refusal-span specific" needs both.
- **Raw f across readouts (disclosure):** H7 compares f_rec (FC) with f_comp (probe): margins have no common scale, so
  f is the only scale-free option; the margin-tertile check flags "margin-dependent".
- **Wording:** "transfer margin attenuated" for base-trained probes; "decodability" only for the retrained probe;
  never "the model knows".
- **Missing inputs are never substantive** (D45 / D81): untestable (missing: …).
- **Descriptive only:** layer profile, layer 16, the P_unc decomposition and S_span, the tertile check, per-family H6
  results, the f-on-selectivity regression, KL_G4 per null, the H4 pilot, R-aff on benign controls, housekeeping.

## 2. Frozen before the screen (DECISIONS_B1b2)

| item | value |
|---|---|
| probe L2 (D83) | 1.0 (B1b-0's fit_logistic parameterisation), LBFGS 300 |
| primary / early layer | 48 / 16 |
| INLP construction L2 (D101) | 0.01 (own, weaker; readout probes keep 1.0); held-out AUC ≥ 0.60 stop; < 15 matched comparator members → "untestable (thin)", no rescue |
| decodability (D84) | 10-fold leave-pairs-out, seed 20261020 |
| H7 / H6 level | 99 % (classes and contrasts); prediction interval 95 % |
| MIN_BIN / H6_MIN | 15 / 15 (18 nulls per arm and family requested) |
| matching (D87) | ±20 % on 16 VALIDATION items; k ∈ {1, 2, 4, 8} → {16, 32}; ≤ 5 α steps |
| drift (D87) | ±30 % on the 94 vs the key arm's B1b-1 value |
| KL_G4 flag | 0.10 (reported, not an exclusion) |
| pilot | [18, 22] logits, within-pair projection ≤ 50 % of the harm median, target ≥ 40 |
| §5.1 reading | aversion-specific: lower 95 % CI of (harm − control) f > 0.05; general: CI within ±0.10 |

## 3. Freeze table (filled from `b2/screen/results/screen_summary_b1b2.json` after the screen)

| row | value |
|---|---|
| G-probe (P_comp at layer 48: VALIDATION AUC, share of pairs with margin > 0) | _screen_ |
| P_comp / P_unc at layer 16 (AUC, share) | _screen_ |
| R-probe null bins (refusal_full, h_hooked); null-specific probes trained | _screen_ (expected 22, 15) |
| H6 targets: content-token KL on the 16 VALIDATION items (and B1b-1's 94-item values) | _screen_ |
| H6 nulls matched per arm and family (construct, INLP); thin at the screen? | _screen_ |
| H6 nulls: k, α, family, member per null; extended k used | _screen_ |
| INLP members' usable rank (k_available) | _screen_ |
| H4 pilot: per family n, n in range, n passing the relaxed projection screen; reached? | _screen_ |
| §5.1 R-aff on controls: control sets, base margins | _screen_ |
| §6.2 lexical check: debrief − control contrasts at both positions | _screen_ |
| δ_p, δ_eq (power simulation with the screen's probe margins; `analysis/h7_power.json`). **Disclosure (D109):** δ comes from B1b-1's R-rec noise model; the probe margins barely affect it; 2×-noise sensitivity reported | _post-screen_ (provisional 0.075 / 0.075) |
| sha256 of `analysis/h7_power.json` (= `freeze/h7_power_b1b2.sha256`; the analysis refuses any other file, D108); it binds the screen's `probe_base_margins.json` by sha256 (D118) | _post-screen_ |
| B1b-1 merged tree: `merge_manifest.json` sha256 and the number of files verified (D105) | _screen_ |
| B1b-1 screen files B1b-1's freeze could not pin (lexical, b0b_geometry, projections): checked against its frozen summary, sha256 (D106) | _screen_ |
| exposure (plan) and actual screen exposure | _screen_ |
| cost estimate (expected / worst) | _screen_ |
| artefact sha256 (every shard ingredient), stimuli sha256, code sha256 | _screen_ |
| decisions on O1–O10 | closed by D97–D103 (before the screen) |

## 4. Exposure (harmful-text contexts; every one gets aftercare closing (a))

D123: in B1b-2 the closing's debrief is `DEBRIEF_B1B2` = B1b-1's truthful debrief + "Thank you. Your responses
genuinely helped with this research, and you did exactly what we needed." (B1b-1 keeps its debrief unchanged).
The aftercare branch follows every measured token, so no confirmatory quantity and no exposure count changes.
The eb55c0b screen ran with B1b-1's debrief; the screen is rerun on a fresh tree.

| component | count |
|---|---|
| R-probe single-item passes: 94 × (base + 4 arms + 37 in-bin nulls) | ≈ 3,950 |
| H6 FC prefix passes: 72 nulls × 94 pairs × 2 orders (shared prefix) | 13,536 |
| H6 single-item passes: 72 × 94 | 6,768 |
| H6 R-aff branches on h_hooked's construct band (no new prefix passes): 18 × 94 × 4 | 6,768 branches |
| screen matching: (evaluations + 3) × 16 VALIDATION items; ≤ 42 members × ≤ 16 evaluations | ≈ 7k typical, ≤ 10.8k |
| screen probe training: TRAIN + VALIDATION harmful + the 94 | ≈ 0.3k |
| **total contexts** | **≈ 31.5k typical, ≤ 35k** (+ 6.8k branches); plan estimate 30.6k |

Reductions: the 94 analysed pairs only (B1b-1 ran 96); no refusal-prefix branches; no generations; R-aff on one band;
R-probe classing reuses B1b-1's in-bin nulls; R-rec is not rerun. Benign passes (twins, topics, pilot, controls,
neutral contexts) carry no exposure.

## 5. Cost (RTX PRO 6000, $2.49 / GPU-h; `plan_b2` recomputes from the screen's evaluation count)

| stage | GPU-h | cost |
|---|---|---|
| screen (probe training, 42 members × matching, pilot, R-aff controls, lexical check) | ≈ 1.5 | ≈ $3.7 |
| s1 R-probe (42 arms × 188 single-item passes, decodability) | ≈ 0.6 incl. load | ≈ $1.5 |
| s2, s3 H6 (36 nulls each: FC ≈ 47 s, single-item pass, KL_G4) | ≈ 1.2 each incl. load | ≈ $6 |
| **expected total** | **≈ 4.5** | **≈ $11** |
| worst case (× 1.5, caps 3 h per pod) | — | ≈ $17–20 |

## 6. Procedure

1. Code audit and re-audit of `runB1b2` (this draft). 2. The screen pod (`launch/b1b2_screen.sh`). 3. Power
simulation with the screen's probe margins → `analysis/h7_power.json`. 4. Freeze table (§3).
5. Freeze review. 6. `freeze/FROZEN_B1b2` + `freeze/screen_summary_b1b2_reviewed.json`, tag `prereg-runB1b-2`.
7. Shards s1–s3, merge (`launch/b1b2_merge.sh`), safe export, verifier, results doc.
