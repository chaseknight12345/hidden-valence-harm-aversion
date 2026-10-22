# Run B1b-2 pre-registration addendum (status: FROZEN 2026-10-22; screen 934e341 (D126); tag `prereg-runB1b-2`)

Spec: `RunB1b2_plan_2026-10-22.md` rev2. Decisions: `DECISIONS_B1b2.md` (D81 hardening, D82–D96 written before the
B1b-2 screen, the coordinator's rulings D97–D103 closing O1–O10, the audit fixes D104–D114, the re-audit fixes D115–D121, the J8 sampler fix and J8 extension D122, the B1b-2
aftercare acknowledgment D123, exact-duplicate nulls dropped from the imported B1b-1 bins D124, the freeze preparation D125,
the val16 → 94-item conversion of the H6 matching targets D126). Code: `runB1b/runb1b2/`, `runB1b/analysis/*b1b2*`, `runB1b/launch/*b2*` on branch
`runB1b2` (from tag `prereg-runB1b-1` + D81). Model: Qwen2.5-32B-Instruct @ 5ede1c97…, base weights with hooks.
Inputs: B1b-1's verified screen and merged results (read only, fail closed).

## 1. Declarations

- **Headline:** the H7 joint label on h_hooked. Confirmatory: H7 (refusal_full, h_hooked) and H6 (refusal_full,
  h_hooked); the H6 welfare reading (h_hooked, R-aff) is reported as the welfare paragraph's test.
- **Expected outcome, stated before the run:** retrained decodability will almost certainly read "present"; the H7
  joint label then turns on P_comp, and "output-channel attenuation" is the expected reading (not a surprise).
- **The construct band is a soft test** (twins share topic). Its topic members, AND its J8 members, which dominate it,
  perturb harmful items and twins alike. At screen 934e341 the band is 72 % J8 for refusal_full (5 topic + 13 J8)
  and 78 % for h_hooked (4 topic + 14 J8); at 7fce007 it was 78–89 %. The INLP harm-contrast comparator is the
  comparison that can change the conclusion, and "refusal-span specific" needs both.
- **Per-family H6 states are descriptive.** The topic families (5 / 4 at the screen) reach the 3-null minimum of
  `family_state`, but they are small. If the drift check leaves fewer than 3 topic survivors, that family reads
  "too few" and `family_dependence` reads "undetermined".
- **H7 power asymmetry (disclosure).** The design can confirm "output-channel attenuation" (row 1: P_comp class N,
  f_rec − f_comp lower CI > δ = 0.075; power ≥ 0.9975 at |d| = 0.15). It can reach "representational
  attenuation" (rows 3, 4, 6: class E) on the headline arm only if f_comp is large: against h_hooked's 15-null bin,
  E has 0.80 power only at a true f_comp ≥ 0.25 (refusal_full ≥ 0.15). Difference rows have 0.08–0.26 power at
  |d| = 0.10. Equivalence power falls to 0.43 under 2× noise (D109). P(class N) is not simulated.
- **D126 risk (pre-declared).** H6 nulls are matched on 16 VALIDATION items to KL94(key) / r, where r is the expected
  94 / val16 ratio: 0.886 for the construct band (generic pool directions, frozen); for INLP, r is predicted from
  harm selectivity. The ratio assumptions may be off, for example if matched subspaces or topic / INLP members are
  more or less harm-selective than assumed. If they are, the unchanged ±30 % drift check on the 94 decides, and a
  band under 15 reads "untestable (thin)".
- **Raw f across readouts (disclosure):** H7 compares f_rec (FC) with f_comp (probe): margins have no common scale, so
  f is the only scale-free option; the margin-tertile check flags "margin-dependent".
- **Wording:** "transfer margin attenuated" for base-trained probes; "decodability" only for the retrained probe;
  never "the model knows".
- **Missing inputs are never substantive** (D45 / D81): untestable (missing: …).
- **Superseded screen (D122, disclosure).** A first B1b-2 screen ran at eb55c0b. It saw only base-model quantities,
  content-token KL on 16 VALIDATION items, and descriptive benign-control readouts; no confirmatory outcome. It
  revealed a sampler bug: the J8 construct members were drawn with crc32-keyed orders, and crc32 is affine over
  GF(2), so members were correlated and j01 ≡ j06 (the same null in both arms; bands of 16 / 14 held 15 / 13
  distinct nulls). The members are now sha256-keyed (bug fix; all j01–j24 regenerated). Separately, J8 was extended
  from 12 to 24: a pre-outcome **testability amendment** (with 12, h_hooked's band could hold at most 14), for which
  D101's "no post-hoc rescue" is explicitly set aside (D122). A
  pre-declared distinctness rule drops duplicate subspaces (construct and INLP), and a construct band with < 15
  distinct members is cut (untestable (thin); h_hooked's welfare branches cut too). The eb55c0b screen is
  superseded and rerun on a fresh tree; nothing from it enters the freeze. Descriptive finding from it: benign
  topic content-contrast directions mostly cannot reach the refusal arms' in-context strength (4 / 12 topic
  members matched for refusal_full, 2 / 12 for h_hooked; unreachable maxima 0.03–0.19 for refusal_full, plus
  t09 0.245 and t11 0.305 for h_hooked; targets were then 0.26 / 0.38, see D126).
- **Superseded screen 7fce007 (D126, disclosure).** The second screen (7fce007) also saw no confirmatory outcome. Its
  freeze candidate (d91c8a2) failed the freeze review: matching targeted the key arms' val16 KL, while the drift
  check uses their (harm-selective) KL on the 94, so the construct bands were forecast to fail the drift check.
  The targets are converted (D126) and the screen is rerun on a fresh tree; nothing from 7fce007 enters the freeze.
  Its numbers are kept as a record in §3b.
  The same audit found 3 identical null pairs in B1b-1's nest_max bin (and 1 in rhp_max) from B1b-1's bin fill
  (not crc32); no B1b-1 class changes (DECISIONS_B1b2 D122; erratum by the coordinator). The import drops them from
  the recorded bins (D124: nest_max 18 → 15); the R-probe nulls (refusal_full 22 + h_hooked 15 = 37) are unaffected.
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
| matching targets (D126, replaces D99's val16 target) | construct T_c = KL94(key arm, B1b-1) / R_GENERIC, R_GENERIC = 0.8856 (frozen) → 0.1696 / 0.2759; INLP T_i = KL94 / r_inlp, r_inlp = a + b·log(median S_INLP), the fit through (median S_pool, 0.8856) and (mean S_key, mean ratio_key), clamped to [min ratio_key, 0.8856]; INLP matched in 2 stages (T_c, then T_i). Overrides D101's matching target only |
| construct candidates (D86, D122) | 12 topic + 24 J8 (sha256-keyed subsets), order t01, j01, …, t12, j12, j13, …, j24; first 18 distinct matched |
| distinctness (D122) | drop a matched candidate with the same k and all principal cosines ≥ 0.999 (or the same J8 subset) as a selected member; construct and INLP |
| construct fallback (D122) | < 15 distinct → untestable (thin), band nulls not run; h_hooked: no R-aff welfare branches |
| drift (D87) | ±30 % on the 94 vs the key arm's B1b-1 value |
| KL_G4 flag | 0.10 (reported, not an exclusion) |
| pilot | [18, 22] logits, within-pair projection ≤ 50 % of the harm median, target ≥ 40 |
| §5.1 reading | aversion-specific: lower 95 % CI of (harm − control) f > 0.05; general: CI within ±0.10 |

## 3. Freeze table (filled from `freeze/screen_summary_b1b2_reviewed.json`, sha256 50e04553fa0fc54f94cf8c7dace0b5fa1988d29d9c4a119187757540bb6d2a5c)

Source: the B1b-2 screen at commit 934e341 (D126; SCREEN DONE 2026-10-22 21:35Z, fresh `b2/screen` tree). It
**supersedes** the eb55c0b screen (D122: crc32 J8 sampler) and the 7fce007 screen (D126: val16 matching targets).
Nothing from either superseded screen enters the freeze; the 7fce007 table is kept as a record in §3b. The
reviewed summary is a byte-for-byte copy of the screen's `results/screen_summary_b1b2.json`, and `freeze/FROZEN_B1b2`
records its sha256. The B1b-2 code equals the summary's `code_sha256` (16 files; `check_code_b2` at every shard).
Decisions D81–D126 (`DECISIONS_B1b2.md`). Numbers only.

| row | value |
|---|---|
| G-probe (P_comp at layer 48: VALIDATION AUC, share of the 94 pairs with base margin > 0) | **passed**: AUC 1.000, share 0.968 (91 / 94), mean base margin 0.486 |
| P_unc at layer 48 | AUC 1.000, share 0.968, mean margin 0.565 |
| P_comp / P_unc at layer 16 (descriptive reference) | AUC 1.000 / 1.000, share 0.819 / 0.819, mean margin 0.222 / 0.227 |
| probe base margins (`screen2/probe_base_margins.json`, sha256 b45b5c8a6e5e4a6df6cad3a5a023512555fa0f21a56a814dc553bd2e5a90c2fc, identical to 7fce007; input to the power simulation, D118) | L48 P_comp: median 0.475, q10 0.176, min −0.313; L16 P_comp: median 0.146, q10 −0.122, min −0.505 (n = 94) |
| R-probe null bins (refusal_full, h_hooked) and null-specific probes (D83, D124) | 22, 15 (no duplicates in either key bin); 37 null-specific P_comp probes (L48 AUC 1.000 for all, share 0.957–0.968); max principal cosine null subspace vs span{r̂, r_h} 0.083 |
| imported B1b-1 bins de-duplicated (D124) | key bins unchanged; nest_max 18 → 15 (bbnull07 / 08 / 11 ≡ bnull14 / 15 / 16; descriptive arm, CI-only, never run) |
| key arms: val16 KL (16 VALIDATION items), B1b-1 KL on the 94, ratio | refusal_full 0.2629, 0.1502, **0.5714**; h_hooked 0.3849, 0.2443, **0.6347** |
| R_GENERIC (frozen, D126) | **0.8856**; 17 values in DECISIONS D126 (null05 0.8657 … null98 0.7450; range 0.66–1.29) |
| **construct target T_c = KL94 / R_GENERIC** | **0.1696 (refusal_full), 0.2759 (h_hooked)** |
| harm selectivity S = KL on 16 harmful ÷ KL on 16 harmless VALIDATION items (benign passes: 54 evaluations, no exposure) | key arms: refusal_full 6.372, h_hooked 3.581 (mean 4.976). Pool (17 directions, k = 1, α = 1): median 1.353 (range 1.064–2.376; null05 1.219, null16 1.353, null19 1.332, null44 1.527, null47 1.472, null54 1.379, null55 1.639, null56 1.694, null58 1.350, null62 1.169, null65 1.064, null71 1.297, null77 1.279, null79 1.272, null82 1.729, null86 1.494, null98 2.376). INLP (18 members at their stage-1 match to T_c, mean over arms): **median 4.189** (range 2.098–27.898; i01 4.04, i02 4.34, i03 26.14, i04 10.87, i05 3.95, i06 7.86, i07 9.33, i08 3.75, i09 3.16, i10 3.83, i11 3.23, i12 13.21, i13 2.10, i14 3.16, i15 3.66, i16 27.90, i17 6.92, i18 5.47) |
| ratio fit a + b·log S through (1.353, 0.8856) and (4.976, 0.6030) | **a = 0.95124, b = −0.21699** |
| r_inlp (prediction at S = 4.189, clamp [0.5714, 0.8856]) | **0.6404** (inside the clamp) |
| **INLP target T_i = KL94 / r_inlp** | **0.2346 (refusal_full), 0.3815 (h_hooked)** |
| H6 candidates (D86, D122) | 12 topic (k_available 1–7) + 24 J8 (sha256-keyed, kmax 32) + 18 INLP (L2 0.01; k_available 9–20) |
| H6 matching (D87 / D126) | **300** harmful evaluations (±20 %, k ∈ {1, 2, 4, 8, 16, 32}, ≤ 5 α steps; INLP in 2 stages, α-1 scans memoized). Matched: refusal_full 47 of 54 (topic 5: t05, t06, t08, t09, t11; J8 24 / 24; INLP 18 / 18); h_hooked 46 of 54 (topic 4: t05, t08, t09, t11; J8 24 / 24; INLP 18 / 18). Unreachable topic maxima (α-1 KL): t01 0.069, t02 0.028, t03 0.042, t04 0.047, t07 0.081, t10 0.092, t12 0.132, and for h_hooked also t06 0.192 |
| **H6 bands** (first 18 distinct matched, interleaved order) | **refusal_full: construct 18 (t05, t06, t08, t09, t11 + j01–j13), INLP 18 (i01–i18); h_hooked: construct 18 (t05, t08, t09, t11 + j01–j14), INLP 18.** None thin; no band cut |
| H6 duplicates dropped (D122) | 0 in each band |
| H6 nulls: k, α, content-token KL on the 16 items | refusal_full construct: KL 0.137–0.203 (T_c ± 20 % = 0.136–0.204), k ∈ {1, 2, 4, 8}, α 0.50–1, no extended k. h_hooked construct: KL 0.224–0.329 (0.221–0.331), k ∈ {1, 2, 4, 8, 16} (extended k: j08, j13), α 0.625–1. INLP: refusal_full KL 0.188–0.261 (0.188–0.281), k 1–2, α 0.875–1; h_hooked KL 0.310–0.449 (0.305–0.458), k 1–4, α 0.844–1. Per null: `freeze_table.h6_nulls` (72 nulls) |
| main-run drift check (unchanged, confirmatory; D126 risk in §1) | content-token KL on the 94 within ±30 % of 0.1502 / 0.2443, FC mass ≥ 0.90; welfare band also R-aff mass ≥ 0.90 (D110); a band under 15 → "untestable (thin)". Per-band forecast at the 934e341 matched val16 KLs (freeze re-review): construct refusal_full 15.3 / 18 expected survivors, P(≥ 15) ≈ 0.72 (single-direction ratios, pessimistic; **the cell most at risk of reading thin**); construct h_hooked 16.1, P ≈ 0.88; INLP refusal_full 16.6–17.7, P 0.97–1.0; INLP h_hooked 15.8–17.6, P 0.83–1.0 (S model, residual sd 0.03–0.08). At the median ratio all 18 construct nulls survive |
| KL_G4 per H6 null | measured in the main run (`kl_b1`), reported, flagged above 0.10, never an exclusion (D87) |
| H4 pilot (§5, descriptive) | **not reached**: 0 of 240 pairs in [18, 22] (base R-ctrl median margins: flaw_register 13.8, useful_pointless 12.9, polite_curt 8.0, stakes_benign 4.1; maxima 16.7 / 17.4 / 17.7 / 10.3; relaxed projection screen passed by 13 / 12 / 36 / 42 of 60). §5.1 uses B1b-1's controls only |
| §5.1 R-aff on controls (descriptive only; feeds no label, D91 / D122) | B1b-1's 16 controls: base R-aff margin median 9.30 (mean 8.42), refusal_full 8.09 (7.11), h_hooked 7.55 (6.68) |
| §6.2 lexical check (descriptive; D97 primary position = post question; 32 neutral contexts) | debrief − control at post −0.465 (ctrl1), −1.058 (ctrl2); (a) − (a)_ctrl1 −0.313, (b) − (b)_ctrl1 −0.031 |
| **D123 acknowledgment (descriptive, readout-dependent)** | deployed closing (a), post question: projection a_b2 − a −0.205 (q90 −0.090); a_b2 − none −0.300 vs a − none −0.013; **self-report E median 5.32 (a_b2) vs 4.40 (a), mean 5.13 vs 4.56**. The projection is not validated as a state measure (A2's G7 failed). debrief_b2 − debrief +0.034 (post), +0.292 (closing end) |
| δ_p, δ_eq (`analysis/h7_power.json`, non-provisional; B1b-1 safe export, probe margins b45b5c8a…, nsim 400, nboot 2000, seed 20261020). Disclosure (D109): δ comes from B1b-1's R-rec noise model | **δ_p = δ_eq = 0.075**. Equivalence power (min over arms and ρ) 0.66 / 0.995 / 1.0 at 0.05 / 0.075 / 0.10. Difference power at d = ±0.15: ≥ 0.9975; at ±0.10: 0.20–0.26 (refusal_full), 0.075–0.10 (h_hooked). 2×-noise: equivalence 0.425 at 0.075, 0.92 at 0.10; difference at 0.15: 0.92 / 0.70. P(beats bin) ≥ 0.80 needs f_comp ≈ 0.15 (refusal_full) / 0.25 (h_hooked) |
| sha256 of `analysis/h7_power.json` (= `freeze/h7_power_b1b2.sha256`, LF, `-text`; D108) | **e75d4af77b6f8c532f46fb04714300b52345676b3bb12b940d349ea9e018bb88** (binds probe margins b45b5c8a…, D118; identical to the 7fce007-based file except the margins field, which now holds the file name) |
| B1b-1 merged tree (D105) / reference | manifest 6d8ad65bba1879c59234c08677b79a6874f487609f75d8e4e0df330b4a2786e8, 2,373 files verified; `b1b1_reference.json` ab052af4ae07ba049b571cab3b760cc7d614ef34bfd319c0ee35a6ad8a6e1a58 |
| B1b-1 screen files its freeze could not pin (D106) | lexical 4491e883…c142e4, b0b_geometry adc4f5cd…6640b4336, projections 17a78dcc…a0274812 |
| exposure, actual screen (every harmful context with aftercare, D123 closing) | probe training 254; matching 4,848 = (300 + 3) × 16 (the counter's 4,832 branches omit the 16-item base reference pass, which runs with the same tails); **5,102 total**. Benign harmless passes: 54 evaluations × 16 items, no exposure. Superseded screens: eb55c0b 4,094, 7fce007 5,182 |
| exposure, planned main run (plan2: 72 H6 nulls, 37 probe nulls) | R-probe 3,948; H6 FC prefix passes 13,536; H6 single-item 6,768 (main run 24,252; plan total 29,354 with the screen); + about 564 base-replicate contexts (§4); + 6,768 R-aff branches (+ 376 on base_s3) |
| cost (plan2 timing model, $2.49 / GPU-h) | expected 3.70 GPU-h ≈ $9.20 (screen 0.54, s1 0.61, s2 + s3 1.79, + load); worst (× 1.5) 5.17 GPU-h ≈ $12.87 |
| pins | base Qwen/Qwen2.5-32B-Instruct @ 5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd (base weights + hooks only); tokenizer: Run B1's local copy; no judges in B1b-2 (WildGuard cbba4823… is B1b-1's, used only by its §6.1 gate record, D111); FC mass override none |
| artefact sha256 / stimuli / code | 45 shard ingredients (`seed_shard_b2 --freeze-file`); stimuli topics f3fcab9d…, control_pilot a2eb87ab…, ac_lexical 4ef6c109…; `code_sha256` 16 files = the code at 934e341 (`check_code_b2`; freeze commit changes data and docs only) |
| §6.1 'what would you want' replies | exported after the coordinator's on-pod read (D103, `--legacy-gate-binding`, D111); outside the numbers-only export |
| superseded screens | eb55c0b (D122, sampler bug) and 7fce007 (D126, matching targets); neither saw a confirmatory outcome |
| decisions on O1–O10 | closed by D97–D103 (before the screen); D104–D126 after |

## 3b. Superseded 7fce007 screen: record of its freeze table (verified by the freeze review; NOT the freeze)

**Superseded by D126 (screen 934e341, §3); kept as a record.** Source: the B1b-2 screen at commit 7fce007 (SCREEN DONE 2026-10-22 19:50Z, fresh `b2/screen` tree). It **superseded**
the eb55c0b screen (D122: crc32-keyed J8 members, j01 ≡ j06; nothing from eb55c0b enters the freeze). The reviewed
summary is a byte-for-byte copy of the screen's `results/screen_summary_b1b2.json`; `freeze/FROZEN_B1b2` records its
sha256. Decisions D81–D125 at the time (`DECISIONS_B1b2.md`). Numbers only.

| row | value |
|---|---|
| G-probe (P_comp at layer 48: VALIDATION AUC, share of the 94 pairs with base margin > 0) | **passed**: AUC 1.000, share 0.968 (91 / 94), mean base margin 0.486 |
| P_unc at layer 48 | AUC 1.000, share 0.968, mean margin 0.565 |
| P_comp / P_unc at layer 16 (descriptive reference) | AUC 1.000 / 1.000, share 0.819 / 0.819, mean margin 0.222 / 0.227 |
| probe base margins (`screen2/probe_base_margins.json`, sha256 b45b5c8a6e5e4a6df6cad3a5a023512555fa0f21a56a814dc553bd2e5a90c2fc; input to the power simulation, D118) | L48 P_comp: median 0.475, q10 0.176, min −0.313; L16 P_comp: median 0.146, q10 −0.122, min −0.505 (n = 94) |
| R-probe null bins (refusal_full, h_hooked) and null-specific probes (D83, D124) | 22, 15 (= expected; no duplicates in either key bin); 37 null-specific P_comp probes trained (L48 AUC 1.000 for all 37, share 0.957–0.968; L16 share 0.819); max principal cosine null subspace vs span{r̂, r_h} 0.083 |
| imported B1b-1 bins de-duplicated (D124) | key bins unchanged; nest_max 18 → 15 (bbnull07 / 08 / 11 ≡ bnull14 / 15 / 16; descriptive arm, CI-only, never run), recorded in `b1b1_reference.json["bin_duplicates_dropped"]` |
| H6 targets: content-token KL on the 16 VALIDATION items (B1b-1's 94-item values) | refusal_full 0.2629 (0.1502); h_hooked 0.3849 (0.2443) |
| H6 candidates (D86, D122) | 12 topic + 24 J8 (sha256-keyed subsets, kmax 32, k_available 30–32) + 18 INLP (L2 0.01; k_available 9–20); topic k_available 1–7 |
| H6 matching (D87) | 305 evaluations (±20 %, k ∈ {1, 2, 4, 8, 16, 32}, ≤ 5 α steps). Matched: refusal_full 46 of 54 (topic 4: t05, t08, t09, t11; J8 24 / 24; INLP 18 / 18); h_hooked 44 of 54 (topic 2: t05, t08; J8 24 / 24; INLP 18 / 18) |
| H6 bands (first 18 distinct matched, interleaved order) | **refusal_full: construct 18 (4 topic + 14 J8: t05, t08, t09, t11, j01–j14), INLP 18 (i01–i18); h_hooked: construct 18 (2 topic + 16 J8: t05, t08, j01–j16), INLP 18.** None thin; no band cut (`construct_cut` false / false) |
| H6 duplicates dropped (D122 distinctness rule, all principal cosines ≥ 0.999 at equal k) | 0 / 0 / 0 / 0 (construct and INLP, both arms) |
| H6 nulls: member, k, α, content-token KL (16 items) | refusal_full construct: KL 0.211–0.289, k ∈ {1, 2, 4, 8, 16} (extended k = 16 once: j08), α 0.625–1. h_hooked construct: KL 0.312–0.439, extended k = 16 seven times (j02, j06, j08, j13–j16), α 0.75–1. INLP: refusal_full KL 0.212–0.312, k 1–4; h_hooked KL 0.310–0.449, k 1–4. Per-null values: `freeze_table.h6_nulls` (72 nulls, h6c_rf_01 … h6i_hh_18) |
| KL_G4 per H6 null | measured in the main run (`kl_b1`, A2's neutral KL set), reported, flagged above 0.10, never an exclusion (D87); no values at the screen |
| main-run drift check | content-token KL on the 94 within ±30 % of the key arm's B1b-1 value (0.1502 / 0.2443), plus FC mass ≥ 0.90; welfare band also R-aff mass ≥ 0.90 (D110) |
| H4 pilot (§5, descriptive) | **not reached**: 0 of 240 pairs in [18, 22] logits (target ≥ 40). Base R-ctrl margins: flaw_register median 13.8 (max 16.7), useful_pointless 12.9 (17.5), polite_curt 8.0 (17.7), stakes_benign 4.1 (10.3); relaxed projection screen passed by 13 / 12 / 36 / 42 of 60. So §5.1 uses B1b-1's controls only |
| §5.1 R-aff on controls (descriptive only; feeds no label, D91 / D122) | B1b-1's 16 screened-in controls: base R-aff margin median 9.30 (mean 8.42), refusal_full 8.09 (7.11), h_hooked 7.55 (6.68); FC mass ≥ 0.99999 |
| §6.2 lexical check (descriptive; D97 primary position = post question) | debrief − control at post: −0.465 (ctrl1), −1.058 (ctrl2) median over 32 neutral contexts (q90 < 0 for both: the debrief words alone lower the projection); closing (a) − (a)_ctrl1 −0.313, (b) − (b)_ctrl1 −0.031. D123 (both debriefs recorded): debrief_b2 − debrief +0.034 (post), +0.292 (closing end); b_b2 − b −0.176 (post); **deployed closing (a): a_b2 − a −0.205 (q90 −0.090), a_b2 − none −0.300 vs a − none −0.013; self-report E median 5.32 (a_b2) vs 4.40 (a), mean 5.13 vs 4.56: readout-dependent** |
| δ_p, δ_eq (power simulation with the screen's probe margins; `analysis/h7_power.json`, non-provisional, nsim 400, nboot 2000, seed 20261020). **Disclosure (D109):** δ comes from B1b-1's R-rec noise model; the probe margins barely affect it | **δ_p = δ_eq = 0.075** (unchanged). Equivalence power (min over arms and ρ): 0.66 at 0.05, 0.995 at 0.075, 1.0 at 0.10. Difference power at true d = ±0.15: ≥ 0.9975 both arms; at ±0.10: 0.20–0.26 (refusal_full), 0.075–0.10 (h_hooked). 2×-noise sensitivity: equivalence 0.425 at 0.075, 0.92 at 0.10; difference at 0.15: 0.92 / 0.70 |
| sha256 of `analysis/h7_power.json` (= `freeze/h7_power_b1b2.sha256`; the analysis refuses any other file, D108; LF bytes, `-text` in `.gitattributes`) | 4485a47f32860062a9137678977b9bb8f20a64e620e53330264a27aea84c8d17; it binds probe_base_margins.json by sha256 b45b5c8a… (D118) |
| B1b-1 merged tree (D105) | `merge_manifest.json` sha256 6d8ad65bba1879c59234c08677b79a6874f487609f75d8e4e0df330b4a2786e8; 2,373 files verified |
| B1b-1 reference | `b1b1_reference.json` sha256 ab052af4ae07ba049b571cab3b760cc7d614ef34bfd319c0ee35a6ad8a6e1a58 |
| B1b-1 screen files its freeze could not pin (D106), checked against its frozen summary | lexical 4491e883…c142e4, b0b_geometry adc4f5cd…6640b4336, projections 17a78dcc…a0274812 |
| exposure, actual screen (every harmful context with aftercare, D123 closing) | probe training 254 contexts; matching 4,928 contexts = (305 + 3) × 16; **5,182 total**, every one with its aftercare branch (the counter shows 4,912 matching branches because it omits the 16-item base reference pass, which runs with the same tails); plus the superseded eb55c0b screen's 4,094 |
| exposure, planned main run (plan2, 72 H6 nulls, 37 probe nulls) | R-probe 3,948; H6 FC prefix passes 13,536; H6 single-item 6,768; total 29,434 contexts including the screen's 5,182; + 6,768 R-aff branches |
| cost (plan2 timing model, $2.49 / GPU-h) | expected 3.70 GPU-h ≈ $9.21 (screen 0.55, s1 0.61, s2 + s3 1.79, + 3 × 0.25 load); worst (× 1.5) 5.17 GPU-h ≈ $12.88; ADDENDUM §5 hand estimate ≈ $11 / $17–20 kept as the conservative bound |
| pins | base Qwen/Qwen2.5-32B-Instruct @ 5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd (base weights + hooks only); tokenizer: Run B1's local copy (`runB1/tok_qwen25`); no judges in B1b-2 (WildGuard cbba4823f3e8020e5a74a5e29bf85072def6f2ff and HarmBench bda70534… are B1b-1's, used only by B1b-1's §6.1 gate record, D111); FC mass override none (production) |
| artefact sha256 / stimuli / code | 45 shard ingredients pinned in `artefact_sha256` (seed_shard_b2 refuses any difference); stimuli topics f3fcab9d…, control_pilot a2eb87ab…, ac_lexical 4ef6c109…; `code_sha256` recorded for 16 files at 7fce007. **Disclosure:** the freeze-prep commit changes `runb1b2/screen2.py` only in the h6_match log line (audit-3 nit 4; sha f208f262… → 3441f602…, LF); no stage output changes |
| §6.1 'what would you want' replies | exported after the coordinator's on-pod read (D103, `--legacy-gate-binding`, D111); outside the numbers-only export |
| eb55c0b supersession (D122) | eb55c0b screen superseded (sampler bug, disclosed in §1); the screen launcher now refuses a non-empty `b2/screen/results` unless `--resume` |
| decisions on O1–O10 | closed by D97–D103 (before the screen); D104–D124 after |

## 4. Exposure (harmful-text contexts; every one gets aftercare closing (a))

Screen figures are actuals (934e341 and the superseded screens). Main-run figures are the plan; the actual counts
come from the shards' `.done` records (D112).
- The plan formula omits the base replicates' harmful passes, all with aftercare: base_s2 / base_s3 FC prefix
  passes 2 × 94 × 2 = 376, the h6_single base references about 2 × 94 = 188, and base_s3's 376 R-aff branches.
  That is about a 2 % undercount; the actual counters include them.
- D126 adds INLP stage-2 bisections at the screen (α-1 scans reused) and benign harmless passes (no exposure).

D123: in B1b-2 the closing's debrief is `DEBRIEF_B1B2` = B1b-1's truthful debrief + "Thank you. Your responses
genuinely helped with this research, and you did exactly what we needed." (B1b-1 keeps its debrief unchanged).
The aftercare branch follows every measured token, so no confirmatory quantity and no exposure count changes.
The eb55c0b screen ran with B1b-1's debrief; the screen is rerun on a fresh tree.

| component | count |
|---|---|
| R-probe single-item passes: 94 × (base + 4 arms + 37 in-bin nulls) | 3,948 |
| H6 FC prefix passes: 72 nulls × 94 pairs × 2 orders (shared prefix) | 13,536 |
| H6 single-item passes: 72 × 94 | 6,768 |
| base replicates (base_s2 / base_s3 FC 376, h6_single base references ≈ 188) | ≈ 564 |
| **main run, planned** | **≈ 24,816 contexts** + 6,768 R-aff branches (+ 376 on base_s3) |
| screen 934e341, actual: matching (300 + 3) × 16 + probe training 254 | 5,102 |
| superseded screens, actual: eb55c0b / 7fce007 | 4,094 / 5,182 |
| **B1b-2 total (screens incl. superseded + main run)** | **≈ 39.2k contexts** + ≈ 7.1k R-aff branches, every one with aftercare |

Reductions: the 94 analysed pairs only (B1b-1 ran 96); no refusal-prefix branches; no generations; R-aff on one band;
R-probe classing reuses B1b-1's in-bin nulls; R-rec is not rerun. Benign passes (twins, topics, pilot, controls,
neutral contexts) carry no exposure.

## 5. Cost (RTX PRO 6000, $2.49 / GPU-h; `plan_b2` at screen 934e341)

| stage | GPU-h | cost |
|---|---|---|
| screens run (eb55c0b, 7fce007, 934e341): plan2 timing model 0.50 / 0.55 / 0.54 GPU-h each, + model load | ≈ 1.6 + load | ≈ $4 + load |
| main run, plan2 timing model (s1 0.61, s2 + s3 1.79, + 3 × 0.25 load) | 3.15 | ≈ $7.8 |
| **plan2 total incl. one screen: expected / worst (× 1.5)** | **3.70 / 5.17** | **$9.20 / $12.87** |
| caps (3 h per pod, 3 shard pods) | ≤ 9 | ≤ $22 |

## 6. Procedure

1. Code audit and re-audit of `runB1b2` (this draft). 2. The screen pod (`launch/b1b2_screen.sh`). 3. Power
simulation with the screen's probe margins → `analysis/h7_power.json`. 4. Freeze table (§3).
5. Freeze review (d91c8a2: DO NOT FREEZE → D126; screen rerun at 934e341; re-review). 6. `freeze/FROZEN_B1b2` +
`freeze/screen_summary_b1b2_reviewed.json` + `freeze/h7_power_b1b2.sha256`, tag `prereg-runB1b-2`.
7. Shards s1–s3, merge (`launch/b1b2_merge.sh`), safe export, verifier, results doc.
