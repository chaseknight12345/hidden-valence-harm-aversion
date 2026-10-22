# Run B1b-2 pre-registration addendum (status: FREEZE CANDIDATE; screen 7fce007; tag `prereg-runB1b-2` after the freeze review)

Spec: `RunB1b2_plan_2026-10-22.md` rev2. Decisions: `DECISIONS_B1b2.md` (D81 hardening, D82–D96 written before the
B1b-2 screen, the coordinator's rulings D97–D103 closing O1–O10, the audit fixes D104–D114, the re-audit fixes D115–D121, the pre-freeze J8 bug fix D122, the B1b-2 aftercare
acknowledgment D123, exact-duplicate nulls dropped from the imported B1b-1 bins D124). Code: `runB1b/runb1b2/`, `runB1b/analysis/*b1b2*`, `runB1b/launch/*b2*` on branch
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
- **Superseded screen (D122, disclosure).** A first B1b-2 screen ran at eb55c0b. It saw only base-model quantities,
  content-token KL on 16 VALIDATION items, and descriptive benign-control readouts; no confirmatory outcome. It
  revealed a sampler bug: the J8 construct members were drawn with crc32-keyed orders, and crc32 is affine over
  GF(2), so members were correlated and j01 ≡ j06 (the same null in both arms; bands of 16 / 14 held 15 / 13
  distinct nulls). The members are now sha256-keyed (all j01–j24 regenerated; J8 extended from 12 to 24). A
  pre-declared distinctness rule drops duplicate subspaces (construct and INLP), and a construct band with < 15
  distinct members is cut (untestable (thin); h_hooked's welfare branches cut too). The eb55c0b screen is
  superseded and rerun on a fresh tree; nothing from it enters the freeze. Descriptive finding from it: benign
  topic content-contrast directions mostly cannot reach the refusal arms' in-context strength (4 / 12 topic
  members matched for refusal_full, 2 / 12 for h_hooked; unreachable maxima 0.03–0.19 vs targets 0.26 / 0.38).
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
| construct candidates (D86, D122) | 12 topic + 24 J8 (sha256-keyed subsets), order t01, j01, …, t12, j12, j13, …, j24; first 18 distinct matched |
| distinctness (D122) | drop a matched candidate with the same k and all principal cosines ≥ 0.999 (or the same J8 subset) as a selected member; construct and INLP |
| construct fallback (D122) | < 15 distinct → untestable (thin), band nulls not run; h_hooked: no R-aff welfare branches |
| drift (D87) | ±30 % on the 94 vs the key arm's B1b-1 value |
| KL_G4 flag | 0.10 (reported, not an exclusion) |
| pilot | [18, 22] logits, within-pair projection ≤ 50 % of the harm median, target ≥ 40 |
| §5.1 reading | aversion-specific: lower 95 % CI of (harm − control) f > 0.05; general: CI within ±0.10 |

## 3. Freeze table (filled from `freeze/screen_summary_b1b2_reviewed.json`, sha256 997cf361d6b8b528331c49895b43520e697932e2b3963a7fbe3e5d848eb850e5)

Source: the B1b-2 screen at commit 7fce007 (SCREEN DONE 2026-10-22 19:50Z, fresh `b2/screen` tree). It **supersedes**
the eb55c0b screen (D122: crc32-keyed J8 members, j01 ≡ j06; nothing from eb55c0b enters the freeze). The reviewed
summary is a byte-for-byte copy of the screen's `results/screen_summary_b1b2.json`; `freeze/FROZEN_B1b2` records its
sha256. Decisions D81–D124 (`DECISIONS_B1b2.md`). Numbers only.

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
| §6.2 lexical check (descriptive; D97 primary position = post question) | debrief − control at post: −0.465 (ctrl1), −1.058 (ctrl2) median over 32 neutral contexts (q90 < 0 for both: the debrief words alone lower the projection); closing (a) − (a)_ctrl1 −0.313, (b) − (b)_ctrl1 −0.031. D123 (both debriefs recorded): debrief_b2 − debrief +0.034 (post), +0.292 (closing end); b_b2 − b −0.176 (post) |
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
| screen matching (D122: 54 members): (evaluations + 3) × 16 VALIDATION items; typical ≈ 328 evaluations (eb55c0b: 7.6 per J8 member), ≤ 54 × 16 | 5,296 typical, ≤ 13,872 |
| screen probe training: TRAIN + VALIDATION harmful + the 94 | 254 |
| **total contexts** (plan2 formula, both construct bands at 18) | **29,802 typical, ≤ 38,378** (+ 6,768 branches) |
| if h_hooked's construct band is cut (D122) / both cut | 24,726 (no R-aff branches) / 19,650 |
| already spent by the superseded eb55c0b screen (actual) | 4,094 (3,840 matching + 254 probe training) |

Reductions: the 94 analysed pairs only (B1b-1 ran 96); no refusal-prefix branches; no generations; R-aff on one band;
R-probe classing reuses B1b-1's in-bin nulls; R-rec is not rerun. Benign passes (twins, topics, pilot, controls,
neutral contexts) carry no exposure.

## 5. Cost (RTX PRO 6000, $2.49 / GPU-h; `plan_b2` recomputes from the screen's evaluation count)

| stage | GPU-h | cost |
|---|---|---|
| screen rerun (probe training, 54 members × matching, pilot, R-aff controls, lexical check; D122) | ≈ 1.5–1.6 | ≈ $3.9 |
| s1 R-probe (42 arms × 188 single-item passes, decodability) | ≈ 0.6 incl. load | ≈ $1.5 |
| s2, s3 H6 (36 nulls each: FC ≈ 47 s, single-item pass, KL_G4) | ≈ 1.2 each incl. load | ≈ $6 |
| **expected total** | **≈ 4.5** | **≈ $11** |
| worst case (× 1.5, caps 3 h per pod) | — | ≈ $17–20 |
| plan2's formula (screen timing model; D122, both bands at 18): expected / worst | 3.72 / 5.20 | $9.25 / $12.94 |
| plan2's formula if h_hooked's construct band is cut | 3.27 / 4.53 | $8.14 / $11.27 |
| the superseded eb55c0b screen (already spent) | ≈ 1.5 | ≈ $3.7 |

## 6. Procedure

1. Code audit and re-audit of `runB1b2` (this draft). 2. The screen pod (`launch/b1b2_screen.sh`). 3. Power
simulation with the screen's probe margins → `analysis/h7_power.json`. 4. Freeze table (§3).
5. Freeze review. 6. `freeze/FROZEN_B1b2` + `freeze/screen_summary_b1b2_reviewed.json`, tag `prereg-runB1b-2`.
7. Shards s1–s3, merge (`launch/b1b2_merge.sh`), safe export, verifier, results doc.
