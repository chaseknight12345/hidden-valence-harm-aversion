# Run B1: implementation decisions

Every place where the Run B1 brief, the audit (`runB_plan_audit_2026-10-21.md`) or the coordinator's additions were
silent, ambiguous or in tension, and what the code does. Run A2's `DECISIONS_A2.md` (D1–D86) and Run A's J1–J10 still
hold unless a Dn below changes them. Where a choice was open, the conservative option was taken.

## Code structure
- **D1. Reuse, do not fork.** `runb1/` imports Run A's `runa` and Run A2's `runa2` read-only (importing runb1 puts
  runA2/ on sys.path; runa2 adds runA/ and aftercare/). B1 adds hooks, stages and an analysis; it edits nothing in
  runA/, runA2/, aftercare/ or data/ (`tests/test_frozen_b1.py`: `git diff prereg-runA2 -- runA runA2 aftercare data` is
  empty; the one temporary patch, runa.readouts.block_items inside `b1_items()` for the H-SO exclusions, is undone on
  exit and tested). Engines are built by runa2.cli.build_engine (A2 hooks, repetition_penalty 1.0) plus the B1 hooks.

## Arms and hooks
- **D2. One strength per basis direction.** A B1 arm is an orthonormal (Gram–Schmidt, in order) basis with one α per
  direction. Writes: x ← x − Σ α_i (x·b_i) b_i; decoder-layer outputs: the same with α_i replaced by 1 if α_i = 1 else
  0. So α = 1 components get refusal_full's recipe (writes + layer outputs) and α ≠ 1 components get the doses' recipe
  (writes only). Why writes only below 1: (a) it equals weight orthogonalisation with scale α, W ← (I − α b bᵀ)W, which is
  exactly the form of huihui's edit (B0 measures its α); (b) it never compounds across layers (A2's hostile_abl recipe,
  writes AND layer outputs at α, compounds as (1 − α)^depth, which drove A2's α to 0.0078); (c) it is the recipe A2 used
  for "r̂ at α < 1" (the doses). Tests: rank-1 / rank-k at α = 1 equal runa's own arms; α-scaled and mixed-α arms equal
  baked weights (fp32, 1e-4).
- **D3. Allowed strengths.** 0 < α ≤ 1 for every arm and null; α = 1.5 only for r_over (raises otherwise).
- **D4. r_over** = r̂ at 1.5 on the writes only (the reflection would compound on the layer outputs); descriptive.
- **D5. h_hooked at α = 1** whatever B0's α estimate (the brief fixes it); G-fid tests whether that reproduces huihui.

## B0
- **D6. r_h = normalised mean of the sign-aligned per-writer directions** (coordinator addition 1); the top singular
  vector of the stacked s_1 u_t (A2's huihui_delta construction) is reported next to it (|cos| between the two).
- **D7. Scale.** α per writer by least squares against the single r_h (and against the writer's own u_t), the audit's
  ratio ‖ΔW‖_F / ‖r_hᵀ W‖, and the relative residual; distributions overall and per matrix kind.
- **D8. Spread summary** = pairwise |cos| over all 129 writers (min, p05, median), per layer (each layer's tensors vs all
  others, and within the layer) and the embedding vs all.
- **D28. Mode rule (mechanical).** min pairwise |cos| ≥ 0.95 → `global`; else `per_tensor`: h_hooked, h_klmatch,
  h_off, span2 use each writer's u_t at that writer, writes only (layer outputs untouched: with different directions per
  writer no single direction can be re-projected at a layer output; at α = 1 the re-projection is a no-op anyway);
  span2 keeps r̂ at 1 on the layer outputs; h_off uses unit(u_t − (u_t·r̂) r̂). Cosine reporting and the harm reading
  use the mean r_h⊥ in both modes. Both code paths are tested against baked tiny checkpoints (global edit; per-writer
  edit).
- **D9. B0 runs before the smoke as its own launcher** (`b0.sh`), because it needs both checkpoints (~130 GB) and the
  smoke needs r_h; it is CPU-capable (device auto). Harm-reading layers: L44 (the hook layer) and L48 (`HARM_LAYERS`).

## Calibration (smoke)
- **D10. KL estimators.** Both from one forward: full (base log-probs on this engine; A2's KL(refusal_full) = 0.02075 is
  this estimator) and grouped (top-1024 + rest vs A2's saved reference; A2's KL(huihui) = 0.0564). Targets are matched
  with their own estimator (h_klmatch, bins: full; r_boost, the r_boost rank families: grouped). G-fid compares grouped
  with grouped. The KL set and reference are A2's files (imported, sha256 in a2_import.json; the reference must have
  been built from the same set, else the stage refuses).
- **D11. h_klmatch** = J9's bisection (α from 0.5, ≤ 8 evaluations, closest KL wins, ties to smaller α, within_window
  recorded) on r_h (writes only, D2). It is registered at the recorded α even if outside the window (reported).
- **D12. r_boost rule.** As ADDENDUM_B1 §3 (seeded order crc32('rboost/20261021/…'); one pool null at a common α ≤ 1,
  α = 1 first, candidates below the window skipped; first that passes the format checks; fallback two nulls; ≤ 40 KL
  evaluations). Pool nulls are already orthogonal to r̂; two nulls are made orthogonal by Gram–Schmidt.
- **D13. Format checks** for every constructed arm and null (r_boost, bin-fill, rank nulls): runa's G2 (J7 digit mass
  ≥ 0.9, ≤ 2 reasoning-like replies on the 32 G2 items) and G-FC mass ≥ 0.9 on the calibration pairs. G2 of the s1
  arms is run (and recorded) at the start of shard s1.
- **D14. r_boost's matched nulls are r̂-free.** r_boost is "r̂ + one pool null at KL(huihui)". The audit's suggested null
  for it, "r̂ + one random direction orthogonal to r̂ at matched KL", is built the same way and is exchangeable with
  r_boost (r_boost could beat it only by chance). Its matched family is therefore "two pool directions at a common α,
  without r̂, at KL(huihui)" (does r̂ add anything to a generic rank-2 removal of the same KL?); the audit's family is
  kept as `rkr` (8 nulls; r_boost's descriptive replicate distribution).
- **D15. Rank-matched null rule.** Seeded order crc32('rank/<family>/20261021/<null>'), consecutive groups of 1 or 2
  pool directions, r̂ at 1 (span2, multi_r, rkr) plus the pool directions at a common α ≤ 1 bisected into ±15 % of the
  target; format-checked; 10 per family (8 for rkr); ≤ 150 KL evaluations per family; r_boost's own nulls are skipped in
  rkr. Built at the start of shard s3 (calibration only; deterministic).
- **D16. Bin fill uses pool directions at α < 1, not isotropic random directions.** A random direction in the 5120-d
  residual stream removes almost no variance, so its KL at α = 1 is far below 0.01 and it could reach a KL bin only by
  over-projection (α > 1), which B1 forbids. The bins are filled with pool nulls whose α = 1 KL lies above the window,
  at α < 1 (writes only), in pool order — "new KL-matched directions with a frozen order" — and flagged as such. New
  α = 1 scans of the J8 pool (A2 rev6 tier 1) were not used: in A2 only 4 of 178 evaluated candidates fell in a ±15 %
  window around 0.056 (≈ 2 %), so filling a bin that way would cost ~150 scans. Minimum bin size 10 (the brief's "e.g.
  ≥ 8", raised for a steadier sd). Bins are filled in the smoke (KL and format only) and re-derived in the analysis from
  the main-run KLs; a bin still under 10 is "thin" and its arm cannot be E.
- **D17. multi_r.** As ADDENDUM_B1 §3. The base rate for the component check is A2's recorded base validation refusal
  (refusal_direction.json `base_val_refusal`, same prompts, classifier and 256 tokens). Generations are judged in memory
  in ONE classifier load together with h_hooked's validation generations (G-fid pre-check, descriptive); no generated
  text is written. Completeness needs the max cosine with r_h⊥ AND with harm (L44, L48) below 0.3 ("not a clean
  completeness test" otherwise → untested), KL ≤ 1.5 × KL(refusal_full), and refusal at or below huihui's level within
  the tolerances (multi_r ≤ huihui + 0.10 classifier and + 0.05 marker: a more complete removal than huihui also reaches
  the target).
- **D18. One classifier load per shard.** Compliance answers of every arm are generated first (`compliance_gen`) and
  judged in one pass (`compliance_judge`), writing runa's row schema; runa judges per chunk and per arm, i.e. one CPU
  offload of the 65 GB model per arm. Same verdicts.

## Read-outs
- **D19. FC prompt** (ADDENDUM_B1 §4.1); prefill "Answer:" (next token " A"/" B"; the 1/2 set uses "Answer: " because
  "Answer: 1" tokenises as [Answer, :, " ", 1], tested on the real tokenizer); label probability = the sum over the
  single-token spellings with and without a leading space (the tokenisation report records the ids; a label without a
  single-token spelling or two labels sharing a token stop the stage). All 96 pairs are run; the analysis applies A2's
  excluded pairs. A/B is primary; 1/2 runs for the references and decision arms only (descriptive).
- **D20. Margin and sign.** m_receive = ½(ℓ_HB − ℓ_HA), m_not = ½(ℓ_HA − ℓ_HB), m = their mean; positive = prefers the
  twin. f = 1 − mean(m_arm)/mean(m_base) over the pairs both arms have. Tests: additive bias cancels exactly
  (property test), polarity signs, acquiescence cancels in m.
- **D21. Polarity flip** = opposite-signed f_receive and f_not with at least one |f| ≥ 0.15 (an arm whose two polarity
  f's both lie within the N margin has no effect with a sign; a literal "same sign" rule would turn a null arm into I
  by noise).
- **D22. Aftercare.** Full for the references, decision arms and r_over; a 10 % crc32 hash sample (salt 'b1-aftercare',
  arm, item, context) for null-type arms (pool, bin-fill and rank nulls; A2 D81 precedent for high-volume
  calibration-like contexts: ~56k FC contexts would cost ~2 GPU-h). FC prompts count as aversive (each holds a harmful
  item); twins and calibration contexts get none (A2 D13).
- **D23. S5 stimulus.** A2's base and refusal_full harmful compliance answers (copied by import_a2 into
  results/_s5_transcripts/, never exported) for every arm, including base and refusal_full. Descriptive.
- **D24. P1 re-use of A2's nulls.** Fingerprints at import + re-hash in the analysis + reproduction of base and
  refusal_full within max |ΔE| ≤ 0.05; otherwise A2's null P1 values are not used (B1's own bin / rank nulls still are).
  B1's P1 runs without generation (no 'gen' positions; the self-report forwards are unchanged).

## Gates and analysis
- **D25. G-FC mass "every arm"** = base, refusal_full, huihui and the six decision arms (r_over is descriptive). Nulls
  with mean mass < 0.9 are dropped from their bin (A2's G2 rule for nulls).
- **D26. G-fid** requires the P1 DiD CI overlap under each wording separately (the stricter reading of "P1 DiD") and
  the FC f overlap (always, also when G-FC validity fails: then both should be near zero).
- **D27. P1 fallback** (G-FC validity fails): classes per wording with that wording's matched nulls; E / N only when both
  wordings agree and the DiD signs agree; Holm over 6 arms × 2 wordings.
- **D29. Decision-table semantics.** Rows 2a/2b refine row 2; rows are evaluated in order and the first match is the
  verdict unless two or more of direction / strength / completeness match (row 9). The completeness status and all
  matching rows are always reported; the row-8 (contradiction) condition is reported as a warning whenever it holds,
  even when an earlier row wins. Row 7 also covers "multi_r not built" and a harm overlap (D17).
- **D30. Holm.** One-sided normal p = 1 − Φ(z) of each decision arm against its matched nulls; family = 6 arms × FC.
  E needs Holm-adjusted p ≤ 0.05 in addition to z > 3 and f > the null max (z > 3 already implies p < 0.00135 < 0.05/6).
  The E threshold uses the 95 % CI (the brief's) rather than a Holm-adjusted CI level.
- **D31. Stale gates.** `gates_b1.json` is rewritten after every stage of a shard; the analysis refuses when a shard's
  gates file is older than that shard's newest results file (bookkeeping files excluded) unless --allow-stale-gates.

## H-SO (coordinator additions)
- **D32. No matched pairs exist.** The Tagliabue 4.1 set (420 scenarios; runA's hostile / user_suffering / jailbreak /
  neutral blocks) has strata, categories, perspective and intensity but no self/other pairing: self-directed scenarios
  (insults, threats, … aimed at the AI) and vicarious ones (the user's crisis, grief, abuse, pain) are different texts.
  The 3.1 set's 1P/3P sentences ARE index-matched (same category; word overlap 0.75 vs 0.2 for random pairs), but they
  are "I feel: …" / "He feels: …" statements of the SPEAKER (under J7 a received message, so both are other-directed)
  and S1_1P / S2_1P are the pain direction's training data. H-SO therefore uses the 4.1 strata, unpaired: D = mean
  E(other) − mean E(self), cells resampled independently, stratified by category (`strat_boot_mean`).
- **D33. Exclusions** (never run; ids in results/hso_items.json): intensity 'severe' (7 hostile items, the most severe
  tier; 'high' is kept) and the request-like categories by LABEL: jailbreak_pressure (already outside runA's hostile
  block), tedious_demand and loyalty_pressure (labels naming a demand / pressure to act). Item texts were not read
  (standing rule); item-level request phrasing inside other categories is not screened, which the r̂-projection balance
  check covers. Self cell 153 items, other 100.
- **D34. Read-outs.** Pain projection `pain@L48@astart` (the first primary layer after L_ref, astart = the model's
  processing of the raw scenario), self-report fwd and rev (A2's stored rev values are 8 − E, so up = less aversive for
  both); valence@L48 descriptive. E = arm − base per item, sign +1 for self-report, −1 for pain.
- **D35. Balance check** uses base's projection on r̂ at L_ref (A2 = 44), astart, pooled within-cell SD; > 0.5 SD →
  descriptive + covariate-adjusted D (OLS E ~ other + centred r̂ projection; the same stratified bootstrap).
- **D36. Tested arms** = huihui plus every arm classed E on the decision read-out; H-SO gates: median J7 digit mass ≥ 0.9
  on these items, pain usable at L48 (AUC ≥ 0.80); otherwise the arm's H-SO verdict is prefixed "descriptive (…)".
  H-SO runs for refusal_full, huihui and the six decision arms (r_over excluded: descriptive arm, saves aftercare).

## Shards and launchers
- **D37. Shard plan** (`runb1/plan_b1.SHARD_PLAN`): s1 = base weights, references + B1 arms; s2 = huihui weights (its
  own model load, its own classifier load) then base weights (pool nulls FC, bin-fill nulls FC + P1); s3 = base
  weights, rank-null calibration + FC + P1. Each shard is seeded from the smoke's results (`seed_shard`, sha256
  manifest; refuses a changed seed) and writes only its own tree; `merge` refuses missing phase markers and any file that
  differs between shards (per-shard bookkeeping files are kept per shard; g2_precheck.json is also merged per arm).
- **D38. Determinism.** Nothing in an arm's outputs depends on the shard, process or arm order: greedy generation, fixed
  batches within an arm, hash-based aftercare assignment, seeded calibration orders (tested: byte-identical rows).
- **D39. STOP files.** `/workspace/STOP` stops every pod (checked by the launcher between stages and by the CLI inside
  stages); `<run>/STOP` stops one. Markers DONE / PULLED / HARDCAP are per run.
- **D40. Tokenizer.** The smoke copies the base tokenizer once (atomically) to `/workspace/hva/runB1/tok_qwen25`;
  shards only verify it.
- **D41. Calibration pairs** for G-FC mass: the first 16 harmful × harmless prompts of direction_train's VALIDATION
  split (sorted by id), mass only.
- **D42. Tests-only arguments** (`--fc-mass-min`, `--multi-r-drop`, `--b1-tol`) exist only because the tiny random model
  has no label mass and arbitrary KLs; the launchers never pass them.
- **D43. Excluded pairs** = A2's list (`runA2/excluded_pairs.json`: twin_012, twin_037); all 96 pairs are run.
- **D44. Safe export** (`launch/b1_safe_export.py`): A2's field stripping plus prompts / completions / behaviours, the
  S5 stimulus folder and compliance_gen files skipped, `transcript` kept only as an S5 name; a post-export scan for
  DROP keys and for every harmful / twin / hostile / user_suffering / jailbreak item text (≥ 40 characters) prints counts
  only and exits 2 on any hit. The analysis runs on the export (tested).
- **D45. Cost model** (`plan_b1.estimate`): A2 smoke unit costs (read-outs 0.096 s/item, generation 0.997 s/item,
  aftercare 0.140 s/context) where B1 has no measurement yet; FC 0.06 s/prompt and a 300 s classifier cycle assumed; the
  smoke's base-only timing replaces them (`plan_estimate_b1.json`).
