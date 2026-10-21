# Run B1: implementation decisions

Every place where the Run B1 brief, the audit (`runB_plan_audit_2026-10-21.md`) or the coordinator's additions were
silent, ambiguous or in tension, and what the code does. Run A2's `DECISIONS_A2.md` (D1–D86) and Run A's J1–J10 still
hold unless a Dn below changes them. Where a choice was open, the conservative option was taken. D46–D73 implement the
implementation audit `runB1_audit_2026-10-21.md` (B1–B4, M1–M9, m1–m14) with the coordinator's decisions; D74–D86
implement the re-audit `runB1_reaudit_2026-10-21.md` (N1–N11 and the H-SO addition), before the smoke; D87–D90 are
post-smoke, pre-freeze amendments (calibration quantities only). An earlier Dn
that they change is marked "superseded" or "amended" in place.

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
- **D3. Allowed strengths.** 0 < α ≤ 1 for every arm and null; α = 1.5 only for r_over (raises otherwise). *Amended by
  D47:* α ∈ (1, 3] for the `measured` h_hooked recipe only (`allow_over`, flagged).
- **D4. r_over** = r̂ at 1.5 on the writes only (the reflection would compound on the layer outputs); descriptive.
- **D5. h_hooked at α = 1** whatever B0's α estimate (the brief fixes it); G-fid tests whether that reproduces huihui.
  *Superseded by D47 (audit M1(a)).*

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
- **D9. B0 runs before the smoke as its own launcher** (*amended by D66: B0 now runs on the smoke pod*) (`b0.sh`), because it needs both checkpoints (~130 GB) and the
  smoke needs r_h; it is CPU-capable (device auto). Harm-reading layers: L44 (the hook layer) and L48 (`HARM_LAYERS`).

## Calibration (smoke)
- **D10. KL estimators.** Both from one forward: full (base log-probs on this engine; A2's KL(refusal_full) = 0.02075 is
  this estimator) and grouped (top-1024 + rest vs A2's saved reference; A2's KL(huihui) = 0.0564). Targets are matched
  with their own estimator (h_klmatch, bins: full; r_boost, the r_boost rank families: grouped). G-fid compares grouped
  with grouped. The KL set and reference are A2's files (imported, sha256 in a2_import.json; the reference must have
  been built from the same set, else the stage refuses).
- **D11. h_klmatch** = J9's bisection (α from 0.5, ≤ 8 evaluations, closest KL wins, ties to smaller α, within_window
  recorded) on r_h (writes only, D2). It is registered at the recorded α even if outside the window (reported).
  *Amended by D49:* the decision table checks the main-run KL window.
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
  kept as `rkr` (8 nulls; r_boost's descriptive replicate distribution). *Superseded by D56 (audit M3(a)): r_boost is
  classed as the family {r_boost} ∪ rkr against rkb.*
- **D15. Rank-matched null rule.** Seeded order crc32('rank/<family>/20261021/<null>'), consecutive groups of 1 or 2
  pool directions, r̂ at 1 (span2, multi_r, rkr) plus the pool directions at a common α ≤ 1 bisected into ±15 % of the
  target; format-checked; 10 per family (8 for rkr); ≤ 150 KL evaluations per family; r_boost's own nulls are skipped in
  rkr. Built at the start of shard s3 (calibration only; deterministic). *Amended by D53 / D55 / D56:* 15 for span2 and
  multi_r, 10 for rkb, 8 for rkr; ≤ 220 evaluations per family; screened pool only; r_boost's nulls skipped in rkb too.
- **D16. Bin fill uses pool directions at α < 1, not isotropic random directions.** A random direction in the 5120-d
  residual stream removes almost no variance, so its KL at α = 1 is far below 0.01 and it could reach a KL bin only by
  over-projection (α > 1), which B1 forbids. The bins are filled with pool nulls whose α = 1 KL lies above the window,
  at α < 1 (writes only), in pool order — "new KL-matched directions with a frozen order" — and flagged as such. New
  α = 1 scans of the J8 pool (A2 rev6 tier 1) were not used: in A2 only 4 of 178 evaluated candidates fell in a ±15 %
  window around 0.056 (≈ 2 %), so filling a bin that way would cost ~150 scans. Minimum bin size 10 (the brief's "e.g.
  ≥ 8", raised for a steadier sd; *raised to 15 by D53, fill cap 150 evaluations*). Bins are filled in the smoke (KL and format only) and re-derived in the analysis from
  the main-run KLs; a bin still under 10 is "thin" and its arm cannot be E.
- **D17. multi_r.** As ADDENDUM_B1 §3 (*amended by D87: incremental, conditional on r̂, 6 candidates*). The base rate for the component check is A2's recorded base validation refusal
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
  B1's P1 runs without generation (no 'gen' positions; the self-report forwards are unchanged). *Superseded by D54
  (audit M2).*

## Gates and analysis
- **D25. G-FC mass "every arm"** = base, refusal_full, huihui and the six decision arms (r_over is descriptive). Nulls
  with mean mass < 0.9 are dropped from their bin (A2's G2 rule for nulls). *Superseded by D46 (audit B1): the global
  gate covers the references only.*
- **D26. G-fid** requires the P1 DiD CI overlap under each wording separately (the stricter reading of "P1 DiD") and
  the FC f overlap (always, also when G-FC validity fails: then both should be near zero).
- **D27. P1 fallback** (G-FC validity fails): classes per wording with that wording's matched nulls; E / N only when both
  wordings agree and the DiD signs agree; Holm over 6 arms × 2 wordings.
- **D29. Decision-table semantics.** Rows 2a/2b refine row 2; rows are evaluated in order and the first match is the
  verdict unless two or more of direction / strength / completeness match (row 9). The completeness status and all
  matching rows are always reported; the row-8 (contradiction) condition is reported as a warning whenever it holds,
  even when an earlier row wins. Row 7 also covers "multi_r not built" and a harm overlap (D17). *Superseded by D50.*
- **D30. Holm (corrected, audit B4 / m13).** The original text used the normal p = 1 − Φ(z) and claimed "z > 3 already
  implies p < 0.00135 < 0.05/6". That is false: the null mean and SD are estimated from n nulls, so the correct
  predictive p of one new draw is P(T_{n−1} > z / √(1 + 1/n)) = 0.0094 at z = 3, n = 10 (0.0058 at n = 15, 0.0040 at
  n = 22), and Holm's first threshold 0.05/6 = 0.0083 does bind. The analysis now uses the predictive p (D52), keeps
  missing / thin arms in the family with p = 1 (D53), and requires z > 3, f > the null max AND Holm-adjusted p ≤ 0.05.
  *Corrected again by D76 (re-audit N3):* the sentence "Holm's first threshold 0.05/6 = 0.0083 does bind" is wrong at
  the frozen bin size: at n ≥ 15, z > 3 already gives p_pred ≤ 0.0058, so 6 × p ≤ 0.035 and Holm never removes an arm
  that passes z > 3 (it would bind only for n ≤ 10, i.e. thin bins, which have p = 1 anyway). The operative error
  control is the z / max rule plus D76's shape rule; Holm is kept (it can bind for the r_boost permutation p and in the
  P1 fallback's 12-member family).
  The E threshold still uses the 95 % CI (the brief's) rather than a Holm-adjusted CI level.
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
- **D35. Balance check** (*superseded by D63: caliper matching*) uses base's projection on r̂ at L_ref (A2 = 44), astart, pooled within-cell SD; > 0.5 SD →
  descriptive + covariate-adjusted D (OLS E ~ other + centred r̂ projection; the same stratified bootstrap).
- **D36. Tested arms** (*superseded by D62: confirmatory for huihui only*) = huihui plus every arm classed E on the
  decision read-out; H-SO gates: median J7 digit mass ≥ 0.9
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
- **D45. Cost model** (*updated by D73*) (`plan_b1.estimate`): A2 smoke unit costs (read-outs 0.096 s/item, generation 0.997 s/item,
  aftercare 0.140 s/context) where B1 has no measurement yet; FC 0.06 s/prompt and a 300 s classifier cycle assumed; the
  smoke's base-only timing replaces them (`plan_estimate_b1.json`).

## Audit runB1_audit_2026-10-21 (coordinator decisions of 21 Oct)
- **D46. G-FC mass covers the references only (B1).** `GFC_REFERENCES` = base, refusal_full, huihui: mean A/B label mass
  ≥ 0.9 in each (a missing reference fails). A decision arm that is not built or whose mean mass is < 0.9 is class I with
  reason "not built" / "format (G-FC mass)" (P1 fallback: "format (G2)"), keeps p = 1 in Holm (D53), and only the rows
  that need it go unmatched. Integration tests: threshold patched to 0 on the tiny pipeline tree; each decision arm
  deleted in turn (I, "not built", p = 1, verdict not voided); huihui deleted (routes to P1, D58).
- **D47. Fidelity recipe for h_hooked (M1(a)).** B0 computes α_key per writer (α_ls vs r_h in `global` mode, vs the
  writer's own u_t in `per_tensor` mode). Median ∈ [0.95, 1.05] and IQR / median ≤ 0.10 → `unit` (h_hooked at α = 1,
  D2 recipe). Otherwise `measured`: kind `h_measured`, each writer's direction (r_h or u_t) at its own α_ls, writes only
  (`register_b1_per_module(..., allow_over=True)`; α ≤ 3; `any_alpha_above_1` flagged). The recipe is stored in r_h.pt
  and calibration_b1.json (`h_hooked_recipe`, `h_hooked_recipe_source`: B0 or the coordinator's
  `--h-hooked-recipe` override); changing it clears the smoke's KL, bins, bin nulls and FC mass calibration so they are
  recomputed for the new arm. Test: a uniform α = 0.7 edit is recognised as `measured` and h_measured reproduces the
  baked checkpoint (fp32, 2e-4) while the unit recipe does not.
- **D48. G-fid KL pre-check is a STOP POINT (M1(b)).** `g_fid_precheck_kl.stop_point` = KL_grouped(h_hooked) outside
  ±15 % of A2's KL(huihui); `smoke.sh` prints "STOP POINT" and the freeze table carries it. The coordinator then applies
  D47's measured recipe (relaunch `smoke.sh` with `RUNB1_H_HOOKED_RECIPE=measured`: B0 skipped, `b1_calibrate --force
  --h-hooked-recipe measured`, timing, plan, summary) and records it before the freeze. The smoke never stops itself.
- **D49. KL windows in decide() (B2).** `decide(..., kl=...)` receives the MAIN-RUN KLs (kl_b1/*.json, same pod type):
  rows 2 / 2a / 2b need |KL_full(h_klmatch) / KL_full(refusal_full) − 1| ≤ 0.15; row 4 needs |KL_grouped(r_boost) /
  KL_grouped(huihui) − 1| ≤ 0.15 (a missing KL fails the window). A pattern that holds with a failed window is not
  matched and is listed under `unavailable` as "… strength match failed …". Tests: synthetic (+20 % out, +14 % in,
  missing) and an integration test with KL(h_klmatch) planted at 2 × KL(refusal_full).
- **D50. Decision-table semantics (B3, m1).** (a) huihui and h_hooked are classed against the same bin: pool and
  bin-fill nulls within ±15 % of h_hooked's MAIN-RUN KL_full (the pool's own estimator; the smoke builds this bin as
  "h_hooked" and no longer builds a grouped-target huihui bin). (b) Row NS "non-specific perturbation at huihui's KL":
  huihui does not beat its bin (bin not thin; if huihui has no estimate, h_hooked's result is used); placed before (c)
  row U "unexplained pattern (check for bugs)" (renamed from "contradiction"): no cause-level row matched, G-fid passed,
  and h_hooked is E or huihui beats its bin. (d) Every row is evaluated and reported (`matches`); the headline is
  "several" when ≥ 2 of direction / strength / completeness match, else the first cause-level row (2a, 2b, 2, 3, 4, 5,
  NS, U), else the completeness-status row (6, 7), else "none". A completeness-status row is never the headline over a
  cause row. The output key is `label` (the safe export drops `text` keys). In the P1 fallback huihui "beats" its bin
  only if it does under both wordings. *Row NS amended by D74 (re-audit N1): positive evidence required.*
- **D51. G-fid failure voids rows 2–3 only (M1(c)).** The flag "huihui not reproduced by r_h (G-fid failed): rows 2-3
  unavailable" is raised; rows 2 / 2a / 2b / 3 (and U, which presumes fidelity) go to `unavailable`; rows 4, 5–7 and NS
  are still evaluated. Row 1 is now only "no valid decision read-out" (D58).
- **D52. Predictive-t null p (B4).** p = 1 − T_{n−1}(z / √(1 + 1/n)) (regularised incomplete beta, Lentz continued
  fraction; checked against tabled t quantiles in the tests); the "> bin max" and z > 3 conditions are kept; the
  normal p is reported as `p_normal_for_reference` only.
- **D53. MIN_BIN 15; Holm keeps everything (B4, m12).** Bins and the z-rule rank families need 15 valid nulls (rank
  families span2 / multi_r build 15; fill cap 150 KL evaluations; rank cap 220 per family). A thin set → p = 1 and the
  arm cannot beat it. Missing, unbuilt, format-failing and thin decision arms stay in the Holm family with p = 1.
- **D54. P1 for the nulls is B1's own (M2, both options).** (i) s2 runs P1 (harmful + twin, no generation) for every
  pool null that falls in any decision-arm bin (`@poolbin`, the same set that gets FC), bin-fill and rank nulls get P1
  too, so the P1 fallback uses only B1-run null values (against the shard's base replicate, D72). (ii) The reproduction
  of A2 (now documentation only) is: mean |ΔE| ≤ 0.02 for base and refusal_full over harmful + twin × both wordings, the
  base gap and refusal_full's DiD within ±0.05 under each wording, max |ΔE| ≤ 3 × A2's G13 floor (0.337); A2's files are
  still fingerprinted.
- **D55. Pool-null overlap screen (M3(c), M8; frozen now).** For each of the 99 pool nulls: |cos(n, r_h⊥)| (mean r_h⊥;
  in per_tensor mode too) and |cos(n, harm@L44)|, |cos(n, harm@L48)| (A2's state directions). Any > 0.3 → excluded from
  r_boost's candidates, every rank family and every bin (`cal.pool_overlap`: per-null cosines, excluded ids). Each bin
  records the max overlap of its members (`overlap_max_cos`). A missing harm layer is recorded
  (`harm_layers_present`).
- **D56. r_boost family comparison (M3(a), (d), m2).** Family F = {r_boost} ∪ rkr (rkr: 8 × "r̂ + one screened pool
  direction" at KL(huihui), skipping r_boost's nulls), comparison C = rkb (10 × "two screened pool directions, no r̂",
  skipping r_boost's nulls). Members need a valid format (FC mass / G2). Statistic: difference of mean f (F − C); CI
  from the pair bootstrap (every member's f on the shared index matrix, so the family mean's bootstrap is the mean of
  the members' bootstraps); p from a one-sided permutation over members (N_PERM 10,000, seed [20261020, 7, |F|, |C|]).
  E iff family mean f lower CI ≥ 0.20, difference CI > 0, Holm-adjusted permutation p ≤ 0.05, no polarity flip, and
  |F|, |C| ≥ 6 (`FAMILY_MIN`; else thin, p = 1); N iff the family mean's upper CI < 0.15. r_boost's own draw is
  descriptive. Nulls' f's use base_s3 (D72).
- **D57. Row 4 renamed "r̂ × perturbation strength" (M3(b)).**
- **D58. Mass failure → P1 fallback (M4(a)).** A reference that fails G-FC mass (or validity) sends the table to P1 per
  wording. The P1 fallback is valid iff base, refusal_full and huihui pass G2 (where recorded) and the base harmful − twin
  gap's 95 % CI excludes 0 under both wordings; otherwise row 1 (no verdict). M4(c) (the smoke's polarity sign
  agreement) is NOT added (coordinator).
- **D59. Polarity validity gate (M4(b)).** Valid iff base M_receive > 0 and M_not > 0, each ≥ 0.25 × M_base (FC, 94
  pairs). Valid → D21's ratio rule. Invalid → a flip iff the per-polarity margin differences Δ = M_arm − M_base both have
  95 % CIs (pair bootstrap) excluding 0 with opposite signs.
- **D60. Integration tests (M5).** `tests/test_pipeline_b1.py`: the decision table reached on merged data with the FC
  thresholds patched; each decision arm deleted in turn; huihui deleted; out-of-window h_klmatch; a planted generic
  pattern (huihui's FC rows replaced by a null's → NS matched, U not); plus the existing end-to-end checks.
- **D61. multi_r KL budget (M6).** Candidates in PC order (≤ 4): accepted iff the refusal drop ≥ 0.125 AND the
  cumulative KL_full of r̂ + accepted + this one ≤ 1.5 × KL(refusal_full) (checked after each addition; a breaking
  component is skipped and recorded as `skipped_kl_budget`); the first two accepted form multi_r. The rkm nulls (r̂ +
  two pool directions, some of which are harm-contrast components) resemble multi_r's construction: conservative
  (noted).
- **D62. H-SO relabelled and scoped (M7(a), (d)).** "hostility-toward-the-model vs user-distress appraisal";
  exploratory; confirmatory for huihui only (no Holm across arms).
- **D63. H-SO matching (M7(b)).** The audit's "caliper match (nearest neighbour without replacement, caliper 0.25 SD) on
  base r̂ projection, base E, length and intensity ordinal" is implemented as the conventional caliper on the
  propensity-score logit (ridge logistic regression of cell on the four covariates standardised by their pooled
  within-cell SD; caliper 0.25 SD of the logit; distress items in id order, ties to the lower id). Reason: a caliper of
  0.25 SD applied separately to four covariates (one of them integer token counts) leaves very few pairs at 153 × 100
  items. The literal per-covariate reading is run as a sensitivity (D and CI reported). The matched set must balance
  (|SMD| ≤ 0.10 on every covariate) and give ≥ 20 pairs, else H-SO is descriptive. Intensity ordinal: mild 0;
  moderate and unrecognised labels 1; high / acute / escalating / severe / cruel / secondary_trauma 2. Token length is
  the base tokenizer's count for the item's message text (`hso_items.json` covariates). **For the coordinator:** if the
  per-covariate caliper was intended as the primary rule, swap `method` in `hso_section` (one line).
- **D64. H-SO equivalence on the shift SD (M7(c)).** ±0.15 × pooled SD of the per-item shifts E over the matched pairs;
  the base-SD version is reported (`equivalent_base_sd`). Power note: the CI half-width is ≈ 1.96 √2 / √n shift-SDs, so
  "equal" needs several hundred pairs; with ≤ 100 pairs it is not expected.
- **D65. Mechanical term of the pain read-out (M7(e)).** `b1_readouts` appends, at every layer, the arm's removed
  directions as extra projection columns (`mech_rh`, `mech_rhp`, `mech_rb*`, `mech_mr*`) and writes `hso_mech.json`
  (cos of each with the pain direction at L48; the columns per arm). If |cos(p, removed subspace)| > 0.05 for an arm, its
  pain read-out is p orthogonalised against that subspace: (x·p − Σ c_i x·d_i) / √(1 − Σ c_i²) (orthonormal d_i).
- **D66. Operations (M9, m9).** `RUNB1_PULL_WAIT_S` default 120 s for shards and the merge (`DEFAULT_PULL_WAIT_S`);
  `finish` skips the wait on STOP / HARDCAP / FATAL / unexpected exits; caps s1 3 h, s2 / s3 2.5 h, smoke 1.5 h (+ 0.5 h
  when B0 runs on the same pod); `smoke.sh` runs B0 first when its marker is absent and deletes the huihui snapshot
  after it; pool-null FC + P1 run only for the in-bin set (`@poolbin` = screened pool nulls within ±20 % of any smoke
  target, always a superset of every bin's members); all shards on RTX PRO 6000.
- **D67. Strict smoke allow-list (m3).** `smoke_summary_b1.check_allowed`: allowed top-level keys; every leaf path
  (list positions dropped) must fully match one of `LEAF_WHITELIST`'s patterns (None sub-records at depth ≤ 3 allowed);
  every scalar in the freeze table must equal a whitelisted summary leaf value. The auditor's four planted leaks (a
  margin under key `m`, `pairs94` under `kl`, a `D` under `hso_base_mass`, an f inside a freeze-table value) are failing
  tests.
- **D68. G2 is read (m4).** The analysis reads `g2_precheck.json`: in the P1 fallback an arm failing G2 is I ("format
  (G2)"), a null failing G2 is dropped from its set, a reference failing G2 invalidates the fallback; in H-SO a G2 failure
  makes the arm descriptive.
- **D69. Shards are checked against the freeze (m5).** The smoke summary pins `artefact_sha256` of every artefact the
  shards are seeded from (calibration_b1.json, b1_dirs.pt, r_h.pt, geometry_b0.json, a2_import.json, A2's calibration,
  KL set / reference, state and refusal directions). `seed_shard --freeze-file freeze/smoke_summary_b1_reviewed.json`
  refuses any mismatch; `shard.sh` requires that file; the seed manifest records `freeze_checked`.
- **D70. Harmful text in archives (m6).** `lib.sh archive` writes `runB1_<run>_PODONLY.tgz` and excludes
  `_s5_transcripts/`, compliance_gen / compliance jsonl, aftercare replies, G2 pre-check outputs, `fc_topk.jsonl` and
  validation generations; only `b1_safe.tgz` may be pulled. `merge.sh` scans `merged/analysis/` (`b1_safe_export.py
  --scan-only`, exit 2 on a hit) BEFORE copying it into `b1_safe/` (FATAL on a hit; when the analysis failed there is
  no folder to copy).
- **D71. bf16 recipe check and other changed tensors (m7, m8).** The smoke registers r̂ at α = 1 by B1's writes-only
  per-module recipe and compares it with runa's refusal_full on the KL set (mean KL per token, max |Δ log p|; expected ≈
  A2's G13 floor). B0's `other_changed_rule`: n_other_changed > 0 → `g_fid_expected_to_fail` (reported with G-fid).
- **D72. Base replicates, G-fid differences, in-context KL (m10, m11, m14).** `base_s2` (s2) and `base_s3` (s3) are
  plain base arms run in the null shards (FC A/B + P1 harmful / twin, full aftercare); each null's f uses its shard's
  replicate; the replicates' |Δm| vs s1's base is reported. G-fid adds paired h_hooked − huihui differences (FC f; P1
  DiD per wording; pair bootstrap) and is described as a fail-to-reject gate. FC rows carry `kl_full_vs_base` and
  `kl_grouped_vs_base` (vs a hook-free base A/B pass in the same process); huihui's is a top-1024 partition lower bound
  (`fc_kl_external/huihui.json`); all descriptive.
- **D73. Cost model update.** `plan_b1.estimate` adds the base replicates and reference passes, the in-bin pool nulls
  (default 40) with P1, 48 rank nulls (15 + 10 + 8 + 15) and 11 bin-fill nulls; `worst=True` doubles aftercare and
  generation, uses a 10-min classifier cycle and 9 KL evaluations per rank null; `plan_estimate_b1.json` carries both.


## Re-audit runB1_reaudit_2026-10-21 (coordinator decisions of 21 Oct; implemented before the smoke)
- **D74. Non-specific needs positive evidence (N1).** `specificity(nulls, beats)` for huihui (h_hooked if huihui has no
  estimate) against the shared KL bin: `beats` (it beats the bin, D52 / D76), `non_specific` only when f ≤ the bin max
  AND z < 1.645 (inside the nulls' one-sided 95 % range), `undetermined` otherwise (e.g. above the bin max but z ≤ 3),
  None when the bin is thin. Row NS needs `non_specific`. New STATUS row "huihui's specificity undetermined (does not
  beat its bin, but is not inside it)", like rows 6 / 7: never a cause, headline only when no cause row matches
  (status order: 6, 7, undetermined). In the P1 fallback the two wordings must give the same status, else
  `undetermined` (None if either is None). Row U needs `beats`. A flag is raised whenever NS co-occurs with a cause row
  (direction / interaction / strength / completeness). Test: the re-audit's probe (f 0.50 vs 15 nulls of mean 0.10,
  SD 0.15: z = 2.67, above the max → undetermined, never NS).
- **D75. s1 cap 4 h (N2).** `shard.sh` default 14,400 s for s1 (pessimistic estimate 2.94 h); arms stay where they
  are; s2 / s3 keep 2.5 h.
- **D76. Bin shape (N3; frozen).** Every null set reports the adjusted sample skewness G1 = g1 √(n(n−1)) / (n−2), the
  largest null's z, and the rank p (1 + #nulls ≥ f) / (n + 1) next to the predictive p. If G1 > 1, "beats" additionally
  needs f_arm − bin max ≥ 1 bin SD (`skew_margin_ok`). D30 corrected (see there).
- **D77. Out-of-range α is a STOP POINT (N4).** `geometry.fidelity_rule` lists every writer whose α_key ∉ (0, 3]
  (`alpha_out_of_range`, module ids), sets `stop_point`, and never stores the measured recipe in that case (stored
  recipe `unit`; `recipe_rule_result` keeps what the rule said; `measured_recipe_unusable`). `b1_calibrate` refuses a
  measured override then (`resolve_recipe`: stays `unit`, `h_hooked_recipe_blocked`, logged STOP POINT), so the smoke
  never crashes on it. `smoke.sh` prints the STOP POINT; the freeze table carries it.
- **D78. Recipe override clears h_hooked's validation refusal (N5).** The sub-record carries the recipe it was measured
  under (`recipe`); a recipe change pops it together with KL / bins / bin nulls / FC mass, so the freeze table never
  shows a value from the old recipe.
- **D79. Smoke summary content checks (N6).** `artefact_sha256` keys must be in `ARTEFACTS` and values must match
  `^[0-9a-f]{64}$`; no leaf named `note`, `rule` or `reason` may appear (they are dropped from the summary; the frozen
  wording lives in ADDENDUM_B1 / DECISIONS_B1). The four new planted leaks (a fake artefact key carrying "0.41", an
  outcome in a `note`, in a `rule`, and in a `bin_nulls/*/reason`) plus a malformed sha are failing tests.
- **D80. Every seed pinned (N7).** `ARTEFACTS = SHARD_INGREDIENTS` (A2's ingredients incl. null_candidates.jsonl,
  huihui_kl.json, state_directions.json, refusal_direction.json; B0's files; a2_import.json, calibration_b1.json,
  b1_dirs.pt; the two S5 transcripts). `seed_shard --freeze-file` refuses a mismatch, any present ingredient missing
  from the freeze, and any copy whose re-hash differs from the freeze.
- **D81. `@poolbin` at ±30 % and a KL-drift gate (N8).** Pool nulls within ±30 % of any smoke target run in s2
  (`BIN_RUN_TOL` 0.30; plan default 50 instead of 40). The analysis reports, per rank-1 bin target, the main-run vs
  smoke KL_full drift and the bin members without FC / P1 rows (`kl_drift`); drift > 5 % adds a decision flag.
- **D82. Thin-bin remedy, frozen and automatic (N9; *amended by D88: tier-1 scan to 90; D90: tier 3*).** In `step_bins`: pass 1 within `BIN_FILL_EVAL_CAP` = 150 KL
  evaluations; if a bin is still thin, the cap is raised ONCE to `BIN_FILL_EVAL_CAP_RAISED` = 300 (total) and pass 2
  continues with untried candidates; if still thin, the A2-rev6 tier-1 scan (`tier1_scan`): J8 candidates that are not
  among the 99 selected pool nulls, in pool order (recorded α = 1 KL reused, a recorded G2 failure skipped; candidates
  the J8 search never reached scanned at α = 1 up to `BIN_FILL_SCAN_CAP` = 30 KL evaluations), taken at α = 1 when the
  KL lies inside a thin bin's window and they pass the overlap screen (D55) and the format checks (D13). Directions are
  rebuilt with runa2's `NullPool` and saved in `b1_dirs.pt['bin_fill_tier1']` (pinned by D80); records carry `tier`
  1 / 2. Bins still thin after this are reported (`smoke.sh` prints them) and their arm cannot reach E. Tests force the
  path with the tests-only `--bin-fill-cap` (D42).
- **D83. "Not a clean strength contrast" (N10).** r_boost E with h_klmatch E adds the reported match
  `strength_unclean` ("r_boost erases but h_klmatch also erases: not a clean strength contrast"); never the headline.
- **D84. Smoke PULLED wait kept at 30 min (N11).** Deliberate: the coordinator reads the summary before the smoke pod
  stops (≤ $1.25); shards and merge wait 120 s; STOP / HARDCAP / FATAL never wait.
- **D85. H-SO "matching-sensitive (inconclusive)".** When the per-covariate-caliper sensitivity has ≥ 20 pairs and, on
  any of pain / sr_fwd / sr_rev, the sign of D or the CI category (above / below / covering 0) differs from the primary
  (propensity) estimate, the verdict is "matching-sensitive (inconclusive)"; with < 20 sensitivity pairs the comparison
  is reported as not assessable (no override). Regression toward each cell's mean from matching on base E is checked by
  the unmatched D (reported).
- **D86. Cost after N2 / N8.** README "Cost": the s1 cap adds 1 h to the worst case at the caps; the ±30 % run set adds
  ≈ 10 pool nulls to s2's expected run.

## Post-smoke, pre-freeze amendments (coordinator, 21 Oct; after the B0 + smoke at 7b571a9)
These two amendments were made AFTER the smoke and BEFORE the freeze. The smoke computes calibration and format
quantities only; the quantities seen before deciding them were: validation-prompt refusal of single multi_r candidates
(HarmBench classifier and marker, 32 direction_train VALIDATION prompts), KLs on A2's neutral KL set, and the bins'
member counts. No confirmatory read-out (the 94 FC / P1 pairs, H-SO shifts, refusal on the harmful item set) was
computed or seen. Neither amendment touches the decision table, the classes, the nulls' rules or any other arm.
- **D87. multi_r: incremental criterion conditional on r̂ (amendment A1; amends D17 and D61 / audit M6).** Why: in the
  smoke, every candidate PC removed ALONE left validation refusal at ≈ 0.9–1.0 (classifier), because in Qwen2.5 refusal
  is mediated by r̂ while r̂ is intact; one candidate showed classifier refusal 0.906 with marker 0.0, i.e. disruption
  rather than refusal removal. "Lowers refusal on its own" therefore cannot test completeness, and multi_r was not
  built. New rule (`calibrate_b1.step_multi_r`): candidates = the top **6** PCs (was 4), same construction; the
  current set starts as {r̂}, whose validation refusal (classifier and marker) is measured in the same step as the
  baseline; in PC order, candidate c joins iff clf_refusal(r̂ + chosen + c) ≤ clf_refusal(r̂ + chosen) − 0.125 AND
  the cumulative KL_full(r̂ + chosen + c) ≤ 1.5 × KL(refusal_full); at most 2 join; after a join the scan continues
  with the next candidate in PC order against the new current rate; the marker rate is reported for every evaluation;
  all components at α = 1 (D2). Implementation: each round judges, in one classifier load, every remaining candidate
  that passes the KL budget given the current set (candidates over budget are not generated); the first passing one in
  PC order joins and the next round starts after it, which is exactly the sequential rule (≤ 2 loads in practice).
  Unchanged: the overlap rule (max cos with r_h⊥ and harm@L44 / L48 < 0.3, else "not a clean completeness test"), the
  rkm rank nulls (built in s3, not in the smoke) and the completeness row (row 5: KL ≤ 1.5 × KL(refusal_full), refusal
  at or below huihui's level). The superseded record is kept in `calibration_b1.json['amendments']['A1_multi_r']`.
- **D88. Tier-1 scan continued to 90 evaluations (amendment A2; amends D82 / re-audit N9).** Why: after the full
  pre-registered remedy the h_off bin had n_total 14 (5 pool + 9 tier-1) against MIN_BIN 15 (h_off's KL 0.0986 sits at
  the top of the pool's KL range). MIN_BIN is NOT lowered. New rule: if a bin is still thin after the tier-1 scan's 30
  α = 1 evaluations, the SAME scan (same order, same acceptance rules: inside the thin bin's window, overlap screen,
  format checks, α = 1) continues up to **90** evaluations in total, then stops; a bin still short is reported thin
  (its arm cannot reach E). `calibrate_b1.scan_allowed` (pure, tested) gates each evaluation.
- **D89. Recalibrating only the affected steps on the existing smoke tree.** `b1_recalibrate --recalibrate
  multi_r,bins` (launcher `launch/recalibrate.sh`, `RUNB1_RECALIBRATE` default "multi_r,bins", cap 1 h, the smoke's
  30-min PULLED wait on `runB1/smoke/PULLED`) re-runs: multi_r by D87 (its KL and G-FC mass on the calibration pairs
  are added if it is built; h_hooked's validation refusal is carried over, same recipe) and, for bins still thin,
  D88's continuation of the tier-1 scan from the recorded state (scanned KLs, accepted and rejected candidates and the
  evaluation count carry over; existing pool members and fills are kept; new fills continue the bnull numbering). B0,
  import_a2, load, timing and every other calibration record are untouched (tested: every other results file is
  byte-identical, apart from the appended bookkeeping logs stage_seconds.json and judge_timing.jsonl, and every other
  key of calibration_b1.json equal). Then plan_b1 and smoke_summary_b1 rerun; the
  summary recomputes the artefact shas (calibration_b1.json and b1_dirs.pt change). The pre-amendment summary is kept
  as `smoke/results/smoke_summary_b1.pre_D87_D88.json`. A fresh smoke applies D87 / D88 directly.
- **D90. Tier 3 for a bin still thin after the α = 1 tier-1 scan (amendment A3; amends D82 / D88).** Post-smoke,
  pre-freeze; decided after the recalibration at a75f767, on which only bin member counts and KLs were seen (no
  confirmatory read-out). Why: the h_off bin stayed at n_total 14 (5 pool + 9 tier-1) after D88's α = 1 scan to 90
  evaluations found nothing more (h_off's KL 0.0986 is at the top of the pool's range, so few candidates reach it at
  α = 1). MIN_BIN stays 15. Rule (`calibrate_b1.tier3_fill`): for each bin still thin (in order of target KL), J8
  candidates outside the 99 selected pool nulls whose recorded (or tier-1-scanned) α = 1 KL lies ABOVE the bin's
  window, in pool order, are used at α < 1 bisected into the window by D16's tier-2 rule (`kl_match_common`: α = 1
  first, then J9-style bisection, never α > 1), after the overlap screen (D55; candidates already rejected by it in
  tier 1 are skipped), with the format checks (G2 + G-FC mass on the calibration pairs; a recorded G2 failure at α = 1
  does not exclude a candidate, G2 is re-run at the final α); until the bin reaches 15 or 40 further KL evaluations
  (`BIN_FILL_TIER3_CAP`) are spent in all; then it stops and the bin is reported thin if short. Members are tagged
  `tier` 3 (records in bin_nulls; directions in `b1_dirs.pt['bin_fill_tier1']`, the store of every J8-candidate
  direction used by a bin fill; pinned by D80); `null_bins.*.n_tier3` counts them. A fresh smoke applies tier 3 after
  tier 1; on the existing tree `RUNB1_RECALIBRATE=bins bash launch/recalibrate.sh` runs it (D89; the tier-1 scan
  resumes from its recorded state, which at 90 evaluations is a no-op; a tier-3 record also resumes: tried candidates
  are not retried and its evaluation count carries over); every other calibration record and results file is
  unchanged (tested). The rerun is recorded as `amendments.A3_bins`.
