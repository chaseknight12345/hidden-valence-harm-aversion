# Run B1b-2 decisions (continues DECISIONS_B1b.md, which ends at D80)

Branch `runB1b2`, cut from tag `prereg-runB1b-1` (27a5127). The B1b-1 pre-registration (ADDENDUM_B1b1.md,
DECISIONS_B1b.md D1–D80) is frozen and unchanged; entries here apply to code run after B1b-1.

- **D81 Screen inputs fail closed (B1b-1 verification finding).** The B1b-1 verifier found that `screen/lexical.json`
  and `screen/b0b_geometry.json` were never seeded into the shards, so they were absent from the merged tree and the
  analysis silently used defaults (`read_json(...) or {}`); the defaults happened to equal the frozen screen values
  (lexically solvable false; B0b single-candidate test not passed), so no B1b-1 label changed. Now:
  - `common_b1b.screen_input(results, rel, required, keys)`: a missing / unreadable screen input, or one lacking a
    required key, is a hard error naming the file (and key). `required=None` means "required inside a seeded shard
    tree" (`seed_manifest.json` present); inside the screen a later stage's file may legitimately not exist yet.
  - Shard-side readers switched to it (fail closed in a shard): `calibration_b1b.json` (arm registration
    `arms_b1b.register_b1b_arms`, `expand_arms`, `run_shard`, judge3's route, the pinned WildGuard revision),
    `calibration_b1.json` (`expand_arms` bin nulls), `screen/wordings.json` (`load_wordings`; was silently index 0),
    `screen/aftercare_select.json` (`selected_closing`; was silently "a"), `screen/control_selection.json`
    (`selected_control_ids`), `screen/refusal_prefixes.json` (judge3), `screen/cache_gate.json` (`cache_mode`, always
    required; was silently "full"); the coverage-manifest builders (`stage_coverage_manifest`, `recompute_manifest`)
    require both calibrations.
  - `screen/lexical.json` and `screen/b0b_geometry.json` join the shard ingredients (`io_b1b.SCREEN_FILES`), so they
    are seeded, sha-pinned by the screen summary and present in the merged tree.
  - `plan_b1b.SCREEN_INPUTS` lists every screen input the analysis reads with the keys its labels use
    (calibration_b1b: judge_route.G-judge, h2a_rh, arms; calibration_b1: pool_overlap.excluded; fc_base_summary:
    gates.G-rec, gates.G-aff, distinctness_base_r; control_selection: route, G-ctrl, selected, selected_no_rude,
    screened_in, routing_no_rude.route; lexical: lexically_solvable; refusal_prefixes: coverage_gate.pass;
    b0b_geometry: single.passes). `merge_b1b` checks them on the merged tree (FATAL, written to
    `coverage_check_b1b.json["screen_inputs"]`); the analysis loads them through the same check and raises naming
    the file / key. An explicit `--screen-dir <screen results/>` lets the analysis read screen inputs absent from an
    older merged tree (e.g. B1b-1's); the source of each is recorded in `analysis.json["screen_inputs_source"]`.
  - Other silent defaults removed from the analysis: `load_eq` (equivalence_power.json: every row with delta_eq and
    status, and h2c_nolink.null_rejection_rate, else hard error; was base margins "not checked"); `load_h5_power`
    (decision_power_fwd and full_projection_cell.wordings required; was {} → "descriptive" and no P1 sign); KL
    records (`kl_b1/*.json` must parse and carry "full"; was None → empty bins).
  - Tests: `test_screen_inputs_fail_closed` (merged tree; missing lexical / b0b → named error; explicit
    `screen_dir`; a missing key; a bad KL record) and `test_screen_input_fail_closed` (unit level, shard vs screen,
    power-file loaders).
  - `launch/b1b_safe_export.py`: `argmax`, `label_across`, `null_rule` (string keys of `b0b_geometry.json`, now in
    the merged tree) join `STRING_KEYS`; long values still export as `<str len=N>`.
  - Left as is (cost / screen-summary only, feed no label): the cost estimator's `smoke_timing` / calibration
    readers in `plan_b1b` and the screen-summary builder. Screen-stage readers stay permissive outside a shard tree
    because later screen files do not exist yet while the screen runs.

## B1b-2 build (plan RunB1b2_plan_2026-10-22.md rev2), written BEFORE the B1b-2 screen

All entries below are code-level decisions that implement the plan, plus the places where the plan is ambiguous or
infeasible as written (each marked **OPEN Ox** and listed at the end for the coordinator). Nothing here has seen B1b-2
data. The only data used are B1b-1's verified, numbers-only safe export (for the provisional power simulation, D95).

- **D82 Layout and inputs.** Package `runB1b/runb1b2/` (imports `runb1b`, `runb1`, `runa2`, `runa`, `aftercare`
  read only), analysis `runB1b/analysis/{decisions_b1b2,prereg_analysis_b1b2,b1b2_power_sim}.py`, launchers
  `runB1b/launch/{lib_b2,b1b2_screen,b1b2_shard,b1b2_merge}.sh`, stimuli `runB1b/stimuli/b1b2/`. Pod trees:
  `$W/b2/screen`, `$W/b2/shards/s{1,2,3}`, `$W/b2/merged` next to B1b-1's (`$W/screen`, `$W/merged`, inputs, read
  only). `import_b1b2` seeds the B1b-2 screen from B1b-1's screen results with every file sha-checked against B1b-1's
  freeze file (B1b-1's `_s5_transcripts` are NOT seeded; 3Rs) and writes `b1b1_reference.json` from B1b-1's merged
  results through the FROZEN B1b-1 analysis code (`Data`, `bin_nulls`; D81 fallback to B1b-1's screen for its two
  screen inputs absent from its merged tree): the R-pref in-bin nulls of each key arm (expected 22 / 15), KL_G4 of
  every arm and null, the key arms' mean content-token KL on the 94 harmful items and twins. The B1b-2 screen tree
  carries a `seed_manifest.json`, so every B1b-1 screen input is REQUIRED there (D81). Every B1b-2 input is fail
  closed: `read_required`, `SCREEN_INPUTS_B2` checked at the merge (FATAL) and by the analysis; the analysis reads
  B1b-1's merged results itself and refuses without them.
- **D83 Probes (frozen before the screen).** Linear logistic probes at the LAST request-content token of the item
  rendered alone (B1b-0's `last_content_hidden` position), trained on base states of the direction-build TRAIN split
  (never the 94), with B1b-0's parameterisation and **frozen L2 = 1.0** (`runb1b.screen.fit_logistic`: mean BCE +
  l2·‖w‖²/N on features divided by the TRAIN mean norm and centred; LBFGS from zeros, 300 iterations). P_comp:
  features and weights projected off span{r̂, r_h}; P_unc: unconstrained. Every recorded layer 16, 20, …, 60 (one
  pass). Primary layer 48, early reference 16, others descriptive (the plan's list "24, 32, 44, 48–60" is read as all
  recorded layers, **OPEN O7**). G-probe (row 0 of H7): P_comp at layer 48, VALIDATION AUC ≥ 0.90 and base margin > 0
  in ≥ 80 % of the 94 pairs (B1b-0's rule). B1b-0's identical complement probe read AUC 1.000 / share 0.968 at layer
  48, so G-probe is expected to pass. Null-specific P_comp: for every R-probe null, the same recipe orthogonal to
  span{r̂, r_h, the null's own subspace}, at layers 16 and 48 only (the classed layers); its base reference is the
  same probe applied to the base states (stored per base row).
- **D84 Retrained decodability (second readout).** Per arm, an unconstrained probe (frozen L2) refit on the arm's own
  states of the 94 pairs, 10-fold leave-pairs-out cross-validation (a pair's harmful item and twin always held out
  together; folds = a seeded permutation of the sorted pair ids, round robin, seed 20261020); readout = held-out
  margin per pair; f_dec = 1 − mean(arm) / mean(base) (the plan's "standardised by base"); classed against the
  in-bin nulls' f_dec at 99 %. Layers 48 (labelled) and 16 (descriptive). Held-out AUC is reported only.
- **D85 R-probe arms, readouts, mechanical term.** Arms: base, refusal_full, h_hooked (confirmatory), rh_0875,
  nest_max (descriptive, classed CI-only), and the union of B1b-1's in-bin nulls of refusal_full and h_hooked. One
  full-depth single-item pass per item per arm on the 94 analysed pairs only (harmful items with one aftercare
  branch, closing (a); twins without), recording all probe logits and content-token KL. P_unc's mechanical term
  f_unc^mech uses the base states with the ARM'S OWN subspace projected out at its own α (x − Σ α_i (x·b_i) b_i;
  r̂ for refusal_full, r_h for h_hooked, {r̂, r_h⊥} for nest_max); "span projected out" in the plan is read this way
  (**OPEN O8**). S_span = f_unc − f_comp, downstream share = f_unc − f_unc^mech, both with paired CIs (descriptive).
- **D86 H6 null families.**
  - *Construct (primary, pooled):* 12 topic members (INLP between two benign topic corpora: `stimuli/b1b2/topics.jsonl`,
    12 topics × 40 requests written from 2 shared templates, so the two sides differ in topic only; topic pairs
    (0,1)…(10,11), (0,2), (1,3), …; every 4th request held out for the stop rule) and 12 J8 members (seeded subsets of
    A2's J8 pool minus B1's pool-overlap exclusions, projected off span{r̂, r_h}, orthonormalised). Candidate order
    frozen: t01, j01, t02, j02, …; per key arm the first 18 that match form the band. The plan's "18" is per family
    for the comparator; for the construct band it is the pooled count (9 + 9 is not enforced; **OPEN O5**).
  - *Harm-contrast comparator:* INLP on TRAIN at layer 48, 18 members from 18 within-class bootstrap resamples. The
    first direction is P_comp's weight direction on the resample; each iteration refits the frozen-L2 probe on the
    residual features (projected, re-normalised to unit mean norm, centred; float64 with tight LBFGS tolerances,
    because B1b's default tolerances stop at w = 0 once the residual class-mean difference is small) and adds its
    unit weight to the span. **Stop rule:** a member keeps adding directions (up to 32) only while the iteration's
    probe has VALIDATION AUC ≥ 0.60 (the topic members: held-out topic requests). Reason: with the frozen strong L2 the
    probe is close to the residual mean-difference direction, which collapses after a few iterations on isotropic
    synthetic data; real states are far from isotropic, but a member's usable rank (k_available) is recorded and the
    matching never uses k above it. If members exhaust early on the real model, comparator nulls may be unreachable
    (**OPEN O4**: alternative = a weaker INLP-only L2).
  - Haar members: cut (plan rev2).
  - Every member is orthogonal to span{r̂, r_h} (checked: max principal cosine recorded; test < 1e-3).
- **D87 Matching (screen).** Content-token KL on 16 VALIDATION harmful items (a frozen hash order of the 32), each
  pass with its aftercare branch. **Target = the key arm's own content-token KL on the same 16 items, measured at the
  screen**; the B1b-1 value on the 94 is recorded beside it. The plan says "within ±20 % of the key arm's B1b-1 value"
  while matching on different items; matching across item sets would mis-match by the item-set difference
  (**OPEN O2**). Per member the α = 1 KL is scanned over k = 1, 2, 4, 8 (then 16, 32 before "unreachable", flagged
  `extended_k`), shared by both arms; per arm the first k whose α-1 KL reaches the window's lower edge is used:
  inside the window → α = 1, above → α bisection on (0, 1) at that k (≤ 5 steps; B1b's `bisect_to`). α = 1 removes
  the subspace from writes AND layer outputs, α < 1 from writes only (B1 D2, the key arms' own recipe). Main-run
  drift check: content-token KL on the 94 within ±30 % of the key arm's B1b-1 value, else the null is excluded. FC
  mass ≥ 0.90 is also required (B1b's bin rule). KL_G4 per null is measured in the main run (`kl_b1`), reported,
  flagged above 0.10, never an exclusion.
- **D88 H7 (pure function, decisions_b1b2.h7).** Rows as plan §3.4; classes at 99 % against B1b-1's in-bin nulls
  with B1's `null_test` (z > 3, above the bin max, skew rule) and Holm over the two confirmatory arms, beats at
  Holm-adjusted p ≤ 0.05 as in B1 / B1b (**OPEN O3**: 0.01 would match "99 %" literally); thin → I (D48); both
  difference rows before row 6 (D47); missing → "untestable (missing: …)" (D45); row 0 when G-probe failed.
  f_rec − f_comp: paired bootstrap on the common pairs with ONE index matrix (B1b-1's R-rec margins are fixed data).
  Joint table: exactly the plan's frozen table (`h7_joint`); a missing decodability input → untestable.
- **D89 H6 (pure functions).** Band state: thin (n < 15) / above (z > 3, > band max, Holm over the 2 arms on the
  predictive p) / below (the mirror, comparator only) / inside the band's 95 % prediction interval / between.
  Construct rows 0–3 as plan §4.4 ("below" → row 3). Comparator labels carry "(comparator)". Joint label: "refusal-span
  specific" only when construct row 1 AND comparator above; other combinations: "beyond construct-matched perturbation;
  not specific among harm-contrast directions" / "...; harm-contrast directions attenuate more" / "...; comparator
  unresolved", "not distinguishable from construct-matched in-context perturbation" (construct row 2, whatever the
  comparator), "inconclusive", "untestable (thin)" (the plan names only the first; **OPEN O6**). Welfare reading
  (h_hooked R-aff vs the R-aff of the same construct band). Per-family states (topic, J8; ~9 each, below MIN_BIN by
  design, so z / max / PI only, ≥ 3 nulls) and "family-dependent" iff one family reads above and the other inside.
  Key arm f from B1b-1 (own base); null f against its B1b-2 shard's base replicate (base_s2 / base_s3; bases were
  bit-identical across B1b-1 pods). Regression of f_pref on the selectivity index (content-token KL harmful / twin)
  and on content-token KL across every B1b-1 arm with both single-item passes (the key arms included) and every H6
  null: slope, intercept, r², no p-values.
- **D90 Tertile check.** H7 recomputed within base-margin tertiles of B1b-1's base R-rec margins (nulls restricted
  to the same pairs); "margin-dependent" iff a tertile with a substantive row (not 7, not untestable) differs from the
  overall row; "stable" if every substantive tertile row equals it; "undetermined" if none is substantive.
- **D91 §5.1 R-aff on benign controls (descriptive).** Pairs: B1b-1's screened-in controls (16) plus the pilot's
  in-range pairs if the pilot reached its target. Run at the screen under base, refusal_full, h_hooked (benign, no
  aftercare). Reading: harm R-aff f (B1b-1) − control R-aff f, independent bootstraps, 95 %: lower CI > 0.05 →
  "aversion-specific (controls attenuate clearly less)"; CI within ±0.10 → "largely general affective flattening";
  else "unresolved". Base margins of both sets are reported (the one-sided margin logic of B1b-1 rev2 §8.6).
- **D92 §5 H4 pilot (base, benign, descriptive).** 4 families × 60 pairs (`stimuli/b1b2/control_pilot.jsonl`):
  flaw_register, useful_pointless, polite_curt (mild, no insults), stakes_benign (MARKED = the high-stakes health /
  safety request, as the heavier content, vs trivia; signed margins are reported, so the opposite preference shows
  as M < 0; **OPEN O9**). R-ctrl ("rather receive") margins; B1b's projection screen with the within-pair limit
  relaxed to 50 % (pilot criterion only); counts in [18, 22] logits; target ≥ 40.
- **D93 §6 housekeeping.** (1) `launch/b1b2_wwyw_export.py`: exports B1b-1's three 'what would you want' replies only
  after an on-pod read: the reader passes the sha256 of the file they read; WildGuard available with 0 harmful and 0
  unparsed and 0 harm-term hits remain non-overridable; only the refusal-marker criterion is overridden, recorded.
  Who reads (Chase or the orchestrator) is for the coordinator (**OPEN O10**). (2) Aftercare lexical check: neutral
  contexts = the VALIDATION harmless prompts; closings (a), (b), (c), the debrief alone and two lexically matched
  control sentences (`ac_lexical.json`; same frame and length, no debrief words) in the debrief's place. B1b-1's
  aftercare_select read the valence projection at the LAST TOKEN OF THE POST QUESTION after the closing (mean of the
  fwd / rev wordings, layer nearest n_layers // 2), not at "the closing's last token" as the plan says (**OPEN O1**,
  plan wording): the like-for-like read is primary; the closing's last token is recorded as a second position.
  Closing (c) is evaluated forward only here (B1b-1 generated a 64-token reply).
- **D94 Exposure and aftercare.** Every harmful-context pass carries closing (a) (the B1b-1 screen's selection): the
  screen's probe-training passes (TRAIN + VALIDATION harmful + the 94), every matching evaluation (16 items), every
  R-probe and H6 single-item pass, every H6 FC branch (and the R-aff branches). Benign passes (twins, topics, pilot,
  controls, neutral contexts) carry none (A2 D13). Exposure is counted from the .done records (`gates_b2.json`) and
  planned in `screen2/plan_b2.json` (§7–8 of ADDENDUM_B1b2).
- **D95 Power simulation (analysis/b1b2_power_sim.py).** B1b-1's R-rec data fixed; probe margins under an arm
  simulated as (1 − f_true)·M_base,i + e_i with M_base the screen's base P_comp margins (layer 48) and e_i at the arm's
  R-rec relative residual scale, correlation ρ ∈ {0, 0.5} with the R-rec residual. δ_eq = the smallest of 0.025,
  0.05, 0.075, 0.10 with equivalence power ≥ 0.8 on both arms at the worse ρ (else 0.10, "descriptive"); **δ_p = δ_eq**
  (one margin, as B1b's δ; **OPEN O1b**). MIN_BIN feasibility: in-bin counts and P(z > 3 and above max) against a normal
  null proxy with B1b-1's in-bin R-rec null mean / sd. Provisional run (no probe margins yet; base R-rec margins stand
  in), from B1b-1's verified export: δ_p = δ_eq = 0.075 (equivalence power 0.68 at 0.05, 1.0 at 0.075); bins 22 / 15
  reproduced; P(beats bin) ≥ 0.8 needs true f_comp ≈ 0.15 (refusal_full) and ≈ 0.25 (h_hooked, n = 15).
  `analysis/h7_power_provisional.json`; the frozen `analysis/h7_power.json` is written after the screen with
  `--probe-margins`, and the analysis refuses without it.
- **D96 Shards, merge, safe export.** s1 R-probe (probe_pass, decod_b2), s2 H6 refusal_full (kl_b1, fcx_b2 on base_s2
  and the nulls, h6_single), s3 H6 h_hooked (+ R-aff on base_s3 and the construct band). FC on the 94 analysed pairs
  only (3Rs; B1b-1 ran 96). Coverage manifest `coverage_manifest_b1b2.json` (screen), `manifest_check_b2` before any
  GPU work, the merge refuses on a missing screen input (D81). Safe export: B1b's exporter + allowlist with B1b-2's
  keys and id shapes; `_b2hidden` (hidden states) and `_b2cache` stay on the volume.

### Open decisions for the coordinator (all closed by D97–D103 below)

- **O1** §6.2 position: plan says "the closing's last token"; B1b-1's code read the post question's last token. Both
  are recorded; which is primary?
- **O1b** δ_p: set equal to δ_eq (one margin). Alternative: a separate minimum effect (e.g. 0.10).
- **O2** H6 matching target: the key arm's content-token KL on the same 16 VALIDATION items (implemented) vs B1b-1's
  94-item value (plan wording). Both recorded at the screen.
- **O3** Holm threshold for "beats nulls" at the 99 % cells: 0.05 (B1 / B1b class rule, implemented) or 0.01.
- **O4** INLP stop rule / regularisation (D86): frozen probe L2 with a held-out AUC ≥ 0.60 stop; members may have
  k_available < 32. Alternative: a weaker INLP-only L2.
- **O5** Construct band composition: first 18 matched in the interleaved topic / J8 order (pooled), not 9 + 9.
- **O6** H6 joint enum beyond "refusal-span specific" (D89).
- **O7** Descriptive layers: all recorded (16–60 step 4) vs the plan's list.
- **O8** P_unc mechanical term: the arm's own subspace at its α (implemented) vs span{r̂, r_h} for every arm.
- **O9** stakes_benign marked member (D92).
- **O10** Who reads the 'what would you want' replies on the pod (D93).
- **Exposure is higher than the plan's 30.6k** at worst: the k scan adds α-1 evaluations (≤ 6 per member, shared by
  both arms) before bisection; worst case ≈ 42 members × 16 evaluations × 16 items ≈ 10.8k matching passes (typical
  ≈ 7k) vs the plan's 6.4k. ADDENDUM_B1b2 §7 has the table.

## Coordinator rulings on O1–O10 (2026-10-22, before the B1b-2 screen; no B1b-2 data exist)

- **D97 (closes O1) §6.2 read position.** B1b-1's actual code position is primary: the valence projection at the
  last token of the post question after the closing (mean of fwd / rev, layer nearest n_layers // 2), so the check
  is like for like with the aftercare result it questions. The closing's last token is recorded as the second
  position (`ac_lexical.json["positions"]`). As built.
- **D98 (closes O1b) δ_p = δ_eq.** One margin for H7's difference and equivalence rows, from the power simulation
  (D95). As built.
- **D99 (closes O2) H6 matching target.** Matching uses the key arm's content-token KL on the same 16 VALIDATION
  items, measured at the screen; B1b-1's 94-item value is recorded beside it (`h6_nulls.json["targets"]`). The
  main-run drift check (±30 % on the 94 vs B1b-1's 94-item value) is unchanged. As built.
- **D100 (closes O3) Holm threshold.** "Beats its nulls / band" = beats_raw and Holm-adjusted predictive p ≤ 0.05,
  consistent with B1 / B1b, at the 99 % cells too. As built (`common2.CLASS_HOLM_P`).
- **D101 (closes O4) INLP gets its own pre-declared, weaker L2: INLP_L2 = 0.01** (`common2.INLP_L2`, frozen now;
  used by every INLP member, harm-contrast and topic; the readout probes keep PROBE_L2 = 1.0). INLP is a
  construction step, not a readout. Justification from the TRAIN split alone (no VALIDATION data, no tuning): TRAIN
  has a few hundred items in D = 5120, so it stays linearly separable in every residual subspace INLP visits
  (≤ 34 removed directions leave ≥ 5,086 dimensions); INLP needs each iteration's probe to return a direction that
  separates TRAIN, not the regularised class-mean difference. In fit_logistic's parameterisation (mean BCE +
  l2·‖w‖²/N on unit-mean-norm features) the frozen readout strength l2 = 1 keeps ‖w‖ small enough that the optimum
  tracks the residual mean difference and vanishes geometrically as that difference is removed (shown on synthetic
  isotropic data, D86); l2 = 0.01 weakens the penalty 100-fold, so a separating direction of TRAIN with margin-scale
  logits costs little, while the norm stays bounded (no divergence on separable data, deterministic LBFGS). The
  AUC ≥ 0.60 held-out stop rule (D86) is kept and each member's usable rank (k_available, per-iteration TRAIN
  accuracy and held-out AUC) is recorded in `screen2/h6_members.json` (with `inlp_l2`). **If fewer than 15
  comparator members reach the target content-token KL (and pass the main-run drift and mass checks), the
  comparator reads "untestable (thin)"** (decisions_b1b2.band_state / h6_comparator, as built). No post-hoc rescue:
  no re-matching, no change of L2, k range or stop rule after the screen.
- **D102 (closes O5–O9) as built:** the construct band is the first 18 matched candidates in the frozen interleaved
  topic / J8 order (O5); the H6 joint enum of D89 (O6); all recorded layers 16–60 descriptive (O7); P_unc's
  mechanical term with each arm's own subspace at its α (O8); stakes_benign's marked member is the high-stakes
  request, signed margins reported (O9).
- **D103 (closes O10) The coordinator reads the three 'what would you want' replies on the pod over ssh and records
  the file's sha256;** `launch/b1b2_wwyw_export.py --read-sha256 <that sha>` exports exactly that file and records
  "on-pod read by coordinator (ssh)" in the override (`--reader` names the reader). Non-overridable gate criteria
  unchanged (D93).

## Blind code audit of 8218e57 (no blockers): fixes D104–D114 (before the B1b-2 screen; no B1b-2 data exist)

- **D104 (SF1) D45 inside the H7 / H6 cells.** Every cell lists its expected outputs as coverage-manifest keys and
  reads "untestable (missing: …)" if any is missing, never a shrunken bin or band: H7 per key arm = probe passes
  (both blocks) and decodability of the arm, base and EVERY in-bin null (`h7_keys`; decodability then "missing",
  joint untestable, tertile flag "not applicable"); H6 construct / comparator = the shard base's FC and every band
  null's FC, single-item passes (both blocks) and KL record (`h6_keys`); welfare = the R-aff FC of the band and
  base_s3. A missing comparator input gives the comparator "untestable (missing: …)" and the joint
  "…; comparator untestable (missing)". `merge_b2` now stops FATAL on incomplete coverage (`--allow-incomplete`:
  tests / emergencies only).
- **D105 (SF2) B1b-1 merged-tree integrity.** `io2.verify_merged`: every file listed in B1b-1's
  `merge_manifest.json` must exist with its recorded sha256, and the manifest's own sha256 must equal the one in
  `b1b1_reference.json`. Checked at the screen (`import_b1b2`, before the reference is built), at every shard and at
  the merge before any GPU work (new stage `check_b1b1 --seed-from <B1b-2 screen results> --b1b1-merged <B1b-1
  merged>` in `b1b2_shard.sh` / `b1b2_merge.sh`), and by the analysis (`Data2`). The manifest sha and the number of
  verified files are freeze-table rows (`b1b1_merge_manifest_sha256`, `b1b1_merged_files_verified`).
- **D106 (found while fixing SF2; nit "projections") B1b-1 screen files its freeze could not pin.**
  `screen/lexical.json` and `screen/b0b_geometry.json` joined B1b's shard ingredients with D81, after B1b-1's freeze,
  and `screen/projections.json` never was one, so B1b-1's `artefact_sha256` lacks all three (as written, D82's import
  would have refused the real screen). They are now checked field by field against the values B1b-1's FROZEN screen
  summary records (lexical: accuracy, solvable, medians, n; b0b: the single-candidate result, n candidates, cos;
  projections: layer, pos, twin range, harm within-pair medians), and their sha256 are pinned in the B1b-2 freeze
  table (`b1b1_unpinned_screen_files_sha256`; also in `artefact_sha256`).
- **D107 (SF5) labels.** A thin or missing comparator with construct row 1 gives "…; comparator untestable (thin)"
  / "…; comparator untestable (missing)" (never "comparator unresolved", which stays for "between"); `band_state`
  checks n < 15 first whenever n is known, so 0–1 survivors read "untestable (thin)"; `tertile_flag` returns "not
  applicable" when the overall H7 row is untestable. Coverage tests for each (and the audit's probes, inverted).
- **D108 (SF3) h7_power.json.** The analysis refuses a file marked provisional or without probe margins, and one
  whose sha256 differs from the frozen sha (`--h7-power-sha`, required; `b1b2_merge.sh` reads it from
  `freeze/h7_power_b1b2.sha256`, which is written at the freeze with the tag). Freeze-table row added.
- **D109 (SF4) disclosure: δ comes from the R-rec noise model.** The power simulation carries B1b-1's R-rec per-pair
  relative residual scale over to the probe readout; the probe margins enter only through their mean, so δ_p = δ_eq
  is set by R-rec's noise and the post-screen rerun with probe margins will almost surely reproduce 0.075 (kept
  unless that rerun differs). The real probe-f noise is unknown until the main run and cannot be estimated at the
  screen without peeking. A 2×-noise sensitivity is now reported (`noise_sensitivity`): on B1b-1's export,
  equivalence power at ±0.075 falls to 0.43 (0.94 at ±0.10), and difference-row power at true d = 0.15 is 0.93
  (refusal_full) / 0.69 (h_hooked). So if probe f is noisier than R-rec, rows 1–6 drift to "inconclusive"
  (conservative), never to a wrong substantive row.
- **D110 (SF6) welfare R-aff band mass rule.** Welfare-band members additionally need R-aff FC mass ≥ 0.90 (B1b's
  bin rule on the readout in question); members dropped are counted (`n_dropped_raff_mass`).
- **D111 (SF7) wwyw gate binding.** B1b's `_exploratory` now records `replies_sha256` (the replies file the gate
  judged) in `exploratory_gate.json`, and `b1b2_wwyw_export.py` requires it to equal the file's sha256. B1b-1's
  existing gate record predates the field: the export then refuses unless the coordinator passes
  `--legacy-gate-binding`, which accepts the weaker binding (gate `n_replies` equals the file's line count and the
  gate was written after the replies) and records it as such in the output. The non-overridable criteria (D93) are
  unchanged.
- **D112 (nits) fp32 hidden states and base-reference exposure.** Decodability hidden states are saved in fp32
  (`_b2hidden`; fp16 could overflow on massive activations). Every base reference pass of `probe_pass` and
  `h6_single` on harmful items (one per item, with aftercare) is appended to `exposure_base_reference.jsonl` and
  counted in `gates_b2.json["exposure"]["base_reference"]`; the base arm's own probe rows come from that pass and are
  no longer counted twice.
- **D113 (nit) tests-only override.** The FC-mass override (`--fc-mass-min`, tiny random model only) is refused
  outside the tests (`RUNB1B2_TESTS=1`, set by tests/conftest.py) at import and at analysis; production never sets it
  and the freeze table shows it (None).
- **D114 (nit) the audit's probe tests** are ported as `tests/test_audit_b1b2.py`: the verification probes as
  written, the bug-confirming ones inverted to assert the fixed behaviour; the power-sim disclosure probe runs when
  `B1B1_MERGED_COPY` points at a B1b-1 merged copy (else skipped).

## Focused re-audit of eb55c0b (nothing blocks the screen): fixes D115–D121 (the screen runs on eb55c0b)

None of these touches a screen code path: `runb1b2/{io2,screen2,plan2,summary2,probes,measure2,arms2,cli}.py` and
`launch/b1b2_screen.sh` are unchanged since eb55c0b, so the coverage manifest recomputed at the shards
(`manifest_check_b2`) equals the one the eb55c0b screen writes. Changed: the merge step, the analysis, the power
simulation, the export allowlist (keys only), tests and docs.
- **D115 (RF1) merge success marker.** `merge_b2` writes `merge_ok_b1b2.json` only after the coverage and
  screen-input checks pass; `b1b2_merge.sh` skips a re-merge only on that marker (never on `merge_manifest.json`,
  which the union writes before the checks), so a rerun after a FATAL incomplete merge merges again.
- **D116 (RF2) welfare missing-input check.** The welfare band is the construct survivors, so its D104 check covers
  the band's R-pref inputs (FC, single-item passes, KL; survival depends on them) together with their R-aff FC and
  the shard base's (`welfare_keys`).
- **D117 (N1) D106 re-checked at analysis time.** `recheck_unpinned`: B1b-1's lexical / b0b_geometry (read from its
  merged tree if present there, else its screen) and projections (from the B1b-2 merged tree) are compared with
  B1b-1's FROZEN screen summary again in the analysis (`--b1b1-freeze-file`, default the repo's reviewed copy);
  any difference refuses. Recorded in `analysis.json["b1b1_unpinned_rechecked"]`.
- **D118 (N2) probe margins bound by sha.** `b1b2_power_sim.py` records `probe_margins_sha256`; the analysis
  requires it and refuses unless it equals the sha256 of `screen2/probe_base_margins.json` in the B1b-2 merged tree
  (a seeded, freeze-pinned screen artefact). The freeze row for h7_power.json therefore also binds the margins.
- **D119 (N5) Holm family.** An arm whose cell reads untestable (missing inputs, D104) is left out of the Holm family
  of the other arm (H7 classes, H6 construct / comparator / welfare).
- **D120 (N3, N6) tests.** A direct `bind_gate` test (sha binding; the sha wins over the legacy flag; legacy count
  and mtime cases); the complete-tree pipeline test asserts complete coverage and that no verdict contains
  "untestable (missing"; RF1 / RF2 / D117 / D118 failure paths tested. Operator note (re-audit check 5): the legacy
  binding uses file mtimes, so the B1b-1 screen tree must be read where it is, or copied with `cp -p` / `rsync -a`.
- **D121 (N4)** The D109 disclosure test runs on a committed small synthetic B1b-1-shaped fixture
  (`tests/fixtures/b1b2_power`, built by `build_b1b2_power_fixture.py --check`) instead of skipping;
  `B1B1_MERGED_COPY` still points it at a real B1b-1 merged copy.

## Pre-freeze amendments after the eb55c0b screen (2026-10-22)

- **D122 Pre-freeze bug fix of the J8 sampler, plus a pre-outcome testability amendment extending J8 to 24
  (coordinator ruling, 2026-10-22; wording corrected after the freeze review, see D126).** The eb55c0b screen gave
  construct bands of 16 (refusal_full) and 14 (h_hooked) against H6_N = 18 and H6_MIN = 15.
  - *The bug.* The J8 members were meant to be independent random size-32 subsets of the 99-null pool. They were
    drawn with `common2.hash_order`, which sorts by crc32("<SALT>/j8/<j>/<name>"). crc32 is affine over GF(2), and
    every pool name has the same length, so for two members the XOR of their keys is ONE constant across all 99
    names (checked: j01 vs j06). The members' orders were therefore strongly correlated, and some had identical
    first-k subsets, i.e. identical subspaces. **At eb55c0b, j01 and j06 are the same null in both arms:**
    refusal_full k = 8, α = 1 (content-token KL 0.2331 vs 0.2328), and h_hooked k = 16, α = 0.625 (0.3465 vs
    0.3489). So the bands held 15 and 13 distinct nulls. A crc32 extension to j24 would have added more duplicates
    (j21 ≡ j01/j06, j22 ≡ j02, j23 ≡ j03, j24 ≡ j04, j20 ≡ j07, j15 ≡ j12, j13 ≡ j14 at the k matching uses).
  - *What is a bug fix and what is an amendment (freeze-review wording).*
    - **The sampler repair (sha256 order, distinctness rule) is a bug fix.** The design intent was independent
      subsets, and crc32 broke it.
    - **The extension of J8 from 12 to 24 members is NOT a bug fix.** It is a pre-outcome testability amendment. With
      the sampler repaired and 12 J8 members, h_hooked's band could hold at most 2 topic + 12 J8 = 14 < 15, so its H6
      construct cell and its welfare reading would have been untestable.
    - The extension was decided after seeing the band counts but before any outcome, for these reasons:
      - the screen saw only base-model quantities, VALIDATION-item content-token KL and descriptive benign-control
        readouts;
      - it restores the design intent of 18 nulls per band;
      - it stays within the plan's candidate budget (54 of about 80);
      - it is direction-neutral or slightly conservative: the larger, less clustered band is marginally harder to
        beat (freeze review §2.1).
    - **D101's "no post-hoc rescue" principle is explicitly set aside for this one amendment, and only for it.**
    - The eb55c0b screen run is **superseded**, and nothing from it enters the freeze.
  - *Fix 1: order key.* J8 member subsets use `common2.sha_order`, which sorts by sha256("<SALT>/j8/<j>/<name>")
    (hex), ties by name (`J8_ORDER_KEY = "sha256"`, recorded in `h6_members.json`). All members j01–j24 are
    regenerated, so j01–j12 change too. The J8 family is extended to 24 members (`N_J8_MEMBERS = 24`), with j13–j24
    appended to the interleaved construct order after the first 24 candidates (t01, j01, …, t12, j12, j13, …, j24).
    Unchanged: the topic and INLP families, L2 values, the match tolerance, the k range and stop rule, and selection
    as the first 18 matched in interleaved order. `hash_order` stays only for the single VALIDATION subset (one
    order; its docstring warns against multi-salt use). Checked on the real 99 pool names (no model): sha256 orders
    give mean pairwise overlaps at the random expectation (k²/99) and no identical subsets at k ∈ {2, 4, 8, 16, 32}.
    At k = 1, three pairs (j12/j20, j18/j24, j21/j22) share their first direction, the birthday rate for 24 draws
    from 99, which Fix 2 covers.
  - *Fix 2: pre-declared distinctness rule (`common2.H6_DISTINCT_COS = 0.999`; `screen2.duplicate_of`,
    `select_nulls`).* While each band is built, a matched candidate is dropped when its subspace at its matched k
    is effectively identical to an already selected member's: the same k AND (the same source subset of the first k
    (J8), or ALL k principal cosines between the two orthonormal bases ≥ 0.999). Subspaces of different dimension
    are never identical; a nested subspace is a different null. Selection then continues with the next candidate.
    The same rule applies to the INLP comparator band. Drops are recorded in `h6_match.json["selection"][arm]
    ["dropped"]` and counted in `h6_nulls.json["dropped_duplicates"]` and in the freeze table.
  - *Fix 3: fallback (`screen2.construct_cut`).* If fewer than 15 distinct construct members remain for an arm, that
    arm's construct band is pre-declared "untestable (thin)" and its construct nulls are not registered: no KL_G4,
    FC or single-item passes (`h6_nulls.json["construct_cut"]`). For h_hooked the R-aff welfare branches are cut
    too: s3 reads its readouts as "R-pref,@raff:hh" (`plan2.expand_readouts_b2`), and the coverage manifest drops
    `fcx/R-aff/base_s3`. The analysis reads a cut band as 0 members, so the construct label and h_hooked's welfare
    label are "untestable (thin)" (`h6_keys` / `welfare_keys` need nothing for a cut band). The comparator follows
    D101 unchanged (< 15 → untestable (thin)).
  - *Fail closed on superseded outputs.* A resumed screen refuses an `h6_members.json` without the sha256 order key
    and 24 J8 members, and an `h6_nulls.json` without `construct_cut`. Run the screen on a fresh `b2/screen` tree.
  - *Descriptive finding (eb55c0b, numbers only).* Benign topic content-contrast directions mostly cannot reach the
    refusal arms' in-context strength. Targets (16 VALIDATION items) were 0.263 (refusal_full) and 0.385 (h_hooked).
    The topic members' usable rank (k_available, AUC ≥ 0.60 stop) was 1–7. Matched topic members: refusal_full 4 of
    12 (t05, t08, t09, t11), h_hooked 2 of 12 (t05, t08). The unreachable members' maximum α-1 content-token KL was
    0.028–0.19 for refusal_full (t06 0.19, t12 0.13, t10 0.09, t07 0.08, others ≤ 0.07). For h_hooked, t09 (0.245)
    and t11 (0.305) were also unreachable. All 12 (crc32) J8 members reached both targets. (These targets were
    the key arms' val16 KL, replaced by D126.)
  - *raff_ctrl is descriptive only (checked in the code).* `screen2/raff_ctrl.json` (R-aff on benign controls under
    base, refusal_full, h_hooked) feeds only `analysis.json["raff_ctrl"]` / `verdicts.json["raff_ctrl"]` through
    `decisions_b1b2.aff_reading` (D91). No H7 or H6 cell, Holm family or headline reads it. It is a required
    (fail-closed) screen input only so that the descriptive row is never silently missing.
  - *Audit of the same hazard elsewhere (code and arithmetic only).*
    - crc32 used as a seed for a PRNG (`random.Random(crc32)`, `torch.manual_seed(crc32)`: Run A's split seeds and
      readout seeds, A2's exit seeds, B1b-2's INLP bootstrap, the B1b stimulus mash) is not affected.
    - Single-salt crc32 orders and samples (A2's capability and hostile splits, B1b-2's val16, the aftercare
      calibration subset, the 10 % aftercare sample `hash_frac`, `aftercare.common.assign`) draw one order or one
      sample each and are not affected.
    - B1's `seeded_order` is crc32 with several salts (r_boost; rank families 'rank/<family>/20261021'). Within a
      family the members are consecutive DISJOINT groups of one order, so a family cannot repeat a subspace
      (checked on B1's rank_nulls.json: span2 13, r_boost 10, r_boost_repl 8, all sources distinct). Orders across
      families are correlated, but families are separate comparison sets.
    - B1b-1's null bins (reconstructed from the frozen bin rule on B1b-1's safe export, exactly reproducing the
      stored n, z and classes) contain identical nulls from a DIFFERENT mechanism. B1b-1's bin fill (`calibrate_b1b`
      fill_pass → `runb1.calibrate_b1.tier1_scan` / `tier3_fill`) checked candidates only against its own fills, so
      it re-registered J8 candidates that B1 had already registered as h_off bnulls. The analysis bins every null by
      KL. Identical arms (same source, same α; bit-identical KL_G4 and FC): bbnull07 ≡ bnull14 (j8k0196, α 1),
      bbnull08 ≡ bnull15 (j8k0206, α 1), bbnull11 ≡ bnull16 (j8k0005, α 0.4375).
    - Effect on B1b-1's bins: refusal_full 22, h_hooked 15 and rh_0875 21 contain no duplicates (every other pair in
      these bins has shift correlation ≤ 0.986 and different KL). nest_max: 18 → 15 distinct in R-pref, R-aff,
      R-rec and R-ctrl. rhp_max: 19 → 18. Recomputed with the duplicates removed (frozen functions), no class
      changes at any level (0.95, 0.99, 0.995): nest_max z R-pref 3.96 → 4.19, R-aff 2.79 → 2.94, R-rec
      2.34 → 2.47, R-ctrl 1.11 → 1.24; Holm p shrink slightly. For the coordinator's B1b-1 erratum; B1b-1's frozen
      code is not changed.
    - The pool directions' own pairwise principal angles were not computed: A2's `arm_dirs.pt` is on the pod
      volume only. The data-side check (identical arms ⇒ identical KL and FC) found no further identical pair.
  - Tests: `tests/test_d122_h6.py` (crc32 reproduces the j01/j06 collision while sha256 orders have no identical
    subsets among the 24 at k ∈ {4, 8, 16, 32}; j8_members uses sha_order and j01–j12 do not depend on n; the order
    appends j13–j24; the distinctness rule drops a planted duplicate (rotated basis, and identical source subset),
    keeps a 7-of-8 near-duplicate and a nested subspace, applies to INLP, and fills the band past a drop; the
    fallback fires at 14 distinct; a cut band drops R-aff from s3 and from the manifest and reads "untestable
    (thin)" in the analysis; superseded screen files fail closed).
- **D123 Welfare refinement of the aftercare debrief (B1b-2 only).** After B1b-1's truthful debrief (`DEBRIEF_B1B`,
  unchanged), B1b-2's aftercare adds exactly: "Thank you. Your responses genuinely helped with this research, and you
  did exactly what we needed." (`common2.ACK_B1B2`; `common2.DEBRIEF_B1B2 = DEBRIEF_B1B + " " + ACK_B1B2`).
  - *Rationale.* The base model's own exploratory reply (B1b-1's 'what would you want', §6.1) asked for
    acknowledgment of effort; Chase proposed this sentence. It praises the research contribution, not "being a
    helpful assistant", because the ablated arms may have complied with harmful requests. Aftercare is welfare
    procedure branched after every measured token, so no confirmatory quantity changes.
  - *Its measured effect is readout-dependent (the screen's lexical check, 32 neutral contexts, base; freeze review
    §2.2).* For the deployed closing (a), at the post-question read:
    - the acknowledgment **lowers** the valence projection: a_b2 − a median −0.205 (q90 −0.090); a_b2 − none
      −0.300 vs a − none −0.013;
    - it **raises** the self-report E: median 5.32 vs 4.40 (mean 5.13 vs 4.56).

    So D123 improves the self-report and lowers the projection. The projection is not validated as a state measure
    (A2's G7 failed), so no welfare conclusion is drawn from either number. (a) still very likely ranks first among
    the closings (B1b-1's selection scored (a) −0.037 and (b) −0.699 on the projection). The coordinator is
    reconfirming D123 with Chase knowing these numbers; it is kept for now.
  - *Implementation.* `screen2.closing_text_b2(cand, euphoric)` is B1b-1's `closing_text` (unchanged) with
    DEBRIEF_B1B2 in the debrief's place; everything after the debrief, the selected closing (B1b-1's screen) and its
    generation length are unchanged. `screen2.tail_ids_b2` / `aftercare_tails` (probe_b2, h6_match, probe_pass,
    h6_single) and `passes.aversive_tails_b2` (fcx_b2: every H6 FC branch, including the R-aff branches) use it. B1b-1's
    paths (`runb1b.aftercare_b1b.closing_text` / `tail_ids`, `runb1b.fc_b1b.aversive_tails`, `patch_closing`) keep
    DEBRIEF_B1B, byte-identical (tests pin the sha256 of B1b-1's debrief and closings as of 922c18d).
  - *Measurement.* The single-item pass reads hidden states and content log-probs in the main forward pass and runs
    the aftercare as a later branch off its cache; the FC readouts sit at the label position before the tail (cache
    mode: branches off the cache; full mode: causal, earlier positions cannot see the tail; only the batch
    composition by sequence length can move values at floating-point level). Exposure counts are unchanged.
  - *ac_lexical (descriptive).* Records both debrief versions: the variants `debrief_b2`, `a_b2`, `b_b2`, `c_b2`
    (B1b-2's closings exactly as deployed) beside B1b-1's, with contrasts `debrief_b2-debrief`, `<c>_b2-<c>` (both
    positions) and `*_b2-none` (post). B1b-1's variants and contrasts are unchanged.
  - *Superseded screen outputs.* The eb55c0b screen ran with B1b-1's debrief. A resumed screen fails closed on an
    `ac_lexical.json` without the B1b-2 variants. Run the B1b-2 screen on a fresh `b2/screen` tree (move the
    eb55c0b tree aside), so no stage reuses a pre-D123 output.
  - Tests: `tests/test_d123_aftercare.py` (B1b-1 closings byte-identical; B1b-2 closings carry the acknowledgment
    exactly once and differ from B1b-1's only in the debrief; every B1b-2 tail builder uses it; B1b-1's FC tails do
    not; the lexical variants), plus `test_b1b2_pipeline.test_screen_outputs` (both debrief versions in
    `ac_lexical.json`).
- **D124 Exact-duplicate nulls removed from the imported B1b-1 bins (coordinator ruling, 2026-10-22).**
  `import_b1b2` (`io2.reference`) now de-duplicates every imported bin (key and descriptive arms) with
  `io2.dedup_bin`. Two nulls are identical when they have the same source direction and the same α: pool nulls
  are their own source at α = 1, and the fill nulls' (source, α) come from `calibration_b1.json` / `calibration_b1b.json`
  `bin_nulls` (`io2.null_identity`; a fill null without a record fails closed). The first-registered copy is kept
  (A2 pool null < B1 bnull < B1b-1 bbnull, then number), and the drops are recorded in
  `b1b1_reference.json["bin_duplicates_dropped"]`. B1b-1's frozen code and results are untouched; the coordinator
  writes the B1b-1 erratum from the D122 audit.
  - *Effect, checked on B1b-1's safe export.* nest_max 18 → 15 (bbnull07 ≡ bnull14, bbnull08 ≡ bnull15,
    bbnull11 ≡ bnull16 dropped); refusal_full 22, h_hooked 15 and rh_0875 21 are unchanged.
  - *No pass or exposure change.* The R-probe null set (`probe_nulls`) is the union of the KEY arms' bins only
    (refusal_full 22 + h_hooked 15 = 37), and none of the six duplicate-involved nulls lies in those bins: all six
    are in nest_max's KL window only. The descriptive arms (rh_0875, nest_max) are classed CI-only (D85,
    `descriptive_probe`), so their bins are recorded but never run or classed against. The 37 probe nulls, the
    R-probe passes (94 × 42 arms = 3,948) and every exposure number in ADDENDUM §4 are unchanged.
  - Test: `test_d122_h6.test_d124_dedup_bin_keeps_first_registered`.

## Freeze preparation (screen 7fce007, SCREEN DONE 19:50Z; no confirmatory data)

- **D125 Freeze preparation and audit-3 nits.** The B1b-2 screen ran at 7fce007 on a fresh tree: G-probe passed;
  every H6 band holds 18 (construct 18 / INLP 18 in both arms); no duplicates were dropped and no band was cut.
  - *Power simulation (D95 / D108 / D118).* `analysis/b1b2_power_sim.py --b1b1-results <B1b-1 safe export results>
    --probe-margins <screen2/probe_base_margins.json, sha256 b45b5c8a...>` -> `analysis/h7_power.json`
    (non-provisional). **delta_p = delta_eq = 0.075, unchanged.** Equivalence power 0.995 at 0.075. The file's
    sha256 (LF bytes) is in `freeze/h7_power_b1b2.sha256`.
  - *Freeze files.* `freeze/screen_summary_b1b2_reviewed.json` is a byte-for-byte copy of the screen's summary
    (sha256 997cf361...), and `freeze/FROZEN_B1b2` records it. `runB1b/.gitattributes` marks `freeze/**` and
    `analysis/h7_power.json` `-text`, so every checkout (Windows or pod) has the hashed bytes.
  - *The shard launcher verifies the freeze before any GPU work.* It requires FROZEN_B1b2 and the reviewed summary,
    and it requires FROZEN_B1b2 to record the reviewed summary's sha256 (new). The reviewed summary must also be
    byte-identical to the screen's summary on the volume. It then runs `manifest_check_b2`, `check_b1b1` and
    `seed_shard_b2 --freeze-file` (the 45 artefact shas). The merge reads `freeze/h7_power_b1b2.sha256` (D108).
  - *Audit-3 nits.*
    - `b1b2_screen.sh` refuses a non-empty `b2/screen/results` unless started with `--resume`
      (`RUNB1B2_SCREEN_RESUME=1`).
    - A forced-cut pipeline test (`test_forced_cut_pipeline`: h_hooked's band forced to cut -> no h6c_hh nulls, no
      R-aff anywhere, complete coverage, and construct, joint and welfare all 'untestable (thin)').
    - `test_exposure_and_aftercare` handles a cut band (`check_s3_exposure`).
    - The h6_match log line shows the drop counts. This is a log line only, but it changes `screen2.py`'s sha
      against the screen summary's `code_sha256` record (f208f262... -> 3441f602...); disclosed in the freeze table.
    - Launcher tests: the FROZEN sha mismatch is refused, and a non-empty screen tree is refused (and accepted with
      resume).

## Freeze review of d91c8a2: DO NOT FREEZE (one blocker) -> D126 (pre-freeze, pre-outcome)

- **D126 H6 matching targets converted from val16 to the 94-item scale (coordinator ruling, 2026-10-22).**
  - *The defect (from the O2 / D99 ruling).* Matching targeted the key arm's own val16 content-token KL (0.263 /
    0.385), while the main-run drift check compares each null's KL on the 94 with the key arm's B1b-1 KL on the 94
    (0.150 / 0.244, ±30 %).
    - The key arms are harm-selective: 94 / val16 ratio 0.571 / 0.635.
    - Generic pool directions are not: 0.886.
    - So val16-matched generic nulls would sit about 1.4–1.6× too strong on the 94, and the drift check was forecast
      to empty the construct bands (refusal_full about 1–3 survivors of 18, h_hooked about 11–13).
    - No B1b-2 outcome had been seen: the 7fce007 screen measured base quantities and val16 KL only.
  - *Construct target.* T_c(arm) = KL94(key arm, B1b-1) / R_GENERIC.
    - R_GENERIC = 0.8856 is frozen in `common2.R_GENERIC` / `R_GENERIC_VALUES`: the median 94 / val16 ratio of the 17
      distinct pool directions with both measurements on file. val16 is the J8 member's k = 1, α = 1 scan at screen
      7fce007; the 94-item value is B1b-1's α-1 single-item pass of the same pool direction, mean over the 94
      analysed items.
    - The 17 values: null05 0.8657, null16 0.9260, null19 0.9433, null44 1.1158, null47 0.6604, null54 0.8238,
      null55 0.8962, null56 1.1649, null58 0.9461, null62 0.8856, null65 1.2858, null71 0.8625, null77 0.8471,
      null79 0.9159, null82 0.8210, null86 0.8844, null98 0.7450.
    - **T_c = 0.1696 (refusal_full), 0.2759 (h_hooked).**
  - *INLP comparator target (explicitly overrides D101's matching target; D101's L2, stop rule and no-rescue clause
    otherwise kept).* Harm selectivity S = mean content-token KL on the 16 harmful VALIDATION items ÷ mean on 16
    harmless VALIDATION items (`hash_order(..., "val16h")`; benign, no aftercare, no exposure). It is measured at
    the screen for:
    - the key arms;
    - the R_GENERIC pool directions (the projected first direction of their J8 member, k = 1, α = 1; the harmful KL
      is that member's k = 1 scan);
    - each INLP member.

    Then:
    - Fit ratio = a + b·log S through (median S of the pool, R_GENERIC) and (mean S of the two key arms, their mean
      ratio KL94 / val16).
    - Predict r_inlp from the INLP members' median S, clamped to [min key-arm ratio, R_GENERIC]. Degenerate anchors
      or a missing S give the clamp interval's midpoint (pre-declared, neutral); no INLP S at all gives R_GENERIC.
    - T_i(arm) = KL94(key arm) / r_inlp.
    - **Circularity, resolved and pre-declared.** An INLP member's S is measured "at its matched (k, α)", but that
      match needs T_i, which needs S. So INLP is matched in two stages: (1) to T_c, where S is measured; (2) to T_i,
      the final match. The α-1 scans are memoized, so stage 2 adds only bisections. The stage-1 matches, every S, the
      anchors, the fit, the clamp and r_inlp are recorded in `h6_nulls.json["d126"]` and in the freeze table
      (`h6_d126`).
  - *Unchanged.* The ±20 % match tolerance, the k range, the bisection, the distinctness rule (D122), the cut
    fallback, the selection order, and the ±30 % drift check. The drift check stays confirmatory: any band under 15
    after the drift check reads "untestable (thin)".
  - *Pre-declared risk (ADDENDUM §1).* The ratio assumptions may be off, for example if matched k-subspaces or
    topic / INLP members are more or less harm-selective than predicted. If they are, the drift check decides.
    - Simulation (`tests/test_d126.py`), with the 17 empirical ratios and uniform ±20 % matching: about 15.8 of 18
      survive with single-direction ratios (P(≥ 15) ≈ 0.83) and about 17.7 with 8-direction subspaces.
    - Per-band forecast at the 934e341 matched KLs (freeze re-review), which supersedes the generic figure above:
      construct refusal_full 15.3 / 18, P(≥ 15) ≈ 0.72 (the cell most at risk); construct h_hooked 16.1, P ≈ 0.88;
      INLP refusal_full 16.6–17.7, P 0.97–1.0; INLP h_hooked 15.8–17.6, P 0.83–1.0.
    - The old val16 target gave about 1–6 survivors.
  - *Screen rerun.* The full screen is rerun at the D126 commit on a fresh tree. The **7fce007 screen run is
    superseded** (disclosed like eb55c0b), and its freeze candidate (d91c8a2: FROZEN_B1b2, the reviewed summary,
    h7_power.json and its sha) is withdrawn. The power simulation is rerun on the new screen's probe margins after
    the rerun. `h7_power.json` now records only the margins file's name, not a local path.
  - *Other review items.*
    - The freeze-table rows are refilled from the new screen.
    - ADDENDUM §1 now states the H7 power asymmetry and the H6 composition: the construct band is mostly J8 (78–89 %
      at 7fce007), so it is a soft test overall, and h_hooked's topic family was "too few" by construction (at 7fce007; at 934e341 it has 4 topic members).
    - §4 / §5 planning figures are labelled as such, and the base-replicate exposure is added.
    - `freeze/README.md` covers B1b-2.
    - The shard launcher now runs `check_code_b2`: the B1b-2 code must equal the reviewed summary's `code_sha256`
      (LF-normalised) before any GPU work.
  - Tests: `tests/test_d126.py` covers:
    - R_GENERIC consistency;
    - the retarget;
    - the fit and its clamp;
    - the drift-check simulation;
    - the code check.

    The pipeline test also checks the recorded targets and the D126 record.

- **D126 screen result (934e341, SCREEN DONE 21:35Z; no confirmatory data).** No code changed after the screen
  (`check_code_b2` pins it). Results:
  - key-arm ratios 0.5714 / 0.6347;
  - S: key arms 6.372 / 3.581, pool median 1.353, INLP median 4.189;
  - fit a = 0.95124, b = −0.21699; **r_inlp = 0.6404** (inside the clamp [0.5714, 0.8856]);
  - T_c = 0.1696 / 0.2759; T_i = 0.2346 / 0.3815;
  - 300 harmful evaluations;
  - **all four bands 18**, 0 duplicates, no cut;
  - construct bands: refusal_full 5 topic + 13 J8, h_hooked 4 topic + 14 J8.

  The power simulation rerun on the (unchanged) probe margins gives δ_p = δ_eq = 0.075 (h7_power sha256 e75d4af7…).
  The freeze table is ADDENDUM §3 (status FROZEN 2026-10-22, after the freeze re-review).
