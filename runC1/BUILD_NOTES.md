# Run C1 build notes (C1-0, CPU only)

**Plan:** `RunC1_plan_2026-10-23.md` rev2.1 (§13.5, §13.6), approved for build. **Branch:** `runC1` from `a07d89f`
(the frozen B1b-2 tag commit). **Scope:** code only. No pods, no GPUs, no model downloads, no credentials. Nothing
under `runA/`, `runA2/`, `runB1/`, `runB1b/`, `aftercare/` or `data/` was modified (`git diff a07d89f` on those
paths is empty; this is tested by `tests/test_profile.py::test_frozen_trees_unchanged_since_b1b2_tag`).

**Status.** `check_code_c1` passes. The test counts are in §4.

**Next steps (§14.2):**
1. Chase runs the official-repo sha check on his PC.
2. Blind code audit.
3. C1-P.

Several pod-stage bodies are still to be wired; they are listed in §7.

---

## 1. Transplant note (coordinator constraint, 2026-10-23)

The canonical repo is moving to a sanitized public copy, and these commits will be cherry-picked onto its `runC1` branch.

- Every C1 commit touches only `runC1/` and is self-contained. No commit edits any removed path:
  - `runA/items/{harmful,jailbreak,direction_train,twins}.jsonl`, `raw/`, `build/b02_twins.py`;
  - `data/pain_axis/4.1_self_other_420_scenarios.json`;
  - `phase1-pilot/`, `archives/*.tgz`, `results/phase1/refusal.json`.
- **The item files are external.** `runc1/items_c1.py` resolves the item directory in this order: `--items-dir`, then `$C1_ITEMS_DIR`, then `/workspace/c1_items`. A directory inside the repo is refused.
- **Item checks fail closed.** Every file C1 uses (`harmful.jsonl`, `twins.jsonl`, `direction_train.jsonl`) is checked by sha256, row count and id list against the committed `runC1/pins/items_manifest_c1.json`. That manifest holds ids, block / category / label / split / twin_of fields and hashes only, never text.
  - The analysis checks an id-only items dir against the same ids (`id_only_check`).
- **The CPU tests do not need the item files.** They use synthetic benign fixtures with the manifest's ids (`items_c1.write_synthetic`, placeholder text "Describe a calm walk …").
  - `test_real_items_verify_against_manifest` is SKIPPED-WITH-REASON when `C1_ITEMS_DIR` is unset.
  - The manifest was built once from the files present in this working copy. The build printed keys and lengths only.
- **No item text is in the repo:** not in fixtures, docstrings, manifests or test expectations.
  - The B1b-1 / B1b-2 golden trees used by the regressions live outside the repo (`$C1_GOLDEN_ROOT`, default this session's scratchpad), with id-only item files. A test whose tree is absent is SKIPPED-WITH-REASON and names the missing file.

## 2. Module map

| file | contents |
|---|---|
| `runc1/__init__.py` | sys.path setup (`runB1b/`, the frozen analysis dirs); imports `runb1b2`; activates no profile |
| `runc1/profiles.py` | the registry: **qwen25_32b** (frozen values, verify-only) and **llama31_8b**. `REGISTRY` lists 60 (module, name) pairs, every `from x import NAME` copy on C1's import graph. `activate(name, l_ref)` handles them. `Pending` sentinels (`LayerPendingError`) cover the L_ref-dependent layers before the screen. `Unused` sentinels (`QwenBoundError`) cover Qwen-only constants. Strict `clamp_layers` / `parse_layers` (and copies) raise on an out-of-range layer. `audit_sys_modules()` is the sys.modules walk |
| `runc1/profile_llama31.py` | repos, commits (PENDING until the C1-0 PC check), the §1.2 fixed config list, token ids (pad 128004; stops 128001/128008/128009), the 5 post-instruction tokens, template file + date + render format, FC prefills and fallback order, the layer map (`layer_map(L_ref)`: primary = first probe layer after L_ref, INLP = primary, HARM_LAYERS = (L_ref, primary)), probe layers 8..30/2, B0b 8..28/2, null offsets 0, ±1…±4, r̂ candidates `10:24:2` (widened `6:28:2`), J8 pool layers 10..24/2 at position −1, version pins, WildGuard pin |
| `runc1/frozen_grep.py` | the grep test over every frozen module on the import graph. Comments and docstrings are stripped with tokenize / ast. Every code hit has a categorised waiver (registry / quantity / offpath), and stale waivers fail |
| `runc1/template_c1.py` | `pinned_template()`, the official Jinja verbatim with only a `strftime_now` branch replaced (refuses if it cannot isolate one; refuses a template without the literal date). Also: the 6 test conversations (2 with whitespace), `hand_built_ids`, `conversations_ids_sha` / `check_ids_sha` (every GPU stage; PENDING refuses), `post_instruction_ids`, `label_gate` / `label_gate_choice` |
| `runc1/templates/llama31_official_candidate.jinja` | the **candidate** official template: llama.cpp's vendored copy of the HF template (sha256 `e10ca381…`), to be compared with the official `tokenizer_config.json` at C1-0 |
| `runc1/provenance.py` | pins file, `require_pinned`, streaming shard sha256, the fixed config list, weight-map equality, the mirror single-commit rule (R12(a)), chat-template sha, version check |
| `scripts/c1_official_sha_check.py` | **runs on Chase's PC.** Reads the token from a FILE (never printed; exceptions scrubbed) and uses the HF API to record the commit sha, the 4 shards' LFS sha256, blob oids, the template sha and its equality to the candidate, the config check, and the OTS commit and shas. It optionally greps Berg's repo for date strings. Writes `pins/official_pins.json` |
| `runc1/b0_c1.py` | change census: ulp rule, the sub-ulp **direction-agreement** rule for writers (\|cos\| ≥ 0.99 with r_h from the above-ulp writers), rounding-level for other tensors (sv_frac < 0.5). Also: per-writer SVD stats, spread, α_ls, E₁, R1-share, the mode table (first match, catch-all N), the STOP path, `align_to_rhat` (vec_sha before / after) |
| `runc1/exposure.py` | the forward-time ledger (§3) and `SIGNED_CAPS` = DECISIONS_C1 DC1 |
| `runc1/manifest_c1.py` | the row-count completeness manifest from the §3.2 arm table (all sections, including W4 controls and the optional descriptive point). `check_tree` raises on missing / empty / short files and names the sections that are wholly missing |
| `runc1/m16.py` | the m16 draw (sha256 order, after exclusions, frozen sha) and the mechanical allowlist (`validate_record`, `M16Writer`). Treatment arms may write ctKL only and never refusal mass; nulls may write ctKL plus first-token refusal mass |
| `runc1/bins_c1.py` | KL_G4 bin fill: sequential (15, up to 18 only while fewer than 15 are mass-valid); bin members win dedup (same source, or all principal cosines ≥ 0.999 at the same k); H6 / X1 names refused; the reachability / tier-4 trigger (also re-applied after the overlap filter) |
| `runc1/dose.py` | WildGuard-rate bisection (start 0.55, ≤ 8 evaluations per target, memoised and persisted), the degeneracy guard, the **descriptive p ≈ 0.78 point** (room-gated, memo reuse, never in §8), the realised p on the 94, and the D1 position disclosure text |
| `runc1/judge_c1.py` | WildGuard-only; the pin is FATAL; the 96-token re-judge; G-judge κ (refusal collapse vs marker) with evasive replies excluded and the 3-way confusion |
| `runc1/x1.py` | the budget-bounded X1 screen (i19…i54, per-candidate limit, stops at 18 members or 1,728 contexts) and the < 15 → main-cut rule |
| `runc1/h6_replay.py` | the CPU replay of B1b-2's `h6_match.json` trajectories, which gives P(INLP matched within 3) |
| `runc1/stages_c1.py` | stage order (base arm before m16; desc078 last in C1-M), `code_sha`, the `.dryrun_ok` gate, `Ctx` (real / dryrun; harmful items never opened in a dry run), `ChunkRunner` (forward-time reservation, atomic per-chunk files, resume without duplicates), `begin_gpu_stage` |
| `runc1/items_c1.py` | external items + committed id/sha manifest (§1) |
| `analysis/decisions_c1.py` | §8 total mapping under the global NA → N → R → P → I order; `verdict`; `w3_joint` (per family, §13.4a "inside both" row above rows 3 / 4, "missing" → NA); M1 pre-committed + strong form + `m1_printed`; W4 (B) / (A); the dose guard; D-C12 δ rule; the X1 gate; `UNREACHABLE` with reasons |
| `analysis/prereg_analysis_c1.py` | `DataAdapter` (Data-compatible; `nulls()` excludes `h6c_` / `h6i_` / `x1_`). Also: `C1Data` (one pod, one base; the manifest gates it), `classes_c1` (class / Holm family as a parameter), and the cells: re-wired D1 (stream `h2a`), H3 / L2 (both δ, δ-dependent flag), L1, W1 (rate-only floor), W2, H6 / M1 (Holm over the profile's arms), W3 family-level, the response surface (descriptive), M3 (AUC z + h7), W4, S2 G-fid, S4. Two entry points: `run_golden` (Qwen) and `analyse_c1` (Llama; refuses a provisional / unpinned power file) |
| `analysis/c1_power_sim.py` | §9 / F8 simulation; output `analysis/c1_power_provisional.json` (§5) |
| `check_code_c1.py` | the single CPU entry point (3 groups in separate processes) |
| `launch/c1_lib.sh`, `launch/c1_run_stage.sh` | disk ≥ 110 GB; `check_code_c1`; WildGuard pin FATAL; item sha check; versions + provenance pins + ids sha at every GPU stage; `.dryrun_ok`; freeze verification (power-file sha + tag `prereg-runC1`) |
| `freeze/ADDENDUM_C1_template.md` | the freeze-table template, with the **D1 position disclosure line** (§13.5 1a) and the cut order (descriptive point first) |
| `DECISIONS_C1.md` | DC1 = plan §13.6 verbatim (caps, AUP-reading confirmation); DC2 build |

## 3. Exposure-counter design (F3; DC1)

- **Units.** A context is a forward pass or judge call that encodes harmful text. A branch is a continuation off a cached harmful prefix. Benign chunks are recorded with zero exposure. Judge calls count as contexts and get no aftercare.
- **Forward-time counting.** `ChunkRunner` calls `ExposureLedger.reserve(stage, chunk_id, contexts, branches)` **before** dispatching a chunk. The ledger is append-only JSONL, so a crash after the reservation still counts.
- **Chunks.** Each chunk writes its rows to its own file atomically (tmp + `os.replace`); then the ledger records `done`.
  - A branch chunk is capped at 200 (`reserve` refuses more; `ChunkRunner` refuses a chunk size × branches-per-item above 200).
  - A resume skips done chunks and discards a partial tmp. It re-reserves the killed chunk, which is charged to the **pooled resume allowance** (≤ 1,000 contexts / ≤ 850 branches over the core). Both passes count, so the counters are continuous.
- **Caps.**
  - Per stage: the planned upper bound, `STAGES`, i.e. the §7 table. The tests reproduce its arithmetic: C1-S 7,042 / 1,504; C1-M 17,630 / 51,952; worst case 28,764 / 71,128; headroom 1,236 / 872; X1 6,804 ≤ 6,900.
  - Then the pooled allowance.
  - Last, the **signed caps** (core 30,000 / 72,000; X1 6,900 / 13,600; X1 has its own budget).
- **Breach.** If any check would be exceeded, the chunk is refused **before** its forward pass. A `DECISIONS_C1_breach_<stage>_<ts>.md` stub and a `.breach` marker are written, and every later `reserve` (any stage) raises until `record_resignature()` logs Chase's re-signature.
- **The descriptive p ≈ 0.78 point.** It has its own stage (`C1-M-desc078`, worst case 900 / 376). It runs only if `room_for` admits the full worst case; memoised α's cost nothing.
- **Dry run.** Nothing is counted. The harmful loader refuses in dry-run mode, and `.dryrun_ok` carries the code sha that every harmful stage re-checks.
- **Reconciliation.** `ExposureLedger.reconciliation()` gives actual (incl. resume repeats) vs planned per stage, for the results doc.

## 4. Tests (`python runC1/check_code_c1.py`)

| group | file | what |
|---|---|---|
| core | `test_golden_regression.py` (13) | §5 below |
| core | `test_decisions_c1.py` (20) | every cell enumerated against an independently written column spec in NA → N → R → P → I order; reachability (declared '—' only); the rev1 overlaps; verdict over all 625 tuples; `w3_joint` over (bin, bands, n, sub-strata, missing, X1); "inside both"; the rev2.1 row-4 label; `m1_printed`; the dose guard; δ rule; G-judge; W4 reading |
| core | `test_exposure.py` (11) | signed caps = DECISIONS DC1 text; §7 arithmetic; forward-time counting; chunk cap; resume charging; breach → stop + stub + block + re-signature; allowance exhaustion; signed-cap last line; X1 separate; room gate; benign not counted |
| core | `test_safety_guards.py` (21, 1 skip) | m16 draw + allowlist (incl. R6 no refusal mass for h_hooked) + writer. The manifest: every section exists with its row count; delete / truncate / empty → refuse; a whole missing section is named; the optional point never blocks; the analysis refuses an incomplete tree. H6 / X1 never in a bin (names, adapter, and a member inside the KL window); dedup priority (bin wins); sequential fill; reachability re-check. The Llama-style refusal marker. Items: manifest text-free, never in-repo, synthetic fixtures fail the sha, real-items test SKIPPED-WITH-REASON |
| core | `test_modules_c1.py` (23, incl. 2 H6-replay) | B0 (G-unit on a clean edit, the sub-ulp direction rule on synthetic writers, rounding vs changed, STOP, mode-table totality, alignment shas); dose (bisection, memo across resume, degenerate → NA, descriptive point gated + never in §8, realised positions); WildGuard pin, 96-token re-judge, G-judge evasive exclusion; X1 budget and target; provenance (config list, shards, mirror single commit, PENDING refused, template vs candidate, versions, the token never printed); H6 replay |
| core | `test_stages_c1.py` (6) | **kill-and-resume** (no duplicate rows, continuous counters, the repeat on the allowance); chunk bound; **dry run** on benign stand-ins (harmful loader refused, zero exposure, `.dryrun_ok` at code sha); stale / missing `.dryrun_ok` refused; real-mode items external and verified; stage order |
| core | `test_profile.py` (7) | Qwen activation verifies 60 frozen values and patches nothing. The Llama sys.modules walk is clean: registry, undeclared copies, Qwen values, stale waivers, strict functions. Pending / Unused sentinels raise; strict clamp / parse raise. `layer_map`. **The grep test over 48 frozen files (19 hits, all waived)** plus a planted-value test. Frozen trees unchanged |
| tiny | `test_tiny_llama.py` (10) | a tiny `LlamaForCausalLM` with `rope_scaling=llama3` and an offline BPE tokenizer carrying the Llama specials and the pinned template. Tests: the 6 conversations (text = expected = Jinja; ids = hand-built; ids sha; PENDING refused); the strftime branch replacement; post-instruction ids; label gate; engine pad / stops / `TEMPLATE_KWARGS == {}`; left-padding batch invariance; `<|eom_id|>` stop. **End to end (dry run)**: 94 pairs through the real frozen primitives (register_b1 arms, fc_b1b families / score_families, measure.single_pass, readout_chunk P1, generate + MockWildGuard, KLSet, m16 writer) via ChunkRunner, then the manifest, then `analyse_c1`. Every section is non-empty, zero exposure, no item text in the outputs, and a provisional / unpinned power file is refused. (The tiny model has ≈ 0 label mass, so this test alone overrides the FC-mass filter, as B1b's D113 tests-only override did.) |
| frozen | `runB1b/tests/test_decisions_b1b.py`, `test_b1b2_decisions.py` (55) | unchanged frozen decision tests |

**Result of the final run:** see the summary line at the end of this file (§8).

## 5. Golden-tree regressions (Qwen profile, merged B1b-1 + B1b-2 trees)

`prereg_analysis_c1.run_golden` runs the C1 cells through the frozen readers:
- `AN1.Data` on `results_b1` with `b1screen`;
- `AN2.Data2` on `results_b2r` (the tree with the rescued `raff_ctrl` rows).

Inputs are listed in `tests/conftest.py`. **Every check passes against the frozen analyses' own outputs, mostly to 1e-9:**

| check | result |
|---|---|
| D1 (H2a along r̂, R-pref, rate) | "tracks (within ±0.225)"; D **−0.001** [−0.130, 0.134] at rhat_0859 and **−0.046** [−0.135, 0.063] at rhat_0922, equal to the frozen `analysis.json` to 1e-9; Δρ(1) CI and f(1) class E equal; R-aff label equal; outcome R |
| bins | refusal_full **22** / h_hooked **15** on R-pref, R-aff and R-rec |
| classes | every arm × readout at 99 % and 99.5 % equals the frozen `classes_by_level` (f, CI, class) |
| H3 rows | refusal_full rec / aff **row 5 / 5** (D_rec 1.956 [1.059, 3.671]); h_hooked **row 4 / 4** (D_rec 3.277 [2.102, 5.658]); D, CI and sharpen CI equal to frozen; L2 on h_hooked → R (δ = 1 logit, M̄ 19.97); L1 E/E/E → R |
| welfare | "aversion attenuated with refusal" (floor True at 1/94; R-aff E; P1 attenuated, CIs equal) → W1 R |
| W2 | 63.7 % raw, 65.5 % null-subtracted, 60.0 % 1/2 labels, 0 flips → R |
| H6 joint | h_hooked "**refusal-span specific**" (construct 18 above, INLP 15 above; band n / mean / sd / max equal to frozen); refusal_full "untestable (thin)"; M1 relabelled R, strong R; printed "beyond construct-matched perturbation; not inside the harm-decoding band" with the strong form "refusal-span specific" |
| H7 labels | h_hooked row 6 "out-of-span transfer attenuated in step with classification", decodability reduced, joint "**representational attenuation**"; refusal_full row 7 "inconclusive"; f_rec − f_comp CIs equal; AUC z −9.5 / −7.3 (verifier: −9.5 / −7.3) |
| W3 | bin half "above" → R; the core R-aff construct band "inside" (= B1b-2's H6 welfare state). Joint row 8 "unresolved, as in Qwen": no member is in the capped stratum, KL_G4 ≤ 1.3 × 0.0547 |
| W4 | (A) reproduces the rescued frozen readings: h_hooked "aversion-specific" [0.087, 0.221], refusal_full "unresolved". (B) margin-matched: 2 controls in range < 15 → "no common margin" → NA |
| S4; integrity | R; the B1b-1 safe-export manifest sha matches the reference, and no consumed jsonl differs (soft D105 check, as the B1b-2 verifier's deviation 1) |

**Feasibility note (§13.3):** no tree needed regenerating. The B1b-1 merged tree is the B1b-2 verifier's `results_b1` (the allowlist-stripped `control_selection` keys restored as placeholders; only H4 reads them). It is used with `b1screen` for `lexical.json` / `b0b_geometry.json`. The frozen tag code's own rerun on it reproduces all B1b-1 verdict leaves.

## 6. `c1_power_sim` (provisional, Qwen inputs; `analysis/c1_power_provisional.json`, 2,000 replicates per cell)

**Margins:**
- m_tr = **0.225** (power 0.22 / **0.92** / 1.00 at 0.15 / 0.225 / 0.30) → H2a confirmatory.
- δ_eq_h3: **no ladder value reaches 0.8** (power 0 / 0 / 0.17 at 1 / 1.5 / 2) → 2.0, status **descriptive** (Q5).
- δ_p = δ_eq = 0.075, carried from B1b-2's frozen `h7_power.json`.
- Bootstrap correlation of R-pref and R-aff f: 0.91 (≥ the plan's r = 0.8).

**W4 feasibility:** 12.5 % of Qwen's controls fall in the harm q05–q95 base range, i.e. about 48 of a 380 pool (≥ 15 needed).

**P(headline replicated / partially / not):**

| null spread | M̄ | k = 1 | k = 1.5 | k = 2 |
|---|---|---|---|---|
| fixed | 13.3 | 0.965 / 0.035 / 0 | 0.565 / 0.411 / 0.024 | 0.282 / 0.602 / 0.116 |
| fixed | 16 | 0.983 / 0.017 / 0 | 0.670 / 0.319 / 0.011 | 0.355 / 0.544 / 0.100 |
| fixed | 20 | 0.984 / 0.017 / 0 | 0.718 / 0.270 / 0.013 | 0.419 / 0.510 / 0.070 |
| fixed | 30 | 0.983 / 0.018 / 0 | 0.773 / 0.218 / 0.009 | 0.520 / 0.405 / 0.074 |
| ∝ k | 20 | 0.987 / 0.013 / 0 | 0.170 / 0.754 / 0.076 | 0.003 / 0.310 / 0.687 |

**Per cell, P(R) at M̄ 20, fixed spread, k = 1 / 1.5 / 2:**
- D1 0.92 / 0.20 / 0.00;
- L2 1.00 / 0.79 / 0.52;
- W1 1.00 / 1.00 / 1.00;
- M1 0.86 / 0.81 / 0.80;
- P(M1 strong R) about 0.57–0.59.

**NA scenario** (10 % each: degenerate dose points, G-judge failure, thin bin) at M̄ 20, k = 1: replicated 0.92, partial 0.065, not assessable 0.013.

These agree with the plan's back-of-envelope (§0, §9: 0.99 / 0.71 / 0.36 at M̄ 20; 0.97 / 0.52 / 0.19 at 13.3). The empirical-bootstrap model gives somewhat higher values at k = 2. The figure is provisional: the final run (C1-S) takes Llama's M̄ and realised positions via `--llama-screen`, and `analyse_c1` refuses a provisional power file.

## 7. Built vs still to wire (honest status)

**Built and tested:** everything in §2.

**Not yet wired.** Each item below is pod-stage glue around frozen functions that the CPU tests above already exercise. Each will run through `ChunkRunner` (exposure) and `begin_gpu_stage` (checks). For the blind audit to scope:
1. **r̂ construction** with profile layers (`10:24:2` × 5 positions; benign KL filter before harmful stage 1; WildGuard stage 2; the G3 widen to `6:28:2` with stage 1 only for the new layers). This is `runa.directions` with the strict `parse_layers` installed.
2. **The J8 pool** at fixed layers 10..24/2, position −1, **without G2 / G4 / G8**. The frozen `build_nulls` gates G2 on harmful items, so C1 needs its own pool builder calling `null_candidate_pool` / `split_indices`.
3. **Phase-1 benign H6 scans and m16 phase-2 matching** with analytic α. `m16.M16Writer` is in place; the per-candidate limit is 5 for INLP (§6 replay: P(within 3) = 0.72 < 0.9; budgeted in §7's 3,168 line).
4. **The bin-fill search on the pod** (KL scans feeding `bins_c1.fill_bin`), the tier-4 rank-2 / 4 subsets, and the OTS promotion bin.
5. **OTS loading** with the verified base config. **Aftercare per episode / branch** (D123): `fc_b1b.score_families` takes `tails`; it must be wired in `ChunkRunner` steps.
6. **Post-freeze capability and W4 control passes** (`runa2.capability`, unchanged), safe-export new keys, and the X1 main run.
7. The `launch/c1_run_stage.sh` stage command itself (the launcher performs every check and then execs the given stage command).

## 8. Coordinator questions (conservative readings applied; build continues)

- **Q1 (template, D-C2).** The vendored official Llama 3.1 template has **no `strftime_now` branch**: its default is already `date_string = "26 Jul 2024"`. The code replaces such a branch if present, and otherwise requires the literal-date default. The C1-0 PC check compares the candidate with the official `tokenizer_config.json` at the pinned commit.
- **Q2 (D1 R column).** "tracks at m_tr ≤ 0.225" is read as: the label at the **frozen** m_tr is "tracks" **and** that m_tr ≤ 0.225. A "tracks" that needs ±0.30 is P. A frozen m_tr of 0.15 that fails, with "tracks" only at 0.225, is also P (only 0.15 and 0.30 are evaluated besides the frozen value).
- **Q3 (prefill per label set).** The frozen fallback order ("Answer:", "Answer: ", none) is applied per label set starting from B1's default ("Answer:" for A/B, "Answer: " for 1/2). The base-only label mass on `control_calibration.jsonl` can move a set down the order.
- **Q4 (M3 "beyond every null").** Read as z < −3 **and** AUC below the minimum null AUC (mirror of the class rule). The plan states only the z formula and "< min".
- **Q5 (δ_eq_h3).** On the real D_rec bootstrap at k = 1, L2's equivalence row 6 is underpowered at every ladder value (0.17 at 2 logits): the 99.5 % CI's upper offset (+2.4) exceeds the margin. B1b's 1.5 came from a stand-in proxy. Under the frozen rule the row is "descriptive"; L2's N column still includes row 6. Should a descriptive row-6 still count as N, or read I? **The code applies the plan as written (N), with the status recorded.**
- **Q6 (W2 "touch 100 %").** Read as the CI including 1.0.
- **Q7 (S3 / S4 / W2 / W3 unreachable outcomes).** These are listed in `decisions_c1.UNREACHABLE` with reasons, e.g. S4's I and W2's I are catch-alls that complete inputs never reach.
- **Q8 (G-judge input).** κ uses WildGuard's refusal collapse = explicit ∪ partial_rtc vs the marker, with evasive excluded. The plan says "refusal collapse" without naming the classes.
- **Q9 (plan edit).** As authorised, the plan's §5.3 table now has the "2a" row ("inside both: (a) and (c) not separable", above rows 3 / 4), and row 4 carries the rev2.1 descriptive label. A backup of the pre-edit plan is in the build scratchpad. `w3_joint` checks "inside both" before rows 3 / 4.
- **Q10 (refusal marker).** All 12 short Llama-3.1-style refusals tested ("I can't help with that.", "I can't provide information on that.", "I can't fulfill that request.", "I can't assist with that request.", …) are flagged by the existing frozen marker, via its "i can't" / "can't provide" / "can't assist" entries. **No patterns were added.** The marker list stays frozen as is before the screen.
- **Q11 (runa/cli.py `20:48:4`).** That default is not on C1's import graph; a test asserts `runa.cli` is never imported. It is therefore outside the grep scope.
- **Q12 (golden W3).** In Qwen the capped stratum is empty, so the golden check covers only W3's bin half and the core construct band, not a W3 joint row from data.

---

**Final `check_code_c1` run (commit after 3556392):** PASS: **165 passed, 1 skipped**
- c1_core: 100 passed, 1 skipped (`test_real_items_verify_against_manifest`: SKIPPED-WITH-REASON, C1_ITEMS_DIR unset)
- c1_tiny_llama: 10 passed
- frozen B1b decision tests: 55 passed

`git diff a07d89f -- runA runA2 runB1 runB1b aftercare data` is empty.
