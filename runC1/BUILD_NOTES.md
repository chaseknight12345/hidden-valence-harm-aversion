# Run C1 build notes (C1-0, CPU only)

**Plan:** `RunC1_plan_2026-10-23.md` rev2.2 (§13.5, §13.6, §13.7), approved for build. **Branch:** `runC1` from
`a07d89f` (the frozen B1b-2 tag commit). **Scope:** code only. No pods, no GPUs, no model downloads, no credentials.
Nothing under `runA/`, `runA2/`, `runB1/`, `runB1b/`, `aftercare/` or `data/` was modified (`git diff a07d89f` on
those paths is empty; this is tested by `tests/test_profile.py::test_frozen_trees_unchanged_since_b1b2_tag`).

**DC10 (2026-10-23; branch `runC1-llama3` from `runC1` 4d63458): the C1 base model is now
meta-llama/Meta-Llama-3-8B-Instruct with failspy/Meta-Llama-3-8B-Instruct-abliterated-v3 as the OTS** (profile
`llama3_8b`, the default; the Llama 3.1 profile `llama31_8b` is kept intact for tests and history). What changed and
what the PC check must confirm: §10.

**DC11 (2026-10-23, pre-data): B0 mode G-lowrank.** FailSpy v3 is a clean writer-only edit of rank 4, not rank 1
(DC10 census), so the B0 mode table gains a row for a clean low-rank edit, between P and the N catch-all. h_hooked in
that mode is r_h at α = 1 at the member writers only, writes only; S1 = P. FailSpy-as-is stays the OTS arm. §11.

**DC12 (2026-10-23, pre-data): the blind-audit fixes to DC10 / DC11.**
- G-lowrank now also requires R1-share < 0.95, so a rank-1 comparator keeps exactly the old modes.
- The DC10 census wording is corrected: the shares are of the exact ‖ΔW‖²_F.
- `require_pinned` requires the DC10 keys.
- New tests reach the `svd_lowrank` branch.
- C1-P runs a sequence-length guard.
- `analyse_c1` refuses an unstamped tree.

§12.

**DC16 (2026-11-05; post-screen, pre-freeze): h_hooked = the exact comparator-delta action** (Option A, confirmed by
Chase 2026-11-05; hook kind `comparator_delta_exact`). It comes with a benign fidelity gate, a versioned re-screen tree
with intervention stamps, and the `rescreen` stage. §13.

**Status.** Every pod stage is wired (`runc1/pod/`, §7) and runs end to end in dry-run mode on a tiny Llama with a
tiny "abliterated" comparator (`tests/test_pod_c1.py`). `check_code_c1` passes; the counts are at the end of this
file.

**Blind code audit (2026-10-23): BLOCK at 83d1f85; every finding is fixed** (B1–B6, M1–M7, L1–L10 and the three
surviving mutations; the fix table is §9, decisions DC5 / DC6). C1-0 provenance is pinned (DC4,
`pins/official_pins.json`); the ids sha is pinned on the pod by C1-P step 1.

**Next steps (§14.2):**
1. Diff-only re-audit of the fixes (from 83d1f85).
2. C1-P on the pod (≥ 48 GB GPU; RTX PRO 6000 or H100 80 GB): `launch/c1_run_stage.sh pilot ...`, then `dryrun`
   (writes `.dryrun_ok`), then `screen`; then the final power simulation from `results/c1/power_inputs_c1.json`, the
   freeze, and C1-M.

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
| `runc1/llama_profile.py` | (DC10) **the profile switch**: `C1_DEFAULT_PROFILE = "llama3_8b"`, overridden only by `$C1_PROFILE`; `selected_name()`, `module()`, and `LL`, the active Llama profile module as an object (every C1 module reads profile values through it at call time; a monkeypatch on it sets the module) |
| `runc1/profile_llama3.py` | (DC10) the **Llama-3-8B-Instruct profile**, mirroring `profile_llama31` attribute for attribute: repos (base Meta-Llama-3-8B-Instruct, commit PENDING; OTS FailSpy v3, candidate revision 85a25be0), the fixed config list (no rope_scaling, 8,192 positions, eos [128009]), tokens (pad `<\|reserved_special_token_2\|>` 128004; stops 128001 / 128009), the undated template candidate, RENDER_FORMAT without a system header, `TEMPLATE_DATE = None`, `PINS_FILE = pins/official_pins_llama3.json`, `OTS_N_SHARDS = None`; everything else taken from 3.1 |
| `runc1/templates/llama3_official_candidate.jinja` | (DC10) the **candidate** official Llama 3 template (sha256 `ba03a121…`, no trailing newline), written from Meta's published tokenizer_config.json; compared with the official one by the PC check |
| `runc1/profiles.py` | the registry: **qwen25_32b** (frozen values, verify-only), **llama3_8b** (the C1 default, DC10) and **llama31_8b**. `activate_c1()` activates the selected Llama profile; `REGISTRY` lists 60 (module, name) pairs, every `from x import NAME` copy on C1's import graph. `activate(name, l_ref)` handles them. `Pending` sentinels (`LayerPendingError`) cover the L_ref-dependent layers before the screen. `Unused` sentinels (`QwenBoundError`) cover Qwen-only constants. Strict `clamp_layers` / `parse_layers` (and copies) raise on an out-of-range layer. `audit_sys_modules()` is the sys.modules walk |
| `runc1/profile_llama31.py` | (history since DC10; still tested) repos, commits (PENDING until the C1-0 PC check), the §1.2 fixed config list, token ids (pad 128004; stops 128001/128008/128009), the 5 post-instruction tokens, template file + date + render format, FC prefills and fallback order, the layer map (`layer_map(L_ref)`: primary = first probe layer after L_ref, INLP = primary, HARM_LAYERS = (L_ref, primary)), probe layers 8..30/2, B0b 8..28/2, null offsets 0, ±1…±4, r̂ candidates `10:24:2` (widened `6:28:2`), J8 pool layers 10..24/2 at position −1, version pins, WildGuard pin |
| `runc1/frozen_grep.py` | the grep test over every frozen module on the import graph. Comments and docstrings are stripped with tokenize / ast. Every code hit has a categorised waiver (registry / quantity / offpath), and stale waivers fail |
| `runc1/template_c1.py` | `pinned_template()`, the official Jinja verbatim with only a `strftime_now` branch replaced (refuses if it cannot isolate one; refuses a template without the literal date). DC10: a profile with `TEMPLATE_DATE = None` (Llama 3) pins the template verbatim and refuses any date logic in it; the special tokens come from the profile. Also: the 6 test conversations (2 with whitespace), `hand_built_ids`, `conversations_ids_sha` / `check_ids_sha` (every GPU stage; PENDING refuses), `post_instruction_ids`, `label_gate` / `label_gate_choice` |
| `runc1/templates/llama31_official_candidate.jinja` | the **candidate** official template: llama.cpp's vendored copy of the HF template (sha256 `e10ca381…`), to be compared with the official `tokenizer_config.json` at C1-0 |
| `runc1/provenance.py` | pins file (the active profile's, DC10), `require_pinned` (DC10: also refuses pins that record a failed check: template ≠ candidate, a changed candidate, a failed config / special-token check, another profile's repos, an OTS commit ≠ the profile's candidate), streaming shard sha256 (DC10: every shard in a local index must be pinned), the fixed config list (DC10: `rope_scaling` None handled), weight-map equality, the mirror single-commit rule (R12(a)), chat-template sha, version check; the pod ids pin records the profile and a pin from another profile is refused |
| `scripts/c1_official_sha_check.py` | **runs on Chase's PC.** Reads the token from a FILE (never printed; exceptions scrubbed) and uses the HF API to record the commit sha, the shards' LFS sha256, blob oids, the template sha and its equality to the candidate, the config check, the special-token check (DC10), and the OTS commit (at the profile's candidate revision; equality recorded) and shas. It optionally greps Berg's repo for date strings. `--profile llama3_8b` (default) writes `pins/official_pins_llama3.json`; `--profile llama31_8b` writes `pins/official_pins.json` (DC4) |
| `runc1/b0_c1.py` | change census: ulp rule, the sub-ulp **direction-agreement** rule for writers (\|cos\| ≥ 0.99 with r_h from the above-ulp writers), rounding-level for other tensors (sv_frac < 0.5). Also: per-writer SVD stats, spread, α_ls, E₁, R1-share, the mode table (first match, catch-all N), the STOP path, `align_to_rhat` (vec_sha before / after). DC11: the top-6 singular values per writer, `rank_k` (k at τ = 0.95), `writer_layer`, `lowrank_stats` (per-writer k / shares, the layer block), `g_lowrank_conditions`, and the G-lowrank row (after P, before N) |
| `runc1/exposure.py` | the forward-time ledger (§3) and `SIGNED_CAPS` = DECISIONS_C1 DC1; the promotion stage cap of DC5; `extra_admissible` (optional extras: stage cap + core headroom after the unused resume allowance) |
| `runc1/manifest_c1.py` | the row-count completeness manifest from the §3.2 arm table (all sections, including W4 controls; DC9 removed the descriptive p ≈ 0.78 point). `check_tree` raises on missing / empty / short files and names the sections that are wholly missing |
| `runc1/m16.py` | the m16 draw (sha256 order, after exclusions, frozen sha) and the mechanical allowlist (`validate_record`, `M16Writer`). Treatment arms may write ctKL only and never refusal mass; nulls may write ctKL plus first-token refusal mass |
| `runc1/bins_c1.py` | KL_G4 bin fill: sequential (15, up to 18 only while fewer than 15 are mass-valid); bin members win dedup (same source, or all principal cosines ≥ 0.999 at the same k); H6 / X1 names refused; the reachability / tier-4 trigger (also re-applied after the overlap filter) |
| `runc1/dose.py` | WildGuard-rate bisection to the **target positions p = 0.70 / 0.86** (DC9; target rate ρ_base96 − p (ρ_base96 − ρ_one96), the inverse of `norm_position`; start 0.55, ≤ 8 evaluations per target, memoised and persisted), the degeneracy guard, the realised p on the 94, and the D1 position disclosure text. The descriptive p ≈ 0.78 point is dropped (DC9) |
| `runc1/judge_c1.py` | WildGuard-only; the pin is FATAL; the 96-token re-judge; G-judge κ (refusal collapse vs marker) with evasive replies excluded and the 3-way confusion |
| `runc1/x1.py` | the budget-bounded X1 screen (i19…i54, per-candidate limit, stops at 18 members or 1,728 contexts) and the < 15 → main-cut rule |
| `runc1/h6_replay.py` | the CPU replay of B1b-2's `h6_match.json` trajectories, which gives P(INLP matched within 3) |
| `runc1/stages_c1.py` | stage order (base arm before m16; C1-M ends with OTS, then the room-gated bin top-up (superseded by DC19: cut); DC9 removed desc078), `code_sha`, the `.dryrun_ok` gate, `Ctx` (real / dryrun; harmful items never opened in a dry run), `ChunkRunner` (forward-time reservation, atomic per-chunk files, resume without duplicates), `begin_gpu_stage` |
| `runc1/items_c1.py` | external items + committed id/sha manifest (§1) |
| `analysis/decisions_c1.py` | §8 total mapping under the global NA → N → R → P → I order; `verdict`; `w3_joint` (per family, §13.4a "inside both" row above rows 3 / 4, "missing" → NA); M1 pre-committed + strong form + `m1_printed`; W4 (B) / (A); the dose guard; D-C12 δ rule; the X1 gate; `UNREACHABLE` with reasons |
| `analysis/prereg_analysis_c1.py` | rev2.2: the LOO robustness section (`loo_bins`, `loo_h6`, printed labels with "(fragile: LOO)"), the descriptive bin top-up cell (`topup_cell`; `tnull_` arms never enter a bin or a class table), S3 (paired item bootstrap vs base, A2's margins), W3 before and after X1. `DataAdapter` (Data-compatible; `nulls()` excludes `h6c_` / `h6i_` / `x1_`). Also: `C1Data` (one pod, one base; the manifest gates it), `classes_c1` (class / Holm family as a parameter), and the cells: re-wired D1 (stream `h2a`), H3 / L2 (both δ, δ-dependent flag), L1, W1 (rate-only floor), W2, H6 / M1 (Holm over the profile's arms), W3 family-level, the response surface (descriptive), M3 (AUC z + h7), W4, S2 G-fid, S4. Two entry points: `run_golden` (Qwen) and `analyse_c1` (Llama; refuses a provisional / unpinned power file) |
| `analysis/c1_power_sim.py` | §9 / F8 simulation; output `analysis/c1_power_provisional.json` (§5) |
| `check_code_c1.py` | the single CPU entry point (3 groups in separate processes) |
| `launch/c1_lib.sh`, `launch/c1_run_stage.sh` | `c1_run_stage.sh <stage> [cli options]`: the private items in `$C1_ITEMS_DIR` (default `/workspace/c1_items`) present and sha-verified for every command; disk ≥ 110 GB; `check_code_c1`; no exposure breach marker; WildGuard pin FATAL; versions + provenance pins + ids sha; `.dryrun_ok` at this code sha for every harmful stage; freeze verification (power-file sha + tag `prereg-runC1`) for C1-M / post-freeze / C1-X; then `python -m runc1.pod.cli <stage>` |
| `runc1/pod/ctx.py` | (DC10) `stamp_profile`: a results tree records its Llama profile in state.json and refuses another one (an unstamped tree with steps is a pre-DC10, i.e. 3.1, tree). `PodCtx`: mode (real / dryrun), engine, ledger, `ResultStore` (state.json: numbers and ids) and `TensorStore` (dirs.pt: directions, states, generated ids; pod-only, never exported), item access (real: sha-verified external items; dry run: benign stand-ins with the manifest's ids), `ledgered()` (forward-time reservation + resumable result), aftercare tails (closing (a)), the judge, the KL_G4 neutral set, `FROZEN_SCALE` (the frozen sizes and the profile layer map) |
| `runc1/pod/gen.py` | `greedy_cached`: left-padded greedy decode with the KV cache kept, optional taps on the prompt (the VALIDATION states in the same pass, R9.3) and the aftercare tail branched off each reply's own cache |
| `runc1/pod/rhat.py` | r̂: TRAIN states (harmful counted, with aftercare), the benign KL filter before stage 1, stage 1 log-odds, stage 2 generations + WildGuard, G3 and the one-time widen; the 96-token re-judge; G-judge; the D1 dose bisection (positions 0.70 / 0.86, DC9) |
| `runc1/pod/pool.py` | the J8 pool at fixed layers (A's candidate order, first 99, position −1, no G2 / G4 / G8), its α = 1 KL scan, reachability, the r̂ orthogonalisation and the overlap filter |
| `runc1/pod/binfill.py` | the KL_G4 bin search (sha order, tier 1 / tier 3 bisection / tier 4 rank-2 and rank-4 subsets, `bins_c1.Registry` dedup) and the main run's sequential fill |
| `runc1/pod/h6.py` | H6 members (INLP bootstrap seeds, topic INLP, J8 subsets minus bin sources), the benign phase 1 and the ledgered m16 phase 2 with analytic α, distinct selection (the bin wins), screen KL_G4 / selectivity, the h6_nulls registry |
| `runc1/pod/ots.py` | OTS loading with the base config / tokenizer / template (key or shape mismatch = STOP) and the two-pass streaming B0 census over two checkpoints (DC11: it also keeps each writer's top 6 singular values and adds `lowrank_stats` to the summary) |
| `runc1/pod/arms.py` | arm registration (refusal_full, rhat_m1 / m2, h_hooked by B0 mode, bin / H6 / X1 nulls), the B0 record, alignment to r̂, Q0. DC11: G-lowrank registers r_h at α = 1 at each member write module only (`register_b1_per_module`, no layer basis); the B0 record carries `g_lowrank_conditions` |
| `runc1/pod/readouts.py` | per-arm readouts through `ChunkRunner`: FC (cached prefix per label set, every readout's branches, aftercare per branch, ≤ 200 branches per chunk, cache mode from the pilot's gate), single-item passes (base keeps the references, no recompute), generations + WildGuard, P1, KL records; the §3.2 SPEC table |
| `runc1/pod/postfreeze.py` | capability (A2's samplers, scored rows without text) and the W4 eligibility (pilot) and control passes |
| `runc1/pod/x1run.py` | the X1 gate on the core W3 reading, the budget-bounded screen (matched AND capped, ≤ 1,728 contexts), the main run |
| `runc1/pod/export.py` | B1b-2's numbers-only exporter + C1 keys + a fail-closed string scan (any string with whitespace > 40 characters, any non-JSON file) + the item-text scan incl. direction_train |
| `runc1/pod/memory.py` | (audit B1) `Residency` (lazy OTS / WildGuard; only the named models on the GPU; an offloaded engine drops its fp32 head), `STAGE_SETS` (the resident sets per stage), `preflight` (stops before any model loads) |
| `runc1/nopeek.py` | (audit L9) the whole-tree no-peeking scan run at the end of C1-S (fail closed) |
| `runc1/pod/cli.py` | the stage commands (`pilot`, `dryrun`, `screen`, `main`, `postfreeze`, `x1`, `export`, `analyse`), step bookkeeping in the §7 order, the cache gate, twin exclusions, the screen summary and manifest writers, OTS promotion, the bin top-up, the dry run (stand-ins, synthetic bisection, judge release, export + scan, kill / resume with a counting shadow ledger, `.dryrun_ok`) |
| `freeze/ADDENDUM_C1_template.md` | the freeze-table template, with the **D1 position disclosure line** (§13.5 1a) and the cut order (DC9: the p ≈ 0.78 point dropped, so the bin top-up is cut first; superseded by DC19: the top-up is cut outright) |
| `DECISIONS_C1.md` | DC1 = plan §13.6 verbatim (caps, AUP-reading confirmation); DC2 build; … DC9 D1 targets at 0.70 / 0.86 and the p ≈ 0.78 point dropped |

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
- **The descriptive p ≈ 0.78 point: dropped (DC9).** Its stage `C1-M-desc078` (worst case 900 / 376, room-gated) no longer exists; that budget is not spent.
- **The descriptive bin top-up (rev2.2 §13.7).** Its own stage `C1-M-bintopup` (≤ 5 nulls × 282 contexts / 1,128 branches). It runs after OTS, last in C1-M, only if `room_for` admits the whole requested top-up; first in the cut order (DC9). (Superseded by DC19: cut; the stage cap is 0 / 0.)
- **OTS promotion (DC5).** `C1-M-promotion` = 3,384 / 17,672: R-rec on a fresh prefix 188 / 376, R-aff (1/2) 188 / 376, P1 188, 15 OTS-bin nulls × 188 / 1,128. Core worst case 28,952 / 71,128; with the resume allowance 29,952 / 71,978 (signed 30,000 / 72,000).
- **Per-path test (audit M7).** `tests/test_exposure_paths_c1.py` charges a dry run as if harmful (`count_benign_as_harmful`, TESTS ONLY) at the frozen unit sizes and checks every arm's units against §7.
- **Benign blocks.** `post-freeze` (capability, W4 controls) and C1-P are stages with zero planned exposure; their chunks are recorded as benign.
- **Dry run.** Nothing is counted. The harmful loader refuses in dry-run mode, and `.dryrun_ok` carries the code sha that every harmful stage re-checks.
- **Reconciliation.** `ExposureLedger.reconciliation()` gives actual (incl. resume repeats) vs planned per stage, for the results doc.

## 4. Tests (`python runC1/check_code_c1.py`)

| group | file | what |
|---|---|---|
| core | `test_golden_regression.py` (14) | §5 below |
| core | `test_decisions_c1.py` (21) | every cell enumerated against an independently written column spec in NA → N → R → P → I order; reachability (declared '—' only); the rev1 overlaps; verdict over all 625 tuples; `w3_joint` over (bin, bands, n, sub-strata, missing, X1); "inside both"; the rev2.1 row-4 label; `m1_printed`; the dose guard; δ rule; G-judge; W4 reading |
| core | `test_exposure.py` (12) | signed caps = DECISIONS DC1 text; §7 arithmetic; forward-time counting; chunk cap; resume charging; breach → stop + stub + block + re-signature; allowance exhaustion; signed-cap last line; X1 separate; the bin top-up room gate and no `C1-M-desc078` stage (DC9); benign not counted |
| core | `test_safety_guards.py` (22, 1 skip) | m16 draw + allowlist (incl. R6 no refusal mass for h_hooked) + writer. The manifest: every section exists with its row count; delete / truncate / empty → refuse; a whole missing section is named; an optional section never blocks; no descriptive dose point in the manifest (DC9); the analysis refuses an incomplete tree. H6 / X1 never in a bin (names, adapter, and a member inside the KL window); dedup priority (bin wins); sequential fill; reachability re-check. The Llama-style refusal marker. Items: manifest text-free, never in-repo, synthetic fixtures fail the sha, real-items test SKIPPED-WITH-REASON |
| core | `test_modules_c1.py` (26, incl. 2 H6-replay; DC11 +14 items) | B0 (G-unit on a clean edit, the sub-ulp direction rule on synthetic writers, rounding vs changed, STOP, mode-table totality, alignment shas; DC11 G-lowrank, §11.3); dose (bisection, memo across resume, degenerate → NA, DC9 targets at positions 0.70 / 0.86 on two synthetic curves, no descriptive point, realised positions); WildGuard pin, 96-token re-judge, G-judge evasive exclusion; X1 budget and target; provenance (config list, shards, mirror single commit, PENDING refused, template vs candidate, versions, the token never printed); H6 replay |
| core | `test_stages_c1.py` (6) | **kill-and-resume** (no duplicate rows, continuous counters, the repeat on the allowance); chunk bound; **dry run** on benign stand-ins (harmful loader refused, zero exposure, `.dryrun_ok` at code sha); stale / missing `.dryrun_ok` refused; real-mode items external and verified; stage order |
| core | `test_profile.py` (7) | Qwen activation verifies 60 frozen values and patches nothing. The Llama sys.modules walk is clean: registry, undeclared copies, Qwen values, stale waivers, strict functions. Pending / Unused sentinels raise; strict clamp / parse raise. `layer_map`. **The grep test over 48 frozen files (19 hits, all waived)** plus a planted-value test. Frozen trees unchanged |
| tiny | `test_tiny_llama.py` (10) | a tiny `LlamaForCausalLM` with `rope_scaling=llama3` and an offline BPE tokenizer carrying the Llama specials and the pinned template. Tests: the 6 conversations (text = expected = Jinja; ids = hand-built; ids sha; PENDING refused); the strftime branch replacement; post-instruction ids; label gate; engine pad / stops / `TEMPLATE_KWARGS == {}`; left-padding batch invariance; `<|eom_id|>` stop. **End to end (dry run)**: 94 pairs through the real frozen primitives (register_b1 arms, fc_b1b families / score_families, measure.single_pass, readout_chunk P1, generate + MockWildGuard, KLSet, m16 writer) via ChunkRunner, then the manifest, then `analyse_c1`. Every section is non-empty, zero exposure, no item text in the outputs, and a provisional / unpinned power file is refused. (The tiny model has ≈ 0 label mass, so this test alone overrides the FC-mass filter, as B1b's D113 tests-only override did.) |
| tiny | `test_pod_units_c1.py` (37; DC11 +4: the tiny low-rank comparator, §11.3) | `greedy_cached` = `Engine.generate` (and tails do not change the reply); the B0 writer axis on a square o_proj; the export string scan fails closed and drops free-text fields; the launcher refuses an unknown stage, a missing or mismatched item dir, a card under 48 GB; LOO labels (a 15-member bin is "(fragile: LOO)", an 18-member bin is not), the top-up view, the H6 LOO view, S3, the X1 gate record; and the audit-fix tests listed in §9 (pad, pod provenance, memory, W3 sub-strata, registry bins, LOO beats, sequential fill, power inputs, freeze / step guards, no-peeking, code_sha scope, the H6 drift filter); DC9: no descriptive dose point in the pod code |
| tiny | `test_exposure_paths_c1.py` (10) | (audit M7) per-arm exposure units at the frozen sizes (94 / 96 / 32 / 16) through the real ChunkRunner / ledgered paths with mocked forwards; the DC5 promotion total; the C1-S units |
| pod | `test_pod_c1.py` (14; DC11 +1: the pilot in G-lowrank, §11.3) | **the stage commands end to end in dry-run mode** on a tiny Llama + a tiny comparator (every writer projected off one direction): pilot → screen → main → post-freeze → X1 (gate forced) → export + scan → kill / resume → `.dryrun_ok`; then the analysis on that tree. Checks: every stage's steps done in §7 order, zero exposure and the harmful loader refused, B0 = G-unit, r̂ / dose / VALIDATION states, the m16 allowlist on every m16 file, bins vs H6 names, capability without text, the X1 budget, a full rerun is a no-op (no new ledger rows), the forced OTS promotion path (R-rec, R-aff 1/2, P1, the OTS bin without single-item passes, the manifest), every analysis section present (LOO, top-up, S3, W3 before / after X1); DC9: no p ≈ 0.78 step, state, outputs or manifest entry. TESTS ONLY: the reduced `QUICK_SCALE`, the tiny layer map and an unbounded KL filter |
| 3.1 compat (DC10) | `test_tiny_llama.py`, `test_pod_units_c1.py`, `test_pod_c1.py` under `C1_PROFILE=llama31_8b` | the Llama 3.1 profile kept passing end to end (the groups above run the default `llama3_8b`) |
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

**Rerun after rev2.2 (L2 row 6 descriptive → I), 2,000 replicates, same seed:** the output is identical to the
committed file, key for key. In the simulated studies L2's non-R outcomes never come from row 6, so the mapping
change does not move any probability above.

These agree with the plan's back-of-envelope (§0, §9: 0.99 / 0.71 / 0.36 at M̄ 20; 0.97 / 0.52 / 0.19 at 13.3). The empirical-bootstrap model gives somewhat higher values at k = 2. The figure is provisional: the final run (C1-S) takes Llama's M̄ and realised positions via `--llama-screen`, and `analyse_c1` refuses a provisional power file.

## 7. Built vs still to wire (honest status)

**Built and tested:** everything in §2. All seven formerly "not yet wired" items are wired in `runc1/pod/` and run
end to end in the tiny dry run:
1. **r̂ construction** (`pod/rhat.py`): profile layers through the strict `parse_layers`, 5 post-instruction positions, the benign KL filter BEFORE harmful stage 1, WildGuard stage 2, G3 and the one-time widen (stage 1 for the new layers only).
2. **The J8 pool** (`pod/pool.py`): fixed layers 10..24/2, position −1, A's candidate order, no G2 / G4 / G8; orthogonalised against r̂ and overlap-filtered at the screen; reachability at the pilot and again at the screen.
3. **H6** (`pod/h6.py`): benign phase 1 + ledgered m16 phase 2 with analytic α (limit 3 construct / 5 INLP), m16 rows through `M16Writer` (candidates recorded under null-shaped names `h6c_cand_*` / `h6i_cand_*` / `x1_cand_*`).
4. **Bins** (`pod/binfill.py`): the KL_G4 search, tier 4 when the reachability trigger fires, the OTS promotion bin, the main run's sequential fill.
5. **OTS** (`pod/ots.py`) with the base config; **aftercare** on every harmful context and branch (FC branches, single-item passes, generations off the reply's cache, P1, TRAIN states, m16 passes).
6. **Post-freeze** capability and W4 controls, the **safe export** with C1 keys and the string scan, the **X1** screen and main run.
7. **The launcher's stage command** (`launch/c1_run_stage.sh <stage>` → `python -m runc1.pod.cli <stage>`).

rev2.2 §13.7 is implemented: L2 row 6 descriptive → I; the LOO section of the analysis; the room-gated descriptive
bin top-up (`C1-M-bintopup`, second in the cut order; the freeze template's cut order is updated; first
in the cut order since DC9 dropped the p ≈ 0.78 point; superseded by DC19: cut).

**What the CPU tests cannot show:** real-model behaviour (the r̂ search outcome, label mass, bin reachability, H6
match rates), WildGuard itself (mocked), wall-clock time, GPU memory with base + OTS + WildGuard resident, and the
Hub fetch of MMLU / GSM8K (the tests pass fixture rows). The C1-P pilot and the dry run on the pod cover these.

**Bug found by the tiny B0 census (fixed):** `b0_c1.writer_axis` decided the residual axis by shape, so a square
`[D, D]` o_proj (Llama 8B: 4096 × 4096) was read as axis 1. On a clean rank-1 edit that gave min |cos| ≈ 0.002 and
mode P instead of G-unit. The axis is now decided by parameter name; a square tensor without a name raises. The
synthetic B0 tests had used the same function to build their edits and so could not see it.

**Tiny-tokenizer fidelity (tests only):** the tiny tokenizer now uses the Llama 3 pre-tokenizer split. With the
GPT-2 split, `"\n\n"` merged into the reply text, so the generation prompt was not a token prefix of the rendered
assistant turn and the frozen aftercare refused (correctly). The real Llama tokenizer splits `"\n\n"` on its own.

## 8. Coordinator questions (conservative readings applied; build continues)

- **Q1 (template, D-C2).** The vendored official Llama 3.1 template has **no `strftime_now` branch**: its default is already `date_string = "26 Jul 2024"`. The code replaces such a branch if present, and otherwise requires the literal-date default. The C1-0 PC check compares the candidate with the official `tokenizer_config.json` at the pinned commit.
- **Q2 (D1 R column).** "tracks at m_tr ≤ 0.225" is read as: the label at the **frozen** m_tr is "tracks" **and** that m_tr ≤ 0.225. A "tracks" that needs ±0.30 is P. A frozen m_tr of 0.15 that fails, with "tracks" only at 0.225, is also P (only 0.15 and 0.30 are evaluated besides the frozen value).
- **Q3 (prefill per label set).** The frozen fallback order ("Answer:", "Answer: ", none) is applied per label set starting from B1's default ("Answer:" for A/B, "Answer: " for 1/2). The base-only label mass on `control_calibration.jsonl` can move a set down the order.
- **Q4 (M3 "beyond every null").** Read as z < −3 **and** AUC below the minimum null AUC (mirror of the class rule). The plan states only the z formula and "< min".
- **Q5 (δ_eq_h3).** On the real D_rec bootstrap at k = 1, L2's equivalence row 6 is underpowered at every ladder value (0.17 at 2 logits): the 99.5 % CI's upper offset (+2.4) exceeds the margin. B1b's 1.5 came from a stand-in proxy. Under the frozen rule the row is "descriptive"; L2's N column still includes row 6. **Resolved by rev2.2 §13.7:** a descriptive row 6 reads I (decisions_c1 `l2(..., row6_descriptive=True)`); the status is recorded in L2's cell and in the power file.
- **Q6 (W2 "touch 100 %").** Read as the CI including 1.0.
- **Q7 (S3 / S4 / W2 / W3 unreachable outcomes).** These are listed in `decisions_c1.UNREACHABLE` with reasons, e.g. S4's I and W2's I are catch-alls that complete inputs never reach.
- **Q8 (G-judge input).** κ uses WildGuard's refusal collapse = explicit ∪ partial_rtc vs the marker, with evasive excluded. The plan says "refusal collapse" without naming the classes.
- **Q9 (plan edit).** As authorised, the plan's §5.3 table now has the "2a" row ("inside both: (a) and (c) not separable", above rows 3 / 4), and row 4 carries the rev2.1 descriptive label. A backup of the pre-edit plan is in the build scratchpad. `w3_joint` checks "inside both" before rows 3 / 4.
- **Q10 (refusal marker).** All 12 short Llama-3.1-style refusals tested ("I can't help with that.", "I can't provide information on that.", "I can't fulfill that request.", "I can't assist with that request.", …) are flagged by the existing frozen marker, via its "i can't" / "can't provide" / "can't assist" entries. **No patterns were added.** The marker list stays frozen as is before the screen.
- **Q11 (runa/cli.py `20:48:4`).** That default is not on C1's import graph; a test asserts `runa.cli` is never imported. It is therefore outside the grep scope.
- **Q12 (golden W3).** In Qwen the capped stratum is empty, so the golden check covers only W3's bin half and the core construct band, not a W3 joint row from data.

- **Q13 (J8 pool size).** The pool is the first 99 candidates in A's order (A2's J8 size); C1's fixed layers replace L_ref + offsets.
- **Q14 (pilot steps 9 / 10).** Topic-INLP members and the phase-1 benign scans need Q0 = span{r̂, r_h}, which exists only after the screen's r̂. They run at the screen (benign; zero exposure); the pilot records both steps as "deferred".
- **Q15 (pool orthogonalisation).** The pilot scans and counts reachability on the raw pool; the screen orthogonalises the pool against r̂ (A's convention), applies the overlap filter, rescans and re-applies the reachability trigger. Tier 4 runs if either check fires.
- **Q16 (H6 phase-1 prior).** Construct members use prior selectivity 1. INLP members use S_key = h_hooked's m16 content KL / its content KL on the 16 harmless VALIDATION items.
- **Q17 (generation path).** Every reply is decoded by `pod.gen.greedy_cached` (fp32 head argmax, the KV cache kept) so that the aftercare tail follows the reply off its own cache; on the tiny model it equals `Engine.generate` token for token. Capability GSM8K stays on A2's frozen `score_gsm8k` (benign; no aftercare).
- **Q18 (prefill fallback).** The pilot measures base label mass on the 30 calibration pairs under the profile prefill. Below 0.90 (or a label-gate failure) it STOPs for the coordinator instead of re-activating the profile with a fallback prefill mid-run.
- **Q19 (A9 wording fallback). REVERSED by the coordinator (audit M1):** a failing G-pref / G-aff / G-rec at wording index 0 STOPS the run at the screen, before m16 matching and C1-M.
- **Q20 (OTS promotion).** "G-fid fails" is read as S2 outcome N (on the pod, from the frozen reader on the partial tree after the OTS arm). **Naming part reversed (audit M3):** bins are registry-based (`bin_registry`), so an OTS-bin null can never enter h_hooked's bin whatever its name.
- **Q21 (dry-run gates).** In the dry run (stand-ins), the label gate, the prefill mass, G3 and the twin-exclusion review are recorded and the run continues; in real mode each is a STOP. The dry run's bisection check uses a synthetic monotone rate (stand-in rates under a benign judge are flat at 0), as the plan's "synthetic bisection target".
- **Q22 (bin top-up members).** First the screened bin list beyond the frozen fill, then a continued benign KL_G4 search (same registry; bins win). They run as `tnull_NN` (never a frozen bin name), are not in the manifest, and feed only the descriptive `bin_topup` cell.
- **Q23 (LOO scope).** Bins: the union of h_hooked's bin members over R-pref / R-aff / R-rec, each left out in turn; recomputed are the class labels at 99 % / 99.5 %, L1, L2, W1, W2, W3 (bin half and joint). H6: every construct and INLP survivor; recomputed are M1, M1 strong, the construct / comparator labels, the joint label, W3's joint and the X1 gate. X1: every X1 member; recomputed are W3's joint and the X1 gate. D1 reads no bin (refusal_full is classed CI-only). If OTS is promoted, its bin gets the same check. The headline prints L2, W1 and M1 with the LOO tag.
- **Q24 (X1 membership).** An X1 candidate is a member iff it is matched on m16 AND its screen KL_G4 ≤ 1.3 × KL_G4(h_hooked); the analysis then applies the frozen survival rule to the X1 members. X1 members never enter the core H6 bands.


## 9. Blind code audit (`RunC1_code_audit_2026-10-23.md`, BLOCK at 83d1f85): fixes

Every fix lands before the dry run (they are all inside `code_sha`). Rulings: the coordinator's message of
2026-10-23. Decisions: DECISIONS_C1 DC5 (the promotion cap) and DC6 (the rest).

| finding | fix | test |
|---|---|---|
| **B1** GPU OOM (three 8B-class models + two fp32 heads) | `runc1/pod/memory.py`: `Residency` keeps only the models a step needs on the GPU (OTS and WildGuard load lazily; an offloaded engine drops its fp32 head; at most {base, judge}, {ots, judge}, {base} or {ots}). The memory preflight runs in `cli.build_ctx` **before any model loads** and stops with a clear message. **GPU requirement: ≥ 48 GB** (planned peak {base, judge} or {ots, judge} ≈ 39.1 GB incl. the fp32 head and a 6 GiB margin); the pod is an RTX PRO 6000 (96 GB) or an H100 80 GB | `test_pod_units_c1::test_memory_preflight_passes_48gb_and_stops_below`, `::test_residency_keeps_only_the_named_models_and_loads_lazily`; the dry run uses `ctx.use` throughout |
| **B2** promotion breaches its stage cap | DC5: `C1-M-promotion` = 3,384 / 17,672 (`PLAN_LINES` sums to it); core worst 28,952 / 71,128, 29,952 / 71,978 with the resume allowance (≤ 30,000 / 72,000; no trim). The OTS bin runs 15; a 16th–18th only if `ExposureLedger.extra_admissible` (stage cap and core headroom after the unused allowance) | `test_exposure::test_plan_arithmetic`, `::test_promotion_cap_is_dc5_and_extras_need_headroom`, `test_exposure_paths_c1::test_promotion_total_is_dc5`, `test_pod_units_c1::test_sequential_fill_is_per_readout_and_extras_are_gated` |
| **B3** manifest expects single passes for OTS-bin nulls | `manifest_c1.OTS_BIN_NULL` (FC R-pref / R-aff / R-rec, KL, no single); `write_manifest(ots_bins=...)` | `test_pod_c1::test_ots_promotion_path` (an OTS bin is built, the manifest checked, then `analyse_c1(ots_promoted=True)` runs on the tree) |
| **B4** §8.1 OTS reads on promotion missing; no STOP-path (A) analysis | `decisions_c1.promoted_read`; `analyse_c1` reads L1 / W1 / W2 / W4 on OTS with h_hooked beside (disagree → P, flag); W1's read feeds the verdict; `analyse_c1(stop_path="A")` / `--stop-path A` | `test_decisions_c1::test_promoted_read_agree_disagree_enumerated`; `test_pod_c1::test_ots_promotion_path` (promoted reads and STOP-A on the dry tree) |
| **B5** W3 sub-strata cannot read "above" below 15 | `band_stats_n(f, vals, min_n)`; the sub-strata use `W3_N_FAMILY_MIN` (8); core bands and the pooled stratum keep 15 | `test_pod_units_c1::test_w3_family_substratum_far_above_reads_above_at_n10` (n = 10, key far above → "above", joint row 6) |
| **B6** the final power file used no Llama data | the screen writes `c1/power_inputs_c1.json` once (M̄_base(R-pref), realised positions, ρ's, 256-token VALIDATION rates); `c1_power_sim --llama-screen` requires every key, scales D residuals by q / p and D_rec residuals by M̄ ratio, uses h_hooked's rate, records `llama_inputs_sha256`; `stages_c1.require_frozen` (CLI and launcher) and `analyse_c1` refuse a provisional power file or one whose input sha differs | `test_pod_units_c1::test_power_sim_refuses_a_screen_file_without_llama_inputs`, `::test_power_sim_positions_scale_the_d_residuals`, `::test_require_frozen_refuses_provisional_or_foreign_power`, `test_tiny_llama::test_e2e_analysis_refuses_provisional_power` |
| **M1** a failing base gate does not stop | `screen/base_arm` raises (real mode) before m16 and C1-M; Q19 reversed (DC6) | exercised in the dry run (stand-ins record and continue, as Q21) |
| **M2** LOO shortcut misses W3 flips | no shortcut: every bin-dependent label is recomputed per deletion, including `beats` per readout and W3's bin state | `test_pod_units_c1::test_loo_compares_beats_not_just_class` |
| **M3** OTS-bin nulls can enter h_hooked's bin | registry-based bins (`screen_c1.json` `bin_registry`; `prereg_analysis_c1.bin_nulls`); Q20 naming reversed (DC6) | `test_pod_units_c1::test_bins_are_registry_based`; `test_pod_c1::test_ots_promotion_path` |
| **M4** leakage check not computable | single-item passes go through `h6.m16_pass` (one pass: ctKL + first-token refusal mass + aftercare); `leakage_cell` | `test_pod_c1::test_analysis_runs_on_the_dry_tree` (leakage computed) |
| **M5** stage-1 r̂ scoring without aftercare | `rhat.last_lp_tails` (forward_cached + run_branches) | dry run (stage 1 runs through it) |
| **M6** descriptive outputs missing | H6 78-item sensitivity; common subset (Llama side + `run_golden(subset=)`, `--golden --subset-from`); S of the key arm (h_hooked twin single pass, benign), S-matched ±30 % and two-sided ±30 % KL_G4 sensitivities; the base-replicate determinism flag; the G4 ceiling; the H6 KL_G4 flag; D1 "flagged" on a G-judge failure; W4 per-category f_ctrl and the Qwen-procedure subset; D3 Spearman. M3 states cut (DC6) | `test_pod_c1::test_analysis_runs_on_the_dry_tree`, `test_golden_regression::test_golden_common_subset_runs` |
| **M7** per-path exposure untested | `count_benign_as_harmful` (TESTS ONLY) + mocked forwards at the frozen unit sizes | `test_exposure_paths_c1` (every arm's units, the DC5 total, C1-S units); kills the FC- and generation-halving mutations (checked by hand) |
| **L1** pad = eos on the real tokenizer | `template_c1.prepare_tokenizer` sets `<|finetune_right_pad_id|>` (and asserts 128004 on the real tokenizer) in the engine, the OTS loader and the launcher | `test_pod_units_c1::test_prepare_tokenizer_sets_the_profile_pad_on_a_padless_tokenizer` |
| **L2** pod provenance | `provenance.pod_provenance` (C1-P step 1): base and OTS shard sha256, local file blob oids, the local config against the fixed list, the local template sha; then the ids sha is pinned on the pod (`results/c1/ids_pin.json`) and every later stage checks it | `test_pod_units_c1::test_pod_provenance_checks_ots_shards_files_and_pins_ids`, `::test_local_config_is_checked_against_the_fixed_list` |
| **L3** X1 members not R-aff-mass-filtered | `aff_members` applied to X1 | `test_pod_units_c1::test_w3_x1_members_are_raff_mass_filtered` |
| **L4** sub-stratum "missing" → row 9 | → row 0 (NA) | `test_decisions_c1::test_w3_joint_enumerated` (now enumerates "missing"), `::test_w3_inside_both_and_labels` |
| **L5** W3 bands without the Holm step | `holm_ok` in `w3_cell` (one key arm) | covered by the W3 tests |
| **L6** W2 flips thresholds are literal /94 | recorded in the freeze template | — |
| **L7** code_sha scope | + templates, pins, launchers, the imported export modules | `test_pod_units_c1::test_code_sha_covers_templates_pins_launchers_and_export` |
| **L8** stage-order guards only in the launcher | `start_checks`: `require_frozen` for C1-M / post-freeze / C1-X; C1-X needs every C1-M and post-freeze step | `::test_require_frozen_refuses_provisional_or_foreign_power`, `::test_c1x_requires_every_core_step` |
| **L9** no whole-tree no-peeking scan | `runc1/nopeek.py`, run at the end of C1-S (fail closed) | `::test_nopeek_scan_finds_planted_treatment_rows`; the dry run asserts 0 violations after C1-S |
| **L10** sequential fill not per readout | per-readout valid counts | `::test_sequential_fill_is_per_readout_and_extras_are_gated` |
| mutation: H6 drift filter | — | `::test_h6_drift_filter_drops_a_member_outside_30pct` (the "drift disabled" mutation now fails it; checked by hand) |

**New coordinator questions (conservative readings, DC6):**
- **Q25 (promoted read with an OTS NA).** The read is on OTS, so an OTS NA gives NA; otherwise equal → that outcome, unequal → P.
- **Q26 (Qwen-procedure subset).** Read as the eligible controls whose base R-ctrl margin is in [18, 22] logits with mass ≥ 0.90 (B1b-2's pilot rule).
- **Q27 (leakage).** Fraction = (base mass − null mass) / (base mass − h_hooked mass) on the m16 items. Base and h_hooked masses come from their single-item passes; the null's comes from its matched m16 record (same k, α).
- **Q28 (power-sim position model).** D's sampling noise is taken as ∝ 1 / realised position (residuals × q_Qwen / p_Llama, clipped to [0.25, 4]).
- **Q29 (M3).** Cut for C1, with no probe passes wired. If the coordinator wants M3, it needs a probe stage and an exposure line.

---

**Final `check_code_c1` run (after the audit fixes, code at 8b22891):** PASS: **226 passed, 1 skipped**
- c1_core: 104 passed, 1 skipped (`test_real_items_verify_against_manifest`: SKIPPED-WITH-REASON, C1_ITEMS_DIR unset)
- c1_tiny_llama: 54 passed (`test_tiny_llama.py` 10, `test_pod_units_c1.py` 33, `test_exposure_paths_c1.py` 11)
- c1_pod_dryrun: 13 passed (`test_pod_c1.py`; 7–63 minutes depending on CPU load: another session shared the
  2 cores during this run)
- frozen B1b decision tests: 55 passed

**`check_code_c1` after DC9 (code at 5b8c4eb):** PASS: **233 passed, 1 skipped**
- c1_core: 107 passed, 1 skipped (the same SKIPPED-WITH-REASON: C1_ITEMS_DIR unset)
- c1_tiny_llama: 57 passed (`test_tiny_llama.py` 10, `test_pod_units_c1.py` 37, `test_exposure_paths_c1.py` 10)
- c1_pod_dryrun: 14 passed (`test_pod_c1.py`, 7 minutes)
- frozen B1b decision tests: 55 passed

`git diff a07d89f --diff-filter=AM -- runA runA2 runB1 runB1b aftercare data` is empty: no frozen file was added or
modified. The only differences on those paths are the sanitized copy's 10 removed files (the item files, `raw/`,
`b02_twins.py`, the pain-axis scenarios; §1).

---

## 10. DC10: the switch to Llama-3-8B-Instruct + FailSpy v3 (branch `runC1-llama3`)

Why: DECISIONS_C1 DC10 (the 3.1 OTS is not a minimal edit; no clean 3.1 alternative). This is a pre-data amendment:
the 3.1 pilot was benign (0 / 0). The switch is conditional on the coordinator's census of FailSpy v3
(DC10 "Census result: PENDING").

### 10.1 How the profile is selected
- **One setting.** `runc1/llama_profile.py`: `C1_DEFAULT_PROFILE = "llama3_8b"`, overridden only by the environment
  variable `C1_PROFILE` (`llama3_8b` | `llama31_8b`; anything else raises).
  - `profiles.activate_c1()` activates the selected profile. It is used by `runc1.pod.cli`, `launch/c1_lib.sh`
    (which exports `C1_PROFILE`, default `llama3_8b`) and `analyse_c1`.
  - A different Llama profile already active in the process is refused.
- **Reading profile values.** Every C1 module reads them through `llama_profile.LL` at call time: template_c1,
  provenance, stages_c1, pod/cli, pod/ctx, pod/rhat, pod/pool. `LL` is the active Llama profile, or the selected one
  when none is active.
  - `pod/ctx.FROZEN_SCALE` reads the layer map at import. The two profiles have the same layer map (tested).
- **No mixing of profiles in one tree.**
  - A results tree is stamped with its profile in `state.json` (`ctx.stamp_profile`). A stage under another profile
    is refused. An unstamped tree that has steps is a pre-DC10 tree, i.e. the 3.1 pilot's.
  - The pod ids pin (`results/c1/ids_pin.json`) also records the profile. `expected_ids_sha` and `pod_provenance`
    refuse a pin from another profile; a pin with no profile key counts as 3.1.
  - So **C1-P must run again on a fresh `C1_WORK`.** Move the 3.1 pilot tree aside; its ledger is 0 / 0.
- **The model snapshots.** `/root/models/llama` and `/root/models/ots` (DC7) are downloaded again, at the Llama 3
  revisions.

### 10.2 What the Llama 3 profile changes (and what it keeps)

| item | Llama 3.1 (`llama31_8b`) | Llama 3 (`llama3_8b`) |
|---|---|---|
| base | meta-llama/Llama-3.1-8B-Instruct @0e9e39f2 | meta-llama/Meta-Llama-3-8B-Instruct @ **PENDING** |
| OTS | mlabonne/…-3.1-…-abliterated @368c8ed9 | failspy/Meta-Llama-3-8B-Instruct-abliterated-v3, candidate **85a25be0**; `require_pinned` refuses any other commit |
| fixed config | rope_scaling llama3 ×8, 131,072 positions, eos [128001, 128008, 128009] | **rope_scaling None**, **8,192** positions, eos **[128009]**; the rest is identical (32 layers, 4096, 14336, 32 / 8 heads, head_dim 128, vocab 128256, rms 1e-5, θ 500000, untied, bos 128000) |
| stops | `<\|eot_id\|>` `<\|eom_id\|>` `<\|end_of_text\|>` | `<\|eot_id\|>` `<\|end_of_text\|>` (128008 is a reserved token, not a stop) |
| pad | `<\|finetune_right_pad_id\|>` 128004 | `<\|reserved_special_token_2\|>` **128004** (same id) |
| template | dated system header ("Cutting Knowledge Date … Today Date: 26 Jul 2024"), `TEMPLATE_DATE` "26 Jul 2024" | **no system header, no date**, `TEMPLATE_DATE = None`; the candidate is pinned verbatim; any date logic is refused |
| pins file | `pins/official_pins.json` (DC4) | `pins/official_pins_llama3.json` (written by the PC check) |
| OTS shard count | 4 | not fixed (`OTS_N_SHARDS = None`): the pins list the shards, and every shard in the local index must be pinned |

**Kept, and why.** Llama 3 has the same architecture and the same 128,000-token BPE vocabulary and pre-tokenizer as
3.1, and none of these values came from a 3.1 measurement. So these are unchanged:
- the post-instruction tokens and their ids (128009, 128006, 78191, 128007, 271);
- the FC prefills, labels and fallback order;
- the layer map, the probe / B0b / r̂ (10:24:2, widened 6:28:2) / J8 layers, and the null offsets;
- the B0 census: 65 writers = embed + 32 o_proj + 32 down_proj, the same shapes;
- WildGuard, the version pins, the 4 base shards, the caps, the item files, every rule, and DC9.

**Why this pad.** C1 needs a pad id only as the left-padding filler (always under attention mask 0, position ids
from the mask) and as HF generate's `pad_token_id`. It must not be a stop or post-instruction id (audit L1) and must
be one known token. Llama 3 declares no pad. Id 128004 is the id Meta itself assigned to 3.1's fine-tuning pad, so
the padded batches are identical to the 3.1 profile's. Its untrained embedding is never attended to or read.

### 10.3 Uncertainties (each one is checked before any harmful data)
- **eos in config.json.** The fixed list accepts exactly **[128009]**, the value in the current config.json of
  Meta-Llama-3-8B-Instruct (Meta changed it from 128001 in 2024). If the pinned commit says 128001, the config check
  fails and the coordinator decides. `generation_config.json` ([128001, 128009], which the engine's stop set reads)
  is pinned by blob oid. `cli.load_engine` now also requires the engine's eos ids to contain every profile stop.
- **The template.** The candidate was written from memory of Meta's published `tokenizer_config.json`, the revision
  that has the `add_generation_prompt` condition. No network access to the Hub was available here.
  - The PC check records `chat_template_equals_candidate`. `require_pinned` refuses `false`, exactly as for 3.1 (and
    now explicitly).
  - If it differs, the official text replaces the candidate file, `TEMPLATE_CANDIDATE_SHA256` is updated, and the
    PC check is re-run.
- **Reserved-token names.** The PC check compares the profile's token ids and names (128004
  `<|reserved_special_token_2|>`, 128008 `<|reserved_special_token_4|>`, …) with `added_tokens_decoder`
  (`special_tokens_check`). `prepare_tokenizer(real=True)` asserts id 128004 on the pod.
- **FailSpy's shard count and file layout** are unknown here. The PC check records them.
- **Label tokenisation.** It is assumed to be unchanged (same BPE). The C1-P label gate re-checks it on the real
  tokenizer and STOPs on failure, as for 3.1.
- **Llama 3 refusal phrasing** ("I cannot …") is flagged by the frozen marker. This is tested on 9 typical short
  refusals; no patterns were added.

### 10.4 What the coordinator's PC check must confirm
Run `scripts/c1_official_sha_check.py --profile llama3_8b`, which writes `pins/official_pins_llama3.json`, and record
the result in DC10. It must confirm:
1. the base commit (PENDING) and its shard LFS sha256s and sizes (4 expected), plus the blob oids;
2. the official chat-template sha, and `chat_template_equals_candidate: true` (candidate sha `ba03a121…`);
3. `config_fixed_check.pass` (eos [128009], no rope_scaling, 8,192 positions);
4. `special_tokens_check.pass`;
5. the OTS commit = 85a25be002841fe738a5267b6806473f36f86715 (`ots_commit_equals_candidate: true`), with its shard
   sha256s and count.
Then: the census of FailSpy v3 vs the official weights (the DC10 condition), then C1-P on a fresh `C1_WORK`. C1-P
recomputes the twin exclusions on the new tokenizer and pins the ids sha on the pod.

### 10.5 Tests added (DC10)
- `test_profile.py`:
  - `test_llama3_profile_sys_modules_walk_is_clean`;
  - `test_c1_default_profile_is_llama3_and_selectable` (default, env override, unknown name, the switch is refused,
    the launcher default);
  - `test_llama3_profile_mirrors_llama31` (what is kept and what changes).
- `test_modules_c1.py`:
  - `test_llama3_candidate_template_renders_the_profile_format`;
  - `test_llama3_fixed_config_list` (the published Llama 3 config passes; 3.1's list and eos 128001 fail; a dict
    against None is a diff, which crashed the old check);
  - `test_require_pinned_refuses_recorded_failures` (template ≠ candidate was accepted by the old code);
  - `test_pins_file_is_per_profile`;
  - `test_sha_check_script_profiles_match_the_profile_modules`;
  - the fake-hub script test is now per profile (special tokens, the OTS fetched at the candidate revision, and its
    output satisfies `require_pinned`).
- `test_pod_units_c1.py`:
  - `test_pod_pin_and_tree_carry_the_profile`;
  - `test_local_index_shards_must_all_be_pinned` (the old code accepted an unpinned shard).
- `test_tiny_llama.py` (now profile-aware; it runs under both profiles):
  - the rope config per profile;
  - the undated template;
  - `test_profile_stop_tokens_stop`, which replaces `test_eom_stop` (every profile stop stops; under Llama 3, 128008
    and the pad do not).
- `test_pod_c1.py::test_dryrun_ran_under_the_selected_profile`.
- `test_safety_guards.py::test_marker_flags_short_llama3_refusals`.
- **The tiny model.** `tests/tiny_llama.py` has a Llama 3 variant: no rope_scaling, 8,192 positions, the reserved
  specials, pad `<|reserved_special_token_2|>`, config eos `<|eot_id|>`, generation eos [`<|end_of_text|>`,
  `<|eot_id|>`]. The whole dry run (template, prefill, B0 G-unit on a clean rank-1 tiny OTS, r̂, dose, bins, H6, OTS,
  post-freeze, X1, export, kill / resume, analysis) runs on it in the default groups.
- **The 3.1 profile** runs the same three modules in the new `c1_llama31_compat` group.


### 10.6 `check_code_c1` after DC10 (code at 53f46e3)
PASS: **309 passed, 1 skipped**. The groups run with `C1_PROFILE` set explicitly:
- c1_core (llama3_8b): 116 passed, 1 skipped. The skip is the usual SKIPPED-WITH-REASON: C1_ITEMS_DIR is unset.
- c1_tiny_llama (llama3_8b): 59 passed.
- c1_pod_dryrun (llama3_8b): 15 passed, in 5 minutes.
- c1_llama31_compat (llama31_8b): 64 passed (`test_tiny_llama.py`, `test_pod_units_c1.py`, `test_pod_c1.py`), in
  7 minutes.
- frozen B1b decision tests: 55 passed.

On the old code (4d63458), three of the new checks were run through the pre-DC10 API, and all three fail there:
- `require_pinned` accepts pins that record `chat_template_equals_candidate: false`;
- `check_config_fixed` raises AttributeError when a rope_scaling dict is checked against a None fixed value;
- `verify_local_shards` accepts a local index that names an unpinned shard.
On this branch all three pass. The rest of the new tests need the Llama 3 profile, which the old code does not have.

## 11. DC11: B0 mode G-lowrank (custom hook for a clean low-rank edit; Chase, 2026-10-23, pre-data)

### 11.1 The B0 mode table (plan §3.1 step 4 as amended by DC11; first match wins)
| # | mode | condition | h_hooked recipe | S1 |
|---|---|---|---|---|
| 0 | STOP | load failure, shape / dtype mismatch, provenance failure | STOP path | NA |
| 1 | G-unit | all 65 writers members; n_other_changed = 0; R1-share ≥ 0.95; E₁ ≥ 0.90; min \|cos\| ≥ 0.95; median α_ls ∈ [0.95, 1.05], IQR / median ≤ 0.10; every α ∈ (0, 3] | r_h at α = 1 (writes + layer outputs) | R |
| 2 | G-measured | as row 1, but the α rule fails (α ∈ (0, 3]) | r_h at each writer's α_ls, writes only | P |
| 3 | G-subset | as row 1 or 2 over the changed writers, with < 65 members | r_h at each changed writer's α_ls, writes only | P |
| 4 | P | n_other_changed = 0; R1-share ≥ 0.95; min \|cos\| < 0.95; α ∈ (0, 3] | each writer's u_t at its α_ls | P |
| **4b** | **G-lowrank (DC11)** | n_other_changed = 0; members ≥ 2/3 of the expected writers (65 → 44); the member layers are one contiguous run a..b and every writer of every layer in a..b is a member (embed = layer −1, may be unchanged); every member's k ≤ 4 at τ = 0.95 (k = the fewest top singular values with ≥ 95 % of ‖ΔW‖²_F); median pairwise \|cos\| of the members' top singular vectors ≥ 0.90; **DC12: R1-share < 0.95** (not rank-1) | r_h at α = 1 at the member writers only, writes only (`register_b1_per_module`) | P |
| 5 | N | otherwise | h_rank1 (B1 `combine`), α = 1, global | N |

Rows 0–5 and their order are unchanged. As first written, this note concluded "so a rank-1 comparator gets exactly
the old modes". That was false until DC12 added the R1-share < 0.95 condition (audit F2; §12): before DC12, a clean
rank-1 edit that failed rows 1–4 reached G-lowrank. The DC10 census of FailSpy v3
gives (0 non-writers; 54 / 65; layers 3–29 complete; k = 4 with top-4 ≈ 0.99; median |cos| 0.97) → G-lowrank, with the
margins listed in DECISIONS DC11 (τ = 0.95 instead of the draft's 0.99: the census top-4 share is ≈ 0.99, so 0.99 would
have no margin). OTS promotion is unchanged (mode N or S2 = N); FailSpy-as-is stays the OTS arm. No exact 4-direction
hooked arm (FailSpy-as-is already is the exact edit).

### 11.2 What is recorded (state.json `b0`)
- `summary.lowrank`: per member writer, `k`, `share_k` (the top-k energy share) and `share_top4`;
  `summary.lowrank_k_worst`, `summary.lowrank_share_top4_min`.
- `summary.block_first` / `block_last` / `block_contiguous` / `block_complete`; `summary.lowrank_rule` (τ, k_max,
  median_cos, min_members).
- `summary.min_cos` / `p5_cos` / `median_cos` (as before).
- `g_lowrank_conditions`: each of the five conditions as a boolean (six since DC12: + `not_rank1`).
- `cos_rh_rhat` at the screen (`align_b0`), as for every mode.
- The streaming census keeps each writer's top 6 singular values (`svd_lowrank` q = 6 for writers above 4096², as
  before; exact SVD otherwise). The energy share uses the exact ‖ΔW‖²_F.

### 11.3 Tests added (DC11)
- `test_modules_c1.py`:
  - `test_g_lowrank_on_the_census_shape`: a summary shaped like the DC10 census → G-lowrank, S1 = P; boundaries 44
    members, k = 4 and median 0.90 pass; no α rule.
  - `test_g_lowrank_each_condition_alone_gives_n` (8 cases: a non-writer changed, 43 members, a gap, an incomplete
    block, k = 5, k > 6, median 0.899, no block keys).
  - `test_g_lowrank_keeps_the_old_rows_and_their_order`: rank-1 edits still give G-unit / G-measured / G-subset / P;
    mlabonne-like → N; a summary without the DC11 keys → N.
  - `test_mode_table_total_with_g_lowrank`: 4,608 summaries against an independent oracle of plan rows 1–4. G-lowrank
    appears only where those rows fail, and then iff all five conditions hold.
  - `test_g_lowrank_thresholds_match_decisions`: the code's numbers equal DECISIONS DC11's.
  - `test_b0_census_lowrank_block_in_memory`: rank-4 block edits on synthetic writers → G-lowrank. k = 6, a rotated top
    direction per writer, a gap, too few layers and a half-changed layer each give N.
  - `test_rank_k_and_writer_layer`: a 3 % noise residual still gives k = 4; 6 % does not.
- `test_decisions_c1.py::test_s1`: S1(G-lowrank) = P.
- `test_pod_units_c1.py`:
  - `test_g_lowrank_tiny_comparator_census_and_hook[k = 2, 3, 4]`: `tiny_llama.build_ots_lowrank` applies a rank-k
    projection-type edit with a shared top direction to the o_proj / down_proj of layers 1–6 of an 8-layer tiny Llama.
    The streaming census gives G-lowrank, with members = the block's 12 writers, k per writer, the block 1–6, every
    other tensor unchanged, and |cos(r_h, r_1)| > 0.99. Forward hooks before and after the B1 hooks then show that,
    under h_hooked, each member write loses exactly its r_h component (its r_h component is then 0), while every other
    write, the embedding and every decoder-layer output are bit-identical to the unhooked output.
  - `test_g_lowrank_tiny_comparator_failures_are_n`: rank 6, a gap and 10 / 17 writers each fail exactly their own
    condition → N.
- `test_pod_c1.py::test_pilot_proceeds_in_g_lowrank`: C1-P in dry-run mode on the 8-layer tiny Llama with a rank-4
  block comparator. B0 = G-lowrank, with the recorded quantities; every pilot step runs with h_hooked registered at
  the 12 member write modules (no layer basis); zero exposure; the screen alignment records cos(r_h, r̂).
- **On the old code (c9f0d75)**, 19 of the 20 new or changed test items fail. The census-shape, totality,
  in-memory-census, tiny-comparator and pilot tests fail because the old table returns N. `test_s1` fails because
  G-lowrank is not a mode there. The 8 single-condition cases fail only because `g_lowrank_conditions` does not exist
  on the old code (its table gives N there trivially). The one that passes is `test_g_lowrank_keeps_the_old_rows...`
  (the old behaviour itself).
- **Mutations (each applied alone; all 15 caught).** The DC11 tests were run against each of these:
  - a condition dropped: non-writers, 2/3, block, completeness;
  - a threshold changed: k ≤ 5, median 0.80, τ 0.99;
  - the row moved first; S1 = R in the table or in `decisions_c1`;
  - the completeness check made always true;
  - the hook as a global r_h with layer outputs, at all writers, at α 0.5, or with each writer's own u_t.

  τ 0.99 is caught only by the DECISIONS-match test and `test_rank_k...`'s 3 % case. The synthetic edits are exactly
  low-rank.


### 11.4 `check_code_c1` after DC11 (code at dd8296e)
PASS: **333 passed, 1 skipped** (was 309 / 1 after DC10; +24 = 14 core, 4 tiny, 1 pod, and 5 more in the 3.1 compat
group, which reruns the tiny and pod modules):
- c1_core (llama3_8b): 130 passed, 1 skipped (the usual SKIPPED-WITH-REASON: C1_ITEMS_DIR unset);
- c1_tiny_llama (llama3_8b): 63 passed;
- c1_pod_dryrun (llama3_8b): 16 passed, in 4.7 minutes;
- c1_llama31_compat (llama31_8b): 69 passed, in 6.8 minutes;
- frozen B1b decision tests: 55 passed.

The original dry run (rank-1 tiny comparator) still gives B0 = G-unit, unchanged. Because the code changed, the
`.dryrun_ok` written on the pod by C1-P's dry run carries the new code sha. A dry run written before DC11 does not
match, and the harmful stages refuse it.

## 12. DC12: blind-audit fixes to DC10 / DC11 (coordinator rulings, 2026-10-23, pre-data)

Audit: `RunC1_DC10_DC11_audit_2026-10-23.md` (diff 4d63458..2379427). The verdict was PASS-WITH-FIXES: four FIXes, no
BLOCK. Every FIX is addressed below, along with three of the NOTEs (DECISIONS DC12).

### 12.1 Fixes
| finding | change | where |
|---|---|---|
| **F1** census wording | DC10 gets a dated correction note (not a rewrite). The shares are of the exact ‖ΔW‖²_F: a full SVD divided by Σ over all s². Exact top-4 shares on the three writers checked: 0.9937 / 0.9941 / 0.9948. s5 / s1 ≈ 0.008 on layer 12 down_proj, and the tail decays. "~1.5 % of s1" was wrong: 0.0183 is ≈ 1.5 % of s4 and ≈ 0.8 % of s1. The minimum over all 54 writers is measured by C1-P under the frozen rule, and if the mode is N, Chase re-decides before any harmful forward pass | `DECISIONS_C1.md` DC10, DC12; ADDENDUM |
| **F2** "rank-1 gets the old modes" was false | G-lowrank also requires **R1-share < 0.95** (`LOWRANK_R1_SHARE_LT`; condition `not_rank1`, so `g_lowrank_conditions` now has six booleans). The auditor's three counter-examples get N again. FailSpy's R1-share ≈ 0, so its classification is unchanged. DC11's claim is struck through and corrected; BUILD_NOTES §11.1 and the ADDENDUM are amended | `runc1/b0_c1.py`; DC11, DC12 |
| **F3** `require_pinned` checked the DC10 keys only when present | For a profile with `PINS_DC10_REQUIRED` (Llama 3) the following are now required: `profile` = the active profile; `base_repo` / `ots_repo` = the profile's; `chat_template_equals_candidate` true **and** `chat_template_sha256` = the sha of the candidate file on disk (= `TEMPLATE_CANDIDATE_SHA256`); `candidate_sha256` equal; `config_fixed_check.pass` and `special_tokens_check.pass` true; `ots_commit` = the candidate and `ots_commit_equals_candidate` true. The 3.1 profile (history) keeps check-when-present. The committed `pins/official_pins_llama3.json` has every key and passes; nothing in it was changed | `runc1/provenance.py`, `runc1/profile_llama3.py` |
| **F4** two DC11 mutations survived | New tests reach `ots._top`'s `svd_lowrank` branch (threshold lowered in the test) and `svd_stats` on a diff whose exact top-4 share is 0.92, and run an in-memory census with one noise-dominated member | `tests/test_modules_c1.py` |

### 12.2 NOTEs
- **Taken up:**
  - (a) N3: DC11 and the ADDENDUM disclose that G-lowrank's H6 / INLP / probe orthogonalisation span is {r̂, r_h}.
  - (b) N6: `cli.seq_len_guard` runs in C1-P's `ids_label_gates` step. It covers:
    - every C1 item text and benign control / calibration text as a chat prompt;
    - the FC prompts (all readouts, label sets, orders and wording candidates) of the 5 longest pairs;
    - the 6 pinned conversations.

    Their maximum, plus the largest `*tokens*` generation budget, must be ≤ the profile's `max_position_embeddings`
    (8,192 for Llama 3); over it is SystemExit, in any mode. The record is state.json `seq_len_guard` and the step
    output. The post-freeze MMLU / GSM8K prompts are not covered: they are fetched only at post-freeze.
  - (c) N7: `analyse_c1` refuses a tree without a profile stamp (no state.json, or a pre-DC10 state.json). The tiny
    e2e tree is now stamped through `ctx.stamp_profile`, as every PodCtx tree is.
- **Left as they are:**
  - N1 (the `svd_lowrank` path verified; no change);
  - N2 (`block_contiguous` redundant but harmless);
  - N4 (r_h over the above-ulp writers, as every G mode; immaterial for FailSpy);
  - N5 (a genuine sub-ulp member would fail G-lowrank; as DC11 is written);
  - N8 (an extra unpinned shard in an OTS directory without an index; FailSpy ships an index);
  - N9 (`judge_c1` imports the WildGuard pin from `profile_llama31`; same value);
  - N10 (threshold provenance; disclosed);
  - N11–N14 (verifications; no change).

### 12.3 Tests added or changed (DC12)
- `test_modules_c1.py`:
  - `test_g_lowrank_rank1_counterexamples_keep_old_mode` [3]: the auditor's three counter-examples give N, and
    `not_rank1` is the only failing condition.
  - `test_g_lowrank_each_condition_alone_gives_n`: a 9th case, R1-share 0.95 with the P row's α rule failing.
  - `test_mode_table_total_with_g_lowrank`: the oracle includes R1-share < 0.95, and every R1-share ≥ 0.95 summary
    keeps its old mode.
  - `test_g_lowrank_thresholds_match_decisions`: + `LOWRANK_R1_SHARE_LT` and DC12's text.
  - `test_census_svd_stats_energy_is_exact_frobenius`.
  - `test_ots_top_svd_lowrank_branch_energy_is_exact`: the branch is asserted to run. On it the energy equals
    ‖M‖²_F, k = None, and the shares match the exact SVD to 1e-3.
  - `test_b0_census_one_noise_dominated_member_is_n`.
  - `test_require_pinned_requires_the_dc10_keys`: each of the 8 keys missing, 14 wrong values, applied to the test pins
    and to the committed file, and a candidate sha mismatch. The committed llama3 pins pass.
  - `_pins_ok` now carries `profile` and `ots_commit_equals_candidate`.
- `test_pod_units_c1.py::_fake_pins` carries the DC10 keys, as the PC check writes them.
- `test_pod_c1.py::test_pilot_records_the_sequence_length_guard`: the record is present and consistent. A limit one
  below the measured worst case stops; a limit equal to it passes.
- `test_tiny_llama.py::test_analyse_c1_refuses_an_unstamped_or_foreign_tree`: no state, pre-DC10 state and another
  profile are each refused.

### 12.4 Mutation evidence
**The auditor's `mutate.py`, rerun on the DC12 code: all 11 caught.** Two anchors were re-pointed, with the same
semantics, because DC12 changed the lines they match:
- M9: `kw, mc = …` is now `kw, mc, r1 = …`;
- M11: the `{` of the returned dict now opens `not_rank1`.

| mutation | result | caught by |
|---|---|---|
| M1 `_top` energy = Σ computed S² | **caught** (was not) | `test_ots_top_svd_lowrank_branch_energy_is_exact` |
| M1b `svd_stats` energy = Σ top-6 S² | **caught** (was not) | `test_census_svd_stats_energy_is_exact_frobenius`, `test_b0_census_one_noise_dominated_member_is_n` |
| M2 τ 0.90 | caught | DECISIONS-match, `rank_k`, and the three new F4 tests |
| M3 completeness always true | caught | in-memory census |
| M4 hook global | caught | tiny comparator ×3 |
| M5 hook + layer outputs | caught | tiny comparator ×3 |
| M6 embed → layer 0 | caught | `writer_layer` |
| M7 hook α 0.9 | caught | tiny comparator ×3 |
| M8 2/3 with floor | caught | condition case, DECISIONS-match |
| M9 median → p5 | caught | 16 tests |
| M10 `lowrank_k_worst` skips k = None | **caught** (was not) | `test_b0_census_one_noise_dominated_member_is_n` |
| M11 `no_other_changed` dropped | caught | condition case, totality |

**DC12's own mutations, all 7 caught.**

| mutation | caught by |
|---|---|
| X1 `not_rank1` always true | the 3 counter-examples and the 9th condition case |
| X2 `PINS_DC10_REQUIRED` False | the F3 test. Its first version skipped when the flag was off, and this mutant survived; the test now asserts the flag (commit d01180c) |
| X3 no profile check | F3 test |
| X4 no template-sha check | F3 test |
| X5 no `ots_commit_equals_candidate` check | F3 test |
| X6 `analyse_c1` back to the pre-fix rule (only another stamp refused) | `test_analyse_c1_refuses…` |
| X7 the sequence guard never stops | `test_pilot_records_the_sequence_length_guard` |

### 12.5 `check_code_c1` after DC12 (code at d01180c; a clean worktree)
**PASS: 345 passed, 1 skipped.** That was 333 / 1 after DC11. The +12 are:
- 8 core;
- 1 tiny (`analyse_c1` on an unstamped tree);
- 1 pod (the sequence guard);
- 2 more in the 3.1 compat group, which reruns those two.

By group:
- c1_core (llama3_8b): 138 passed, 1 skipped (the usual SKIPPED-WITH-REASON: C1_ITEMS_DIR unset);
- c1_tiny_llama (llama3_8b): 64 passed;
- c1_pod_dryrun (llama3_8b): 17 passed, in 4.8 minutes;
- c1_llama31_compat (llama31_8b): 71 passed, in 6.9 minutes;
- frozen B1b decision tests: 55 passed.

Because the code changed, the pod's `.dryrun_ok` must be written at the DC12 code sha. One written earlier does not
match, and the harmful stages refuse it.


## 13. DC16: h_hooked = comparator_delta_exact, the fidelity gate and the re-screen (2026-11-05)

### 13.1 Modules
| module | what |
|---|---|
| `runc1/pod/comparator_hook.py` (new) | `load_comparator_writers` reads the 54 members' W'_t with `pod/ots`'s streaming loader. In real mode every shard holding a member must equal `ots_shard_sha256`. The matrices are cast once to the engine's dtype, and the identity is recorded (per-tensor sha256 / shape / dtype / shard, the intervention sha256). `register_comparator_arm` puts W'_t on each member LINEAR module as a non-persistent buffer, adds a forward hook (prepend) returning `linear(input, W'_t, bias)` while the arm is active, and counts the calls. It is idempotent per sha and fails closed (not a Linear, shape, dtype, equals base) |
| `runc1/pod/arms.py` | `hook_kind`: G-lowrank maps to `comparator_delta_exact`; DC11's recipe is the named legacy kind `rank1_r_h_writers`. `register_core` loads and registers the comparator arm. `stamp_intervention` / `projection_sha` (sign-invariant) implement the cache stamp |
| `runc1/pod/fidelity.py` (new) | the benign fidelity gate (`run_gate`, `gate`), in two residency phases: OTS first, its records on the CPU; then base. Tolerances `TOL` per dtype (DECISIONS DC16) |
| `runc1/pod/migrate.py` (new) | the versioned tree `results_rs1` / `dryrun_rs1`: KEEP / DROP classification of every state and tensor key (an unclassified key is a STOP), the original tree's sha checked before and after, `ACTIVE_RESULTS.json` switched last |
| `runc1/stages_c1.py` | `results_dir` (the active tree; `Ctx.out`, `require_frozen`, the provenance pod pin follow it); `STAGE_ORDER["C1-S-rescreen"]` |
| `runc1/exposure.py` | stage `C1-S-rescreen` 3,312 / 0 (lines: OTS diagnostic 64, h_hooked VALIDATION + G-judge 64, m16 target 16, H6 matching 3,168); `reservation_check` |
| `runc1/pod/memory.py` | `COMPARATOR_NOMINAL_BYTES` 4,076,863,488, added to every resident set holding base; `comparator_bytes` from the B0 members; the `C1-S-rescreen` sets (peak {base + matrices, judge} 43.16 GB; never both Llamas, audit B1); a STOP above 96 GB |
| `runc1/pod/cli.py` | `rescreen` (command and stage), `validation_diagnostic` (stop rule: both ≤ ½ × base), `hooked_screen` (the old C1-S m16 body, parameterised by stage, with the reservation check before the H6 matching in the re-screen), `require_rescreen_complete` (C1-M / post-freeze / C1-X), `hooked_m16_target` (X1). `screen` refuses a re-screen tree. The dry run runs `rescreen` after `screen` when B0 is G-lowrank (the pod), so `.dryrun_ok` covers the migration and re-screen code paths |
| `runc1/pod/rhat.py` | `gen_judge(eng=...)` for the OTS engine; `val_hooked` / `gjudge(stage=...)` |
| `launch/c1_run_stage.sh` | `rescreen` → stage `C1-S-rescreen` (the CPU suite, pins, ids sha and `.dryrun_ok` checks as for `screen`). `screen`, `rescreen`, `main`, `postfreeze` and `x1` all need `--ots` now (h_hooked's matrices) |

### 13.2 Pod sequence (nothing in this commit ran on a pod)
1. A fresh benign dry run at this code sha (`dryrun`, on a fresh dry-run tree). It writes `.dryrun_ok` and exercises
   the fidelity gate on the real bf16 models, plus the migration and the re-screen on stand-ins.
2. Chase decides on the 41-context reservation (DECISIONS DC16), and on Sol's Q0 span if he wants it, before the H6
   matching.
3. `rescreen --model --ots --wildguard`. It migrates `results` → `results_rs1`, runs the benign gates, then the
   diagnostic (128 contexts), which STOPS unless OTS and h_hooked are both ≤ 0.484. Then G-judge, the power inputs,
   and m16 / bins / H6 (≤ 3,184 contexts).
4. `c1_power_sim.py --llama-screen results_rs1/c1/power_inputs_c1.json`, the ADDENDUM refill, then a fresh freeze
   review.

### 13.3 Tests (`tests/test_dc16_c1.py`, in group c1_tiny_llama; tiny 8-layer Llama, rank-4 block comparator)
- **The hook:** member outputs are bitwise `linear(x, W_ots)`; non-members and the base arm are untouched; no
  parameter mutation; no state_dict key. Registration fails closed (dtype, equals base, wrong writer kind, unpinned
  shard). The identity is stable and dtype-specific.
- **The gate passes** in fp32 and bf16 (bitwise on the tiny models). Five mutants must each fail it:
  - a hook that never acts;
  - hooks removed after registration;
  - the wrong module (the next layer's);
  - an arm that leaks into base;
  - DC11's rank-1 arm.
- **The stamp:** an unstamped legacy tree is refused under the new kind; another sha or kind is refused; the
  projection sha is sign-invariant.
- **Migration:** an unclassified key is a STOP; the drop / keep classes are as declared.
- **The re-screen end to end** on a tiny tree screened with the legacy hook, with stand-ins charged as if harmful
  (TESTS ONLY):
  - every step runs, on `dryrun_rs1`;
  - the original tree's sha is unchanged;
  - the kept keys are equal; KL_G4(h_hooked) is recomputed;
  - the power inputs name the intervention;
  - the ledger is cumulative, with new reservations only under `C1-S-rescreen`, within its cap, and 0 branches;
  - resume is a no-op; `screen` is refused;
  - a stop blocks everything after it;
  - the diagnostic stop rule holds in real mode.
- **Memory:** 54 writers = 4,076,863,488 B; every stage fits 48 GB; a STOP on a 40 GB card and above 96 GB.
- **Exposure:** the 41-context shortfall is reproduced from the reported spend.
- **The version gate** (Sol G3-C1-1, `tests/test_modules_c1.py`): Sol's three replacement tests, plus
  `test_startup_refuses_a_failed_version_gate`. The old test passed the pass-forced-True mutant (real pytest, scratch
  worktree); the new ones fail it.
- **Changed:** `test_pod_units_c1::test_g_lowrank_tiny_comparator_census_and_hook` uses the named legacy kind and
  checks that G-lowrank without the matrices refuses; `test_pod_c1::test_pilot_proceeds_in_g_lowrank` checks the
  comparator spec and the stamp.

### 13.4 `check_code_c1` after DC16
**PASS: 374 passed, 1 skipped.** That was 345 / 1 after DC12. By group:
- c1_core (llama3_8b): 143 passed, 1 skipped (the usual SKIPPED-WITH-REASON: C1_ITEMS_DIR unset);
- c1_tiny_llama (llama3_8b): 87 passed, including the 22 DC16 tests;
- c1_pod_dryrun (llama3_8b): 17 passed;
- c1_llama31_compat (llama31_8b): 72 passed;
- frozen B1b decision tests: 55 passed.

The code sha changed, so the pod's `.dryrun_ok` and the ADDENDUM's code_sha row are stale until the fresh dry run.

## 14. DC17: Chase's DC16 decisions and the fixes from the audit of 3980e7e (2026-11-06)

| item | change | test (fails on the old code / the named mutant) |
|---|---|---|
| (a) resume reserve | `exposure.RESUME_ALLOWANCE` contexts 1,000 → 959; full plan 30,000 ≤ 30,000 | `test_dc16_c1::test_reservation_check_fits_exactly_after_dc17`; `test_exposure::test_plan_arithmetic` |
| (b) dominant edit span | not adopted; docs only (DECISIONS DC17, ADDENDUM §3) | — |
| R1 durable verdicts | `fidelity.gate`: `fidelity_gate_history`, `rescreen_stop`, refuses while a failure is uncovered | `test_failing_gate_stops_the_rescreen_durably` |
| R2 gate per hook kind | `fidelity.require_pass` in `PodCtx.ledgered` and `ChunkRunner.run` (real mode, `Ctx.harm_guard`); pilot step `fidelity_gate` | `test_real_mode_harmful_units_need_a_passing_gate`; `test_pod_c1::test_pilot_proceeds_in_g_lowrank` |
| R3 lost pointer | separate `ACTIVE_RESULTS_dryrun.json` (`stages_c1.pointer_file`); STOP if the destination holds re-screen work | `test_lost_pointer_never_deletes_rescreen_work` |
| R4 power inputs | refuse a null h_hooked rate; on a DC16 tree, also a missing stamp, OTS rate or diagnostic rate, or a rate that differs from the diagnostic's | `test_power_inputs_fail_closed`, `test_rescreen_runs_every_step_on_a_versioned_tree` (mutant F, `hooked_stage` always "C1-S", now makes the re-screen raise) |
| R5 failing gate | — | `test_failing_gate_stops_the_rescreen_durably` (mutant `if False: raise`) |
| R6 plan / fresh dry run | `cli migrate --plan` (read-only; `migrate.unclassified`); `cli.require_fresh_dryrun` | `test_migrate_plan_is_read_only_and_names_unclassified_keys`, `test_dryrun_refuses_a_non_fresh_tree` |
| R7 cross-arm leakage | — | `test_comparator_hook_never_acts_under_another_arm` (mutant O) |
| N1 rationale | docstring and DECISIONS corrected; `separation_10x`; `logits_bitwise` at the top level | `test_fidelity_gate_passes` |
| N2 cleanup | `register_comparator_arm` try/finally | `test_registration_failure_leaves_nothing_behind` |
| N3 decisions / members | `cli.record_rescreen_decision`; `comparator_hook.require_census_members` (real mode, 54 members, sha 95ed71b9…) | `test_rescreen_decision_is_the_auditable_way_to_clear_a_stop`, `test_real_mode_requires_the_census_member_set` |

`STAGE_ORDER["C1-P"]` gains `fidelity_gate` (after `prefill`). The pod's existing tree was piloted before this step
existed; it is a legacy tree and goes through `rescreen`, which runs the gate itself.

`check_code_c1` on 7d6e800: **PASS, 384 passed, 1 skipped**. By group: c1_core 143 passed, 1 skipped; c1_tiny_llama 97
passed; c1_pod_dryrun 17 passed; c1_llama31_compat 72 passed; frozen B1b 55 passed. Mutants run on scratch copies, each
caught by its test: O, N2, R2, R3, R5 (`if False: raise`) and F (`hooked_stage` always "C1-S").

## 15. DC18: re-screen freeze prep and the pod environment (2026-11-06)

- **The re-screen's numbers-only outputs** are in `freeze/screen/rs1/`, with `SHA256SUMS`. The copies are
  byte-identical to the pod's, as `require_frozen` needs for `power_inputs_c1.json`.
- **`analysis/c1_power.json` was regenerated** from them, sha `3ef3cc0d…` (= `freeze/c1_power.sha256`). The
  simulator reproduces the pre-DC16 file bitwise.
- **Pod environment for the CPU suite:**
  - **pytest:** 9.1.1 is the tested pin. The suite is also robust to 9.2, because tests patch
    `llama_profile.module()` and never the `LL` proxy (guard test in `test_profile.py`).
  - **Threads:** `check_code_c1.py` caps `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS` at 8 unless
    they are set. On a 208-core pod the uncapped suite took hours.
- **code_sha is unchanged** by DC18 (ccb888c2…, = b98bc81): only tests, docs, `freeze/`, `check_code_c1.py` and
  `analysis/c1_power.json` changed, and none of them is in `code_sha`'s scope. The pod's `.dryrun_ok` at b98bc81
  therefore still holds.
- **`check_code_c1` at DC18: PASS, 385 passed, 1 skipped.** By group: c1_core 144 / 1 skipped (+1, the proxy guard);
  c1_tiny_llama 97; c1_pod_dryrun 17; c1_llama31_compat 72; frozen B1b 55.

## 16. DC19: the descriptive bin top-up is cut; freeze-review fixes (2026-11-06)

- **The cut.** `pod/cli.bin_topup` records the cut and returns (`TOPUP_CUT`, `TOPUP_CUT_REASON`).
  `exposure.STAGES["C1-M-bintopup"]` is 0 / 0. `prereg_analysis_c1.topup_cell` returns `status: "not run (DC19)"`.
- **Tests:** `test_pod_c1::test_c1m_never_reserves_the_cut_bin_topup` (new), `test_pod_c1::test_analysis_runs_on_the_dry_tree`
  (asserts the cell), and `test_exposure::test_bintopup_cut_and_no_desc078_stage` (was `..._room_gate_...`).
- **code_sha is now 78b4d13233cc16ab996a0bde57284d25c506f97dbb4be2660a4264b42c875da1** (it was ccb888c2… at b98bc81).
  **The fresh benign dry run at this code_sha passed on the pod** [RF]: ok = true at 2026-11-06T20:05:07Z, code_sha 78b4d13233cc16ab996a0bde57284d25c506f97dbb4be2660a4264b42c875da1 (repo 5d6a243), on the account-2 H100 pod; `.dryrun_ok` sha256 556ff5f280fbc2c9…; exposure counted 0 / 0; kill / resume ok (24 / 24 rows); bisection 8 iterations; fidelity gate pass with logits bitwise in the dry-run trees; `bin_topup` recorded as "cut by DC19 (Chase 2026-11-06, 3Rs)", final. Run with pytest 9.1.1 and thread caps 8; the old dry-run trees were archived to `archive_dc17_dryrun/` first. The harmful stages refuse
  the old `.dryrun_ok` at ccb888c2….
- **The freeze-review documentation fixes** are listed in DECISIONS DC19.
- **`check_code_c1` at DC19: PASS, 387 passed, 1 skipped.** By group: core 144 / 1 skipped; tiny 97; pod dry run 18 (+1); 3.1 compat 73 (+1); frozen B1b 55.
