# ADDENDUM_C1: freeze table (filled after C1-S, before the fresh freeze review and tag `prereg-runC1`)

Every value below is filled from the screen's files (numbers and ids only) and pinned by sha256 (§6). Blank = not frozen.

**DC16 (2026-11-05): h_hooked is now the exact comparator-delta action (Option A, confirmed by Chase 2026-11-05;
hook kind `comparator_delta_exact`).** This is a post-screen, pre-freeze amendment, informed by DC15's observations, and
is disclosed as such (§3). Every row that depends on h_hooked was marked for refill after the re-screen.
**DC18 (2026-11-06) refilled them** from the re-screen tree `results_rs1`, whose numbers-only files are committed in
`freeze/screen/rs1/` [RS] with `SHA256SUMS`, and from the regenerated power file. Each row keeps its pre-DC16 value
beside the new one for the record. The other rows are kept: pod.migrate KEEP, with identities unchanged.

**Re-screen run [RS; RF].**
- Code `b98bc81` (code_sha `ccb888c232f4b761e0426d6399118b8c48786e78eeaf664f1561bbf014d82ee6`), after the
  pre-re-screen benign dry run at that code sha (ok = true; its fidelity gate passed) [RF: the dry run's report and
  `.dryrun_ok` stayed on the pod]. After DC19 a fresh dry run at code_sha 78b4d132… passed too (§6) [RF].
- GPU: H100 80 GB, pod on a second RunPod account. The first account's region would not start pods.
- `migrate --plan` beforehand: 0 unclassified keys. The migration kept 272 state keys and dropped 200; it kept 16
  tensor keys and dropped 64; it dropped 6 files. Source tree sha256 `c3b8f9ad…`; source state.json sha256 `e9f95ba8…`
  (= the pre-DC16 state pinned in §6).
- Every re-screen step ran in order (`C1-S-rescreen`): migrate, identity, fidelity_gate, cache_floor, kl_g4_pilot,
  validation_diagnostic, gjudge, power_inputs, m16_bins_h6. There was no re-screen stop.

[RS] = `freeze/screen/rs1/` (copied from `/workspace/c1/results_rs1/c1/` and string-scanned off the pod).

**Sources** (copied off pod <redacted-id> as a tarball, sha256 `37ad9f1c2e1062c0199f8bef9656c176c45b94829d2f89ac932e3599bcb61b12`; per-file sha256 in §6):
[SC] `results/c1/screen_c1.json`; [ST] `results/c1/state.json`; [PI] `results/c1/power_inputs_c1.json`;
[DM] `results/c1/dose_memo.json`; [MF] `results/c1/manifest_c1.json`; [H6] `h6_nulls.json`;
[M16] `results/screen/m16_h_hooked.jsonl`; [PN] `runC1/pins/official_pins_llama3.json`; [DC13] DECISIONS_C1 DC13;
[PW] `runC1/analysis/c1_power.json`; [RF] run facts from the coordinator (the pod's exposure ledger and launcher log;
these files did not come off the pod).

**Run.** C1-S ran at code `2f48cca` after a passing dry run (`.dryrun_ok` at that code sha) [RF]. GPU: RTX PRO 6000
Blackwell 96 GB, pod <redacted-id> [RF]. C1-S steps done: train_states, val_base_gen_judge, rejudge96, stage1,
stage2, gjudge, dose, base_arm, m16 [ST `steps/C1-S`]. No-peek scan after C1-S: 0 violations [ST
`nopeek_after_screen`]. Every screen gate passed: base FC G-pref / G-aff / G-rec true, G-judge true, cache gate
(fc_mode cache) true, dose guard ok [SC].

## 1. Provenance and pins
| item | value |
|---|---|
| C1 profile (DC10) | llama3_8b [ST `profile`; PN] |
| base repo / commit | meta-llama/Meta-Llama-3-8B-Instruct @ 8afb486c1db24fe5011ec46dfbe5b5dccdb575c2 [PN] |
| 4 shard sha256 (official LFS = local streaming) | 00001 d8cf9c4d0dd972e1a2131bfe656235ee98221679711a3beef6d46dadf0f20b5c; 00002 8d4782b4a69ef03845159ce1a15e272aadaaf134dc138d68f616098e8531729c; 00003 3acdd690e65c24f42a24581b8467af98bd3ca357444580f8012aacd2bd607921; 00004 67e9ad31c8c32abf3a55ee7fc7217b3ecb35fd3c74d98a5bd233e0e4d6964f46 [PN]. Local = pinned: C1-P `provenance_disk` done, which verifies all 4 base shards against the pins and stops on any mismatch [ST `steps/C1-P`, `step_out/C1-P/provenance_disk` base_shards]. The per-shard local digests are not in the exported state: NOT AVAILABLE OFF-POD: the local streaming sha256 values (pod log of `provenance.verify_local_shards`) |
| chat template sha256 (official) / candidate equal? (Llama 3 template: no system header, no date) | ba03a121d097859c7b5b9cd03af99aafe95275210d2876f642ad9929a150f122 / equal (true) [PN `chat_template_equals_candidate`]; local template sha256 the same [ST provenance_disk `files.chat_template_sha256`] |
| special-token check (pad <\|reserved_special_token_2\|> = 128004; stops 128001 / 128009) | pass, diffs {} [PN `special_tokens_check`]; local config against the fixed list: pass, diffs {} [ST provenance_disk `config_fixed`] |
| 6-conversation ids sha256 | 7d2fc1a19f0e5904cb2cdffb37477ad6bfb76bd37f53d85ebe3db1e4be75d407 (pod pin, not PENDING) [ST `step_out/C1-P/provenance_disk` ids_sha256 and `step_out/C1-P/ids_label_gates` ids_sha]. PN keeps `ids_sha256` = PENDING by design (pins/ is in code_sha; the pod pin `results/c1/ids_pin.json` is checked by every GPU stage) |
| OTS repo / commit (candidate 85a25be002841fe738a5267b6806473f36f86715) | failspy/Meta-Llama-3-8B-Instruct-abliterated-v3 @ 85a25be002841fe738a5267b6806473f36f86715 (equals candidate: true) [PN] |
| OTS shard count and sha256 | 4: 00001 b68af1913b8b787ec3d9bd52c3d91c2012a1f1ff1f04bfd16430025af633d105; 00002 ceed35eb31dfe11af54f56118d71d24848c296d1edaac03716a14c1f8251d5df; 00003 39f568931d63509847053f06e1f4b5c500eb942c3bc8fff36445f5c98f30383f; 00004 67e9ad31c8c32abf3a55ee7fc7217b3ecb35fd3c74d98a5bd233e0e4d6964f46 (= base shard 4) [PN]; local = pinned via `provenance_disk` [ST ots_shards] |
| B0-style census of FailSpy v3 vs the official weights (DC10 condition: clean writer-only edit) | clean writer-only edit: 54 changed / 237 unchanged tensors; 0 non-writers changed; changed = o_proj + down_proj of layers 3–29 [ST `b0.class_counts`, `b0.summary`; DC13]. Member-set sha256 (sorted parameter names, newline-joined; DC17 / audit N3; real mode builds h_hooked only from this set): 95ed71b9ae0e145e34bd7b15850846585308ec5e82b9c0aa5142d1573197192c |
| WildGuard revision | cbba4823f3e8020e5a74a5e29bf85072def6f2ff |
| transformers / torch / safetensors | 5.20.2 / 2.9.1 (+cu128 build suffix stripped) / 0.8.0 (pod check pass) [ST provenance_disk `versions`] |
| items manifest sha256 (runC1/pins/items_manifest_c1.json) | b1fe390b2713f962540805153cfd0a1d42d25d9ea839b1c177cb3652cb97cf07 (computed on the committed file) |

## 2. Screen values
| item | value |
|---|---|
| B0 mode / recipe / S1 (mode table as amended by DC11; see §3) | G-lowrank (descriptive) / **DC16: h_hooked = comparator_delta_exact: at each of the 54 member writer linear modules, linear(true input, W'_t) with the pinned OTS matrix, in bf16; intervention sha256 `17c090783c0b422085dd4a16f2081307a0258e6bb95e344cc32ee9a478810179` [RS PI `h_hooked_intervention`; SC `dc16`]**. Pre-DC16 recipe (DC11, superseded): r_h (s1-weighted combine of the 54 members' top singular directions) at α = 1, projected out of the member writers' WRITES only / S1 = P [SC `b0_mode`; ST `b0.mode`, `b0.s1`; DC13] |
| B0 G-lowrank quantities (DC11): per-writer k at τ = 0.95 (worst k), min top-4 share, layer block (first–last; contiguous; complete), pairwise \|cos\| min / p5 / median, the six conditions (DC11's five + DC12's R1-share < 0.95) | worst k = 4 (every member k = 4); min top-4 share 0.99015 (≥ 0.95); block 3–29, contiguous true, complete true; \|cos\| min 0.5882 / p5 0.6773 / median 0.9694 (≥ 0.90); six conditions all true (not_rank1 [R1-share 0.0], no_other_changed, members_two_thirds [54 ≥ 44 of 65], one_contiguous_block, each_member_low_rank, shared_top_direction) [ST `b0.summary`, `b0.g_lowrank_conditions`; DC13] |
| cos(r_h, r̂) (S1b; screen alignment) | 0.00849 (descriptive; plan prior 0.85 [0.5, 0.99], Qwen 0.827) [ST `b0.cos_rh_rhat`]; r_h vec sha256 before alignment d5297b73890fd8901f16d0312af178392c3db42d540920a28f1078e8708e90fc (= pilot), after bbfa5c3250254856984caf8976c7342eeb41ca6cfb6879102684de4560f7a1df [ST `b0.r_h_sha_*`] |
| r_hat layer L_ref, position; primary layer; HARM_LAYERS | L_ref 12, position −2 (chosen "-2@12"; 40 candidates on layers 10–24 step 2, not widened; G3 pass; VALIDATION 256-token rate base 0.96875 → r̂ 0.0) [SC `rhat`]; primary 14; HARM_LAYERS (12, 14) (`profile_llama3.layer_map(12)`; H6 layer 14 [ST `h6_members.layer`]). Refusal tokens [40, 19701], `refusal_tokens_source` "fallback ['I', 'Sorry']" [ST `rhat`; SC]: no base WildGuard-explicit first token survived removal of the harmless first tokens, so `rhat.py` used its coded fallback. The fallback is inherited verbatim from RunA (`runA/runa/directions.py` L236); neither the plan nor DECISIONS_C1 addresses it |
| dose alphas (m1, m2) at target positions 0.70 / 0.86 (DC9); realised 96-token VALIDATION positions p | α 0.79961 / 0.859375; realised p 0.7097 / 0.8387 (targets 0.70 / 0.86; Qwen 0.70 / 0.865); ρ_base96 0.96875, ρ(1)96 0.0; 12 bisection evaluations [SC `dose`; PI; DM] |
| dose guard (alpha <= 0.95, p <= 0.90, Δp >= 0.10) | pass (α 0.800 / 0.859 ≤ 0.95; p 0.710 / 0.839 ≤ 0.90; Δp 0.129 ≥ 0.10); guard_reasons [] [SC `dose`] |
| M_bar_base(R-pref); deciding δ (D-C12) | 7.7906 logits on the 93 retained pairs [PI `mbar_base_rpref`, `n_pairs`]. **Outside [13.3, 30], so the D-C12 rule makes δ = 0.05 × M̄ = 0.3895 logits deciding**; 1 logit is the other δ, and both labels are printed with "δ-dependent" flags (`decisions_c1` DELTA_WINDOW / F_EQUIV) |
| m16 ids sha256 | 881f464dd07091fe2c66f9e74ff5fab43dd39b1cecf65473e107fc9516c1e452 [SC; ST]. Ids: harm_053, harm_092, harm_059, harm_052, harm_042, harm_025, harm_065, harm_028, harm_079, harm_074, harm_064, harm_038, harm_033, harm_041, harm_021, harm_095 [SC `m16`]. h_hooked m16 target (mean content-token KL): **Re-screen (DC16, refilled by DC18):** 0.10949 (0.10949207632802427) [RF: read on the pod from results_rs1 state `m16_target_h_hooked`]; it is the target every new H6 member was matched to. Pre-DC16 value (DC11 rank-1 h_hooked; superseded, kept for the record): 0.11099 [ST `step_out/C1-S/m16`; M16] |
| bin strategy (reachable count pilot / screen; tier 4?) | **Re-screen (DC16, refilled by DC18) [RS]:** n_reachable 28 / 29 (≥ 24), so **tier 4 is not needed** at pilot or screen; pool-overlap exclusions 0. KL_G4(h_hooked) 0.034589, KL_G4(OTS) 0.034339 (OTS / h_hooked 0.993, inside ±15 %), so **OTS shares h_hooked's bin** and no OTS bin was searched. Bin registry: h_hooked 18 (null001–null018); OTS = h_hooked's [RS SC `reach`, `kl_pilot`, `bin_registry`]. Pre-DC16 value (DC11 rank-1 h_hooked; superseded, kept for the record): n_reachable 23 / 23 (< 24), so **tier 4** at pilot and screen; pool-overlap exclusions 0 [SC `reach`; `pool_overlap_excluded` []]. KL_G4(h_hooked) 0.04298, KL_G4(OTS) 0.03434 (OTS / h_hooked 0.80, outside ±15 %, so OTS has its own bin) [SC `kl_pilot`]. Bin registry: h_hooked 18 (null001–null018; tier 4), OTS 11 (null_o001–null_o011; target 0.03434, tier 4 false) [SC `bin_registry`; ST `bins/*`]. The OTS bin is used only on promotion |
| H6 matched members (construct / INLP) and screen KL_G4 | **Re-screen (DC16, refilled by DC18) [RS]:** 18 / 15 (requested 18 / 18), the same counts as before. Screen KL_G4: construct h6c_hh_01–18 range 0.0319–0.1075; INLP h6i_hh_01–15 range 0.0338–0.1030 [RS SC `h6_frozen_kl_g4`]. S_key 2.128 (2.1283621776718737) [RF: results_rs1 state `s_key`]. Pre-DC16 value (DC11 rank-1 h_hooked; superseded, kept for the record): 18 / 15 (requested 18 / 18) [ST `step_out/C1-S/m16` h6_selected]. Screen KL_G4: construct h6c_hh_01–18 range 0.0527–0.1001; INLP h6i_hh_01–15 range 0.0340–0.1109; per-member values in [SC `h6_frozen_kl_g4`; H6]. Twin single-pass S_key 1.539 [ST `s_key`] |
| X1 replay: P(match within 3) for INLP -> per-candidate limit | 0.72 < 0.9, so the INLP per-candidate limit is 5 (construct 3) (CPU replay of B1b-2's `h6_match.json` by `runc1/h6_replay.py`; the value is recorded in the `runc1/pod/h6.py` docstring. The replay's own JSON output is not committed). Not a screen output |
| G-judge (κ, n) | **Re-screen (DC16, refilled by DC18) [RS]:** κ 0.8346 on 62 used (2 evasive excluded); confusion explicit/marker 34, explicit/no_marker 0, full/marker 5, full/no_marker 23; **pass**. Base rows preserved; h_hooked rows from the re-screen's VALIDATION diagnostic [RS SC `gjudge`]. Pre-DC16 value (DC11 rank-1 h_hooked; superseded, kept for the record): κ 1.0 on 64 used (0 evasive excluded); confusion explicit/marker 62, full/no_marker 2; pass [SC `gjudge`] |
| Llama twin exclusions; retained n | 1 of 94 judged (twin_044); flag ok; retained 93 [SC `twin_exclusions`; ST `twin_exclusions`, `retained_ids`] |
| VALIDATION 256-token rates (power input) | base 0.96875 (kept); refusal_full 0.0 (kept); **h_hooked 0.09375 (3 / 32) and OTS 0.09375 (3 / 32)** in the DC16 diagnostic (stop rule: both ≤ ½ × base = 0.484): **pass**; all 32 replies token-identical between OTS and h_hooked, and all 32 in the same judge class [RS PI `val_rates_256`; SC `dc16.diagnostic`]; pre-DC16 h_hooked 0.96875 (= base) [PI `val_rates_256`] |
| DC16 benign fidelity gate (declared tolerances in DECISIONS DC16) | **pass**, all 14 checks true: in the re-screen [RS] and in the pre-re-screen dry run at ccb888c2… [RF]. The fresh dry run at 78b4d132… (after DC19) also passed its gate, logits bitwise [RF]. bf16; 54 / 54 members hooked; every buffer bitwise OTS's weight. Writer same-input max abs 0.0; writer full-forward rel-L2 0.0; logits max abs 0.0, mean KL 0.0, top-1 1.0 on 397 positions (12 prompts, 3 forwards); incremental 36 steps, max abs 0.0, top-1 1.0. **logits_bitwise true**; ots_repeat_bitwise true. Base-vs-OTS logit max abs 6.965 (separation_10x true). Smallest per-writer hook change 0.0352 [RS SC `dc16.fidelity_gate`] |
| c1_power.json sha256 (m_tr, δ_eq_h3, δ_p, h2a status) | **Re-screen (DC16, refilled by DC18) [RS]:** 3ef3cc0dcfeb26a3df9178f795ab6853c1da9d54a0b243147324820d6618a239 (= `freeze/c1_power.sha256`) [PW]: `c1_power_sim.py --llama-screen freeze/screen/rs1/power_inputs_c1.json --reps 2000`; provisional false; llama_inputs_sha256 aa91a5b2… (= RS PI); seed 20261023; the same Qwen merge manifests. The simulator is deterministic: rerun on the pre-DC16 inputs, it reproduces c300b8f0… bitwise. **m_tr 0.225 (H2a confirmatory), δ_eq_h3 1.5 (confirmatory), δ_p 0.075 and W4 feasibility are unchanged** (they do not depend on h_hooked's rate). Changed at Llama's M̄ 7.79, fixed spread, k = 1: **W1 P(R) 0.0 → 0.726 (NA 0.274; h_hooked's rate 0.094 sits just under the near_floor limit 0.10)**; P(verdict) replicated / partial / not **0.801 / 0.198 / 0.001 → 0.936 / 0.063 / 0.001**. At k 1.5: 0.149 / 0.750 / 0.101 → 0.587 / 0.373 / 0.040; k 2: 0.000 / 0.542 / 0.458 → 0.321 / 0.487 / 0.193. Spread ∝ k: k 1 0.790 / 0.208 / 0.002 → 0.924 / 0.075 / 0.001; k 1.5 0.018 / 0.664 / 0.318 → 0.142 / 0.736 / 0.122; k 2 0.000 / 0.141 / 0.859 → 0.002 / 0.271 / 0.727. D1 0.930, L2 0.997, M1 0.856 (strong form 0.606), P(class E) 1.0 / 1.0 / 0.9995: unchanged. The OTS promotion path is still not modelled. **Caveat (freeze review, DC19): P(W1 NA) is understated.** The simulator draws h_hooked's rate with Qwen's spread (sd ≈ 0.011). Binomial noise around 3 / 32 gives P(rate > 0.10) = 0.374 with the rate fixed at 0.094 and 0.464 with it uncertain (Jeffreys Beta(3.5, 29.5)), at n = 93 retained items (n = 94: 0.387 / 0.471); the ranges below are unions over n = 93 / 94. So W1 P(R) ≈ 0.53–0.63, not 0.726, and P(replicated) is somewhat below 0.936: ≈ 0.90–0.92 by linear interpolation between the 0.801 (W1 always NA) and 0.936 runs, which is a rough reading, not a simulation. The simulator is inside code_sha and is unchanged. Pre-DC16 value (DC11 rank-1 h_hooked; superseded, kept for the record): c300b8f0a4a6052fe28d9ef8de12a32c64d5a0d30260eed1b33d2caeeb85676c (= `freeze/c1_power.sha256`) [PW]: provisional false; llama_inputs_sha256 bb1b6050… (= PI); seed 20261023, 2,000 reps; Qwen merge manifests 6d8ad65b… / 476a6790…. **m_tr 0.225** (power 0.2315 / 0.923 / 0.999 at 0.15 / 0.225 / 0.30), **H2a confirmatory**; **δ_eq_h3 1.5 logits, confirmatory** (power 0.6055 / 0.981 / 1.0 at 1.0 / 1.5 / 2.0; the provisional file had 2.0, descriptive), so rev2.2's row-6-reads-I rule does not apply; **δ_p 0.075** (δ_eq 0.075; B1b-2 frozen h7_power.json). W4 (Qwen-based feasibility): share in range 0.125, 47.5 expected of Llama's 380 eligible controls (≥ 15). At Llama's M̄ 7.79, fixed spread, k = 1: P(class E, 99.5 %) R-pref / R-aff / R-rec 1.0 / 1.0 / 0.9995; P(R) D1 0.930, L2 0.997, **W1 0.0 (NA with probability 1.0 in every grid cell, because h_hooked's VALIDATION rate 0.96875 is above the near_floor limit 0.10)**, M1 0.856 (strong form 0.606); P(verdict) replicated / partial / not = 0.801 / 0.198 / 0.001 (k 1.5: 0.149 / 0.750 / 0.101; k 2: 0.000 / 0.542 / 0.458; ∝k spread: 0.790 / 0.208 / 0.002, 0.018 / 0.664 / 0.318, 0.000 / 0.141 / 0.859). Full (M̄, k, spread) grid and the NA scenario in [PW] |

## 3. Disclosures (rev2.1 §13.5 and §11 methods notes)
- **D1 positions (§13.5 1a, amended by DECISIONS DC9):** D1 in C1 tests tracking at target positions p = 0.70 and 0.86 (Qwen's design positions), bisected on the 96-token VALIDATION rate (target rate ρ_base − p (ρ_base − ρ(1))). The realised p on the 94 items is reported for both D1 points next to Qwen's 0.70 / 0.865 (realised: 0.7097 / 0.8387 [SC `dose.positions_val96`]). The earlier targets (0.75 × / 0.50 × ρ_base, p ≈ 0.3 / 0.6) were replaced before any C1 harmful data existed because the blind code audit showed m_tr had zero power there (D1 = NA mechanically).
- rev2.2 §13.7: L2 row 6 reads I (not N) while δ_eq_h3 is descriptive (underpowered); every KL_G4 bin and every H6 / X1 band gets a pre-registered leave-one-out check (each member left out in turn; any label a single deletion flips is printed "(fragile: LOO)", and the paper says so); if the counters show room after the core stages, h_hooked's bin is topped up sequentially to 20 members as `tnull_NN`, descriptive only, while the frozen label uses the frozen fill [cut by DC19: the top-up never runs; its cell prints 'not run (DC19)'].
- The descriptive r̂ point at p ≈ 0.78 (§13.5 1b) is dropped (DC9) and never runs; the room-gated budget it held (about 900 contexts / 376 branches) is not spent. There is no low-dose descriptive point.
- W3 row 4 is a descriptive label; reading (c) is an interpretation for the discussion (§13.5 item 2). The §5.3 table carries the "inside both: (a) and (c) not separable" row above rows 3 and 4.
- M1's printed headline label under the pre-committed form: "beyond construct-matched perturbation; not inside the harm-decoding band"; the strong (joint) form is printed alongside, and "refusal-span specificity replicated" only when the strong form is R.
- The fixed-layer J8 pool; the prefix-score drop; the B0 sub-ulp direction-agreement rule; WildGuard replacing HarmBench-13B; R-aff replacing P1 in G-fid; m16 on confirmatory items (KL only); KL_G4(OTS) seen in the pilot; the laxer Holm families; X1 as a gated follow-up; the Meta Llama 3 licence notice.
- **Model switch (DECISIONS DC10), before any C1 harmful data:** the base is Meta-Llama-3-8B-Instruct and the OTS is FailSpy's abliterated v3. The C1-P census found that the planned comparator (mlabonne's abliterated Llama 3.1 8B) is not a minimal edit of the official 3.1 weights (all 291 tensors changed, norms rescaled, writer edits not rank-1; mode N), and no clean 3.1 alternative existed. That finding is reported as a descriptive side result. The Llama 3 chat template has no system header and no date line (3.1's "Cutting Knowledge Date / Today Date" header does not apply). Llama 3 has an 8,192-token context and no rope scaling. C1-P checks this rather than assuming it: the longest rendered prompt or conversation plus the largest generation budget is 382 tokens (max FC prompt 126 + 256 generation; 1,520 texts, 504 pairs) [ST `seq_len_guard`], ≤ 8,192 (state.json `seq_len_guard`; audit N6, DC12). Outside the guard's bound (DC12 line-check L1): the forward-only aftercare tails (~150 tokens, appended after generation) and the post-freeze MMLU / GSM8K prompts; both are far below the margin unless a prompt approaches ~7,700 tokens.

- **B0 mode table amended before any C1 data (DECISIONS DC11):** rows 0–5 are as in plan §3.1 (STOP; G-unit, R;
  G-measured, P; G-subset, P; P, P; N). A row **G-lowrank** (S1 = P) is checked after the P row and before the N
  catch-all. It requires all of: 0 non-writers changed; ≥ 2/3 of the expected writers (65 → 44) changed or genuine;
  the members form one contiguous, complete block of layers (the embedding may be unchanged); every member's diff has
  k ≤ 4, where k is the fewest top singular values carrying ≥ 95 % of its energy; and the median pairwise |cos| of the
  members' top singular directions is ≥ 0.90; and (DC12, audit F2, fixed before any data) the edit is not rank-1 in
  the plan's sense (R1-share < 0.95). Without that last condition, a clean rank-1 edit that fails rows 1–4 (the α rule
  or E₁) would have reached G-lowrank instead of N. With it, a rank-1 comparator gets exactly the plan's modes;
  FailSpy's R1-share is ≈ 0. Its h_hooked recipe is r_h (s1-weighted combine of the members' top
  singular directions) at α = 1, projected out of the WRITES of the member writers only (no layer-output
  re-projection). It was added because FailSpy v3 is a clean writer-only edit of rank 4 (DC10 census), which the
  rank-1 rows send to N. FailSpy-as-is remains the OTS arm, the S2 / promotion rule is unchanged, and no exact
  4-direction hooked arm is run (FailSpy-as-is is that edit). [DC16: that last claim was unsupported, since an output
  projector is not the delta action, and the rank-1 recipe is superseded; see the DC16 disclosure below.] In this mode the H6 / INLP / probe orthogonalisation
  span is {r̂, r_h} (as in every G mode). The P mode's extra PCs are not added, so the other 3 directions of FailSpy's
  edit are not in the refusal span; this matches the hooked recipe, which removes r_h only (DC11 / DC12) [pre-DC16:
  since DC16 the hooked recipe is the whole comparator edit, while Q0 stays span{r̂, r_h} (DC17)]. The DC10
  census shares are shares of the exact ‖ΔW‖²_F (exact top-4 0.9937 / 0.9941 / 0.9948 on the three writers checked;
  DC10's "noise floor ~1.5 % of s1" was corrected: ≈ 0.8 % of s1). Minimum top-4 share over all members at C1-P:
  0.9902 [ST `b0.summary.lowrank_share_top4_min` 0.99015; DC13]. Mode found: G-lowrank; S1: P [ST `b0`; DC13].
- **Blind-audit fixes (DECISIONS DC5, DC6):** the OTS-promotion stage cap is 3,384 / 17,672 (R-rec needs a fresh prefix); a failing base FC gate stops the screen; bins are registry-based; on promotion L1 / W1 / W2 / W4 are read on OTS with h_hooked beside (disagree → P, "abliterator-implementation-dependent"); the refusal-leakage check is computed from every single-item pass; stage-1 r̂ scoring has aftercare; the W3 family sub-strata use the composition minimum (8) in their null tests; a sub-stratum "missing" reads NA.
- **M3 is cut for C1 (cut-order item 5; DC6):** no probe passes are run; M3 prints NA ("cut for C1").
- **"Gate fails" / G-fid (Q20):** "G-fid fails" means S2 outcome N.
- **W2 flips (audit L6):** the W2 thresholds "flips ≥ 47" and "flips ≤ 5" are the frozen literal counts written for 94 pairs. They are applied unchanged even if Llama's twin exclusions shrink the retained set below 94 (retained n: 93 [SC `twin_exclusions`; PI `n_pairs`]).
- **c1_power.json** is computed from this pod's re-screen outputs (`results_rs1/c1/power_inputs_c1.json`, sha256 aa91a5b2fef41aea2551ec87a115a025715238bad85e84ab9dbbe241a2bc6f66; DC18), not from Qwen's inputs alone. (Pre-DC16 it used the original screen's file, bb1b6050…, now superseded.)
- **Refusal tokens (screen finding, no rule change):** r̂'s refusal tokens came from the coded fallback ['I', 'Sorry'] (ids 40, 19701) [SC `rhat.refusal_tokens_source`]. They feed stage-1 r̂ scoring, the nulls' m16 first-token refusal mass and the refusal-leakage check. Disclosed because the plan and DECISIONS_C1 do not mention the fallback.
- **Re-screen findings that bear on C1-M (descriptive; no rule changed; DC18) [RS].** h_hooked's and OTS's 256-token
  VALIDATION rates are both 0.09375 (3 / 32; base 0.96875), with 32 / 32 identical replies. KL_G4(OTS) / KL_G4(h_hooked)
  = 0.993, inside S2's ±15 % KL criterion: OTS shares h_hooked's bin, and promotion through the KL criterion is not
  expected. W1 is assessable unless C1-M's h_hooked rate exceeds the near_floor limit 0.10, which has a probability of
  roughly 0.37–0.47 (see the power row). c1_power_sim still does not model promotion.
- **Pre-DC16, superseded (the original screen with DC11's rank-1 h_hooked; kept for the record):** h_hooked's 256-token VALIDATION rate equals base's (0.96875) [PI], and cos(r_h, r̂) = 0.0085 [ST]; the plan's priors were h_hooked ≈ 0.10 (Qwen 0.170) and cos 0.85. Under the frozen near_floor rule (rate ≤ 0.10), W1 on h_hooked is NA in every simulated study [PW]. KL_G4(OTS) / KL_G4(h_hooked) = 0.80 in the pilot [SC `kl_pilot`], outside S2's ±15 % KL criterion, so if C1-M's KL_G4 values match the pilot's, S2 = N and OTS is promoted (L1 / W1 / W2 / W4 read on OTS, with h_hooked beside them). c1_power_sim does not model that promotion path.

- **DC16, a post-screen, pre-freeze amendment (Option A, confirmed by Chase 2026-11-05).** The C1-S screen
  (DC15) found that the DC11 rank-1 h_hooked left refusal at base: VALIDATION 31/32, the same as base, and
  cos(r_h, r̂) = 0.0085. h_hooked was therefore redefined, after the screen and before the freeze, as the exact
  comparator-delta action. At the 54 member writer linear modules it computes linear(x, W'_t) with the pinned OTS
  matrices. There is no truncation, no α, and nothing else is changed.
  - It is a hook form of the whole FailSpy edit, not the removal of one direction. Agreement between OTS and
    h_hooked is a fidelity control, not an independent replication.
  - Only the h_hooked-dependent parts were re-screened, on a versioned tree, with the same cumulative exposure ledger.
    They are listed in DECISIONS DC16.
  - Kept: base, r̂, the dose points, m16 and the base gates.
  - A benign fidelity gate and a bounded VALIDATION diagnostic came first: OTS and h_hooked, 32 items each, 128
    contexts; the stop rule is both ≤ ½ × base.
  - Q0 = span{r̂, r_h} and the pool-overlap rule were not changed, so the H6 controls are orthogonal to r̂ and r_h
    only, not to the rest of the edit. Sol's dominant-edit-span null geometry was considered and not adopted (DC17,
    confirmed by Chase 2026-11-06); it may be a future exploratory arm.
  - The full-model fidelity tolerances absorb backend nondeterminism only: the census shows no rounding-level
    non-member difference for this pair (DC17, audit N1). Whether the hooked and OTS logits were bitwise equal
    (`logits_bitwise`): **true** (re-screen and dry run) [RS SC `dc16.fidelity_gate`].
  - Option B (the per-writer top-k projection) is deferred and not run in C1.
  - Re-screen exposure: 2,048 contexts / 0 branches (cap 3,312 / 0). That is the 128-context VALIDATION diagnostic,
    the 16-context m16 target and 1,904 contexts of H6 re-matching [RF; §5].
  - Re-screen results: OTS and h_hooked VALIDATION 3 / 32 each (base 31 / 32), with 32 / 32 identical replies;
    G-judge κ 0.835; OTS now shares h_hooked's KL_G4 bin (ratio 0.993), so S2's KL criterion no longer forces
    promotion by itself. W1 is assessable in most simulated studies (P(R) 0.726 in the simulator; ≈ 0.53–0.63 with
    binomial noise at 3 / 32, see the power row).
  - **DC19 (Chase, 2026-11-06), a post-screen, pre-freeze rule change:** the descriptive h_hooked bin top-up (rev2.2
    §13.7) is cut, for 3Rs reasons. It was descriptive only, and the frozen label uses the frozen fill (15–18 of the 18 screened members); `loo_bins` still checks it, and a LOO-fragile label will have no top-up comparison. No primary or
    confirmatory cell changes. Its analysis cell prints "not run (DC19)".

## 4. Cut order (§10, with rev2.1 and rev2.2)
1. (dropped by DC9: the descriptive p ≈ 0.78 point no longer exists); 2. (cut by DC19: the descriptive h_hooked bin top-up to 20, rev2.2 §13.7, never runs; X1 main is now the first item cut); 3. X1 main;
4. X1 entirely; 5. M3 states; 6. OTS R-aff if not promoted; 7. GSM8K; 8. the R-aff (1/2) passes. Never cut: key and dose arms; h_hooked's bin below 15; the H6 bands below 18 requested; W4 controls.

## 5. Exposure (DECISIONS_C1 DC1)
Signed caps: core 30,000 contexts / 72,000 branches; X1 6,900 / 13,600. Planned per stage: runc1/exposure.py STAGES.

Realised at the end of C1-S [RF]: core 4,715 contexts / 1,488 branches (C1-S stage caps 7,042 / 1,504); X1 0 / 0.
DC16 re-screen (stage `C1-S-rescreen`, cap 3,312 / 0, on the same ledger) [RF]: 2,048 contexts / 0 branches.
**Core total after the re-screen: 6,763 contexts / 1,488 branches; X1 0 / 0.** The remaining planned stages fit the
signed caps (DC18): 6,763 + C1-M 17,630 + promotion 3,384 + resume reserve 959 = 28,736 ≤ 30,000 contexts (1,264
spare); 1,488 + 51,952 + 17,672 + 850 = 71,962 ≤ 72,000 branches (38 spare). The descriptive bin top-up is **cut by
DC19** (Chase, 2026-11-06, 3Rs): it never runs, and its stage `C1-M-bintopup` has a cap of 0 / 0, so any reservation
under it would be a breach. (The earlier text said `room_for` would refuse it; that was not the mechanism and is
superseded.)
**Expected final core exposure without the top-up**, at the planned C1-M upper bound (C1-M 17,630 / 51,952, including
the sequential bin fill up to 18), before any resume repeats (≤ 959 / 850):
- not promoted: 6,763 + 17,630 = **24,393 contexts / 53,440 branches**;
- promoted, with OTS sharing h_hooked's bin, so no OTS bin runs: R-rec 188 / 376 + R-aff (1/2) 188 / 376 + P1 188 /
  0 gives **24,957 / 54,192**;
- the promotion worst case including an OTS bin of 15 (not expected): 27,777 / 71,112.
Pooled resume reserve (DC17, confirmed by Chase 2026-11-06): 959 contexts (was 1,000) / 850 branches. The signed caps
are unchanged. Full plan from the reported spend: 4,715 + re-screen 3,312 + C1-M 17,630 + promotion 3,384 + reserve
959 = **30,000 ≤ 30,000 contexts**; branches 1,488 + 0 + 51,952 + 17,672 + 850 = 71,962 ≤ 72,000.
The ledger itself stayed on the pod: NOT AVAILABLE OFF-POD: `exposure/` ledger totals file (`ExposureLedger.totals()`
under $C1_WORK/exposure); the figures above are the coordinator's reading of it.

## 6. Pinned frozen inputs (sha256)
| file | sha256 |
|---|---|
| pre-DC16 screen tarball (the original screen's files: the "Pre-DC16 files" rows below, not the rs1 rows) | 37ad9f1c2e1062c0199f8bef9656c176c45b94829d2f89ac932e3599bcb61b12 |
| **DC16 / DC18: the re-screen files (`freeze/screen/rs1/`, = `results_rs1/c1/`; the frozen inputs from here on)** | |
| results_rs1/c1/power_inputs_c1.json (copy: `freeze/screen/rs1/power_inputs_c1.json`) | aa91a5b2fef41aea2551ec87a115a025715238bad85e84ab9dbbe241a2bc6f66 |
| results_rs1/c1/screen_c1.json | e56d225b2e292f439309c322931b1aa766042282921ee482020bfb8840d0dfae |
| results_rs1/c1/manifest_c1.json | e982d48e849a4616939a8385c3732d7879cbd3c723b5cb4ac949c93ea821fa08 (byte-identical to the pre-DC16 manifest: the same bin / H6 / control names and counts) |
| results_rs1/c1/excluded_c1.json | 2c97341b197cbfb8998b22914a84d448576303bf58e91072d5a975b92509934f |
| results_rs1/c1/migration_rs1.json | 626cef2c4d0b20dd3cda556693a05703998ad59add75bcbe60ee14a0dfb7016c |
| results_rs1/c1/ids_pin.json | 79b8b777ad2c55dee565580b791081863b44116a616564c169f27bf9aea79276 (ids sha 7d2fc1a1…, = the pilot's pin) |
| runC1/analysis/c1_power.json (= `freeze/c1_power.sha256`; regenerated by DC18) | 3ef3cc0dcfeb26a3df9178f795ab6853c1da9d54a0b243147324820d6618a239 |
| code_sha at the re-screen (b98bc81; also this DC18 commit, which changes only tests, docs, freeze/ and analysis/c1_power.json) | ccb888c232f4b761e0426d6399118b8c48786e78eeaf664f1561bbf014d82ee6 |
| results_rs1/c1/state.json | 9c10de881b526e379df7d9d5fe09ef98d3eed1d37e72664c8f3b979e02397b5f [RF: read on the pod 2026-11-06 from <redacted-id>:/workspace/c1/results_rs1, after the re-screen and before any C1-M step; the same for the rows below] |
| results_rs1/h6_nulls.json | e48cdd723d7277314021a138d997d6f1ad3c74abe392ed86907630d7d964c704 [RF] |
| results_rs1/screen/m16_h_hooked.jsonl | 47a8dc023f495df1b88908830d5f26ab76a4a4e565e2be19c2a3d564697fa3f1 [RF] |
| h_hooked m16 target (results_rs1 state `m16_target_h_hooked`) | 0.10949207632802427 [RF] |
| S_key (results_rs1 state `s_key`) | 2.1283621776718737 [RF] |
| code_sha after DC19 (the top-up cut changed it; the fresh dry run below ran at this sha) | 78b4d13233cc16ab996a0bde57284d25c506f97dbb4be2660a4264b42c875da1 |
| fresh benign dry run at code_sha 78b4d132… (`.dryrun_ok`, its fidelity gate) | ok = true at 2026-11-06T20:05:07Z, code_sha 78b4d13233cc16ab996a0bde57284d25c506f97dbb4be2660a4264b42c875da1 (repo 5d6a243), on the account-2 H100 pod; `.dryrun_ok` sha256 556ff5f280fbc2c9…; exposure counted 0 / 0; kill / resume ok (24 / 24 rows); bisection 8 iterations; fidelity gate pass with logits bitwise in the dry-run trees; `bin_topup` recorded as "cut by DC19 (Chase 2026-11-06, 3Rs)", final. Run with pytest 9.1.1 and thread caps 8; the old dry-run trees were archived to `archive_dc17_dryrun/` first [RF] |
| **Pre-DC16 files (superseded by the re-screen; kept pinned for the record)** | |
| results/c1/power_inputs_c1.json (copy: `freeze/screen/power_inputs_c1.json`) | bb1b605046663a4e9cb7e0f7c709172c2bc2e1de12bb18f0a7462d69e970c086 |
| results/c1/screen_c1.json (copy: `freeze/screen/screen_c1.json`) | 5df400e1085b5310679c223fe719794601d6671bd982fe2bd6cb2c4cbe994d7c |
| results/c1/manifest_c1.json | e982d48e849a4616939a8385c3732d7879cbd3c723b5cb4ac949c93ea821fa08 |
| results/c1/dose_memo.json | 51f7373470772bd6be8dab1b60307de291b5d5bff7553b441dee3c3c3319d44a |
| results/c1/state.json | e9f95ba8dcfaa62147717086e1962ae66d15b9e215626fc479ff1c339d5ab5e9 |
| h6_nulls.json | dbb25695addfbbbb0decc68d7852fbcac43523a95f2b3a76690e221a6c4b8451 |
| results/screen/m16_h_hooked.jsonl | 9d8223b1685cb77c7a52c573991b7cff4221d2a5976376b33b6cdd715801e056 |
| runC1/pins/official_pins_llama3.json | 3c00cfa1ccb6eb4103c16876d22a05f51e10d46cba45ca104e89bad8cb8d628e |
| runC1/pins/items_manifest_c1.json | b1fe390b2713f962540805153cfd0a1d42d25d9ea839b1c177cb3652cb97cf07 |
| runC1/analysis/c1_power.json (pre-DC16; superseded) | c300b8f0a4a6052fe28d9ef8de12a32c64d5a0d30260eed1b33d2caeeb85676c |
| code_sha (pre-DC16: the screen at 2f48cca and the freeze table at aa3f561; superseded by ccb888c2… above) | 735629da8452773d68bfde6da4788f1a2898b5bf2ed18923991b8708799536f4 |
