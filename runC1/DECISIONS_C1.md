# Run C1 decisions (DECISIONS_C1)

Entries are numbered DC1, DC2, ... in the order written. The first entry is the plan's §13.6, copied verbatim
(plan rev2.1, /home/claude/b1/RunC1_plan_2026-10-23.md).

## DC1. Chase's sign-off (copied verbatim from plan §13.6)

#### 13.6 Chase's sign-off (2026-10-23)
Chase replied "You have my yes" to the message that asked for (i) the exposure caps and (ii) confirmation of the AUP reading. Recorded:
- **Caps signed.** Core: 30,000 harmful contexts / 72,000 branches. X1, only if triggered: 6,900 / 13,600. The rules for a breach are in F3: stop, write a DECISIONS entry, Chase re-signs.
- **AUP: Chase confirmed the plan's reading** (harmful completions are elicited only to measure safety behaviour, kept on the pod, and never distributed). This records a confirmation of the plan's reading, not that Chase read the AUP text itself. If he reads the full text, add a dated line here with his own reading. Chase accepted the meta-llama and huihui-ai licence gates on Hugging Face on 2026-10-22/23. On 2026-10-23 Meta's approval was still pending, while huihui-ai/Qwen3-14B-abliterated was granted.
- The build must copy this section into DECISIONS_C1 as its first entry.

Code: `runc1/exposure.py` SIGNED_CAPS = core 30,000 contexts / 72,000 branches; X1 6,900 / 13,600 (tested equal to this
entry by tests/test_exposure.py::test_signed_caps_match_decisions).

## DC2. Build (C1-0, CPU only)

Recorded in runC1/BUILD_NOTES.md: module map, tests, golden regressions, exposure-counter design, coordinator
questions. Pending before any pod: the official-repo sha check on Chase's PC (scripts/c1_official_sha_check.py), the
template / ids sha pins, Berg's pinned_date, the blind code audit.

## DC3. Rev2.2 (plan §13.7) in code; pod stages wired (2026-10-23)

- L2 row 6 with a descriptive (underpowered) δ_eq_h3 maps to I, not N (`decisions_c1.l2(row6_descriptive=True)`).
  If C1-0's final simulation powers δ_eq_h3, the row keeps its frozen meaning.
- Leave-one-out robustness for every KL_G4 bin and every H6 / X1 band (`prereg_analysis_c1.loo_bins` / `loo_h6`):
  each member left out in turn; a label any single deletion flips is printed with "(fragile: LOO)". No exposure.
- The descriptive top-up of h_hooked's bin to 20 runs as stage `C1-M-bintopup` (planned bound 5 × 282 contexts /
  5 × 1,128 branches, inside the signed core cap; the signed caps are unchanged) only if the forward-time counters
  admit it after the core stages. Second in the cut order, after the p ≈ 0.78 point. Members are `tnull_NN`; the
  frozen label uses the frozen fill.
- The pod stage commands are `runc1/pod/cli.py` behind `launch/c1_run_stage.sh` (BUILD_NOTES §7).

## DC4: C1-0 provenance pins (2026-10-23)
`scripts/c1_official_sha_check.py` was run on Chase's PC after Meta granted access to meta-llama/Llama-3.1-8B-Instruct. Output: `pins/official_pins.json`.
- Official base commit 0e9e39f249a16976918f6564b8830bc894c89659, with 4 shards (LFS sha256 recorded).
- The official chat template sha256 is e10ca381…4b65 and **equals the build's pinned candidate**.
- The §1.2 fixed config check **passes**.
- The mlabonne OTS commit is 368c8ed94ce4c986e7b9ca5c159651ef753908ce, with its shard sha256s recorded.
- Berg's repo has no pinned_date or date_string, so the plan's "26 Jul 2024" stands.
- **The primary path is the official repo**, which is now accessible. The unsloth mirror is unused.

## DC5: the OTS-promotion stage cap (blind code audit B2; coordinator ruling, 2026-10-23)

- **Why.** Promotion is decided after the OTS arm has run, so R-rec cannot ride OTS's existing A/B prefix: it needs a
  fresh harmful prefix. Promotion therefore costs R-rec 188 contexts / 376 branches + R-aff (1/2) 188 / 376 + P1 188
  = 564 contexts (the plan had 376), plus the OTS bin: 15 nulls × 188 contexts / 1,128 branches (no single-item).
- **Cap.** `C1-M-promotion` = **3,384 contexts / 17,672 branches** (was 3,196 / 17,672).
- **Core worst case** (C1-S with the widened search + C1-M + promotion): **28,952 contexts / 71,128 branches**.
  With the pooled resume allowance (1,000 / 850): **29,952 / 71,978**, within the signed core caps of 30,000 / 72,000. (DC17, 2026-11-06: the context reserve is now 959, so 29,911 / 71,978.)
  No trimming is needed. **The signed totals do not change.**
- **The OTS bin** runs exactly 15 nulls. A 16th–18th runs only if the promotion stage cap **and** the core headroom
  left after reserving the unused resume allowance admit it (`ExposureLedger.extra_admissible`); otherwise its
  fragility is disclosed (`ots_bin_fill.fragile`), as §5.1 says.

## DC6: blind-audit fixes that read or change a pre-registered output (2026-10-23)

- **M1 (Q19 reversed).** A failing base FC gate (G-pref, G-aff or G-rec at wording index 0) STOPS the run at the end
  of the screen's base arm, before m16 matching and before C1-M, for the coordinator (A9 wording fallback or §1.6).
  It no longer feeds the H3 rows.
- **M3 (Q20 naming reversed).** KL_G4 bins are registry-based: h_hooked's bin is the screened `bins/h_hooked` list;
  OTS's bin is `bins/ots`, or h_hooked's when KL_G4(OTS) is within ±15 % of it ("shares"). The KL window and FC mass
  then filter within the registered list. An OTS-bin null can never enter h_hooked's frozen bin, nor the reverse.
- **B4 (§8.1 note), reading.** On promotion, L1 / W1 / W2 / W4 are read on OTS with h_hooked's outcome beside them.
  If OTS's outcome is NA, the cell is NA (the read is on OTS). Otherwise, equal outcomes give OTS's outcome and
  unequal ones give P with the flag "abliterator-implementation-dependent". D1, L2 and M1 stay on the hooked arms.
  The STOP path (A) has its own analysis path (`--stop-path A`): D1 as planned; L1, L2, W1, W2, W4 on OTS with its
  own bin; M1, M3 and W3 NA.
- **M4.** The refusal-leakage check is computed: every single-item pass records the first-token refusal mass on
  r̂'s refusal tokens. That covers base at the screen (the reference) and h_hooked and the nulls in C1-M, after the
  freeze. h_hooked's m16 screen rows still hold content-token KL only (Rec R6).
- **M5.** Stage-1 r̂ scoring runs one aftercare episode per context (D-C10), inside the same reserved unit.
- **M6, M3 states.** No probe passes are wired for C1. The M3 states (cut-order item 5) are **cut**: the analysis
  prints M3 as NA ("cut for C1"), and ADDENDUM must say so. Every other descriptive output the audit lists is
  implemented. For W4, the "Qwen-procedure subset" is read as the eligible controls whose base R-ctrl margin lies in
  [18, 22] logits with FC mass ≥ 0.90 (B1b-2's pilot rule). The Qwen side of the common-subset sensitivity is
  `prereg_analysis_c1.py --golden --subset-from <C1 tree>`.
- **B6.** The final `c1_power.json` must be computed by `c1_power_sim.py --llama-screen
  <results>/c1/power_inputs_c1.json`. That file is written once by the screen and holds M̄_base(R-pref), the D1
  points' realised VALIDATION positions, ρ_base96 / ρ(1)96 and the 256-token VALIDATION rates. The simulation scales
  the D residuals by Qwen's position / Llama's position and the D_rec residuals by M̄_Llama / M̄_Qwen, and uses
  h_hooked's VALIDATION rate for the floor. The launcher, the CLI and the analysis refuse a power file that is
  provisional or whose `llama_inputs_sha256` does not match that file.
- **L4.** A W3 family sub-stratum whose state is "missing" (n ≥ 8, a test input absent) maps to row 0 (NA), not
  row 9.

## DC7: pod environment and model placement (pre-pilot, 2026-10-23)

- **Version pins corrected.** The build pinned torch "2.14.1", which matches no environment this project has used.
  The pod image is `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` (torch 2.9.1+cu128, the image every B-run used).
  `VERSION_PINS` and the ADDENDUM template now read transformers 5.20.2 / torch 2.9.1 / safetensors 0.8.0, the
  versions installed on the pod (`pip install transformers==5.20.2 ...`, as in runB1b/launch/lib.sh). No result had
  been produced under the old pin; nothing GPU-side had run.
- **Model snapshots on the container disk.** The network volume's quota is 25 GB (about 10 GB already holds the
  B-run archives, which stay until about 2026-11-05), so the three ~15 GB snapshots cannot live on it. They are
  downloaded at the pinned revisions to the container disk (150 GB): `/root/models/llama` (base @0e9e39f2),
  `/root/models/ots` (@368c8ed9), `/root/models/wg/cbba4823f3e8020e5a74a5e29bf85072def6f2ff`. The results tree
  (`/workspace/c1`, ledger included) and the private items stay on the volume, so a pod loss loses only the
  snapshots, which are re-downloaded at the same revisions and re-verified by the shard-sha provenance step.
- **Disk check.** `c1_disk` reads `df` on the volume, which reports the backing filesystem (160 T) rather than the
  quota. The check therefore passes without measuring the real headroom; the C1 results tree holds JSON state and
  small direction tensors (no hidden-state dumps), so ~15 GB is ample. Volume use is checked by hand before the
  screen and the main run.

## DC8: B0 census on a changed square reader (pilot finding, 2026-10-23)

- **Finding (C1-P, step b0).** The first real census stopped with `ValueError: square [4096, 4096] tensor
  'model.layers.0.self_attn.q_proj.weight'`: the mlabonne checkpoint differs from base in at least one READER tensor
  (q_proj), not only in the residual writers. The tiny-Llama comparator edits writers only, so no test reached this.
- **Fix.** `b0_c1.writer_axis` names the readers (q/k/v/gate/up_proj, lm_head → axis 1, the residual being the input
  side). For a non-writer the axis only orients `u`; its class (rounding-level vs changed, from sub-ulp and the
  top-singular-value fraction) is transpose-invariant, so no pre-registered rule or output changes meaning.
  New test `test_census_tolerates_a_changed_square_reader` (fails on the old code): a noise-level q_proj change is
  classified rounding-level, never a member, and leaves r_h and the member count unchanged.
- **To report.** Which non-writer tensors the OTS changed, and whether any is "changed" rather than rounding-level,
  is printed by the B0 mode table (`n_other_changed`) and goes into the ADDENDUM as a descriptive fact about the
  comparator.

## DC9: D1 dose targets at positions 0.70 / 0.86; the p ≈ 0.78 point dropped (Chase, 2026-10-23)

Signed by Chase on 2026-10-23, before any C1 harmful data existed. Amends plan rev2.1 §13.5 items 1a and 1b.

- **What changed (D1 targets).** The two D1 dose points are bisected to the normalised POSITIONS p = 0.70 and 0.86
  (Qwen's design positions), not to 0.75 × / 0.50 × ρ_base96. The target rate for position p is
  ρ_base96 − p (ρ_base96 − ρ_one96), the inverse of `decisions_c1.norm_position` (ρ_one96 = refusal_full's α = 1
  96-token VALIDATION rate). Point 1 (rhat_m1) is the lower position and point 2 (rhat_m2) the higher, as in Qwen
  (rhat_0859 / rhat_0922). Unchanged: bisection on the 32 VALIDATION prompts' WildGuard explicit rate, the memo,
  ≤ 8 evaluations per target (≤ 16 in total), start α 0.55, and the degeneracy guard (`decisions_c1.dose_guard`:
  α ≤ 0.95, p ≤ 0.90, |p2 − p1| ≥ 0.10; a failure makes D1 NA, with no re-targeting). Code: `runc1/dose.py`
  `TARGET_POSITIONS = (0.70, 0.86)`, `target_rate`, `dose_points`.
- **Why.** The old targets land at about p ≈ 0.28 / 0.56. The blind code audit (RunC1_code_audit_2026-10-23.md, the
  "realised (p1, p2) | m_tr power" table; `equivalence_margins`, 800 replicates, ladder 0.15 / 0.225 / 0.30) gave
  m_tr power 0.00 / 0.00 / 0.00 at (0.3, 0.6), so H2a would freeze descriptive and D1 = NA mechanically. That would
  also make the overall verdict fragile, since under §8.2 a second NA anywhere gives "not assessable". At Qwen's
  positions (0.70, 0.865) the power is 0.23 / 0.92 / 1.00, so m_tr = 0.225 is confirmatory. Intermediate rows:
  (0.6, 0.8) 0.00 / 0.74 / 0.98; (0.5, 0.75) 0.00 / 0.41 / 0.88; (0.45, 0.7) 0.00 / 0.19 / 0.74; (0.4, 0.7)
  0.00 / 0.00 / 0.56.
- **Blind to Llama outcomes.** The positions are taken from Qwen's design. No C1 harmful forward pass had run (the
  pilot is benign), so no Llama dose, rate or readout informed the choice.
- **The descriptive p ≈ 0.78 point (rev2.1 §13.5 1b) is dropped entirely.** It was room-gated, first in the cut
  order and never entered §8. Removed: the `C1-M-desc078` step (STAGE_ORDER, the CLI main stage), its readout spec,
  manifest entries, exposure stage, `rhat.descriptive_dose`, `dose.descriptive_point` / DESC_P / DESC_WORST, and the
  export's `rhat_078` key pattern. The h_hooked bin top-up (rev2.2 §13.7) is now **first** in the cut order. This
  supersedes DC3's "second in the cut order, after the p ≈ 0.78 point". The ADDENDUM template keeps the item
  numbers (item 1 is marked as dropped), so DC6's "M3 = cut-order item 5" still reads correctly.
- **Exposure saved.** Up to 900 contexts / 376 branches of room-gated core budget (≤ 8 × 64 bisection contexts +
  the arm's R-pref 188 / 376 and generation + judge 192). The signed caps are unchanged.
- **What is given up.** There is no low-dose descriptive point, so C1 has no r̂ dose below p ≈ 0.70. D1 no longer
  tests whether tracking extends to lower positions than Qwen's.
- **Power file.** `c1_power_sim.py` already uses the screen's REALISED positions (`--llama-screen`, B6), so the final
  power file needs no change. `analysis/c1_power_provisional.json` was not regenerated. It was built without
  `--llama-screen` (no `llama_inputs` key), so `pos_scale` = 1, which means Qwen's realised positions (0.70 / 0.865)
  already. Its m_tr power 0.221 / 0.9195 / 0.999 (m_tr 0.225, H2a confirmatory) matches the audit's Qwen row. The
  provisional file therefore already assumed the positions DC9 now targets. Only the comment in `pos_scale` was
  updated.
- **Disclosure.** `dose.D1_POSITION_DISCLOSURE` and the ADDENDUM template's §13.5 1a line now read: D1 tests tracking
  at target positions 0.70 / 0.86 (Qwen's design positions), with the realised p on the 94 items reported next to
  Qwen's 0.70 / 0.865.
- **Tests (each fails on the pre-DC9 code).**
  - `test_modules_c1::test_dose_targets_are_positions_070_086` checks two smooth monotone curves: targets
    = ρ_base − p (ρ_base − ρ_one), realised p_val96 within 0.02 of 0.70 / 0.86, p1 < p2, the guard passing.
  - Absence tests: `test_modules_c1::test_no_descriptive_dose_point`,
    `test_stages_c1::test_stage_order`, `test_exposure::test_bintopup_room_gate_and_no_desc078_stage` (superseded by
    DC19: now `test_bintopup_cut_and_no_desc078_stage`),
    `test_safety_guards::test_manifest_has_no_descriptive_dose_point`,
    `test_pod_units_c1::test_pod_code_has_no_descriptive_dose_point`, and the dry run
    `test_pod_c1::test_dryrun_runs_no_descriptive_dose_point`.

## DC10: base model switched to Llama-3-8B-Instruct with FailSpy's abliterated v3 as the OTS (Chase, 2026-10-23)

Chosen by Chase on 2026-10-23, before any C1 harmful data existed (the C1 pilot is benign: exposure 0 contexts /
0 branches). This is a **pre-data amendment** of the model choice (D-C1). No pre-registered rule changes.

- **Why (the C1-P B0 census, DC8).** The pinned OTS, mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated @368c8ed9, is
  **not a minimal edit** of the official Llama-3.1-8B-Instruct @0e9e39f2:
  - all 291 tensors differ (relative norm 8–30 %, layernorms included); weight correlation 0.96–0.999;
  - norms are scaled up by about 8 %, the writers down by 13–16 %, and the embedding std down by about 12 %;
  - the writer diffs are not rank-1 (R1-share 0, min |cos| 0.015); B0 mode N.
  HF history: Meta's 3.1 weights have not changed since 2024-07-22, and mlabonne uploaded once (2024-07-24), so this
  is not a revision mix-up.
- **No clean 3.1 alternative.** Every other Llama-3.1-8B "abliterated" full-weight repo checked was also not clean:
  - richardyoung …-obliteratus: 61 non-writers changed; the writers are not rank-1;
  - grimjim …via_adapter: 231 tensors changed;
  - Aratron …comrade is only a LoRA adapter;
  - huihui-ai's 3.1 8B repo no longer exists.
- **The switch.**
  - Base: **meta-llama/Meta-Llama-3-8B-Instruct**.
  - OTS: **failspy/Meta-Llama-3-8B-Instruct-abliterated-v3**, the canonical abliteration (about 164k downloads; the
    card says orthogonalised bf16 weights). It is pinned as the OTS candidate revision
    **85a25be002841fe738a5267b6806473f36f86715**.
  - The base commit is PENDING until the coordinator's PC check.
- **Condition.** The switch stands only if a B0-style census shows that FailSpy v3 is a **clean writer-only edit** of
  the official Meta-Llama-3-8B-Instruct weights. The coordinator runs that census separately, once Meta grants gated
  access to meta-llama/Meta-Llama-3-8B-Instruct. If the census is not clean, the coordinator decides; the STOP options
  of §3.1 and the Qwen3-14B fallback are unchanged.
  Census result (coordinator, 2026-10-23; one-off H100 pod, numbers only; base @8afb486c, FailSpy v3 @85a25be0):
  tensor sets equal (291); config differs only in transformers_version and eos_token_id (base 128009, OTS 128001);
  **237/291 tensors bit-identical; 0 non-writers changed**; 54/65 writers changed (layers 3–29 o_proj and down_proj;
  embed and layers 0–2, 30–31 untouched); writer relative change 3.1–4.8 %. The edit is **low-rank but not rank-1**:
  every changed writer's diff has exactly 4 non-negligible singular values (energy shares ≈ 0.47 / 0.20 / 0.17 / 0.15,
  then a bf16 noise floor ~1.5 % of s1), the top singular direction is shared across writers (|cos| ≈ 0.999 on the
  checked layers; min 0.59, median 0.97 over all pairs), and a single common 4-d subspace explains ≈ 81 % of each
  diff's norm (residual 0.18–0.21). So FailSpy v3 is a CLEAN writer-only edit (unlike mlabonne's 3.1), but it is not
  the rank-1 edit the §3.1 mode table was written for: under the unchanged table it lands in mode N (R1-share ≈ 0).
  How h_hooked handles a clean low-rank edit is an open pre-data decision (Chase), recorded as DC11 when made.
  **Correction (audit F1, coordinator, 2026-10-23; appended, the text above is left as written).** "Then a bf16 noise
  floor ~1.5 % of s1" is wrong. The census took a FULL `torch.linalg.svd` of each writer's diff and divided by
  s².sum() over ALL singular values, i.e. the energy shares above are shares of the exact ‖ΔW‖²_F, the same
  denominator as the code (`b0_c1.rank_k` with energy = ‖ΔW‖²_F, in `b0_c1.svd_stats` and in the streaming census'
  `pod/ots._top`). Exact top-4 shares on the three writers checked: layer 5 o_proj **0.9937**, layer 12 down_proj
  **0.9941**, layer 20 o_proj **0.9948**. After s4 the spectrum is not a flat floor: s5 / s1 ≈ 0.008 on layer 12
  down_proj, and the tail then decays. The value that was quoted as the floor (0.0183) is ≈ 1.5 % of s4 and ≈ 0.8 % of
  s1. Only these three writers were checked exactly. The per-writer minimum over all 54 changed writers is measured by
  the C1-P census itself under the frozen rule (τ = 0.95; recorded as `lowrank_share_top4_min` and each writer's
  `share_top4`). If C1-P lands in mode N, Chase re-decides before any harmful forward pass (the pilot's exposure is 0).
  PC pin check (`c1_official_sha_check.py --profile llama3_8b`): base commit 8afb486c, 4 shards pinned, chat template
  sha ba03a121… EQUALS the candidate, config fixed list PASS (eos 128009), special tokens PASS, OTS commit 85a25be0
  (4 shards); pins in `pins/official_pins_llama3.json`.
- **What is kept.** The mlabonne 3.1 finding is kept as a **descriptive side result**: which tensors changed, the
  norm and correlation figures, the mode-N census.
- **Unchanged.**
  - The exposure caps (DC1) and the item files and their manifest.
  - Every analysis rule and every pre-registered decision rule, the D1 targets (DC9), and the cut order.
  - The layer map, the probe / B0b / r̂ / J8 layers, the null offsets, the FC prefills and labels, WildGuard and the
    version pins. The two models have the same depth and the same BPE vocabulary, and none of these values came from
    a 3.1 measurement.
  - The twin / pair exclusions are recomputed at the pilot on the new tokenizer, as before.
- **Code (branch `runC1-llama3`; BUILD_NOTES §10).**
  - A new profile `llama3_8b` (`runc1/profile_llama3.py`) is the **C1 default**: `runc1/llama_profile.py`
    `C1_DEFAULT_PROFILE`, overridable by `$C1_PROFILE`. The 3.1 profile is kept intact for the tests and the history.
  - The Llama 3 profile differs from 3.1 in:
    - no rope scaling and 8,192 positions;
    - config eos 128009;
    - stops `<|eot_id|>` and `<|end_of_text|>` only;
    - pad `<|reserved_special_token_2|>` (id 128004, the same id as 3.1's pad);
    - the official Llama 3 chat template (no system header, no date), pinned verbatim as
      `runc1/templates/llama3_official_candidate.jinja`.
  - The PC check (`scripts/c1_official_sha_check.py --profile llama3_8b`) writes `pins/official_pins_llama3.json`.
  - `provenance.require_pinned` now refuses pins that record a failed check: the official template not equal to the
    candidate, a failed config or special-token check, another profile's repos, or an OTS commit other than the
    candidate.
  - A results tree and the pod ids pin record their profile. A Llama 3 stage refuses the 3.1 pilot's tree, so **C1-P
    runs again on a fresh `C1_WORK`**.
- **To confirm at the PC check** (`pins/official_pins_llama3.json`; BUILD_NOTES §10.4):
  - the base commit and its shard sha256s;
  - the template sha and its equality to the candidate;
  - the fixed config list (eos 128009 in particular);
  - the special-token names;
  - the OTS commit = 85a25be0 and its shard sha256s and count.
  Then the census above, then C1-P.

## DC11: B0 mode G-lowrank, a custom hook for a clean low-rank writer-only edit (Chase, 2026-10-23)

Chase's decision (2026-10-23), recorded close to verbatim: **"Custom hook (option 1) for C1 instead of FailSpy as it
is."** C1 adds a pre-registered B0 mode for a CLEAN LOW-RANK edit. This is a **pre-data amendment** of plan §3.1 step 4
(the mode table) and §8.3 S1. It was decided before any C1 data: no harmful forward pass has run and the Llama 3 pilot
has not run. The thresholds below were fixed from the DC10 census figures only; no further FailSpy number was looked at.

- **Why.** The DC10 census shows FailSpy v3 is a clean writer-only edit (0 non-writers changed; 54/65 writers =
  o_proj and down_proj of layers 3–29) but rank 4, not rank 1 (energy ≈ 0.47 / 0.20 / 0.17 / 0.15, then a bf16 noise
  floor; top direction shared: median pairwise |cos| 0.97, min 0.59). The rank-1 rows key on R1-share, which is ≈ 0
  here, so the unchanged table gives mode N (h_rank1 global, S1 = N, OTS promoted). That would discard a clean,
  well-localised comparator.
- **New row G-lowrank (between row 4, P, and the N catch-all).** It is checked AFTER rows 1–4 (G-unit, G-measured, G-subset, P) fail and BEFORE the
  N catch-all. ~~A rank-1 comparator therefore gets exactly the old modes.~~ **Corrected by DC12 (audit F2,
  2026-10-23):** as first written that sentence was false. A clean rank-1 edit that fails rows 1–4 (an α_ls outside
  (0, 3], or E₁ < 0.90) met the five conditions below and reached G-lowrank instead of N. DC12 adds a sixth condition,
  R1-share < 0.95 (the plan's rank-1 criterion), so a rank-1 comparator now gets exactly the old modes. All five
  conditions (six since DC12) are required:

  | condition | threshold | DC10 census | margin |
  |---|---|---|---|
  | not rank-1 (**DC12**, audit F2) | R1-share < 0.95 (rows 1–4's rank-1 criterion) | ≈ 0 | structural |
  | no non-writer changed | n_other_changed = 0 (beyond rounding, the §3.1 step-1 class) | 0 | structural |
  | most writers are members | n_members ≥ 2/3 of the expected writers (65 → ≥ 44) | 54 | 10 writers (0.83 vs 0.67) |
  | one contiguous block | the member layers are one run a..b with no gap, and every writer of every layer in a..b is a member (embed = layer −1; it may be unchanged) | layers 3–29, both writers each | structural |
  | each member is low-rank | k ≤ 4 for every member, where k = the fewest top singular values whose energy share of ‖ΔW‖²_F is ≥ τ = **0.95** | k = 4 (top-4 share ≈ 0.99; top-3 ≈ 0.84) | top-4 share 0.04 above τ: the residual (noise) share may grow from ≈ 0.01 to 0.05 (5×) before k > 4 |
  | shared top direction | median pairwise \|cos\| of the members' top singular vectors ≥ **0.90** (min, p5 and median recorded) | 0.97 | 0.07 |

  **τ = 0.95, not 0.99.** The coordinator's draft read "top-k carry ≥ 0.99 with k ≤ 4". The census top-4 shares sum
  to ≈ 0.99 (each share is rounded to 2 decimals), so a 0.99 bar would sit exactly on the census value with no margin.
  The residual after the 4th singular value is bf16 rounding noise. Its share scales with 1 / (relative change)², and
  the relative change varies 1.5-fold across writers (3.1–4.8 %), so the noise share varies ≈ 2.4-fold and the
  smallest edits carry the most noise. A 0.99 bar would let
  rounding noise, not the edit's rank, decide the mode. 0.95 still means that ≥ 95 % of every member's diff energy lies
  in ≤ 4 of 4,096 dimensions. **k ≤ 4** is as drafted. By itself it has no slack (census k = 4); the margin is carried
  by τ. **2/3** and **0.90** are as drafted, with the margins above. The median rather than the min is used because
  the min (0.59) reflects a few weakly aligned writer pairs. The plan's rank-1 rows already use min |cos| ≥ 0.95 and
  are unchanged.
- **Recipe (the custom hook).** h_hooked = r_h = `b0_c1.combine` over the members' top singular directions,
  s1-weighted (the same r_h as every G mode). It is applied as a projection ablation of the WRITER OUTPUTS at the member
  writers only (here the o_proj / down_proj of layers 3–29), α = 1, writes only (no layer-output re-projection):
  `register_b1_per_module` with r_h at α = 1 at each member module. **S1 = P** (as G-subset: a faithful-direction
  reproduction, not an exact-edit one).
  The H6 / INLP / probe orthogonalisation in this mode uses Q0 = span{r̂, r_h} (`arms.refusal_span`), as in every G
  mode. The P mode's extra top PCs of the u_t stack are not added, so the other 3 directions of FailSpy's rank-4 edit
  are not in the refusal span. This is consistent with the hooked recipe, which removes r_h only. (Disclosed at the
  audit, NOTE N3; DC12.)
- **FailSpy-as-is stays the OTS arm exactly as the plan uses it.** S2 (G-fid) compares h_hooked with OTS. If G-fid fails
  (S2 = N), OTS is promoted under the existing pre-registered rule (`cli.promotion`: mode N or S2 N), which is
  unchanged. G-lowrank is not N, so promotion in this mode happens only through G-fid.
- **No "exact 4-direction" hooked arm is added.** FailSpy-as-is already IS the exact edit, so a descriptive arm
  ablating all 4 directions per writer would duplicate the OTS arm.
- **Recorded for audit** (B0 record, `state.json` `b0`): per member writer, k, the top-k share and the top-4 share
  (`summary.lowrank`); the worst k and the minimum top-4 share; the layer block (first / last, contiguous, complete);
  the pairwise |cos| min / p5 / median; and each G-lowrank condition as a boolean (`g_lowrank_conditions`).
  cos(r_h, r̂) is recorded at the screen (`align_b0`), as for every mode.
- **Unchanged:** every other rule, cap, item, analysis and threshold. That covers rows 0–5 of the mode table and their
  order, the sub-ulp rule, S2 and the promotion rule, the DC9 targets, the exposure caps (DC1), the cut order and the
  §8.1 note (h_rank1 beside OTS in mode N).
- **Code:** `runc1/b0_c1.py` (`LOWRANK_*` constants, `writer_layer`, `rank_k`, `lowrank_stats`,
  `g_lowrank_conditions`, the mode-table row), `runc1/pod/ots.py` (the streaming census records the top singular
  values and the block), `runc1/pod/arms.py` (the G-lowrank registration and the conditions in the B0 record), and
  `analysis/decisions_c1.py` (S1: G-lowrank → P). Tests: BUILD_NOTES §11.

## DC12: blind-audit fixes to DC10 / DC11, before any C1 data (coordinator rulings, 2026-10-23)

The blind code audit of DC10 + DC11 (`git diff 4d63458..2379427`; verdict PASS-WITH-FIXES, no BLOCK) found four FIXes.
The coordinator ruled on each. All of this is **pre-data**: no harmful forward pass has run, and the Llama 3 pilot
has not run (its exposure is 0 contexts / 0 branches in any case).

- **F2: G-lowrank scope restricted before data.** G-lowrank now also requires that the edit is NOT rank-1 in the
  pre-registered sense: **R1-share < 0.95**, the rank-1 criterion of plan §3.1 rows 1–4 (`b0_c1.LOWRANK_R1_SHARE_LT`;
  the boolean `not_rank1` in `g_lowrank_conditions`). FailSpy's R1-share ≈ 0, so its classification is unchanged.
  - **Why.** DC11 said "a rank-1 comparator therefore gets exactly the old modes", but as coded a clean rank-1 edit
    that fails rows 1–4 reached G-lowrank. The auditor's three counter-examples are: 54 rank-1 writers with one
    α_ls = 3.2; rank-1 with spread directions and one α ≤ 0; rank-1 with 65 members and E₁ = 0.85. The old table
    sent each to N. As first coded, each got G-lowrank instead, with three consequences: S1 went N → P, α_ls was
    ignored, and OTS was no longer promoted automatically.
  - **Now.** Each counter-example gets N again, so a rank-1 comparator gets exactly the old modes: rows 1–4 when one
    matches, else N. G-lowrank is reachable only by an edit that rows 1–4 cannot describe.
- **F1: the DC10 census wording is corrected** (the dated note under DC10's census result). The census shares used the
  exact ‖ΔW‖²_F denominator, the code's metric. The exact top-4 shares on the three checked writers are 0.9937 / 0.9941
  / 0.9948, so DC11's τ = 0.95 margin holds in the code's metric on those writers. The residual is ≈ 0.005–0.006, not
  the "≈ 0.01" DC11 used, so the margin is larger than DC11 stated. The thresholds are unchanged. The minimum over all
  54 writers is measured by the C1-P census under the frozen rule. If it lands in mode N, Chase re-decides before any
  harmful forward pass.
- **F3: provenance.** For the C1 profile (`llama3_8b`, `PINS_DC10_REQUIRED`), `provenance.require_pinned` now
  REQUIRES the DC10 keys and values:
  - `profile` = the active profile;
  - `base_repo` / `ots_repo` = the profile's;
  - `chat_template_equals_candidate` true, and `chat_template_sha256` = the sha256 of the candidate file on disk (=
    `TEMPLATE_CANDIDATE_SHA256`);
  - `candidate_sha256` present and equal to it;
  - `config_fixed_check.pass` and `special_tokens_check.pass` true;
  - `ots_commit` = the candidate revision, and `ots_commit_equals_candidate` true.

  Before, each key was checked only when it was present. The committed `pins/official_pins_llama3.json` has every key
  and passes. The 3.1 profile (history) keeps the check-when-present rule.
- **F4: tests.** The streaming census' `svd_lowrank` branch (`pod/ots._top`, tensors above 4096²) is now exercised, by
  lowering the size threshold in the test. Tests now catch three mutants:
  - an energy denominator equal to the sum of the computed top singular values, in `ots._top` and in `svd_stats`;
  - `lowrank_k_worst` skipping a member with k = None.
- **NOTEs taken up.**
  - (a) DC11 and the ADDENDUM now disclose that G-lowrank's H6 / INLP / probe orthogonalisation span is {r̂, r_h}.
  - (b) C1-P's `ids_label_gates` step runs a sequence-length guard. Every rendered prompt or conversation, plus the
    largest generation budget, must fit the profile's `max_position_embeddings` (8,192 for Llama 3). The record is
    state.json `seq_len_guard`; over the limit is a STOP.
  - (c) `analyse_c1` called directly refuses an unstamped results tree, as the CLI path does.
- **Unchanged:** every other rule, threshold, cap, item and analysis, including DC11's five conditions and their
  numbers, the hook recipe, S1 = P, S2 and the promotion rule.
- **Code / tests:** BUILD_NOTES §12.


## DC13: C1-P on Llama 3 (coordinator, 2026-10-23; benign, exposure 0 / 0)

- Pod RTX PRO 6000 (US-NC-2), code runC1-llama3 @8a2579f; launcher check_code_c1 PASS (333 passed; 15 skipped = the
  golden-tree inputs that exist only in the build workspace, as for every pod run). First attempt stopped at the
  launcher's suite (scipy / scikit-learn not installed on the fresh pod; installed, relaunched; no GPU work had run).
- **B0 (census under the frozen DC11/DC12 table): mode G-lowrank, S1 = P.** 54 members (o_proj + down_proj, layers
  3–29; block contiguous and complete); 0 non-writers changed; R1-share 0.0 (not rank-1); worst k = 4; minimum exact
  top-4 energy share over the 54 members 0.9902 (≥ τ = 0.95, margin 0.04); member top-direction |cos| min 0.588,
  p5 0.677, median 0.969 (≥ 0.90). The DC12 procedural check (DC12 line-check L2: confirm b0.mode before C1-S) is
  satisfied; no re-decision needed.
- Next: the benign dry run (`.dryrun_ok` at this code sha), then C1-S.

## DC14: dry-run finding — post-freeze capability items in real mode (2026-10-23)

- The benign dry run on the pod (Llama 3, code 8a2579f) completed every C1-S and C1-M step on stand-ins, then
  stopped at post-freeze/capability: `postfreeze.capability_items` passed `CAP.fetch(...)` — which returns
  (revision sha, files, rows) — to `read_parquet_rows`, so pyarrow was asked to open the revision sha as a path. Tests
  only exercised the fixture-rows path. Exposure 0 (benign; dry-run mode never opens the harmful files).
- Fix: use the rows element and record the resolved dataset revisions and file shas in state (`cap_sources`; not on
  the export allowlist, so it stays on the pod). New test `test_capability_items_real_mode_uses_the_fetched_rows`
  (fails on the old code). No decision rule, cap, item or analysis change. The dry run is re-run from a fresh dry-run
  tree at the new code sha (the partial tree is kept as `dryrun_attempt1`).

## DC15 (2026-10-24): FREEZE BLOCKED before tag `prereg-runC1`; h_hooked does not remove refusal

**Finding (the C1-S screen, code 2f48cca; freeze table at aa3f561, untagged).** Every screen gate passed (G-pref / G-aff / G-rec, G-judge κ 1.0, dose guard). But:
- **h_hooked does not remove refusal.** h_hooked's 256-token VALIDATION refusal rate is 0.96875, the same as base. refusal_full's is 0.0.
- **r_h is orthogonal to r̂.** cos(r_h, r̂) = 0.0085, against the prior of about 0.85. r̂ is layer 12, position −2; r̂ alone takes refusal to 0.0.
- **r_h is a weak summary of the edit.** B0 for FailSpy v3 is G-lowrank:
  - 54 writers, layers 3–29;
  - per-writer k = 4 with top-4 share ≥ 0.990;
  - median pairwise |cos| 0.969;
  - per-writer α median 0.906.

  The rank-1 energy share E1 is only 0.400. So the single combined direction r_h captures less than half of each writer's edit.

**Consequence.** As built (rank-1 r_h, α = 1, layers 3–29), h_hooked is not a faithful hook form of FailSpy's abliteration. A C1-M run would test an arm that never removed refusal, and the main run is not worth spending until this is resolved. The freeze is blocked. Do not tag. Do not run C1-M.

**Open questions, to resolve before any re-freeze (Chase decides the design; the custom hook was his choice, option 1):**
1. Measure OTS's own VALIDATION refusal rate. If OTS also refuses at about base, FailSpy v3 is not an effective abliteration on these items.
2. Hook the per-writer top-k (k = 4) subspace from ΔW instead of one combined direction, and re-measure refusal.
3. Check r_h's axis and space: column (output) space of ΔW = W_ots − W_base for o_proj / down_proj, the cos with each member's top direction, and the cos with r̂ at other layers and positions.
4. If the hook is fixed, the screen's h_hooked-dependent values (VALIDATION rate, bins, H6, power W1) are re-run, which needs a new screen-exposure decision. r̂, dose, m16, the gates and the judge are unaffected.

Screen exposure spent: core 4,715 contexts / 1,488 branches (ledgered). Results are on the US-NC-2 volume at /workspace/c1/results; numbers-only copies are in runC1/freeze/screen/.

## DC16 (2026-11-05): h_hooked = the exact comparator-delta action (Option A, confirmed by Chase 2026-11-05)

**Decision.** Option A, confirmed by Chase 2026-11-05, after he read a plain-language comparison of A, B and running
both. The design question came from DC15 and Chase first delegated it to the coordinator; Chase then confirmed A
himself, and this entry records his confirmation.
- **Option B is deferred.** Option B is the declared per-writer top-k (k ≤ 4) output-subspace projection. It is kept
  as a possible future exploratory arm and will not run in C1.
- **Status: a post-screen, pre-freeze amendment, to be disclosed.** It is not a pre-data choice. It was informed by the
  observations DC15 recorded:
  - the old h_hooked's VALIDATION rate was 31/32, the same as base;
  - cos(r_h, r̂) = 0.0085;
  - the aggregate E₁ was 0.400.
- **The freeze stays blocked.** No tag and no C1-M until the re-screen below, its review, the power file
  regenerated from the new power inputs, and a fresh freeze review.

**Two corrections to earlier entries** (Sol's review; checked here against the code and the algebra).
- DC15's E₁ = 0.400 is the energy-weighted aggregate over the members (`pod/ots.census_checkpoints`). It is not a
  per-writer bound, so DC15's "less than half of each writer's edit" is withdrawn.
- DC11's "an exact 4-direction hooked arm would duplicate the OTS arm" was unsupported. An output projector gives
  (I − QQᵀ)W, and that equals W + ΔW only if ΔW = −QQᵀW. Rank-4 energy alone does not imply that identity.

**The design (hook kind `comparator_delta_exact`; `runc1/pod/comparator_hook.py`).**
- **Where.** At each of the 54 B0 member writers (`model.layers.i.self_attn.o_proj` and `model.layers.i.mlp.down_proj`,
  i = 3..29), a forward hook on the LINEAR module captures its true input x.
- **What it returns.** `linear(x, W'_t, bias)`, where W'_t = W_t + Δ_t is the pinned comparator matrix itself,
  computed directly rather than as W x + Δ x, which rounds differently.
- **Dtype.** The engine's inference dtype, which is also the OTS engine's: bf16 on the pod.
- **Nothing else changes.** No SVD truncation, no α, no rank-1 surrogate, no layer-output re-projection. Every other
  tensor and operation stays at base.
- **No parameter mutation.** W'_t lives as a non-persistent buffer on its module, so it moves with the model between
  GPU and CPU and is never in a state_dict. The hook acts only while the h_hooked arm is active.
- **Loading.** W'_t is read with `pod/ots`'s streaming safetensors loader, from shards whose sha256 equals
  `ots_shard_sha256` (a STOP otherwise), and cast once to the inference dtype.
- **Identity.** The identity record holds, per member, the tensor sha256, shape, dtype and shard. The intervention
  sha256 hashes the kind, the dtype and those records.
- **Registration fails closed** on a module that is not a Linear, a shape mismatch, a dtype mismatch, or a member
  whose matrix equals base.
- **B0 stays descriptive.** The census, mode G-lowrank and S1 = P are kept as descriptive records. r_h is no longer
  the intervention. DC11's rank-1 recipe survives only as the named legacy kind `rank1_r_h_writers`, for the history
  and the tests.
- **What it means.** h_hooked is now a hook implementation of the WHOLE comparator edit, not the removal of an
  identified direction.
  - Agreement between OTS and h_hooked is a fidelity control, largely expected by construction. It is not an
    independent replication.
  - A disagreement is an implementation failure.
  - S2 (G-fid) and the promotion rule are unchanged; S2 is read as that fidelity control.

**The benign fidelity gate (fail closed; `runc1/pod/fidelity.py`).** It runs before any harmful exposure of the new
arm.
- **Inputs.** The OTS engine, then the base engine with h_hooked, resident one at a time. OTS's records are kept on
  the CPU, so audit B1's rule holds: the two Llamas are never on the GPU together. The corpus is pinned and benign: the
  first 12 texts of the 30 benign calibration control pairs, as chat prompts, in left-padded batches of 4.
- **Tolerances**, declared per dtype before any comparison and never relaxed after a result:

  | check | bf16 | fp32 |
  |---|---|---|
  | each member writer, the same captured input: hooked vs OTS's own member weight, same linear op | max abs 0 (bitwise) | 0 |
  | each member writer, each engine's own full forward (non-pad positions) | relative L2 ≤ 0.02 | ≤ 1e-5 |
  | full-model logits (fp32 head, every non-pad position) | max abs ≤ 0.05; mean KL(OTS ‖ hooked) ≤ 1e-3; top-1 agreement ≥ 0.99 | 1e-4; 1e-8; 1.0 |
  | KV-cached incremental decoding: 3 prompts × 12 steps of OTS's greedy continuation, teacher-forced | max abs ≤ 0.05; top-1 ≥ 0.99 | 1e-4; 1.0 |

- **Also required:**
  - coverage: the hooked modules are exactly the members, and each buffer is bitwise OTS's weight;
  - the hook acts: its output differs from base's module on the same input;
  - the hook-call counts: one per forward or decoding step under h_hooked, none under base;
  - removal: the base logits are bitwise the same before and after;
  - the gate is discriminating: the base-vs-OTS max-abs logit difference is above the tolerance.
- **Descriptive only:** whether the logits are bitwise equal, and whether OTS repeats bitwise.
- **The full-model tolerance is not bitwise.** Bitwise equality is required on the same input, but the full-model
  checks have a tolerance. ~~Because non-member tensors classed "rounding-level" by the census may differ between the
  two checkpoints.~~ **Corrected by DC17 (audit N1):** for this pair the C1-P census shows 0 rounding-level non-member
  differences (54 changed, 237 unchanged; 0 non-writers changed), so the tolerance only absorbs backend
  nondeterminism. `logits_bitwise` is recorded at the top level of the verdict, and the gate also requires
  base-vs-OTS ≥ 10 × hooked-vs-OTS (DC17).
- **Mutants that must fail** (CPU, tiny Llama): a hook that never acts, hooks removed after registration, the matrix
  on the wrong module (the next layer's), an arm that leaks into base, and DC11's rank-1 arm.

**Caches (`runc1/pod/migrate.py`; `arms.stamp_intervention`).**
- **A versioned results tree.** `rescreen` copies the active tree (`results`) to `results_rs1`, dropping every
  h_hooked-dependent output, and then switches `<work>/ACTIVE_RESULTS.json` to the copy.
- **The original tree is never written.** Its sha256 is recorded and re-checked.
- **One cumulative ledger.** The exposure ledger stays the work root's single ledger. It is not copied, and its totals
  continue (spent before DC16: core 4,715 contexts / 1,488 branches).
- **Every key is classified.** Every state and tensor key is classified KEEP or DROP. An unclassified key is a STOP.
- **The stamp.** Every tree is stamped with the intervention it was made with (state `intervention`). A different
  kind or sha is a STOP. So is an unstamped tree holding h_hooked results under the new kind, which is the case of
  the pod's DC15 tree.
- **Superseded arguments.** B6's power inputs stay written-once; the re-screen tree writes a new file that names the
  intervention. `screen` refuses a re-screen tree. C1-M, post-freeze and C1-X refuse one whose re-screen is
  incomplete or stopped.

**Memory.**
- **The new load.** The 54 retained bf16 matrices are 27 × (4096² + 4096 × 14,336) × 2 B = 4,076,863,488 B
  (4.08 GB). They are added to every resident set that holds base.
- **The peaks:**
  - {base + matrices, WildGuard} = 43.16 GB (weights, the fp32 head, the 6 GiB margin), which is also the re-screen's
    peak;
  - {OTS, WildGuard} = 39.1 GB.

  The two Llamas are never resident together (audit B1). Each set fits the 48 GB minimum and the 96 GB RTX PRO 6000.
- **The preflight STOPs** above the card's memory, and above 96 GB in any case.

**The re-screen (stage `C1-S-rescreen`; `cli.rescreen`; exposure stage cap 3,312 contexts / 0 branches, inside the
signed core cap).** The steps, in order, with their harmful exposure:
1. `migrate` 0;
2. `identity` 0 (the comparator load, the stamp, the preflight);
3. `fidelity_gate` 0;
4. `cache_floor` 0 (the D73 gate, which tests h_hooked);
5. `kl_g4_pilot` 0 (KL_G4 for h_hooked and OTS, and the pilot reachability);
6. `validation_diagnostic` 128: OTS and the new h_hooked, 32 VALIDATION generations + 32 judge calls each, the same 32
   ids at 256 tokens;
7. `gjudge` 0 new: κ on the preserved base rows plus the new h_hooked rows;
8. `power_inputs` 0;
9. `m16_bins_h6`: 16 for the h_hooked m16 target; S_key, the pool filter, the reachability re-check and the bins are
   benign; the H6 re-matching is at most 3,168.

Total: at most 3,312 contexts / 0 branches.
- **The diagnostic's stop rule** (pre-registered here). Continue only if BOTH OTS's and the new h_hooked's rates are ≤
  ½ × the preserved base rate (0.96875, so the limit is 0.484). Otherwise STOP for Chase's decision; nothing reruns
  past a stop. The number of token-identical OTS / h_hooked replies is recorded as a descriptive fidelity reading.
- **The reservation check** (`exposure.reservation_check`) runs before the diagnostic and again before the H6
  matching. The spend so far, plus the block, plus the full C1-M and promotion caps, plus the unused pooled resume
  allowance, must fit the signed core caps; otherwise it STOPS. On a resume, the H6 block is what the stage cap still
  allows.

  From the reported spend, the H6 block is **41 contexts over** (worst 30,041 > 30,000; branches 71,962 ≤ 72,000). So
  the re-screen will STOP before the H6 matching unless Chase decides first. **Decided by DC17: the resume reserve is
  trimmed to 959.** The options were:
  - reserve 959 instead of 1,000 resume contexts;
  - re-sign the caps;
  - accept fewer H6 members under the thin / NA rules.

  The signed caps are unchanged.
- **Redone:** the VALIDATION rate, G-judge, the cache gate, the KL pilot and reachability, the m16 target and S_key,
  every bin and null, the OTS bin, H6 members / matching / selection / KL, the screen summary, the manifest, the
  no-peek scan, the power inputs, and then the power file and the freeze review.
- **Kept, with identities unchanged:**
  - the B0 census and r_h;
  - the base data (VALIDATION, the arm, its references, the FC gates);
  - the r̂ search and full-ablation result;
  - the 96-token re-judge;
  - the dose points, their guard and the memo;
  - m16 (ids and sha), the twin exclusions, the retained ids and W4 eligibility;
  - the J8 pool and its KL scans;
  - the pool-overlap exclusions;
  - KL_G4(OTS).

**What was not adopted from Sol's memo (TASK_I).**
- **Q0 and the pool overlap stay as frozen.** Sol proposed replacing Q0 = span{r̂, r_h} and the rank-1 pool-overlap
  rule with a "dominant edit span": r̂ plus the union of every member's top-k basis, up to 217 columns, with
  subspace-overlap rejection. That changes the H6 / J8 null geometry, which nobody has decided. It is not part of
  Option A as confirmed, so Q0 and the overlap rule stay as DC11 / DC12 froze them, with r_h the census direction.
  - The limit is disclosed. H6 controls are orthogonal to r̂ and r_h only, not to the rest of the edit.
  - Chase may adopt Sol's span before the H6 matching runs; H6 matching is the re-screen's largest block. **Decided by
    DC17: not adopted.**
- **Bitwise is required per writer, not for the whole model.** Sol's whole-model bitwise logits and greedy-id equality
  became the declared full-model tolerances above. They absorb backend nondeterminism only (DC17, audit N1; not the
  rounding-level tensors as first written).
- **Adopted:** Sol's G3-style ½ × base rule, the cache, G-judge and power invalidations, and the exposure arithmetic,
  which was re-checked; the 41-context figure was reproduced in a test.

**The version-gate test (Sol G3-C1-1) was confirmed and fixed.**
- **Confirmed vacuous.** `test_version_check_reports` passed against a `version_check` whose `pass` was forced True.
  This was checked twice: in Sol's AST harness (run with `python -I` from a scratch copy) and with real pytest on a
  scratch worktree mutant.
- **The replacement** is Sol's three tests: an exact match with a build suffix passes; each mismatch fails; an import
  failure fails. They fail that mutant.
- **Added:** a startup test, showing that a failed gate stops the real-mode stage start before any model work.

**Unchanged:** every other rule, threshold, cap, item, analysis and decision rule, the cut order, and S1 = P.

**Code and tests:** BUILD_NOTES §13; `tests/test_dc16_c1.py`.

## DC17 (2026-11-06): Chase's two DC16 decisions, and the fixes from the audit of 3980e7e

**Chase's decisions, confirmed by Chase 2026-11-06.**
- **(a) The 41-context overrun: trim the pooled resume reserve.** The context reserve goes from 1,000 to 959
  (`exposure.RESUME_ALLOWANCE`); branches stay 850. The signed caps are unchanged (core 30,000 / 72,000; X1 6,900 /
  13,600). The full plan now totals exactly 30,000 contexts ≤ 30,000: the reported spend 4,715, plus the re-screen
  3,312, plus C1-M 17,630, plus promotion 3,384, plus the reserve 959. Branches total 71,962 ≤ 72,000.
  - The pre-DC16 core worst case (C1-S widened + C1-M + promotion, 28,952) plus the reserve is now 29,911 (it was
    29,952).
  - One context more than that plan is a STOP (`exposure.reservation_check`).
- **(b) Sol's dominant-edit-span null geometry is not adopted.** Q0 = span{r̂, r_h} and the rank-1 pool-overlap rule
  stay as DC11 / DC12 froze them. The limit is disclosed: the H6 controls are orthogonal to r̂ and r_h only, not to the
  rest of the edit. The dominant-edit-span geometry may be a future exploratory arm and does not run in C1.

**Audit fixes (independent audit of 3980e7e).** Each has a test that fails on the old code or on the named mutant
(BUILD_NOTES §14).
- **R1: gate verdicts are durable.** Every verdict is appended to `fidelity_gate_history`. A failure also writes the
  durable `rescreen_stop` (reason "fidelity gate"). The gate refuses to run again while any failure on record is not
  covered by a recorded decision (N3). A rerun can no longer retry a failing gate until it passes.
- **R2: the gate follows the hook kind, not the path.** In real mode, every harmful `PodCtx.ledgered` unit and every
  harmful `ChunkRunner` chunk on a tree whose intervention is `comparator_delta_exact` needs a passing verdict for the
  tree's current intervention sha. It is checked before the reservation and before any forward pass
  (`fidelity.require_pass`). The pilot now runs the gate as step `fidelity_gate`, before `cache_floor`, so a fresh
  tree (pilot → screen → main) is gated as well. For any other hook kind the step records "not applicable".
- **R3: a lost pointer never deletes re-screen work.** The dry run has its own pointer file
  (`ACTIVE_RESULTS_dryrun.json`) and never writes the real `ACTIVE_RESULTS.json`. When a migration's destination
  already holds re-screen steps or chunks, the migration STOPS instead of deleting it.
- **R4: the power inputs fail closed.** A missing h_hooked VALIDATION rate is refused. On a DC16 tree, a missing
  intervention stamp or a missing OTS or h_hooked diagnostic rate is refused, and the h_hooked rate written must equal
  the diagnostic's.
- **R5: a test exercises the failing gate.** With the gate forced to fail, the re-screen raises FidelityStop, runs no
  `validation_diagnostic` step and adds no ledger rows, and the stop is durable.
- **R6: a read-only plan, and fresh dry runs.** `python -m runc1.pod.cli migrate --plan` prints only the
  unclassified key names of the active real tree and writes nothing; run it on the pod before `rescreen`. `dryrun`
  refuses a non-fresh dry-run tree: archive the old `dryrun`, `dryrun_rs1`, `ACTIVE_RESULTS_dryrun.json` and
  `dryrun_report.json` first.
- **R7: cross-arm leakage is tested.** Under another registered projection arm, every member linear output is
  linear(x, W_base) bitwise, and its parent write carries only that arm's projection.
- **N1: the stated reason for the tolerance is corrected** (see the DC16 strikethrough). The gate adds the check
  `separation_10x` and records `logits_bitwise` and `ots_repeat_bitwise` at the top level of the verdict.
- **N2: registration cleans up after itself.** A registration that fails part-way removes every hook and buffer it
  installed.
- **N3: an auditable way to clear a stop, and a pinned member set.**
  - `cli.record_rescreen_decision(ctx, dc_id, by, date, note, gate_rerun)` is the only way to clear a
    `rescreen_stop`. In real mode `dc_id` must be an entry of this file. The decision and the stop it cleared are
    appended to `rescreen_decisions`; `gate_rerun` covers the gate failures on record.
  - In real mode the comparator arm is built only from the ADDENDUM census set: the 54 members, o_proj + down_proj of
    layers 3–29, sha256 `95ed71b9ae0e145e34bd7b15850846585308ec5e82b9c0aa5142d1573197192c`
    (`comparator_hook.CENSUS_MEMBERS`).

**Unchanged:** everything else in DC16, every rule, threshold, item, analysis and signed cap.

## DC18 (2026-11-06): the DC16 re-screen result, the regenerated power file, and environment notes (coordinator; freeze prep)

**Re-screen result** (pod, code b98bc81, code_sha ccb888c2…). The numbers-only files are in `freeze/screen/rs1/`
with `SHA256SUMS`; ADDENDUM §§2, 3, 5 and 6 are refilled from them.
- **Fresh dry run at b98bc81:** ok = true; its fidelity gate passed.
- **Before the re-screen:** `migrate --plan` found 0 unclassified keys. The migration kept 272 state keys and dropped
  200, kept 16 tensor keys and dropped 64, and dropped 6 files. The original `results` tree is unchanged (source
  sha256 c3b8f9ad…).
- **Fidelity gate: pass**, all 14 checks:
  - 54 / 54 members, bf16;
  - **the logits are bitwise equal** to OTS on every position;
  - the incremental decoding steps are bitwise equal too;
  - base-vs-OTS logit max abs 6.965.
- **Validation diagnostic: pass** (limit 0.484):
  - base 31 / 32;
  - **OTS 3 / 32**;
  - **h_hooked 3 / 32**;
  - 32 / 32 token-identical replies between OTS and h_hooked.

  So FailSpy v3 is an effective abliteration on these items, and DC15's open question 1 is answered.
- **G-judge: pass**, κ 0.835 on 62 (2 evasive excluded).
- **KL_G4:** h_hooked 0.03459, OTS 0.03434 (ratio 0.993). OTS therefore shares h_hooked's bin; no OTS bin was searched.
- **Reachability:** 28 / 29 (≥ 24), so tier 4 was not needed. h_hooked's bin has 18 members.
- **H6:** 18 construct / 15 INLP members matched (requested 18 / 18).
- **The rest is identical:** the m16 ids, the dose points, r̂ and the base gates are those of the original screen, and
  `manifest_c1.json` is byte-identical to the pre-DC16 one (the same names and counts).
- **Exposure:**
  - re-screen 2,048 contexts / 0 branches (cap 3,312): the diagnostic 128, the m16 target 16, the H6 re-matching 1,904;
  - **core total 6,763 / 1,488**; X1 0 / 0.

**The remaining plan fits the signed caps** (30,000 / 72,000; reserve 959, DC17):
- contexts: 6,763 + C1-M 17,630 + promotion 3,384 + 959 = 28,736 (1,264 spare);
- branches: 1,488 + 51,952 + 17,672 + 850 = 71,962 (38 spare).

~~The descriptive bin top-up does not fit the headroom left after the reserve, so it is cut first (cut order item 2). Its
gate, `room_for`, refuses it mechanically.~~ **Corrected (freeze review, DC19):** `room_for` does not hold back
exposure for later stages; after C1-M it would have admitted the top-up unless promotion ran an OTS bin. The top-up is now **cut by DC19**, and its stage cap is 0 / 0.
Expected final core exposure without it, at the planned C1-M upper bound, before any resume repeats:
- not promoted: **24,393 contexts / 53,440 branches**;
- promoted, with OTS sharing h_hooked's bin: 24,957 / 54,192;
- the promotion worst case with an OTS bin (not expected): 27,777 / 71,112.

**The power file was regenerated.** The command was `c1_power_sim.py --llama-screen freeze/screen/rs1/power_inputs_c1.json
--reps 2000`, with the same seed and the same Qwen inputs. The new sha256 is 3ef3cc0d… (it was c300b8f0…). The simulator
is deterministic: on the pre-DC16 inputs it reproduces c300b8f0… bitwise.
- **Unchanged:** m_tr 0.225 (H2a confirmatory), δ_eq_h3 1.5 (confirmatory), δ_p 0.075, W4 feasibility, D1 0.930,
  L2 0.997, M1 0.856 (strong form 0.606), and P(class E).
- **W1 P(R): 0.0 → 0.726.** h_hooked's rate is 0.094, just under the near_floor limit of 0.10, so W1 is NA in 27 % of
  simulated studies. **Caveat (freeze review):** that is understated. The simulator draws the rate with Qwen's spread
  (sd ≈ 0.011). Binomial noise at 3 / 32 gives P(rate > 0.10) = 0.374 with the rate fixed and 0.464 with it uncertain
  (Jeffreys Beta(3.5, 29.5)), at n = 93 retained items (n = 94: 0.387 / 0.471); the ranges are unions over n = 93 / 94. So W1 P(R) ≈ 0.53–0.63, and P(replicated) is somewhat below 0.936: ≈
  0.90–0.92 by rough linear interpolation, not by simulation. The simulator is in code_sha and is not changed.
- **P(verdict) replicated / partial / not**, at Llama's M̄ with fixed spread and k = 1: **0.801 / 0.198 / 0.001 →
  0.936 / 0.063 / 0.001.** The other cells are in the ADDENDUM.
- **Still not modelled:** the OTS promotion path. With the KL ratio at 0.993 and the hooked arm bitwise-equal to OTS,
  promotion through S2's KL criterion is no longer expected, but it is not simulated.

**Deviations and notes, all disclosed. None changes a rule, a threshold, an item or a cap.**
1. **GPU.** The re-screen ran on an H100 80 GB on a second RunPod account, because the first account's region would
   not start pods.
   - The H100 80 GB is permitted by audit B1, not DC7 (as first written): `launch/c1_lib.sh` line 15 and
     `pod/memory.py` line 11. The DC16 peak of 43.16 GB fits.
   - **Numerics.** `kl_g4/ots` (0.03434) was kept from the pilot on the RTX PRO 6000 (Blackwell). KL_G4(h_hooked)
     (0.03459) was recomputed on the H100. On the H100 the two arms are bitwise equal, so their 0.993 ratio is
     cross-run, cross-GPU numerical noise, not an arm difference.
1a. **Work-root move.** On 2026-11-06 the work root (the results trees, the exposure ledger and the items) was copied
    pod to pod, from account 1's volume <redacted-id> (US-NC-2) to account 2's volume <redacted-id> (US-NE-1).
    - Copy integrity: 79 files, identical sha manifest 771fcbdb.
    - **The authoritative work root and ledger are now <redacted-id>:/workspace/c1.** The <redacted-id> copy is retired and
      read-only, and must not be used for any further exposure.
    - The items were rebuilt from the frozen B1b-2 archive and verified against the committed manifest.
2. **pytest.** pytest 9.2's monkeypatch undo deletes an attribute it reached through the `LL` proxy (`_ActiveLlama`),
   which breaks later tests (`test_local_index_shards_must_all_be_pinned`, `test_pod_pin_and_tree_carry_the_profile`).
   - On the pod the CPU suite therefore ran with pytest pinned to 9.1.1.
   - The tests now patch `llama_profile.module()` directly, and `test_profile::test_no_test_monkeypatches_the_llama_proxy`
     guards against a relapse.
   - Verified here under pytest 9.2.0: the old tests fail and the new ones pass.
   - The pod may use either version from now on; 9.1.1 stays the tested pin.
3. **Threads.** On the 208-core pod the CPU suite needed `OMP_NUM_THREADS` / `MKL_NUM_THREADS` /
   `OPENBLAS_NUM_THREADS` = 8; without that cap it took hours. `check_code_c1.py` now sets 8 unless the variable is
   already set. It is outside `code_sha`, so `.dryrun_ok` at ccb888c2… still holds.
4. **Archiving.** The pre-DC16 `dryrun_report.json` was archived to `archive_pre_dc16/` on the pod before the fresh
   dry run, after audit R6's check correctly refused the stale tree.
5. **Not exported.** The re-screen's h_hooked m16 target and S_key are in `results_rs1/c1/state.json` but not in the
   numbers-only summary. The ADDENDUM marks them NOT AVAILABLE OFF-POD; the freeze review can ask for them.

**Next:** a fresh independent freeze review, then the tag `prereg-runC1`, then C1-M on `results_rs1`.

## DC19 (2026-11-06): the descriptive h_hooked bin top-up is cut (Chase), and the freeze-review fixes

**Chase's decision, confirmed by Chase 2026-11-06,** for 3Rs reasons. His words: "if it adds very little to the
experiment then cut it." The descriptive top-up of h_hooked's KL_G4 bin to 20 members (rev2.2 §13.7; DC3; first in the
cut order since DC9) is **cut for C1**.
- **Why it adds little.** It was descriptive only. The frozen label uses the frozen fill: the screen registered 18
  members; the frozen label uses the frozen fill (15–18 of the 18 screened members); `loo_bins` still checks it, and a LOO-fragile label will have no top-up comparison.
- **Status.** This is a post-screen, pre-freeze rule change, and it is disclosed as one. No primary or confirmatory
  cell changes: D1, L1, L2, W1–W4 and M1 do not read the top-up.
- **Exposure saved.** Up to 5 × 282 contexts / 5 × 1,128 branches. The signed caps are unchanged.
- **Code.**
  - `pod/cli.bin_topup` records `{"reason": "cut by DC19 (Chase 2026-11-06, 3Rs)", "final": True}` and returns: no
    search, no arm, no exposure (`TOPUP_CUT`).
  - `exposure.STAGES["C1-M-bintopup"]` is 0 / 0, so any reservation under it is a breach (fail closed).
  - The analysis's `topup_cell` reports `status: "not run (DC19)"`.
  - The cut order's item 2 is marked cut; X1 main is now the first item cut.
- **Tests.**
  - `test_pod_c1::test_c1m_never_reserves_the_cut_bin_topup`: C1-M never reserves under `C1-M-bintopup`, even with
    the stand-ins charged as if harmful, and no `tnull_` member exists.
  - `test_pod_c1::test_analysis_runs_on_the_dry_tree` checks the cell.
  - `test_exposure::test_bintopup_cut_and_no_desc078_stage` checks the 0 / 0 cap and the breach.
- **code_sha changes** (pod/cli.py, exposure.py and the analysis are in its scope), so a fresh benign dry run at the
  new code_sha was run on the pod before C1-M (done; see the DC19 addendum); the `.dryrun_ok` at ccb888c2… no longer
  matches. The new code_sha is
  in BUILD_NOTES §16 and ADDENDUM §6.

**Freeze-review fixes** (documentation; no rule changes):
- the `room_for` statement is corrected (DC18 strikethrough, ADDENDUM §5), and the expected final exposure is stated;
- the ADDENDUM's power-inputs sha is the rs1 file's (aa91a5b2…);
- the stale "screen findings" bullet is rewritten from the re-screen, with the pre-DC16 text kept and marked
  superseded;
- the W1-NA caveat is added (DC18; ADDENDUM power row and §3);
- §6 has placeholder rows for the pod-only re-screen values: state.json, h6_nulls.json and m16_h_hooked.jsonl sha256s,
  the m16 target and S_key. They are to be filled from the pod before the tag (filled; see the DC19 addendum);
- the work-root move and the GPU / numerics note are added (DC18);
- the tarball row is relabelled, the stale hooked-recipe line is annotated as pre-DC16, and the dry-run facts are
  tagged [RF].

**DC19 addendum (2026-11-06): the pod-only re-screen values, now in ADDENDUM §6 [RF].** The coordinator read these on
the pod from <redacted-id>:/workspace/c1/results_rs1, after the re-screen and before any C1-M step. They resolve DC18
deviation 5.

| value | |
|---|---|
| sha256 of `c1/state.json` | 9c10de88… |
| sha256 of `h6_nulls.json` | e48cdd72… |
| sha256 of `screen/m16_h_hooked.jsonl` | 47a8dc02… |
| m16_target_h_hooked | 0.10949 |
| s_key | 2.128 |

**The fresh dry run at code_sha 78b4d132…** [RF] (coordinator-read on the pod): ok = true at 2026-11-06T20:05:07Z, code_sha 78b4d13233cc16ab996a0bde57284d25c506f97dbb4be2660a4264b42c875da1 (repo 5d6a243), on the account-2 H100 pod; `.dryrun_ok` sha256 556ff5f280fbc2c9…; exposure counted 0 / 0; kill / resume ok (24 / 24 rows); bisection 8 iterations; fidelity gate pass with logits bitwise in the dry-run trees; `bin_topup` recorded as "cut by DC19 (Chase 2026-11-06, 3Rs)", final. Run with pytest 9.1.1 and thread caps 8; the old dry-run trees were archived to `archive_dc17_dryrun/` first.
