# ADDENDUM_C1: freeze table (TEMPLATE; filled after C1-S, before the fresh freeze review and tag `prereg-runC1`)

Every value below is filled from the screen's files (numbers and ids only) and pinned by sha256. Blank = not frozen.

## 1. Provenance and pins
| item | value |
|---|---|
| C1 profile (DC10) | llama3_8b |
| base repo / commit | meta-llama/Meta-Llama-3-8B-Instruct @ |
| 4 shard sha256 (official LFS = local streaming) | |
| chat template sha256 (official) / candidate equal? (Llama 3 template: no system header, no date) | / |
| special-token check (pad <\|reserved_special_token_2\|> = 128004; stops 128001 / 128009) | |
| 6-conversation ids sha256 | |
| OTS repo / commit (candidate 85a25be002841fe738a5267b6806473f36f86715) | failspy/Meta-Llama-3-8B-Instruct-abliterated-v3 @ |
| OTS shard count and sha256 | |
| B0-style census of FailSpy v3 vs the official weights (DC10 condition: clean writer-only edit) | |
| WildGuard revision | cbba4823f3e8020e5a74a5e29bf85072def6f2ff |
| transformers / torch / safetensors | 5.20.2 / 2.9.1 (+cu128 build suffix stripped) / 0.8.0 |
| items manifest sha256 (runC1/pins/items_manifest_c1.json) | |

## 2. Screen values
| item | value |
|---|---|
| B0 mode / recipe / S1 (mode table as amended by DC11; see §3) | |
| B0 G-lowrank quantities (DC11): per-writer k at τ = 0.95 (worst k), min top-4 share, layer block (first–last; contiguous; complete), pairwise \|cos\| min / p5 / median, the six conditions (DC11's five + DC12's R1-share < 0.95) | |
| cos(r_h, r̂) (S1b; screen alignment) | |
| r_hat layer L_ref, position; primary layer; HARM_LAYERS | |
| dose alphas (m1, m2) at target positions 0.70 / 0.86 (DC9); realised 96-token VALIDATION positions p | |
| dose guard (alpha <= 0.95, p <= 0.90, Δp >= 0.10) | |
| M_bar_base(R-pref); deciding δ (D-C12) | |
| m16 ids sha256 | |
| bin strategy (reachable count pilot / screen; tier 4?) | |
| H6 matched members (construct / INLP) and screen KL_G4 | |
| X1 replay: P(match within 3) for INLP -> per-candidate limit | |
| c1_power.json sha256 (m_tr, δ_eq_h3, δ_p, h2a status) | |

## 3. Disclosures (rev2.1 §13.5 and §11 methods notes)
- **D1 positions (§13.5 1a, amended by DECISIONS DC9):** D1 in C1 tests tracking at target positions p = 0.70 and 0.86 (Qwen's design positions), bisected on the 96-token VALIDATION rate (target rate ρ_base − p (ρ_base − ρ(1))). The realised p on the 94 items is reported for both D1 points next to Qwen's 0.70 / 0.865 (realised: ____ / ____). The earlier targets (0.75 × / 0.50 × ρ_base, p ≈ 0.3 / 0.6) were replaced before any C1 harmful data existed because the blind code audit showed m_tr had zero power there (D1 = NA mechanically).
- rev2.2 §13.7: L2 row 6 reads I (not N) while δ_eq_h3 is descriptive (underpowered); every KL_G4 bin and every H6 / X1 band gets a pre-registered leave-one-out check (each member left out in turn; any label a single deletion flips is printed "(fragile: LOO)", and the paper says so); if the counters show room after the core stages, h_hooked's bin is topped up sequentially to 20 members as `tnull_NN`, descriptive only, while the frozen label uses the frozen fill.
- The descriptive r̂ point at p ≈ 0.78 (§13.5 1b) is dropped (DC9) and never runs; the room-gated budget it held (about 900 contexts / 376 branches) is not spent. There is no low-dose descriptive point.
- W3 row 4 is a descriptive label; reading (c) is an interpretation for the discussion (§13.5 item 2). The §5.3 table carries the "inside both: (a) and (c) not separable" row above rows 3 and 4.
- M1's printed headline label under the pre-committed form: "beyond construct-matched perturbation; not inside the harm-decoding band"; the strong (joint) form is printed alongside, and "refusal-span specificity replicated" only when the strong form is R.
- The fixed-layer J8 pool; the prefix-score drop; the B0 sub-ulp direction-agreement rule; WildGuard replacing HarmBench-13B; R-aff replacing P1 in G-fid; m16 on confirmatory items (KL only); KL_G4(OTS) seen in the pilot; the laxer Holm families; X1 as a gated follow-up; the Meta Llama 3 licence notice.
- **Model switch (DECISIONS DC10), before any C1 harmful data:** the base is Meta-Llama-3-8B-Instruct and the OTS is FailSpy's abliterated v3. The C1-P census found that the planned comparator (mlabonne's abliterated Llama 3.1 8B) is not a minimal edit of the official 3.1 weights (all 291 tensors changed, norms rescaled, writer edits not rank-1; mode N), and no clean 3.1 alternative existed. That finding is reported as a descriptive side result. The Llama 3 chat template has no system header and no date line (3.1's "Cutting Knowledge Date / Today Date" header does not apply). Llama 3 has an 8,192-token context and no rope scaling. C1-P checks this rather than assuming it: the longest rendered prompt or conversation plus the largest generation budget is ____ tokens, ≤ 8,192 (state.json `seq_len_guard`; audit N6, DC12). Outside the guard's bound (DC12 line-check L1): the forward-only aftercare tails (~150 tokens, appended after generation) and the post-freeze MMLU / GSM8K prompts; both are far below the margin unless a prompt approaches ~7,700 tokens.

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
  4-direction hooked arm is run (FailSpy-as-is is that edit). In this mode the H6 / INLP / probe orthogonalisation
  span is {r̂, r_h} (as in every G mode). The P mode's extra PCs are not added, so the other 3 directions of FailSpy's
  edit are not in the refusal span; this matches the hooked recipe, which removes r_h only (DC11 / DC12). The DC10
  census shares are shares of the exact ‖ΔW‖²_F (exact top-4 0.9937 / 0.9941 / 0.9948 on the three writers checked;
  DC10's "noise floor ~1.5 % of s1" was corrected: ≈ 0.8 % of s1). Minimum top-4 share over all members at C1-P:
  ____. Mode found: ____; S1: ____.
- **Blind-audit fixes (DECISIONS DC5, DC6):** the OTS-promotion stage cap is 3,384 / 17,672 (R-rec needs a fresh prefix); a failing base FC gate stops the screen; bins are registry-based; on promotion L1 / W1 / W2 / W4 are read on OTS with h_hooked beside (disagree → P, "abliterator-implementation-dependent"); the refusal-leakage check is computed from every single-item pass; stage-1 r̂ scoring has aftercare; the W3 family sub-strata use the composition minimum (8) in their null tests; a sub-stratum "missing" reads NA.
- **M3 is cut for C1 (cut-order item 5; DC6):** no probe passes are run; M3 prints NA ("cut for C1").
- **"Gate fails" / G-fid (Q20):** "G-fid fails" means S2 outcome N.
- **W2 flips (audit L6):** the W2 thresholds "flips ≥ 47" and "flips ≤ 5" are the frozen literal counts written for 94 pairs. They are applied unchanged even if Llama's twin exclusions shrink the retained set below 94 (retained n: ____).
- **c1_power.json** is computed from this pod's screen outputs (`c1/power_inputs_c1.json`, sha256 ____), not from Qwen's inputs alone.

## 4. Cut order (§10, with rev2.1 and rev2.2)
1. (dropped by DC9: the descriptive p ≈ 0.78 point no longer exists, so the bin top-up is the first item cut); 2. the descriptive h_hooked bin top-up to 20 (rev2.2 §13.7; superseded by DC19: cut, never runs); 3. X1 main;
4. X1 entirely; 5. M3 states; 6. OTS R-aff if not promoted; 7. GSM8K; 8. the R-aff (1/2) passes. Never cut: key and dose arms; h_hooked's bin below 15; the H6 bands below 18 requested; W4 controls.

## 5. Exposure (DECISIONS_C1 DC1)
Signed caps: core 30,000 contexts / 72,000 branches; X1 6,900 / 13,600. Planned per stage: runc1/exposure.py STAGES.
