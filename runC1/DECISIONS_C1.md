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
  With the pooled resume allowance (1,000 / 850): **29,952 / 71,978**, within the signed core caps of 30,000 / 72,000.
  No trimming is needed. **The signed totals do not change.**
- **The OTS bin** runs exactly 15 nulls. A 16th–18th runs only if the promotion stage cap **and** the core headroom
  left after reserving the unused resume allowance admit it (`ExposureLedger.extra_admissible`); otherwise its
  fragility is disclosed (`ots_bin_fill.fragile`), as §5.1 says.
