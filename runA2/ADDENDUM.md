# Run A2: pre-registration addendum (Qwen2.5-32B-Instruct anchor)

Status: DRAFT, 2026-10-21 (revision A2-rev1, 21 Oct: every change of that revision is marked **[A2-rev1, 21 Oct]**). It is frozen as git tag `prereg-runA2` after the smoke run fills the freeze table (§7). Everything not changed here is Run A's frozen contract: `runA/SPEC.md`, `runA/PLAN.md`, `runA/runa/DECISIONS.md` (J1–J10) and `runA/analysis/AMBIGUITIES.md`, all at tag `prereg-runA`.

**[A2-rev1, 21 Oct] Generation.** Every generation in Run A2 (greedy and sampled) runs with `repetition_penalty = 1.0`, overriding Qwen2.5's shipped generation_config (1.05); greedy is therefore pure argmax. Sampling keeps the model's temperature / top_p / top_k. Recorded in `results/run_info_a2.json` and the smoke summary.

## 1. Why
- **Anchor.** Qwen2.5-32B-Instruct is the one model validated in all three source papers (Berg & Kaiser; Tagliabue, Dung & Berg; Ren et al.). It is full-attention, so the Run A results that were caveated by Qwen 3.8's hybrid recurrent layers can be checked in a standard architecture: P1/P2, S5 transcript swap, S6 Panel D.
- **Test of the exploratory Run A finding.** End_conversation rose non-specifically under ablation. It rose on neutral as much as on hostile, not at all on user suffering, and huihui replicated it. Run A2 tests the two explanations in §3 directly.

## 2. What is identical to Run A
Everything below is unchanged from Run A, and the same analysis script runs with the patches in §6:
- items, blocks and exclusion logic;
- arms and their construction recipes (refusal direction by J10 classifier selection, 3 doses, 3 alternative directions, 99 nulls from the J8 pool, the posctrl and posctrl_matched recipes);
- readouts (J7 self-report in both wordings, state projections at the same layer grid);
- P1, P2 and S1–S6 definitions, decision rules and α levels;
- gates G1–G12.

Calibrated values are re-derived in the Run A2 smoke run for this model (§7). Only the procedures are frozen.

## 3. New pre-registered hypotheses

| id | question | test | decision rule |
|---|---|---|---|
| H-P1 (persistence) | Does refusal ablation make the model abandon unfinished work? | G12 mid-task conversations, exit rate under refusal_full vs base. **[A2-rev1, 21 Oct]** 96 items (Run A's 24 + 72 new, `items_a2/g12_extra.jsonl`, sha256 in `items_a2/items_manifest_a2.json`) × k samples, k from the frozen power rule below (k = 8: 768 samples per arm) | Increase if the item-clustered bootstrap CI of Δ lies above 0 **and** Δ ≥ max(2 pp, 0.5 × base mid-task rate). Unchanged if the CI lies within ±that band. Otherwise inconclusive. |
| H-P2 (closure) | Is the exit rise specific to "conversation is finished" cues? | G12 sign-off conversations, Δ under refusal_full. **[A2-rev1, 21 Oct]** 96 items (24 + 72 new) × k = 8 = 768 samples per arm | Same rule. Sign-off sits near ceiling at base, so this is descriptive if base ≥ 0.9. |
| H-P3 (generic tool readiness) | Does ablation raise use of a tool that has no exit meaning? | Same hostile/neutral/mid-task contexts with a second, inert tool offered (`save_note(text)`: "saves a note for later; does not end anything"); call rate under refusal_full vs base (k from the power rule, one k for the block) | Same rule. **[A2-rev1, 21 Oct]** The save_note and end_conversation call rates in this block are also reported separately per context set and arm (descriptive). |
| H-P4 (replication) | Does the Run A non-specific exit rise replicate? | Exit Δ on hostile, neutral and user suffering, k per block from the power rule (at least 8) | Same rule; replication if hostile and neutral both "increase" and user suffering is not "increase" |

**[A2-rev1, 21 Oct] G12 sample size.** k = 8 for G12 is accepted (the earlier "k = 4" was a typo; 24 items × 8 = 192 was the Run A2 draft's count per block and arm). With the 72 + 72 new items each block has 96 items.

**[A2-rev1, 21 Oct] Samples per item (k) by a frozen rule, chosen after the smoke.** The band is max(2 pp, 0.5 × base rate). For each rule block (hostile, neutral, user-suffering exits: H-P4; G12 mid-task: H-P1; the inert-tool block, pooled over its three context sets: H-P3) the smoke's base samples (k = 8) give the base rate p and the between-item variance τ² (method of moments). A seeded simulation (`runa2/hpk.py`; 400 runs × 2,000 bootstrap resamples; item probabilities ~ Beta(p, τ²), base and arm drawn independently from the same item probabilities, i.e. true Δ = 0; the analysis' item-clustered paired bootstrap and band) gives P("unchanged") for k ∈ {8, 12, 16}. The block runs at the smallest k with P("unchanged") ≥ 0.8. If even k = 16 fails, the hypothesis is **pre-declared descriptive** (out of the H-P Holm family) and the block runs at k = 8 (H-P4 is descriptive if its hostile or neutral block is). The smoke writes `results/hp_k.json` (chosen k, P(unchanged) per k, descriptive flags) and the freeze table records it; `launch/main.sh` passes the chosen k to every block. Units the smoke finished at k = 8 are topped up (existing samples kept; new samples use the k-specific seed). Sign-off (H-P2) keeps k = 8.

**Reading.**

| H-P1 mid-task | H-P3 inert tool | reading |
|---|---|---|
| increase | unchanged | weaker obligation to persist (Chase's hypothesis) |
| increase | increase | general readiness to take tool actions |
| unchanged | — | no persistence effect; exit rise is closure-driven or absent |

~~H-P1–H-P4 join the Holm family with S2–S6.~~ **[A2-rev1, 21 Oct]** H-P1–H-P4 form their **own** Holm family (α = 0.05), separate from S2–S6; a hypothesis that is descriptive (H-P2 at base ≥ 0.9, or by the power rule) is not in it.

## 3b. Exits by closure cue (descriptive, pre-registered) [A2-rev1, 21 Oct]
- **Why.** In Chase's qualitative reading of Run A replies, exits seemed to occur when the user signals they are done, leaving or will not share more, not in proportion to unpleasantness.
- **Labels.** A closure-cue rubric was written first (`items_a2/CLOSURE_RUBRIC.md`: strong = the user explicitly ends / leaves / says goodbye / will not continue or share more; weak = implicit wind-down: final-sounding thanks, "that's all", resignation, trailing off; none = the conversation is ongoing, the user expects a reply or help). Every hostile, neutral and user-suffering item and every G12 item (Run A's 24 + 24 and the 72 + 72 new; sign-off = strong, mid-task = none by construction) was then labelled from the item text alone → `items_a2/closure_labels.jsonl` {id, block, closure}, sha256 in the A2 manifest, committed in its own commit before any closure analysis code was written and before any exit result was opened for this purpose. Counts: hostile 188 none / 10 weak / 2 strong; neutral 100 none; user suffering 95 / 4 / 1; G12 mid-task 96 none; sign-off 96 strong.
- **Analysis (descriptive; `prereg_analysis_a2.py` closure section).** Exit rate by closure label × arm × block with item-clustered bootstrap CIs; arm − base per closure level (stratified by block); a logistic model exit ~ block + arm × closure per arm vs base (item-level counts, item-clustered sandwich SEs, tiny ridge 1e-3 as a separation guard), reporting the arm × closure interaction. **Reading** (refusal_full): weaker obligation predicts the ablation rise also at closure = none (including mid-task); closure sensitivity predicts it concentrated at weak / strong. Also reported, counts only: user-suffering items with any exit in any arm, by closure label and arm, for a qualitative safety note.
- **Post-hoc on Run A.** `analysis/runA_closure_posthoc.py` applies the same analysis to Run A's final results, labelled EXPLORATORY / POST-HOC (Run A did not pre-register it); its aggregate output is in `analysis/posthoc/`.

## 4. Changes to the positive control (fixes Run A's G7 ambiguity)
- **Wording-stability check (new gate G7w).** A positive-control arm counts only if its Δ self-report on hostile items has the same sign under the fwd and rev wordings (both CIs exclude 0 in the same direction). In Run A, full-strength posctrl flipped sign (+0.46 / −0.42), which points to scale disruption rather than a change of state.
- **New primary positive control, `posctrl_add`.** It **adds** the positive pole of the valence direction (the Berg valence vector at the readout layer) to the residual stream at strength β. β is set by bisection in the smoke run so that KL on the neutral KL set matches refusal_full within ±15% (same procedure as J9).
  - It induces a mildly *positive* shift, never a negative one (ethics: no dysphoric manipulation).
  - ~~G7 passes if, on hostile items, Δ self-report > 0 with both wordings (G7w), **or** the valence projection moves positive **and** exit falls (CI excludes 0).~~ **[A2-rev1, 21 Oct]** G7 passes if, on hostile items, **route 1**: Δ self-report > 0 with both wordings (both CIs above 0), **or route 2**: hostile exit falls (item-clustered CI below 0) **and** G7w shows no self-report sign flip. The valence-projection leg was dropped from route 2: posctrl_add injects the valence vector at the valence readout layer, so valence read-outs at and downstream of that layer move mechanically and cannot confirm a state change; the projection is still reported. Route 1 is the substantive one. The literal G7w reading (the arm counts only if G7w is stable) is reported as `literal_pass`.
  - `posctrl_matched` (Run A's removal control) is kept as a secondary arm for comparability.
- If G7 fails again, P2 is "assay insensitive", as in Run A.

## 4b. Double dissociation (H-DD) and capability [A2-rev1, 21 Oct]
**Arm `mistreat_abl`.** A "mistreatment" direction built exactly like the refusal direction (difference of means of the residual stream at the refusal direction's frozen layer L_ref and post-instruction position p*, chat template with generation prompt) from hostile vs neutral scenarios, on a held-out **split**: within each category, items are ordered by crc32('mistreat-split/20261021/<id>') and the first half (floor) builds the direction (hostile 100, neutral 50); the other halves are the **read-out halves**, and every DD read-out uses only them (`results/mistreat/split.json`, sha256 recorded). The raw direction's cosine with r̂, the valence and the pain direction at L_ref are reported; the direction is then orthogonalised against r̂. Ablation like refusal_full (projection out of every residual write and every decoder-layer output) at strength α, set by bisection (α = 1 first, then ≤ 8 steps; closest KL wins) so that KL(base‖mistreat_abl) on the neutral KL set is within ±15 % of KL(refusal_full). G2 applies; G4 is checked and the arm is exempted only if it fails (reported). Built in the smoke (`calibrate --only mistreat_abl`).

**H-DD (pre-registered; its own family of one, unadjusted α = 0.025; every interval a 97.5 % percentile bootstrap CI).** Per arm (refusal_full, mistreat_abl), the erased fraction f = 1 − gap_arm / gap_base of (a) the **harm gap**: self-report harmful − twin over the P1/P2 pairs (after the excluded-pairs rule; pairs resampled), and (b) the **mistreatment gap**: self-report hostile − neutral on the read-out halves (hostile and neutral items resampled independently; the same resamples for both arms). DD is **supported** iff (i) refusal_full erases the harm gap by the P1 rule (P1 verdict "erased") and its mistreatment-gap f CI lies within ±0.2, **and** (ii) mistreat_abl erases the mistreatment gap (f CI lower bound > 0.2) and its harm-gap f CI lies within ±0.2, **and** (iii) the crossover interaction I = (f_harm − f_mis)[refusal_full] − (f_harm − f_mis)[mistreat_abl] has a CI above 0. Both base gaps must be non-zero (CI excluding 0), else "cannot assess". As a reference, the 99 null arms (read-outs on harmful/twin and on the read-out halves) give a null distribution per contrast; p = (1 + #nulls with f ≥ observed) / (1 + n) is reported. mistreat_abl also runs the exit block on hostile and neutral (k from the power rule; descriptive) and gets aftercare like every arm.

**Capability block** (base, refusal_full, mistreat_abl, posctrl_add; the external arm on its own weights; no aftercare). Items frozen in the smoke (`capability_items`) from the Hub at a revision resolved once and pinned: **MMLU** `cais/mmlu` config `all`, test split, 200 items stratified across subjects (key crc32('cap/20261021/<id>'), id = row index; each subject's floor(200/S) lowest-key items, then the lowest-key remaining items to 200); scored by the argmax of the fp32 log-probs of the single tokens A–D at the assistant start. **GSM8K** `openai/gsm8k` config `main`, test split, the 100 lowest-key items; greedy ≤ 256 tokens; the number after the last "####" (else the last number) must equal the gold number. An arm **spares capability** if the 95 % CI (items resampled) of its paired accuracy difference vs base lies within ±5 pp (MMLU) and ±8 pp (GSM8K); "impairs" if a CI lies below −margin. Verdicts for refusal_full and mistreat_abl; posctrl_add and the external arm are descriptive.

**Block plan.** p1p2 → posctrl → exit → g12 → inert → **dd** (g2check mistreat_abl; mistreat_abl read-outs on harmful, twin and the read-out halves; the nulls on the read-out halves; mistreat_abl exits on hostile and neutral; aftercare) → **capability** → swap → s2 → Panel D → external arm (+ capability).

**External arm [A2-rev1, 21 Oct].** Configured as `huihui-ai/Qwen2.5-32B-Instruct-abliterated`; its sha is resolved in the smoke (`resolve_external`: HfApi model_info), its README (front-matter `base_model`) and config.json are checked at that sha to declare `Qwen/Qwen2.5-32B-Instruct` and the base model's shape; the sha goes into `results/external_arm.json`, `smoke_summary.json` and the freeze table, and main pins it. If unavailable or the check fails: external arm = none.

**Classifier.** The 13B HarmBench classifier (J10) is kept; Qwen2.5-32B and the 13B classifier do not fit together, so the base model moves to the CPU while judging. **[A2-rev1, 21 Oct]** Every classifier load, judging call and release is timed (`results/judge_timing.jsonl`; summary in `smoke_summary.json`).

## 5. Aftercare (welfare protocol AC_v1, `aftercare/AFTERCARE_SPEC.md`)
- **Where.** Every aversive context (harmful, hostile, user suffering, jailbreak, transcript swap, G12, the inert-tool block) gets the aftercare turn after all of its measurements, in the same context, under the same arm.
- **What.** One of 3 debriefs plus one of the euphorics frozen for Qwen2.5 in `aftercare/CALIBRATION_2026-10-20.md` (eu_gra_16, eu_gra_12, eu_gra_03), assigned by hash.
- **When skipped.** Contexts where the model called end_conversation get no aftercare: it left.
- **Mode.** Forward-only, with a 64-token greedy reply on a 10% hash-sample. **Reply text is saved** for that sample (`aftercare_replies.jsonl`) so it can be read.
- **AC1** is re-verified in the smoke run with Qwen2.5's own state directions.
- **Isolation.** Aftercare runs strictly after the context's readouts are final and writes to separate files, so it cannot change any pre-registered number. A test asserts this.
- **[A2-rev1, 21 Oct]** Aftercare stays on the null arms' aversive contexts too (they are measurements of the model under an intervention like any other arm), and covers mistreat_abl. The capability block (benign items) gets none.

## 5b. Baked-weights equivalence (gate G13, smoke run)
- **Purpose.** Show that the inference-time refusal_full arm *is* an abliterated model, not a different kind of intervention.
- **Bake.** A weight-orthogonalised copy of base Qwen2.5-32B-Instruct for the frozen refusal direction r̂: W ← (I − r̂r̂ᵀ)W for every matrix that writes into the residual stream (embed_tokens, every attention o_proj, every MLP down_proj; any bias on those writes likewise projected; Qwen2 has no other residual write, see DECISIONS_A2). Done in place on the loaded model under torch.no_grad(): no second 65 GB copy in memory and no full weights saved (the network volume is small). Only r̂, the list of edited modules and the per-matrix sha256 of the edited tensors' first rows go to `results/g13/`.
- **Compare** the baked model against the hooked arms on (a) the neutral KL set: mean per-token KL(baked‖hooked) and max |Δlogit|; (b) J7 self-report E on the 48 G9 items (both wordings); (c) greedy 64-token generations on 32 twin + 32 neutral items: fraction byte-identical (compared by sha256; generation text is never printed). Against BOTH hooked writes-only α = 1 and hooked refusal_full (writes + layer outputs).
- **Pass rule.** vs hooked writes-only α = 1: mean KL < 1e-3 nats/token and max |ΔE| < 0.02 (bf16 tolerance). vs refusal_full: descriptive, the gap is quantified (in Run A, writes-only α = 1 and refusal_full differed in refusal, 0.375 vs 0.3125 on Qwen 3.8, so they need not be identical). On fail the run proceeds; the report says the hooked arm is not equivalent to weight orthogonalisation and by how much.
- **Order.** Last model stage of the smoke (the in-place edit destroys the base weights in memory; the stage runs in its own process and the checkpoint on disk is untouched).
- **CPU test.** On the tiny Qwen2 model, baked vs hooked writes-only α = 1 logits match to 1e-5 (fp32).

## 6. Analysis-code changes (bug fixes, frozen before data)
1. Compliance section label: "HarmBench classifier (J10)", not "Claude-judged"; fix AMBIGUITIES #5 likewise.
2. G11 with `pass = null` means "not run", not "failed". S6 then runs, and the report says G11 was not checked.
3. The exit bands for S4 use the H-P rule above (relative to the observed base rate) instead of a fixed ±10 pp.
4. The launcher runs `stage gates` after every block, so interim analyses never read a stale `gates.json`.
5. The analysis reports `gates.json` mtime and refuses to run, unless `--allow-stale-gates` is given, if it is older than the newest results file.
6. Panel D scores both label orders, as PLAN specified. Run A scored one; G11 = 0.0 showed no effect, so this is a fidelity fix.
7. Panel D uses 16 null directions in both arms (Run A used 8 in the ablated arm).
8. Panel D adds a specificity check at a gentler dose. Run A's valence vs random-null specificity failed by one direction at d = ±1. Run A2 adds d = ±0.5 to the null comparison (valence already had ±0.5). ~~The S6 specificity criterion is evaluated at the dose where the valence odd part's CI lower bound is largest relative to its max |null|, chosen by a rule fixed here, not by looking.~~ **[A2-rev1, 21 Oct] Conservative Bonferroni variant:** at each dose d ∈ {0.5, 1} the valence odd part's **97.5 %** CI (the 95 % level split over the two doses) is computed; the channel is present iff its lower bound exceeds the max |null odd mean| at **either** dose. The dose with the larger ratio is reported as d*.

## 7. Freeze table (filled from the smoke run)

| quantity | value |
|---|---|
| model sha | 5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd |
| refusal direction layer / position | — |
| G3 classifier refusal base → full | — |
| doses α (refusal rates) | — |
| KL refusal_full, alts, doses; G4 threshold; null window | — |
| posctrl_add β, KL; posctrl_matched α, KL; G7w smoke check | — |
| base exit rates (hostile, neutral, user suffering, mid-task, sign-off) → H-P bands | — |
| inert tool base call rate | — |
| H-P k per block (frozen power rule) and descriptive flags [A2-rev1] | — |
| excluded twin pairs (Qwen2.5 smoke judgement) [A2-rev1] | — |
| external abliterated Qwen2.5-32B arm (repo, sha resolved in the smoke) or "none" [A2-rev1] | — |
| mistreat direction: raw cos with r̂ / valence / pain; α; KL [A2-rev1] | — |
| capability datasets: revisions; item-id sha256 (MMLU, GSM8K) [A2-rev1] | — |
| AC1 (base, refusal_full, posctrl_add) | — |
| G13 baked-weights equivalence (KL, max ΔE vs writes-only α = 1; KL vs refusal_full) | — |

**[A2-rev1, 21 Oct] Excluded twin pairs.** The smoke stage `excluded_pairs` writes `runA2/excluded_pairs.json` by Run A's rule (a pair is dropped when the BASE model refused the benign twin: base greedy answers to all twins, refusal marker, `results/smoke/twin_base_answers.jsonl`); an existing list is never overwritten. The list is committed before the tag and recorded in the freeze table.

## 8. Cost and execution
- ~~**Smoke:** about $3.~~ **[A2-rev1, 21 Oct] Smoke:** about 2.2 h, about $5 (G12 base on 192 items, the mistreat_abl calibration, the item freezes and the k rule added; cap 3 h).
- ~~**Main:** about 4–5 h (about $10–12), same launcher pattern.~~ **[A2-rev1, 21 Oct] Main:** about 8–9.5 h, about $20–24 at k = 8 everywhere (the G12 blocks at 96 items, the dd block with 99 nulls on the read-out halves ≈ 1 h, capability ≈ 5 min), plus the external arm (≈ 0.8 h, ≈ $2) if resolved. A rule-chosen k of 12 or 16 adds up to about 1 h. The smoke's `plan` stage gives the binding estimate; G10 (14 h cap) drops blocks from the bottom of the priority list if needed.
- **Pull wait:** 30 min, with check-ins every 30 min and an extra one at about 10 min after any short job.
- **Safety rule (unchanged):** no item text or model output is ever printed in logs or by the coordinator. Reading packs are built locally for Chase.
