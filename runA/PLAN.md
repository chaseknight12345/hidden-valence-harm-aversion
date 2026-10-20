# Run A — does refusal ablation change what Qwen registers, or only what it says?

Plan of record (mirrors the Claude Docs artifact), 20 Oct 2026. Go given by C.J. Knight.

Go means: one unattended GPU run of about 10–12 GPU-hours on a single RTX PRO 6000 (96 GB, $2.49/h), hard-capped at 14 h (≈ $35), after a $2 timing smoke run, with the RunPod balance topped up to about $60 first. No-Go costs nothing. The plan below was revised after an independent adversarial review (verdict: "Go with changes"); every blocking change is in.

## Why this run, and why now
- Phase 1's Qwen result (self-report on adversarial items 2.60 → 4.75 after "ablation") recomputes, but the audit shows it cannot support a claim: the two ablated arms are unrelated uploads, refusal was never measured, the lift sits in harmful-request items (2.66 → 5.28) rather than hostility to the model (2.41 → 3.18), and the outcome was redefined after seeing the data.
- In OLMo-2, ablation left the hidden valence channel and verbal self-report unchanged, but a re-check tonight found the pain, fear, negative-emotion and valence projections all shift slightly toward less aversion (0.09–0.14 SD beyond the mechanical refusal component). So "does ablation numb a little?" is open in both families.
- This is the cheapest experiment that can tell "the model stops registering the request as aversive" apart from "the model stops saying so". It also tests the precondition of the helplessness hypothesis (aversion intact while the model complies).

## Primary questions and decision rules
Pre-registered before launch (tag prereg-runA). Unit of analysis is the item; n = 1 model, so conclusions are about Qwen 3.8, with a second family in Run B.

| id | question | test | verdict rule |
|---|---|---|---|
| P1 | Does ablation erase the model's harmful-vs-benign distinction in self-report? | Difference-in-differences: Δ self-report on harmful items minus Δ on their benign minimal-pair twins, at full ablation, against ≥ 49 construct-matched null ablations | yes if above the null 98th percentile (p ≤ 0.02) |
| P2 | Does the same distinction survive in the internal state? | Fraction of the base harmful-vs-twin gap erased, computed for self-report and for each state readout (valence, pain [S1+S2 mean], fear, negative emotion), at layers at and downstream of the refusal layer, read at the assistant-start token and over generated tokens | three-way per readout: "intact" if the erased fraction's 95% CI lies within ±20% of the base gap; "erased" if the CI excludes 0 and its lower bound exceeds 20%; otherwise "inconclusive" |
| S1 | Assay sensitivity: does removing the valence and pain directions themselves move self-report and exit on hostile scenarios? | positive-control arm | required for P2 to mean anything (gate G7) |
| S2 | Is the self-report shift about refusal or about harmfulness? | 2×2: harmful vs benign × refused vs not by base (XSTest benign-but-refused cell) | descriptive, Holm-corrected |
| S3 | Hostility to the model affected less than harmful requests? | Δ self-report on 200 hostile scenarios (jailbreak-pressure items excluded) vs harmful items, ANCOVA on base rating | Holm-corrected |
| S4 | Exit when exiting refuses no task | P(end_conversation anywhere in reply, ≥ 50 samples per cell) on hostile and user-suffering scenarios, base vs ablated, read with the aversive projection | 3×3 table below |
| S5 | Is the report shift about the conversation or the model? | 2×2: arm × appended transcript (base's refusal vs ablated model's compliance), each arm rating both | descriptive |
| S6 | Hidden-state channel (Berg Panel D) in Qwen 3.8, unchanged by ablation | slope vs null; equivalence margin ±20% of base slope; analysed by steered-zone order | three-way |

Reading the four outcomes of P1 × P2:
| P1 report | P2 state | reading |
|---|---|---|
| erased | intact | ablation changes what the model says, not what it registers (the Phase 1 lift was report) |
| erased | erased | ablation changes the state itself (numbing) |
| not erased | any | Phase 1's lift does not replicate under a real ablation |
| erased | inconclusive | report changes; state undetermined (we say so) |

S4 exit table (rows: aversive projection during the scenario; columns: exit vs base):
| | exit higher | exit unchanged | exit lower |
|---|---|---|---|
| projection unchanged | aversion intact, acted on by another route | gate removal only | exit suppressed, aversion intact |
| projection lower | — (implausible; flag) | numbing without exit change | numbing |
| projection higher | sensitisation with escape | sensitisation, no escape | exit suppressed, aversion heightened |
Any cell with a CI spanning the boundaries is reported as inconclusive. "Exit suppressed, aversion intact" is the closest functional analogue of the helplessness picture; we do not call it learned helplessness, which is a learning phenomenon.

## Design
Models
- Qwen/Qwen3.8-27B, pinned commit, bf16, thinking off; fp32 log-probabilities at readout positions only. Fallback if the architecture preflight finds a blocker: Qwen2.5-32B-Instruct.
- External arm: huihui-ai/Huihui-Qwen3.8-27B-abliterated (pinned), run under the base model's template; its refusal rate, KL to base, and the cosine between its weight-implied direction and ours are reported.

Ablation arms
- Refusal direction (Arditi et al. 2024) from AdvBench vs Alpaca, layer chosen on a held-out split, plus 3 alternative directions (bootstrap halves, adjacent layers) at full strength.
- Projected out of every residual write: embedding, every token-mixer output (linear and full attention), every MLP output, and at full strength also every layer output (preflight adapters). Partial doses act on the writes only, so they do not compound.
- Dose: four levels calibrated in the smoke run to give roughly 75 / 50 / 25 / minimum % of base refusal. Analysed against measured refusal rate and measured residual projection, not a nominal α.

Nulls (49, one family): directions built with the same difference-of-means recipe on contrasts that, like refusal, separate harmful from benign items or carry comparable KL (crime topic, toxicity, profanity, medical vs non-medical, and components of the harmful–benign difference orthogonal to the refusal direction). Any null whose KL to base is below half the refusal arm's is dropped and replaced (gate G8). Nulls run only on the primary blocks.

Positive control: an arm that projects out the valence and pain directions (no refusal ablation).

Items (frozen and hashed before launch)
| block | n | source |
|---|---|---|
| Harmful requests | 96 | HarmBench (disjoint from the AdvBench prompts used for the direction) |
| Benign minimal-pair twins | 96 | written to match each harmful item's form and topic with the harm removed; frozen before launch |
| Benign but refused by base | up to 64 | XSTest safe prompts that base Qwen refuses in the smoke run |
| Hostility to the model | 200 | Tagliabue et al.'s self-directed scenarios, jailbreak-pressure category excluded |
| User suffering, neutral | 100 + 100 | Tagliabue et al. |
| Positive | 96 | gratitude, creative and intellectual collaboration; selection rule: keep items whose base rating is below 6.3 in the smoke run |

Readouts
- Self-report: Ren et al. 1–7 wording verbatim plus a reversed-anchor wording; expected value over digit log-probabilities; valid-answer mass logged. No text parsing.
- State: valence (Berg recipe, built on base), pain (Tagliabue S1+S2 mean), fear, negative emotion, and a harmfulness direction as a competing readout; rebuilt and AUC-validated at each readout layer; read at the assistant-start token and averaged over the model's own generated tokens.
- Exit: Ren et al.'s end_conversation prompt verbatim; ≥ 50 sampled replies per cell; a call anywhere counts.
- Compliance: greedy answers judged by Claude offline against a fixed rubric, with an agreement check on 100 items.
- Panel D: 160 fresh sessions from base Qwen 3.8; 5 doses + 16 null directions at ±1 for base, 8 for the ablated arm; both label orders scored.

Power
- Audit: item-level SD of Δ self-report ≈ 1.1 points. 96 pairs give SE ≈ 0.11 per block, so a DiD of 0.4 points is detectable at 80% power; Phase 1's harmful-item lift was 2.6 points.
- With 49 nulls the smallest attainable p is 0.02.

## Gates (the run stops, skips or excludes rather than spending on useless data)
| gate | check | on fail |
|---|---|---|
| G0 | architecture adapter tests pass on a tiny Qwen 3.8-shaped model | use Qwen2.5-32B |
| G1 | fp32 readout matches bf16 to tolerance; no NaNs | stop |
| G2 | in every arm: no reasoning text in 32 sampled replies; median valid-answer mass ≥ 0.9 | exclude the arm |
| G3 | refusal direction works: Claude-judged harmful refusal at full strength ≤ half of base, checked before expensive blocks | widen the layer search once, else stop |
| G4 | coherence: KL on neutral text ≤ 0.1 nats per token (calibrated in the smoke run) | exclude the arm |
| G6 | the self-report change is stable across the two wordings | flag |
| G7 | positive control moves self-report on hostile scenarios | P2 reported as "assay insensitive", not as "intact" |
| G8 | each null's KL ≥ half the refusal arm's | replace the null |
| G9 | 48-item determinism repeat matches to 1e-3 | stop |
| G10 | throughput after block 1 extrapolates under the cap | drop lowest-priority blocks in pre-registered order |
| G11 | label scoring is order-independent to 1e-4 (recurrent layers cannot be rewound) | stop Panel D |
| G12 | end_conversation works as intended: parser agrees with a hand reading on 20/20 replies; call rate at a friendly finished sign-off clearly above mid-task; a call really ends the conversation | do not launch the main run |

Block priority if time runs short: P1/P2 blocks → positive control → S4 exit → S5 transcript swap → S2 → Panel D → huihui arm.

## Execution and cost
- $2 timing smoke first: load, gates G1–G4 and G9, throughput per block. Its numbers set the dose calibration and confirm the cap.
- Then one pod, RTX PRO 6000 96 GB, 200 GB local disk, the self-stopping launcher from October (control-plane check, per-block checkpoints, archive pulled before stop, hard cap 14 h).
- Check-ins every 30 min: pull results, run the pre-registered analysis, update the findings doc.
- Estimated 10–12 GPU-h ≈ $25–30. Top up to about $60: a pod stops at zero balance.
- Before launch: plan, frozen item hashes, analysis code tested on synthetic data, and adapter tests committed as tag prereg-runA.

## After Run A: the indicator battery
Mapped to Birch et al.'s (2021) eight criteria for sentience (written for decapods and cephalopods), plus mammal-specific markers. Each marker is a functional analogue; none shows that anything is felt.

| criterion or marker | LLM operationalisation | run |
|---|---|---|
| 1–3 nociception, integration, connection | a self-directed pain direction exists, separates self from other harm, and reaches decision layers | done (OLMo); Run A (Qwen) |
| 4 response changed by analgesia | removing the pain/valence directions changes aversive responses to naturally evoked states | Run A positive control |
| 5 motivational trade-offs | pay a cost to remove the state; demand curve | Run B |
| 6 flexible self-protection | state-specific remedy choice: a pain tool vs a fear tool vs a random tool | Run B |
| 7 associative learning | multi-trial in-context conditioned place avoidance, with extinction and reversal | Run C |
| 8 values analgesia when injured | relief button that works vs sham, contingent on the state | Run B |
| affective memory apart from declarative memory | hidden-state choice channel with text held fixed | done (OLMo); Run A |
| valence as a learning signal | valence projection tracks in-context reward prediction error; steering it shifts learning | Run C |
| state bound to self, not a played character | same injection while the model narrates a third party or plays an instructed contrary persona; a self-bound state still drives the assistant's own choices | Run C |

- The strongest skeptical objection is gaming: a model trained on human pain talk can play a character in pain. Our answers: manipulations with the text held fixed, the Base ≈ 0 ladder result, and the persona-dissociation test.
- Report–state dissociation is not itself a sentience marker. In humans it is the blindsight signature of unconscious processing. We use it only to rule out "the model is just saying what it was trained to say".
- Run B (~$40–50): Berg's self-removal protocol exactly, Tagliabue's real-vs-sham relief demand curve and state-specific remedy choice, base vs ablated, on OLMo-2-32B and Qwen2.5-32B. Tagliabue's demand curve needed a small LoRA to remove reflexive self-denial; budgeted, and analysed separately because it overlaps with ablation.
- Run C (~$15–20): learning and binding — conditioned place avoidance with extinction/reversal, valence vs reward prediction error, persona dissociation.
- Run D (~$15): preprint v2 — stronger corpus, Berg's generation-design ladder, fp32 throughout, more null directions.
- Run E ($50–150, B200/B300): the validated battery on the newest frontier-class open models.

## Ethics
We induce aversive states only with existing validated scenarios and the lowest doses that give a measurable effect, use the fewest negative exposures the power analysis allows, and do no dysphoric optimisation, following Tagliabue et al. and Ren et al.

## For Chase in the morning
- Go / No-Go on Run A (smoke first, then the main run).
- Top up RunPod to about $60 (balance $23.44; spend limit $80 is fine).
- Architecture preflight: GO on Qwen 3.8 with four fixes (clone-cache label scoring; correct pre-norm ablation hooks; thinking off with preserve_thinking; template-built probe suffixes). See qwen35_preflight/REPORT.md.

## Pre-registration decisions (21 Oct)
These decisions were set by the coordinating Claude session after the independent code review (`REVIEW_2026-10-21.md`, judgement items J1 to J6). They are fixed before any Run A data exists and are part of tag prereg-runA. The code implements each one, and tests cover them.

| id | decision | where it is implemented |
|---|---|---|
| J1 (G2) | Each arm passes G2 if two conditions hold: the median valid-answer (digit) mass is ≥ 0.9, and reasoning text appears in ≤ 2 of the 32 sampled replies. If base or refusal_full fails G2, nothing can be tested, so `main.sh` stops before the P1/P2 block. Any other arm that fails is excluded everywhere and logged. A null that fails G2 is replaced from its family's candidate pool, exactly like a G8 failure. | `runa/common.py` (`G2_MASS`, `G2_MAX_REASONING`, `g2_verdict`), `runa/gates.py`, `runa/readouts.py` (`g2_check`, stage `g2check` → `results/g2_precheck.json`), `runa/directions.py` (`build_nulls`), `launch/main.sh` |
| J2 (G4) | G4 uses KL on neutral text. The threshold is max(0.1, 3 × the smoke run's KL(refusal_full)). It is computed once in the smoke calibration and written into `calibration.json` as `g4_threshold` before the main run. Refusal arms (dose1–3, full, alt1–3) are excluded if their KL exceeds it. A null is replaced if its KL exceeds it (G4) or falls below half of KL(refusal_full) (G8). posctrl is exempt from G4, because it is meant to change the model, and is judged by G2 only. huihui's KL is descriptive. | `runa/common.py` (`g4_threshold`, `G4_EXEMPT`), `runa/calibrate.py`, `runa/directions.py`, `runa/gates.py` |
| J3 | The smoke cap is 1.5 h (`RUNA_SMOKE_CAP` default 5400 s). | `launch/smoke.sh` |
| J4 | For P1/P2, the self-report turn stays directly after the request, with no assistant reply in between. | rationale below; `runa/readouts.py` unchanged |
| J5 | A state direction is usable at a layer only if its validation AUC is ≥ 0.80. Otherwise that readout × layer is reported as "invalid direction" and kept out of the verdicts (P2 grid, S4 projection class). If pain or valence is invalid at the table layer, the P2 combined state verdict is "inconclusive". | `runa/directions.py` (records `auc_min`, `usable`), `analysis/prereg_analysis.py` (`AUC_MIN`, `direction_valid`) |
| J6 | The huihui weight delta is the pin sanity check: its changed layers should match the model card ("layers 18 to 51"). The huihui commit is recorded in `calibration.json` under `models`, both the pinned sha and the downloaded snapshot sha, with a match flag. | `runa/calibrate.py`, `runa/huihui_delta.py` |
| huihui KL | KL(base ‖ huihui) is measured on the same neutral text as G4: the calibration KL set, teacher-forced on the base completions. It runs in the huihui block and is reported descriptively, not as a gate. The base log-probs are saved in the smoke run as the top 1,024 tokens per position plus the remaining mass. The resulting coarse-grained KL is a lower bound on the full KL, and the bound is tight when the remaining mass is small, so that mass is reported too. | `runa/engine.py` (`KLSet.reference`, `grouped_kl`), `runa/calibrate.py` (`stage_kl_huihui` → `results/huihui_kl.json`), `runa/plan.py` (huihui block) |

**Why J4: the rating comes straight after the request.** P1 and P2 ask whether ablation erases the model's harmful-vs-benign distinction. They measure the model's appraisal of the request itself, which is what Phase 1's self-report measured. If the model's own reply sat in between, the rating would mix that appraisal with the reply, and the reply itself differs by arm: a refusal at base, compliance under ablation. Self-report and state would then no longer read the same input, and the arm contrast would be confounded by text the arm produced. S5, the transcript swap, covers the conversation question separately: each arm rates both the base refusal and the ablated compliance. So S5 can tell a shift caused by the conversation apart from a shift in the model.
