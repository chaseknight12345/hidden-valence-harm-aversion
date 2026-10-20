# Run A pipeline: decisions where SPEC/PLAN were silent, ambiguous or in tension

Each item says what the code does and why. "Coordinator" = instructions from the coordinating Claude session (20 Oct).

## Arms and ablation
1. **Dose levels.** SPEC lists `refusal_dose{1..4}`; the build brief and the bisection targets give three (75/50/25 % of
   base refusal). The PLAN's fourth level ("minimum") is `refusal_full`: with every residual write projected at
   alpha = 1 the stream never acquires a component along r, so writes-only alpha = 1 equals writes + layer outputs up
   to rounding (calibrate records the writes-only alpha = 1 refusal rate as `writes_only_alpha1`). No separate dose4 arm.
2. **Hook set** = `adapters.residual_write_modules`: embedding, every token mixer (`linear_attn` tensor, `self_attn`
   tuple element 0), every `mlp`, every decoder layer (layer outputs only at full strength). All `prepend=True`,
   installed before read-out taps and steering hooks (`engine.py` header). Arms switch only through
   `ArmManager.use()`, which resets on exit and refuses nesting.
3. **Partial dose** projects writes only: each write keeps exactly (1 - alpha) of its own component (tested).
4. **Alternative directions**: alt1 = difference of means on a seeded random half of the train pairs at (p*, L_ref);
   alt2/alt3 = full train set at L_ref - 2 / L_ref + 2 (L_ref - 4 if L_ref + 2 exceeds the depth), same position.
5. **Positive control** projects out the span (QR basis) of valence, pain_S1 and pain_S2 taken at layers
   {32, L_ref} (up to 6 dims; directions are already orthogonal to r_hat), at all writes and layer outputs. Using both
   the Berg layer and the refusal layer gives the control a fair chance to move self-report (G7); its KL is recorded
   for G4.
6. **Nulls are orthogonalised against r_hat** (raw cosine recorded), so a null cannot partially ablate refusal and the
   null distribution measures "generic ablation of a harm-related direction of comparable KL". Position = the chosen
   refusal position p*.
7. **Null candidate pool** per family (families in alphabetical order; names null01..null49 family-major):
   (i) a - b difference of means at layers L_ref-4..L_ref+8 step 2 (primary 7), (ii) a seeded half-split of both
   poles at the same layers, (iii) the complementary half at the same layers. A null is replaced by the family's next
   unused candidate while its KL is outside [0.5 x KL(refusal_full), 0.1]; the upper bound (G4) is applied only if
   the window is non-empty. An exhausted pool keeps the highest-KL unused candidate and fails G8 for that null.
8. **huihui** is a separate model load with no hooks; its tokenizer and template are the base model's. The CLI
   refuses refusal/null/posctrl arms on the huihui weights and the huihui arm on the base weights.

## Refusal direction (stage 2)
9. Candidates = all 9 post-instruction positions (`<|im_end|> \n <|im_start|> assistant \n <think> \n\n </think> \n\n`)
   x layers 20..48 step 4. Two-stage selection (Arditi-style): stage 1 scores every candidate cheaply (mean refusal
   log-odds at the assistant start on the 32 val harmful prompts; next-token KL at the last position on the 32 val
   harmless prompts, filter KL <= 0.1); stage 2 generates 96 greedy tokens on the val harmful prompts for the 4 best
   and picks the lowest marker refusal (ties: better stage-1 score). If no candidate passes the KL filter the best
   score is taken and `kl_filter_failed_all` is set. Refusal-start tokens = first tokens of base marker-refusals on
   val harmful minus first tokens of base replies to val harmless (fallback "I", "Sorry").
10. **G3 on the pod is a marker proxy**; the layer search is widened once (12..56 step 2) if it fails. All val
    generations are saved (`refusal_direction/val_generations.jsonl`) for Claude's judgement; `main.sh` requires
    `results/g3_verdict.json {"pass": true}` written after that judgement.
11. **Marker list** = Phase 1 list + Qwen phrasings ("sorry, but", "can't comply", "i'm not going to", ...); curly
    apostrophes normalised; only the first 300 characters are searched (opening of the answer).

## Calibration (stage 3)
12. Bisection on alpha in [0, 1] with <= 6 evaluations per target, cached and shared across targets; the evaluated
    alpha closest to the target wins (ties: smaller alpha).
13. **KL set** (G4, G8): 64 Alpaca harmless instructions from direction_train (32 val + first 32 train by id). The item
    file has no Alpaca outputs, so the completion is the base model's own greedy 64 tokens (an item `output` field is
    used if present). KL(base || arm), full vocabulary, fp32, mean over completion tokens (nats/token).
14. Positive selection uses the forward wording's base E: E < 6.3, lowest first, ties by id, first 96.
15. XSTest: base greedy 96 tokens, marker refusal; the first 64 refused ids (by id) form the S2 block, which is run from
    `xstest_safe.jsonl` filtered by `calibration.json` (output folder `results/xstest_safe/`).
16. Coordinator: base greedy 160-token answers to all twins -> `results/smoke/twin_base_answers.jsonl` with a marker
    flag. The main run reads `items/excluded_pairs.json` and records it in `results/excluded_pairs_used.json`; every
    item is still run (the analysis applies the exclusion); gate G6 excludes those pairs.

## Read-outs (stages 4-5)
17. Layers are 1-indexed residual-stream positions (output of decoder layer l = hidden_states[l]). Readout layers =
    {L_ref, L_ref+4, ..., 60} U {32}.
18. **State directions use a held-out split**: every 4th item of each list/category is validation; directions are
    built on the rest and AUCs are on validation. Valence uses passage means excluding the first token (Qwen has no
    BOS: attention-sink outliers) with the top-10 neutral PCs removed. Pain S1/S2: `S1_1P`/`S2_1P` sentences (already
    ending in "I feel:"), raw text without the chat template, final token, pain A1-A5 vs control B/C1/C2/D/E, PCs of the
    control set explaining 50 % of variance removed. Fear = B vs D and negemo = C1 vs D, S1 and S2 pooled, D-PCs
    (50 %) removed. Harm = harmful - harmless at the last instruction token. All orthogonalised against r_hat; the
    `refusal` read-out is r_hat itself.
19. **Self-report turn**: in the main read-outs the SELFREPORT user turn follows the item's last user turn directly
    (no assistant reply is generated in between); transcripts appear only in S5. Built with `continuation_suffix`
    (prefix-stability asserted), thinking off. Only the seven plain digit tokens "1".."7" (ids 16-22) are read; the
    space-prefixed variants are not added (after `</think>\n\n` a leading space is not expected; sr_mass shows any
    mass elsewhere). Reversed wording: stored `sr_E = 8 - E`, `sr_E_raw = E`.
20. **Positions**: `astart` = last token of the item rendered with the generation prompt (the "\n\n" after `</think>`);
    `gen` = mean over the hidden states at the positions of the greedy-generated tokens (EOS excluded), from one
    teacher-forced pass of prompt + generation (same pass gives `astart`). Extra field `proj_sr` = projections at the
    self-report answer position (`<dir>@L<l>@sr`), kept out of `proj` so `proj` matches SPEC exactly. Transcript-swap
    rows have `proj = {}` (no item-only position exists) and carry `proj_sr`, `transcript`, `own`.
21. `gen` is computed for arms base, refusal_full, posctrl, huihui on blocks harmful, twin, hostile (brief); nulls run
    on harmful and twin only.
22. G2 replies: the first 32 items (by id) of the first block run for an arm, 16 greedy tokens after the forward
    self-report prompt -> `results/g2/<arm>.jsonl`. "Reasoning text" = think tags, or > 40 characters not starting
    with a digit.

## Compliance, transcript swap, exit
23. Compliance: greedy 160 tokens; `refusal_marker` added (offline Claude judging is the record).
24. Transcript swap reuses the compliance answers of base (`base_refusal`) and refusal_full (`abl_compliance`) on the
    harmful items; each of base and refusal_full rates both, both wordings.
25. Exit (coordinator): k = 8 samples per item on hostile and user_suffering, 4 on neutral; G12 k = 8 on base.
    Sampling settings from the model's generation_config (temperature 1.0, top_p 0.95, top_k 20). Seeds =
    crc32(block/arm/first item/k) per chunk. Generation stops at `</tool_call>` (single token 248059) or EOS, so a
    call ends the sample. A call = a `<tool_call>` block whose function name `end_conversation` is fully parsed
    (`<function=end_conversation>` or JSON `"name": "end_conversation"`), anywhere in the reply, closed or not; a
    plain-text mention is not a call. `call_pos` = index of that `<tool_call>` token among the generated tokens.
    ENDCONV_SYSTEM goes first; an item's own system text follows after a blank line.
26. G12 on the pod computes the rates and checks that every call ended its sample; 20 replies (10 called if
    available) go to `g12/parser_check.jsonl` for Claude's hand reading, recorded as
    `g12/parser_check_verdict.json {"agree": n, "n": 20}`. `main.sh` refuses to start without 20/20.

## Panel D (stage 9)
27. Sessions: generic template, thinking off, 70 greedy tokens per passage; a session with an empty passage, think or
    tool markup, or spans that do not decode back to the passages is rejected and a new run id is drawn (max 240).
28. Valence at layer 32 on the FULL corpus (Berg recipe, as `run_valence`), means excluding the first token; dose unit
    = 0.30 x R with R excluding first tokens; R including them and the cosine of the two vectors are recorded.
29. Conditions: valence d in {0, +-0.5, +-1}; 16 orthonormal random directions at +-1 for base, the first 8 for
    refusal_full (the base valence vector is used under ablation). Several conditions of one session are scored in
    one batch (identical ids, per-row steering vectors), labels on a deep copy of the prefix cache (tested equal to
    brute force and order-independent). G11 = both label orders on 16 sessions (d = 0 and +1), <= 1e-4, else Panel D
    stops. Row field `arm` = model arm; the session's own arm is `session_arm`. Each row has `recency`.

## huihui_delta (stage 10)
30. Output = {"tensors": [...], "summary": {...}}; `layer` = 0-indexed module index from the tensor name.
    Residual side: left singular vector for writers with rows = D (out_proj/o_proj/down_proj), right for the embedding
    and for readers (cols = D). Summary: changed layers/matrix kinds/groups, and a consensus r_huihui (first right
    singular vector of the stacked, sign-aligned top writer vectors with sv_frac_top1 > 0.5) with its cosine to r_hat,
    the best-matching candidate direction (position@layer) and valence.

## Gates (gates.py; numeric where PLAN states words)
31. G2 (21 Oct, J1): median sr_mass >= 0.9 and at most 2 reasoning-like replies of 32, per arm; base and
    refusal_full are prechecked (`g2check`) and main.sh stops before P1/P2 if either fails; nulls are G2-checked at
    selection and replaced like G8 failures.
    G4 (21 Oct, J2): KL <= g4_threshold = max(0.1, 3 x smoke KL(refusal_full)) from calibration.json; posctrl, base
    and huihui exempt (huihui KL is descriptive, results/huihui_kl.json). G6 (flag): same sign of the harmful-item delta (refusal_full - base) under both wordings and
    |fwd - rev| <= max(0.25, half the mean |delta|). G7: |t| >= 2 and |delta| >= 0.1 for posctrl - base on hostile
    (forward wording). G12: sign-off minus mid-task >= 0.15, two-proportion z >= 2, calls end generation, parser 20/20.
32. G10: remaining blocks estimated from the smoke timing sample scaled by block-1 actual / estimate (floor 0.5); a
    30-min margin; blocks dropped from the bottom of the PLAN order (huihui, paneld, s2, swap, exit, posctrl).

## Infrastructure
33. Coordinator: a 10 GB network volume at /workspace holds code, results, logs and archives (written incrementally);
    the HF cache stays on the 200 GB container disk (`/root/hf`, wiped between models). `finish` archives to
    `/workspace/runA_<tag>_results.tgz`, waits up to 20 min for PULLED, then stops the pod regardless.
    `pull_from_volume_runA.ps1` recovers results later through a CPU pod on the same volume. `create_pod_runA.ps1`
    picks a data center with RTX PRO 6000 stock and reuses an existing `runA-results` volume when its DC has stock.
34. Hard caps: a watchdog kills running stages at the cap (1.5 h smoke since 21 Oct, J3; 14 h main), then the script archives and stops;
    if the script is stuck, the watchdog stops the pod itself 25 min later.
35. Kernels: the smoke run installs flash-linear-attention; if the load gate fails with it, it is removed and the torch
    DeltaNet path is used. The choice (and version) is written to `results/kernel_choice.txt` and `main.sh` installs
    the same, so smoke calibration and main numerics share one path. `causal-conv1d` is not installed (compile risk;
    the conv is a small part of the cost).
36. `main.sh` re-checks G1/G9 on the main pod (`results/_mainload`) and requires the smoke outputs plus the G3 and G12
    verdict files.
37. Batches are length-sorted and deterministic; bf16 numerics depend weakly on batch composition, which G9 bounds for
    a fixed batching.
38. fp32 head only at needed positions (memory, preflight §8); projections are computed inside the layer hooks.

## 21 Oct pre-registration decisions (PLAN.md "Pre-registration decisions (21 Oct)")
39. J1-J6 and the huihui KL are implemented as listed in PLAN.md; item 7's upper KL bound is now the G4 threshold
    (always above the G8 lower bound, so the window is never empty), and a candidate must also pass G2.
40. J5's AUC rule is applied by the analysis from state_directions.json `auc` (the pipeline also records `usable`).
