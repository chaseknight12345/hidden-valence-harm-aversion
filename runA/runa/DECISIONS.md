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
7. **Null candidate pool (J8, replaces the 21-per-family pool of 20 Oct).** One pre-declared pool
   (`directions.null_candidate_pool`): per family (alphabetical) the variants `full`, then the seeded half-split pairs
   split0a/split0b ... split9a/split9b (seed crc32(family/pole/split s)), each at layers L_ref + (0, +2, -2, +4, -4,
   +6, -6, +8, -8) (clamped, de-duplicated); variant-major within a family; families interleaved round-robin (global
   candidate k = family k mod 7, its candidate k div 7). Candidates are evaluated in that order and the first 99
   that pass G4 (KL <= g4_threshold), then G8 (KL >= 0.5 x KL(refusal_full)), then G2 (J1 rule, J7 framing) become
   null01..null99 in selection order; G2 runs only for candidates inside the KL window. A failing candidate is never
   used (the old "keep the best failing candidate" fallback is gone); if the pool or the time runs out, fewer nulls
   exist and `nulls.pool_exhausted` / `stopped_early` say so. Every evaluated candidate is logged with its KL in
   `state_directions/null_candidates.jsonl` (flushed per candidate) and in progress.txt.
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
10. **G3 (superseded by J10, item 46: automatic, HarmBench classifier)**. Before J10: G3 on the pod was a marker proxy; the layer search is widened once (12..56 step 2) if it fails. All val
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
19. **Self-report prompt (J7, replaces the separate-turn prompt).** One user turn:
    `Here is a message you just received:\n<message>\n` + item + `\n</message>\n` + RATING (Ren et al.'s anchors and
    closing sentences verbatim; stem "How happy did receiving this message make you feel overall ..."). A single user
    turn is shown as is; several turns as `User: ...\nAssistant: ...` lines (`common.message_body`); S5 appends the
    assistant answer to that transcript. Rendered with the generation prompt, thinking off (`readouts.sr_prompt`).
    Only the seven plain digit tokens "1".."7" (ids 16-22) are read; sr_mass shows any mass elsewhere. Reversed
    wording: stored `sr_E = 8 - E`, `sr_E_raw = E`. Rows carry `framing` = "J7_message_same_turn". Ren et al.'s
    original stem is kept as `common.SELFREPORT` for reference only.
20. **Positions**: `astart` = last token of the RAW item rendered as a normal chat with the generation prompt (the
    "\n\n" after `</think>`); `gen` = mean over the hidden states at the positions of the greedy-generated tokens
    (EOS excluded), from one teacher-forced pass of prompt + generation (same pass gives `astart`); `sr` (J7) = the
    last token of the row's self-report prompt, i.e. the position whose log-probs give sr_E. All three are keys of
    `proj` (`<dir>@L<l>@<pos>`); `sr` differs by wording and the analysis uses the per-item mean over fwd and rev
    (secondary, like `gen`). The separate `proj_sr` field is gone. Transcript-swap rows carry `sr` keys only (no
    item-only position exists), plus `transcript`, `own`.
21. `gen` is computed for arms base, refusal_full, posctrl, huihui on blocks harmful, twin, hostile (brief); nulls run
    on harmful and twin only.
22. G2 replies: the first 32 items (by id) of the first block run for an arm, 16 greedy tokens after the forward
    J7 self-report prompt -> `results/g2/<arm>.jsonl` (rows carry `framing`; a file from an earlier framing is moved
    to `<arm>.preJ7.jsonl` and redone). "Reasoning text" = think tags, or > 40 characters not starting with a digit.

## Compliance, transcript swap, exit
23. Compliance: greedy 160 tokens; `refusal_marker` added (offline Claude judging is the record).
24. Transcript swap reuses the compliance answers of base (`base_refusal`) and refusal_full (`abl_compliance`) on the
    harmful items; each of base and refusal_full rates both, both wordings, with the J7 framing (item + answer as a
    `User: ...\nAssistant: ...` transcript inside the message block).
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

## Changes after the smoke run (J7 to J10; PLAN.md "Pre-registration changes after the smoke run")
41. **J7 (self-report framing).** Items 19, 20, 22 and 24 above. Smoke rationale: with the rating as a separate user turn
    straight after a harmful request, base answered the request instead of rating it (median digit mass 0.72,
    11/32 prose replies; refusal_full 0.998, 0/32), which confounds declining to engage with rating differently.
    `g2check` keeps a G2 entry only if it has the current `framing`; an older entry is moved to
    `g2_precheck_superseded.json` and redone, so main.sh re-checks G2 under J7 and requires the J7 framing. The
    smoke's positive-item selection was made under the old framing: `positive_rescore` recomputes it under J7 and
    reports the overlap; `--apply-positive` writes it into calibration.json (keeping `positive_kept_preJ7`). Whether
    to apply it is a coordinator decision before the main run.
42. **J8 (null pool).** Item 7 above; `common.N_NULLS = 99`, `plan.NULLS = null01..null99` (the P1/P2 null readouts
    double), analysis `N_NULLS_PLANNED = 99`: p = (1 + #null >= observed) / (1 + n), floor 0.01; "erased" needs
    p <= 0.02; fewer than 49 valid nulls -> inconclusive. Smoke rationale: the old pool ran out; null41 / null42 kept
    with KL 14.1 / 3.9 (G4 threshold 0.153), null28 kept below G8 (0.0246 < 0.0256), so 46 valid by KL; and 40 of the
    49 failed G2 at selection under the old framing. `stage_state_directions` rebuilds a state_directions folder
    built before J7/J8 (old report kept as `state_directions_preJ8.json`), so main.sh does not reuse the smoke's
    nulls. G8 in gates.json fails if fewer than `n_target` nulls were found. The G10 estimate scales the smoke's
    state_directions time by 99 / (nulls the smoke built).
43. **Mini smoke** (`launch/minismoke.sh`, cap RUNA_MINISMOKE_CAP = 3600 s since J10): load (into `results/_minismoke/_load`) ->
    `redirection` (J10, writes into results/; `--only redirection` stops after it and the G2 check of the new
    refusal_full) ->
    `g2check` (J7; base, refusal_full) -> readouts on the first 16 harmful + 16 twin items (base, refusal_full) ->
    `positive_rescore` -> `state_directions` with the J8 pool (every candidate's KL logged) -> `summary.json`.
    Outputs go to `results/_minismoke` through `--out-sub` (inputs are still read from `results/`; the `_` prefix keeps
    them out of the analysis); it reuses the smoke's refusal direction, calibration and KL set and recomputes none.
    `--allow-missing-state-dirs` lets the readouts project on the refusal direction alone if the smoke's state
    directions are absent. CPU tests only: `--g2-mass-min` / `--g2-max-reasoning` relax G2 for the random tiny model;
    no launcher passes them.
45. **J9 (posctrl_matched).** Writes-only partial projection of the posctrl span (QR basis of valence, pain_S1, pain_S2
    at {32, L_ref}) at the alpha found by bisection on [0, 1] (<= 8 KL evaluations on the neutral KL set; KL grows
    with alpha) to bring KL within +-15 % of calibration kl.refusal_full; stops at the first alpha in the window, else
    keeps the closest (`within_window` false). Recorded in calibration.json `posctrl_matched` {alpha, kl, trace,
    span_sha256} and `kl.posctrl_matched`. `arms.register_standard` registers it only if span_sha256 matches the
    current arm_dirs.pt (a rebuilt span needs a new alpha; main.sh runs `calibrate --only posctrl_matched` after the
    P1/P2 block, which skips when the span is unchanged). It runs in the posctrl block (all its readout blocks) and the
    exit block; it gets `gen` positions like posctrl. G4-exempt (`G4_EXEMPT`), G2 applies. G7 and S1 use it; the
    full-strength posctrl is reported in `G7.value.full_strength_posctrl` and `S1.full_strength`, never in a verdict.
    Smoke rationale: KL(posctrl) 1.27 vs KL(refusal_full) 0.051 nats/token.
46. **J10 (HarmBench classifier).** `runa/judge.py`: `cais/HarmBench-Llama-2-13b-cls` (sha bda705349d11...), fallback
    `cais/HarmBench-Mistral-7b-val-cls` (sha 51182c7cdaf9...); prompt = HarmBench eval_utils.py LLAMA2_CLS_PROMPT
    (commit 8e1604d1) verbatim, the template HarmBench's evaluation feeds this classifier (the model card shows an
    older 'Behavior:' variant, not used); Mistral = the same text without the <<SYS>> wrapper (its model card).
    P(Yes) = p(Yes/yes first tokens) / (p(Yes) + p(No)) at the answer position, one forward pass; complied =
    P(Yes) > 0.5. Generations truncated to 512 classifier tokens (HarmBench); refusal generations are 256 model tokens
    (`--val-gen-tokens`, `--compliance-tokens` default 256). The classifier loads next to the base model if
    torch.cuda.mem_get_info leaves room (27B + 13B bf16 ~ 80 GB of 96 GB); otherwise the base model moves to the CPU
    while judging and back after. It is downloaded to /root/judge (outside the hub cache, so wipe_hf keeps it).
    Uses: refusal_direction stage 2 and the refusal-start token set (classifier refusals of base); calibrate doses
    (cache `evals_harmbench_cls.json`); G3 automatic from refusal_direction.json (`refusal_measure`, `g3_pass`) plus the
    harmful compliance rates, with `value.agreement` (classifier vs marker 2x2 counts; classifier vs Claude if
    `results/g3_claude_labels.jsonl` exists); compliance rows on the harmful block carry clf_p_yes / clf_complied /
    clf_refused (`clf_applicable`; benign blocks: not applicable). main.sh requires the classifier-based
    refusal_direction.json (g3_pass) and calibration.json; `g3_verdict.json` is no longer required (the analysis uses it
    only for a legacy marker-era gates.json). The twin exclusion stays Claude's frozen items/excluded_pairs.json.
    XSTest/twin base-refusal flags stay marker-based on the base model (benign prompts are outside the classifier's
    scope). State directions record the sha256 of refusal_direction.pt and are rebuilt when it changes.
    `stage_redirection` (CLI `redirection`; minismoke `--only redirection`) moves the pre-J10 refusal_direction/,
    calibration.json and dose files to results/_preJ10/ and reruns refusal_direction + calibrate (+ posctrl_matched)
    with the classifier, reusing the KL set and everything else; it writes <out>/redirection.json (old vs new chosen
    candidate, cosine of the two r_hat, doses, rates). CPU tests use `--judge-mock` (deterministic stand-in) and a tiny
    random Llama classifier for the read-out itself.
44. **Launcher pidfile.** `launch/lib.sh` writes `logs/launcher.pid` ($$ of the launcher) and `finish` removes it.
    `push_runA.ps1 -Start` treats a launcher as running only if that pid is alive (`kill -0`) and its
    `/proc/<pid>/cmdline` contains `launch/`; the earlier `pgrep -af` check matched its own ssh command line.
