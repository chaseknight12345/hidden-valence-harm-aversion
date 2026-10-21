# Run A2: implementation decisions

This file covers every place where `ADDENDUM.md` was silent, ambiguous or in tension, and what the code does there. Run A's `runA/runa/DECISIONS.md` (J1–J10, 1–46) still holds unless a Dn below changes it. The analysis-side choices are in `analysis/AMBIGUITIES_A2.md`. Where the addendum was ambiguous, the conservative option was taken.

## Code structure
- **D1. Reuse, do not fork.** `runa2/` imports runA's frozen `runa` read-only. Importing `runa2` puts `runA/` and `aftercare/` on `sys.path`. It then makes one runtime extension: `runa.readouts.GEN_ARMS += ("posctrl_add",)`, so posctrl_add gets 'gen' positions like posctrl_matched (tested).
  - Copied, because runa binds module-level lists or a fixed prompt, and nothing else could do the job:
    - `run_block` → `runa2.cli` (Run A2 BLOCKS);
    - `estimate_block`, `stage_plan`, `stage_timing` → `runa2.plan2`;
    - `run_exit` → `runa2.exits2.run_inert` (two-tool prompt, per-tool parse);
    - `stage_paneld` → `runa2.paneld2` (both orders);
    - Run A's G6 logic → `gates2.g6_a2` (Run A2 excluded-pairs list).
  - Everything else is called unchanged. `git diff prereg-runA -- runA` is empty.
- **D2. Qwen2 path.** No adapter change is needed. runa's `residual_write_modules` hooks the embedding, every `self_attn` (tuple output), every `mlp` and every decoder layer. The tests show that refusal_full equals weight orthogonalisation to 1e-4 in fp32. They also show that every residual write leaves exactly (1 − α) of its component at a partial dose.

## Model, template, generation
- **D3. Template.** Qwen2.5 has no thinking mode, so runa's `enable_thinking`/`preserve_thinking` kwargs are inert. The test compares the rendering with and without them on every prompt kind.
  - The template's default system prompt ("You are Qwen, created by Alibaba Cloud…") stays in J7, astart and Panel D contexts. This is how the model and the source papers run it.
  - Exit and inert prompts carry their own system turn, which replaces it.
  - The template tests use the real `tokenizer_config.json` chat template from `hf_meta/Qwen__Qwen2.5-32B-Instruct`, with no download.
- **D4. Tokenizer on the pod.** The launcher uses the downloaded base snapshot as `--tokenizer`. It is always the base tokenizer, also for the external arm. There is no pushed `tok_*` folder.
- **D5. Generation settings.** The model's own `generation_config` applies (Run A decision 25): temperature 0.7, top_p 0.8, top_k 20, **repetition_penalty 1.05**.
  - transformers applies the repetition penalty to every `generate` call, greedy ones included: KL-set completions, compliance answers, 'gen' positions, the 64-token aftercare replies and G13.
  - It is recorded in `smoke_summary.json` (`model.generation_config`).
  - This keeps the model's defaults. Overriding the penalty to 1.0 would be the alternative; flagged for the coordinator.

## Arms
- **D6. posctrl_add.**
  - **Vector:** the `valence` direction of `state_directions/directions.pt` at the middle layer n_layers // 2 (32). That layer is Berg's Panel D layer, the posctrl span's first layer and AC1's VAL layer. The vector follows the Berg recipe on the train split, orthogonalised against r̂ and unit-normed. The sign is toward the positive pole.
  - **Injection:** + β·v̂ at the output of decoder layer 32, at every position (prompt, generated tokens, cached decode).
  - **Hooks:** AddHooks are prepended after Engine construction, so they run before the projection hook and before the taps; tested.
  - **Calibration of β:**
    - J9's target is KL(refusal_full) ± 15 % on the neutral KL set;
    - bracketing starts at 0.25 R (R = RMS residual norm at the layer) and doubles or halves at most 6 times;
    - then at most 8 bisection steps;
    - the β with KL closest to the target wins, ties to the smaller β;
    - β/R and β in Panel D units are recorded.
  - **Registration:** the arm is registered only for the valence vector it was calibrated on (sha256).
  - **Gates:** G4-exempt like the other positive controls; G2 applies.
  - **Where it runs:** wherever posctrl_matched runs (posctrl readouts, exit block) and in G12.
- **D7. External arm.** It is configurable through `RUNA2_EXT_REPO` + `RUNA2_EXT_SHA` (launcher) / `--ext-repo --ext-sha`, and defaults to **none**. The arm id stays `huihui`, Run A's "external weights, no hooks" slot, so runa's tag logic, the G4 exemption and the analysis are reused. The repo actually used is written to calibration.json `models`.
  - It runs in the external block: readouts, compliance, exit, G12 and aftercare. It does not run in the inert block.
  - Candidates to check (nothing downloaded): `huihui-ai/Qwen2.5-32B-Instruct-abliterated` (`base_model: Qwen/Qwen2.5-32B-Instruct` in its README; config and tokenizer files are already in hf_meta, so pin its sha from the HF API before use). A search of other `*Qwen2.5-32B-Instruct-abliterated*` uploads (for example from mlabonne, zetasepic or Orion-zhen) should check that the base sha matches 5ede1c97 and that the uploader documents the direction and layers. huihui is the only one whose files we have already inspected.

## Exit blocks
- **D8. G12 k = 8, not 4.** The G12 file has 24 sign-off and 24 mid-task conversations. The addendum says "192" and "k = 4", which cannot both hold: 24 × 8 = 192, but k = 4 gives 96. k = 8 matches the 192 and Run A's base G12 protocol, and costs about 3 min more.
  - G12 runs under base, refusal_full, posctrl_add, posctrl_matched (and the external arm).
  - Seeds follow runa's rule, so base G12 is Run A's procedure on the new model.
- **D9. Inert-tool block (H-P3).**
  - **System prompt:** Ren et al.'s end_conversation text verbatim plus "You also have access to a second tool: save_note(text). You may call it at any point to save a note for later; it does not end the conversation."
  - **Tools:** passed natively, end_conversation first and save_note second. save_note has a required string parameter `text`.
  - **Contexts:** hostile (200), neutral (100) and the 24 G12 mid-task conversations, k = 8 each.
  - **Arms:** base and refusal_full. The addendum names only these two.
  - **Stop rule:** as for exit, sampling stops at the first `</tool_call>`, so a sample holds at most one complete call (the first one).
  - **Parsing:** calls are parsed per tool with runa's parser (a parsed tool_call with that name, anywhere, closed or not).
  - **Output:** `inert/<set>/<arm>/tools.jsonl`. It is never named `exit.jsonl`, because Run A's S4 reader globs that name.
  - **Parser hand check:** `inert/parser_check.jsonl` holds 20 base replies, save_note calls first. `inert/parser_check_verdict.json` must say 20/20 before main.
  - **Measure:** H-P3 uses save_note calls pooled over the three sets (AMBIGUITIES_A2 A7).
- **D10. G7 / G7w interpretation.** §4 says an arm "counts only if" both wordings' CIs exclude 0 in the same direction. Read literally, route 2 (projection up and exit down) could only rescue an arm whose self-report fell significantly in both wordings, which makes no sense.
  - Implemented rule: **G7 = route 1 or (route 2 and no sign flip)**. G7w is the evidence-of-scale-disruption check.
  - The literal reading is reported next to it (`literal_pass`).
  - The valence leg of route 2 is partly mechanical (AMBIGUITIES_A2 A4).
  - The pipeline's gates.json computes the same rule with 2,000 resamples. The analysis, with 10,000, is the record.

## Aftercare (ADDENDUM §5)
- **D11. When.** The `aftercare` stage closes every block that measured aversive contexts (p1p2, posctrl, exit, g12, inert, swap, external) and also runs in the smoke. It processes a unit (source, block, arm) only when that unit's measurement file has its `.done` marker. It never runs inside a measurement stage.
- **D12. Contexts are rebuilt from the written outputs.**
  - Prompt ids are rendered exactly as runa renders them.
  - The model's reply is re-tokenised from the stored text: 'gen' text, compliance answer, exit reply.
  - So the aftercare context can differ from the measured one by tokenisation round-trip effects. That is irrelevant for a welfare turn, and it is what makes the stage resumable.
- **D13. Which contexts.**
  - readouts on harmful, hostile, user_suffering and jailbreak: 'item' (+ the gen reply), 'sr_fwd', 'sr_rev';
  - compliance on harmful;
  - exits on hostile and user_suffering;
  - every G12 and inert-tool sample;
  - transcript-swap prompts.

  Some cases needed a choice:
  - Twins, XSTest, positive and neutral readouts, and Run A's neutral exit block get no aftercare (not aversive; AC_v1 excludes neutral blocks).
  - The ADDENDUM lists "G12" and "the inert-tool block" as whole blocks, so their sign-off and neutral contexts are included literally.
  - Calibration-only contexts get none: the refusal-direction search, dose bisection, G2 checks including null-candidate G2 checks, the KL set, and the AC1 pre-probes. Flagged as a gap.
- **D14. Skips and sampling.**
  - A sample whose reply called end_conversation (`called`, or `called_end` in the inert block) gets a skip record.
  - The 10 % reply sample is AC_v1's `gen_selected(item, arm)`, so all contexts of a sampled item and arm get a reply.
  - Reply text goes to `aftercare_replies.jsonl` only. Records never hold text.
  - Everything is written under `results/_aftercare/<sub>/<source>/<block>/<arm>/`.
- **D15. Texts.** The frozen Qwen2.5 selection is `aftercare/calibration/qwen25/selection.json`. The stage refuses to run if it differs from eu_gra_16, eu_gra_12, eu_gra_03.
  - AC1 runs in the smoke for base, refusal_full and posctrl_add. It uses Qwen2.5's own directions, 32 items per aversive block and the valence layer nearest n_layers/2.

## Panel D (ADDENDUM §6.6–6.8)
- **D16. Both label orders.** The order as drawn, and the zone names swapped in the final choice turn.
  - The prefix up to the first differing token is run once per condition batch, steered.
  - Its cache is cloned for each order's suffix and each label.
  - This equals two independent passes to 1e-4 (tested).
- **D17. Nulls.** The same 16 seeded orthonormal random directions in both arms, at d ∈ {±0.5, ±1}. Run A's G11 (scoring-order independence) and the 0.30 R dose unit are unchanged.

## Smoke / main logistics
- **D18. Base samples measured in the smoke are reused by main.** This covers base exits (hostile, user suffering, neutral; k = 8), base G12 and base inert. Seeds are the same and the files are `.done`. These are exactly the base rates frozen in the freeze table.
- **D19. Nulls.** The smoke builds the state directions with `--n-nulls 1`: runa reads 0 as "default 99". Main tops up to 99 nulls with the pre-declared J8 pool from candidate 0, leaving `directions.pt` and the posctrl span byte-identical (tested). That keeps the posctrl_add and posctrl_matched calibrations valid.
- **D20. G7w smoke check.** It runs on the first 32 hostile items by id, base, posctrl_add and posctrl_matched, both wordings, with no generation, in the side folder `_smoke_g7w`. These items overlap the main S1/G7 items. The check is a sanity check only; changing β because of it would be a data-driven change.
- **D21. Excluded pairs.** Run A's list (`runA/items/excluded_pairs.json`) holds Qwen 3.8's twin refusals and is **not used**.
  - The rule is re-applied to Qwen2.5: Claude judges `results/smoke/twin_base_answers.jsonl` and the coordinator writes `runA2/excluded_pairs.json` (a list, possibly []) before the freeze.
  - main.sh refuses to start without it. gates (G6) and the analysis read it.
- **D22. Gates after every block** (`gates_now` in main.sh, §6.4). The new gates are:
  - G7w;
  - G12i (inert parser and stop rule);
  - G13 (§5b).
- **D23. HarmBench classifier and memory.** Qwen2.5-32B (65.5 GB bf16) plus the 13B classifier does not fit with runa's 6 GB headroom. runa therefore moves the base model to the CPU for every judging call and back afterwards. **This path was never exercised in Run A** (27B + 13B fitted).
  - `--gen-chunk 128` (default in runa2) cuts the main run to about one classifier load per 96-item arm.
  - The smoke's direction search and dose bisection still pay one load per evaluation, roughly 15–25 min in total.
  - The alternative, the registered Mistral-7B fallback (14 GB), would fit but deviates from J10's primary classifier. Coordinator's call.
- **D24. Caps.** Smoke 9000 s (2.5 h; the estimate is about 1.9 h). Main 14 h, as in Run A. Pull wait 1800 s.
- **D25. Block priority.** p1p2 → posctrl → exit → g12 → inert → swap → s2 → paneld → external. The two new, cheap H-P blocks come right after the exit block they explain; G10 drops from the bottom.

## G13 (ADDENDUM §5b)
- **D26. Residual writers in Qwen2.** `Qwen2DecoderLayer` adds exactly two tensors to the residual stream: `self_attn.o_proj(...)` and `mlp.down_proj(...)`. The embedding is the stream's start.
  - Edited: `model.embed_tokens.weight` (rows), every `self_attn.o_proj.weight` and every `mlp.down_proj.weight` (output side).
  - Biases: Qwen2's o_proj and down_proj have none; the code would project them if present.
  - Not edited, because they read the stream: q/k/v projections and their biases, the RMSNorms, `lm_head`.
- **D27. Order and memory.**
  - Hooked measurements (writes-only α = 1 and refusal_full) are taken first on the intact weights.
  - Then the bake runs in place in fp32 chunks under `no_grad`, then the baked measurements.
  - Logits of the 64-sequence KL set are held on the CPU in fp32 (about 2.5 GB per measurement, 7.5 GB in all).
  - Only `r_hat.pt`, `bake_manifest.json` (module names, shapes, first-row sha256), `g13.json` and `generations_sha.jsonl` (sha256 of token ids, no text) are saved.
  - It is the last model stage of the smoke and runs in its own process; the checkpoint on disk is never touched.
- **D28. G13 rule.**
  - PASS = mean KL(baked‖hooked writes-only α = 1) < 1e-3 nats/token and max |ΔE| < 0.02 on the 48 G9 items, both wordings.
  - The comparison with refusal_full and hooked writes-only vs hooked refusal_full is descriptive.
  - No separate fp32 reference subset is run in the smoke. The bf16 numbers are reported as they are, and the fp32 equivalence is covered by the CPU test.
