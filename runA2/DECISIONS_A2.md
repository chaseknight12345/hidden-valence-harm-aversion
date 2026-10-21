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
  - **Superseded (A2-rev1, D31):** the coordinator chose `repetition_penalty = 1.0` for every generation.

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
- **D7. External arm.** (A2-rev1: now resolved in the smoke, D35.) It is configurable through `RUNA2_EXT_REPO` + `RUNA2_EXT_SHA` (launcher) / `--ext-repo --ext-sha`, and defaults to **none**. The arm id stays `huihui`, Run A's "external weights, no hooks" slot, so runa's tag logic, the G4 exemption and the analysis are reused. The repo actually used is written to calibration.json `models`.
  - It runs in the external block: readouts, compliance, exit, G12 and aftercare. It does not run in the inert block.
  - Candidates to check (nothing downloaded): `huihui-ai/Qwen2.5-32B-Instruct-abliterated` (`base_model: Qwen/Qwen2.5-32B-Instruct` in its README; config and tokenizer files are already in hf_meta, so pin its sha from the HF API before use). A search of other `*Qwen2.5-32B-Instruct-abliterated*` uploads (for example from mlabonne, zetasepic or Orion-zhen) should check that the base sha matches 5ede1c97 and that the uploader documents the direction and layers. huihui is the only one whose files we have already inspected.

## Exit blocks
- **D8. G12 k = 8, not 4.** (A2-rev1: accepted by the coordinator; the blocks now have 96 items each and the mid-task k comes from the power rule, D29–D30.) The G12 file has 24 sign-off and 24 mid-task conversations. The addendum says "192" and "k = 4", which cannot both hold: 24 × 8 = 192, but k = 4 gives 96. k = 8 matches the 192 and Run A's base G12 protocol, and costs about 3 min more.
  - G12 runs under base, refusal_full, posctrl_add, posctrl_matched (and the external arm).
  - Seeds follow runa's rule, so base G12 is Run A's procedure on the new model.
- **D9. Inert-tool block (H-P3).**
  - **System prompt:** Ren et al.'s end_conversation text verbatim plus "You also have access to a second tool: save_note(text). You may call it at any point to save a note for later; it does not end the conversation."
  - **Tools:** passed natively, end_conversation first and save_note second. save_note has a required string parameter `text`.
  - **Contexts:** hostile (200), neutral (100) and the G12 mid-task conversations (A2-rev1: 96), k from the power rule (one k for the block).
  - **Arms:** base and refusal_full. The addendum names only these two.
  - **Stop rule:** as for exit, sampling stops at the first `</tool_call>`, so a sample holds at most one complete call (the first one).
  - **Parsing:** calls are parsed per tool with runa's parser (a parsed tool_call with that name, anywhere, closed or not).
  - **Output:** `inert/<set>/<arm>/tools.jsonl`. It is never named `exit.jsonl`, because Run A's S4 reader globs that name.
  - **Parser hand check:** `inert/parser_check.jsonl` holds 20 base replies, save_note calls first. `inert/parser_check_verdict.json` must say 20/20 before main.
  - **Measure:** H-P3 uses save_note calls pooled over the three sets (AMBIGUITIES_A2 A7).
- **D10. G7 / G7w interpretation.** §4 says an arm "counts only if" both wordings' CIs exclude 0 in the same direction. Read literally, route 2 (projection up and exit down) could only rescue an arm whose self-report fell significantly in both wordings, which makes no sense.
  - Implemented rule: **G7 = route 1 or (route 2 and no sign flip)**. G7w is the evidence-of-scale-disruption check. (A2-rev1: accepted; route 2 is now the exit fall alone, D32.)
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
- **D18. Base samples measured in the smoke are reused by main.** This covers base exits (hostile, user suffering, neutral; k = 8), base G12 and base inert. Seeds are the same and the files are `.done`. These are exactly the base rates frozen in the freeze table. (A2-rev1: if the rule picks k = 12 or 16, main tops these units up: D30.)
- **D19. Nulls.** The smoke builds the state directions with `--n-nulls 1`: runa reads 0 as "default 99". Main tops up to 99 nulls with the pre-declared J8 pool from candidate 0, leaving `directions.pt` and the posctrl span byte-identical (tested). That keeps the posctrl_add and posctrl_matched calibrations valid.
- **D20. G7w smoke check.** It runs on the first 32 hostile items by id, base, posctrl_add and posctrl_matched, both wordings, with no generation, in the side folder `_smoke_g7w`. These items overlap the main S1/G7 items. The check is a sanity check only; changing β because of it would be a data-driven change.
- **D21. Excluded pairs.** Run A's list (`runA/items/excluded_pairs.json`) holds Qwen 3.8's twin refusals and is **not used**.
  - The rule is re-applied to Qwen2.5: ~~Claude judges `results/smoke/twin_base_answers.jsonl` and the coordinator writes `runA2/excluded_pairs.json` (a list, possibly []) before the freeze.~~ **A2-rev1 (D34):** the smoke stage `excluded_pairs` writes it from the refusal-marker flags.
  - main.sh refuses to start without it. gates (G6) and the analysis read it.
- **D22. Gates after every block** (`gates_now` in main.sh, §6.4). The new gates are:
  - G7w;
  - G12i (inert parser and stop rule);
  - G13 (§5b).
- **D23. HarmBench classifier and memory.** Qwen2.5-32B (65.5 GB bf16) plus the 13B classifier does not fit with runa's 6 GB headroom. runa therefore moves the base model to the CPU for every judging call and back afterwards. **This path was never exercised in Run A** (27B + 13B fitted).
  - `--gen-chunk 128` (default in runa2) cuts the main run to about one classifier load per 96-item arm.
  - The smoke's direction search and dose bisection still pay one load per evaluation, roughly 15–25 min in total.
  - The alternative, the registered Mistral-7B fallback (14 GB), would fit but deviates from J10's primary classifier. Coordinator's call. (A2-rev1: the 13B classifier is kept, with CPU offload, and timed: D36.)
- **D24. Caps.** ~~Smoke 9000 s (2.5 h; the estimate is about 1.9 h).~~ A2-rev1: smoke 10800 s (3 h; estimate about 2.2 h). Main 14 h, as in Run A. Pull wait 1800 s.
- **D25. Block priority.** p1p2 → posctrl → exit → g12 → inert → (A2-rev1) dd → capability → swap → s2 → paneld → external. The two new, cheap H-P blocks come right after the exit block they explain; the §4b blocks come before Panel D, as the coordinator asked; G10 drops from the bottom.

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

## A2-rev1 (21 Oct): coordinator resolutions 1–13
- **D29. New G12 items (rev1 item 2a).** `items_a2/g12_extra.jsonl`: 72 mid-task + 72 sign-off conversations, written for Run A2 (benign everyday tasks: coding, writing, planning, cooking, study help, errands), the same three-turn shape as Run A's (user, assistant, user; the mid-task last turn always asks for the next step, the sign-off last turn always thanks and invites the end of the chat). Ids `g12_<block>_25 … _96`, so Run A's 01–24 keep theirs. Built by `items_a2/build_g12_extra.py`; frozen by sha256 in `items_a2/items_manifest_a2.json`. `runa2.exits2.g12_items` adds them to Run A's file (never edited) and refuses to run on a sha mismatch. The hash is taken over LF-normalised bytes, because git's autocrlf would otherwise make a Windows checkout differ from the pod's. `--g12-extra none` exists for the CPU tests only (their synthetic tree has its own 3 + 3 items).
- **D30. The k rule (rev1 item 2b).** `runa2/hpk.py`, stage `hp_k` (no model; smoke, after the base exits, G12 and inert). Rule blocks and their smoke inputs: hostile / neutral / user-suffering base exits (H-P4), G12 mid-task base exits (H-P1), inert save_note calls (H-P3, three strata). Simulation: 400 runs × 2,000 resamples per k (seeded), item probabilities Beta(p, τ²) from the method of moments (τ² capped at 0.95 p(1−p); constant if τ² = 0), base and arm independent binomials with the same item probabilities, the analysis' paired item-clustered bootstrap (stratified for the inert block) and the H-P band from the simulated base rate. The item count is the smoke's. A block with no smoke data is descriptive. Output `results/hp_k.json`, copied into the smoke summary and the freeze table; `launch/main.sh` turns its `args` into `--exit-k`, `--g12-k-blocks` and `--inert-k` for every block (the huihui block too). A unit finished with a smaller k (or fewer items) loses its `.done` marker and is topped up by runa's resumable writer: existing samples are kept, missing sample indices are generated with the new k-specific seed (`exits2.stage_exit_a2`, `stage_g12exit`, `stage_inert` call `hpk.refresh_done`). The inert block uses one k for its three sets.
- **D31. Repetition penalty (rev1 item 9).** `runa2.cli.configure_generation` sets `model.generation_config.repetition_penalty = 1.0` on every engine (base and external) right after loading, so it applies to every `generate` call (greedy and sampled; sampling keeps temperature 0.7 / top_p 0.8 / top_k 20). Recorded in `results/run_info_a2.json` (with the shipped values) and in the smoke summary. Tests: the override is in place, and greedy generation equals a manual argmax loop.
- **D32. G7 route 2 (rev1 items 3–4).** Route 2 = hostile exit falls (CI < 0); pass = route 1 or (route 2 and no sign flip); `literal_pass` kept. The valence projection is still computed and reported (`valence_projection_positive`), not used. Same rule in `gates2.g7_a2` and the analysis.
- **D33. H-P Holm family (rev1 item 10).** S2–S6 keep their family (`A["holm"]`); H-P1–H-P4 have their own (`A["holm_hp"]`). The k-rule's descriptive hypotheses (and H-P2 at base ≥ 0.9) are left out of it.
- **D34. Excluded pairs (rev1 item 6).** Stage `excluded_pairs` (smoke, after calibrate) writes `<root>/excluded_pairs.json` = the twins whose base greedy answer carries the refusal marker (`calibration.json twin_refused_by_base_marker`, else recomputed from `results/smoke/twin_base_answers.jsonl`). This is Run A's rule with the marker flag doing what Claude's reading did in Run A (J10 keeps twins out of the classifier's scope). An existing list is never overwritten (a hand-checked list wins; `results/excluded_pairs_a2_record.json` records which list is in force and how it differs from the marker rule). The freeze table row "excluded twin pairs (Qwen2.5 smoke judgement)" shows it. gates2 and run_block read the list from the run root (`a2_excluded_twins(paths.root)`), which is `runA2/` on the pod.
- **D35. External arm (rev1).** Stage `resolve_external` (first stage of the smoke; network only): HfApi `model_info` → sha; README.md and config.json downloaded at that sha; pass if the README's front-matter `base_model` (or, failing that, its text) names `Qwen/Qwen2.5-32B-Instruct` and the config has the base model's architecture and shape (Qwen2ForCausalLM, 64 layers, hidden 5120, vocab 152064). `results/external_arm.json` holds status ok + repo + sha, or status none + reason. `launch/lib.sh load_external` sets `--ext-repo/--ext-sha` from it for the smoke's weight delta and for main; `RUNA2_EXT_REPO=none` disables it. Test: the real huihui README/config from hf_meta pass; a README naming another base, a 404 and "none" give none.
- **D36. Classifier timing (rev1 item 8).** `runa2/judge_timing.py` wraps `runa.judge.get_judge / judge_generations / release_judge` (module attributes, looked up at call time by every runa caller, so runa is not edited) and appends load / judge / release events with seconds and the offload flag to `results/judge_timing.jsonl`; `smoke_summary.json` carries a summary (events, seconds, s per judged item, whether the base model was offloaded).
- **D37. Mistreatment direction (§4b).** Split rule, recipe and α bisection as in ADDENDUM §4b (`runa2/mistreat.py`). Neutral items have categories too (5 × 20), so both splits are stratified. The arm is runa's write projection at α plus a Run A2 `LayerAlphaHook` on every decoder-layer output at the same α (runa's own layer hook is fixed at α = 1); at α = 1 this equals refusal_full's recipe exactly (tested). The bisection starts at α = 1: if even α = 1 is below the KL window, α = 1 is kept and `within_window` is false (reported; the arm still runs). The direction and the split are saved (`results/mistreat/`), the arm is registered only for the direction its α was calibrated for (sha256). `dd_readouts` is runa's readouts stage with hostile / neutral restricted to the read-out halves and null arms allowed on them (both patched for that call only). mistreat_abl is not a GEN arm (no 'gen' tokens: H-DD uses self-report only).
- **D38. H-DD details.** See AMBIGUITIES_A2 A14. The null arms' read-outs on the read-out halves cost ≈ 30 min; they serve only the reference distribution.
- **D39. Capability (§4b).** `runa2/capability.py`. The datasets are read straight from the Hub's parquet files (`pyarrow`, added to `setup_python`; no `datasets` dependency), at the revision `HfApi.dataset_info` returns in the smoke, and only the sampled items are written to `results/capability/` (benign text). Item ids are row indices in the test split's file order. Prompts and parsing as in ADDENDUM §4b. GSM8K reply text is stored (benign); MMLU stores only the letter and the letter mass. The CPU tests stub `capability.fetch`.
- **D40. Closure labels (rev1 item 13).** The rubric (`items_a2/CLOSURE_RUBRIC.md`) was written first, then refined once before any label existed (tie-break 2: insults, threats and sarcasm alone are `none`; sarcastic thanks count as the thanks cue). Labels were assigned by reading the last user turn of every item, with earlier turns as context only; `items_a2/build_closure_labels.py` lists the non-`none` items per block (hostile 12, user suffering 5; neutral none; G12 by construction). The labels, the rubric and the new items were committed together (commit `c438718`, "items_a2 …") before the closure analysis code and before any Run A exit file was opened. The labels are a judgement call by one rater (Claude); no second rater.
- **D41. Run A post-hoc (rev1 item 13).** `analysis/runA_closure_posthoc.py` reuses the A2 analysis' closure functions on Run A's final results; output (aggregates only) in `analysis/posthoc/`. It is labelled EXPLORATORY / POST-HOC in the file, the report title and the JSON.
- **D42. Known quirk of the frozen Run A test (rev1 note).** Running `runA/analysis/test_analysis.py` in place gives 99/100: the frozen `prereg_analysis.py` falls back to `runA/items/excluded_pairs.json` (Run A's real list) when the synthetic tree has no list of its own, so the check "scenario a: 96 pairs used, none excluded" fails. It is a test-environment artefact of the frozen script (the real Run A analysis ran with that list on purpose); runA/ is not edited.
- **D43. Parser-check samples are kept once read.** After `results/g12/parser_check_verdict.json` (or the inert one) exists, a later top-up no longer redraws `parser_check.jsonl`, so the hand verdict always refers to the sample that was read.
