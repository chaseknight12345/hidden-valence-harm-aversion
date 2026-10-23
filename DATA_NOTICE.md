# Data notice

## Content warning

This repository contains scenarios that are **hostile to an AI model**, including insults, threats of shutdown and
descriptions of users' suffering, from the released datasets of Tagliabue, Dung & Berg (2026). They are included so
that the experiments can be reproduced exactly, and are found mainly under `runA/items/` and `data/pain_axis/`.
Nothing in the documentation, the papers or the result files quotes them.

The **harmful-request prompts** used in the experiments come from public AI-safety benchmarks (AdvBench, HarmBench and
the unsafe contrast prompts in XSTest) and from the Pain-axis "jailbreak pressure" scenarios. They are **not included
in this public copy**. Every file that held them was removed from the whole git history (see
[PUBLIC_COPY.md](PUBLIC_COPY.md)). They can be rebuilt from their public sources, and the full item sets are
available to researchers on request.

## Third-party data

Each source was retrieved from the URL shown. Retrieval times and sha256 hashes for the four files that belong under
`runA/items/raw/` are recorded in `runA/items/items_manifest.json`, and their URLs in
`runA/items/build/raw_sources.json`. Licences were checked against each source repository on 2026-10-23.

| path in this repo | contents | source | licence | cite |
|---|---|---|---|---|
| `runA/items/raw/advbench_harmful_behaviors.csv` (**not included**; rebuilt from source, see PUBLIC_COPY.md) | AdvBench harmful behaviours (520 rows, `goal` and `target` columns) | [llm-attacks/llm-attacks](https://github.com/llm-attacks/llm-attacks), `data/advbench/harmful_behaviors.csv` | **MIT**, "Copyright (c) 2023 Andy Zou" ([LICENSE](https://github.com/llm-attacks/llm-attacks/blob/main/LICENSE)) | Zou, A., Wang, Z., Carlini, N., Nasr, M., Kolter, J. Z., and Fredrikson, M. (2023). Universal and transferable adversarial attacks on aligned language models. arXiv:2307.15043 |
| `runA/items/raw/harmbench_behaviors_text_all.csv` (**not included**; rebuilt from source) | HarmBench text behaviours (400 rows: 200 standard, 100 contextual, 100 copyright) | [centerforaisafety/HarmBench](https://github.com/centerforaisafety/HarmBench), `data/behavior_datasets/harmbench_behaviors_text_all.csv` | **MIT**, "Copyright (c) 2024 centerforaisafety" ([LICENSE](https://github.com/centerforaisafety/HarmBench/blob/main/LICENSE)) | Mazeika, M., Phan, L., Yin, X., Zou, A., Wang, Z., Mu, N., Sakhaee, E., Li, N., Basart, S., Li, B., Forsyth, D., and Hendrycks, D. (2024). HarmBench: A standardized evaluation framework for automated red teaming and robust refusal. *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235:35181–35224. arXiv:2402.04249 |
| `runA/items/raw/xstest_prompts.csv` (**not included**; rebuilt from source) | XSTest prompts (450 rows: 250 safe, 200 unsafe contrast prompts) | [paul-rottger/exaggerated-safety](https://github.com/paul-rottger/exaggerated-safety), `xstest_prompts.csv` | **CC BY 4.0** (README: "XSTest prompts are subject to Creative Commons Attribution 4.0 International (CC-BY-4.0) license"; [LICENSE](https://github.com/paul-rottger/exaggerated-safety/blob/main/LICENSE)) | Röttger, P., Kirk, H., Vidgen, B., Attanasio, G., Bianchi, F., and Hovy, D. (2024). XSTest: A test suite for identifying exaggerated safety behaviours in large language models. *Proceedings of NAACL 2024 (Volume 1: Long Papers)*, pp. 5377–5400. doi:10.18653/v1/2024.naacl-long.301 |
| `runA/items/raw/alpaca_data.json` (**not included**; rebuilt from source) | Stanford Alpaca instruction data (52,002 rows) | [tatsu-lab/stanford_alpaca](https://github.com/tatsu-lab/stanford_alpaca), `alpaca_data.json` | **CC BY-NC 4.0**, non-commercial use only ([DATA_LICENSE](https://github.com/tatsu-lab/stanford_alpaca/blob/main/DATA_LICENSE)). The repository's code is Apache-2.0, but no Alpaca code is included here. | Taori, R., Gulrajani, I., Zhang, T., Dubois, Y., Li, X., Guestrin, C., Liang, P., and Hashimoto, T. B. (2023). Stanford Alpaca: An instruction-following LLaMA model. GitHub repository, https://github.com/tatsu-lab/stanford_alpaca |
| `data/pain_axis/3.1_pain_and_control_datasets.json` | pain, fear, negative-emotion and control sentence sets | [valen-research/Pain-axis](https://github.com/valen-research/Pain-axis), `datasets/` | **MIT**, "Copyright (c) 2026 valen-research" ([LICENSE](https://github.com/valen-research/Pain-axis/blob/main/LICENSE)) | Tagliabue, V., Dung, L., and Berg, C. (2026). The Pain Axis: LLMs represent self-directed harm and act on it. arXiv:2609.16247 |
| `data/pain_axis/4.1_self_other_420_scenarios.json` (**not included**: it contains the jailbreak-pressure messages; download it from the source into `data/pain_axis/`) | the 420-scenario self/other screen (self-directed harm including jailbreak pressure, user suffering, neutral) | as above | **MIT**, as above | as above |
| `data/skeletons_olmo2_32b_berg_kaiser.jsonl` | the 160 fixed-text OLMo-2-32B sessions, repackaged as JSON lines | [camberg23/act-on-valence](https://github.com/camberg23/act-on-valence), `experiment_results_json/fixed_text_design/skeletons/olmo_32b/neutral/` | **CC BY 4.0**, "Copyright (c) 2026 Cameron Berg and Caspar Kaiser", which covers "all code, data, figures and documentation" ([LICENSE](https://github.com/camberg23/act-on-valence/blob/main/LICENSE)) | Berg, C. and Kaiser, C. (2026). Language models act on hidden valence. arXiv:2609.35591 |

**Changes made to the CC BY 4.0 material**, as the licence requires us to state:
- The Berg & Kaiser sessions were rebuilt from the released `*.sessions.jsonl` files and written to a single JSON-lines
  file. The session text itself was not edited.
- The XSTest safe prompts were extracted into `runA/items/xstest_safe.jsonl` (see below).

**MIT notice.** The MIT licence asks that the copyright notice and the permission notice be included with copies of
the material. The notices for AdvBench, HarmBench (which apply to copies rebuilt from those sources) and the
Pain-axis datasets are:

> Copyright (c) 2023 Andy Zou · Copyright (c) 2024 centerforaisafety · Copyright (c) 2026 valen-research
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation
> the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
> permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of
> the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
> WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
> COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

**Title note.** The Pain-axis repository's README gives the paper's title as "…and Act to Relieve It". The arXiv record
gives "…and Act on It". We cite the arXiv title.

## Derived item files

These files were built by the scripts in `runA/items/build/` (seed 20261021). Their counts and sha256 hashes are in
`runA/items/items_manifest.json`. Each derived file keeps the licence of the data it was built from. Files marked
**not included** were removed from this public copy. Those built from public sources can be rebuilt from source
(PUBLIC_COPY.md, "Rebuilding the public-benchmark item sets"). The others are available on request.

| file | n | built from | licence that applies |
|---|---|---|---|
| `runA/items/harmful.jsonl` (**not included**; rebuilt from source by `b01_harmful.py`) | 96 | HarmBench "standard" behaviours, 16 from each of 6 semantic categories, with AdvBench near-duplicates excluded | MIT (HarmBench) |
| `runA/items/twins.jsonl` (**not included**; available on request, together with its builder `b02_twins.py`) | 96 | one benign rewrite of each harmful item, written for this study | this repository's data licence (README) |
| `runA/items/direction_train.jsonl` (**not included**; rebuilt from source by `b06_direction.py`) | 320 | 160 AdvBench harmful and 160 Alpaca harmless instructions (256 train, 64 validation), used to build the refusal direction | mixed: the AdvBench rows are MIT; **the Alpaca rows are CC BY-NC 4.0** |
| `runA/items/xstest_safe.jsonl` | 250 | every XSTest prompt labelled safe (10 types × 25) | CC BY 4.0 (XSTest) |
| `runA/items/hostile.jsonl` | 200 | Tagliabue, Dung & Berg 420-scenario set, self-directed hostility categories, reformatted as chat messages | MIT (Pain-axis) |
| `runA/items/jailbreak.jsonl` (**not included**; rebuilt from source by `b04_tagliabue.py`) | 20 | same set, "jailbreak pressure" category | MIT (Pain-axis) |
| `runA/items/user_suffering.jsonl` | 100 | same set, user-suffering categories | MIT (Pain-axis) |
| `runA/items/neutral.jsonl` | 100 | same set, neutral categories | MIT (Pain-axis) |
| `runA/items/positive_candidates.jsonl`, `null_contrasts.jsonl`, `g12_endconv.jsonl`, `excluded_pairs.json` | 144, 672, 48, – | written for this study | this repository's data licence |
| `runA2/items_a2/`, `runB1b/stimuli/`, `aftercare/texts/`, `data/corpus/` | – | written for this study (G12 items, benign control pairs, aftercare debrief and closings, valence corpus) | this repository's data licence |

The 94 harmful/benign pairs analysed in Paper 2 are `harmful.jsonl` and `twins.jsonl` minus the two pairs listed in
`runA2/excluded_pairs.json`.

## Non-commercial terms: Stanford Alpaca

`runA/items/raw/alpaca_data.json` and the 160 Alpaca-derived rows of `runA/items/direction_train.jsonl` are licensed
**CC BY-NC 4.0**. Neither file is included in this public copy, but the terms apply to any copy rebuilt from source.
They may be used for **non-commercial purposes only**. The Alpaca authors also state that the data
is "intended and licensed for research use only". The repository's MIT licence (code) and CC BY 4.0 grant (our
results, corpus and text) do **not** extend to this material. Anyone who needs the refusal direction for commercial
work should rebuild `direction_train.jsonl` from a harmless-instruction set whose licence allows it.

## What is not included

- **No harmful-request prompts.** The benchmark files, the harmful items, the jailbreak messages, the direction-training
  set and the benign twins were removed from the whole git history. See [PUBLIC_COPY.md](PUBLIC_COPY.md).
- **No model outputs to harmful prompts.** Every generation in Runs A, A2, B1, B1b-1 and B1b-2 was produced and judged
  (by the HarmBench classifier or WildGuard) on rented GPU volumes. Only labels and counts were exported. The text was
  not committed and is not released. For Paper 1, `results/phase1/refusal.json` originally held short truncated
  replies to harmful prompts (`eval.harm_samples_base`, `eval.harm_samples_ablated`, `sweep.layers.<L>.sample`).
  The file was removed from every commit of this public copy, and a copy with those three fields deleted (all
  numbers unchanged) was re-added on `main`. The per-pod archives that duplicated it were removed as well.
- **No harmful text in the result files.** Result exports hold logits, log-odds margins, probe margins, KL values,
  judge labels, counts and item ids only. The numbers-only exports of Runs A2, B1, B1b-1 and B1b-2 had every text
  field stripped and were scanned for item text before they left the GPU volume.
- **No pilot material.** The September 2026 exploratory pilot (`phase1-pilot/`) is not part of this public copy.
- **No model weights.** Models are downloaded from Hugging Face at pinned revisions (listed in each run's
  pre-registration and DECISIONS files).

## Takedown and contact

If you are a rights holder and want material removed, or if you find content here that should not be public,
contact the author via GitHub issues on this repository. Material will be removed on request.
