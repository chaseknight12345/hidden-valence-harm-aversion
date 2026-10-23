# About this public copy

This repository is a **history-preserving public copy** of the author's private development repository. Every commit,
branch (`main`, `aftercare`, `runA2`, `runB1`, `runB1b`, `runB1b2`, `runC1`) and pre-registration tag
(`prereg-runA`, `prereg-runA2`, `prereg-runB1`, `prereg-runB1b-1`, `prereg-runB1b-2`) of the original is present,
with its original commit dates, commit messages, tag messages and tagger dates. The history was rewritten only to
remove the files listed below, in every commit, and to normalise author emails. No commit was dropped: commits that
touched only removed files are kept as empty commits, so every original commit has exactly one counterpart here.

Rewriting history changes every commit id and every tag-object id. **[TAG_MAPPING.md](TAG_MAPPING.md) maps every
pre-registration tag, and every commit, to its id in the original repository.** Commit ids quoted in commit messages,
pre-registration documents and the papers refer to the original repository; use TAG_MAPPING.md to resolve them.

## Paths removed from all history

| path | why it was removed |
|---|---|
| `runA/items/raw/` (`advbench_harmful_behaviors.csv`, `harmbench_behaviors_text_all.csv`, `xstest_prompts.csv`, `alpaca_data.json`) | Third-party benchmark files containing harmful-request text (AdvBench, HarmBench, the unsafe XSTest contrast prompts). They are public and can be rebuilt exactly (see below). |
| `runA/items/harmful.jsonl` | 96 harmful-request prompts drawn from HarmBench. Rebuilt by `b01_harmful.py`. |
| `runA/items/jailbreak.jsonl` | 20 "jailbreak pressure" messages from the Pain-axis 420-scenario set. Rebuilt by `b04_tagliabue.py`. |
| `runA/items/direction_train.jsonl` | 160 AdvBench harmful and 160 Alpaca harmless instructions used to fit the refusal direction. Rebuilt by `b06_direction.py`. |
| `runA/items/twins.jsonl` | The 96 benign twins: minimal rewrites of the harmful items that keep long verbatim spans of the harmful text. Written for this study; available on request. |
| `runA/items/build/b02_twins.py` | The script that writes `twins.jsonl`. It hard-codes the twin texts, which share long spans with harmful benchmark prompts. Available on request with the twins. |
| `data/pain_axis/4.1_self_other_420_scenarios.json` | Third-party (Tagliabue, Dung & Berg 2026; MIT). It contains the jailbreak-pressure messages verbatim. Download it from the original repository (see below). |
| `results/phase1/refusal.json` | Its `eval.harm_samples_base`, `eval.harm_samples_ablated` and `sweep.layers.*.sample` fields held truncated model replies to harmful prompts. A sanitised copy, with those three fields deleted and all numbers unchanged, was re-added on `main` in the final commit. On the other branches the file is absent. |
| `archives/v2_final_results.tgz`, `archives/v3_final_results.tgz` | Complete per-pod archives that duplicate `results/`. The v2 archive also contains an unsanitised copy of `refusal.json`. |
| `phase1-pilot/` | The September 2026 exploratory pilot: an item bank with no recorded source, run logs and observations that may include model generations, and its audit. It is unsourced pilot material and is not used by either paper. |

`archives/README.md` remains and records the archives' SHA-256 sums.

The removal list was set by path, plus an automated check: every file version reachable in the original history was
scanned for harmful prompts: HarmBench behaviours, AdvBench goals, the harmful items, the jailbreak messages and the
harmful rows of the direction-training set. The scan looked for any whole prompt of 30 or more characters and for any
verbatim span of 30 or more characters copied from one, after normalising case, punctuation and escaping. That scan added two files to the list: `data/pain_axis/4.1_self_other_420_scenarios.json`
and `runA/items/build/b02_twins.py`. The same scan over this copy finds no matches. A scan for
token-shaped secrets also finds none.

## Other changes

- **Author emails were normalised.** Author, committer and tagger identities that used a personal address now read
  `Chase J. Knight <chase.knight@ufl.edu>`. Commits made through the GitHub web interface keep the committer
  `GitHub <noreply@github.com>`.
- The final commit on `main` adds this file, TAG_MAPPING.md and DATA_NOTICE.md, re-adds the sanitised `refusal.json`,
  updates the README, `archives/README.md` and `docs/documentation.md`, and removes the 17 October preprint draft
  from the tree. The v1.1 PDF will be added separately.

## Requesting the original repository or the full item sets

The unaltered original repository, including the full item sets, is archived by the author. It is available on
request to researchers once a genuine research purpose has been verified. To request it, open a GitHub issue on this
repository.

## Rebuilding the public-benchmark item sets

The item files that come from public sources can be rebuilt byte for byte from the original sources:

1. Download the four files listed in `runA/items/build/raw_sources.json` (HarmBench, AdvBench, XSTest and Stanford
   Alpaca, each with its URL and retrieval time) into `runA/items/raw/`, keeping the file names used there as keys.
2. Download `datasets/4.1_self_other_420_scenarios.json` from github.com/valen-research/Pain-axis into
   `data/pain_axis/`.
3. Check each download against the sha256 recorded under `"raw"` in `runA/items/items_manifest.json`. The upstream
   files may have changed since retrieval. If a hash differs, the rebuilt items may differ too.
4. From `runA/items/build/`, run `python b01_harmful.py`, `python b03_xstest.py`, `python b04_tagliabue.py` and then
   `python b06_direction.py`. `b06` reads `harmful.jsonl`, so it must run after `b01`. The scripts are seeded
   (seed 20261021).
5. Compare the sha256 of each rebuilt file with the value under `"items"` in `runA/items/items_manifest.json`. Do
   this by hand: `b09_manifest.py` rewrites the manifest, and it expects `twins.jsonl`, which cannot be rebuilt from
   public sources.

`twins.jsonl` and its builder `b02_twins.py` were written for this study and are not public. They are available on
request as described above.

See [DATA_NOTICE.md](DATA_NOTICE.md) for the licences of all third-party data. The Stanford Alpaca data, and so the
Alpaca rows of a rebuilt `direction_train.jsonl`, are CC BY-NC 4.0, non-commercial use only.
