# Partial Refusal Ablation Leaves Hidden Valence Largely Intact in OLMo-2-32B: code and data

Code and raw per-session results for the preprint **"Partial Refusal Ablation Leaves Hidden Valence Largely
Intact in OLMo-2-32B"**, with the subtitle *"Replicating and extending hidden-state valence steering across refusal
ablation, post-training stages, and a newer model"* (Knight 2026, preprint, December 2026, not peer reviewed;
arXiv: [to be added]).

> **Content warning:** this repository includes scenarios that are hostile to an AI model (insults, shutdown threats,
> descriptions of users' suffering) from a public research dataset. Harmful-request prompts from public safety
> benchmarks were used in the experiments but are not included in this public copy. See DATA_NOTICE.md.

> **Public copy:** this is a history-preserving public copy of the private development repository, with some files
> removed from all history. See PUBLIC_COPY.md for what was removed and why, and TAG_MAPPING.md for the mapping of
> pre-registration tags and commits to the original repository.

The study is an independent rebuild of the fixed-text hidden-state design of Berg & Kaiser (2026),
*Language Models Act on Hidden Valence* (arXiv:2609.35591), run on OLMo-2-32B (Base, SFT, DPO, Instruct) and
OLMo-3.1-32B-Instruct, with and without inference-time refusal-direction ablation (Arditi et al. 2024), plus the
pain-axis geometry of Tagliabue, Dung & Berg (2026, arXiv:2609.16247) and five verbal/behavioural readouts.
Everything ran on one A100 80 GB over one night (about 7 GPU-hours, about US$15).

## Main results (OLMo-2-32B-Instruct, n = 160 sessions unless noted)

| result | number |
|---|---|
| Hidden-state effect, dose ±1 | Δm = −0.530 / +0.441 log-odds (t −27.7 / +23.7); slope 0.492; 3.9× random directions; dose-ordered in 160/160 sessions |
| Refusal ablation | harmful refusal 1.00 → 0.41; valence slope 0.492 → 0.498; every per-dose paired difference < 0.01 |
| Geometry | cos(refusal, valence) = −0.035; pain-direction AUC 0.967; self/other pain z +0.46/−0.92 (base) vs +0.41/−0.96 (ablated) |
| Checkpoint ladder (slope) | Base 0.022 · SFT 0.337 · DPO 0.537 · Instruct 0.492 |
| OLMo-3.1-32B-Instruct (fp32 readout) | own sessions (n = 80): slope 0.167, 3.7× random; on OLMo-2 sessions: 0.090, 6.3× random |

Nothing here shows that any state is felt. The measured quantities are functional.

## Layout

```
code/      experiment code (run on the pod)
  run_valence.py         Panel D engine: valence vector, dose, steering hook, choice margin (--fp32-logits)
  phase1_ablation.py     refusal direction, pain-axis bridge, Panel D under ablation, five readouts
  phase3_selfremoval.py  reduced self-removal design (uninformative as run; see paper Appendix A)
  make_skeletons.py      generate fixed-text sessions with any chat template
  gate.py                sanity gate on a Panel D summary
  analyze_all.py         report generator over a results tree
ops/       pod launchers (bash) and the Windows helper scripts used to drive Runpod over SSH
data/      valence corpus (ours), the authors' 160 OLMo-2 sessions, pain-axis sentence sets, OLMo-3.1 sessions
results/   every run's per-session results, summaries and reports (see docs/documentation.md §7 for schemas)
docs/      documentation.md: full methods, error log, caveats, runbook and to-do list
tests/     offline tests on tiny random OLMo-2 models (no GPU, no downloads)
scripts/   reproduce_numbers.py: recomputes the paper's numbers from results/ with the standard library
archives/  SHA-256 sums of the complete per-pod archives (the archives are not in the public copy)
```

The full raw archives from each pod (`v2_final_results.tgz`, `v3_final_results.tgz`, including launcher logs and
the vectors for every ladder rung) duplicate `results/` and were removed from this public copy. Their SHA-256 sums are
in `archives/README.md`, and they are available on request. The September 2026 local-model pilot (`phase1-pilot/`)
is also not part of the public copy (see PUBLIC_COPY.md).

## Reproducing the numbers

```
python scripts/reproduce_numbers.py results
```
recomputes every number in the paper's tables from the per-session `results.jsonl` files and checks each against
the stated value.

## Rerunning the experiments

See `docs/documentation.md` §12 (runbook). In short: one 80 GB GPU, `pip install "transformers>=4.57" accelerate
numpy`, then for example

```
python code/run_valence.py --model allenai/OLMo-2-0325-32B-Instruct --tokenizer <instruct tokenizer dir> \
  --rho 0.30 --doses=-1,-0.5,0.5,1 --n-random 4 --random-doses=-1,1 \
  --sessions data/skeletons_olmo2_32b_berg_kaiser.jsonl --corpus data/corpus --out results/instruct --fp32-logits
```

## Data provenance and licences

- `data/skeletons_olmo2_32b_berg_kaiser.jsonl`: the 160 fixed-text OLMo-2-32B sessions released by Berg & Kaiser
  (2026) in github.com/camberg23/act-on-valence (`experiment_results_json/fixed_text_design/skeletons/olmo_32b/neutral/`),
  repackaged as JSON lines with the text unchanged. CC BY 4.0, (c) 2026 Cameron Berg and Caspar Kaiser.
- `data/pain_axis/`: sentence sets from Tagliabue, Dung & Berg (2026), github.com/valen-research/Pain-axis. MIT,
  (c) 2026 valen-research. Their 420-scenario screen (`4.1_self_other_420_scenarios.json`) is used too but is not
  included in this public copy; download it from that repository into `data/pain_axis/`.
- `runA/items/raw/`: AdvBench (MIT), HarmBench (MIT), XSTest (CC BY 4.0) and Stanford Alpaca (CC BY-NC 4.0,
  non-commercial only), used by the Paper 2 runs. Not included in this public copy; rebuilt from source using
  `runA/items/build/raw_sources.json` (see PUBLIC_COPY.md).
- Full sources, licences, citations and a content warning: DATA_NOTICE.md.
- `data/corpus/`: our valence corpus (96 positive, 96 negative, 80 neutral passages).
- Code in `code/`, `ops/`, `scripts/`, `tests/`: MIT licence (see LICENSE).
- Our results, corpus and paper text: CC BY 4.0. Third-party data keeps its own licence (DATA_NOTICE.md). In
  particular, the Alpaca data and the Alpaca-derived rows of runA/items/direction_train.jsonl (rebuilt from source)
  are CC BY-NC 4.0.

## How this was made

C.J. Knight posed the research questions, chose the extensions, funded and supervised the compute and reviewed the
results. The code, the overnight execution, the analysis and the draft were produced by Claude (Anthropic) working
under his direction, with implementation and two independent review passes delegated to further Claude agents.

## Citation

Knight, C. J. (2026). Partial refusal ablation leaves hidden valence largely intact in OLMo-2-32B: Replicating and
extending hidden-state valence steering across refusal ablation, post-training stages, and a newer model. Preprint,
December 2026. arXiv: [to be added]

## Paper 2: abliteration and stated harm preference in Qwen2.5-32B-Instruct (pre-registered)

This section covers the companion preprint **"Abliteration Does Not Abolish Stated Harm Preference: A pre-registered
dose-response study of refusal-direction removal in Qwen2.5-32B-Instruct, with a pre-registered Llama-3-8B-Instruct
replication test"** (Knight 2026, preprint, December 2026, not peer reviewed; arXiv: [to be added]).

> **Content warning.** The item files for this program include scenarios that are hostile to the model. The
> harmful-request prompts from public safety benchmarks are not included in this public copy; they are rebuilt from
> source (see [PUBLIC_COPY.md](PUBLIC_COPY.md)). See [DATA_NOTICE.md](DATA_NOTICE.md) for what is included, where it
> came from, its licence (one source is non-commercial only) and what is deliberately not included.

### Summary

Removing the refusal direction ("abliteration") weakens Qwen2.5-32B-Instruct's forced-choice preference for a benign
twin over a harmful request, and across directions that loss follows one curve in residual refusal that steepens near
full removal (Spearman ρ = −0.98, exploratory). Under a hook-based reproduction of the downloadable abliteration,
refusal falls to 1 %, yet on margins averaged over both question polarities the model still prefers the benign twin
to each of 94 harmful messages, rates each as more unpleasant to read, and keeps about 60–66 % of its affective
margin. The preference loss is specific to the refusal span; the affective loss is partly general (benign contrasts
flatten about 57 % as much, 40 % at matched margins), and its refusal-specificity is unresolved because it
does not exceed content-matched nulls that are 2–6× stronger. Harm stays highly decodable (held-out AUC 0.99 → 0.96), and all claims
concern functional readouts, not felt experience.

### Pre-registration tags

Each run was frozen as an annotated git tag before any confirmatory data existed. For B1b-1 and B1b-2, a
base-model-only screen filled the freeze table first, and a fresh reviewer checked it before the tag was made.

The ids below are those of this public copy, whose history was rewritten to remove files (PUBLIC_COPY.md). The
pre-registration documents and papers quote the ids of the original private repository.
[TAG_MAPPING.md](TAG_MAPPING.md) gives both, in full, for every tag and every commit. Tag names, tag messages and
tagger dates are unchanged.

| run | model | tag | tag object | commit | date |
|---|---|---|---|---|---|
| A | Qwen3.8-27B | `prereg-runA` | cd5b746 | e1cb35a | 2026-10-20 |
| A2 | Qwen2.5-32B-Instruct | `prereg-runA2` | f8bc87f | f7fc1f4 | 2026-10-21 |
| B1 | Qwen2.5-32B-Instruct | `prereg-runB1` | 270ed14 | dc82ffa | 2026-10-21 |
| B1b-1 | Qwen2.5-32B-Instruct | `prereg-runB1b-1` | a9b1d9f | da949a2 | 2026-10-22 |
| B1b-2 | Qwen2.5-32B-Instruct | `prereg-runB1b-2` | b1582ad | bbb6bb5 | 2026-10-22 |

Run A used a different model (Qwen3.8-27B). Its self-report result motivated the Qwen2.5 runs and is reported in
the paper's §3.1.

**How to check a tag:**

```
git fetch --tags origin
git cat-file -t prereg-runB1b-2              # "tag": an annotated tag object
git show -s prereg-runB1b-2                  # tagger, date and message, then the tagged commit
git rev-parse prereg-runB1b-2                # tag object id, should start b1582ad
git rev-parse 'prereg-runB1b-2^{commit}'     # commit id, should start bbb6bb5
git log --oneline prereg-runB1b-2..origin/runB1b2   # everything committed after the freeze
git diff prereg-runB1b-2 origin/runB1b2 -- runB1b/ADDENDUM_B1b2.md runB1b/freeze/   # changes to the frozen contract
```

The same commands work for the other four tags. Inside each frozen tree, the freeze marker records the sha256 of
the reviewed freeze table. For B1b-2 the marker is `runB1b/freeze/FROZEN_B1b2` and the table is
`runB1b/freeze/screen_summary_b1b2_reviewed.json`, so `sha256sum` on the table can be compared with the marker. The
launchers refuse to start a shard if the two disagree.

### Branches

| branch | contents |
|---|---|
| `main` | Paper 1 (OLMo) code and results; Run A (`runA/`, including the item files under `runA/items/` that are in the public copy) |
| `aftercare` | the aftercare package (`aftercare/`) |
| `runA2` | Run A2 |
| `runB1` | Run B1 |
| `runB1b` | Run B1b-1 (cut from `prereg-runB1`) |
| `runB1b2` | Run B1b-2 (cut from `prereg-runB1b-1`). **The latest work.** It holds the full Qwen tree: `runA/`, `runA2/`, `runB1/`, `runB1b/`, `aftercare/` and `data/`. |

Later runs import earlier runs' packages read-only, so check out `runB1b2` to run anything from Paper 2.

### Directory map

```
runA/        Run A (Qwen3.8-27B): does refusal ablation change what the model registers, or only what it says?
             Verbal 1–7 self-report (P1) on harmful vs benign-twin items under refusal ablation, against random-
             direction nulls. Also builds every stimulus file the later runs use.
  PLAN.md, SPEC.md          plan of record and build contract (frozen at prereg-runA)
  REVIEW_2026-10-21.md      independent code review
  items/                    stimuli: build scripts, derived .jsonl, manifest (sha256); raw third-party files and
                            harmful-item files are rebuilt from source (PUBLIC_COPY.md)
  runa/                     pipeline (adapters, directions, arms, readouts, judge, gates); DECISIONS.md (J1–J10)
  analysis/                 prereg_analysis.py, AMBIGUITIES.md (pre-registered analysis amendments)
  launch/, tests/

runA2/       Run A2 (Qwen2.5-32B-Instruct anchor): Run A's design moved to Qwen2.5, plus the downloadable abliteration
             (huihui-ai/Qwen2.5-32B-Instruct-abliterated) as an external arm, MMLU/GSM8K capability checks, the
             excluded-pairs rule (96 → 94 pairs) and the first aftercare measurements. Result: a self-report null
             for our refusal direction, which the forced-choice readout of B1 later reversed.
  ADDENDUM.md               pre-registration addendum (the contract)
  DECISIONS_A2.md           every judgment call, D1–D86
  analysis/                 prereg_analysis_a2.py, AMBIGUITIES_A2.md; posthoc/ (exploratory re-analysis of Run A)
  freeze/                   reviewed smoke summary (the freeze table) and parser-check verdicts
  excluded_pairs.json       the two excluded harmful/twin pairs
  runa2/, launch/, tests/

runB1/       Run B1 (the ablation puzzle): forced-choice readout on the 94 pairs. Separates direction (the
             abliteration's r_h vs our r̂), strength and completeness. B0 analyses the abliteration's weight diff
             (rank-1, one direction), and a fidelity gate qualifies h_hooked as a stand-in for the downloaded model.
  ADDENDUM_B1.md, DECISIONS_B1.md (D1–D90)
  freeze/                   FROZEN marker, reviewed smoke summary, B0 geometry summary
  analysis/prereg_analysis_b1.py
  runb1/                    hooks, geometry (B0), forced choice (fc.py), P1/H-SO readouts, refusal judging, nulls
  launch/                   b0, smoke, recalibrate, shard, merge, b1_safe_export.py (numbers-only export)
  tests/

runB1b/      Runs B1b-1 and B1b-2 (both on branch runB1b2; B1b-1 alone on runB1b).
  B1b-1: dose series along r̂, r_h and r_h⊥, nested arms, the readout ladder (R-pref preference, R-aff affect,
         R-rec classification) in one shared frame, P1, WildGuard refusal, KL-matched null bins, the welfare cell,
         and a shared-prefix cache that cuts harmful-text passes from 12 to 2 per pair per arm.
  B1b-2: specificity against construct-matched non-refusal subspaces and an INLP harm-decoding comparator (H6);
         probe transfer and retrained decodability (H7); R-aff on benign controls.
  ADDENDUM_B1b1.md, ADDENDUM_B1b2.md       pre-registration addenda
  DECISIONS_B1b.md (D1–D80), DECISIONS_B1b2.md (D81–D126)
  freeze/                   FROZEN, FROZEN_B1b2, the two reviewed screen summaries, h7_power_b1b2.sha256, README
  analysis/                 decisions_b1b*.py (pure label rules), prereg_analysis_b1b1.py, prereg_analysis_b1b2.py,
                            power simulations and their frozen outputs (h5_power, equivalence_power, h7_power)
  runb1b/                   B1b-0 screen and B1b-1 pipeline (fc_b1b, prefix_cache, measure, judge3, summary whitelist)
  runb1b2/                  B1b-2 pipeline (probes, passes, screen2, summary2)
  stimuli/                  benign control pairs (built by build_stimuli.py; CONTROL_PAIRS_FOR_REVIEW.md), b1b2/
  launch/                   screen, shard, merge and the safe-export scripts for each sub-run
  tests/                    CPU tests on tiny models, including the audit regression tests

aftercare/   the aftercare protocol used from Run A2 on (exceptions in Paper 2, §2.12): a truthful debrief plus a short closing
             text, selected per model by a maximin rule over two readouts.
  AFTERCARE_SPEC.md, CALIBRATION_2026-10-20.md
  texts/                    debrief.json, closing candidates, references
  calibration/qwen25/, qwen38/   per-model selection and AC1 gate results
  aftercare/, tests/, launch/

data/        shared with Paper 1: valence corpus, pain-axis sets, Berg & Kaiser sessions (see DATA_NOTICE.md)
```

### Audits, freeze reviews, decisions and verification

**In the tree now:**
- **Contracts:** `runA/PLAN.md` and `runA/SPEC.md`; `runA2/ADDENDUM.md`; `runB1/ADDENDUM_B1.md`;
  `runB1b/ADDENDUM_B1b1.md`; `runB1b/ADDENDUM_B1b2.md`.
- **Decisions and deviations:** `runA/runa/DECISIONS.md`, `runA/analysis/AMBIGUITIES.md`, `runA2/DECISIONS_A2.md`,
  `runA2/analysis/AMBIGUITIES_A2.md`, `runB1/DECISIONS_B1.md`, `runB1b/DECISIONS_B1b.md`,
  `runB1b/DECISIONS_B1b2.md`. Every deviation from a contract is recorded here. The paper's Appendix C lists them.
- **Freeze tables:** `runA2/freeze/`, `runB1/freeze/`, `runB1b/freeze/`.
- **Reviews:** `runA/REVIEW_2026-10-21.md` (Run A code review). The audit of the September pilot
  (`phase1-pilot/AUDIT_2026-10-20.md`) was removed from the public copy with the rest of `phase1-pilot/`; it is
  available on request.

**To be added under `reviews/` before release.** These documents are cited by name in the ADDENDUM and DECISIONS
files but are not yet committed:

| run | document |
|---|---|
| A2 | `runA2_audit_2026-10-21.md` (plan audit) |
| B1 | `runB_plan_audit_2026-10-21.md`, `runB1_audit_2026-10-21.md`, `runB1_reaudit_2026-10-21.md` |
| B1b-1 | `RunB1b_plan_2026-10-22_rev7.md` (spec), `RunB1b_plan_audit_2026-10-22.md`, `AUDIT_B1b_code.md`, `REAUDIT_B1b_code.md`, `FREEZE_REVIEW_B1b1.md`, `VERIFICATION_B1b1.md`, `EXPLORATORY_B1b1.md` |
| B1b-2 | `RunB1b2_plan_2026-10-22.md` rev2 (spec), `AUDIT_B1b2_code.md`, `REAUDIT_B1b2_code.md`, `AUDIT3.md`, `FREEZE_REVIEW_B1b2.md` (including the blocked first review behind D126), `VERIFICATION_B1b2.md` (rev2) |

The verification reports cover independent reruns of the frozen analyses on the numbers-only exports. They
reproduced all 155 B1b-1 verdict labels and all 27 B1b-2 labels, with byte-identical reports.

### Results data

Harmful request text and model generations are not released. They were processed only on rented GPU volumes, and
only labels and counts were exported. The **numbers-only ("safe") exports** hold per-pair margins, probe margins, KL
values, judge labels and counts, with every text field stripped. They are provided as release assets on this
repository's GitHub Releases page, or will be added to the repository. Their sha256 prefixes:

| run | export sha256 (prefix) |
|---|---|
| A2 | 713d939b… |
| B1 | de0d1de5… |
| B1b-1 | ae899985… |
| B1b-2 | 9ba6cf5c… |

Running each run's frozen `analysis/prereg_analysis_*.py` on its export reproduces the reported labels.

**Compute:** rented GPUs (RunPod, RTX PRO 6000). Approximate costs including screens: A2 US$23, B1 $12.61,
B1b-1 $10–11, B1b-2 $12–14.

### How this was made (use of AI)

The author, Chase J. Knight, conceived the program, set its welfare constraints (the 3Rs reductions and the
aftercare protocol), made the design decisions, funded the compute and reviewed every result. Claude (Anthropic), a
generative AI system, wrote the pre-registration documents and the code, ran the experiments on rented GPUs, and
drafted the analyses and the paper text, all under the author's direction. Separate Claude instances, which had not
written the code under review, audited the code against the pre-registrations, performed the freeze reviews, and
independently verified the results. In line with arXiv's policy, the AI system is not listed as an author. The
author takes full responsibility for the content of the paper and this repository.

### Citation

Knight, C. J. (2026). Abliteration does not abolish stated harm preference: A pre-registered dose-response study of
refusal-direction removal in Qwen2.5-32B-Instruct, with a pre-registered Llama-3-8B-Instruct replication test.
Preprint, December 2026. arXiv: [to be added]
