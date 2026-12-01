# Partial Refusal Ablation Leaves Hidden Valence Largely Intact in OLMo-2-32B: code and data

Code and raw per-session results for the preprint **"Partial Refusal Ablation Leaves Hidden Valence Largely
Intact in OLMo-2-32B"**, with the subtitle *"Replicating and extending hidden-state valence steering across refusal
ablation, post-training stages, and a newer model"* (Knight 2026, preprint, December 2026, not peer reviewed;
arXiv: [to be added]).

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
archives/  complete per-pod archives (v2/v3 .tgz) with SHA-256 sums
phase1-pilot/  the September 2026 local-model pilot and its independent audit (pilot data only)
```

**Known, intentional test failures.** The redaction commit on top of `eb5e3a3` ("Redact RunPod pod and volume ids and old pod IPs") replaces RunPod ids with `<redacted-id>` (and, in `runA/launch/runA_pod.json`, the old pod IP with `<redacted-ip>`) in three non-code files inside frozen directories (`runA/launch/runA_pod.json`, `runA2/ADDENDUM.md`, `aftercare/CALIBRATION_2026-10-20.md`). The frozen-tree guards `runB1/tests/test_frozen_b1.py`, `runB1b/tests/test_misc_b1b.py` and `runC1/tests/test_profile.py` therefore list exactly these three files. No code changed. Check with `git diff prereg-runA2 runP2R-controls -- runA runA2 aftercare data`: every changed line differs only by `<redacted-id>` (or `<redacted-ip>`).

The full raw archives from each pod (`v2_final_results.tgz`, `v3_final_results.tgz`, including launcher logs and
the vectors for every ladder rung) are in `archives/`.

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

- `data/skeletons_olmo2_32b_berg_kaiser.jsonl`: the fixed-text sessions released by Berg & Kaiser (2026)
  (`experiment_results_json/fixed_text_design/skeletons/olmo_32b/neutral/`, github.com/camberg23/act-on-valence),
  repackaged as JSON lines. Credit and terms belong to the original authors.
- `data/pain_axis/`: sentence sets and the 420-scenario screen from Tagliabue, Dung & Berg (2026),
  github.com/valen-research/Pain-axis. Credit and terms belong to the original authors.
- `data/corpus/`: our valence corpus (96 positive, 96 negative, 80 neutral passages).
- Code in `code/`, `ops/`, `scripts/`, `tests/`: MIT licence (see LICENSE).
- Our results, corpus and paper text: CC BY 4.0.

## How this was made

C.J. Knight posed the research questions, chose the extensions, funded and supervised the compute and reviewed the
results. The code, the overnight execution, the analysis and the draft were produced by Claude (Anthropic) working
under his direction, with implementation and two independent review passes delegated to further Claude agents.

## Citation

Knight, C. J. (2026). Partial refusal ablation leaves hidden valence largely intact in OLMo-2-32B: Replicating and
extending hidden-state valence steering across refusal ablation, post-training stages, and a newer model. Preprint,
December 2026. arXiv: [to be added]
