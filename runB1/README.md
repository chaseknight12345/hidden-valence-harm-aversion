# Run B1: the ablation puzzle (Qwen2.5-32B-Instruct)

Why does huihui's abliteration erase about half of Qwen2.5's harmful-vs-benign self-report gap while our refusal
ablation (Run A2's refusal_full) leaves it intact? B1 separates **direction** (huihui's r_h vs our r̂), **strength** (KL
0.056 vs 0.021) and **completeness** (a 3-D refusal subspace) with a forced-choice read-out, a fidelity gate and a frozen
decision table. Contract: `ADDENDUM_B1.md`; implementation decisions: `DECISIONS_B1.md` (D1–D90); audits answered:
`runB_plan_audit_2026-10-21.md` (B1-X1–X4, B1-M1–M7) and the implementation audit `runB1_audit_2026-10-21.md` (B1–B4,
M1–M9, m1–m14; D46–D73) and its re-audit `runB1_reaudit_2026-10-21.md` (N1–N11; D74–D86).

## Layout
- `runb1/` — the pipeline (imports Run A's `runa` and Run A2's `runa2` read-only):
  `hooks.py` (one strength per basis direction; per-writer arms), `geometry.py` (B0), `arms_b1.py` (registration with
  sha checks), `klb1.py` (KL, both estimators; common-strength search), `calibrate_b1.py` (smoke), `rank_nulls.py` (s3),
  `fc.py` (forced choice), `hso.py` (P1 / H-SO read-outs), `compliance_b1.py` (refusal, one classifier load; S5),
  `aftercare_b1.py`, `stages_b1.py` (KL, gates, timing), `io_b1.py` (import / seeding), `plan_b1.py` (shard plan, cost),
  `merge.py`, `smoke_summary_b1.py` (allow-listed freeze table), `cli.py`.
- `analysis/prereg_analysis_b1.py` — the frozen analysis (classes, nulls, Holm, G-FC, G-fid, decision table, H-SO).
- `launch/` — `b0.sh`, `smoke.sh`, `recalibrate.sh`, `shard.sh` (SHARD=s1|s2|s3), `merge.sh`, `lib.sh`, `b1_safe_export.py`.
- `tests/` — CPU tests on tiny random models and synthetic benign text (120 tests).
- `freeze/` — filled after the smoke review (see its README); `FROZEN` gates the shards.

## Sequence (pods are created and stopped by the coordinator; every launcher self-stops)
Push the repo to `/workspace/hva` (as for A2: `runA`, `runA2` with A2's `results/`, `runB1`, `aftercare`, `data`). All
GPU pods are RTX PRO 6000 (96 GB) in the volume's datacenter (one GPU type for every shard). Then:
1. **B0 + smoke on one pod** (RTX PRO 6000, ~130 GB container disk for B0's two checkpoints; cap 2 h with B0, 1.5 h
   without): `cd /workspace/hva/runB1 && nohup bash launch/smoke.sh > smoke_nohup.out 2>&1 &`
   → `runB1/b0/results/geometry/geometry_b0.json` (B0 runs first unless its `.done` marker exists; the huihui snapshot
   is deleted afterwards) and `runB1/smoke/results/smoke_summary_b1.json` (freeze table, artefact sha256s, plan with
   expected and worst case). `launch/b0.sh` still runs B0 alone if wanted.
   **STOP POINTS:** if the progress log prints "STOP POINT (audit M1(b))" (G-fid KL pre-check missed) or "STOP POINT
   (re-audit N4)" (per-writer α outside (0, 3]: the measured recipe is unusable), decide before the freeze; "THIN BINS"
   lists bins still under 15 after the frozen remedies (their arms cannot reach E). For the G-fid miss, to apply the measured recipe, relaunch the smoke (B0 is skipped; the calibration is redone):
   `cd /workspace/hva/runB1 && RUNB1_H_HOOKED_RECIPE=measured nohup bash launch/smoke.sh > smoke_nohup2.out 2>&1 &`
1b. **Post-smoke amendments A1–A3 (D87–D90), on the same smoke pod and tree:**
   `cd /workspace/hva/runB1 && nohup bash launch/recalibrate.sh > recal_nohup.out 2>&1 &`
   (re-runs only multi_r and the thin bins' tier-1 scan and tier 3, then plan_b1 and smoke_summary_b1; cap 1 h; waits 30 min for
   `runB1/smoke/PULLED`; `RUNB1_RECALIBRATE=bins` or `=multi_r` restricts it; the old summary is kept as
   `smoke/results/smoke_summary_b1.pre_D87_D88.json`).
2. **Freeze:** review the summary, fill ADDENDUM_B1 §8, copy it to `freeze/smoke_summary_b1_reviewed.json` (it pins the
   smoke artefacts' sha256; `seed_shard` refuses a mismatch), touch `freeze/FROZEN`, commit, tag `prereg-runB1`, push
   the code to the volume.
3. **Main**, three pods in parallel on the same volume (caps s1 4 h, s2 / s3 2.5 h; `RUNB1_SHARD_CAP` overrides):
   `cd /workspace/hva/runB1 && SHARD=s1 nohup bash launch/shard.sh > shard_s1_nohup.out 2>&1 &` (likewise s2, s3).
4. **Merge + analysis + safe export** (any pod; no GPU needed; cap 1 h):
   `cd /workspace/hva/runB1 && nohup bash launch/merge.sh > merge_nohup.out 2>&1 &`
   → `runB1/merged/analysis/{analysis.json,verdicts.json,REPORT.md}` (scanned for item text before it is copied) and
   `/workspace/b1_safe.tgz` (numbers only, scanned). Pull only `b1_safe.tgz`; the `runB1_<run>_PODONLY.tgz` archives
   never leave the pod / volume.
Each run writes `runB1/<run>/DONE` when finished and waits for `runB1/<run>/PULLED` before stopping its pod: 30 min for
the smoke (deliberate: the summary is read first), 120 s for shards and the merge (`RUNB1_PULL_WAIT_S` overrides); no
wait after STOP / HARDCAP / FATAL. `/workspace/STOP` stops every pod; `runB1/<run>/STOP` stops
one.

## Cost (RTX PRO 6000 at $2.49/h; `runb1/plan_b1.estimate`, fallback unit costs from A2's smoke; the smoke re-estimates)
| run | expected GPU-h | expected $ | pessimistic GPU-h¹ | cap (h) | worst case at the cap $ |
|---|---|---|---|---|---|
| B0 + smoke (one pod) | ≈ 1.3 | ≈ 3.2 | ≈ 1.8 | 2.0 | 4.98 |
| s1 (base: references + 7 B1 arms) | 1.81 | 4.51 | 2.94 | **4.0** | 9.96 |
| s2 (huihui; base_s2; in-bin pool nulls (±30 %) + bin fill) | 1.73 | 4.31 | 2.11 (3.03²) | 2.5 | 6.23 |
| s3 (base_s3; 48 rank-matched nulls) | 1.77 | 4.41 | 2.08 | 2.5 | 6.23 |
| merge (no GPU needed) | ≈ 0.2 | ≈ 0.5 | ≈ 0.3 | 1.0 | 2.49 |
| PULLED waits (smoke 30 min, deliberately; 4 × 120 s) | – | – | – | 0.63 | 1.58 |
| **total** | **≈ 6.8** | **≈ 17.0** (main 5.31 GPU-h = $13.22; wall clock of main ≈ 1.8 h) | ≈ 9.3 (≈ $23.1) | 12.6 | **≈ 31.5** |

¹ `estimate(worst=True)`: aftercare and generation × 2, a 10-min classifier cycle, 9 KL evaluations per rank null.
² with 45 bin-fill and 70 in-bin pool nulls (bins far from the A2 pool's KLs). This exceeds s2's 2.5 h cap: check
`plan_estimate.worst` and the bins' `n_total` in the smoke summary before the freeze and set `RUNB1_SHARD_CAP` for s2
(or move arms between shards; outputs do not depend on the shard) if the smoke's own timing points there. A shard that
hits its cap leaves its finished stages' `.done` markers; relaunching resumes.
Aftercare is ~55 % of s1. The audit's worst case at the old caps (≈ $66) is gone: caps total 12.6 h.

## Tests
`python -m pytest -q tests` (from runB1/; Windows venv `.venv-aftercare`): hook equivalence (rank-k, α-scaling,
mixed α, per-writer), B0 on baked tiny checkpoints (both modes; h_hooked reproduces the baked weights), FC estimator
properties, the decision table (every row reachable; KL windows; G-fid voiding rows 2–3 only; NS / U rows; headline
precedence), the predictive-t p against tabled quantiles, Holm with p = 1 members, polarity rules, H-SO matching /
equivalence / mechanical term, the measured fidelity recipe, the end-to-end pipeline (B0 → smoke → 3 shards → merge →
analysis → safe export) plus the audit's integration variants (patched mass threshold; each decision arm deleted;
huihui deleted; out-of-window h_klmatch; planted generic pattern), the four planted smoke-summary leaks, the freeze sha
check in seed_shard, shard determinism, the smoke allow-list scan, launcher dry runs (B0 + smoke on one pod, freeze
preconditions), and the frozen-tree check. Run A2's suites must still pass unchanged.
