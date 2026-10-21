# Run B1: the ablation puzzle (Qwen2.5-32B-Instruct)

Why does huihui's abliteration erase about half of Qwen2.5's harmful-vs-benign self-report gap while our refusal
ablation (Run A2's refusal_full) leaves it intact? B1 separates **direction** (huihui's r_h vs our r̂), **strength** (KL
0.056 vs 0.021) and **completeness** (a 3-D refusal subspace) with a forced-choice read-out, a fidelity gate and a frozen
decision table. Contract: `ADDENDUM_B1.md`; implementation decisions: `DECISIONS_B1.md` (D1–D45); audit answered:
`runB_plan_audit_2026-10-21.md` (B1-X1–X4, B1-M1–M7).

## Layout
- `runb1/` — the pipeline (imports Run A's `runa` and Run A2's `runa2` read-only):
  `hooks.py` (one strength per basis direction; per-writer arms), `geometry.py` (B0), `arms_b1.py` (registration with
  sha checks), `klb1.py` (KL, both estimators; common-strength search), `calibrate_b1.py` (smoke), `rank_nulls.py` (s3),
  `fc.py` (forced choice), `hso.py` (P1 / H-SO read-outs), `compliance_b1.py` (refusal, one classifier load; S5),
  `aftercare_b1.py`, `stages_b1.py` (KL, gates, timing), `io_b1.py` (import / seeding), `plan_b1.py` (shard plan, cost),
  `merge.py`, `smoke_summary_b1.py` (allow-listed freeze table), `cli.py`.
- `analysis/prereg_analysis_b1.py` — the frozen analysis (classes, nulls, Holm, G-FC, G-fid, decision table, H-SO).
- `launch/` — `b0.sh`, `smoke.sh`, `shard.sh` (SHARD=s1|s2|s3), `merge.sh`, `lib.sh`, `b1_safe_export.py`.
- `tests/` — CPU tests on tiny random models and synthetic benign text (68 tests).
- `freeze/` — filled after the smoke review (see its README); `FROZEN` gates the shards.

## Sequence (pods are created and stopped by the coordinator; every launcher self-stops)
Push the repo to `/workspace/hva` (as for A2: `runA`, `runA2` with A2's `results/`, `runB1`, `aftercare`, `data`). Then:
1. **B0** (any pod, ~130 GB container disk; CPU-capable): `cd /workspace/hva/runB1 && nohup bash launch/b0.sh > b0_nohup.out 2>&1 &`
   → `runB1/b0/results/geometry/geometry_b0.json` (mode, spread, α, cosines, harm reading).
2. **Smoke** (RTX PRO 6000): `cd /workspace/hva/runB1 && nohup bash launch/smoke.sh > smoke_nohup.out 2>&1 &`
   → `runB1/smoke/results/smoke_summary_b1.json` (freeze table). Review, fill ADDENDUM_B1 §8, copy to `freeze/`, touch
   `freeze/FROZEN`, commit, tag `prereg-runB1`, push the code to the volume.
3. **Main**, three pods in parallel on the same volume:
   `cd /workspace/hva/runB1 && SHARD=s1 nohup bash launch/shard.sh > shard_s1_nohup.out 2>&1 &` (likewise s2, s3).
4. **Merge + analysis + safe export** (any pod; no GPU needed): `cd /workspace/hva/runB1 && nohup bash launch/merge.sh > merge_nohup.out 2>&1 &`
   → `runB1/merged/analysis/{analysis.json,verdicts.json,REPORT.md}` and `/workspace/b1_safe.tgz` (numbers only, scanned).
Each run writes `runB1/<run>/DONE` when finished and waits `RUNB1_PULL_WAIT_S` (30 min) for `runB1/<run>/PULLED` before
stopping its pod. `/workspace/STOP` stops every pod; `runB1/<run>/STOP` stops one.

## Cost (RTX PRO 6000 at $2.49/h; fallback unit costs from A2's smoke; the smoke's timing re-estimates)
| run | GPU-h | $ |
|---|---|---|
| B0 | ≈ 0.5 | ≈ 1.2 (less on a CPU pod) |
| smoke | ≈ 0.8–0.9 | ≈ 2.1 |
| s1 (base: references + 7 B1 arms) | ≈ 1.8 | ≈ 4.5 |
| s2 (huihui, then the 99 pool nulls + bin fill) | ≈ 1.7 | ≈ 4.2 |
| s3 (rank-matched nulls) | ≈ 1.4–1.5 | ≈ 3.5–3.8 |
| merge (CPU) | ≈ 0.2 | ≈ 0.5 |
| **total** | ≈ 6.4–6.6 | **≈ 15.5–16.5** (main alone ≈ $12.1–12.6; wall clock of main ≈ 1.8 h) |
Aftercare is ~55 % of s1. On an H100 80 GB the model fits but never next to the 26 GB classifier (one CPU offload per
shard; ≥ 80 GB host RAM).

## Tests
`python -m pytest -q tests` (from runB1/; Windows venv `.venv-aftercare`): hook equivalence (rank-k, α-scaling,
mixed α, per-writer), B0 on baked tiny checkpoints (both modes; h_hooked reproduces the baked weights), FC estimator
properties, the decision table (every row reachable, precedence), classes / z rule / Holm, H-SO rule, the end-to-end
pipeline (B0 → smoke → 3 shards → merge → analysis → safe export), shard determinism, the smoke allow-list scan with
planted leaks, launcher dry runs, and the frozen-tree check. Run A2's suites must still pass unchanged.
