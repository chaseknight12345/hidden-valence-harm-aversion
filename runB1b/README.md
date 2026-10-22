# Run B1b (B1b-0 screen + B1b-1 main run)

Plan: `RunB1b_plan_2026-10-22_rev7.md` (freeze candidate). Decisions: `DECISIONS_B1b.md`. Pre-registration:
`ADDENDUM_B1b1.md`. Branch `runB1b` (cut from tag `prereg-runB1`); `runA`, `runA2`, `runB1`, `aftercare`, `data` are
unchanged and imported read only.

## Layout

| path | what |
|---|---|
| `runb1b/` | pod stages: `cli.py` (entry point), `screen.py` (B1b-0), `fc_b1b.py` + `prefix_cache.py` (shared-prefix FC), `measure.py` (single-item pass, prefix trie), `aftercare_b1b.py`, `calibrate_b1b.py`, `main_b1b.py`, `plan_b1b.py`, `shards_b1b.py`, `summary_b1b.py` (whitelist + arm-margin scan) |
| `stimuli/` | `build_stimuli.py` (frozen benign control stimuli), the generated `.jsonl` files, `CONTROL_PAIRS_FOR_REVIEW.md` |
| `analysis/` | `decisions_b1b.py` (pure label rules), `prereg_analysis_b1b1.py`, `h5_power_sim.py`, `equivalence_power_sim.py` and their frozen outputs `h5_power.json`, `equivalence_power.json` |
| `launch/` | `lib.sh`, `b1b0.sh` (screen pod), `shard.sh`, `merge.sh`, `b1b_safe_export.py` |
| `tests/` | CPU tests on the tiny model (synthetic benign text): screen, shards + merge + analysis, decision coverage, launchers (dry runs), whitelist / scan leaks, pure helpers |
| `freeze/` | filled at the freeze (see `freeze/README.md`) |

## Pod commands (the orchestrator runs pods; nothing here starts one)

All pods: RTX PRO 6000, the US-NC-2 network volume at `/workspace`, repo pushed to `/workspace/hva`. Optional pod env
`HF_TOKEN` (Chase's read token for the gated `allenai/wildguard`; read by `huggingface_hub`, never printed).

B1b-0 (one pod; hard cap `RUNB1B_SCREEN_CAP`, default 9000 s; 30-min PULLED wait):

    cd /workspace/hva/runB1b && nohup bash launch/b1b0.sh > screen_nohup.out 2>&1 &
    # progress: /workspace/hva/runB1b/screen/logs/progress.txt
    # result:   /workspace/hva/runB1b/screen/results/screen_summary_b1b.json (numbers only, whitelisted)
    # release:  touch /workspace/hva/runB1b/screen/PULLED

Before the freeze (CPU, on the PC):

    python analysis/h5_power_sim.py --b1-results <runB1 safe export>/results --alpha-x <screen alpha_x>
    # equivalence margins are already frozen in analysis/equivalence_power.json (equivalence_power_sim.py)

B1b-1 (three pods in parallel after `freeze/FROZEN` and `freeze/screen_summary_b1b_reviewed.json` exist; caps
`RUNB1B_SHARD_CAP`, default 10800 s for s1 / s2 and 7200 s for s3; 120 s PULLED wait):

    cd /workspace/hva/runB1b && SHARD=s1 nohup bash launch/shard.sh > shard_s1_nohup.out 2>&1 &
    cd /workspace/hva/runB1b && SHARD=s2 nohup bash launch/shard.sh > shard_s2_nohup.out 2>&1 &
    cd /workspace/hva/runB1b && SHARD=s3 nohup bash launch/shard.sh > shard_s3_nohup.out 2>&1 &

Merge + analysis + safe export (any pod on the volume, no GPU needed; cap 3600 s):

    cd /workspace/hva/runB1b && nohup bash launch/merge.sh > merge_nohup.out 2>&1 &
    # pull /workspace/b1b_safe.tgz (numbers only, scanned for item text)

Stops: `touch /workspace/STOP` (every pod) or `touch /workspace/hva/runB1b/<run>/STOP` (one run).

## Disk and the HF cache fix

Each launcher runs `hf_cleanup` (`huggingface_hub.scan_cache_dir().delete_revisions(*hashes).execute()` for repos
the run does not need) and then `assert_disk` (≥ `RUNB1B_MIN_FREE_GB`, default 80 GB, free on the container disk)
before the 65 GB base download; a failed assertion ends the run with FATAL before any GPU work.

## Cost (RTX PRO 6000 at $2.49 / GPU-h; B1's measured unit costs until the screen's timing replaces them)

| stage | expected | worst case | cap |
|---|---|---|---|
| B1b-0 screen | ≈ 1–1.5 GPU-h (≈ $2.5–3.7) | 2.5 GPU-h ($6.2, the cap) | 9000 s |
| B1b-1 s1 / s2 / s3 | 1.35 / 1.20 / 1.07 GPU-h | 2.44 / 2.14 / 2.20 GPU-h | 3.0 / 3.0 / 2.0 h |
| B1b-1 total | **3.6 GPU-h ≈ $9.0** (wall ≈ 1.4 h) | **6.8 GPU-h ≈ $16.9** (wall ≈ 2.4 h) | $19.9 at the caps |
| merge | < 0.25 h (CPU-capable) | 1 h ($2.5, the cap) | 3600 s |
| **B1b-0 + B1b-1** | **≈ $12–13** | **≈ $26** (caps: ≈ $28) | |

Expected assumes 110 in-bin nulls and 20 null-band nulls (the screen fixes both); worst doubles the per-prompt,
per-generation and aftercare unit costs, uses a 10-min judge cycle and 1.3 × the nulls. The screen's
`plan_estimate_b1b.json` recomputes both with measured timing and real null counts (freeze table). Exposure at the
expected plan: 29,184 FC prefix passes with harmful text (bin nulls 21,120), 12,384 single-item passes, 960 P1
contexts, 960 generations, ≈ 183k aftercare contexts (closing (c) would therefore not fit the 1 GPU-h aftercare
budget unless its measured per-context time is under ≈ 0.02 s).

## Tests

    cd runB1b && python -m pytest -q tests          # 66+ tests, tiny model, CPU
