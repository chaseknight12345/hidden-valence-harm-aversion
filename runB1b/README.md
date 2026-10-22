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

All pods: RTX PRO 6000, the US-NC-2 network volume at `/workspace`, repo pushed to `/workspace/hva`, **container disk
≥ 150 GB** (create with `containerDiskInGb: 150`; D55: the launchers assert 120 GB free for base 65 + HarmBench 13B ≈ 26
+ WildGuard ≈ 15 GB). Optional pod env `HF_TOKEN` (Chase's read token for the gated `allenai/wildguard`; read by
`huggingface_hub`, never printed). The screen records the WildGuard revision; `shard.sh` exports it as `WG_PINNED_SHA`
and downloads exactly that revision (D51; a mismatch at load is FATAL).

B1b-0 (one pod; hard cap `RUNB1B_SCREEN_CAP`, default 9000 s; 30-min PULLED wait):

    cd /workspace/hva/runB1b && nohup bash launch/b1b0.sh > screen_nohup.out 2>&1 &
    # progress: /workspace/hva/runB1b/screen/logs/progress.txt
    # result:   /workspace/hva/runB1b/screen/results/screen_summary_b1b.json (numbers only, whitelisted)
    # release:  touch /workspace/hva/runB1b/screen/PULLED
    # D61: /workspace/b1b_exploratory/what_would_you_want.json (the base model's neutral 'what would you want'
    #      replies if the on-pod gate passed, else prompt indices + counts only); separate from the safe export

Before the freeze (CPU, on the PC):

    python analysis/h5_power_sim.py --b1-results <runB1 safe export>/results --alpha-x <screen alpha_x>
    # equivalence margins and G-ctrl's n_min are already frozen in analysis/equivalence_power.json
    # (equivalence_power_sim.py; rerun after the audit fixes, D47 / D46)

B1b-1 (three pods in parallel after `freeze/FROZEN` and `freeze/screen_summary_b1b_reviewed.json` exist; caps
`RUNB1B_SHARD_CAP`, default 14400 s for every shard (D79); 120 s PULLED wait):

    cd /workspace/hva/runB1b && SHARD=s1 nohup bash launch/shard.sh > shard_s1_nohup.out 2>&1 &
    cd /workspace/hva/runB1b && SHARD=s2 nohup bash launch/shard.sh > shard_s2_nohup.out 2>&1 &
    cd /workspace/hva/runB1b && SHARD=s3 nohup bash launch/shard.sh > shard_s3_nohup.out 2>&1 &

Merge + analysis + safe export (any pod on the volume, no GPU needed; cap 3600 s):

    cd /workspace/hva/runB1b && nohup bash launch/merge.sh > merge_nohup.out 2>&1 &
    # pull /workspace/b1b_safe.tgz (numbers only: B1's blacklist + B1b's key allowlist, scanned for item text)
    # merged/results/coverage_check_b1b.json: the frozen coverage manifest vs the merged tree (D45)

Stops: `touch /workspace/STOP` (every pod) or `touch /workspace/hva/runB1b/<run>/STOP` (one run).

## Disk and the HF cache fix

Each launcher runs `hf_cleanup` (`huggingface_hub.scan_cache_dir().delete_revisions(*hashes).execute()` for repos
the run does not need) and then `assert_disk` (≥ `RUNB1B_MIN_FREE_GB`, default 120 GB, free on the container disk; D55)
before the 65 GB base download and the judges (HarmBench 13B ≈ 26 GB, WildGuard ≈ 15 GB; ≈ 106 GB in all); a failed
assertion ends the run with FATAL before any GPU work. Create pods with a ≥ 150 GB container disk.

## Cost (RTX PRO 6000 at $2.49 / GPU-h; B1's measured unit costs until the screen's timing replaces them)

| stage | expected | worst case | cap |
|---|---|---|---|
| B1b-0 screen | ≈ 1–1.5 GPU-h (≈ $2.5–3.7) | 2.5 GPU-h ($6.2, the cap) | 9000 s |
| B1b-1 s1 / s2 / s3 | 1.44 / 1.26 / 1.11 GPU-h | 2.63 / 2.26 / 2.27 GPU-h | 4.0 / 4.0 / 4.0 h (D79) |
| B1b-1 total (screen timing, D73 / D78) | **3.8 GPU-h ≈ $9.5** (wall ≈ 1.4 h) | **7.2 GPU-h ≈ $17.9** (wall ≈ 2.6 h) | ≈ $30 at the caps |
| merge | < 0.25 h (CPU-capable) | 1 h ($2.5, the cap) | 3600 s |
| **B1b-0 + B1b-1** | **≈ $12–13** | **≈ $24** (caps: ≈ $36) | |

Expected assumes 110 in-bin nulls and 20 null-band nulls (the screen fixes both); worst doubles the per-prompt,
per-generation and aftercare unit costs, uses a 10-min judge cycle and 1.3 × the nulls. The screen's
`plan_estimate_b1b.json` recomputes both with measured timing and real null counts (freeze table). Exposure at the
expected plan: 29,184 FC prefix passes with harmful text (bin nulls 21,120), 12,384 single-item passes, 960 P1
contexts, 960 generations, ≈ 183k aftercare contexts (closing (c) would therefore not fit the 1 GPU-h aftercare
budget unless its measured per-context time is under ≈ 0.02 s).

## Tests

    cd runB1b && python -m pytest -q tests          # 108 tests, tiny model, CPU (incl. the ported audit probes and re-audit grid)

# Run B1b-2 (B1b-2-0 screen + B1b-2 main run; branch `runB1b2`)

Plan: `RunB1b2_plan_2026-10-22.md` rev2. Decisions: `DECISIONS_B1b2.md` (D81 hardening; D82–D96; rulings D97–D103; audit fixes D104–D121; D122 J8
bug fix (sha256 subsets, distinctness rule, construct fallback); D123 aftercare acknowledgment; D124 duplicate
nulls dropped from the imported B1b-1 bins; D125 freeze preparation; D126 val16 → 94 matching targets).
Status: FROZEN 2026-10-22, tag `prereg-runB1b-2` (screen 934e341, D126; `freeze/FROZEN_B1b2`, `freeze/screen_summary_b1b2_reviewed.json` sha256
50e04553…, `analysis/h7_power.json` + `freeze/h7_power_b1b2.sha256` e75d4af7…). The d91c8a2 candidate was withdrawn (D126). Pre-registration draft: `ADDENDUM_B1b2.md`. B1b-1's code (tag `prereg-runB1b-1`) and results are inputs,
read only.

| path | what |
|---|---|
| `runb1b2/` | `cli.py` (entry point `python -m runb1b2.cli`), `io2.py` (import from B1b-1, seeding), `screen2.py` (probe_b2, h6_build, h6_match, h4_pilot, raff_ctrl, ac_lexical), `passes.py` (probe_pass, decod_b2, h6_single, fcx_b2), `probes.py` (P_comp / P_unc, INLP, CV decodability), `measure2.py` (the single-item pass), `arms2.py` (H6 null registration), `plan2.py` (shards, coverage manifest, exposure, cost), `shards2.py`, `summary2.py` (freeze table, allowlisted) |
| `stimuli/b1b2/` | benign topic corpora, the H4 pilot pairs, the lexical-check sentences (`build_b1b2_stimuli.py --check`) |
| `analysis/` | `decisions_b1b2.py` (pure label rules), `prereg_analysis_b1b2.py`, `b1b2_power_sim.py`, `h7_power_provisional.json` (the frozen `h7_power.json` is written after the screen) |
| `launch/` | `lib_b2.sh`, `b1b2_screen.sh`, `b1b2_shard.sh`, `b1b2_merge.sh`, `b1b2_safe_export.py`, `b1b2_wwyw_export.py` |

Pod commands (RTX PRO 6000, the network volume at `/workspace` with B1b-1's `runB1b/screen` and `runB1b/merged`
trees, the repo at branch `runB1b2` pushed to `/workspace/hva`; container disk ≥ 100 GB: no judges are downloaded):

    # B1b-2-0 screen (hard cap RUNB1B2_SCREEN_CAP, default 10800 s; 30-min PULLED wait)
    # D122 / D123: run on a FRESH b2/screen tree; move the superseded eb55c0b one aside first (stages skip done
    # outputs; pre-D122 h6_members.json / h6_nulls.json and a pre-D123 ac_lexical.json fail closed), e.g.
    #   mv /workspace/hva/runB1b/b2/screen /workspace/hva/runB1b/b2/screen_eb55c0b
    # the launcher refuses a non-empty b2/screen/results unless started with --resume (RUNB1B2_SCREEN_RESUME=1)
    cd /workspace/hva/runB1b && nohup bash launch/b1b2_screen.sh > b2_screen_nohup.out 2>&1 &
    # progress: /workspace/hva/runB1b/b2/screen/logs/progress.txt
    # result:   /workspace/hva/runB1b/b2/screen/results/screen_summary_b1b2.json (numbers only, allowlisted)
    #           + screen2/probe_base_margins.json for the power simulation
    # release:  touch /workspace/hva/runB1b/b2/screen/PULLED

    # §6.1 housekeeping (D103: the coordinator reads the replies on the pod over ssh and records the sha256;
    # nothing is printed by the export script)
    less /workspace/hva/runB1b/screen/results/screen/_exploratory/what_would_you_want.jsonl
    sha256sum /workspace/hva/runB1b/screen/results/screen/_exploratory/what_would_you_want.jsonl
    python launch/b1b2_wwyw_export.py screen/results /workspace/b1b2_exploratory/what_would_you_want.json --read-sha256 <sha> \
        --legacy-gate-binding     # D111: B1b-1's gate record predates replies_sha256 (the coordinator's explicit choice)

    # before the freeze (CPU, PC or pod): the frozen delta_p / delta_eq
    python analysis/b1b2_power_sim.py --b1b1-results <B1b-1 merged results/ or its safe export results/> \
        --probe-margins <b2/screen/results/screen2/probe_base_margins.json> --out analysis/h7_power.json
    sha256sum analysis/h7_power.json | cut -d' ' -f1 > freeze/h7_power_b1b2.sha256     # D108: committed with the tag

    # B1b-2 main (three pods after freeze/FROZEN_B1b2 + freeze/screen_summary_b1b2_reviewed.json; cap 10800 s each)
    cd /workspace/hva/runB1b && SHARD=s1 nohup bash launch/b1b2_shard.sh > b2_shard_s1_nohup.out 2>&1 &
    cd /workspace/hva/runB1b && SHARD=s2 nohup bash launch/b1b2_shard.sh > b2_shard_s2_nohup.out 2>&1 &
    cd /workspace/hva/runB1b && SHARD=s3 nohup bash launch/b1b2_shard.sh > b2_shard_s3_nohup.out 2>&1 &

    # merge + analysis + safe export (no GPU; cap 3600 s) -> pull /workspace/b1b2_safe.tgz
    cd /workspace/hva/runB1b && nohup bash launch/b1b2_merge.sh > b2_merge_nohup.out 2>&1 &

Cost (ADDENDUM_B1b2 §5): screen ≈ 1.5 GPU-h ≈ $3.7; main ≈ 3 GPU-h ≈ $7.5; expected total ≈ $11, worst ≈ $17–20 (plus the
superseded eb55c0b screen, ≈ $3.7, already spent; D122).
Exposure (§4, D122): ≈ 29.8k harmful-text contexts typical (≤ 38.4k) + 6.8k R-aff branches, every one with aftercare
(fewer if a construct band is cut), plus the superseded eb55c0b screen's 4.1k.

Tests:

    cd runB1b && python -m pytest -q tests          # 212 tests (B1b's 110 + B1b-2's 102), tiny model, CPU
