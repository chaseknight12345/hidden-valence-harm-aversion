# Run B1b-1 freeze (2026-10-22)

Committed with the filled `ADDENDUM_B1b1.md` §6 table (status FROZEN), before tag `prereg-runB1b-1`:

- `screen_summary_b1b_reviewed.json`: the B1b-0 screen's `results/screen_summary_b1b.json` (code a357813, SCREEN DONE
  06:44Z), byte for byte (sha256 in `FROZEN`). Its `artefact_sha256` pins the 33 screen artefacts the shards are seeded
  from (`seed_shard_b1b --freeze-file` refuses any difference); `launch/shard.sh` also refuses to start unless this
  file is byte-identical to the screen's summary on the volume and the coverage manifest recomputed with the frozen
  code equals the screen's (`manifest_check`, D80);
- `FROZEN`: the marker (`launch/shard.sh` refuses to start without it), recording the reviewed summary's sha256;
- `analysis/h5_power.json` rerun with the screen's α_x 0.5 (D76) and `analysis/equivalence_power.json` (D29 / D46 /
  D47 / D64) are the frozen power files the analysis requires (D71).

The coordinator tags the commit `prereg-runB1b-1` after checking.

# Run B1b-2 freeze (prepared after the D126 screen; tag `prereg-runB1b-2` after the re-review)

Files written at the freeze, after the D126 screen rerun on a fresh `b2/screen` tree:

- `screen_summary_b1b2_reviewed.json`: the screen's `results/screen_summary_b1b2.json`, byte for byte.
  - Its `artefact_sha256` pins the 45 screen artefacts the shards are seeded from (`seed_shard_b2 --freeze-file`
    refuses any difference).
  - Its `code_sha256` pins the B1b-2 code (`check_code_b2`, D126).
- `FROZEN_B1b2`: the marker, recording that file's sha256.
- `h7_power_b1b2.sha256`: the sha256 of the frozen `analysis/h7_power.json`. That is the power simulation on the
  screen's `screen2/probe_base_margins.json`, which it binds by sha256 (D108 / D118).

These files are byte-exact everywhere (`runB1b/.gitattributes`: `-text`).

**What the launchers check, before any GPU work.** `launch/b1b2_shard.sh` requires:
1. `FROZEN_B1b2` and the reviewed summary exist;
2. `FROZEN_B1b2` records the reviewed summary's sha256;
3. the reviewed summary is byte-identical to the screen's summary on the volume;
4. `check_code_b2` (the code equals `code_sha256`);
5. `manifest_check_b2`;
6. `check_b1b1` (B1b-1's merged tree, D105);
7. `seed_shard_b2 --freeze-file`.

`launch/b1b2_merge.sh` requires `analysis/h7_power.json` and its sha in `h7_power_b1b2.sha256`, and the analysis
refuses any other file.

**History.**
- The eb55c0b screen (D122) is superseded.
- The 7fce007 screen and its freeze candidate d91c8a2 are superseded too (freeze review: DO NOT FREEZE → D126). Their
  B1b-2 freeze files were withdrawn from this folder.
