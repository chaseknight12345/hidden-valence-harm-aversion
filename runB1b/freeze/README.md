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
