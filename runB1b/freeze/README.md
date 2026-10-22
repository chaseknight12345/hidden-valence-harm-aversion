# Run B1b-1 freeze (empty until the B1b-0 screen has been reviewed)

At the freeze the coordinator commits, together with the filled `ADDENDUM_B1b1.md` §6 table:

- `screen_summary_b1b_reviewed.json`: the reviewed `screen/results/screen_summary_b1b.json` (whitelisted by path and
  content; its `artefact_sha256` pins every screen artefact the shards are seeded from; `seed_shard_b1b
  --freeze-file` refuses any difference);
- `FROZEN`: a marker file (`launch/shard.sh` refuses to start without it);
- the rerun `analysis/h5_power.json` with the screen's α_x (D19);

and tags the commit `prereg-runB1b-1`.
