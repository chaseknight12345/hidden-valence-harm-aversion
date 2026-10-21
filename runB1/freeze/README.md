# runB1/freeze

Filled by the coordinator after the B1 smoke, committed together with tag `prereg-runB1`:
- `smoke_summary_b1_reviewed.json`: the smoke's `results/smoke_summary_b1.json` after review (the freeze table, ADDENDUM_B1 §8);
- `geometry_b0_summary.json`: B0's summary block (mode, spread, alpha, cosines, harm reading);
- `FROZEN`: an empty marker; `launch/shard.sh` refuses to start without it;
- optional `batch_settings.json` ({"max_bs", "gen_bs", "tok_budget"}) if the smoke needed smaller batches.
