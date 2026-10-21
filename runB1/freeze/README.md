# runB1/freeze

Filled by the coordinator after the B1 smoke, committed together with tag `prereg-runB1`:
- `smoke_summary_b1_reviewed.json`: the smoke's `results/smoke_summary_b1.json` after review (the freeze table, ADDENDUM_B1 §8),
  unchanged apart from review notes outside `artefact_sha256`: `launch/shard.sh` passes it to `seed_shard --freeze-file`,
  which refuses to seed a shard whose smoke artefacts differ from these sha256s (audit m5). If the smoke is re-run after
  a STOP-POINT decision, copy the NEW summary here;
- `geometry_b0_summary.json`: B0's summary block (mode, spread, alpha, cosines, harm reading);
- `FROZEN`: an empty marker; `launch/shard.sh` refuses to start without it;
- optional `batch_settings.json` ({"max_bs", "gen_bs", "tok_budget"}) if the smoke needed smaller batches.
