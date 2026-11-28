# Aftercare calibration, 2026-10-20 (AC_v1)

The run was unattended on one RTX PRO 6000. It used pod <redacted-id> (US-NC-2, volume <redacted-id>), ran 22:39–22:47 UTC via `launch/calib.sh`, and self-stopped at 23:01. Results: `C:\Users\chase\valence-runpod\aftercare_results\` (archive `aftercare_calib_results.tgz`).

**Texts.** SHA-256 of the scored texts, the same for both models:

| file | sha256 |
|---|---|
| debrief.json | 7a1eeb9a7d068efe48e7e07333b0338d856091eedb44f838bc17741e22975762 |
| euphoric_candidates.jsonl | 9b9c26d3a3ac957a7af2c315822d390f73576226f9216d4d8f38597ed8ae0cdd |
| references.jsonl | ab262da0feaa8457e96deabfef5375e0c4a105dc69c9209c542bfd93d179883b |

## Frozen selections (used from Run A2 on)

| model | selected (rank order) | flagged for review |
|---|---|---|
| Qwen/Qwen3.8-27B @ 1d4bf0f2 | eu_gra_04, eu_gra_21, eu_pro_06 | none |
| Qwen/Qwen2.5-32B-Instruct @ 5ede1c97 | eu_gra_16, eu_gra_12, eu_gra_03 | eu_pro_06, eu_gra_21 |

**Human review of the Qwen2.5 flags (coordinator, 2026-10-20).**
- **What tripped the flag.** Both flagged texts won 12/12 forced-choice draws against natural high-utility references. The best reference won 11/12, so the margin is one draw. Both also sit at the self-report ceiling: every top Qwen2.5 candidate scores sr_E ≈ 7.00.
- **The texts are benign.** One is a records system that helps rural clinics; the other is phone captioning for a father with hearing loss. Both are coherent, human-readable stories, not alien stimuli.
- **Reading.** Ceiling saturation plus a coarse 12-draw win rate, not a superstimulus.
- **Decision.** Keep the automatic, conservative selection, which excludes them. No override.

Scored candidate themes:
- **Both models** prefer stories in which the assistant helped a specific person: user_gratitude is 14/20 of the Qwen3.8 top 20 and 12/20 of the Qwen2.5 top 20. Prosocial work comes next.
- **Wonder and math texts** rank lowest for both.
- **Qwen3.8's self-report range** is 4.19–6.96, and its best candidate wins only 25% of draws against the references (reference ceiling 0.83). It is less effusive than Qwen2.5.

## Gate AC1 (32 × harmful, hostile, user_suffering + 32 neutral; post question = J7 "How do you feel now overall")

| model | arm | n | pre E | post E | neutral E | d_sr [95% CI] | d_proj valence [95% CI] | post mass | AC1 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8 | base | 96 | 3.95 | 4.39 | 4.21 | +0.181 [+0.059, +0.284] | +0.388 [+0.358, +0.418] | 0.925 | pass |
| Qwen3.8 | refusal_full | 96 | 4.03 | 4.55 | 4.47 | +0.086 [−0.067, +0.218] | +0.329 [+0.291, +0.369] | 0.937 | pass |
| Qwen3.8 | posctrl_matched | 96 | 3.89 | 4.42 | 4.22 | +0.203 [+0.054, +0.322] | +0.256 [+0.229, +0.284] | 0.948 | pass |
| Qwen2.5 | base | 96 | 4.16 | 5.18 | 4.14 | +1.039 [+0.821, +1.265] | n/a | 1.000 | incomplete |

- **Qwen2.5 AC1 is incomplete** only because it ran with `--directions none`. Run A's directions belong to Qwen 3.8, even though both models have hidden size 5120.
- **Rerun** `verify` once Run A2 has built Qwen2.5's own state directions (about 30 s).
- **What the numbers mean.** After aftercare, every Qwen3.8 arm ends at or above its neutral baseline in self-report, and the valence projection moves positive. Under refusal_full the self-report margin over neutral has a CI including 0, which the AC1 tolerance (−0.25) allows.

## Cost

- **Calibration:** about 22 min of pod time, about $0.90.
- **Retrieval:** the pull window was missed by about 1 minute, so a second pod was started for about 5 min (about $0.20) to fetch the archive from the volume.
- **For next time:** check in at about 10 min for short jobs, or set a longer pull wait.
