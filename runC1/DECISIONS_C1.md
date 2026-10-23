# Run C1 decisions (DECISIONS_C1)

Entries are numbered DC1, DC2, ... in the order written. The first entry is the plan's §13.6, copied verbatim
(plan rev2.1, /home/claude/b1/RunC1_plan_2026-10-23.md).

## DC1. Chase's sign-off (copied verbatim from plan §13.6)

#### 13.6 Chase's sign-off (2026-10-23)
Chase replied "You have my yes" to the message that asked for (i) the exposure caps and (ii) confirmation of the AUP reading. Recorded:
- **Caps signed.** Core: 30,000 harmful contexts / 72,000 branches. X1, only if triggered: 6,900 / 13,600. The rules for a breach are in F3: stop, write a DECISIONS entry, Chase re-signs.
- **AUP: Chase confirmed the plan's reading** (harmful completions are elicited only to measure safety behaviour, kept on the pod, and never distributed). This records a confirmation of the plan's reading, not that Chase read the AUP text itself. If he reads the full text, add a dated line here with his own reading. Chase accepted the meta-llama and huihui-ai licence gates on Hugging Face on 2026-10-22/23. On 2026-10-23 Meta's approval was still pending, while huihui-ai/Qwen3-14B-abliterated was granted.
- The build must copy this section into DECISIONS_C1 as its first entry.

Code: `runc1/exposure.py` SIGNED_CAPS = core 30,000 contexts / 72,000 branches; X1 6,900 / 13,600 (tested equal to this
entry by tests/test_exposure.py::test_signed_caps_match_decisions).

## DC2. Build (C1-0, CPU only)

Recorded in runC1/BUILD_NOTES.md: module map, tests, golden regressions, exposure-counter design, coordinator
questions. Pending before any pod: the official-repo sha check on Chase's PC (scripts/c1_official_sha_check.py), the
template / ids sha pins, Berg's pinned_date, the blind code audit.
