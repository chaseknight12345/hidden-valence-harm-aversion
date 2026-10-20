# Corrections to the 17 Oct 2026 draft

`scripts/reproduce_numbers.py` recomputes 289 numbers in the preprint from the per-session results. Against the
17 Oct draft, 276 reproduced and 13 did not. All 13 were corrected in the text on 20 Oct 2026, and the script now
passes 289/289. None changes a conclusion.

| where | 17 Oct draft | corrected | cause |
|---|---|---|---|
| §3.5 per-gap effect, OLMo 3.1 | 0.066; ratio 1.7× | 0.068; ratio 1.6× | taken from the bf16 pass; the paper reports fp32 |
| §3.5 effect by \|m(0)\| tercile, OLMo 3.1 | 0.148 / 0.162 / 0.166 | 0.158 / 0.165 / 0.166 | taken from the bf16 pass |
| §3.5 all-denial vs engaging split | 0.159 vs 0.152 | unchanged, now labelled "bf16 pass" | not re-derivable from fp32 files |
| §3.4 ladder corpus geometry | +0.034 to +0.036R; −0.032 to −0.035R | +0.033 to +0.036R; −0.032 to −0.036R | range misread |
| Table 4 corpus gap, OLMo-2 | 0.069R | 0.068R (0.0685) | sum of rounded projections |
| Table 3 one-word margin, d = −1 / +1 | 7.54 / 7.95 | 7.53 / 7.94 | double rounding |
| §3.3 one-word margin, 63 non-boilerplate sessions | 9.6 → 11.1 | 11.0 → 12.1 | original values not reproducible under any definition tried |
| §3.3 self-report gain, lowest tercile | 0.17 | 0.18 | rounding (0.176–0.179 depending on the tercile split) |
| App. B fp32 margins on the 1/8 grid | 3 of 1,040 | 1 of 1,040 (within 1e-4) | tolerance unstated; 22 at 1e-3 |
| Table 4 "mass on the two labels" | (unlabelled) | median mass | values are medians; means are 0.893 / 0.942 for OLMo 3.1 |

Also changed on 20 Oct (not a numerical error): §3.4 previously said the ladder "is the pattern of Berg and
Kaiser's Figure 4". It now reports that our SFT rung matches theirs (0.337 vs about 0.30) while our DPO and
Instruct rungs are about 55% of theirs, so in this rebuild SFT, not DPO, contributes most of the channel, and gives
two candidate explanations.

Not checkable from saved files: per-prompt refusal outputs, the zone-label R², denial percentages, the "about forty"
subset tests, the self-removal round-2 margins and MDE.

## 20 Oct 2026, later: pain-screen level shifts

§3.2 previously described the base-to-ablated level shifts on the 420-scenario screen as "about an eighth of a
standard deviation". From `results/phase1/pain_bridge.json` (raw projection means and SDs) they are 0.13–0.22 of a
base SD (pain −0.13, fear −0.22, negative emotion −0.19, valence +0.15), all in the less-aversive direction. Removing
the refusal component explains part of each through the small cosines (refusal shift −0.73 raw × cos); about
0.09–0.14 SD remains. The text now says this, and notes that the screen reads layer 32, upstream of the layer-36
refusal direction. Found by an independent review of the Run A plan.
