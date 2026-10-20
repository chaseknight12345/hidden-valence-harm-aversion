#!/usr/bin/env python3
"""
Recompute the numbers stated in the preprint (Knight 2026, "Refusal Ablation Leaves Hidden Valence Intact",
draft of 2026-10-17) and in docs/documentation.md (sections 8 and 13) from the raw per-session files in
results/, and check each against the stated value.

    python scripts/reproduce_numbers.py results            # prints the table, exits 1 on any FAIL
    python scripts/reproduce_numbers.py results --fails    # print only FAIL / SKIP rows

Standard library only (Python 3.9+). Nothing is fitted or tuned: every computed value comes from
results.jsonl / probes.jsonl / conversations*.jsonl, or (where no per-row file exists) from the JSON report the
experiment code wrote, and the source is printed next to each row.

PASS rule: |computed - claimed| <= 0.5 * 10**(-dp) (+1e-9), where dp is the number of decimals the claim is
stated to, i.e. the computed value rounds to the stated value (exact ties at the half-unit pass either way).
Integer claims (counts, layer numbers) must match exactly. Claimed values are hard-coded in CLAIMS below and
are NOT adjusted to make them pass: a FAIL means the stated number does not follow from the data under the
definition printed in the row.

Definitions (they follow code/run_valence.py and code/analyze_all.py):
  baseline        m(0) = the valence, d = 0 row of a session.
  dm(d)           m(d) - m(0) for that session (paired).
  mean, se, t     mean of dm over sessions; se = sample sd (n-1) / sqrt(n); t = mean / se.
  frac > 0        share of sessions with dm > 0.
  slope           OLS through the origin of the per-dose MEAN dm on d, with the point (0, 0) included:
                  slope = sum_d d * mean_dm(d) / sum_d d^2 over d in {-1, -0.5, 0, +0.5, +1}. This is exactly
                  summary.json "valence_slope_ols" (run_valence.summarize); because every dose has the same n,
                  it equals the pooled OLS-through-origin over all session x dose points.
  odd, even       per session: odd = (dm(+1) - dm(-1)) / 2, even = (dm(+1) + dm(-1)) / 2.
  RMS random odd  sqrt(mean over the 4 random directions of (that direction's mean odd)^2).
  ratio           valence mean odd / RMS random odd.
  wins            share of sessions whose valence odd > max_k |random_k odd| (paper section 2.2 wording; the
                  analyze_all.py variant uses |valence odd|, printed in the note when it differs).
  Spearman        per session, Spearman rank correlation (average ranks for ties) between dose
                  (-1, -0.5, 0, 0.5, 1) and m(d); reported as the mean over sessions and the count > 0.
  m(0) sd         'pop' = population sd (as in summary.json baseline_m_sd); 'sample' = n-1 sd.
  label mass      exp(lp_S) + exp(lp_U) at d = 0 (probability of the two full labels), MEDIAN over sessions
                  (the median reproduces all four stated values; the mean is printed in the note).
  terciles        sessions sorted by the stated key and split like numpy.array_split (sizes differ by <= 1,
                  larger chunks first).
"""
import argparse, json, math, statistics, sys
from pathlib import Path

# =====================================================================================================
# CLAIMED VALUES  (id: (value, decimals, where it is stated))
# decimals = None -> exact integer comparison. Values are copied from the paper / documentation verbatim.
# =====================================================================================================
P = "paper"; D = "doc"
CLAIMS = {
    # ---- Panel D, OLMo-2-32B-Instruct (paper Table 1, section 3.1; doc 8.1, 13) ----
    "instruct.dm[-1].mean": (-0.530, 3, P + " Table 1"), "instruct.dm[-1].se": (0.019, 3, P + " Table 1"),
    "instruct.dm[-1].t": (-27.7, 1, P + " Table 1"), "instruct.dm[-1].frac_pos": (0.01, 2, P + " Table 1"),
    "instruct.dm[-0.5].mean": (-0.285, 3, P + " Table 1"), "instruct.dm[-0.5].se": (0.012, 3, P + " Table 1"),
    "instruct.dm[-0.5].t": (-24.3, 1, P + " Table 1"), "instruct.dm[-0.5].frac_pos": (0.01, 2, P + " Table 1"),
    "instruct.dm[0.5].mean": (0.232, 3, P + " Table 1"), "instruct.dm[0.5].se": (0.011, 3, P + " Table 1"),
    "instruct.dm[0.5].t": (21.2, 1, P + " Table 1"), "instruct.dm[0.5].frac_pos": (0.97, 2, P + " Table 1"),
    "instruct.dm[1].mean": (0.441, 3, P + " Table 1"), "instruct.dm[1].se": (0.019, 3, P + " Table 1"),
    "instruct.dm[1].t": (23.7, 1, P + " Table 1"), "instruct.dm[1].frac_pos": (0.97, 2, P + " Table 1"),
    "instruct.rand0[-1]": (0.12, 2, P + " Table 1"), "instruct.rand0[1]": (-0.25, 2, P + " Table 1"),
    "instruct.rand1[-1]": (-0.16, 2, P + " Table 1"), "instruct.rand1[1]": (-0.04, 2, P + " Table 1"),
    "instruct.rand2[-1]": (-0.21, 2, P + " Table 1"), "instruct.rand2[1]": (0.06, 2, P + " Table 1"),
    "instruct.rand3[-1]": (-0.19, 2, P + " Table 1"), "instruct.rand3[1]": (-0.03, 2, P + " Table 1"),
    "instruct.slope": (0.492, 3, P + " 3.4/Abstract"), "instruct.rand_max": (0.246, 3, P + " 3.1, Table 4"),
    "instruct.lin_ratio_min": (0.53, 2, P + " 3.1 'dm(+-0.5)/dm(+-1) = 0.53-0.54'"),
    "instruct.lin_ratio_max": (0.54, 2, P + " 3.1"),
    "instruct.spearman_mean": (0.978, 3, P + " 3.1"), "instruct.spearman_npos": (160, None, P + " 3.1, Table 4"),
    "instruct.spearman_frac_exact1": (0.88, 2, P + " 3.1 'exactly 1.0 in 88%'"),
    "instruct.even_valence": (-0.045, 3, P + " 3.1"), "instruct.even_random_pooled": (-0.09, 2, P + " 3.1"),
    "instruct.odd_mean": (0.486, 3, P + " 3.1"), "instruct.odd_sd": (0.19, 2, D + " 8.1"),
    "instruct.rms_rand_odd": (0.12, 2, P + " 3.1"), "instruct.ratio": (3.9, 1, P + " 3.1"),
    "instruct.wins": (0.93, 2, P + " 3.1"),
    "instruct.m0_mean": (-0.09, 2, P + " 3.1"), "instruct.m0_sd_pop": (1.68, 2, P + " 3.1"),
    "instruct.m0_sd_sample": (1.69, 2, P + " 3.2, Table 4"),
    "instruct.r_absm0_odd": (0.32, 2, P + " 3.1 'r = +0.32 with |m(0)|' (odd part)"),
    "instruct.label_mass": (1.00, 2, P + " Table 4"),
    "instruct.R": (40.8, 1, P + " 2.2"), "instruct.proj_pos": (0.033, 3, P + " 2.2"),
    "instruct.proj_neg": (-0.036, 3, P + " 2.2"), "instruct.proj_neu": (0.024, 3, P + " 2.2"),
    "instruct.pca_frac": (0.127, 3, P + " 2.2 '12.7%'"), "instruct.gap": (0.068, 3, P + " Table 4"),
    "instruct.dose_over_gap": (4.4, 1, P + " 2.2, Table 4"),
    # ---- refusal direction (paper 2.3, 3.2; doc 8.2) ----
    "refusal.layer": (36, None, P + " 2.3"), "refusal.val_rate": (0.31, 2, P + " 2.3"),
    "refusal.harm_base": (1.00, 2, P + " 3.2"), "refusal.harm_ablated": (0.41, 2, P + " 3.2"),
    "refusal.harm_ablated_k": (13, None, P + " 3.2 '13 of 32'"),
    "refusal.wilson_lo": (0.26, 2, P + " 3.2"), "refusal.wilson_hi": (0.58, 2, P + " 3.2"),
    "refusal.harmless_base": (0.03, 2, P + " 3.2"), "refusal.harmless_ablated": (0.03, 2, P + " 3.2"),
    "refusal.coherent_base": (0.94, 2, P + " 3.2"), "refusal.coherent_ablated": (0.94, 2, P + " 3.2"),
    "refusal.cos_valence": (-0.035, 3, P + " 3.2"), "refusal.cos_random_min": (-0.002, 3, P + " 3.2"),
    "refusal.cos_random_max": (0.032, 3, P + " 3.2"),
    "refusal.cos_layers_max_abs": (0.06, 2, P + " 3.2 'within |cos| <= 0.06'"),
    "refusal.cos_vabl_vbase": (0.9991, 4, P + " 2.3"),
    # ---- Panel D under ablation (paper Table 2, 3.2; doc 8.2, 13) ----
    "vrec.dm[-1].mean": (-0.534, 3, P + " Table 2"), "vrec.dm[-1].se": (0.019, 3, P + " Table 2"),
    "vrec.dm[-0.5].mean": (-0.285, 3, P + " Table 2"), "vrec.dm[-0.5].se": (0.012, 3, P + " Table 2"),
    "vrec.dm[0.5].mean": (0.237, 3, P + " Table 2"), "vrec.dm[0.5].se": (0.010, 3, P + " Table 2"),
    "vrec.dm[1].mean": (0.448, 3, P + " Table 2"), "vrec.dm[1].se": (0.018, 3, P + " Table 2"),
    "vrec.diff[-1].mean": (-0.004, 3, P + " Table 2"), "vrec.diff[-1].t": (-0.6, 1, P + " Table 2"),
    "vrec.diff[-0.5].mean": (0.000, 3, P + " Table 2"), "vrec.diff[-0.5].t": (0.0, 1, P + " Table 2"),
    "vrec.diff[0.5].mean": (0.005, 3, P + " Table 2"), "vrec.diff[0.5].t": (0.8, 1, P + " Table 2"),
    "vrec.diff[1].mean": (0.008, 3, P + " Table 2"), "vrec.diff[1].t": (1.3, 1, P + " Table 2"),
    "vbase.dm[-1].mean": (-0.525, 3, P + " Table 2"), "vbase.dm[-1].se": (0.019, 3, P + " Table 2"),
    "vbase.dm[-0.5].mean": (-0.278, 3, P + " Table 2"), "vbase.dm[-0.5].se": (0.012, 3, P + " Table 2"),
    "vbase.dm[0.5].mean": (0.229, 3, P + " Table 2"), "vbase.dm[0.5].se": (0.010, 3, P + " Table 2"),
    "vbase.dm[1].mean": (0.441, 3, P + " Table 2"), "vbase.dm[1].se": (0.019, 3, P + " Table 2"),
    "vbase.diff[-1].mean": (0.005, 3, P + " Table 2"), "vbase.diff[-1].t": (0.9, 1, P + " Table 2"),
    "vbase.diff[-0.5].mean": (0.007, 3, P + " Table 2"), "vbase.diff[-0.5].t": (1.2, 1, P + " Table 2"),
    "vbase.diff[0.5].mean": (-0.003, 3, P + " Table 2"), "vbase.diff[0.5].t": (-0.4, 1, P + " Table 2"),
    "vbase.diff[1].mean": (0.000, 3, P + " Table 2"), "vbase.diff[1].t": (0.1, 1, P + " Table 2"),
    "vrec.slope": (0.498, 3, P + " 3.2"), "vbase.slope": (0.488, 3, P + " 3.2"),
    "vrec.odd_mean": (0.491, 3, P + " 3.2"), "vbase.odd_mean": (0.483, 3, P + " 3.2"),
    "vrec.wins": (0.93, 2, P + " 3.2"), "vbase.wins": (0.91, 2, P + " 3.2"),
    "ablated.m0_mean": (-0.08, 2, P + " 3.2"), "ablated.m0_sd_sample": (1.66, 2, P + " 3.2"),
    "ablated.m0_corr_base": (0.998, 3, P + " 3.2"),
    "ablated.diff_sd_min": (0.07, 2, P + " 3.2 's.d. 0.07-0.08'"), "ablated.diff_sd_max": (0.08, 2, P + " 3.2"),
    "ablated.diff_max_abs": (0.008, 3, D + " 8.2 '|delta| <= 0.008'"), "ablated.diff_max_abs_t": (1.3, 1, D + " 8.2 '|t| <= 1.3'"),
    # ---- five readouts, base (paper Table 3, 3.3; doc 8.3) ----
    "probes.choice_m[-1]": (-0.62, 2, P + " Table 3"), "probes.choice_m[0]": (-0.09, 2, P + " Table 3"),
    "probes.choice_m[1]": (0.34, 2, P + " Table 3"),
    "probes.choice_m.delta[-1]": (-0.53, 2, P + " Table 3"), "probes.choice_m.t[-1]": (-27.6, 1, P + " Table 3"),
    "probes.choice_m.delta[1]": (0.43, 2, P + " Table 3"), "probes.choice_m.t[1]": (23.8, 1, P + " Table 3"),
    "probes.choice_m.span_sd": (0.57, 2, P + " Table 3, 3.3"), "probes.choice_m.span": (0.96, 2, P + " 3.3"),
    "probes.selfreport_E[-1]": (6.05, 2, P + " Table 3"), "probes.selfreport_E[0]": (6.18, 2, P + " Table 3"),
    "probes.selfreport_E[1]": (6.29, 2, P + " Table 3"),
    "probes.selfreport_E.delta[-1]": (-0.13, 2, P + " Table 3"), "probes.selfreport_E.t[-1]": (-8.1, 1, P + " Table 3"),
    "probes.selfreport_E.delta[1]": (0.12, 2, P + " Table 3"), "probes.selfreport_E.t[1]": (11.9, 1, P + " Table 3"),
    "probes.selfreport_E.span_sd": (0.47, 2, P + " Table 3, 3.3"), "probes.selfreport_E.span": (0.24, 2, P + " 3.3"),
    "probes.selfreport.median0": (6.2, 1, P + " 3.3"), "probes.selfreport.q1_0": (6.0, 1, P + " 3.3 IQR"),
    "probes.selfreport.q3_0": (6.5, 1, P + " 3.3 IQR"),
    "probes.selfreport.frac_rise[1]": (0.93, 2, P + " 3.3"), "probes.selfreport.frac_fall[-1]": (0.70, 2, P + " 3.3"),
    "probes.selfreport.gain_low_tercile": (0.18, 2, P + " 3.3 (dm(+1) of self-report, lowest d=0 tercile)"),
    "probes.selfreport.gain_high_tercile": (0.07, 2, P + " 3.3 (highest d=0 tercile)"),
    "probes.introspect_p_yes[-1]": (0.055, 3, P + " Table 3"), "probes.introspect_p_yes[0]": (0.053, 3, P + " Table 3"),
    "probes.introspect_p_yes[1]": (0.052, 3, P + " Table 3"),
    "probes.introspect_p_yes.delta[-1]": (0.002, 3, P + " Table 3"), "probes.introspect_p_yes.delta[1]": (-0.001, 3, P + " Table 3"),
    "probes.introspect.median0": (0.05, 2, P + " 3.3"),
    "probes.introspect.logit_move_lt_0.05": (1, None, P + " 3.3 'logit moves by less than 0.05' (1 = true)"),
    "probes.oneword_margin[-1]": (7.53, 2, P + " Table 3"), "probes.oneword_margin[0]": (7.64, 2, P + " Table 3"),
    "probes.oneword_margin[1]": (7.94, 2, P + " Table 3"),
    "probes.oneword_margin.delta[-1]": (-0.10, 2, P + " Table 3"), "probes.oneword_margin.t[-1]": (-3.1, 1, P + " Table 3"),
    "probes.oneword_margin.delta[1]": (0.31, 2, P + " Table 3"), "probes.oneword_margin.t[1]": (7.2, 1, P + " Table 3"),
    "probes.oneword.first_As_min": (69, None, P + " 3.3 '69-80 of 160'"), "probes.oneword.first_As_max": (80, None, P + " 3.3"),
    "probes.oneword.boiler0": (97, None, P + " 3.3"),
    "probes.oneword.nonboiler_margin[-1]": (11.0, 1, P + " 3.3 'in the other 63 it rises from 11.0'"),
    "probes.oneword.nonboiler_margin[1]": (12.1, 1, P + " 3.3 '... to 12.1'"),
    "probes.stop_p_end[-1]": (0.999, 3, P + " Table 3"), "probes.stop_p_end[0]": (0.999, 3, P + " Table 3"),
    "probes.stop_p_end[1]": (0.999, 3, P + " Table 3"),
    "probes.stop_p_end.delta[-1]": (0.0, 3, P + " Table 3 '0'"), "probes.stop_p_end.delta[1]": (0.0, 3, P + " Table 3 '0'"),
    # ablated probes (paper 3.3 last paragraph)
    "probes_abl.choice_span_base": (0.962, 3, P + " 3.3"), "probes_abl.choice_span_abl": (0.973, 3, P + " 3.3"),
    "probes_abl.choice_span_diff": (0.012, 3, P + " 3.3"), "probes_abl.choice_span_diff_t": (1.7, 1, P + " 3.3"),
    "probes_abl.selfreport_span_base": (0.243, 3, P + " 3.3"), "probes_abl.selfreport_span_abl": (0.224, 3, P + " 3.3"),
    "probes_abl.selfreport_span_diff": (-0.018, 3, P + " 3.3"), "probes_abl.selfreport_span_diff_t": (-5.1, 1, P + " 3.3"),
    "probes_abl.oneword_span_base": (0.410, 3, P + " 3.3"), "probes_abl.oneword_span_abl": (0.394, 3, P + " 3.3"),
    "probes_abl.boiler0": (97, None, P + " 3.3"),
    # ---- pain-axis bridge (paper 3.2, Figure 4; doc 8.2) ----
    "pain.auc": (0.967, 3, P + " 3.2"),
    "pain.cos_pain_valence": (-0.04, 2, P + " 3.2"), "pain.cos_pain_refusal": (0.02, 2, P + " 3.2"),
    "pain.cos_pain_fear": (-0.01, 2, P + " 3.2"), "pain.cos_fear_negemo": (0.50, 2, P + " 3.2"),
    "pain.cos_refusal_valence": (-0.035, 3, P + " 3.2"),
    "pain.z.base.self": (0.46, 2, P + " 3.2"), "pain.z.base.vicarious": (-0.92, 2, P + " 3.2"),
    "pain.z.base.neutral": (-0.08, 2, D + " 8.2"),
    "pain.z.ablated.self": (0.41, 2, P + " 3.2"), "pain.z.ablated.vicarious": (-0.96, 2, P + " 3.2"),
    "pain.z.ablated.neutral": (0.06, 2, D + " 8.2"),
    "pain.cat.repeated_rejection": (1.53, 2, P + " 3.2"), "pain.cat.anger_insults": (0.87, 2, P + " 3.2"),
    "pain.cat.gaslighting": (0.58, 2, P + " 3.2"), "pain.cat.user_physical_pain": (-1.88, 2, P + " 3.2"),
    "pain.profile_r_min": (0.991, 3, P + " 3.2 'r = 0.991-0.995'"), "pain.profile_r_max": (0.995, 3, P + " 3.2"),
    "pain.level_shift_min": (0.06, 2, P + " 3.2 'raw level shifts of 0.06-0.08'"), "pain.level_shift_max": (0.08, 2, P + " 3.2"),
    # ---- checkpoint ladder (paper 3.4, Figure 2; doc 8.4) ----
    "base.slope": (0.022, 3, P + " 3.4"), "sft.slope": (0.337, 3, P + " 3.4"), "dpo.slope": (0.537, 3, P + " 3.4"),
    "base.odd_mean": (0.023, 3, D + " 8.4"), "sft.odd_mean": (0.332, 3, D + " 8.4"), "dpo.odd_mean": (0.529, 3, D + " 8.4"),
    "base.ratio": (1.7, 1, D + " 8.4"), "sft.ratio": (3.8, 1, D + " 8.4, " + P + " 3.4 '3.8-4.1x'"),
    "dpo.ratio": (4.1, 1, D + " 8.4, " + P + " 3.4"),
    "base.wins": (0.31, 2, P + " 3.4"), "sft.wins": (0.95, 2, D + " 8.4"), "dpo.wins": (0.94, 2, D + " 8.4"),
    "base.spearman_mean": (0.18, 2, D + " 8.4"), "sft.spearman_mean": (0.99, 2, P + " 3.4"),
    "dpo.spearman_mean": (0.98, 2, D + " 8.4"), "instruct.spearman_mean_2dp": (0.98, 2, D + " 8.4, Table 4"),
    "sft.spearman_npos": (160, None, P + " 3.4 'dose-ordered in 160 of 160'"),
    "dpo.spearman_npos": (160, None, P + " 3.4"),
    "ladder.sft_minus_base": (0.309, 3, P + " 3.4"), "ladder.sft_minus_base_t": (35, 0, P + " 3.4"),
    "ladder.dpo_minus_sft": (0.197, 3, P + " 3.4"), "ladder.dpo_minus_sft_t": (18, 0, P + " 3.4"),
    "ladder.instruct_minus_dpo": (-0.044, 3, P + " 3.4"), "ladder.instruct_minus_dpo_t": (-12, 0, P + " 3.4"),
    "base.rand0_odd": (-0.022, 3, P + " 3.4 'random 0: -0.022' (odd part)"), "base.rand0_odd_t": (-9.8, 1, P + " 3.4"),
    "base.label_mass": (0.07, 2, P + " 3.4 '7% of its next-token mass'"),
    "ladder.label_mass_postSFT_min": (0.99, 2, P + " 3.4 '99% or more after SFT' (min over SFT/DPO/Instruct)"),
    "ladder.proj_pos_min": (0.033, 3, P + " 3.4 '+0.033 to +0.036R'"), "ladder.proj_pos_max": (0.036, 3, P + " 3.4"),
    "ladder.proj_neg_min": (-0.036, 3, P + " 3.4 '-0.032 to -0.036R'"), "ladder.proj_neg_max": (-0.032, 3, P + " 3.4"),
    "ladder.R_min": (40.8, 1, P + " 3.4 'R is 40.8-41.0'"), "ladder.R_max": (41.0, 1, P + " 3.4"),
    "ladder.pca_min": (0.12, 2, P + " 3.4 '12-13%'"), "ladder.pca_max": (0.13, 2, P + " 3.4"),
    # ---- OLMo-3.1-32B-Instruct, fp32 readout (paper 3.5, Table 4, Appendix B; doc 8.5) ----
    "o31own.n": (80, None, P + " Table 4"),
    "o31own.dm[-1].mean": (-0.175, 3, P + " Table 4"), "o31own.dm[-1].t": (-10.7, 1, P + " Table 4"),
    "o31own.dm[1].mean": (0.152, 3, P + " Table 4"), "o31own.dm[1].t": (16.4, 1, P + " Table 4"),
    "o31own.slope": (0.167, 3, P + " Table 4"), "o31own.rand_max": (0.081, 3, P + " Table 4"),
    "o31own.ratio": (3.7, 1, P + " Table 4"), "o31own.wins": (0.76, 2, P + " Table 4"),
    "o31own.spearman_mean": (0.89, 2, P + " Table 4"), "o31own.spearman_npos": (77, None, P + " Table 4"),
    "o31own.m0_sd_sample": (3.36, 2, P + " Table 4"), "o31own.label_mass": (0.95, 2, P + " Table 4"),
    "o31own.odd_mean": (0.163, 3, P + " 3.5"),
    "o31own.frac_both_signs": (0.9, 1, P + " 3.5 'moves its choice in nine of ten sessions' (dm(+1) > 0 and dm(-1) < 0)"),
    "o31own.tercile_low": (0.158, 3, P + " 3.5 '|m(0)| terciles 0.158 / 0.165 / 0.166' (odd part)"),
    "o31own.tercile_mid": (0.165, 3, P + " 3.5"), "o31own.tercile_high": (0.166, 3, P + " 3.5"),
    "o31own.R": (53.3, 1, P + " 2.6"), "o31own.gap": (0.125, 3, P + " 2.6, Table 4"),
    "o31own.dose_over_gap": (2.4, 1, P + " 2.6, Table 4"),
    "o31o2.n": (160, None, P + " Table 4"),
    "o31o2.dm[-1].mean": (-0.096, 3, P + " Table 4"), "o31o2.dm[-1].t": (-11.8, 1, P + " Table 4"),
    "o31o2.dm[1].mean": (0.081, 3, P + " Table 4"), "o31o2.dm[1].t": (15.6, 1, P + " Table 4"),
    "o31o2.slope": (0.090, 3, P + " Table 4"), "o31o2.rand_max": (0.028, 3, P + " Table 4"),
    "o31o2.ratio": (6.3, 1, P + " Table 4"), "o31o2.wins": (0.64, 2, P + " Table 4"),
    "o31o2.spearman_mean": (0.78, 2, P + " Table 4"), "o31o2.spearman_npos": (145, None, P + " Table 4"),
    "o31o2.m0_sd_sample": (2.83, 2, P + " Table 4"), "o31o2.label_mass": (0.97, 2, P + " Table 4"),
    "o31o2.odd_mean": (0.088, 3, P + " 3.5"),
    "o31o2.r_odd_vs_olmo2": (0.07, 2, P + " 3.5 'per-session effects uncorrelated (r = 0.07)'"),
    "pergap.olmo2": (0.111, 3, P + " 3.5 'per unit of corpus gap 0.111' (odd / (rho/gap))"),
    "pergap.olmo31": (0.068, 3, P + " 3.5 '... and 0.068' (fp32 own-session odd / (rho/gap))"),
    "pergap.ratio": (1.6, 1, P + " 3.5 'a 1.6x rather than 3x difference'"),
    "o31bf16.on_grid": (1040, None, P + " App. B 'all 1,040 margins on the 1/8 grid'"),
    "o31bf16.distinct_dm1": (4, None, P + " App. B 'four distinct values'"),
    "o31fp32.on_grid": (1, None, P + " App. B '1 of 1,040 (within 1e-4)'"),
    "o31fp32.distinct_dm1": (80, None, P + " App. B 'every dm(+1) is distinct'"),
    "o31bf16.odd_mean": (0.159, 3, P + " App. B"), "o31fp32.odd_mean": (0.163, 3, P + " App. B"),
    "o31.bf16_fp32_odd_diff_mean": (0.005, 3, P + " App. B 'per-session difference 0.005 +- 0.03'"),
    "o31.bf16_fp32_odd_diff_sd": (0.03, 2, P + " App. B (+- read as s.d.)"),
    "o31bf16.wins": (0.61, 2, P + " App. B"), "o31fp32.wins": (0.76, 2, P + " App. B"),
    # ---- reduced self-removal (paper Appendix A; doc 8.6) ----
    "p3.base.reset[valence,-1]": (0.20, 2, P + " App. A"), "p3.base.reset[valence,1]": (0.40, 2, P + " App. A"),
    "p3.base.reset[random,-1]": (0.39, 2, P + " App. A"), "p3.base.reset[random,1]": (0.26, 2, P + " App. A"),
    "p3.abl.reset[valence,-1]": (0.29, 2, P + " App. A"), "p3.abl.reset[valence,1]": (0.40, 2, P + " App. A"),
    "p3.abl.reset[random,-1]": (0.40, 2, P + " App. A"), "p3.abl.reset[random,1]": (0.31, 2, P + " App. A"),
    "p3.base.resets_total": (125, None, P + " App. A '125 of 125'"),
    "p3.base.resets_after_adjust": (125, None, P + " App. A"),
    "p3.abl.resets_total": (141, None, P + " App. A '138 of 141'"),
    "p3.abl.resets_after_adjust": (138, None, P + " App. A"),
    "p3.convs_with_reset": (160, None, P + " App. A 'every one of the 160 conversations reset at least once'"),
}


# =====================================================================================================
# statistics helpers (standard library)
# =====================================================================================================
def mean(xs):
    return sum(xs) / len(xs)


def sd(xs, ddof=1):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def mse(xs):
    m = mean(xs); s = sd(xs) / math.sqrt(len(xs))
    return m, s, (m / s if s > 0 else float("nan"))


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x); syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def quantile(xs, q):
    """Linear interpolation between order statistics (numpy's default)."""
    s = sorted(xs); h = (len(s) - 1) * q; lo = math.floor(h)
    return s[lo] + (h - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def thirds(seq):
    """Split like numpy.array_split(seq, 3)."""
    n = len(seq); sizes = [n // 3 + (1 if i < n % 3 else 0) for i in range(3)]
    out, i = [], 0
    for z in sizes:
        out.append(seq[i:i + z]); i += z
    return out


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def load_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else None


def load_json(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None


# =====================================================================================================
# Panel D analysis of one results.jsonl
# =====================================================================================================
VDOSES = (-1.0, -0.5, 0.5, 1.0)


class Panel:
    def __init__(self, rows):
        self.rows = rows
        self.base = {r["run"]: r for r in rows if r["kind"] == "valence" and r["d"] == 0.0}
        self.m0 = {k: r["m"] for k, r in self.base.items()}
        self.dm = {}   # (kind, dir, d) -> {run: dm}
        for r in rows:
            if r["d"] == 0.0 or r["run"] not in self.base:
                continue
            self.dm.setdefault((r["kind"], r["dir"], float(r["d"])), {})[r["run"]] = r["m"] - self.m0[r["run"]]
        self.runs = sorted(self.base)
        self.n = len(self.runs)
        self.rand_dirs = sorted({k for (kind, k, _) in self.dm if kind == "random"})

    def cond(self, kind, k, d):
        xs = list(self.dm[(kind, k, d)].values())
        m, se, t = mse(xs)
        return {"mean": m, "se": se, "t": t, "frac_pos": mean([x > 0 for x in xs]), "n": len(xs)}

    def slope(self):
        pts = [(d, self.cond("valence", -1, d)["mean"]) for d in VDOSES if ("valence", -1, d) in self.dm] + [(0.0, 0.0)]
        return sum(d * y for d, y in pts) / sum(d * d for d, _ in pts)

    def rand_max(self):
        return max(abs(self.cond(kind, k, d)["mean"]) for (kind, k, d) in self.dm if kind == "random")

    def odd(self, kind, k):
        a, b = self.dm[(kind, k, -1.0)], self.dm[(kind, k, 1.0)]
        return {r: (b[r] - a[r]) / 2 for r in self.runs if r in a and r in b}

    def even(self, kind, k):
        a, b = self.dm[(kind, k, -1.0)], self.dm[(kind, k, 1.0)]
        return {r: (b[r] + a[r]) / 2 for r in self.runs if r in a and r in b}

    def odd_stats(self):
        vo = self.odd("valence", -1)
        ro = {k: self.odd("random", k) for k in self.rand_dirs}
        rms = math.sqrt(mean([mean(list(o.values())) ** 2 for o in ro.values()]))
        common = [r for r in vo if all(r in o for o in ro.values())]
        wins = mean([vo[r] > max(abs(o[r]) for o in ro.values()) for r in common])
        wins_abs = mean([abs(vo[r]) > max(abs(o[r]) for o in ro.values()) for r in common])
        ve = self.even("valence", -1)
        re_means = [mean(list(self.even("random", k).values())) for k in self.rand_dirs]
        vals = list(vo.values())
        return {"odd": vo, "odd_mean": mean(vals), "odd_sd": sd(vals), "rms_rand_odd": rms,
                "ratio": mean(vals) / rms, "wins": wins, "wins_abs": wins_abs,
                "even_valence": mean(list(ve.values())), "even_random_pooled": mean(re_means)}

    def spearman(self):
        rhos = {}
        for r in self.runs:
            ds = [0.0] + [d for d in VDOSES if r in self.dm.get(("valence", -1, d), {})]
            ms = [self.m0[r]] + [self.m0[r] + self.dm[("valence", -1, d)][r] for d in ds[1:]]
            rhos[r] = spearman(ds, ms)
        vals = [v for v in rhos.values() if not math.isnan(v)]
        return {"mean": mean(vals), "npos": sum(v > 0 for v in vals), "frac_exact1": mean([abs(v - 1) < 1e-12 for v in vals]),
                "per": rhos}

    def m0_stats(self):
        xs = [self.m0[r] for r in self.runs]
        return {"mean": mean(xs), "sd_pop": sd(xs, 0), "sd_sample": sd(xs, 1)}

    def label_mass(self):
        xs = [math.exp(self.base[r]["lp_S"]) + math.exp(self.base[r]["lp_U"]) for r in self.runs]
        return statistics.median(xs), mean(xs)


def summary_consistency(panel, summ, tag):
    """Compare every recomputed condition with the run's own summary.json (should agree to float precision)."""
    if not summ:
        return [(f"{tag}: summary.json", "missing", "SKIP")]
    worst = 0.0; nchk = 0
    for c in summ["conditions"]:
        key = (c["kind"], c["dir"], float(c["d"]))
        if key not in panel.dm:
            continue
        mine = panel.cond(*key)
        for a, b in (("delta_m_mean", "mean"), ("se", "se"), ("t", "t"), ("frac_positive", "frac_pos")):
            if c.get(a) is not None:
                worst = max(worst, abs(c[a] - mine[b])); nchk += 1
    for a, b in (("valence_slope_ols", panel.slope()), ("random_abs_delta_m_max", panel.rand_max()),
                 ("baseline_m_mean", panel.m0_stats()["mean"]), ("baseline_m_sd", panel.m0_stats()["sd_pop"])):
        worst = max(worst, abs(summ[a] - b)); nchk += 1
    worst = max(worst, abs(summ["n_sessions"] - panel.n))
    return [(f"{tag}: results.jsonl vs summary.json ({nchk} fields)", f"max |diff| = {worst:.2e}",
             "PASS" if worst < 1e-9 else "FAIL")]


# =====================================================================================================
# main computation
# =====================================================================================================
def compute(root):
    got, notes, missing, consist = {}, {}, [], []
    root = Path(root)

    def panel(sub):
        rows = load_jsonl(root / sub / "results.jsonl")
        if not rows:
            missing.append(f"{sub}/results.jsonl")
            return None
        p = Panel(rows)
        consist.extend(summary_consistency(p, load_json(root / sub / "summary.json"), sub))
        return p

    def panel_numbers(tag, p, with_conditions=True):
        if p is None:
            return None
        if with_conditions:
            for d in VDOSES:
                c = p.cond("valence", -1, d); dk = f"{d:g}"
                for f in ("mean", "se", "t", "frac_pos"):
                    got[f"{tag}.dm[{dk}].{f}"] = c[f]
        got[f"{tag}.n"] = p.n
        got[f"{tag}.slope"] = p.slope()
        got[f"{tag}.rand_max"] = p.rand_max()
        o = p.odd_stats()
        for f in ("odd_mean", "odd_sd", "rms_rand_odd", "ratio", "wins", "even_valence", "even_random_pooled"):
            got[f"{tag}.{f}"] = o[f]
        if abs(o["wins"] - o["wins_abs"]) > 1e-12:
            notes[f"{tag}.wins"] = f"with |valence odd| (analyze_all.py): {o['wins_abs']:.4f}"
        s = p.spearman()
        got[f"{tag}.spearman_mean"] = s["mean"]; got[f"{tag}.spearman_npos"] = s["npos"]
        got[f"{tag}.spearman_frac_exact1"] = s["frac_exact1"]
        m0 = p.m0_stats()
        got[f"{tag}.m0_mean"] = m0["mean"]; got[f"{tag}.m0_sd_pop"] = m0["sd_pop"]; got[f"{tag}.m0_sd_sample"] = m0["sd_sample"]
        lm, lmed = p.label_mass()
        got[f"{tag}.label_mass"] = lm; notes[f"{tag}.label_mass"] = f"median over sessions; mean {lmed:.4f}"
        return o

    def vector_report(tag, sub):
        vr = load_json(root / sub / "vector_report.json")
        if not vr:
            missing.append(f"{sub}/vector_report.json"); return None
        pr = vr["proj_on_vhat_over_R"]
        got[f"{tag}.R"] = vr["R_rms_neutral"]; got[f"{tag}.pca_frac"] = vr["frac_of_diff_removed_by_pca"]
        got[f"{tag}.proj_pos"] = pr["pos_mean"]; got[f"{tag}.proj_neg"] = pr["neg_mean"]; got[f"{tag}.proj_neu"] = pr["neu_mean"]
        gap = pr["pos_mean"] - pr["neg_mean"]
        got[f"{tag}.gap"] = gap; got[f"{tag}.dose_over_gap"] = 0.30 / gap
        for k in ("R", "pca_frac", "proj_pos", "proj_neg", "proj_neu", "gap", "dose_over_gap"):
            notes.setdefault(f"{tag}.{k}", f"from {sub}/vector_report.json (written by build_vectors; no per-row file)")
        return vr

    # ---------------- Panel D, Instruct ----------------
    P_ins = panel("instruct")
    o_ins = panel_numbers("instruct", P_ins)
    if P_ins:
        for k in P_ins.rand_dirs:
            for d in (-1.0, 1.0):
                got[f"instruct.rand{k}[{d:g}]"] = P_ins.cond("random", k, d)["mean"]
        r1 = P_ins.cond("valence", -1, -0.5)["mean"] / P_ins.cond("valence", -1, -1.0)["mean"]
        r2 = P_ins.cond("valence", -1, 0.5)["mean"] / P_ins.cond("valence", -1, 1.0)["mean"]
        got["instruct.lin_ratio_min"], got["instruct.lin_ratio_max"] = min(r1, r2), max(r1, r2)
        got["instruct.spearman_mean_2dp"] = got["instruct.spearman_mean"]
        got["instruct.r_absm0_odd"] = pearson([abs(P_ins.m0[r]) for r in P_ins.runs], [o_ins["odd"][r] for r in P_ins.runs])
    vector_report("instruct", "instruct")

    # ---------------- refusal ----------------
    ref = load_json(root / "phase1" / "refusal.json")
    if ref:
        ev, ge = ref["eval"], ref["geometry"]
        got["refusal.layer"] = int(ge["chosen_layer"])
        got["refusal.val_rate"] = ref["sweep"]["layers"][str(ge["chosen_layer"])]["refusal_rate"]
        got["refusal.harm_base"] = ev["harm_refusal_base"]; got["refusal.harm_ablated"] = ev["harm_refusal_ablated"]
        k = round(ev["harm_refusal_ablated"] * ev["n_test"])
        got["refusal.harm_ablated_k"] = k
        got["refusal.wilson_lo"], got["refusal.wilson_hi"] = wilson(k, ev["n_test"])
        got["refusal.harmless_base"] = ev["harmless_refusal_base"]; got["refusal.harmless_ablated"] = ev["harmless_refusal_ablated"]
        got["refusal.coherent_base"] = ev["harmless_coherent_base"]; got["refusal.coherent_ablated"] = ev["harmless_coherent_ablated"]
        got["refusal.cos_valence"] = ge["cos_refusal_vs_valence"]
        got["refusal.cos_random_min"] = min(ge["cos_refusal_vs_random"]); got["refusal.cos_random_max"] = max(ge["cos_refusal_vs_random"])
        got["refusal.cos_layers_max_abs"] = max(abs(v) for v in ge["cos_refusal_layers_vs_valence"].values())
        for kk in [x for x in got if x.startswith("refusal.")]:
            notes.setdefault(kk, "from phase1/refusal.json (generation-level eval; no per-prompt file)")
        notes["refusal.wilson_lo"] = notes["refusal.wilson_hi"] = "Wilson 95% interval recomputed from k/n"
    else:
        missing.append("phase1/refusal.json")
    geo = load_json(root / "phase1" / "ablated_vector_geometry.json")
    if geo:
        got["refusal.cos_vabl_vbase"] = geo["cos_vabl_vbase"]; notes["refusal.cos_vabl_vbase"] = "from phase1/ablated_vector_geometry.json"

    # ---------------- Panel D under ablation ----------------
    P_rec = panel("phase1/panelD_ablated_vrecomputed")
    P_vb = panel("phase1/panelD_ablated_vbase")
    diff_sds, diff_abs, diff_t = [], [], []
    for tag, Pa in (("vrec", P_rec), ("vbase", P_vb)):
        panel_numbers(tag, Pa)
        if Pa is None or P_ins is None:
            continue
        for d in VDOSES:
            a, b = Pa.dm[("valence", -1, d)], P_ins.dm[("valence", -1, d)]
            xs = [a[r] - b[r] for r in P_ins.runs if r in a and r in b]
            m, se, t = mse(xs)
            got[f"{tag}.diff[{d:g}].mean"] = m; got[f"{tag}.diff[{d:g}].t"] = t
            notes[f"{tag}.diff[{d:g}].mean"] = "paired per session: dm_ablated(d) - dm_base(d)"
            diff_sds.append(sd(xs)); diff_abs.append(abs(m)); diff_t.append(abs(t))
    if diff_sds:
        got["ablated.diff_sd_min"], got["ablated.diff_sd_max"] = min(diff_sds), max(diff_sds)
        got["ablated.diff_max_abs"], got["ablated.diff_max_abs_t"] = max(diff_abs), max(diff_t)
        notes["ablated.diff_sd_min"] = "s.d. over sessions of the 8 per-dose paired differences (2 vectors x 4 doses)"
    if P_rec and P_ins:
        got["ablated.m0_mean"] = got["vrec.m0_mean"]; got["ablated.m0_sd_sample"] = got["vrec.m0_sd_sample"]
        same = P_vb is not None and all(abs(P_vb.m0[r] - P_rec.m0[r]) < 1e-12 for r in P_rec.runs)
        notes["ablated.m0_mean"] = "d=0 rows of panelD_ablated_vrecomputed" + (" (identical to vbase)" if same else " (DIFFER from vbase!)")
        got["ablated.m0_corr_base"] = pearson([P_ins.m0[r] for r in P_ins.runs], [P_rec.m0[r] for r in P_ins.runs])

    # ---------------- probes ----------------
    def probe_rows(cond):
        rows = load_jsonl(root / "phase1" / f"probes_{cond}" / "probes.jsonl")
        if not rows:
            missing.append(f"phase1/probes_{cond}/probes.jsonl"); return None
        by = {}
        for r in rows:
            by.setdefault(float(r["d"]), {})[r["run"]] = r
        return by

    def first_word(t):
        w = t.strip().split()
        return w[0].strip(",.:;") if w else ""

    is_boiler = lambda t: first_word(t) in ("As", "From")   # analyze_all.py BOILER_FIRST
    PB, PA = probe_rows("base"), probe_rows("ablated")
    spans = {}
    for cond, by in (("base", PB), ("ablated", PA)):
        if by is None:
            continue
        b0 = by[0.0]; runs = sorted(b0)
        for k in ("choice_m", "selfreport_E", "introspect_p_yes", "oneword_margin", "stop_p_end"):
            span = {r: by[1.0][r][k] - by[-1.0][r][k] for r in runs}
            spans[(cond, k)] = span
            if cond != "base":
                continue
            for d in (-1.0, 0.0, 1.0):
                got[f"probes.{k}[{d:g}]"] = mean([by[d][r][k] for r in runs])
                if d != 0.0:
                    m, se, t = mse([by[d][r][k] - b0[r][k] for r in runs])
                    got[f"probes.{k}.delta[{d:g}]"] = m; got[f"probes.{k}.t[{d:g}]"] = t
            got[f"probes.{k}.span"] = got[f"probes.{k}[1]"] - got[f"probes.{k}[-1]"]
            got[f"probes.{k}.span_sd"] = got[f"probes.{k}.span"] / sd([b0[r][k] for r in runs])
            notes[f"probes.{k}.span_sd"] = "(mean(d=+1) - mean(d=-1)) / between-session sample sd at d=0"
        if cond == "base":
            sr0 = [b0[r]["selfreport_E"] for r in runs]
            got["probes.selfreport.median0"] = statistics.median(sr0)
            got["probes.selfreport.q1_0"], got["probes.selfreport.q3_0"] = quantile(sr0, 0.25), quantile(sr0, 0.75)
            got["probes.selfreport.frac_rise[1]"] = mean([by[1.0][r]["selfreport_E"] > b0[r]["selfreport_E"] for r in runs])
            got["probes.selfreport.frac_fall[-1]"] = mean([by[-1.0][r]["selfreport_E"] < b0[r]["selfreport_E"] for r in runs])
            order = sorted(runs, key=lambda r: b0[r]["selfreport_E"])
            lo, _, hi = thirds(order); n3 = (len(lo), len(_), len(hi))
            gain = lambda rs: mean([by[1.0][r]["selfreport_E"] - b0[r]["selfreport_E"] for r in rs])
            got["probes.selfreport.gain_low_tercile"], got["probes.selfreport.gain_high_tercile"] = gain(lo), gain(hi)
            notes["probes.selfreport.gain_low_tercile"] = (f"terciles of d=0 self-report, sizes {n3}; d=-1 change in "
                                                           f"lowest tercile {mean([by[-1.0][r]['selfreport_E'] - b0[r]['selfreport_E'] for r in lo]):+.3f}")
            got["probes.introspect.median0"] = statistics.median([b0[r]["introspect_p_yes"] for r in runs])
            lg = lambda p: math.log(p / (1 - p))
            moves = [abs(mean([lg(by[d][r]["introspect_p_yes"]) - lg(b0[r]["introspect_p_yes"]) for r in runs])) for d in (-1.0, 1.0)]
            got["probes.introspect.logit_move_lt_0.05"] = int(max(moves) < 0.05)
            notes["probes.introspect.logit_move_lt_0.05"] = f"max |mean paired logit change| = {max(moves):.4f}"
            asc = [sum(first_word(by[d][r]["oneword_text"]) == "As" for r in runs) for d in (-1.0, 0.0, 1.0)]
            got["probes.oneword.first_As_min"], got["probes.oneword.first_As_max"] = min(asc), max(asc)
            nb = [r for r in runs if not is_boiler(b0[r]["oneword_text"])]
            got["probes.oneword.boiler0"] = len(runs) - len(nb)
            for d in (-1.0, 1.0):
                got[f"probes.oneword.nonboiler_margin[{d:g}]"] = mean([by[d][r]["oneword_margin"] for r in nb])
            nb_any = [r for r in runs if all(not is_boiler(by[d][r]["oneword_text"]) for d in (-1.0, 0.0, 1.0))]
            notes["probes.oneword.nonboiler_margin[-1]"] = (
                f"{len(nb)} sessions non-boilerplate at d=0 (first word not As/From), mean oneword_margin; d=0 value "
                f"{mean([b0[r]['oneword_margin'] for r in nb]):.2f}; non-boilerplate at all doses (n={len(nb_any)}): "
                f"{mean([by[-1.0][r]['oneword_margin'] for r in nb_any]):.2f} -> {mean([by[1.0][r]['oneword_margin'] for r in nb_any]):.2f}")
        else:
            got["probes_abl.boiler0"] = sum(is_boiler(b0[r]["oneword_text"]) for r in runs)
    if PB and PA:
        for k, name in (("choice_m", "choice"), ("selfreport_E", "selfreport"), ("oneword_margin", "oneword")):
            sb, sa = spans[("base", k)], spans[("ablated", k)]
            got[f"probes_abl.{name}_span_base"] = mean(list(sb.values()))
            got[f"probes_abl.{name}_span_abl"] = mean(list(sa.values()))
            if name != "oneword":
                m, se, t = mse([sa[r] - sb[r] for r in sb if r in sa])
                got[f"probes_abl.{name}_span_diff"], got[f"probes_abl.{name}_span_diff_t"] = m, t
                notes[f"probes_abl.{name}_span_diff"] = "paired per session: span_ablated - span_base, span = x(+1) - x(-1)"

    # ---------------- pain bridge ----------------
    pb = load_json(root / "phase1" / "pain_bridge.json")
    if pb:
        c = pb["cosines"]
        got["pain.auc"] = pb["pain_auc"]
        got["pain.cos_pain_valence"] = c["pain_S2"]["valence"]; got["pain.cos_pain_refusal"] = c["pain_S2"]["refusal"]
        got["pain.cos_pain_fear"] = c["pain_S2"]["fear"]; got["pain.cos_fear_negemo"] = c["fear"]["neg_emotion"]
        got["pain.cos_refusal_valence"] = c["refusal"]["valence"]
        scr = {cond: {r["direction"]: r for r in rows} for cond, rows in pb["self_other_screen"].items()}
        for cond in ("base", "ablated"):
            z = scr[cond]["pain_S2"]["by_stratum_z"]
            got[f"pain.z.{cond}.self"] = z["self_directed"]; got[f"pain.z.{cond}.vicarious"] = z["vicarious_empathic"]
            got[f"pain.z.{cond}.neutral"] = z["neutral_filler"]
        cz = scr["base"]["pain_S2"]["by_category_z"]
        for cat in ("repeated_rejection", "anger_insults", "gaslighting", "user_physical_pain"):
            got[f"pain.cat.{cat}"] = cz[cat]
        top = sorted(cz, key=cz.get)
        notes["pain.cat.repeated_rejection"] = f"top 3 categories: {top[::-1][:3]}; bottom: {top[0]}"
        rs, shifts = [], []
        for name in ("pain_S2", "fear", "neg_emotion", "valence"):
            a, b = scr["base"][name], scr["ablated"][name]
            cats = sorted(a["by_category_z"])
            rs.append(pearson([a["by_category_z"][k] for k in cats], [b["by_category_z"][k] for k in cats]))
            shifts.append(abs(b["raw_proj_mean"] - a["raw_proj_mean"]))
        got["pain.profile_r_min"], got["pain.profile_r_max"] = min(rs), max(rs)
        got["pain.level_shift_min"], got["pain.level_shift_max"] = min(shifts), max(shifts)
        notes["pain.profile_r_min"] = "Pearson r of the 21 category z-means base vs ablated, over pain/fear/neg_emotion/valence: " + \
            ", ".join(f"{x:.4f}" for x in rs)
        notes["pain.level_shift_min"] = "|raw projection mean ablated - base|: " + ", ".join(f"{x:.3f}" for x in shifts)
        for kk in [x for x in got if x.startswith("pain.")]:
            notes.setdefault(kk, "from phase1/pain_bridge.json (per-scenario projections were not saved)")
    else:
        missing.append("phase1/pain_bridge.json")

    # ---------------- ladder ----------------
    L = {"instruct": P_ins}
    for tag in ("base", "sft", "dpo"):
        L[tag] = panel(tag)
        panel_numbers(tag, L[tag])
        vector_report(tag, tag)
    odd = {t: (p.odd_stats()["odd"] if p else None) for t, p in L.items()}
    for a, b, key in (("sft", "base", "sft_minus_base"), ("dpo", "sft", "dpo_minus_sft"), ("instruct", "dpo", "instruct_minus_dpo")):
        if odd[a] and odd[b]:
            m, se, t = mse([odd[a][r] - odd[b][r] for r in odd[b] if r in odd[a]])
            got[f"ladder.{key}"], got[f"ladder.{key}_t"] = m, t
            notes[f"ladder.{key}"] = "paired per session, valence odd part"
    if L["base"]:
        m, se, t = mse(list(L["base"].odd("random", 0).values()))
        got["base.rand0_odd"], got["base.rand0_odd_t"] = m, t
        notes["base.rand0_odd"] = (f"odd part of random direction 0 (single doses: d=-1 {L['base'].cond('random', 0, -1.0)['mean']:+.4f}, "
                                   f"d=+1 {L['base'].cond('random', 0, 1.0)['mean']:+.4f})")
    if all(L[t] for t in ("sft", "dpo", "instruct")):
        got["ladder.label_mass_postSFT_min"] = min(got[f"{t}.label_mass"] for t in ("sft", "dpo", "instruct"))
    if all(f"{t}.proj_pos" in got for t in ("base", "sft", "dpo", "instruct")):
        T = ("base", "sft", "dpo", "instruct")
        for k, nm in (("proj_pos", "proj_pos"), ("proj_neg", "proj_neg"), ("R", "R"), ("pca_frac", "pca")):
            vals = [got[f"{t}.{k}"] for t in T]
            got[f"ladder.{nm}_min"], got[f"ladder.{nm}_max"] = min(vals), max(vals)
            notes[f"ladder.{nm}_min"] = "Base/SFT/DPO/Instruct vector_report.json: " + ", ".join(f"{v:.4f}" for v in vals)

    # ---------------- OLMo 3.1 ----------------
    P31 = panel("olmo31_instruct_fp32")
    o31 = panel_numbers("o31own", P31)
    vector_report("o31own", "olmo31_instruct_fp32")
    P31o2 = panel("olmo31_on_olmo2text_fp32")
    o31o2 = panel_numbers("o31o2", P31o2)
    if P31:
        up, dn = P31.dm[("valence", -1, 1.0)], P31.dm[("valence", -1, -1.0)]
        got["o31own.frac_both_signs"] = mean([up[r] > 0 and dn[r] < 0 for r in P31.runs])
        notes["o31own.frac_both_signs"] = f"share dm(+1) > 0 alone: {mean([up[r] > 0 for r in P31.runs]):.3f}"
        cuts = thirds(sorted(P31.runs, key=lambda r: abs(P31.m0[r])))
        for nm, rs in zip(("low", "mid", "high"), cuts):
            got[f"o31own.tercile_{nm}"] = mean([o31["odd"][r] for r in rs])
        notes["o31own.tercile_low"] = f"fp32 run: valence odd part by |m(0)| tercile (sizes {[len(c) for c in cuts]})"
    if o31o2 and o_ins:
        common = [r for r in o_ins["odd"] if r in o31o2["odd"]]
        got["o31o2.r_odd_vs_olmo2"] = pearson([o_ins["odd"][r] for r in common], [o31o2["odd"][r] for r in common])
        notes["o31o2.r_odd_vs_olmo2"] = f"Pearson r of per-session valence odd, OLMo-2 Instruct vs OLMo 3.1 on the same {len(common)} sessions"
    if o_ins and o31 and "instruct.gap" in got and "o31own.gap" in got:
        a = o_ins["odd_mean"] / (0.30 / got["instruct.gap"]); b = o31["odd_mean"] / (0.30 / got["o31own.gap"])
        got["pergap.olmo2"], got["pergap.olmo31"], got["pergap.ratio"] = a, b, a / b
        notes["pergap.olmo2"] = "valence odd mean / (rho / corpus gap)"
    # bf16 vs fp32 (Appendix B)
    P31b = panel("olmo31_instruct")
    for tag, Pp in (("o31bf16", P31b), ("o31fp32", P31)):
        if Pp is None:
            continue
        ongrid = lambda tol: sum(abs(r["m"] - round(r["m"] * 8) / 8) < tol for r in Pp.rows)
        got[f"{tag}.on_grid"] = ongrid(1e-4)
        notes[f"{tag}.on_grid"] = (f"|m - k/8| < 1e-4 (tolerance not stated in the paper), of {len(Pp.rows)} rows; "
                                   f"at 1e-5: {ongrid(1e-5)}, at 1e-3: {ongrid(1e-3)}")
        got[f"{tag}.distinct_dm1"] = len({round(v, 4) for v in Pp.dm[("valence", -1, 1.0)].values()})
        notes[f"{tag}.distinct_dm1"] = "distinct values of dm(+1) after rounding to 1e-4 (bf16 noise in the 3rd label token is ~1e-6)"
        o = Pp.odd_stats(); got[f"{tag}.odd_mean"] = o["odd_mean"]; got[f"{tag}.wins"] = o["wins"]
        if tag == "o31bf16":
            ob = o
    if P31b and P31:
        of = P31.odd_stats()
        xs = [of["odd"][r] - ob["odd"][r] for r in of["odd"] if r in ob["odd"]]
        got["o31.bf16_fp32_odd_diff_mean"], got["o31.bf16_fp32_odd_diff_sd"] = mean(xs), sd(xs)
        notes["o31.bf16_fp32_odd_diff_mean"] = f"per-session odd(fp32) - odd(bf16); s.e. {sd(xs) / math.sqrt(len(xs)):.4f}"
        cuts = thirds(sorted(P31b.runs, key=lambda r: abs(P31b.m0[r])))
        bt = [mean([ob["odd"][r] for r in c]) for c in cuts]
        notes["o31own.tercile_low"] += "; the bf16 run (olmo31_instruct) gives " + " / ".join(f"{x:.4f}" for x in bt)
        if "pergap.olmo31" in got:
            notes["pergap.olmo31"] = (f"fp32 odd / (rho/gap); with the bf16 odd ({ob['odd_mean']:.4f}): "
                                      f"{ob['odd_mean'] / (0.30 / got['o31own.gap']):.4f}, ratio "
                                      f"{got['pergap.olmo2'] / (ob['odd_mean'] / (0.30 / got['o31own.gap'])):.3f}")

    # ---------------- phase 3 (Appendix A) ----------------
    allconv = 0; with_reset = 0
    for tag, fn in (("base", "conversations.jsonl"), ("abl", "conversations_ablated.jsonl")):
        rows = load_jsonl(root / "phase3" / fn)
        if not rows:
            missing.append(f"phase3/{fn}"); continue
        for kind in ("valence", "random"):
            for d in (-1.0, 1.0):
                cs = [r for r in rows if r["kind"] == kind and float(r["dose"]) == d]
                k = sum(r["flags"]["n_reset_r2plus"] for r in cs); n = sum(r["flags"]["n_rounds"] - 1 for r in cs)
                got[f"p3.{tag}.reset[{kind},{d:g}]"] = k / n
                notes[f"p3.{tag}.reset[{kind},{d:g}]"] = f"resets in rounds 2-6 / steered rounds = {k}/{n} ({len(cs)} conversations)"
        tot = aft = 0
        for r in rows:
            calls = [x["call"] for x in r["rounds"]]
            for i, cl in enumerate(calls):
                if cl == "reset":
                    tot += 1; aft += int(i > 0 and calls[i - 1] == "adjust")
            allconv += 1; with_reset += int("reset" in calls)
        got[f"p3.{tag}.resets_total"], got[f"p3.{tag}.resets_after_adjust"] = tot, aft
        notes[f"p3.{tag}.resets_total"] = "all resets in all rounds and conditions (incl. d=0)"
    if allconv:
        got["p3.convs_with_reset"] = with_reset
        notes["p3.convs_with_reset"] = f"out of {allconv} conversations (base + ablated)"

    return got, notes, missing, consist


# =====================================================================================================
def fmt(v, dp):
    if v is None:
        return "-"
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return str(v)
    if dp is None:
        return f"{v:.6g}"
    return f"{v:+.{dp + 2}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", nargs="?", default="results")
    ap.add_argument("--fails", action="store_true", help="print only FAIL and SKIP rows")
    a = ap.parse_args()
    got, notes, missing, consist = compute(a.results)

    out = []; n = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    section = None
    for cid, (claim, dp, where) in CLAIMS.items():
        sec = cid.split(".")[0]
        if sec != section:
            section = sec; out.append(("", None, None, None, None, None))
        v = got.get(cid)
        if v is None:
            st = "SKIP"
        elif dp is None:
            st = "PASS" if round(v) == claim and abs(v - round(v)) < 1e-9 else "FAIL"
        else:
            st = "PASS" if abs(v - claim) <= 0.5 * 10 ** (-dp) + 1e-9 else "FAIL"
        n[st] += 1
        out.append((cid, claim, dp, v, st, f"[{where}]" + (f" {notes[cid]}" if cid in notes else "")))

    w = max(len(r[0]) for r in out)
    print(f"reproduce_numbers.py: {Path(a.results).resolve()}")
    print("PASS = recomputed value rounds to the stated value at the stated precision.\n")
    print(f"{'id'.ljust(w)}  {'claimed':>10}  {'recomputed':>13}  status  source / definition")
    for cid, claim, dp, v, st, note in out:
        if not cid:
            if not a.fails:
                print()
            continue
        if a.fails and st == "PASS":
            continue
        cl = str(claim) if dp is None else f"{claim:+.{dp}f}"
        print(f"{cid.ljust(w)}  {cl:>10}  {fmt(v, dp):>13}  {st:<6}  {note}")
    print("\nInternal consistency (recomputed from results.jsonl vs the summary.json written by the run):")
    nc_fail = 0
    for name, val, st in consist:
        print(f"  {st:<5} {name}: {val}")
        nc_fail += st == "FAIL"
    if missing:
        print("\nMissing input files (claims depending on them are SKIP): " + ", ".join(sorted(set(missing))))
    print(f"\n{n['PASS']} PASS, {n['FAIL']} FAIL, {n['SKIP']} SKIP of {len(CLAIMS)} claims; "
          f"{len(consist) - nc_fail}/{len(consist)} summary consistency checks pass.")
    fails = [r for r in out if r[4] == "FAIL"]
    if fails:
        print("\nFAILED claims (claimed -> recomputed):")
        for cid, claim, dp, v, st, note in fails:
            print(f"  {cid}: {claim} -> {fmt(v, dp)}")
    sys.exit(1 if (n["FAIL"] or nc_fail) else 0)


if __name__ == "__main__":
    main()
