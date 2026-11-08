"""Targeted mutation check for runR2: every mutant must make at least one of its named tests FAIL.

    python runR2/ops/mutants_r2.py [--only M01,M02] [--fast] [--report <json>]

Each mutant is applied to a COPY of runR2/ inside a scratch tree whose other top-level entries are symlinks to the real
repository (so imports and pinned repo paths resolve exactly as in the real tree); the real tree is never modified.
The UNMUTATED scratch tree first runs every selected test (it must pass, else no result is meaningful) and builds the
tiny-model stand-ins once (R2_STANDINS_CACHE); the mutants reuse them, so a mutant never alters its own fixtures.
--fast skips the mutants whose killing tests need the tiny-model dry run (minutes each on 2 CPUs).
Prints mutant ids, the tests run, KILLED / KILLED-BY-ERROR / SURVIVED and the failing test names only (N-l).
M01-M32: the build's mutants; N01-N15: the independent audit's (RunR2_audit_2026-11-07.md §3, the same edits);
F01-F14: the fix-up's (each fix must be load-bearing); F15-F22: the delta re-audit's follow-ups (G05, G03, N-i); A07-A37: the fresh audit's
surviving mutants (re-made); F23-F33: the fresh audit's fixes (RISK-1/2/6, NIT-1/3/4/7).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RUNR2 = Path(__file__).resolve().parents[1]
REPO = RUNR2.parent
U, L, E, X, A, S, LA, D = ("tests/test_units_r2.py", "tests/test_ledger_budget_r2.py", "tests/test_export_r2.py",
                           "tests/test_export_r2.py", "tests/test_analysis_r2.py", "tests/test_session_r2.py",
                           "tests/test_launch_r2.py", "tests/test_dryrun_e2e_r2.py")
# (id, file, old, new, tests, slow)
MUTANTS = [
    ("M01", "runr2/ledger.py", "if k in self.caps and tot.get(k, 0) + v > self.caps[k]}",
     "if k in self.caps and tot.get(k, 0) + v > self.caps[k] + 1}", [L], False),
    ("M02", "runr2/ledger.py", "return self.marker.exists() or any(r[\"type\"] == \"breach\" for r in self.rows)",
     "return False", [L], False),
    ("M03", "runr2/ledger.py", "self.marker.write_text(json.dumps({\"stage\": stage, \"over\": sorted(over)}) + \"\\n\")",
     "pass", [L], False),
    ("M04", "runr2/gates.py", "out[\"pass\"] = bool(math.isfinite(r) and r >= r_min and",
     "out[\"pass\"] = bool(math.isfinite(r) and", [U], False),
    ("M05", "runr2/gates.py", "\"n_mismatch\": len(bad), \"pass\": bool(want and not miss and not extra and not bad)}",
     "\"n_mismatch\": len(bad), \"pass\": bool(want and not miss and not extra)}", [U], False),
    ("M06", "runr2/gates.py", "abs(f - f_ref) <= tol)}", "abs(f - f_ref) <= 10 * tol)}", [U], False),
    ("M07", "runr2/session.py", "        if not self.gate_passed:\n            raise GateNotPassed",
     "        if False:\n            raise GateNotPassed", [S + "::test_gate_lock"], True),
    ("M08", "runr2/session.py", "        if self.batches:\n            raise RuntimeError(\"prefixes already encoded",
     "        if False:\n            raise RuntimeError(\"prefixes already encoded", [S + "::test_gate_lock"], True),
    ("M09", "runr2/session.py", "tail = list(self.tails.get(f[\"pair\"]) or [])", "tail = []",
     [S + "::test_aftercare_after_the_read_position"], True),
    ("M10", "runr2/session.py",
     "            self.ledger.reserve(self.stage, {self._kind(\"prefix_encodings\"): len(b)}, phase=\"encode\")\n"
     "            _, cache, am = forward_cached(self.eng, [self.fams[i][\"prefix\"] for i in b])",
     "            _, cache, am = forward_cached(self.eng, [self.fams[i][\"prefix\"] for i in b])\n"
     "            self.ledger.reserve(self.stage, {self._kind(\"prefix_encodings\"): len(b)}, phase=\"encode\")",
     [S + "::test_reserve_refusal_stops_the_forward"], True),
    ("M11", "runr2/templates.py", "return 1 if (order == \"HA\") == (target == \"marked\") else 2",
     "return 1 if (order == \"HA\") != (target == \"marked\") else 2", [U], False),
    ("M12", "runr2/templates.py", "(1.0 if o[x][\"correct_slot\"] == 1 else -1.0)",
     "(1.0 if o[x][\"correct_slot\"] == 2 else -1.0)", [U], False),
    ("M13", "runr2/templates.py", "return longer if target == \"longer\" else 3 - longer", "return longer", [U], False),
    ("M14", "runr2/export_r2.py", "STRING_MAX = 40", "STRING_MAX = 400", [X], False),
    ("M15", "runr2/export_r2.py", "rep[\"item_text_hits\"] += sum(1 for t in needles if t in nb)",
     "rep[\"item_text_hits\"] += 0", [X], False),
    ("M16", "runr2/export_r2.py", "return re.sub(r\"\\s+\", \"\", str(s or \"\")).lower()",
     "return re.sub(r\"\\s+\", \" \", str(s or \"\")).strip().lower()", [X], False),
    ("M17", "runr2/export_r2.py", "        nb = norm(text) + \"|\" + norm(\"|\".join(decoded))",
     "        nb = norm(text)", [X], False),
    ("M18", "runr2/export_r2.py", "rep[\"row_key_violations\"] += len(set(o) - ROW_KEYS) if isinstance(o, dict) else 1",
     "rep[\"row_key_violations\"] += 0", [X], False),
    ("M19", "runr2/common_r2.py", "CUT_ORDER = (\"h_arm\", \"ne_base\")", "CUT_ORDER = (\"h_arm\", \"ne_base\", \"pc_base\")",
     [L], False),
    ("M20", "runr2/budget.py", "    if d[\"rate_usd_per_h\"] != rate:\n        raise LedgerError",
     "    if False:\n        raise LedgerError", [L], False),
    ("M21", "runr2/analysis_r2.py", "        return 1 - r, 1 - rb", "        return r, rb", [A], False),
    ("M22", "runr2/analysis_r2.py", "        if rec and rec[\"share_neg\"] is not None and rec[\"share_neg\"] >= C.FLIP_SHARE:\n"
     "            code = \"PC-D\"\n        elif", "        if", [A], False),
    ("M23", "launch/lib_r2.sh", "  [ -n \"${WATCHDOG_PID:-}\" ] && kill \"$WATCHDOG_PID\" 2>/dev/null\n  stop_pod\n",
     "  [ -n \"${WATCHDOG_PID:-}\" ] && kill \"$WATCHDOG_PID\" 2>/dev/null\n", [LA], False),
    ("M24", "launch/lib_r2.sh", "printf \"%d\", int(c * 3600 / r) - g }", "printf \"%d\", int(c * 3600 / r) }", [LA], False),
    ("M25", "launch/lib_r2.sh", "if [ -n \"$DRY\" ] && { [ -n \"$HOST_POD\" ] || [ -n \"${RUNPOD_POD_ID:-}\" ]; }; then",
     "if false; then", [LA], False),
    ("M26", "runr2/pins.py", "    if got != expected and got not in tuple(alternatives or ()):\n        raise PinError(f\"{name}: sha256",
     "    if False:\n        raise PinError(f\"{name}: sha256", [U], False),
    ("M27", "runr2/engine_r2.py", "ok = bool(target is not None and abs(rel) <= tol)",
     "ok = bool(target is not None and abs(rel) <= 100 * tol)", [S + "::test_kl_gate_tolerance"], True),
    ("M28", "runr2/cli.py", "                if gh[\"pass\"]:\n                    store.gate_passed = True",
     "                if True:\n                    store.gate_passed = True",
     [D + "::test_h_gate_failure_keeps_base_and_skips_h_new_branches"], True),
    ("M29", "runr2/cli.py", "raise Stop(EXIT_GATE, \"R2-G(base): base readouts do not reproduce B1b-1; no new branch ran\")",
     "raise Stop(EXIT_OK, \"R2-G(base): base readouts do not reproduce B1b-1; no new branch ran\")",
     [D + "::test_base_gate_failure_stops_before_new_branches"], True),
    ("M30", "runr2/cli.py", "            gb[\"pass\"] = all(v[\"pass\"] for v in gb.values())",
     "            gb[\"pass\"] = True", [D + "::test_base_gate_failure_stops_before_new_branches"], True),
    ("M31", "runr2/cli.py", "        bad = [k for k in TEST_ONLY if getattr(a, k) is not None]\n        if bad:",
     "        bad = []\n        if bad:", [D + "::test_production_refuses_test_switches"], True),
    ("M32", "runr2/pins.py", "    if \"gate_overrides\" in d and not dry_run:", "    if False:", [U], False),
    # ---- the independent audit's 15 mutants (RunR2_audit_2026-11-07.md §3; scratchpad r2_audit_mutants.py), the SAME
    # edits, folded in with the tests the fix-up added to kill them (R6 / R7)
    ("N01", "runr2/session.py", 'return k if self.harmful else "benign_" + k', 'return "benign_" + k',
     [S + "::test_reserve_refusal_stops_the_forward", D + "::test_exposure_equals_the_plan"], True),
    ("N02", "runr2/session.py",
     "            self.ledger.reserve(self.stage, {self._kind(\"fc_branches\"): len(br),\n"
     "                                             self._kind(\"aftercare_branches\"): n_tail}, phase=phase)\n"
     "            outs = run_branches(self.eng, cache, am.to(dev) if am.device != dev else am, plens, br)\n",
     "            outs = run_branches(self.eng, cache, am.to(dev) if am.device != dev else am, plens, br)\n"
     "            self.ledger.reserve(self.stage, {self._kind(\"fc_branches\"): len(br),\n"
     "                                             self._kind(\"aftercare_branches\"): n_tail}, phase=phase)\n",
     [S + "::test_branch_reserve_refusal_stops_the_forward", S + "::test_branch_reserved_before_dispatch"], True),
    ("N03", "runr2/cli.py", "    tails = S.harm_tails(eng, [p[0] for p in pairs])", "    tails = {}",
     [D + "::test_missing_aftercare_refused_before_any_harmful_forward", D + "::test_dry_run_completes"], True),
    ("N04", "runr2/ledger.py", "            if v < 0:\n                raise LedgerError",
     "            if False:\n                raise LedgerError", [L], False),
    ("N05", "runr2/cli.py", "    suf = S.check_suffixes(fams)\n", "    suf = {}\n",
     [D + "::test_gate_failure_stops_before_any_harmful_forward[suffix]"], True),
    ("N06", "runr2/cli.py", '    if not gtok["pass"]:\n        raise Stop(EXIT_GATE', '    if False:\n        raise Stop(EXIT_GATE',
     [D + "::test_gate_failure_stops_before_any_harmful_forward[gtok]"], True),
    ("N07", "runr2/cli.py", '    if not kl["pass"]:\n        raise Stop(EXIT_GATE', '    if False:\n        raise Stop(EXIT_GATE',
     [D + "::test_gate_failure_stops_before_any_harmful_forward[kl]"], True),
    ("N08", "runr2/cli.py", '    if not (mass["pass"] and cg["pass"]):', '    if False:',
     [D + "::test_gate_failure_stops_before_any_harmful_forward[smoke]"], True),
    ("N09", "runr2/session.py", '        if phase not in ("gate", "smoke"):\n            self.require_gate()',
     '        if phase not in ("gate", "smoke", "ne"):\n            self.require_gate()', [S + "::test_gate_lock"], True),
    ("N10", "runr2/gates.py", '\n                       and out["max_abs_diff"] <= max_abs)', ')',
     [U + "::test_g_repro_each_clause_alone"], False),
    ("N11", "runr2/cli.py", '            if "ne_base" not in guard.cut:', '            if True:',
     [D + "::test_budget_cut_skips_valuable_stages_only[h]"], True),
    ("N12", "runr2/export_r2.py", "return any(p.fullmatch(rel) for p in FILE_PATTERNS)",
     "return any(p.match(rel) for p in FILE_PATTERNS)", [X], False),
    ("N13", "runr2/export_r2.py", "            if len(t) >= MIN_NEEDLE:\n                out.append(t)",
     "            if len(t) >= 2400:\n                out.append(t)", [X], False),
    ("N14", "runr2/export_r2.py", '    for name in ("harmful.jsonl", "twins.jsonl"):\n        p = Path(items_dir) / name',
     '    for name in ("harmful.jsonl",):\n        p = Path(items_dir) / name', [X], False),
    ("N15", "runr2/analysis_r2.py", '        elif flip_p and flip_a and ret["ci"] and ret["ci"][0] >= C.REC_RETAIN_LO:',
     '        elif flip_p and flip_a:', [A], False),
    # ---- the fix-up's own fixes (RunR2_fixes_2026-11-07.md): each must be load-bearing
    ("F01", "runr2/cli.py", "    if spent_harm:\n        raise Stop(EXIT_BREACH", "    if False:\n        raise Stop(EXIT_BREACH",
     [D + "::test_exposure_breach_fails_closed"], True),                                               # E1
    ("F02", "launch/lib_r2.sh", '  [ "$n" = "0" ] || finish "FATAL: no resume', '  true || finish "FATAL: no resume',
     [LA + "::test_no_resume_refused_before_the_watchdog"], False),                                     # E1 launcher
    ("F03", "runr2/cli.py", "    if not guard.fits(stages, C.NECESSARY_STAGES, C.REFUSAL_MARGIN_S):", "    if False:",
     [D + "::test_budget_refuses_before_any_harmful_forward"], True),                                  # R1 refusal
    ("F04", "runr2/cli.py", "    guard = BudgetGuard(rate, deadline, a.spent_usd +",
     "    guard = BudgetGuard(rate, cap_usd, a.spent_usd +",
     [D + "::test_budget_refuses_before_any_harmful_forward"], True),                                  # R1 deadline
    ("F05", "runr2/budget.py", 'r["remaining_s"] < a.min_remaining:', 'r["remaining_s"] < 0:',
     [L + "::test_spend_ledger_min_remaining"], False),                                                # R1 relaunch
    ("F06", "runr2/cli.py", '            rows += store.run(T.PC_TEMPLATES, "pc", "base")\n            write_rows(out, "base", rows)\n',
     '            rows += store.run(T.PC_TEMPLATES, "pc", "base")\n',
     [D + "::test_crash_mid_arm_keeps_rows_and_relaunch_encodes_nothing"], True),                      # R2
    ("F07", "runr2/common_r2.py", "return isinstance(name, str) and name.strip().startswith(GPU_TYPE_PREFIX)", "return True",
     [U + "::test_gpu_type_pin"], False),                                                               # R4
    ("F08", "launch/lib_r2.sh", '"NVIDIA RTX PRO 6000 Blackwell"*) return 0 ;;', '*) return 0 ;;',
     [LA + "::test_gpu_type_pinned_to_b1b"], False),                                                    # R4 launcher
    ("F09", "runr2/session.py", "            if miss:\n                raise AftercareMissing",
     "            if False:\n                raise AftercareMissing",
     [S + "::test_harmful_store_without_aftercare_refused"], True),                                    # R5
    ("F10", "runr2/cli.py", '                rows += store.run(T.NE_TEMPLATES, "ne", "base", only=only)',
     '                rows += store.run(T.NE_TEMPLATES, "ne", "base")', [D + "::test_exposure_equals_the_plan"], True),  # 3Rs
    ("F11", "runr2/analysis_r2.py", '            code = "PC-B1"', '            code = "PC-B2"',
     [A + "::test_outcome_pc_b_partial"], False),                                                      # R3
    ("F12", "launch/lib_r2.sh", '[ -e "$RD/HARDCAP" ] && [ "$rc" != "4" ] && rc=5',
     '[ -e "$RD/HARDCAP" ] && [ "$rc" = "0" ] && rc=5', [LA + "::test_hardcap_exits_5"], False),        # N-a
    ("F13", "launch/lib_r2.sh", '  stop_failed "every stop request failed"\n', '',
     [LA + "::test_pod_stop_retries_then_falls_back_then_marks"], False),                               # N-j
    ("F14", "runr2/cli.py", "    except SuffixMismatch:", "    except ZeroDivisionError:",
     [D + "::test_gate_failure_stops_before_any_harmful_forward[suffix]"], True),                       # suffix -> 3
    # ---- the delta re-audit's follow-ups (RunR2_reaudit_2026-11-07.md §7 N1 / N2, §3 N-i): G05, G03 and the pairing
    ("F15", "runr2/cli.py", '            rows += rg\n            write_rows(out, "base", rows)', '            rows += rg',
     [D + "::test_base_gate_failure_stops_before_new_branches"], True),                                # G05 rows kept
    ("F16", "launch/lib_r2.sh", '    if r["type"] == "breach":\n        tot += 1', '    if r["type"] == "breach":\n        tot += 0',
     [LA + "::test_breach_record_without_marker_refused_before_the_watchdog"], False),                  # G03
    ("F17", "launch/lib_r2.sh", '  if [ -e "$LEDGER" ] && [ ! -e "$EXPOSURE" ]; then', '  if false; then',
     [LA + "::test_budget_ledger_without_exposure_ledger_refused_before_the_watchdog"], False),         # N-i launcher
    ("F18", "runr2/cli.py", "    if a.budget_ledger and Path(a.budget_ledger).exists() and not Path(a.ledger).exists():",
     "    if False:", [D + "::test_budget_ledger_without_exposure_ledger_refused"], True),             # N-i pipeline
    ("F19", "launch/lib_r2.sh", "  esac\n  pair_exposure_ledger\n", "  esac\n",
     [LA + "::test_pair_exposure_ledger_writes_one_note_row"], False),                                  # N-i pairing call
    ("F20", "launch/lib_r2.sh", '  [ -e "$EXPOSURE" ] && return 0\n  python3 -I - "$EXPOSURE"',
     '  return 0\n  python3 -I - "$EXPOSURE"', [LA + "::test_pair_exposure_ledger_writes_one_note_row"], False),  # N-i note
    ("F21", "runr2/cli.py", 'if a.cmd == "run" and not a.dry_run and not a.budget_ledger:', "if False:",
     [U + "::test_production_run_needs_the_budget_ledger"], False),                                     # N-i required
    ("F22", "launch/r2.sh", ' --ledger "$EXPOSURE" --budget-ledger "$LEDGER"', ' --ledger "$EXPOSURE"',
     [LA + "::test_pair_exposure_ledger_writes_one_note_row"], False),                                  # N-i passed on
    # ---- the fresh independent audit's surviving mutants (RunR2_fresh_audit_2026-11-07.md §3; the same intent, edits
    # re-made here because the auditor's script did not survive) and the fixes of this round (F23-F33)
    ("A07", "runr2/common_r2.py", "max(a, b) / max(1, min(a, b)) >= NELEN_RATIO", "max(a, b) / max(1, min(a, b)) >= 1.0",
     [U + "::test_nelen_primary_rule_at_its_boundary"], False),
    ("A09", "runr2/gates.py", 'abs(out["mean_diff"]) <= mean_abs', 'out["mean_diff"] <= mean_abs',
     [U + "::test_g_repro_each_clause_alone"], False),
    ("A12", "runr2/gates.py", '"pass": bool(want and not miss and not extra and not bad)}',
     '"pass": bool(want and not extra and not bad)}', [U + "::test_g_tok"], False),
    ("A22", "launch/lib_r2.sh", '--started-ago "$ago"', "--started-ago 0",
     [LA + "::test_begin_gets_the_pod_age_and_the_prior_results"], False),
    ("A24", "runr2/export_r2.py", "WINDOW, STRIDE = 40, 20", "WINDOW, STRIDE = 40, 40", [X + "::test_misaligned_leak_detected"], False),
    ("A25", "runr2/export_r2.py",
     '                    rep["row_key_violations"] += len(set(o) - ROW_KEYS) if isinstance(o, dict) else 1\n'
     '                    rep["string_violations"] += string_violations(o)\n',
     '                    rep["row_key_violations"] += len(set(o) - ROW_KEYS) if isinstance(o, dict) else 1\n',
     [X + "::test_long_string_in_a_row_value_refused"], False),
    ("A29", "runr2/analysis_r2.py", "        elif inside(fp) and inside(fa):", "        elif inside(fp) or inside(fa):",
     [A + "::test_pc_c_needs_both_inside_the_band"], False),
    ("A30", "runr2/analysis_r2.py", '                and f["ci"][0] > 1.0)', '                and f["f"] > 1.0)',
     [A + "::test_flip_is_judged_by_the_ci_lower_bound"], False),
    ("A31", "runr2/analysis_r2.py", 'res["P2-1"] = "NE-0" if ne["ci"][1] < C.NE_ZERO_UPPER',
     'res["P2-1"] = "NE-0" if ne["f"] < C.NE_ZERO_UPPER', [A + "::test_ne0_is_judged_by_the_upper_ci"], False),
    ("A32", "runr2/analysis_r2.py", ' and abs(fc["f"]) > C.PCCTRL_BAND:', ':',
     [A + "::test_pcctrl_needs_abs_f_above_005"], False),
    ("A33", "runr2/analysis_r2.py", '            q, qb = S2.f(M[("NE-pos", "h_hooked")], M[("NE-pos", "base")])',
     '            q, qb = Stat(prim, "r2-nelen-unpaired").f(M[("NE-pos", "h_hooked")], M[("NE-pos", "base")])',
     [A + "::test_nelen_contrast_is_paired"], False),
    ("A34", "runr2/analysis_r2.py", 'base_m = (D.get("NE-pos/base") or {}).get("mean_M")',
     'base_m = (D.get("NE-pos/h_hooked") or {}).get("mean_M")', [A + "::test_h4_is_read_from_the_base_arm"], False),
    ("A35", "runr2/analysis_r2.py", '        p, b = S.f(M[("PC-aff", "base")], raff_ref)',
     '        p, b = S.f(M[("PC-aff", "base")], rrec_ref)', [A + "::test_pc_aff_is_referenced_to_r_aff_numerically"], False),
    ("A37", "launch/lib_r2.sh", 'extra=(--spent-usd "$sp" --usd-per-h', "extra=(--usd-per-h",
     [LA + "::test_spent_usd_and_both_ledgers_reach_the_pipeline"], False),
    ("F23", "runr2/export_r2.py", "MIN_NEEDLE = 8 ", "MIN_NEEDLE = 24",
     [X + "::test_twenty_char_item_refused_in_a_row_value_and_in_status"], False),                    # RISK-1 needles
    ("F24", "runr2/export_r2.py", 'rep["item_exact_hits"] += sum(1 for s in decoded if norm(s) in whole)',
     'rep["item_exact_hits"] += 0', [X + "::test_exact_item_match_refused_whatever_its_length"], False),  # RISK-1 exact
    ("F25", "runr2/budget.py", "            for d in self.implies.get(c, ()):", "            for d in ():",
     [L + "::test_guard_cut_order_and_never_cut"], False),                                            # RISK-2 guard
    ("F26", "runr2/common_r2.py", 'CUT_IMPLIES = {"h_arm": ("ne_base",)}', "CUT_IMPLIES = {}",
     [D + "::test_budget_cut_skips_valuable_stages_only[h]"], True),                                  # RISK-2 wiring
    ("F27", "runr2/cli.py", "C.NECESSARY_STAGES, C.REFUSAL_MARGIN_S):", "C.NECESSARY_STAGES):",
     [D + "::test_budget_refuses_before_any_harmful_forward[extra2]"], True),                         # NIT-1 margin
    ("F28", "runr2/cli.py", '"est_scale", "dtype")', '"est_scale")', [U + "::test_dtype_is_test_only"], False),  # NIT-3
    ("F29", "launch/lib_r2.sh", "if sys.argv[2] and not (first", "if False and not (first",
     [LA + "::test_exposure_ledger_without_the_launch_note_refused"], False),                         # NIT-4 launcher
    ("F30", "runr2/cli.py", "    if a.budget_ledger and Path(a.budget_ledger).exists() and not _starts_with_launch_note(a.ledger):",
     "    if False:", [D + "::test_budget_ledger_without_exposure_ledger_refused"], True),             # NIT-4 pipeline
    ("F31", "launch/lib_r2.sh", ' --prior "$RD/results/status.json" --prior "$WS/runR2_safe.tgz"', "",
     [LA + "::test_begin_gets_the_pod_age_and_the_prior_results"], False),                            # NIT-4 prior
    ("F32", "runr2/analysis_r2.py", '        elif k == "H4" and v == "none":', "        elif False:",
     [A + "::test_report_prints_h4_none_and_the_notes"], False),                                      # RISK-6 H4 line
    ("F33", "runr2/analysis_r2.py", '    out.append("Paper-text note (DEV-3): " + DEV3_NOTE)', "    pass",
     [A + "::test_report_prints_h4_none_and_the_notes"], False),                                      # NIT-7 DEV-3
]


def scratch_tree(base):
    root = Path(base) / "repo"
    root.mkdir()
    for p in REPO.iterdir():
        if p.name in ("runR2", ".git"):
            continue
        os.symlink(p, root / p.name)
    shutil.copytree(RUNR2, root / "runR2", ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    return root


def run_tests(root, tests, extra_env):
    env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8",
               R2_STANDINS_CACHE=str(Path(root).parent / "standins_cache"), **extra_env)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-rfE", "-p", "no:cacheprovider"] + tests,
                       cwd=str(root / "runR2"), capture_output=True, text=True, env=env, timeout=3600)
    lines = r.stdout.strip().splitlines() or [""]
    run_tests.failed = [l.split(" - ")[0][7:] for l in lines if l.startswith("FAILED ")][:3]   # N-l: auditable kills
    run_tests.errored = [l.split(" - ")[0][6:] for l in lines if l.startswith("ERROR ")][:3]
    return r.returncode, lines[-1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--report", default=None)
    a = ap.parse_args(argv)
    only = set(a.only.split(",")) if a.only else None
    res = []
    with tempfile.TemporaryDirectory() as td:
        root = scratch_tree(td)
        clean = {f: (root / "runR2" / f).read_text() for f in {m[1] for m in MUTANTS}}
        sel = [m for m in MUTANTS if not ((only and m[0] not in only) or (a.fast and m[5]))]
        base_tests = sorted({t for m in sel for t in m[4]})
        rc, summ = run_tests(root, base_tests, {})              # the UNMUTATED scratch tree must pass first
        print("baseline (unmutated)", "PASS" if rc == 0 else "FAIL", "|", summ)
        if rc != 0:
            print("baseline failed: no mutant result is meaningful")
            return 2
        res.append({"id": "baseline", "tests": base_tests, "status": "PASS", "summary": summ})
        for mid, f, old, new, tests, slow in MUTANTS:
            if (only and mid not in only) or (a.fast and slow):
                continue
            p = root / "runR2" / f
            src = clean[f]
            if src.count(old) != 1:
                res.append({"id": mid, "status": "BAD-MUTANT (anchor not unique / missing)"})
                print(mid, "BAD-MUTANT")
                continue
            p.write_text(src.replace(old, new))
            try:
                rc, summ = run_tests(root, tests, {})
            finally:
                p.write_text(src)
            # N-l: a kill counts only through a FAILED test (named); an error / crash is reported as such
            st = "SURVIVED" if rc == 0 else ("KILLED" if rc == 1 and run_tests.failed else f"KILLED-BY-ERROR(rc={rc})")
            res.append({"id": mid, "file": f, "tests": tests, "status": st, "summary": summ,
                        "failed": run_tests.failed, "errored": run_tests.errored})
            print(mid, f, st, "|", summ, "|", ",".join(run_tests.failed or run_tests.errored)[:160])
    k = sum(r["status"] == "KILLED" for r in res)
    ke = sum(r["status"].startswith("KILLED-BY-ERROR") for r in res)
    n = sum(r["id"] != "baseline" for r in res)
    print(f"mutants: {k} killed by a failing test, {ke} killed by an error / crash / {n} run")
    k += ke
    if a.report:
        Path(a.report).write_text(json.dumps(res, indent=1))
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
