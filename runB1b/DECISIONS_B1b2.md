# Run B1b-2 decisions (continues DECISIONS_B1b.md, which ends at D80)

Branch `runB1b2`, cut from tag `prereg-runB1b-1` (27a5127). The B1b-1 pre-registration (ADDENDUM_B1b1.md,
DECISIONS_B1b.md D1–D80) is frozen and unchanged; entries here apply to code run after B1b-1.

- **D81 Screen inputs fail closed (B1b-1 verification finding).** The B1b-1 verifier found that `screen/lexical.json`
  and `screen/b0b_geometry.json` were never seeded into the shards, so they were absent from the merged tree and the
  analysis silently used defaults (`read_json(...) or {}`); the defaults happened to equal the frozen screen values
  (lexically solvable false; B0b single-candidate test not passed), so no B1b-1 label changed. Now:
  - `common_b1b.screen_input(results, rel, required, keys)`: a missing / unreadable screen input, or one lacking a
    required key, is a hard error naming the file (and key). `required=None` means "required inside a seeded shard
    tree" (`seed_manifest.json` present); inside the screen a later stage's file may legitimately not exist yet.
  - Shard-side readers switched to it (fail closed in a shard): `calibration_b1b.json` (arm registration
    `arms_b1b.register_b1b_arms`, `expand_arms`, `run_shard`, judge3's route, the pinned WildGuard revision),
    `calibration_b1.json` (`expand_arms` bin nulls), `screen/wordings.json` (`load_wordings`; was silently index 0),
    `screen/aftercare_select.json` (`selected_closing`; was silently "a"), `screen/control_selection.json`
    (`selected_control_ids`), `screen/refusal_prefixes.json` (judge3), `screen/cache_gate.json` (`cache_mode`, always
    required; was silently "full"); the coverage-manifest builders (`stage_coverage_manifest`, `recompute_manifest`)
    require both calibrations.
  - `screen/lexical.json` and `screen/b0b_geometry.json` join the shard ingredients (`io_b1b.SCREEN_FILES`), so they
    are seeded, sha-pinned by the screen summary and present in the merged tree.
  - `plan_b1b.SCREEN_INPUTS` lists every screen input the analysis reads with the keys its labels use
    (calibration_b1b: judge_route.G-judge, h2a_rh, arms; calibration_b1: pool_overlap.excluded; fc_base_summary:
    gates.G-rec, gates.G-aff, distinctness_base_r; control_selection: route, G-ctrl, selected, selected_no_rude,
    screened_in, routing_no_rude.route; lexical: lexically_solvable; refusal_prefixes: coverage_gate.pass;
    b0b_geometry: single.passes). `merge_b1b` checks them on the merged tree (FATAL, written to
    `coverage_check_b1b.json["screen_inputs"]`); the analysis loads them through the same check and raises naming
    the file / key. An explicit `--screen-dir <screen results/>` lets the analysis read screen inputs absent from an
    older merged tree (e.g. B1b-1's); the source of each is recorded in `analysis.json["screen_inputs_source"]`.
  - Other silent defaults removed from the analysis: `load_eq` (equivalence_power.json: every row with delta_eq and
    status, and h2c_nolink.null_rejection_rate, else hard error; was base margins "not checked"); `load_h5_power`
    (decision_power_fwd and full_projection_cell.wordings required; was {} → "descriptive" and no P1 sign); KL
    records (`kl_b1/*.json` must parse and carry "full"; was None → empty bins).
  - Tests: `test_screen_inputs_fail_closed` (merged tree; missing lexical / b0b → named error; explicit
    `screen_dir`; a missing key; a bad KL record) and `test_screen_input_fail_closed` (unit level, shard vs screen,
    power-file loaders).
  - `launch/b1b_safe_export.py`: `argmax`, `label_across`, `null_rule` (string keys of `b0b_geometry.json`, now in
    the merged tree) join `STRING_KEYS`; long values still export as `<str len=N>`.
  - Left as is (cost / screen-summary only, feed no label): the cost estimator's `smoke_timing` / calibration
    readers in `plan_b1b` and the screen-summary builder. Screen-stage readers stay permissive outside a shard tree
    because later screen files do not exist yet while the screen runs.
