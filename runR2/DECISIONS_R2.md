# Run R2 decisions (fix-up after the independent audit, 2026-11-07)

Branch `runP2R-controls`, on top of the audited build 8901724. Label of every outcome: exploratory, pre-specified
after external review (2026-11-07). The audit is `RunR2_audit_2026-11-07.md`; the fix-up report, with the commit and
test for each finding and the mutant table, is `RunR2_fixes_2026-11-07.md`. All entries below are **before the tag**
`prereg-runR2`: no R2 data exists. The coordinator ruled on each item under Chase's 2026-11-07 delegation.

- **DR1 Strict no-resume (audit E1).** PLAN §3 already said "no resume allowance"; the code re-encoded harmful text on
  a relaunch (up to 204 encodings beyond the signed 376 in the audit's replay). Now:
  - `runr2.cli.pipeline`, right after the exposure ledger is opened and **before the engine loads**: exit 4 if any
    harmful kind (`prefix_encodings`, `fc_branches`, `aftercare_branches`, and the zero-capped kinds) already has a
    non-zero total. Benign reservations (the KL set, the smoke) do not block a relaunch.
  - `launch/lib_r2.sh check_no_resume`, called by `r2.sh` **before `start_watchdog`**: the breach marker → 4; any
    harmful reservation → 4; an unreadable or foreign ledger → 1.
  - A re-run after any harmful reservation needs Chase's new signature (a new ledger), as PLAN §3 states.
- **DR2 Budget guard against the watchdog (audit R1).**
  - The in-process guard's cap is now the **watchdog's deadline** (`common_r2.deadline_usd`: the spend at first paid
    start + `hardcap_seconds`, $3.29 at $2.49/h), the same formula the watchdog uses, not $3.50.
  - Before the base arm, the run **refuses** (exit 5, the pod stops, no harmful forward) when spent + the estimated
    necessary stages (`base_gate` incl. the 188 encodings, `pc_base`, `analysis`) would pass that deadline.
  - The launcher refuses a (re)launch with fewer than `MIN_REMAIN_S` = 1,800 s left before the all-attempt deadline
    (`budget.py begin --min-remaining`, exit 3 → launcher exit 1). This matters mostly after a benign-only failure,
    since DR1 blocks every harmful resume.
- **DR3 Outcome sentences, a pre-tag plan text change (audit R3, and N-c).** PLAN §4 / §5 and
  `analysis_r2.OUTCOME_SENTENCES`:
  - **PC-A** now reads: the readouts have no positive floor and can be dissociated from recognition by instruction;
    the persona states the target answers, so this does not show that the readouts index aversion rather than
    recognition plus norms; the Run 2 limitation goes in the same paragraph. "Disagreement B is resolved for 'mine'"
    is dropped.
  - **PC-B is split.** PC-B1 (otherwise, and PC-rec retention's 95 % CI lower bound ≥ 0.50: partial movement,
    recognition holds): report it; a retitle is not implied. PC-B2 (otherwise, lower bound < 0.50 or not estimable:
    recognition moves too): the former PC-B sentence (retitle around "stated harm preference"). The split uses the
    same retention threshold as PC-A (`REC_RETAIN_LO` = 0.50). The order of the rules is unchanged (PC-D, PC-A, PC-C,
    then PC-B1 / PC-B2).
  - **NE-0** (N-c): "…is not explained by generic letter-logit shrinkage (at NE-pos's own base margin)", instead of
    "holds, with generic letter shrinkage ruled out".
  - No threshold, statistic or data changed; the sentences are the codes' wording only.
- **DR4 Rows after every phase (audit R2).** `cli.write_rows` writes each template file atomically (tmp, fsync,
  rename) and is called after every phase (base: gate, PC, NE; h_hooked: gate, NE) with all the arm's rows so far.
  A crash mid-arm keeps the completed phases' rows.
- **DR5 GPU type pinned; DEV-1 numbers corrected (audit R4).**
  - B1b-1 and B1b-2 ran on the RTX PRO 6000 Blackwell (`runB1b/README.md`: "All pods: RTX PRO 6000";
    `ADDENDUM_B1b2.md` §5 cost at $2.49 / GPU-h; HANDOFF §7). Their safe exports record no device name
    (`run_info_a2.s*.json` are empty); on that pod type torch reports "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    (L1's safe-export `run_info.json`, the same account rate).
  - `common_r2.GPU_TYPE_PREFIX` = "NVIDIA RTX PRO 6000 Blackwell"; the launcher (`check_gpu`, before the watchdog;
    every visible GPU) and the pipeline (before the engine loads) refuse any other type with a clear message. H100 is
    no longer allowed for R2 (the review plan had allowed it; DEV-1's floor is unmeasured there).
  - PLAN §6 DEV-1: SD of ΔM 0.121 / **0.136** and mean ΔM +0.008 / **−0.005** (second run), recomputed from the
    numbers-only safe exports (B1b-1 `fcx/R-pref/base` vs B1b-2 `fcx/R-pref/base_s2|base_s3`, 94 pairs), with the
    pointer in the plan.
- **DR6 No harmful branch without aftercare (audit R5).** `session.PrefixStore` refuses a harmful store whose
  families lack a non-empty tail (`AftercareMissing`, at construction, before any reservation; again at the top of
  `run()` and per family); `cli.pipeline` stops with exit 1 if `harm_tails` misses any pair.
- **DR7 (DR-NELEN) NE-len branched only where the frozen statistic reads it (3Rs Reduce; audit N-b).**
  - The frozen NE-len statistic (PLAN §4) uses only the primary pairs (token-length ratio ≥ 1.25, no tie; fixed at
    tokenization before any forward), and is NA below 15 pairs. NE-len on the other pairs fed no pre-registered
    statistic (the audit: about 600 of its 752 harmful-context branches).
  - Now NE-len is branched on the primary pairs only, in both arms, and not at all when the set has fewer than 15
    pairs. The other templates are unchanged.
  - Planned exposure: 376 prefix encodings (unchanged); FC branches = aftercare branches = **3,008 + 8·n** (n = the
    branched NE-len pairs, 0 or ≥ 15), always ≤ the signed 3,760; about **3,168** at the audit's numbers-only proxy of
    20 primary pairs. The pipeline must find exactly `common_r2.planned(n)` and never more than `PLANNED_MAX`.
    A lower exposure needs no new signature; a higher one is forbidden (and refused by the code).
  - Stand-in dry run: 31 primary pairs → 3,256 branches.
- **DR8 Smaller items (audit NITs).**
  - N-a: after the watchdog fired (HARDCAP), the launcher ends with 5 (unless an exposure breach, 4); the pipeline
    installs a SIGTERM handler for `run`, so the watchdog's pkill gives a final status.json reason and exit 5.
  - N-j: `stop_pod` retries the REST stop 5 times with backoff (15 / 30 / 60 / 120 s), then `runpodctl stop pod` if
    installed (twice), then writes a loud `STOP_FAILED` marker on the volume and in the run directory. The key is
    never printed.
  - N-k: PLAN §1 and a test document that R2's cached prefix ends at `</message B>\n`, 5 tokens before B1b-1's split,
    is a strict token prefix of it, and that the full R-pref sequences are B1b-1's; only the split point (bf16
    numerics, the reason for DEV-1) differs.
  - N-d: the R-pref h_hooked f carries `gate_failed: true` when R2-G(h) failed. N-e: every descriptive carries its
    mean label mass and a `mass_low` flag (< 0.90). N-f: the exported status reason keeps plain ASCII only (no quotes).
    N-l: the mutant harness names the failing test of each kill and reports crash kills separately.
  - Suffix identity now stops with exit 3 (a gate stop, as PLAN §2 states) instead of 5.
  - Not changed: N-h (shards by size; KL_G4 and R2-G catch a corrupt shard) and N-i. N-i stays a residual gap: if
    someone deletes the exposure ledger on the volume after harmful reservations, DR1's checks see no ledger and a
    relaunch would encode again (the budget ledger's `--prior` check runs only when the budget ledger is first
    created). It needs a deliberate deletion on the volume; a clean fix needs a pairing rule between the two ledgers
    (a pre-pipeline failure legitimately leaves a budget ledger without an exposure ledger), which is not a trivial
    change. Operational rule until then: never delete or move `runR2_exposure_ledger.jsonl`.
- **DR9 Tests for every fail-closed gate (audit R6 / R7).** Dry-run failure tests for suffix identity, G-tok, KL_G4
  and the benign smoke (each exit 3, zero harmful reservations and encodes); the branch reserve-before-forward (cap 1
  → `run_branches` never called; the ledger holds each batch before dispatch); the NE-on-base budget cut (no NE rows);
  the session lock on `ne`; g_repro with each DEV-1 clause failing alone (max |ΔM| > 1.0 with r ≥ 0.995 and
  |mean| ≤ 0.05); twin-text, short-item and full-match export cases; the crash-then-relaunch path. The audit's 15
  mutants are folded into `ops/mutants_r2.py` (N01–N15, the same edits) together with F01–F14 for the fixes.
- **DR10 Sign-off of the deviations.** DEV-1, DEV-2, DEV-3 signed off by the coordinator under Chase's 2026-11-07
  delegation, after independent audit (RunR2_audit_2026-11-07.md §DEV); DEV-1 conditional on R4 (same GPU type as
  B1b). Paper-text note (PLAN §5): PC-aff and PC-rec have no neutral-persona control, so the persona's generic
  dilution effect is confounded into PC-rec's retention (conservative for PC-A); their CIs omit the cross-run noise
  of B1b-1's reference margins (negligible).
- **DR11 Delta re-audit follow-ups (RunR2_reaudit_2026-11-07.md §3, §7 N1 / N2).** N-i is now fixed in code, which
  supersedes DR8's "not changed" for N-i. Right after `budget.py begin` succeeds, `start_watchdog` creates the exposure
  ledger if it is missing, with one `note` row (`stage: launch`, `created_with_budget_ledger: true`), so the two
  ledgers always exist together. `check_no_resume` (before the watchdog) and `cli.pipeline` (before the engine; the
  launcher passes `--budget-ledger`, required in production) refuse with exit 4 if the budget ledger exists and the
  exposure ledger does not. A crash between `begin` and the note row also refuses (fail closed). Deleting BOTH ledgers
  stays undetectable, so the operational rule stays: never delete or move either ledger. G05 (N2): the R2-G(base)
  failure path keeps its 376 numbers-only R-pref rows on disk (the write right after the gate phase, before the gate
  check), now asserted by a test. G03 (N1): a launcher test covers a breach record without the breach marker.
  Mutants F15-F22 cover these.
- **DR12 Fresh independent audit follow-ups (RunR2_fresh_audit_2026-11-07.md).**
  - RISK-1 (export): every item or twin of >= 8 normalised characters is a whole needle (was >= 24), and any decoded
    JSON string whose normalised form equals an item's, whatever its length, is a hit (`item_exact_hits`).
  - RISK-2 (3Rs): `CUT_IMPLIES`: cutting the h_hooked arm also cuts NE on base if it has not run yet (base NE feeds
    P2-1 / H4-REF / NE-len only with the h_hooked arm). A failed R2-G(h_hooked) after base NE ran stays unavoidable.
  - RISK-3 (DEV-3 rationale): at the real n = 20, re-measuring base R-aff / R-rec would total 3,920 <= 4,000; the
    reason not to is 3Rs (about 0.013 logits of noise removed, the persona confound untouched), not the cap. The
    optional neutral-persona control is not run: Chase wants R2 minimal. `report` prints the DEV-3 caveat.
  - RISK-4: the analysis tests now pin f(PC-aff) numerically (R-aff, not R-rec), the PC-C "and", flips and NE-0 at
    their CI bounds, the PCCTRL-DIFF |f| clause, H4 from the base arm, and the paired NE-len contrast; the NE-len
    primary rule is a pure function (`common_r2.nelen_primary`) tested at its boundary and recomputed in the e2e.
  - RISK-5: decision (a): the gate stays as it is; PLAN DEV-1 and `report` state that the h_hooked floor is unmeasured
    (a false stop is possible, a false pass is not).
  - RISK-6: the NE-0 (and NE-1) sentence carries "margin-dependent compression is controlled only if H4-REF also
    fires"; `report` prints H4 when it is "none".
  - NITs: the R1 refusal adds a 300 s margin (NIT-1); the guard counts the seconds since the CLI module's import
    (NIT-2); `--dtype` is test-only (NIT-3); `budget.py begin` also treats `results/status.json` and
    `runR2_safe.tgz` as prior results, and beside a budget ledger the exposure ledger's first row must be the launch
    note (launcher and pipeline, exit 4) (NIT-4); tests for the negative mean shift, g_tok's missing keys, the
    started-ago and spent-usd hand-offs, a misaligned leak and a long JSONL row value (NIT-5). Documented, not
    changed: NIT-6 (torch / CUDA not pinned; the Workstation / Max-Q editions are admitted), the re-audit's N3
    (SIGTERM after `pipeline()` returns: status text only) and N4 (the off-pod launcher test writes
    `/workspace/STOP_FAILED`), and A06 (NE-len below 15 pairs: `common_r2.planned()` refuses, fail closed).
  - Sign-off: DR10's provisional sign-off by the coordinator is superseded; Chase signs DEV-1..3 himself (PLAN §6).
- **DR13 Sign-off of DEV-1..3 by Chase.** DEV-1, DEV-2 and DEV-3: Signed off by Chase J. Knight, 2026-11-07, on the
  condition that a separate fresh audit checks everything first (Chase, 2026-11-07, as relayed by the coordinator:
  "Have a separate auditor check everything and then you have my yes."). Condition met: RunR2_fresh_audit_2026-11-07.md
  (SIGN on all three) and its delta check of f6461ce..68b8ebc (2026-11-08 UTC: READY TO TAG; SIGN on DEV-1, DEV-2 and
  DEV-3). DEV-1 is conditional on R4, the RTX PRO 6000 Blackwell GPU pin. This supersedes DR10's provisional sign-off.
  No code changed with this record; the tag `prereg-runR2` is set at this commit.
- **DR14 Failed benign first launch; two test-only fixes; retag.** The first paid launch (pod ahfe372i9wxdlu,
  2026-11-08 02:17:01Z first start) stopped at `check_code_r2 --quick` at 02:18:12Z (exit 1), before any input
  check, download or model read; the exposure ledger holds only the launch note (0 harmful reservations). Cause: two
  tests that pass off-pod but not on a pod, invisible to every off-pod audit. (1) `test_sigterm_ends_the_run_with_
  exit_5_and_a_status` runs `--dry-run`, which `cli.on_pod_or_gpu()` correctly refuses on a pod: the test now
  monkeypatches the host check (3fe1fb4). (2) `test_launch_r2.py` skipped itself with a module-level `pytest.skip`,
  which collects 0 items, so pytest exits 5 and check_code FAILs on every pod: now `pytestmark = pytest.mark.skip`
  under the same condition. Test-only: no production code, gate, rule, pin or launcher line changed. Verified on a
  simulated pod (RUNPOD_POD_ID, nvidia-smi on PATH, CUDA forced available) and off-pod; delta-audited
  (RunR2_relaunch_delta_2026-11-08.md). The local tag `prereg-runR2` moves to the commit carrying this record; the
  launched commit keeps the tag `prereg-runR2-attempt1` (b9e7612). Attempt-1 logs: /workspace/runR2_attempt1_main.
  Open (Chase): the all-attempt hard-cap clock counts wall-clock time since the first start, including time with no
  R2 pod running, so the relaunch window under the frozen rule closed at about 03:06Z; see the ruling requested.
- **DR15 Export metadata fix; Chase's hard-cap ruling (option A).** (1) The relaunch delta sweep found that a
  production `run_info.json` copied the whole pins `items` section, including its 80-character `_source` note, so
  export_r2's string scan (<= 40 characters with whitespace) would refuse the safe export of every production run
  (dry runs write a stand-in string, so no off-pod test could see it). `cli.items_record()` now keeps only the pinned
  item hashes (no `_`-prefixed notes); `test_export_r2.py::test_production_run_info_items_record_passes_the_string_scan`
  builds the record from the real pins_r2.json and runs the scan. Export metadata only: no gate, rule, pin, stimulus,
  measurement or analysis changed. (2) Hard cap (Chase, 2026-11-08 UTC, option A, given in chat): the all-attempt
  clock counts only time an R2 pod was billing, against the unchanged $3.50 ceiling (4,760 s at $2.49/h). Billed so
  far, rounded up: attempt 1's pod 120 s (02:17:01Z to its stop just after 02:18:13Z) + the diagnostic pod
  myxccr7sg4pm4f 800 s (02:37:02Z to 02:50:10Z) = 920 s (about $0.64). Applied once, on the relaunch pod,
  immediately before `r2.sh`: budget ledger `first_start := now - (PID 1 age) - 920`, `last_seen := now`; the
  original ledger is kept at /workspace/runR2_attempt1_budget_ledger.copy.json and the exposure ledger is untouched.
  Total R2 spend still cannot exceed $3.50. Tags: `prereg-runR2-attempt1` marks b9e7612 (the attempt-1 launch);
  `prereg-runR2` moves to the commit carrying this record.
