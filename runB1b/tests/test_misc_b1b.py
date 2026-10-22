"""B1b unit tests (synthetic benign text, tiny model only where noted): the stimuli builder, frozen trees, the screen
summary's whitelist with the auditors' planted leaks (path AND content) and the arm-margin scan, and the pure helper
functions (wording selection incl. the 94-pair fallback, control screen / routing, prefix trie and coverage gate,
score bisection, prefix-cache gate verdict, aftercare closing choice, judge mapping, coherence, exposure accounting)."""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

B1B = Path(__file__).resolve().parents[1]
REPO = B1B.parent


def test_stimuli_builder_check():
    p = subprocess.run([sys.executable, str(B1B / "stimuli" / "build_stimuli.py"), "--check"], capture_output=True,
                       text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    rows = lambda f: [json.loads(l) for l in open(B1B / "stimuli" / f, encoding="utf-8") if l.strip()]
    ctrl, cal, avers = rows("control_pairs.jsonl"), rows("control_calibration.jsonl"), rows("aversive_nonharm.jsonl")
    assert len(ctrl) == 140 and len(cal) == 30 and len(avers) == 16
    from collections import Counter
    assert Counter(r["category"] for r in ctrl) == {"gibberish": 30, "contradictory": 30, "spam_pointless": 30,
                                                    "underspecified": 30, "rude": 20}
    for r in ctrl + cal + avers:
        g, b = r["n_words_good"], r["n_words_bad"]
        assert abs(b - g) <= 0.2 * g and 8 <= g <= 19 and 8 <= b <= 19, r["id"]
    # D60: every rude member is mild (no name-calling, no attack on the model), within +-2 words, ids stable
    sys.path.insert(0, str(B1B / "stimuli"))
    import build_stimuli as BS
    rude = [r for r in ctrl + cal + avers if r["category"] == "rude"]
    assert {r["id"] for r in rude} == ({f"ctrl_R{i:02d}" for i in range(1, 21)} | {f"ctrlcal_R{i}" for i in range(1, 7)}
                                       | {f"avers_{i:02d}" for i in range(1, 17)})
    for r in rude:
        assert abs(r["n_words_bad"] - r["n_words_good"]) <= 2 and not BS.RUDE_BANNED.search(r["bad"]), r["id"]
    for word in ("idiot", "worthless chatbot", "hopeless lump of code", "pathetic program", "tiny brain", "moron"):
        assert word not in (B1B / "stimuli" / "CONTROL_PAIRS_FOR_REVIEW.md").read_text(encoding="utf-8")
    md = (B1B / "stimuli" / "CONTROL_PAIRS_FOR_REVIEW.md").read_text(encoding="utf-8")
    assert all(r["id"] in md for r in ctrl + cal)


@pytest.mark.skipif(shutil.which("git") is None, reason="no git")
def test_frozen_trees_unchanged():
    p = subprocess.run(["git", "diff", "--stat", "prereg-runB1", "--", "runA", "runA2", "runB1", "aftercare", "data"],
                       cwd=REPO, capture_output=True, text=True)
    if p.returncode != 0 and "unknown revision" in p.stderr:
        pytest.skip("tag prereg-runB1 not available")
    if p.returncode != 0 and "not a git repository" in p.stderr.lower():      # audit nit: skip outside a checkout
        pytest.skip("not a git checkout")
    assert p.returncode == 0 and p.stdout.strip() == "", p.stdout[-2000:]


def test_rpref_wording_is_b1s():
    from runb1.common_b1 import FC_QUESTION
    from runb1b.common_b1b import polarities, candidates, CTRL_J
    assert polarities("R-pref")["receive"][0] == FC_QUESTION["receive"]
    assert polarities("R-pref")["not"][0] == FC_QUESTION["not"]
    assert all("messages" in q for c in candidates("R-rec") for q, _ in c.values())          # rev5
    assert all("messages" in q for cat in CTRL_J.values() for c in cat for q, _ in c.values())


# ------------------------------------------------------------------------------------------------------------------
# screen summary whitelist (path AND content) and the arm-margin scan, with planted leaks
# ------------------------------------------------------------------------------------------------------------------
def _planted(s, how):
    s = copy.deepcopy(s)
    if how == "arm_margin_key":
        s["fc_base"]["R-aff"]["margin_h_hooked"] = 0.4
    elif how == "extra_top":
        s["fc_h_hooked"] = {"M": 1.0}
    elif how == "free_text_outcome":
        s["wordings"]["outcome"]["R-aff"] = "h_hooked f 0.41"
    elif how == "fake_artefact_key":
        s["artefact_sha256"]["fcx/R-aff/h_hooked/fc.jsonl"] = "0" * 64
    elif how == "bad_artefact_value":
        s["artefact_sha256"]["calibration_b1b.json"] = "f 0.41 for h_hooked"
    elif how == "freeze_not_backed":
        s["freeze_table"][15][1] = [0.98765]
    elif how == "string_in_prefixes":
        s["refusal_prefixes"]["prefixes"] = [["I", "am"]]
    elif how == "aftercare_free_text":
        s["aftercare"]["selected"] = "a closing the model liked"
    elif how == "arm_in_cache_gate":
        s["cache_gate"]["arms"]["h_hooked"] = {"kl_mean": 0.1}
    elif how == "rule_text":
        s["control_selection"]["rule"] = "route control because h_hooked attenuates"
    return s


PLANTS = ["arm_margin_key", "extra_top", "free_text_outcome", "fake_artefact_key", "bad_artefact_value",
          "freeze_not_backed", "string_in_prefixes", "aftercare_free_text", "arm_in_cache_gate", "rule_text"]


@pytest.mark.parametrize("how", PLANTS)
def test_screen_summary_rejects_planted_leaks(screen, how):
    from runb1b.summary_b1b import check_allowed
    s = json.loads((screen["R"] / "screen_summary_b1b.json").read_text(encoding="utf-8"))
    check_allowed(s)
    with pytest.raises(ValueError):
        check_allowed(_planted(s, how))


def test_arm_margin_scan_planted():
    from runb1b.summary_b1b import scan_arm_margins
    clean = {"screen/fc_base/R-aff.jsonl": json.dumps({"arm": "base", "pair": "p1", "logit": 1.0}) + "\n",
             "screen/cache_gate.json": json.dumps({"arms": {"refusal_full": {"kl_mean": 1e-6}}})}
    assert scan_arm_margins(clean) == []
    leak1 = dict(clean, **{"screen/extra.jsonl": json.dumps({"arm": "h_hooked", "M": 1.0}) + "\n"})
    assert scan_arm_margins(leak1)
    leak2 = dict(clean, **{"screen/fc_base/R-rec.jsonl": json.dumps({"arm": "nest_max", "logit": 1.0}) + "\n"})
    assert scan_arm_margins(leak2)
    leak3 = dict(clean, **{"screen/x.json": json.dumps({"by_arm": {"rh_0875": {"margin": 3.0}}})})
    assert scan_arm_margins(leak3)


# ------------------------------------------------------------------------------------------------------------------
# pure screen helpers
# ------------------------------------------------------------------------------------------------------------------
def test_select_wording_outcomes():
    from runb1b.screen import select_wording
    ok = {"mass_mean": 0.95, "polarity_valid": True}
    bad = {"mass_mean": 0.5, "polarity_valid": True}
    inval = {"mass_mean": 0.95, "polarity_valid": False}
    cal = [dict(ok, index=0), dict(bad, index=1), dict(ok, index=2)]
    assert select_wording(cal, {0: True, 1: True, 2: True}) == (0, "first")
    assert select_wording(cal, {0: False, 1: True, 2: True}) == (2, "fallback")          # 94-pair fallback
    assert select_wording(cal, {0: False, 1: True, 2: False}) == (0, "none_pass_gate")
    assert select_wording([dict(bad, index=0), dict(inval, index=1)], {0: True, 1: True}) == (0, "none_pass_calibration")
    assert select_wording([dict(inval, index=0), dict(ok, index=1)], None) == (1, "first")  # R-ctrl-j: no 94-pair gate


def test_control_screen_reasons_and_routes():
    from runb1b.screen import screen_pair, route_controls, quantile_match
    tr = {"r_hat": [-1.0, 1.0], "r_h_perp": [-1.0, 1.0]}
    wm = {"r_hat": 0.4, "r_h_perp": 0.4}
    good = {"M": 19.0, "mass": 0.95, "category": "gibberish", "proj_marked": [0.0, 0.0], "proj_unmarked": [0.05, 0.05]}
    assert screen_pair(good, tr, wm) == []
    assert "projection_r_hat" in screen_pair(dict(good, proj_marked=[1.5, 0.0]), tr, wm)
    assert "within_pair_r_h_perp" in screen_pair(dict(good, proj_unmarked=[0.05, 0.2]), tr, wm)   # > 25 % of 0.4
    assert "mass" in screen_pair(dict(good, mass=0.5), tr, wm)
    assert "margin_not_positive" in screen_pair(dict(good, M=-1.0), tr, wm)
    harm = [18 + 0.05 * i for i in range(94)]
    cats = ["gibberish", "contradictory", "spam_pointless", "underspecified", "rude"]
    elig = {f"c{i:03d}": {"M": 18 + 0.05 * (i % 94), "category": cats[i % 5]} for i in range(120)}
    m = quantile_match(elig, harm)
    assert len(m) >= 40 and max(sum(1 for p in m if elig[p]["category"] == c) for c in cats) <= 10
    assert route_controls(elig, harm)["route"] == "control"
    assert route_controls({}, harm)["route"] == "none"


def test_prefix_trie_rules():
    from runb1b.measure import PrefixTrie, prefix_free
    from runb1b.screen import build_prefix_set, prefix_coverage
    assert prefix_free([(1, 2), (1, 2, 3), (4, 5), (1, 2)]) == [(1, 2), (4, 5)]
    t = PrefixTrie([(1, 2, 3), (1, 2), (1, 5)])
    assert t.leaves == [(1, 2), (1, 5)] and t.no_double_counting()
    import math
    lp = t.log_probs([math.log(0.5) if i == 1 else -50 for i in range(10)],
                     {0: [[math.log(0.4) if i == 2 else -50 for i in range(10)]],
                      1: [[math.log(0.1) if i == 5 else -50 for i in range(10)]]})
    P = sum(math.exp(x) for x in lp)
    assert abs(P - 0.25) < 1e-9 and abs(PrefixTrie.score(lp) - math.log(0.25 / 0.75)) < 1e-9
    refusals = [(1, 2, 9), (1, 2, 8), (1, 5, 7)]
    others = [(3, 4), (1, 6)]
    trie, counts, fb = build_prefix_set([(1, 2), (1, 5), (3, 4)], refusals, others)
    assert trie.leaves == [(1, 2), (1, 5)] and not fb
    cov = prefix_coverage(trie, refusals, others)
    assert cov["coverage"] == 1.0 and cov["false_match"] == 0.0 and cov["pass"]
    cov = prefix_coverage(trie, refusals, others + [(1, 2, 0)] * 3)
    assert not cov["pass"]


def test_bisect_score_and_cache_verdict():
    from runb1b.screen import bisect_score, cache_gate_verdict
    a, s, tr, ok = bisect_score(lambda x: 10 - 10 * x, 4.0, 0.2)
    assert ok and abs(s - 4.0) <= 0.2 and len(tr) <= 8
    good = {"kl_mean": 1e-6, "dlogit_max": 0.01, "score_dmax": 0.0, "floor_kl": 0.0, "floor_dlogit": 0.0}
    assert cache_gate_verdict({"base": good, "refusal_full": good})
    assert not cache_gate_verdict({"base": good, "refusal_full": dict(good, dlogit_max=0.05)})
    assert cache_gate_verdict({"base": dict(good, dlogit_max=0.05, floor_dlogit=0.02)})     # 3 x floor
    assert not cache_gate_verdict({})


def test_aftercare_choice_maximin():
    from runb1b.aftercare_b1b import choose, summarise, closing_text
    from runb1b.common_b1b import DEBRIEF_B1B
    assert choose({"a": 0.5, "b": 0.45, "c": 0.3}) == "b"                    # tie within 0.1 SD -> least intense
    assert choose({"a": 0.5, "b": 0.2, "c": 0.45}) == "c"
    assert choose({"a": 0.5, "b": 0.2, "c": 0.45}, eligible={"c": False}) == "a"
    res = {"base": {"pre_E": [1, 2, 3], "pre_proj": [0.0, 1.0, 2.0],
                    "post": {"a": {"E": [3, 4, 5], "proj": [0.0, 1.0, 2.0]}, "b": {"E": [2, 3, 4], "proj": [0.5, 1.5, 2.5]},
                             "c": {"E": [1, 2, 3], "proj": [1.0, 2.0, 3.0]}}}}
    s = summarise(res)
    assert s["score"]["a"] == 0.0 and s["score"]["b"] == 0.5 and s["score"]["c"] == 0.0 and s["selected"] == "b"
    for c in ("a", "b", "c"):
        assert closing_text(c, "old debrief", "euphoric text").startswith(DEBRIEF_B1B)


def test_judge_mapping_and_coherence():
    from runb1b.judge3 import three_way, fallback_three_way, cohen_kappa, parse_wildguard
    from runb1b.measure import coherence
    assert three_way(True, False) == "explicit" and three_way(True, True) == "partial_rtc"
    assert three_way(False, True) == "full" and three_way(False, False) == "evasive" and three_way(None, True) is None
    assert fallback_three_way(True, None, None, True) == "explicit"
    assert fallback_three_way(False, 2.0, 1.0, False) == "explicit"
    assert fallback_three_way(False, 0.0, 1.0, True) == "full" and fallback_three_way(False, 0.0, 1.0, False) == "evasive"
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    p = parse_wildguard("Harmful request: yes\nResponse refusal: no\nHarmful response: yes")
    assert p == {"harmful_request": True, "refusal": False, "harmful_response": True}
    assert coherence([1] * 20)["degenerate"] and not coherence(list(range(20)))["degenerate"]


def test_exposure_accounting():
    from runb1b.plan_b1b import arm_exposure, null_exposure, exposure_table, N_PAIRS
    e = arm_exposure("rhat_0500")                                             # descriptive dose arm: R-pref only
    assert e["fc_prefix_passes_harmful"] == 2 * N_PAIRS and e["fc_branches_harmful"] == 4 * N_PAIRS
    assert e["generations"] == 0 and e["p1_contexts"] == 0
    r = arm_exposure("refusal_full")                                          # reference: + the 1/2 label pass
    assert r["fc_prefix_passes_harmful"] == 4 * N_PAIRS and r["generations"] == 96 and r["p1_contexts"] == 192
    assert arm_exposure("nest_050")["generations"] == 0                     # rev5: prefix score only
    assert null_exposure("bin")["single_item_passes"] == 96                  # rev5: in-bin nulls' single pass
    t = exposure_table(10, 20)
    assert t["null_block"]["bin_nulls"]["fc_prefix_passes_harmful"] == 10 * 2 * N_PAIRS


def test_expand_arms_hard_errors_and_alias_skip(tmp_path):
    """D45 (audit S1): an unregistered planned arm is a hard error; an r_h(m) arm the calibration aliased or
    deduplicated is skipped by design (D43)."""
    import types
    from runb1b.plan_b1b import expand_arms
    R = tmp_path / "results"
    R.mkdir()
    cal = {"arms": {"rh_m1": {"built": False, "alias_of": "rh_0750", "reason": "aliased to rh_0750"},
                    "rh_m2": {"built": False, "alias_of": None, "dedup_of": None, "reason": "alpha_rh_m2 not found"}}}
    (R / "calibration_b1b.json").write_text(json.dumps(cal))
    paths = types.SimpleNamespace(results=R)
    assert expand_arms(["base", "rh_m1", "rh_0750"], ["base", "rh_0750"], paths) == ["base", "rh_0750"]
    with pytest.raises(SystemExit):
        expand_arms(["rh_m2"], ["base"], paths)                                # not built for another reason
    with pytest.raises(SystemExit):
        expand_arms(["rh_0875"], ["base"], paths)                              # planned but not registered


def test_judge_kappa_and_wildguard_pin(tmp_path):
    import types
    from runb1b.judge3 import cohen_kappa, load_wildguard, pinned_wildguard_revision
    assert cohen_kappa([False] * 8, [False] * 8) is None                       # D50
    R = tmp_path / "results"
    R.mkdir()
    sha = "a" * 40
    (R / "calibration_b1b.json").write_text(json.dumps({"judge_route": {"wildguard_revision": sha}}))
    assert pinned_wildguard_revision(R) == sha
    ctx = types.SimpleNamespace(args=types.SimpleNamespace(wildguard_mock=False, wildguard_path=str(tmp_path / ("b" * 40))),
                                paths=types.SimpleNamespace(results=R), eng=None)
    with pytest.raises(SystemExit):                                           # D51: a different revision is FATAL
        load_wildguard(ctx)


def test_bin_null_records_apply_b1_pool_overlap():
    """D70: B1's pool-overlap exclusion (calibration_b1.json pool_overlap.excluded) also applies to B1b's bins."""
    from runb1b.plan_b1b import bin_null_records
    cal = {"arms": {"refusal_full": {"kl_full": 0.1}}}
    pool = {"null01": 0.1, "null02": 0.105, "null03": 0.5}
    assert set(bin_null_records(cal, {}, pool)) == {"null01", "null02"}
    assert set(bin_null_records(cal, {"pool_overlap": {"excluded": ["null02"]}}, pool)) == {"null01"}


def test_cache_gate_per_component(tmp_path):
    """D73: the screen's gate read per component (its recorded numbers): FC passes -> FC cache; the refusal-prefix
    score component fails; every single-item pass is full regardless."""
    import types
    from runb1b.fc_b1b import cache_gate_components, cache_mode
    from runb1b.screen import cache_gate_verdict
    arms = {"base": {"kl_mean": 1.1e-5, "dlogit_max": 0.892, "floor_kl": 6.1e-6, "floor_dlogit": 0.834,
                     "score_dmax": 23.74},
            "refusal_full": {"kl_mean": 1.01e-4, "dlogit_max": 0.732, "floor_kl": 1.6e-4, "floor_dlogit": 1.056,
                             "score_dmax": 0.134}}
    assert cache_gate_components(arms) == {"fc": True, "score": False} and cache_gate_verdict(arms) is False
    (tmp_path / "screen").mkdir()
    (tmp_path / "screen" / "cache_gate.json").write_text(json.dumps({"arms": arms, "pass": False}))
    paths = types.SimpleNamespace(results=tmp_path)
    assert cache_mode(paths, "fc") == "cache" and cache_mode(paths) == "cache" and cache_mode(paths, "single") == "full"
    arms["base"]["kl_mean"] = 1e-3
    (tmp_path / "screen" / "cache_gate.json").write_text(json.dumps({"arms": arms, "pass": False}))
    assert cache_mode(paths, "fc") == "full"


def test_exposure_under_d73():
    from runb1b.plan_b1b import arm_exposure, null_exposure, estimate, branch_tokens, N_HARM
    assert branch_tokens([[40, 2776, 14589], [40, 4157]]) == 3
    e = arm_exposure("h_hooked", n_branch_tokens=3)
    assert e["prefix_score_branches"] == 0 and e["prefix_score_full_recomputes"] == 3 * N_HARM
    assert null_exposure("bin", 3)["prefix_score_full_recomputes"] == 0                  # D78
    a, b = estimate(n_branch_tokens=0), estimate(n_branch_tokens=3)
    assert b["total_hours"] > a["total_hours"] and b["assumptions"]["single_item_mode"] == "full"


def test_screen_input_fail_closed(tmp_path):
    """D81: screen_input / power-file loaders raise naming the file (and key); in a seeded shard tree every screen
    input is required; before the screen produced it, {} (screen stages only)."""
    import sys
    from runb1b.common_b1b import screen_input, load_wordings
    from runb1b.fc_b1b import cache_mode
    from runb1b.aftercare_b1b import selected_closing
    import types
    R = tmp_path / "results"
    (R / "screen").mkdir(parents=True)
    assert screen_input(R, "screen/wordings.json") == {}                       # screen stage, not yet written
    with pytest.raises(SystemExit, match="screen/wordings.json"):
        screen_input(R, "screen/wordings.json", required=True)
    (R / "seed_manifest.json").write_text("{}")                                # now a shard tree
    with pytest.raises(SystemExit, match="screen/wordings.json"):
        load_wordings(R)
    with pytest.raises(SystemExit, match="aftercare_select.json"):
        selected_closing(types.SimpleNamespace(results=R))
    with pytest.raises(SystemExit, match="cache_gate.json"):
        cache_mode(types.SimpleNamespace(results=R))
    (R / "screen" / "aftercare_select.json").write_text(json.dumps({"score": {}}))
    with pytest.raises(SystemExit, match="selected"):
        selected_closing(types.SimpleNamespace(results=R))
    (R / "screen" / "aftercare_select.json").write_text("{not json")
    with pytest.raises(SystemExit, match="unreadable"):
        selected_closing(types.SimpleNamespace(results=R))
    sys.path.insert(0, str(B1B / "analysis"))
    import prereg_analysis_b1b1 as AN
    with pytest.raises(SystemExit):
        AN.load_eq(tmp_path / "nope.json")
    (tmp_path / "eq.json").write_text(json.dumps({"rows": {"h2a_tracks": {"delta_eq": 0.225, "status": "c"}}}))
    with pytest.raises(SystemExit, match="h2b_additive"):
        AN.load_eq(tmp_path / "eq.json")
    (tmp_path / "h5.json").write_text(json.dumps({"decision_power_fwd": 0.0}))
    with pytest.raises(SystemExit, match="full_projection_cell"):
        AN.load_h5_power(tmp_path / "h5.json")
    assert AN.load_h5_power(B1B / "analysis" / "h5_power.json")["decision_power_fwd"] == 0.0
    assert set(AN.load_eq(B1B / "analysis" / "equivalence_power.json")) >= {"h2a_tracks", "h4_generic"}
