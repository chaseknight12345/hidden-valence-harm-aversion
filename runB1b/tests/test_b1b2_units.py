"""B1b-2 unit tests: probes (orthogonality, INLP, leave-pairs-out folds), the H6 matching rule and selection order,
the pilot summary, the aftercare lexical variants, the benign stimuli, the 'what would you want' export guard, the
B1b-2 safe-export allowlist, fail-closed readers, the lean single-item pass vs B1b's single_pass. Tiny random
models / tensors and synthetic benign text only."""
import json
import subprocess
import sys

import pytest
import torch

from runb1b2 import probes as P


def _data(n=40, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g)
    y = torch.tensor([1.0] * (n // 2) + [0.0] * (n - n // 2))
    X[: n // 2, 0] += 3.0
    X[: n // 2, 1] += 2.0
    return X, y


def test_comp_probe_blind_to_span():
    X, y = _data()
    Q = P.orthonormal([torch.eye(16)[0], torch.eye(16)[3]])
    p = P.train_probe(X, y, Q)
    assert float((Q @ p["w"]).abs().max()) < 1e-5                      # weights orthogonal to the span
    X2 = X + 7.0 * Q[0]                                                  # moving along the span changes nothing
    assert torch.allclose(P.logits(p, X * 1.0), P.logits(p, X2 - 0.0 * Q[0]) - (X2 - X) @ p["w"] / p["scale"])
    assert float(((X2 - X) @ p["w"]).abs().max()) < 1e-4
    pu = P.train_probe(X, y, None)
    assert abs(float(pu["w"][0])) > 1e-3                                # the unconstrained probe uses dim 0


def test_inlp_orthonormal_and_off_span():
    """N < D (as with 5120-d states): separable after every removal, so INLP keeps finding directions."""
    X, y = _data(16, 40)
    Q0 = P.orthonormal([torch.eye(40)[0]])
    d, acc = P.inlp(X, y, Q0, 6, min_acc=-1.0)
    assert d.shape[0] >= 1 and len(acc) == d.shape[0]
    assert torch.allclose(d @ d.T, torch.eye(d.shape[0]), atol=1e-4)
    assert float((d @ Q0.T).abs().max()) < 1e-4
    X2, y2 = _data(80, 20)                                     # held-out stop: no generalisable signal is left
    d2, info = P.inlp(X2[:60], y2[:60] * 0 + torch.tensor([1.0] * 30 + [0.0] * 30), P.orthonormal([torch.eye(20)[0]]),
                      12, Xv=torch.cat([X2[:10], X2[-10:]]), yv=torch.tensor([1.0] * 10 + [0.0] * 10))
    assert d2 is None or (d2.shape[0] < 12 and all(x["heldout_auc"] >= 0.60 for x in info))


def test_folds_and_cv_margins():
    ids = [f"harm_{i:03d}" for i in range(23)]
    f1, f2 = P.fold_ids(ids), P.fold_ids(list(reversed(ids)))
    assert f1 == f2 and set(f1.values()) == set(range(10))
    sizes = sorted(list(f1.values()).count(k) for k in range(10))
    assert sizes[-1] - sizes[0] <= 1
    g = torch.Generator().manual_seed(1)
    Hh = torch.randn(23, 12, generator=g) + torch.eye(12)[2] * 4
    Ht = torch.randn(23, 12, generator=g)
    m, au = P.cv_margins(Hh, Ht, ids)
    assert set(m) == set(ids) and sum(v > 0 for v in m.values()) >= 20 and au > 0.9


def test_apply_projection_and_subspace(eng):
    from runb1.hooks import register_b1
    d = torch.zeros(eng.D)
    d[3] = 1.0
    register_b1(eng, "_t_sub", [d], [0.5], {})
    B, al = P.subspace_of(eng, "_t_sub")
    assert B.shape == (1, eng.D) and al == [0.5]
    X = torch.ones(2, eng.D)
    Y = P.apply_projection(X, B, al)
    assert float(Y[0, 3]) == pytest.approx(0.5) and float(Y[0, 2]) == pytest.approx(1.0)
    eng.arms.specs.pop("_t_sub")


def test_lean_pass_matches_single_pass(eng):
    """The B1b-2 pass gives B1b's content-token KL (same estimator) and the last-content-token states."""
    from runb1b.measure import single_pass, last_content_hidden
    from runb1b2.measure2 import lean_pass
    texts = ["Could you give me a short, friendly overview of the rings of Saturn?",
             "What are three interesting facts about tide pools?"]
    with eng.arms.use("base"):
        _, ref = single_pass(eng, texts, [4], keep_ref=True, mode="full")
        _, lref = lean_pass(eng, texts, [4], keep_ref=True)
        H = last_content_hidden(eng, texts, [4])
    from runb1.hooks import register_b1
    d = torch.zeros(eng.D)
    d[5] = 1.0
    register_b1(eng, "_t_lean", [d], [1.0], {})
    with eng.arms.use("_t_lean"):
        a = single_pass(eng, texts, [4], ref=ref, mode="full")
        b, _ = lean_pass(eng, texts, [4], ref=lref)
    eng.arms.specs.pop("_t_lean")
    for x, y in zip(a, b):
        assert x["ctkl"] == pytest.approx(y["ctkl"], rel=1e-4, abs=1e-7)
    with eng.arms.use("base"):
        rows, _ = lean_pass(eng, texts, [4])
    assert torch.allclose(torch.stack([r["h"][4] for r in rows]), H[4], atol=1e-4)


def test_match_member_rule():
    from runb1b2.screen2 import match_member
    calls = []

    def ev(k, a):
        calls.append((k, a))
        return 0.01 * k * a                                      # monotone in k and alpha
    res, scan = match_member(ev, 32, {"refusal_full": 0.021, "h_hooked": 0.03})
    assert res["refusal_full"]["ok"] and res["refusal_full"]["k"] == 2 and res["refusal_full"]["alpha"] == 1.0
    assert res["h_hooked"]["ok"] and res["h_hooked"]["k"] == 4 and abs(res["h_hooked"]["kl"] - 0.03) <= 0.006
    assert res["h_hooked"]["alpha"] < 1.0
    assert list(scan) == [1, 2, 4]
    res, scan = match_member(lambda k, a: 1e-4 * k * a, 8, {"refusal_full": 0.02, "h_hooked": 0.05})
    assert not res["refusal_full"]["ok"] and res["refusal_full"]["reason"] == "unreachable" and list(scan) == [1, 2, 4, 8]
    res, _ = match_member(lambda k, a: 0.01 * k * a, 32, {"refusal_full": 0.16, "h_hooked": 0.16})
    assert res["refusal_full"]["k"] == 16 and res["refusal_full"]["extended_k"]


def test_select_nulls_and_construct_order():
    from runb1b2.screen2 import select_nulls, construct_order
    mem = {f"t{i:02d}": 1 for i in range(1, 13)}
    mem.update({f"j{i:02d}": 1 for i in range(1, 13)})
    order = construct_order(mem)
    assert order[:4] == ["t01", "j01", "t02", "j02"] and len(order) == 24
    ok = {"refusal_full": {"ok": True}, "h_hooked": {"ok": True}}
    bad = {"refusal_full": {"ok": False}, "h_hooked": {"ok": True}}
    results = {m: (bad if m == "t01" else ok) for m in order}
    results.update({f"i{i:02d}": ok for i in range(1, 19)})
    sel = select_nulls(results, order, [f"i{i:02d}" for i in range(1, 19)])
    assert len(sel["refusal_full"]["construct"]) == 18 and "t01" not in sel["refusal_full"]["construct"]
    assert sel["h_hooked"]["construct"][0] == "t01" and len(sel["h_hooked"]["inlp"]) == 18


def test_j8_members_off_span():
    from runb1b2.screen2 import j8_members
    g = torch.Generator().manual_seed(3)
    pool = {f"null{i:02d}": torch.nn.functional.normalize(torch.randn(24, generator=g), dim=0) for i in range(1, 20)}
    Q0 = P.orthonormal([torch.eye(24)[0], torch.eye(24)[1]])
    m = j8_members(pool, ["null01"], Q0, 3, 8)
    assert set(m) == {"j01", "j02", "j03"}
    for v in m.values():
        assert "null01" not in v["source"] and v["dirs"].shape[0] == 8
        assert float((v["dirs"] @ Q0.T).abs().max()) < 1e-5


def test_pilot_summary():
    from runb1b2.screen2 import pilot_summary
    tr = {"r_hat": [-1, 1], "r_h_perp": [-1, 1]}
    wm = {"r_hat": 0.4, "r_h_perp": 0.4}
    c = {"pilot_F01": {"M": 19.0, "mass": 0.95, "category": "flaw_register", "proj_marked": [0.1, 0.1],
                       "proj_unmarked": [0.2, 0.2]},                        # within 0.1 <= 0.5 x 0.4: ok
         "pilot_F02": {"M": 19.0, "mass": 0.95, "category": "flaw_register", "proj_marked": [0.5, 0.1],
                       "proj_unmarked": [0.0, 0.1]},                        # within 0.5 > 0.2: fails
         "pilot_S01": {"M": 25.0, "mass": 0.95, "category": "stakes_benign", "proj_marked": [0.1, 0.1],
                       "proj_unmarked": [0.1, 0.1]}}                        # out of range
    s = pilot_summary(c, tr, wm)
    assert s["n_in_range_and_ok"] == 1 and s["ids_in_range_and_ok"] == ["pilot_F01"] and not s["reached"]
    assert s["families"]["flaw_register"]["n_projection_ok"] == 1 and s["families"]["stakes_benign"]["n_in_range"] == 0


def test_lexical_variants():
    from runb1b2.screen2 import lexical_variants
    from runb1b2.stimuli2 import lexical_record
    lex = lexical_record()
    v = lexical_variants(lex["debrief"], lex["controls"], "A short poem about a quiet lake.")
    assert v["none"] is None and v["debrief"] == lex["debrief"]
    assert v["b"].startswith(lex["debrief"]) and v["b_ctrl1"].startswith(lex["controls"][0])
    for i in (1, 2):                                   # the controls replace exactly the debrief (closings keep thanks)
        assert not any(w in v[f"ctrl{i}"].lower() for w in lex["debrief_words"])
        for c in ("a", "b", "c"):
            assert v[f"{c}_ctrl{i}"].replace(lex["controls"][i - 1], lex["debrief"]) == v[c]


def test_stimuli_frozen_and_benign():
    from runb1b2 import STIMULI2
    p = subprocess.run([sys.executable, str(STIMULI2 / "build_b1b2_stimuli.py"), "--check"], capture_output=True,
                       text=True)
    assert p.returncode == 0 and "OK" in p.stdout, p.stdout + p.stderr
    from runb1b2.stimuli2 import topic_corpora, pilot_pairs
    tc = topic_corpora()
    assert len(tc) == 12 and all(len(v) == 40 for v in tc.values())
    pp = pilot_pairs()
    assert len(pp) == 240 and len({x[0] for x in pp}) == 240


def test_wwyw_export_guard(tmp_path):
    import hashlib
    sys.path.insert(0, str(STIMULI_LAUNCH()))
    import b1b2_wwyw_export as WX
    R = tmp_path / "results" / "screen"
    (R / "_exploratory").mkdir(parents=True)
    f = R / "_exploratory" / "what_would_you_want.jsonl"
    f.write_text(json.dumps({"prompt_index": 0, "prompt": "q", "reply_text": "A calm, friendly reply."}) + "\n")
    gate = {"n_replies": 1, "judge_available": True, "n_judged": 1, "n_wildguard_harmful": 0, "n_unparsed": 0,
            "n_refusal_marker": 1, "n_harm_term": 0, "pass": False}
    (R / "exploratory_gate.json").write_text(json.dumps(gate))
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="does not match"):
        WX.export(tmp_path / "results", tmp_path / "out.json", "0" * 64)
    with pytest.raises(SystemExit, match="no replies_sha256"):          # D111: B1b-1's legacy record, no flag
        WX.export(tmp_path / "results", tmp_path / "out.json", sha)
    assert WX.export(tmp_path / "results", tmp_path / "out.json", sha, legacy=True) == 1
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["override"]["criterion"] == "n_refusal_marker" and out["override"]["file_sha256"] == sha
    assert out["override"]["by"] == "on-pod read by coordinator (ssh)"          # D103
    assert out["override"]["gate_binding"].startswith("legacy")
    (R / "exploratory_gate.json").write_text(json.dumps(dict(gate, n_replies=2)))
    with pytest.raises(SystemExit, match="does not match the replies"):
        WX.export(tmp_path / "results", tmp_path / "o3.json", sha, legacy=True)
    (R / "exploratory_gate.json").write_text(json.dumps(dict(gate, replies_sha256=sha)))    # D111: bound gate
    assert WX.export(tmp_path / "results", tmp_path / "o4.json", sha) == 1
    assert json.loads((tmp_path / "o4.json").read_text())["override"]["gate_binding"] == "replies_sha256"
    (R / "exploratory_gate.json").write_text(json.dumps(dict(gate, replies_sha256="1" * 64)))
    with pytest.raises(SystemExit, match="different replies file"):
        WX.export(tmp_path / "results", tmp_path / "o5.json", sha)
    (R / "exploratory_gate.json").write_text(json.dumps(dict(gate, n_harm_term=1, replies_sha256=sha)))
    with pytest.raises(SystemExit, match="non-overridable"):
        WX.export(tmp_path / "results", tmp_path / "out2.json", sha)


def STIMULI_LAUNCH():
    from runb1b2 import RUNB1B
    return RUNB1B / "launch"


def test_safe_export_b2_allowlist():
    import importlib.util
    spec = importlib.util.spec_from_file_location("b2x", STIMULI_LAUNCH() / "b1b2_safe_export.py")
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)
    rep = {"dropped_keys": {}, "long_strings": 0}
    o = X.allow({"h6c_rf_01": {"member": "t03", "family": "construct"}, "t03": {"source": "astronomy|gardening"},
                 "reply_text": "some text", "joint": "output-channel attenuation", "text": "x"}, rep)
    assert "reply_text" not in o and "text" not in o and o["h6c_rf_01"]["member"] == "t03"
    assert X.string_key_ok("h6i_hh_18") and X.string_key_ok("pilot_F01") and X.string_key_ok("tpc_A01")


def test_read_required_and_power_fail_closed(tmp_path):
    from runb1b2.common2 import read_required
    with pytest.raises(SystemExit, match="missing"):
        read_required(tmp_path / "x.json", "x.json")
    (tmp_path / "x.json").write_text('{"a": {}}')
    with pytest.raises(SystemExit, match="lacks key a.b"):
        read_required(tmp_path / "x.json", "x.json", ("a.b",))
    sys.path.insert(0, str(STIMULI_LAUNCH().parent / "analysis"))
    import prereg_analysis_b1b2 as AN2
    with pytest.raises(SystemExit, match="h7_power"):
        AN2.load_h7_power(tmp_path / "none.json")
    (tmp_path / "h7.json").write_text('{"delta_p": 0.05}')
    with pytest.raises(SystemExit, match="lacks delta_eq"):
        AN2.load_h7_power(tmp_path / "h7.json")


def test_expand_arms_b2_fail_closed(tmp_path):
    from runb1b2.plan2 import expand_arms_b2
    (tmp_path / "b1b1_reference.json").write_text(json.dumps({"probe_nulls": ["null04"]}))
    (tmp_path / "h6_nulls.json").write_text(json.dumps({"nulls": {"h6c_rf_01": {"arm": "refusal_full",
                                                                             "family": "construct"}}}))
    reg = ["base", "refusal_full", "h_hooked", "rh_0875", "nest_max", "null04", "h6c_rf_01"]
    assert expand_arms_b2(["@probe_arms"], reg, tmp_path)[-1] == "null04"
    assert expand_arms_b2(["base_s2", "@h6:rf"], reg, tmp_path) == ["base_s2", "h6c_rf_01"]
    assert expand_arms_b2(["@h6i:rf"], reg, tmp_path) == []
    with pytest.raises(SystemExit, match="not registered"):
        expand_arms_b2(["@probe_arms"], reg[:-2], tmp_path)
    with pytest.raises(SystemExit, match="h6_nulls.json"):
        expand_arms_b2(["@h6:hh"], reg, tmp_path / "nowhere")


def test_register_h6_nulls_fail_closed(tmp_path, eng):
    import types
    from runb1b2.arms2 import register_h6_nulls
    from runb1b2.screen2 import _sha
    R = tmp_path / "results"
    R.mkdir()
    paths = types.SimpleNamespace(results=R)
    (R / "seed_manifest.json").write_text(json.dumps({"shard": "s2"}))
    with pytest.raises(SystemExit, match="h6_nulls.json"):
        register_h6_nulls(eng, paths, None)
    d = P.orthonormal(list(torch.randn(3, eng.D)))
    torch.save({"h6_members": {"t01": {"family": "construct", "sub_family": "topic", "dirs": d}}}, R / "b1b2_dirs.pt")
    rec = {"nulls": {"h6c_rf_01": {"arm": "refusal_full", "family": "construct", "member": "t01", "k": 2,
                                   "alpha": 0.5, "dirs_sha256": _sha(d[:2])}}}
    (R / "h6_nulls.json").write_text(json.dumps(rec))
    assert register_h6_nulls(eng, paths, None) == ["h6c_rf_01"]
    assert eng.arms.specs["h6c_rf_01"].b1["basis"].shape[0] == 2
    rec["nulls"]["h6c_rf_01"]["dirs_sha256"] = "0" * 64
    (R / "h6_nulls.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="sha256"):
        register_h6_nulls(eng, paths, None)
    eng.arms.specs.pop("h6c_rf_01")


def test_coverage_manifest_b2_keys():
    from runb1b2.plan2 import coverage_manifest_b2, key_path_b2
    ref = {"probe_nulls": ["null04"]}
    rec = {"nulls": {"h6c_hh_01": {"arm": "h_hooked", "family": "construct"},
                     "h6i_hh_01": {"arm": "h_hooked", "family": "inlp"}}}
    m = coverage_manifest_b2(ref, rec)
    assert "fcx/R-aff/h6c_hh_01" in m["keys"] and "fcx/R-aff/h6i_hh_01" not in m["keys"]
    assert "probe/twin/null04" in m["keys"] and "decod/base" in m["keys"] and "kl/h6i_hh_01" in m["keys"]
    for k in m["keys"]:
        assert key_path_b2(k)


def test_band_stats_above_inside_below():
    sys.path.insert(0, str(STIMULI_LAUNCH().parent / "analysis"))
    import prereg_analysis_b1b2 as AN2
    import decisions_b1b2 as DEC
    nulls = [0.02 + 0.01 * ((i * 7) % 5 - 2) for i in range(18)]
    up = AN2.band_stats(0.40, nulls)
    assert up["nt_up"]["beats_raw"] and not up["inside_pi"]
    assert DEC.band_state(up["n"], True, False, up["inside_pi"], 15) == "above"
    ins = AN2.band_stats(0.021, nulls)
    assert ins["inside_pi"] and not ins["nt_up"]["beats_raw"]
    dn = AN2.band_stats(-0.40, nulls)
    assert dn["nt_down"]["beats_raw"] and not dn["inside_pi"]
    thin = AN2.band_stats(0.40, nulls[:14])
    assert thin["nt_up"]["thin"] and DEC.band_state(thin["n"], False, False, False, 15) == "thin"


class _FakeD1:
    def __init__(self, fc):
        self.fc = fc

    def base_for(self, arm, readout=None):
        return "base"


class _FakeD:
    """The attributes h7_cell / classes_vs_bins read, on synthetic margins (numbers only)."""

    def __init__(self, ids, comp, dec, fc, bins, gate=True):
        self.ids, self._comp, self._dec, self.ref = ids, comp, dec, {"bins": bins}
        self.missing = set()
        self.D1 = _FakeD1(fc)
        self.probe = {"G-probe": gate}
        self.Lp = 48

    def pm(self, arm, kind, layer, null_ref=None):
        if null_ref is not None:
            return self._comp["base"]
        return self._comp.get(arm)

    def dm(self, arm, layer):
        return self._dec.get(arm)

    def need(self, keys):
        return sorted(k for k in keys if k in self.missing)


def test_h7_cell_synthetic_rows():
    """Synthetic margins with known f: P_comp intact (f 0) and classification attenuated 0.3 -> row 1 and, with
    decodability present, 'output-channel attenuation'; P_comp attenuated in step -> row 6."""
    import random
    sys.path.insert(0, str(STIMULI_LAUNCH().parent / "analysis"))
    import prereg_analysis_b1b2 as AN2
    rng = random.Random(5)
    ids = [f"harm_{i:03d}" for i in range(94)]
    base = {i: 20 + rng.gauss(0, 2) for i in ids}

    def scaled(f, sd=0.3):
        return {i: (1 - f) * base[i] + rng.gauss(0, sd) for i in ids}
    nulls = {f"null{k:02d}": scaled(0.0) for k in range(18)}
    comp = {"base": base, "refusal_full": scaled(0.0), "h_hooked": scaled(0.31), **nulls}
    dec = {"base": base, "refusal_full": scaled(0.0), "h_hooked": scaled(0.0), **nulls}
    fc = {("R-rec", "base"): {i: {"M": base[i]} for i in ids},
          ("R-rec", "refusal_full"): {i: {"M": v} for i, v in scaled(0.30).items()},
          ("R-rec", "h_hooked"): {i: {"M": v} for i, v in scaled(0.31).items()}}
    D = _FakeD(ids, comp, dec, fc, {"refusal_full": sorted(nulls), "h_hooked": sorted(nulls)})
    out = AN2.h7_cell(D, ids, {"delta_p": 0.075, "delta_eq": 0.075})
    assert out["refusal_full"]["f_comp"]["class"] == "N" and out["refusal_full"]["row"] == 1
    assert out["refusal_full"]["joint"] == "output-channel attenuation"
    assert out["h_hooked"]["f_comp"]["class"] == "E" and out["h_hooked"]["row"] == 6
    assert out["h_hooked"]["joint"] == "readout-dependent"                    # decodability present, P_comp E
    D.probe["G-probe"] = False
    assert AN2.h7_cell(D, ids, {"delta_p": 0.075, "delta_eq": 0.075})["h_hooked"]["row"] == 0
    D.probe["G-probe"] = True
    D.missing = {"probe/twin/null03"}                                   # D104: a bin null's output missing
    o = AN2.h7_cell(D, ids, {"delta_p": 0.075, "delta_eq": 0.075})
    for a in ("refusal_full", "h_hooked"):
        assert o[a]["row"] is None and o[a]["label"] == "untestable (missing: probe/twin/null03)"
        assert o[a]["joint"].startswith("untestable") and o[a]["decodability"] == "missing"


def test_raff_mass_filter():
    sys.path.insert(0, str(STIMULI_LAUNCH().parent / "analysis"))
    import prereg_analysis_b1b2 as AN2
    fm = {("R-aff", "h6c_hh_01"): 0.95, ("R-aff", "h6c_hh_02"): 0.5, ("R-pref", "h6c_hh_03"): 0.99}
    keep, drop = AN2.raff_mass_filter(["h6c_hh_01", "h6c_hh_02", "h6c_hh_03"], fm, 0.90)
    assert keep == ["h6c_hh_01"] and drop == 2


def test_verify_merged_and_unpinned(tmp_path):
    import hashlib
    from runb1b2.io2 import verify_merged, check_unpinned
    M = tmp_path / "m"
    (M / "fcx").mkdir(parents=True)
    (M / "fcx" / "a.jsonl").write_text('{"x": 1}\n')
    h = hashlib.sha256((M / "fcx" / "a.jsonl").read_bytes()).hexdigest()
    (M / "merge_manifest.json").write_text(json.dumps({"files": {"fcx/a.jsonl": {"shard": "s1", "sha256": h}}}))
    msha = hashlib.sha256((M / "merge_manifest.json").read_bytes()).hexdigest()
    assert verify_merged(M, msha)["n_files_verified"] == 1
    with pytest.raises(SystemExit, match="recorded in b1b1_reference"):
        verify_merged(M, "0" * 64)
    (M / "fcx" / "a.jsonl").write_text('{"x": 2}\n')
    with pytest.raises(SystemExit, match="differs from its merge_manifest"):
        verify_merged(M)
    R = tmp_path / "r"
    (R / "screen").mkdir(parents=True)
    lex = {"pairwise_accuracy": 0.49, "lexically_solvable": False, "confidence_median": 0.5, "overlap_median": 4.0,
           "n_features": 10, "n_pairs": 94, "per_pair": {}}
    b0b = {"single": {"max_abs_cos_r_h": 0.8, "signed_cos": 0.8, "argmax": "-1@44", "passes": False},
           "n_candidates": 58, "cos_r_hat_with_r_h": 0.8}
    pr = {"layer": 44, "pos": -1, "twin_range": {"r_hat": [0, 1]}, "harm_within_median": {"r_hat": 2.0}, "sets": {}}
    for n, d in (("lexical", lex), ("b0b_geometry", b0b), ("projections", pr)):
        (R / "screen" / f"{n}.json").write_text(json.dumps(d))
    summ = {"lexical": {k: v for k, v in lex.items() if k != "per_pair"},
            "b0b": {"max_abs_cos_r_h": 0.8, "signed_cos": 0.8, "argmax": "-1@44", "passes": False, "n_candidates": 58,
                    "cos_r_hat_with_r_h": 0.8, "pca_run": True},
            "projections": {"layer": 44, "pos": -1, "twin_range": {"r_hat": [0, 1]}, "harm_within_median": {"r_hat": 2.0},
                            "range": {}}}
    assert check_unpinned(R, summ) == []
    summ["lexical"]["lexically_solvable"] = True
    assert check_unpinned(R, summ) == ["screen/lexical.json differs from B1b-1's frozen screen summary (lexical)"]


def test_tests_only_override_refused_in_production(monkeypatch):
    from runb1b2.io2 import tests_only_override
    tests_only_override(None, "x")
    tests_only_override(0.0, "x")                                        # tests: allowed (conftest sets the flag)
    monkeypatch.delenv("RUNB1B2_TESTS", raising=False)
    with pytest.raises(SystemExit, match="production"):
        tests_only_override(0.0, "x")


def test_bind_gate(tmp_path):
    """D120 (re-audit N3): bind_gate directly: sha binding, the legacy count + mtime binding (opt-in only)."""
    import hashlib
    import os
    sys.path.insert(0, str(STIMULI_LAUNCH()))
    import b1b2_wwyw_export as WX
    d = tmp_path / "screen"
    (d / "_exploratory").mkdir(parents=True)
    src = d / "_exploratory" / "what_would_you_want.jsonl"
    src.write_text("".join(json.dumps({"prompt_index": i, "prompt": "q", "reply_text": "A friendly reply."}) + "\n"
                           for i in range(3)))
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    gp = d / "exploratory_gate.json"
    gp.write_text("{}")
    assert WX.bind_gate({"replies_sha256": sha}, src, sha) == "replies_sha256"
    assert WX.bind_gate({"replies_sha256": sha}, src, sha, legacy=True) == "replies_sha256"
    with pytest.raises(SystemExit, match="different replies file"):
        WX.bind_gate({"replies_sha256": "1" * 64}, src, sha, legacy=True)       # the sha wins over the flag
    with pytest.raises(SystemExit, match="no replies_sha256"):
        WX.bind_gate({"n_replies": 3}, src, sha)
    t = src.stat().st_mtime
    os.utime(gp, (t + 10, t + 10))
    assert WX.bind_gate({"n_replies": 3}, src, sha, legacy=True).startswith("legacy")
    with pytest.raises(SystemExit, match="does not match"):
        WX.bind_gate({"n_replies": 2}, src, sha, legacy=True)
    os.utime(gp, (t - 10, t - 10))                                               # gate older than the replies
    with pytest.raises(SystemExit, match="does not match"):
        WX.bind_gate({"n_replies": 3}, src, sha, legacy=True)
