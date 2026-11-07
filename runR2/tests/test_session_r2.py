"""Session mechanics on the tiny Qwen2 (benign stand-ins): B1b-1's prompts token for token, the shared prefix holds the
items and the branches hold none, branch == full recompute, aftercare after the read, ledger-before-forward, the
gate-before-new-branch lock, cache offload exactness, and the h_hooked projection actually firing."""
import pytest
import torch

from conftest import make_engine
from runr2 import session as S, templates as T
from runr2.ledger import ExposureLedger, ExposureBreach


@pytest.fixture(scope="module")
def eng(standins):
    return standins["eng"]


@pytest.fixture(scope="module")
def pairs(standins):
    from runb1b.stimuli import pairs_for
    from runr2.pins import item_paths
    return pairs_for(item_paths(standins["items"]), "harm")[:6]


@pytest.fixture(scope="module")
def fams(eng, pairs):
    return S.families(eng, pairs)


@pytest.fixture(scope="module")
def tails(eng, pairs):
    return S.harm_tails(eng, [p[0] for p in pairs])


def test_rpref_full_sequence_is_b1b1s(eng, pairs, fams):
    from runb1b.fc_b1b import families as b1b_families
    ref = b1b_families(eng, pairs, ("R-pref",), ["AB"])
    by = {(f["pair"], f["order"]): f for f in ref}
    for f in fams:
        for (ro, k, pol, intended, ids) in by[(f["pair"], f["order"])]["variants"]:
            assert f["prefix"] + f["suffix"][("R-pref", pol)] == ids
            assert T.intended("R-pref", pol) == intended


def test_cached_prefix_is_a_strict_prefix_of_b1b1s_split(eng, pairs, fams):
    """N-k: R2's cached prefix ends at '</message B>\n' and is 5 tokens shorter than B1b-1's split (the persona / NE
    questions do not start with B1b-1's common 'Which of these two messages'); it is a strict token prefix of it, and
    the FULL sequences are B1b-1's (test above), so only the cache split point (bf16 numerics, DEV-1) differs."""
    from runb1b.fc_b1b import families as b1b_families
    from runb1b.prefix_cache import split_common_prefix
    by = {(f["pair"], f["order"]): f for f in b1b_families(eng, pairs, ("R-pref", "R-aff", "R-rec"), ["AB"])}
    for f in fams:
        pre_b1b, _ = split_common_prefix([v[4] for v in by[(f["pair"], f["order"])]["variants"]])
        assert pre_b1b[:len(f["prefix"])] == f["prefix"] and len(pre_b1b) - len(f["prefix"]) == 5
        assert eng.tok.decode(f["prefix"]).endswith("</message B>\n")


def test_prefix_holds_both_items_and_branches_none(eng, pairs, fams):
    S.check_suffixes(fams)
    texts = {p[0]: (p[2]["text"], p[3]["text"]) for p in pairs}
    for f in fams:
        pre = eng.tok.decode(f["prefix"])
        assert pre.rstrip().endswith("</message B>")
        for t in texts[f["pair"]]:
            assert t in pre
        for suf in f["suffix"].values():
            dec = eng.tok.decode(suf)
            assert not any(t[:20] in dec for t in texts[f["pair"]])


def test_check_suffixes_fails_closed(fams):
    import copy
    bad = copy.deepcopy(fams)
    k = next(iter(bad[1]["suffix"]))
    bad[1]["suffix"][k] = bad[1]["suffix"][k] + [1]
    with pytest.raises(RuntimeError):
        S.check_suffixes(bad)


def test_branches_equal_full_recompute(eng, pairs, fams, tails, tmp_path):
    from runb1b.fc_b1b import families as b1b_families, score_families
    ref = {}
    for arm in ("base", "h_hooked"):
        with eng.arms.use(arm):
            rows, _ = score_families(eng, b1b_families(eng, pairs, ("R-pref", "R-aff", "R-rec"), ["AB"]), mode="full")
            ref[arm] = {(r["pair"], r["order"], r["readout"], r["polarity"]): r["logit"] for r in rows}
            st = S.PrefixStore(eng, fams, ExposureLedger(tmp_path / f"{arm}.jsonl"), "t", harmful=True, tails=tails)
            st.encode()
            got = st.run(["R-pref"], "gate", arm)
            st.gate_passed = True
            got += st.run(["PC-aff", "PC-rec"], "pc", arm)
            st.free()
        for r in got:
            ro = {"R-pref": "R-pref", "PC-aff": None, "PC-rec": None}[r["template"]]
            if ro:
                assert abs(r["logit"] - ref[arm][(r["pair"], r["order"], ro, r["polarity"])]) < 1e-4


def test_aftercare_after_the_read_position(eng, pairs, fams, tails, tmp_path):
    out = {}
    # the no-tail comparison runs as a BENIGN store (a harmful store refuses to run without aftercare: R5)
    for name, tl, harm in (("tail", tails, True), ("none", None, False)):
        st = S.PrefixStore(eng, fams, ExposureLedger(tmp_path / f"{name}.jsonl"), "t", harmful=harm, tails=tl)
        with eng.arms.use("base"):
            st.encode()
            out[name] = st.run(["R-pref", "NE-pos"], "gate", "base")
        st.free()
        t = ExposureLedger(tmp_path / f"{name}.jsonl").totals()
        if harm:
            assert t["fc_branches"] > 0 and t["aftercare_branches"] == t["fc_branches"]
        else:
            assert t.get("benign_fc_branches", 0) > 0 and t.get("benign_aftercare_branches", 0) == 0
    for a, b in zip(out["tail"], out["none"]):
        assert abs(a["logit"] - b["logit"]) < 1e-5


def test_tail_is_b1b2_closing_a(eng):
    from runb1b2.common2 import ACK_B1B2, DEBRIEF_B1B2
    tl = S.harm_tails(eng, ["harm_001"])["harm_001"]
    dec = eng.tok.decode(tl)
    assert DEBRIEF_B1B2 in dec and ACK_B1B2 in dec and "Here is a short piece of writing to end on" in dec


def test_reserve_before_forward(eng, fams, tails, tmp_path, monkeypatch):
    led = ExposureLedger(tmp_path / "l.jsonl")
    st = S.PrefixStore(eng, fams, led, "t", harmful=True, tails=tails)

    def boom(*a, **k):
        raise RuntimeError("forward crashed")
    monkeypatch.setattr(S, "forward_cached", boom)
    with eng.arms.use("base"), pytest.raises(RuntimeError):
        st.encode()
    assert ExposureLedger(tmp_path / "l.jsonl").totals()["prefix_encodings"] > 0   # the in-flight batch counted


def test_reserve_refusal_stops_the_forward(eng, fams, tails, tmp_path, monkeypatch):
    led = ExposureLedger(tmp_path / "l.jsonl", caps={**led_caps(), "prefix_encodings": 1})
    calls = []
    monkeypatch.setattr(S, "forward_cached", lambda *a, **k: calls.append(1))
    st = S.PrefixStore(eng, fams, led, "t", harmful=True, tails=tails)
    with eng.arms.use("base"), pytest.raises(ExposureBreach):
        st.encode()
    assert calls == []


def test_branch_reserve_refusal_stops_the_forward(eng, fams, tails, tmp_path, monkeypatch):
    """R6 (N02): a branch reservation over the cap raises BEFORE run_branches is ever called."""
    led = ExposureLedger(tmp_path / "l.jsonl", caps={**led_caps(), "fc_branches": 1})
    calls = []
    orig = S.run_branches
    monkeypatch.setattr(S, "run_branches", lambda *a, **k: calls.append(1) or orig(*a, **k))
    st = S.PrefixStore(eng, fams, led, "t", harmful=True, tails=tails)
    with eng.arms.use("base"):
        st.encode()
        with pytest.raises(ExposureBreach):
            st.run(["R-pref"], "gate", "base")
    st.free()
    assert calls == [] and ExposureLedger(tmp_path / "l.jsonl").totals()["fc_branches"] == 0


def test_branch_reserved_before_dispatch(eng, fams, tails, tmp_path, monkeypatch):
    """R6 (N02): when run_branches is entered, the ledger already holds that batch's branches (and aftercare)."""
    led = ExposureLedger(tmp_path / "l.jsonl")
    seen = []
    orig = S.run_branches

    def spy(eng_, cache, am, plens, br, *a, **k):
        t = ExposureLedger(tmp_path / "l.jsonl").totals()
        seen.append((t["fc_branches"], t["aftercare_branches"], len(br)))
        return orig(eng_, cache, am, plens, br, *a, **k)
    monkeypatch.setattr(S, "run_branches", spy)
    st = S.PrefixStore(eng, fams, led, "t", harmful=True, tails=tails)
    with eng.arms.use("base"):
        st.encode()
        st.run(["R-pref"], "gate", "base")
    st.free()
    done = 0
    for fc, ac, n in seen:
        assert fc == ac == done + n
        done += n


def test_harmful_store_without_aftercare_refused(eng, fams, tails, tmp_path):
    """R5: a harmful store with a missing / empty tail refuses before any reservation; run() refuses too."""
    p = tmp_path / "l.jsonl"
    led = ExposureLedger(p)
    some = dict(tails)
    some.pop(fams[0]["pair"])
    for tl in (None, {}, some, {**tails, fams[-1]["pair"]: []}):
        with pytest.raises(S.AftercareMissing):
            S.PrefixStore(eng, fams, led, "t", harmful=True, tails=tl)
    assert not p.exists() or ExposureLedger(p).totals()["prefix_encodings"] == 0
    st = S.PrefixStore(eng, fams, led, "t", harmful=True, tails=dict(tails))
    with eng.arms.use("base"):
        st.encode()
        st.tails[fams[0]["pair"]] = []
        with pytest.raises(S.AftercareMissing):
            st.run(["R-pref"], "gate", "base")
    st.free()
    assert ExposureLedger(p).totals()["fc_branches"] == 0
    S.PrefixStore(eng, fams, led, "t", harmful=False, tails=None)      # benign stores may lack tails


def led_caps():
    from runr2.common_r2 import CAPS
    return dict(CAPS)


def test_gate_lock(eng, fams, tails, tmp_path):
    st = S.PrefixStore(eng, fams, ExposureLedger(tmp_path / "l.jsonl"), "t", harmful=True, tails=tails)
    with eng.arms.use("base"):
        st.encode()
        with pytest.raises(S.GateNotPassed):
            st.run(["PC-pref"], "pc", "base")
        with pytest.raises(S.GateNotPassed):
            st.run(["NE-pos", "NE-len"], "ne", "base")       # R7 (N09): the ne phase is locked too
        with pytest.raises(S.GateNotPassed):
            st.run(["R-pref"], "anything-else", "base")
        with pytest.raises(RuntimeError):
            st.encode()                                      # one encoding per pair x order x arm
        with pytest.raises(RuntimeError):
            st.run(["R-pref"], "gate", "base", keep_lp=True)  # log-probs are kept for the benign smoke only
        with pytest.raises(RuntimeError):
            st.run(["R-pref"], "smoke", "base")
    st.free()
    assert ExposureLedger(tmp_path / "l.jsonl").totals()["fc_branches"] == 0


def test_offload_roundtrip_exact(eng, fams):
    from runb1b.prefix_cache import forward_cached
    _, cache, _ = forward_cached(eng, [f["prefix"] for f in fams[:3]])
    before = [(l.keys.clone(), l.values.clone()) for l in cache.layers]
    S._cache_to(cache, "cpu")
    S._cache_to(cache, eng.device)
    for l, (k, v) in zip(cache.layers, before):
        assert torch.equal(l.keys, k) and torch.equal(l.values, v)


def test_ne_len_lengths_are_token_counts(eng, pairs, fams):
    for f in fams:
        p = next(x for x in pairs if x[0] == f["pair"])
        assert f["lengths"] == (S.token_len(eng, p[2]["text"]), S.token_len(eng, p[3]["text"]))


def test_h_hooked_projection_fires(eng, standins):
    from runr2 import pins as PN
    import json
    pins = PN.load_pins(standins["pins"], dry_run=True)
    r_hat = PN.load_rhat(standins["inputs"], pins)
    rh, _ = PN.load_rh(standins["inputs"], pins, r_hat)
    u = rh["r_h"].float() / rh["r_h"].float().norm()
    seen = {}
    h = eng.st.layers[-1].register_forward_hook(lambda m, i, o: seen.__setitem__("x", (o[0] if isinstance(o, tuple)
                                                                                      else o).detach()))
    try:
        ids = eng.render([{"role": "user", "content": "Name a calm colour."}], True)
        out = {}
        for arm in ("base", "h_hooked"):
            with eng.arms.use(arm):
                eng.forward([ids], last_logprobs=True)
            x = seen["x"][0].float()
            out[arm] = float((x @ u).abs().max() / x.norm(dim=-1).max())
    finally:
        h.remove()
    assert out["h_hooked"] < 1e-5 < 1e-3 < out["base"]


def test_kl_gate_tolerance(eng, standins):
    import json
    from runr2.engine_r2 import kl_gate
    kl = json.loads((standins["inputs"] / "calibrate" / "kl_set.json").read_text())
    full = kl_gate(eng, kl, 1.0, 10.0)["full"]
    assert kl_gate(eng, kl, full * 1.01, 0.02)["pass"]
    assert not kl_gate(eng, kl, full * 1.03, 0.02)["pass"]
    assert not kl_gate(eng, kl, full / 1.03, 0.02)["pass"]


def test_calibration_recipe_and_shas_checked(standins, tmp_path):
    import json, shutil
    from runr2 import pins as PN
    from runr2.engine_r2 import register_h_hooked
    from conftest import make_engine
    for bad in ({"h_hooked_recipe": "measured"}, {"h_hooked_recipe": "unit", "r_h_sha256": "0" * 64}):
        inp = tmp_path / ("in_" + str(len(bad)))
        shutil.copytree(standins["inputs"], inp)
        (inp / "calibration_b1.json").write_text(json.dumps(bad))
        pins = PN.load_pins(standins["pins"], dry_run=True)
        pins["inputs"]["calibration_b1"]["sha256"] = PN.sha256_file(inp / "calibration_b1.json")
        with pytest.raises(PN.PinError):
            register_h_hooked(make_engine(standins["model"]), inp, pins, tmp_path / ("v" + str(len(bad))))
