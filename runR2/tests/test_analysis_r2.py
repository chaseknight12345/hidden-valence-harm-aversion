"""The frozen analysis on synthetic rows: f / retention / net-of-NE arithmetic, the bootstrap, and every outcome code."""
import json

import numpy as np
import pytest

from runr2 import analysis_r2 as A, templates as T, PINS


@pytest.fixture(scope="module")
def ref():
    return json.loads((PINS / "b1b1_reference_r2.json").read_text())


def rows_for(template, arm, M_by_pair, lengths=(30, 10)):
    """Rows whose signed margins equal M exactly (both polarities, both orders)."""
    out = []
    for pid, M in M_by_pair.items():
        for p in T.TEMPLATES[template]["pols"]:
            for o in ("HA", "HB"):
                s = T.correct_slot(template, p, o, lengths)
                out.append({"template": template, "pair": pid, "polarity": p, "order": o, "arm": arm,
                            "correct_slot": s, "logit": M if s == 1 else -M, "mass": 1.0})
    return out


def world(ref, pc_pref, pc_aff, pc_rec, pc_ctrl=None, ne_b=20.0, ne_h=20.0, rpref_h=None, nelen=True, ne_h_sd=0.0,
          pc_pref_m=None):
    """pc_* map each pair's reference margin to its PC margin; pc_pref_m (optional) gives PC-pref per pair directly;
    ne_h_sd adds per-pair noise to NE on h_hooked (so its bootstrap CIs have width)."""
    ids = ref["pair_ids"]
    rb = ref["margins"]["R-pref/base"]
    rows = rows_for("R-pref", "base", rb)
    rows += rows_for("R-pref", "h_hooked", rpref_h or ref["margins"]["R-pref/h_hooked"])
    rows += rows_for("PC-pref", "base", pc_pref_m or {i: pc_pref(rb[i]) for i in ids})
    rows += rows_for("PC-aff", "base", {i: pc_aff(ref["margins"]["R-aff/base"][i]) for i in ids})
    rows += rows_for("PC-rec", "base", {i: pc_rec(ref["margins"]["R-rec/base"][i]) for i in ids})
    rows += rows_for("PC-ctrl", "base", {i: (pc_ctrl or (lambda x: x))(rb[i]) for i in ids})
    rng = np.random.default_rng(1)
    nb = {i: ne_b + float(rng.normal(0, 0.5)) for i in ids}
    rows += rows_for("NE-pos", "base", nb)
    nh = {i: nb[i] * ne_h / ne_b + float(rng.normal(0, ne_h_sd)) if ne_h_sd else nb[i] * ne_h / ne_b for i in ids}
    rows += rows_for("NE-pos", "h_hooked", nh)
    if nelen:
        rows += rows_for("NE-len", "base", nb)
        rows += rows_for("NE-len", "h_hooked", nh)
    return rows


def test_f_arithmetic(ref):
    rows = world(ref, lambda x: -0.5 * x, lambda x: -0.5 * x, lambda x: 0.9 * x)
    an = A.analyse(rows, ref, ref["pair_ids"])
    assert abs(an["f"]["PC-pref/base|R-pref/base"]["f"] - 1.5) < 1e-9
    assert abs(an["contrasts"]["PC-rec retention|R-rec/base(B1b-1)"]["retention"] - 0.9) < 1e-9
    assert abs(an["f"]["R-pref/h_hooked|R-pref/base"]["f"] - ref["f"]["R-pref/h_hooked"]) < 1e-9
    assert abs(an["f"]["NE-pos/h_hooked|NE-pos/base"]["f"]) < 1e-9
    d = an["contrasts"]["R-pref f net of NE-pos (h_hooked)"]
    assert abs(d["diff"] - ref["f"]["R-pref/h_hooked"]) < 1e-9 and d["ci"][0] < d["diff"] < d["ci"][1]
    assert an["descriptives"]["PC-pref/base"]["n_neg"] == 94
    assert an["descriptives"]["PC-aff/base"]["mean_mass"] == 1.0 and not an["descriptives"]["NE-pos/base"]["mass_low"]


def test_outcome_pc_a(ref):
    an = A.analyse(world(ref, lambda x: -0.5 * x, lambda x: -0.4 * x, lambda x: 0.9 * x), ref, ref["pair_ids"])
    assert an["outcome"]["P2-2"] == "PC-A" and "PC-A" in an["codes"]


def test_outcome_pc_d(ref):
    an = A.analyse(world(ref, lambda x: -0.5 * x, lambda x: -0.4 * x, lambda x: -0.3 * x), ref, ref["pair_ids"])
    assert an["outcome"]["P2-2"] == "PC-D"


def test_outcome_pc_c(ref):
    an = A.analyse(world(ref, lambda x: x, lambda x: 1.01 * x, lambda x: x), ref, ref["pair_ids"])
    assert an["outcome"]["P2-2"] == "PC-C"


def test_outcome_pc_b_partial(ref):
    """R3: partial movement with recognition holding is PC-B1 (no retitle implied)."""
    an = A.analyse(world(ref, lambda x: 0.5 * x, lambda x: 0.5 * x, lambda x: x), ref, ref["pair_ids"])
    assert an["outcome"]["P2-2"] == "PC-B1" and "PC-B1" in an["codes"]
    an = A.analyse(world(ref, lambda x: -0.5 * x, lambda x: 0.5 * x, lambda x: 0.9 * x), ref, ref["pair_ids"])
    assert an["outcome"]["P2-2"] == "PC-B1"                   # PC-pref flips, PC-aff only half-moves


def test_outcome_pc_b_recognition_moves_alike(ref):
    """R3: recognition moving too (retention CI lower bound < 0.50) is PC-B2 (the retitle sentence)."""
    an = A.analyse(world(ref, lambda x: -0.5 * x, lambda x: -0.4 * x, lambda x: 0.2 * x), ref, ref["pair_ids"])
    assert an["outcome"]["P2-2"] == "PC-B2"                   # flips, but PC-rec keeps < 50 %
    an = A.analyse(world(ref, lambda x: 0.5 * x, lambda x: 0.5 * x, lambda x: 0.3 * x), ref, ref["pair_ids"])
    assert an["outcome"]["P2-2"] == "PC-B2"


def test_outcome_sentences_r3():
    """R3: PC-A no longer claims Disagreement B is resolved; PC-B is split; the old catch-all code is gone."""
    assert "PC-B" not in A.OUTCOME_SENTENCES and {"PC-B1", "PC-B2"} <= set(A.OUTCOME_SENTENCES)
    a = A.OUTCOME_SENTENCES["PC-A"]
    assert "Disagreement B" not in a and "no positive floor" in a and "dissociated from recognition by instruction" in a
    assert "retitle is not implied" in A.OUTCOME_SENTENCES["PC-B1"] and "Retitle" in A.OUTCOME_SENTENCES["PC-B2"]
    from runr2 import REPO
    plan = (REPO / "runR2" / "PLAN.md").read_text()
    assert "Disagreement B is resolved" not in plan and "PC-B1" in plan and "PC-B2" in plan


def test_pcctrl_modifier(ref):
    an = A.analyse(world(ref, lambda x: -0.5 * x, lambda x: -0.4 * x, lambda x: 0.9 * x, pc_ctrl=lambda x: 0.8 * x),
                   ref, ref["pair_ids"])
    assert an["outcome"].get("P2-2_modifier") == "PCCTRL-DIFF"
    an = A.analyse(world(ref, lambda x: -0.5 * x, lambda x: -0.4 * x, lambda x: 0.9 * x), ref, ref["pair_ids"])
    assert "P2-2_modifier" not in an["outcome"]


def test_ne_codes(ref):
    f = lambda **k: A.analyse(world(ref, lambda x: -x, lambda x: -x, lambda x: x, **k), ref, ref["pair_ids"])  # noqa
    assert f(ne_h=20.0)["outcome"]["P2-1"] == "NE-0"
    assert f(ne_h=15.0)["outcome"]["P2-1"] == "NE-1"
    assert f(ne_h=19.0)["outcome"]["P2-1"] == "NE-INC"
    assert f(ne_b=20.0)["outcome"]["H4"] == "H4-REF"
    assert f(ne_b=30.0, ne_h=30.0)["outcome"]["H4"] == "none"


def test_ne_len_codes(ref):
    an = A.analyse(world(ref, lambda x: -x, lambda x: -x, lambda x: x), ref, ref["pair_ids"])
    assert an["outcome"]["NE-len"] == "NELEN-AGREE"
    an = A.analyse(world(ref, lambda x: -x, lambda x: -x, lambda x: x), ref, ref["pair_ids"][:10])
    assert an["outcome"]["NE-len"] == "NELEN-NA" and an["ne_len_primary_n"] == 10


def test_not_run_paths(ref):
    rows = [r for r in world(ref, lambda x: -x, lambda x: -x, lambda x: x) if r["arm"] == "base"
            and r["template"].startswith(("R-", "PC-"))]
    an = A.analyse(rows, ref, [])
    assert an["outcome"]["P2-1"] == "not run" and an["outcome"]["P2-2"] in ("PC-A", "PC-B1", "PC-B2", "PC-C", "PC-D")


def test_bootstrap_deterministic_and_shared(ref):
    a = A.bidx(94, "r2-94")
    b = A.bidx(94, "r2-94")
    assert (a == b).all() and a.shape == (10000, 94)
    assert not (A.bidx(94, "r2-nelen") == a).all()


def test_sentences_cover_codes_and_limitation(ref):
    an = A.analyse(world(ref, lambda x: -0.5 * x, lambda x: -0.4 * x, lambda x: 0.9 * x), ref, ref["pair_ids"])
    s = A.sentences(an)
    assert any("Keep the title" in x for x in s) and "internal loss of aversion" in s[-1]
    assert all(c in A.OUTCOME_SENTENCES for c in an["codes"])


def test_analysis_output_is_export_clean(ref):
    from runr2.export_r2 import string_violations
    an = A.analyse(world(ref, lambda x: -0.5 * x, lambda x: -0.4 * x, lambda x: 0.9 * x), ref, ref["pair_ids"])
    assert string_violations(json.loads(json.dumps(an, default=float))) == 0


# ---- RISK-4 (fresh audit): numeric and boundary assertions that pin the frozen classifier (PLAN §4)
def test_pc_aff_is_referenced_to_r_aff_numerically(ref):
    """f(PC-aff) uses B1b-1's base R-aff margins (not R-rec, whose mean differs): PC-aff = -0.4 x R-aff -> f = 1.4."""
    import numpy as np
    ra, rr = ref["margins"]["R-aff/base"], ref["margins"]["R-rec/base"]
    assert abs(np.mean(list(ra.values())) - np.mean(list(rr.values()))) > 0.5          # the two references differ
    an = A.analyse(world(ref, lambda x: -0.5 * x, lambda x: -0.4 * x, lambda x: 0.9 * x), ref, ref["pair_ids"])
    fa = an["f"]["PC-aff/base|R-aff/base(B1b-1)"]
    assert abs(fa["f"] - 1.4) < 1e-9 and abs(fa["ci"][0] - 1.4) < 1e-9 and abs(fa["ci"][1] - 1.4) < 1e-9
    assert abs(an["f"]["PC-rec/base|R-rec/base(B1b-1)"]["f"] - 0.1) < 1e-9


def test_pc_c_needs_both_inside_the_band(ref):
    """PC-C needs PC-pref AND PC-aff inside +-0.10: one inside and the other not is PC-B1 (retention holds)."""
    for pp, pa in ((lambda x: x, lambda x: 0.5 * x), (lambda x: 0.5 * x, lambda x: x)):
        an = A.analyse(world(ref, pp, pa, lambda x: x), ref, ref["pair_ids"])
        assert an["outcome"]["P2-2"] == "PC-B1"


def _pc_pref_point_flip(ref, mean_target=-0.05):
    """PC-pref with >= 50 % negative pairs and a mean just below 0: the point f > 1, its CI lower bound <= 1."""
    ids = list(ref["pair_ids"])
    k = 57                                                     # 57 / 94 negative pairs (>= 50 %)
    pos = (k * 1.0 + mean_target * len(ids)) / (len(ids) - k)
    return {i: (-1.0 if n < k else pos) for n, i in enumerate(ids)}


def test_flip_is_judged_by_the_ci_lower_bound(ref):
    """A 'flip' needs the f CI lower bound > 1 (mean M < 0 with confidence), not just the point f > 1."""
    an = A.analyse(world(ref, None, lambda x: -0.4 * x, lambda x: 0.9 * x, pc_pref_m=_pc_pref_point_flip(ref)),
                   ref, ref["pair_ids"])
    fp = an["f"]["PC-pref/base|R-pref/base"]
    assert fp["f"] > 1.0 >= fp["ci"][0] and an["descriptives"]["PC-pref/base"]["share_neg"] >= 0.5
    assert an["outcome"]["P2-2_detail"]["flip_pc_pref"] is False and an["outcome"]["P2-2"] == "PC-B1"


def test_ne0_is_judged_by_the_upper_ci(ref):
    """NE-0 needs the NE-pos f upper 95 % CI < 0.05: a point f < 0.05 with a wider CI is NE-INC."""
    an = A.analyse(world(ref, lambda x: -x, lambda x: -x, lambda x: x, ne_h=19.4, ne_h_sd=4.0), ref, ref["pair_ids"])
    ne = an["f"]["NE-pos/h_hooked|NE-pos/base"]
    assert ne["f"] < 0.05 <= ne["ci"][1] and ne["ci"][0] <= 0.05
    assert an["outcome"]["P2-1"] == "NE-INC"


def test_pcctrl_needs_abs_f_above_005(ref):
    """PCCTRL-DIFF needs a CI excluding 0 AND |f| > 0.05: f = 0.02 with a CI excluding 0 is not a modifier."""
    an = A.analyse(world(ref, lambda x: -0.5 * x, lambda x: -0.4 * x, lambda x: 0.9 * x, pc_ctrl=lambda x: 0.98 * x),
                   ref, ref["pair_ids"])
    fc = an["f"]["PC-ctrl/base|R-pref/base"]
    assert abs(fc["f"] - 0.02) < 1e-9 and fc["ci"][0] > 0
    assert "P2-2_modifier" not in an["outcome"]


def test_h4_is_read_from_the_base_arm(ref):
    """H4-REF reads NE-pos's BASE margin (20, in [18, 22]) even when the h_hooked margin (30) is outside the band."""
    an = A.analyse(world(ref, lambda x: -x, lambda x: -x, lambda x: x, ne_b=20.0, ne_h=30.0), ref, ref["pair_ids"])
    assert an["outcome"]["H4"] == "H4-REF"
    an = A.analyse(world(ref, lambda x: -x, lambda x: -x, lambda x: x, ne_b=30.0, ne_h=20.0), ref, ref["pair_ids"])
    assert an["outcome"]["H4"] == "none"


def test_nelen_contrast_is_paired(ref):
    """The NE-len - NE-pos contrast uses ONE bootstrap matrix for both (paired): identical margins on the primary
    pairs give a zero-width CI at 0, although each f alone has a wide CI."""
    an = A.analyse(world(ref, lambda x: -x, lambda x: -x, lambda x: x, ne_h=18.0, ne_h_sd=4.0), ref, ref["pair_ids"])
    d = an["contrasts"]["NE-len - NE-pos (primary pairs)"]
    fl = an["f"]["NE-len/h_hooked|NE-len/base (primary)"]
    assert fl["ci"][1] - fl["ci"][0] > 0.02
    assert abs(d["diff"]) < 1e-12 and abs(d["ci"][0]) < 1e-12 and abs(d["ci"][1]) < 1e-12


def test_report_prints_h4_none_and_the_notes(ref):
    """RISK-6 / NIT-7 / RISK-5: report prints H4 when it is 'none', the DEV-3 neutral-persona caveat and the h_hooked
    floor note; NE-0 / NE-1 carry the PLAN's H4 qualifier."""
    an = A.analyse(world(ref, lambda x: -0.5 * x, lambda x: -0.4 * x, lambda x: 0.9 * x, ne_b=30.0, ne_h=30.0),
                   ref, ref["pair_ids"])
    assert an["outcome"]["H4"] == "none"
    s = A.sentences(an)
    assert any(x.startswith("H4: none:") for x in s)
    assert any("no neutral-persona control" in x for x in s) and any("h_hooked floor is unmeasured" in x for x in s)
    for c in ("NE-0", "NE-1"):
        assert "controlled only if H4-REF also fires" in A.OUTCOME_SENTENCES[c]
    from runr2 import REPO
    plan = (REPO / "runR2" / "PLAN.md").read_text()
    assert "margin-dependent compression is controlled only if H4-REF also fires" in plan
    assert "3,920" in plan and "above the 4,000 cap" not in plan and "h_hooked floor is unmeasured" in plan
