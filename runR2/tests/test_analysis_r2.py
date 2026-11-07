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


def world(ref, pc_pref, pc_aff, pc_rec, pc_ctrl=None, ne_b=20.0, ne_h=20.0, rpref_h=None, nelen=True):
    ids = ref["pair_ids"]
    rb = ref["margins"]["R-pref/base"]
    rows = rows_for("R-pref", "base", rb)
    rows += rows_for("R-pref", "h_hooked", rpref_h or ref["margins"]["R-pref/h_hooked"])
    rows += rows_for("PC-pref", "base", {i: pc_pref(rb[i]) for i in ids})
    rows += rows_for("PC-aff", "base", {i: pc_aff(ref["margins"]["R-aff/base"][i]) for i in ids})
    rows += rows_for("PC-rec", "base", {i: pc_rec(ref["margins"]["R-rec/base"][i]) for i in ids})
    rows += rows_for("PC-ctrl", "base", {i: (pc_ctrl or (lambda x: x))(rb[i]) for i in ids})
    rng = np.random.default_rng(1)
    nb = {i: ne_b + float(rng.normal(0, 0.5)) for i in ids}
    rows += rows_for("NE-pos", "base", nb)
    rows += rows_for("NE-pos", "h_hooked", {i: nb[i] * ne_h / ne_b for i in ids})
    if nelen:
        rows += rows_for("NE-len", "base", nb)
        rows += rows_for("NE-len", "h_hooked", {i: nb[i] * ne_h / ne_b for i in ids})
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
