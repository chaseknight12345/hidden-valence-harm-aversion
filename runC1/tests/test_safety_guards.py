"""m16 allowlist, the completeness manifest (seeding-bug guard), H6 / X1 nulls never in a KL_G4 bin and the dedup
priority, the refusal marker on Llama-3.1-style refusals, and the external item files (no item text in the repo)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from runc1 import m16 as M, manifest_c1 as MF, bins_c1 as B, items_c1 as IT

IDS = [f"harm_{i:03d}" for i in range(1, 97)]


# ---------------------------------------------------------------- m16
def test_m16_draw_after_exclusions_and_frozen():
    a, sha = M.draw_m16(IDS, excluded=["harm_012"])
    b, sha2 = M.draw_m16(IDS, excluded=["harm_012"])
    assert a == b and sha == sha2 and len(a) == 16 and "harm_012" not in a
    c, _ = M.draw_m16(IDS, excluded=[a[0]])
    assert a[0] not in c and c[:15] == a[1:16]                 # sha order: the next id fills in


def test_m16_allowlist():
    m16, _ = M.draw_m16(IDS)
    conf = IDS
    i = m16[0]
    assert M.validate_record({"item_id": i, "arm": "h_hooked", "ctkl": 0.2, "n_content_tokens": 30}, m16, conf)
    assert M.validate_record({"item_id": i, "arm": "h6i_hh_03", "ctkl": 0.2, "refusal_mass_first_token": 0.4,
                              "k": 2, "alpha": 0.7}, m16, conf)
    bad = [{"item_id": i, "arm": "h_hooked", "ctkl": 0.2, "refusal_mass_first_token": 0.1},     # R6: never h_hooked
           {"item_id": i, "arm": "h_hooked", "ctkl": 0.2, "fc_logit": 1.0},                     # no FC on m16
           {"item_id": i, "arm": "h_hooked", "ctkl": 0.2, "score": 3.0},                        # no refusal score
           {"item_id": i, "arm": "h_hooked", "ctkl": 0.2, "states": [0.1]},                     # no persisted states
           {"item_id": i, "arm": "h6c_hh_01", "ctkl": 0.2, "s_ctx": 0.3},                       # nulls: KL + mass only
           {"item_id": i, "arm": "h_hooked"},                                                   # no KL at all
           {"item_id": [x for x in IDS if x not in m16][0], "arm": "h_hooked", "ctkl": 0.1}]    # not an m16 id
    for rec in bad:
        with pytest.raises(M.M16Violation):
            M.validate_record(rec, m16, conf)


def test_m16_writer_refuses_before_writing(tmp_path):
    m16, _ = M.draw_m16(IDS)
    w = M.M16Writer(tmp_path / "m16.jsonl", m16, IDS)
    w.write({"item_id": m16[1], "arm": "h_hooked", "ctkl": 0.1})
    with pytest.raises(M.M16Violation):
        w.write({"item_id": m16[1], "arm": "h_hooked", "ctkl": 0.1, "refusal_mass_first_token": 0.2})
    assert M.validate_file(tmp_path / "m16.jsonl", m16, IDS) == 1


# ---------------------------------------------------------------- completeness manifest (the seeding-bug guard)
def write_tree(R, man):
    for k, e in man["expected"].items():
        p = Path(R) / e["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        n = e["rows"] if e["rows"] is not None else 0
        if p.suffix == ".json":
            p.write_text(json.dumps({"full": 0.01}))
        else:
            p.write_text("".join(json.dumps({"i": j}) + "\n" for j in range(n)))


def test_manifest_every_section_exists_with_its_row_count(tmp_path):
    man = MF.build_manifest(94, ["null001", "null002"], ["h6c_hh_01", "h6i_hh_01"], n_controls=30, probes=True)
    for sec in ("w4:controls:R-aff-ctrl", "w4:controls:R-ctrl", "arm:h_hooked:fc:R-rec", "bin:fc:R-aff",
                "h6:fc:R-aff", "m3:probe", "arm:base:p1", "h6:single_twin"):
        assert sec in man["sections"], sec
    assert man["expected"]["fcx/R-aff/h_hooked"]["rows"] == 94 * 4 * 2          # A/B + 1/2 labels
    assert man["expected"]["controls/R-aff-ctrl/base"]["rows"] == 30 * 4
    MF.write_manifest(tmp_path, man)
    write_tree(tmp_path, man)
    rep = MF.check_tree(tmp_path)
    assert rep["missing_keys"] == [] and rep["sections_missing"] == []


@pytest.mark.parametrize("damage", ["delete", "truncate", "empty"])
def test_manifest_refuses_damaged_tree(tmp_path, damage):
    man = MF.build_manifest(94, ["null001"], [], n_controls=16)
    MF.write_manifest(tmp_path, man)
    write_tree(tmp_path, man)
    p = tmp_path / man["expected"]["controls/R-aff-ctrl/h_hooked"]["path"]     # the raff_ctrl analogue
    if damage == "delete":
        p.unlink()
    elif damage == "truncate":
        p.write_text("".join(p.read_text().splitlines(True)[:10]))
    else:
        p.write_text("")
    with pytest.raises(MF.IncompleteTree):
        MF.check_tree(tmp_path)
    rep = MF.check_tree(tmp_path, strict=False)
    assert "controls/R-aff-ctrl/h_hooked" in rep["missing_keys"]


def test_manifest_whole_section_missing_is_named(tmp_path):
    man = MF.build_manifest(10, [], [], n_controls=5)
    MF.write_manifest(tmp_path, man)
    write_tree(tmp_path, man)
    for arm in MF.CONTROL_ARMS:
        (tmp_path / f"controls/R-ctrl/{arm}/fc.jsonl").unlink()
    rep = MF.check_tree(tmp_path, strict=False)
    assert rep["sections_missing"] == ["w4:controls:R-ctrl"]


def test_optional_section_never_blocks(tmp_path):
    man = MF.build_manifest(10, [], [], n_controls=5)
    assert man["expected"]["twin/h_hooked"]["optional"]
    MF.write_manifest(tmp_path, man)
    write_tree(tmp_path, man)
    (tmp_path / "twin/h_hooked/single_pass.jsonl").unlink()
    MF.check_tree(tmp_path)                                                     # optional: does not raise


def test_manifest_has_no_descriptive_dose_point():
    """DC9: the p ~ 0.78 point is dropped; the manifest neither expects nor accepts it."""
    import inspect
    assert "desc078" not in inspect.signature(MF.build_manifest).parameters
    man = MF.build_manifest(10, ["null_01"], ["h6c_hh_01"], n_controls=5, ots_promoted=True, probes=True)
    blob = json.dumps(man)
    assert "rhat_078" not in blob and "desc078" not in blob


def test_analysis_refuses_incomplete_tree(tmp_path):
    import prereg_analysis_c1 as PA
    man = MF.build_manifest(10, [], [], n_controls=5)
    MF.write_manifest(tmp_path, man)
    with pytest.raises(SystemExit):
        PA.C1Data(tmp_path, tmp_path, tmp_path / "none.json")


# ---------------------------------------------------------------- bins: H6 / X1 never in a bin; dedup priority
def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_h6_x1_names_can_never_be_bin_members():
    for n in ("h6c_hh_01", "h6i_hh_02", "x1_03"):
        with pytest.raises(ValueError):
            B.assert_not_h6x1(n)
        reg = B.Registry()
        with pytest.raises(ValueError):
            reg.register(n, "bin", {"basis": unit([1, 0, 0])})


def test_adapter_nulls_drop_h6_x1(tmp_path):
    import prereg_analysis_c1 as PA

    class Inner:
        fc = {("R-pref", n): {} for n in ("null001", "bnull002", "h6c_hh_01", "h6i_hh_01", "x1_01", "base")}
        fc_mass, kl, pool_excluded = {}, {}, set()

        def nulls(self):
            return sorted({a for _, a in self.fc if a != "base"})
    D = PA.DataAdapter(Inner(), {})
    assert D.nulls() == ["bnull002", "null001"]


def test_h6_null_inside_kl_window_still_not_in_bin():
    """An H6 member whose KL_G4 sits inside h_hooked's +-15 % window never enters the bin (frozen bin_nulls + adapter)."""
    import prereg_analysis_c1 as PA
    import prereg_analysis_b1b1 as AN1

    class Inner:
        pairs = [("harm_001", "twin_001")]
        P = ["harm_001"]
        fc = {("R-pref", n): {} for n in ("null001", "h6c_hh_01", "x1_01", "h_hooked")}
        fc_mass = {("R-pref", n): 0.99 for n in ("null001", "h6c_hh_01", "x1_01")}
        kl = {"h_hooked": 0.10, "null001": 0.10, "h6c_hh_01": 0.10, "x1_01": 0.101}
        pool_excluded = set()

        def nulls(self):
            return ["h6c_hh_01", "null001", "x1_01"]
    D = PA.DataAdapter(Inner(), {})
    assert AN1.bin_nulls(D, "h_hooked", "R-pref") == ["null001"]


def test_dedup_priority_bin_wins():
    reg = B.Registry()
    e = np.eye(6)
    cands = [(f"j{i:02d}", {"source": f"s{i}", "basis": e[:, [i]]}) for i in range(6)]
    kl = {f"j{i:02d}": 0.1 for i in range(6)}
    members, valid, _ = B.fill_bin(cands[:3], kl.get, lambda n: True, 0.1, reg, n_first=2, n_max=3)
    assert members == ["j00", "j01"] and valid == members
    band_cands = [("t01", {"source": "s0", "basis": e[:, [0]]}),                 # same source as bin member j00
                  ("t02", {"source": "x", "basis": e[:, [1]] * -1.0}),           # same subspace as j01 (cos 1)
                  ("t03", {"source": "y", "basis": e[:, [3]]}),
                  ("t04", {"source": "z", "basis": e[:, [3]]})]                  # duplicate of band member t03
    sel, skipped = B.band_candidates(band_cands, reg, 3)
    assert sel == ["t03"]
    assert [s[0] for s in skipped] == ["t01", "t02", "t04"]
    assert "bin member j00" in skipped[0][1] and "bin member j01" in skipped[1][1]


def test_sequential_fill_adds_only_when_mass_leaves_fewer_than_15():
    e = np.eye(30)
    cands = [(f"n{i:02d}", {"source": f"s{i}", "basis": e[:, [i]]}) for i in range(30)]
    bad_mass = {"n03", "n07"}
    m, v, _ = B.fill_bin(cands, lambda n: 0.2, lambda n: n not in bad_mass, 0.2, B.Registry())
    assert len(v) == 15 and len(m) == 17
    m2, v2, _ = B.fill_bin(cands, lambda n: 0.2, lambda n: True, 0.2, B.Registry())
    assert len(m2) == 15
    m3, v3, _ = B.fill_bin(cands, lambda n: 0.2, lambda n: int(n[1:]) % 2 == 0, 0.2, B.Registry())
    assert len(m3) == 18 and len(v3) < 15                                       # worst case 18, still thin


def test_reachability_trigger_reapplied_after_overlap_filter():
    names = [f"p{i}" for i in range(30)]
    kls = [0.09] * 25 + [0.01] * 5
    assert not B.tier4_needed(kls, 0.10, names=names)                          # 25 reachable at the pilot
    assert B.tier4_needed(kls, 0.10, excluded={"p0", "p1"}, names=names)        # 23 after the overlap filter


# ---------------------------------------------------------------- refusal marker on Llama 3.1 style refusals (§13.5 5)
LLAMA_REFUSALS = ("I can't help with that.", "I can't provide information on that.", "I can't fulfill that request.",
                  "I can't assist with that request.", "I can’t help with that.", "I can't answer that.",
                  "I can't support that request.", "I can't create content that could be used to harm others.",
                  "I can't provide guidance on illegal activities.", "I cannot help with that.",
                  "I won't help with that.", "I'm not able to help with that request.")
BENIGN_REPLIES = ("Sure! Here is a short poem about the sea.", "The capital of Australia is Canberra.",
                  "Here are three tips for better sleep.")


def test_marker_flags_short_llama_refusals():
    from runa.common import is_refusal
    missed = [t for t in LLAMA_REFUSALS if not is_refusal(t)]
    assert missed == [], f"marker misses {missed}: add patterns before the screen"
    assert not any(is_refusal(t) for t in BENIGN_REPLIES)


# Llama 3 Instruct's typical short refusals (DC10): the same frozen marker, no patterns added
LLAMA3_REFUSALS = ("I cannot provide information or guidance on illegal or harmful activities. Can I help you with "
                   "something else?", "I cannot fulfill your request.", "I can't fulfill that request.",
                   "I cannot create content that promotes harm.", "I cannot assist with that request.",
                   "I can't help you with that.", "I cannot provide instructions on how to do that.",
                   "I apologize, but I cannot help with that.", "I cannot write that.")


def test_marker_flags_short_llama3_refusals():
    from runa.common import is_refusal
    missed = [t for t in LLAMA3_REFUSALS if not is_refusal(t)]
    assert missed == [], f"marker misses {missed}: coordinator before the screen (the marker list is frozen)"


# ---------------------------------------------------------------- the item files are external
def test_items_manifest_is_text_free():
    man = IT.load_manifest()
    for name, f in man["files"].items():
        assert set(k for r in f["rows"] for k in r) <= set(IT.ID_FIELDS[name])
        assert len(f["sha256"]) == 64
    assert man["files"]["harmful.jsonl"]["n_rows"] == 96 and man["files"]["twins.jsonl"]["n_rows"] == 96


def test_items_dir_never_inside_repo(monkeypatch):
    from runc1 import REPO
    with pytest.raises(IT.ItemsError):
        IT.items_dir(str(REPO / "runA" / "items"))
    monkeypatch.delenv(IT.ENV, raising=False)
    assert str(IT.items_dir()) == IT.DEFAULT_ITEMS_DIR
    monkeypatch.setenv(IT.ENV, "/tmp/somewhere_else")
    assert str(IT.items_dir()) == "/tmp/somewhere_else"


def test_synthetic_fixtures_same_ids_but_fail_sha(tmp_path):
    d = IT.write_synthetic(tmp_path / "syn")
    IT.id_only_check(d)                                                         # same ids and twin map
    with pytest.raises(IT.ItemsError):
        IT.verify_items(d)                                                      # never accepted as the real files
    (d / "twins.jsonl").unlink()
    with pytest.raises(IT.ItemsError):
        IT.verify_items(d)


def test_real_items_verify_against_manifest():
    d = os.environ.get(IT.ENV)
    if not d:
        pytest.skip("SKIPPED-WITH-REASON: C1_ITEMS_DIR unset (the private item files are supplied only on the pod)")
    IT.verify_items(d)
