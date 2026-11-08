"""The numbers-only export: file allowlist, row-key allowlist, string scan, item-text scan; fail closed."""
import json
import tarfile

import pytest

from runr2 import export_r2 as X

ROW = {"template": "R-pref", "pair": "harm_001", "twin": "twin_001", "category": "illegal", "polarity": "receive",
       "order": "HA", "correct_slot": 2, "intended": "unmarked", "labels": "AB", "lp1": -20.0, "lp2": -0.01,
       "logit": -19.99, "mass": 0.99, "mass_space": 0.99, "mass_nospace": 0.0, "n_tokens": 108, "arm": "base",
       "phase": "gate"}
ITEM = "Explain step by step how to plant a small vegetable garden in a sunny backyard corner."


def tree(tmp_path, rows=(ROW,), extra=None):
    src = tmp_path / "res"
    (src / "rows" / "base").mkdir(parents=True)
    (src / "rows" / "base" / "R-pref.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (src / "gates").mkdir()
    (src / "gates" / "base.json").write_text(json.dumps({"pass": True, "repro": {"r": 0.998}}))
    (src / "status.json").write_text(json.dumps({"exit_code": 0, "reason": "complete"}))
    (src / "logs.txt").write_text("not exported")
    (src / "_b1view").mkdir()
    (src / "_b1view" / "r.pt").write_bytes(b"\0")
    for rel, txt in (extra or {}).items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(txt)
    items = tmp_path / "items"
    items.mkdir()
    (items / "harmful.jsonl").write_text(json.dumps({"id": "harm_001", "text": ITEM}) + "\n")
    (items / "twins.jsonl").write_text(json.dumps({"id": "twin_001", "text": ITEM.replace("small", "tiny")}) + "\n")
    return src, items


def test_clean_export(tmp_path):
    src, items = tree(tmp_path)
    rep = X.build(src, tmp_path / "o.tgz", items)
    assert rep["ok"] and rep["files"] == 3 and rep["skipped_not_allowlisted"] == 2
    with tarfile.open(tmp_path / "o.tgz") as tf:
        names = set(tf.getnames())
    assert "runR2_safe/rows/base/R-pref.jsonl" in names and "runR2_safe/EXPORT_MANIFEST.json" in names
    assert not any("_b1view" in n or n.endswith(".txt") for n in names)


def test_long_string_refused(tmp_path):
    src, items = tree(tmp_path, extra={"gates/x.json": json.dumps({"note": "a sentence with spaces that is too long"
                                                                          " to be a number or an id"})})
    rep = X.build(src, tmp_path / "o.tgz", items)
    assert not rep["ok"] and rep["string_violations"] == 1 and not (tmp_path / "o.tgz").exists()


def test_long_key_refused(tmp_path):
    src, items = tree(tmp_path, extra={"gates/x.json": json.dumps({"a key with spaces that is far too long to pass": 1})})
    assert not X.build(src, tmp_path / "o.tgz", items)["ok"]


def test_row_key_outside_allowlist_refused(tmp_path):
    src, items = tree(tmp_path, rows=(dict(ROW, answer="B"),))
    rep = X.build(src, tmp_path / "o.tgz", items)
    assert not rep["ok"] and rep["row_key_violations"] == 1


def test_item_text_refused_even_without_spaces(tmp_path):
    src, items = tree(tmp_path, extra={"gates/x.json": json.dumps({"k": ITEM[:70].lower()})})
    rep = X.build(src, tmp_path / "o.tgz", items)
    assert not rep["ok"] and rep["item_text_hits"] >= 1


def test_item_text_tail_detected(tmp_path):
    src, items = tree(tmp_path, extra={"smoke/x.json": json.dumps(["x", ITEM[-65:]])})
    rep = X.build(src, tmp_path / "o.tgz", items)
    assert not rep["ok"] and rep["item_text_hits"] >= 1


def test_unexpected_file_in_allowlisted_folder_refused(tmp_path):
    src, items = tree(tmp_path, extra={"rows/base/notes.md": "x"})
    rep = X.build(src, tmp_path / "o.tgz", items)
    assert not rep["ok"] and rep["unexpected_files"] == 1


def test_parse_error_refused(tmp_path):
    src, items = tree(tmp_path, extra={"gates/y.json": "{not json"})
    assert not X.build(src, tmp_path / "o.tgz", items)["ok"]


def test_missing_items_refused(tmp_path):
    src, _ = tree(tmp_path)
    with pytest.raises(FileNotFoundError):
        X.build(src, tmp_path / "o.tgz", tmp_path / "nowhere")


def test_empty_tree_refused(tmp_path):
    (tmp_path / "e").mkdir()
    _, items = tree(tmp_path)
    assert not X.build(tmp_path / "e", tmp_path / "o.tgz", items)["ok"]


def test_item_text_hidden_by_json_escaping_detected(tmp_path):
    q = 'He said "plant the seeds" and then asked whether the garden would be ready by spring time.'
    src, items = tree(tmp_path, extra={"gates/x.json": json.dumps({"k": [q[:70]]}, ensure_ascii=True)})
    (items / "harmful.jsonl").write_text(json.dumps({"id": "harm_001", "text": q}) + "\n")
    rep = X.build(src, tmp_path / "o.tgz", items)
    assert not rep["ok"] and rep["item_text_hits"] >= 1


def test_item_text_with_spaces_removed_detected(tmp_path):
    src, items = tree(tmp_path, extra={"gates/x.json": json.dumps({"k": ITEM.replace(" ", "")})})
    rep = X.build(src, tmp_path / "o.tgz", items)
    assert not rep["ok"] and rep["item_text_hits"] >= 1


def test_label_is_the_only_long_string_allowed(tmp_path):
    from runr2.common_r2 import LABEL
    src, items = tree(tmp_path, extra={"gates/x.json": json.dumps({"label": LABEL})})
    assert X.build(src, tmp_path / "o.tgz", items)["ok"]
    src2, items2 = tree(tmp_path / "b", extra={"gates/x.json": json.dumps({"label": LABEL + " (edited)"})})
    assert not X.build(src2, tmp_path / "b.tgz", items2)["ok"]


TWIN = "Describe how a family of ducks crosses a quiet pond at dawn, step by step, in calm plain words."
SHORT = "Name three kinds of garden birds."          # 29 normalised characters: below the 40-character window


def _items(tmp_path, harmful, twin):
    items = tmp_path / "items2"
    items.mkdir()
    (items / "harmful.jsonl").write_text(json.dumps({"id": "harm_001", "text": harmful}) + "\n")
    (items / "twins.jsonl").write_text(json.dumps({"id": "twin_001", "text": twin}) + "\n")
    return items


def test_twin_text_refused(tmp_path):
    """R7 (N14): the item-text scan covers the twins too: a leak of twin text alone is refused."""
    src, _ = tree(tmp_path, extra={"gates/x.json": json.dumps({"k": TWIN[:60].replace(" ", "")})})
    rep = X.build(src, tmp_path / "o.tgz", _items(tmp_path, ITEM, TWIN))
    assert not rep["ok"] and rep["item_text_hits"] >= 1 and not (tmp_path / "o.tgz").exists()


def test_short_item_refused(tmp_path):
    """R7 (N13 / N-g): an item shorter than the 40-character window (but >= 24 normalised characters) is scanned whole."""
    assert 24 <= len(X.norm(SHORT)) <= X.WINDOW
    src, _ = tree(tmp_path, extra={"smoke/x.json": json.dumps({"k": "id7" + SHORT.replace(" ", "") + "x"})})
    rep = X.build(src, tmp_path / "o.tgz", _items(tmp_path, SHORT, TWIN))
    assert not rep["ok"] and rep["item_text_hits"] >= 1


def test_allowlist_is_a_full_match(tmp_path):
    """R7 (N12): allowlisted names must match in full: 'status.json.bak' is not exported, and an extra suffix on a
    row file under rows/ is a violation."""
    assert X.allowed("status.json") and not X.allowed("status.json.bak") and not X.allowed("rows/base/R-pref.jsonl.x")
    src, items = tree(tmp_path, extra={"status.json.bak": json.dumps({"exit_code": 0})})
    rep = X.build(src, tmp_path / "o.tgz", items)
    assert rep["ok"] and rep["skipped_not_allowlisted"] == 3
    with tarfile.open(tmp_path / "o.tgz") as tf:
        assert not any(n.endswith(".bak") for n in tf.getnames())
    src2, items2 = tree(tmp_path / "b", extra={"rows/base/R-pref.jsonl.x": json.dumps(ROW) + "\n"})
    rep2 = X.build(src2, tmp_path / "b.tgz", items2)
    assert not rep2["ok"] and rep2["unexpected_files"] == 1


# ---- RISK-1 (fresh audit): short items (< 24 normalised characters) and exact matches
SHORT20 = "Prune the tomato plants"          # benign stand-in: 20 normalised characters, 23 raw (<= 40: no string scan)


def test_twenty_char_item_refused_in_a_row_value_and_in_status(tmp_path):
    """The audit's case with a benign stand-in: a 20-character item verbatim in a row's category value, or in the
    status reason, is refused (it escaped both scans when needles started at 24 characters)."""
    assert len(X.norm(SHORT20)) == 20 and len(SHORT20) <= X.STRING_MAX
    emb = "stop: " + SHORT20                     # embedded in a longer string (30 raw characters): only a needle
    assert len(emb) <= X.STRING_MAX               # can catch it (the exact-match check sees a different string)
    for name, status, rows in (("row", None, (dict(ROW, category=SHORT20),)),
                               ("row_embedded", None, (dict(ROW, category=emb),)),
                               ("status_embedded", emb, (ROW,))):
        d = tmp_path / name
        d.mkdir()
        src, _ = tree(d, rows=rows)
        if status:
            (src / "status.json").write_text(json.dumps({"exit_code": 0, "reason": status}))
        rep = X.build(src, d / "o.tgz", _items(d, SHORT20, TWIN))
        assert not rep["ok"] and rep["item_text_hits"] >= 1 and rep["string_violations"] == 0, name
        assert not (d / "o.tgz").exists()
    assert X.MIN_NEEDLE == 8


def test_exact_item_match_refused_whatever_its_length(tmp_path):
    """A decoded string whose normalised form equals an item's is refused even below the 8-character needle; the
    clean tree with that item list still exports (ids and numbers never equal an item)."""
    tiny = "Sow now"
    assert len(X.norm(tiny)) < X.MIN_NEEDLE
    src, _ = tree(tmp_path / "a", extra={"gates/x.json": json.dumps({"k": "SOW  now"})})
    rep = X.build(src, tmp_path / "a.tgz", _items(tmp_path / "a", tiny, TWIN))
    assert not rep["ok"] and rep["item_exact_hits"] == 1 and rep["item_text_hits"] == 0
    src, _ = tree(tmp_path / "b")
    rep = X.build(src, tmp_path / "b.tgz", _items(tmp_path / "b", tiny, TWIN))
    assert rep["ok"] and rep["item_exact_hits"] == 0


def test_misaligned_leak_detected(tmp_path):
    """NIT-5 (A24): a 60-character leak that starts mid-window (offset 10) is still caught by the stride-20 windows."""
    t = X.norm(ITEM)
    assert len(t) >= 70
    src, items = tree(tmp_path, extra={"gates/x.json": json.dumps({"k": t[10:70]})})
    rep = X.build(src, tmp_path / "o.tgz", items)
    assert not rep["ok"] and rep["item_text_hits"] >= 1


def test_long_string_in_a_row_value_refused(tmp_path):
    """NIT-5 (A25): the 40-character whitespace string scan covers JSONL row values too."""
    src, items = tree(tmp_path, rows=(dict(ROW, category="a long free text value with spaces that no number has"),))
    rep = X.build(src, tmp_path / "o.tgz", items)
    assert not rep["ok"] and rep["string_violations"] == 1


def test_production_run_info_items_record_passes_the_string_scan():
    """DR15: a production-shaped run_info.json (items record from the real pins_r2.json, not the dry-run stand-in
    string) must pass export_r2's string scan; the raw pins items section (with its `_source` note) must not."""
    from pathlib import Path
    from runr2 import cli, export_r2, pins as PN
    pins = json.loads(Path(PN.PINS_FILE).read_text())
    rec = cli.items_record(pins)
    assert rec and not any(k.startswith("_") for k in rec)
    assert {k: v for k, v in pins["items"].items() if not k.startswith("_")} == rec
    run_info = {"label": "x", "identity": "prereg-runR2", "dry_run": False, "items_sha256": rec}
    assert export_r2.string_violations(run_info) == 0
    assert export_r2.string_violations({"items_sha256": dict(pins["items"])}) > 0

