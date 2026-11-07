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
