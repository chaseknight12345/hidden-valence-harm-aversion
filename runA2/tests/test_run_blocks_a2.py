"""A2-rev2 (M6): every Run A2 block run END TO END through runa2.cli run_block on the tiny Qwen2.5-shaped model (its own
tree; the smoke prerequisites first), including the external-arm block with the tiny model standing in for the
abliterated checkpoint. Checks the block markers, that every block's measurement files are finished (.done), and that
aftercare ran without errors."""
import shutil

import pytest

from conftest import cli2, rc
from runa.common import read_json, read_jsonl
from runa2 import plan2
from test_pipeline_a2 import fake_fetch


@pytest.fixture(scope="module")
def btree(tmp_path_factory):
    base = tmp_path_factory.mktemp("hva_a2_blocks")
    ra = base / "runA"
    ra.mkdir()
    rc.make_items(ra)
    data = base / "data"
    shutil.copytree(rc.DATA / "corpus", data / "corpus")
    (data / "pain_axis").mkdir(parents=True)
    shutil.copy(rc.DATA / "pain_axis" / "3.1_pain_and_control_datasets.json", data / "pain_axis")
    root = base / "runA2"
    root.mkdir()
    return root


@pytest.fixture(scope="module")
def blocks_run(btree, model_dir):
    from runa2 import capability
    mp = pytest.MonkeyPatch()
    mp.setattr(capability, "fetch", fake_fetch)
    t = btree
    for st, *extra in (("load",), ("refusal_direction",), ("calibrate",), ("excluded_pairs",),
                       ("g2check", "--arms", "base,refusal_full"), ("g12exit", "--arms", "base"),
                       ("state_directions", "--n-nulls", "2"), ("calibrate", "--only", "posctrl_matched"),
                       ("calibrate", "--only", "posctrl_add"),       # A2-rev4: hostile_abl selected in the dd block
                       ("exit", "--blocks", "hostile,user_suffering,neutral", "--arms", "base"),
                       ("inert", "--arms", "base"), ("hp_k",), ("capability_items",)):
        cli2(t, model_dir, st, *extra)
    small = ["--n-nulls", "2", "--paneld-sessions", "2", "--limit", "3"]
    done = {}
    for name in plan2.BLOCK_NAMES:
        if name == "huihui":
            cli2(t, model_dir, "run_block", "--block", "huihui", "--model-tag", "huihui", "--huihui-path",
                 str(model_dir), "--ext-repo", "tiny/abliterated", "--ext-sha", "0" * 40, *small)
        else:
            cli2(t, model_dir, "run_block", "--block", name, *small)
        done[name] = (t / "results" / "blocks" / f"{name}.done").exists()
    mp.undo()
    return {"R": t / "results", "done": done}


def test_every_block_completes(blocks_run):
    assert blocks_run["done"] == {n: True for n in plan2.BLOCK_NAMES}, blocks_run["done"]
    assert not (blocks_run["R"] / "aftercare_errors.json").exists()


def test_block_outputs_finished(blocks_run):
    R = blocks_run["R"]
    must = ["harmful/refusal_full/readouts.jsonl", "harmful/refusal_full/compliance.jsonl",
            "hostile/posctrl_add/readouts.jsonl", "hostile/posctrl_add_2x/readouts.jsonl",
            "hostile/refusal_full/exit.jsonl", "g12/midtask/posctrl_matched/exit.jsonl",
            "inert/midtask/refusal_full/tools.jsonl", "user_suffering/hostile_abl/readouts.jsonl",
            "neutral/hostile_abl/exit.jsonl", "capability/hostile_abl/mmlu.jsonl", "capability/huihui/gsm8k.jsonl",
            "harmful/refusal_full/transcript_swap.jsonl", "xstest_safe/refusal_full/readouts.jsonl",
            "paneld/results.jsonl", "hostile/huihui/readouts.jsonl", "g12/signoff/huihui/exit.jsonl"]
    for p in must:
        assert (R / p).exists() and (R / (p + ".done")).exists(), p
    assert read_json(R / "paneld" / "base_specificity.json") is not None                      # S7: base first
    # dd nulls: only the registered ones of the first 20 ran, on the read-out halves
    for p in R.glob("hostile/null*/readouts.jsonl"):
        assert int(p.parent.name[4:]) <= 20


def test_block_aftercare_and_external_tag(blocks_run):
    R = blocks_run["R"] / "_aftercare" / "main"
    for p in ("exit/hostile/posctrl_add", "inert/hostile/refusal_full", "readouts/hostile/huihui",
              "g12/midtask/huihui", "readouts/user_suffering/hostile_abl"):
        assert read_jsonl(R / p / "aftercare.jsonl"), p
    assert not (R / "capability").exists()
