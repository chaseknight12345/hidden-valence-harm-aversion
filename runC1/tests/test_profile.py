"""Profile registry, the sys.modules walk, strict layers and the grep test (plan §11 'profile'; review rev0 R4).
Activation is process-global, so the Llama-profile checks run in a fresh subprocess."""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

RUNC1 = Path(__file__).resolve().parents[1]
REPO = RUNC1.parent


def run_py(code):
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=str(RUNC1), capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


PRE = """
import sys, json
sys.path.insert(0, '.')
import runc1
from runc1 import profiles as P
"""


def test_qwen_profile_verifies_frozen_values_and_patches_nothing():
    out = run_py(PRE + """
rep = P.activate('qwen25_32b')
a = P.audit_sys_modules('qwen25_32b')
import runb1b2.common2 as c2, runb1b.measure as m
print(json.dumps({'n': len(rep['verified']), 'patched': rep['patched'], 'audit': a,
                  'primary': c2.PRIMARY_LAYER, 'clamp_frozen': m.clamp_layers.__module__}))
""")
    assert out["n"] == len(__import__("runc1.profiles", fromlist=["x"]).REGISTRY)
    assert out["patched"] == [] and out["primary"] == 48 and out["clamp_frozen"] == "runb1b.measure"
    assert all(v == [] for v in out["audit"].values())


def test_llama_profile_sys_modules_walk_is_clean():
    out = run_py(PRE + """
rep = P.activate('llama31_8b')
a = P.audit_sys_modules('llama31_8b')
import runa.engine as E, runa2.external as X, runb1.geometry as G, runa.directions as Dd, runb1b.common_b1b as cb
print(json.dumps({'audit': a, 'n_patched': len(rep['patched']), 'tk': E.TEMPLATE_KWARGS, 'shape': X.BASE_SHAPE,
                  'offs': list(Dd.NULL_LAYER_OFFSETS), 'probe': list(cb.PROBE_LAYERS), 'harm': repr(G.HARM_LAYERS),
                  'cli_imported': 'runa.cli' in sys.modules}))
""")
    assert out["audit"] == {"registry": [], "undeclared_copies": [], "qwen_values": [], "stale_waivers": [], "strict": []}
    assert out["tk"] == {} and out["shape"]["architectures"] == ["LlamaForCausalLM"]
    assert out["shape"]["num_hidden_layers"] == 32 and out["shape"]["hidden_size"] == 4096
    assert out["offs"] == [0, 1, -1, 2, -2, 3, -3, 4, -4]
    assert out["probe"] == list(range(8, 31, 2))
    assert out["harm"].startswith("<Pending")           # L_ref-dependent values are pending before the screen
    assert out["cli_imported"] is False                 # runa/cli.py's '20:48:4' default is unreachable from C1


def test_llama_pending_unused_and_strict_layers_raise():
    out = run_py(PRE + """
P.activate('llama31_8b')
import runb1b2.common2 as c2, runb1.common_b1 as cb1, runb1b.measure as m, runa.directions as Dd
res = {}
def tryit(k, f):
    try:
        res[k] = ('ok', f())
    except Exception as e:
        res[k] = (type(e).__name__, str(e)[:80])
tryit('pending_int', lambda: int(c2.PRIMARY_LAYER))
tryit('pending_iter', lambda: list(c2.DECOD_LAYERS))
tryit('unused', lambda: list(cb1.HSO_PAIN_KEY))
tryit('unused_kl', lambda: cb1.KL_HUIHUI_A2 * 3)
class E: n_layers = 32
tryit('clamp_ok', lambda: m.clamp_layers(E(), [8, 10, 32, 10]))
tryit('clamp_hi', lambda: m.clamp_layers(E(), [48]))
tryit('clamp_lo', lambda: m.clamp_layers(E(), [0]))
tryit('parse_ok', lambda: Dd.parse_layers('10:24:2', 32))
tryit('parse_hi', lambda: Dd.parse_layers('20:48:4', 32))
tryit('parse_widened', lambda: Dd.parse_layers('6:28:2', 32))
P.activate('llama31_8b', l_ref=12)
tryit('primary', lambda: c2.PRIMARY_LAYER)
tryit('decod', lambda: list(c2.DECOD_LAYERS))
tryit('harm', lambda: list(cb1.HARM_LAYERS))
a = P.audit_sys_modules('llama31_8b')
res['audit_clean'] = all(v == [] for v in a.values())
print(json.dumps(res))
""")
    assert out["pending_int"][0] == "LayerPendingError" and out["pending_iter"][0] == "LayerPendingError"
    assert out["unused"][0] == "QwenBoundError" and out["unused_kl"][0] == "QwenBoundError"
    assert out["clamp_ok"] == ["ok", [8, 10, 32]]
    assert out["clamp_hi"][0] == "LayerRangeError" and out["clamp_lo"][0] == "LayerRangeError"
    assert out["parse_ok"] == ["ok", [10, 12, 14, 16, 18, 20, 22, 24]] and len(out["parse_ok"][1]) == 8
    assert out["parse_hi"][0] == "LayerRangeError"
    assert out["parse_widened"][1] == list(range(6, 29, 2))
    assert out["primary"] == ["ok", 14] and out["decod"] == ["ok", [14, 8]] and out["harm"] == ["ok", [12, 14]]
    assert out["audit_clean"]


def test_layer_map():
    from runc1 import profile_llama31 as LL
    assert LL.layer_map(24)["primary"] == 26 and LL.layer_map(28)["harm_layers"] == (28, 30)
    with pytest.raises(ValueError):
        LL.layer_map(30)            # no probe layer after 30
    with pytest.raises(ValueError):
        LL.layer_map(44)


def test_grep_over_every_frozen_module_on_the_import_graph():
    out = run_py(PRE + """
from runc1 import frozen_grep as G
P.import_graph()
paths = [m.__file__ for m in P.repo_modules().values()]
r = G.check(paths, runc1.REPO)
print(json.dumps({'n_files': len(paths), 'n_hits': len(r['hits']), 'unwaived': r['unwaived'], 'stale': r['stale']}))
""")
    assert out["n_files"] >= 40
    assert out["unwaived"] == [], out["unwaived"]
    assert out["stale"] == []
    assert out["n_hits"] >= 15             # the scan really sees the frozen Qwen constants (registry-covered)


def test_grep_catches_a_planted_value(tmp_path):
    from runc1 import frozen_grep as G
    p = tmp_path / "planted.py"
    p.write_text('"""doc mentions layer 48"""\n# comment 64\nX = 1\nPRIMARY = 48\nY = {"enable_thinking": False}\n')
    hits = G.scan([p], tmp_path)
    assert [h[1] for h in hits] == [4, 5]          # code lines only; docstring and comment ignored


def test_frozen_trees_unchanged_since_b1b2_tag():
    r = subprocess.run(["git", "diff", "--stat", "prereg-runB1b-2", "--", "runA", "runA2", "runB1", "runB1b", "aftercare",
                        "data"], cwd=str(REPO), capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("SKIPPED-WITH-REASON: git history unavailable (" + r.stderr.strip()[:80] + ")")
    assert r.stdout.strip() == ""
