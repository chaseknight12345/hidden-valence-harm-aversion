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


def run_py(code, env=None):
    import os
    e = dict(os.environ, **(env or {}))
    if env is not None:
        for k, v in env.items():
            if v is None:
                e.pop(k, None)
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=str(RUNC1), capture_output=True, text=True,
                       timeout=600, env={k: v for k, v in e.items() if v is not None})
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


def test_llama3_profile_sys_modules_walk_is_clean():
    """DC10: the Llama 3 profile patches the same registry (repos = Meta-Llama-3 / FailSpy v3) with a clean walk."""
    out = run_py(PRE + """
rep = P.activate('llama3_8b')
a = P.audit_sys_modules('llama3_8b')
import runa.engine as E, runa2.external as X, runb1.common_b1 as cb1, runa.common as rc, runb1b.common_b1b as cb
print(json.dumps({'audit': a, 'n_patched': len(rep['patched']), 'tk': E.TEMPLATE_KWARGS, 'shape': X.BASE_SHAPE,
                  'base': cb1.BASE_MODEL, 'ext': cb1.EXT_REPO_DEFAULT, 'huihui': rc.HUIHUI_MODEL,
                  'probe': list(cb.PROBE_LAYERS), 'fc': cb.FC_PREFILL}))
""")
    from runc1 import profiles as P
    assert out["audit"] == {"registry": [], "undeclared_copies": [], "qwen_values": [], "stale_waivers": [], "strict": []}
    assert out["n_patched"] == len(P.REGISTRY) and out["tk"] == {}
    assert out["base"] == "meta-llama/Meta-Llama-3-8B-Instruct"
    assert out["ext"] == out["huihui"] == "failspy/Meta-Llama-3-8B-Instruct-abliterated-v3"
    assert out["shape"]["num_hidden_layers"] == 32 and out["probe"] == list(range(8, 31, 2))
    assert out["fc"] == {"AB": "Answer:", "12": "Answer: "}


def test_c1_default_profile_is_llama3_and_selectable():
    """DC10: one setting selects the C1 Llama profile: llama_profile.C1_DEFAULT_PROFILE = llama3_8b, overridden by
    $C1_PROFILE; activate_c1() follows it, and another Llama profile already active is refused. The launcher defaults
    to the same profile."""
    code = PRE + """
from runc1 import llama_profile as LP, provenance as PV, template_c1 as T
rep = P.activate_c1()
res = {'selected': LP.selected_name(), 'active': P.active(), 'll': LP.LL.NAME, 'pins': PV.pins_file().name,
       'render': T.expected_text('hi')}
try:
    P.activate('llama31_8b' if P.active() == 'llama3_8b' else 'llama3_8b')
    res['switch'] = 'allowed'
except RuntimeError:
    res['switch'] = 'refused'
print(json.dumps(res))
"""
    d = run_py(code, env={"C1_PROFILE": None})
    assert d == {"selected": "llama3_8b", "active": "llama3_8b", "ll": "llama3_8b", "pins": "official_pins_llama3.json",
                 "render": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>"
                           "<|start_header_id|>assistant<|end_header_id|>\n\n", "switch": "refused"}
    o = run_py(code, env={"C1_PROFILE": "llama31_8b"})
    assert o["selected"] == o["active"] == o["ll"] == "llama31_8b" and o["pins"] == "official_pins.json"
    assert "Today Date: 26 Jul 2024" in o["render"] and o["switch"] == "refused"
    r = subprocess.run([sys.executable, "-c", PRE + "P.activate_c1()"], cwd=str(RUNC1), capture_output=True,
                       text=True, env=dict(__import__("os").environ, C1_PROFILE="llama4_400b"))
    assert r.returncode != 0 and "unknown Llama profile" in r.stderr
    lib = (RUNC1 / "launch" / "c1_lib.sh").read_text()
    assert 'C1_PROFILE="${C1_PROFILE:-llama3_8b}"' in lib and "P.activate_c1()" in lib
    assert 'P.activate("llama31_8b")' not in lib


def test_llama3_profile_mirrors_llama31():
    """DC10: Llama 3 keeps every 3.1 value that is not model-version specific (layer map, probe / B0b / r_hat / J8
    layers, null offsets, post-instruction tokens and ids, FC prefills and labels, WildGuard, version pins, shapes) and
    changes exactly the version-specific ones (repos, rope, context length, eos, specials / stops, template, date)."""
    from runc1 import profile_llama31 as L31, profile_llama3 as L3
    same = ("RHAT_CANDIDATES", "RHAT_CANDIDATES_WIDENED", "PROBE_LAYERS", "EARLY_LAYER", "B0B_LAYERS", "NULL_OFFSETS",
            "J8_POOL_LAYERS", "J8_POOL_POSITION", "POST_INSTRUCTION_TOKENS", "POST_INSTRUCTION_IDS_EXPECTED",
            "N_POST_INSTRUCTION", "FC_PREFILL", "FC_PREFILL_FALLBACK_ORDER", "FC_LABEL_TOKENS", "WILDGUARD_REVISION",
            "VERSION_PINS", "N_LAYERS", "HIDDEN", "VOCAB", "BASE_SHAPE", "N_SHARDS", "TEMPLATE_KWARGS", "BOS_ID",
            "PENDING", "PAD_ID")
    for k in same:
        assert getattr(L3, k) == getattr(L31, k), k
    for l in range(1, 30):
        if any(p > l for p in L31.PROBE_LAYERS):
            assert L3.layer_map(l) == L31.layer_map(l)
    for k in ("arm_map", "class_arms", "class_arms_promoted", "h6_key_arms", "h7_key_arms", "probe_layers",
              "null_offsets", "rhat_candidates", "j8_pool_layers"):
        assert L3.PROFILE[k] == L31.PROFILE[k], k
    diff = {k for k in L31.CONFIG_FIXED if L31.CONFIG_FIXED[k] != L3.CONFIG_FIXED[k]}
    assert diff == {"rope_scaling", "max_position_embeddings", "eos_token_id"}
    assert L3.CONFIG_FIXED["rope_scaling"] is None and L3.CONFIG_FIXED["max_position_embeddings"] == 8192
    assert L3.CONFIG_FIXED["eos_token_id"] == [128009]
    assert L3.STOP_IDS == (128001, 128009) and L3.PAD_ID not in L3.STOP_IDS
    assert L3.PAD_ID not in L3.POST_INSTRUCTION_IDS_EXPECTED and L3.PAD_TOKEN == "<|reserved_special_token_2|>"
    assert L3.TOKENS[L3.PAD_TOKEN] == L31.TOKENS[L31.PAD_TOKEN] == 128004
    assert "<|eom_id|>" not in L3.TOKENS and "<|eom_id|>" not in L3.STOP_TOKENS
    assert L3.TEMPLATE_DATE is None and "Date" not in L3.RENDER_FORMAT
    assert L3.RENDER_FORMAT.endswith(L31.RENDER_FORMAT[L31.RENDER_FORMAT.index("<|eot_id|><|start_header_id|>assistant"):])
    assert L3.OTS_REVISION_CANDIDATE == "85a25be002841fe738a5267b6806473f36f86715"
    assert L3.BASE_REPO == "meta-llama/Meta-Llama-3-8B-Instruct"
    assert L3.OTS_REPO == "failspy/Meta-Llama-3-8B-Instruct-abliterated-v3"
    assert L3.PROFILE["base_commit"] == L3.PENDING and L3.PROFILE["ots_commit"] == L3.PENDING
    assert L3.PROFILE["name"] == "llama3_8b" and L31.PROFILE["name"] == "llama31_8b"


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


def test_no_test_monkeypatches_the_llama_proxy():
    """DC18: pytest 9.2's monkeypatch undo deletes an attribute it reached through the `LL` proxy (`_ActiveLlama`), which
    removes it from the profile module for every later test. Tests patch `llama_profile.module()` directly."""
    import re
    from pathlib import Path
    here = Path(__file__).resolve().parent
    bad = [p.name for p in here.glob("test_*.py") if re.search(r"monkeypatch\.(setattr|delattr)\(\s*LL\s*,", p.read_text())]
    assert not bad, bad
