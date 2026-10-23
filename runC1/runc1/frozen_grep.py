"""The grep test over every frozen module on C1's import graph (plan §11 'profile'; review rev0 R4.4).

Hard-coded Qwen values in CODE (comments and docstrings are stripped with tokenize / ast) are searched for: the 64
layers, D 5120, vocab 152064, layers 44 / 48, the r_hat candidate spec 20:48:4 (and A2's 20:56:4), the Qwen template
kwargs, the +-8 null offsets, the layer ranges starting at 16, and the Qwen2 shape check. Every hit must be waived
below with its reason; the categories are
  registry   the value is a module constant patched by profiles.activate() (REGISTRY), so C1 never sees it;
  quantity   the number is not model-bound (a token budget, a pair count, a hash length, a chunk size);
  offpath    Qwen-only code that C1 never calls (asserted by tests/test_profile.py where it matters);
A hit without a waiver, or a waiver that no longer matches a hit (stale), fails the test.
"""
import ast
import io
import re
import tokenize
from pathlib import Path

PATTERN = re.compile(r"\b(44|48|64|5120|152064|27648)\b|20:48:4|20:56:4|enable_thinking|preserve_thinking|"
                     r"Qwen2ForCausalLM|NULL_LAYER_OFFSETS\s*=|range\(16\s*,")

# (relative path, stripped code line) -> (category, reason)
WAIVERS = {
    ("runA/runa/adapters.py", 'QWEN38_TEMPLATE_KWARGS = {"enable_thinking": False, "preserve_thinking": True}'):
        ("registry", "runa.adapters.QWEN38_TEMPLATE_KWARGS"),
    ("runA/runa/common.py", 'TEMPLATE_KWARGS = {"enable_thinking": False, "preserve_thinking": True}'):
        ("registry", "runa.common.TEMPLATE_KWARGS (+ copies in runa.engine, aftercare.common, aftercare.apply)"),
    ("runA/runa/common.py", "NULL_LAYER_OFFSETS = (0, 2, -2, 4, -4, 6, -6, 8, -8)"):
        ("registry", "runa.common / runa.directions NULL_LAYER_OFFSETS"),
    ("runA/runa/common.py", 'if not (isinstance(want, str) and len(want) == 64 and name.endswith((".jsonl", ".json"))):'):
        ("quantity", "sha256 hex length"),
    ("runA/runa/engine.py", "def __init__(self, model, tok, max_bs=32, tok_budget=32768, gen_bs=64):"):
        ("quantity", "generation batch size"),
    ("runA2/runa2/capability.py", "def score_gsm8k(eng, items, arm, max_new=CAP_GSM8K_TOKENS, chunk=64):"):
        ("quantity", "GSM8K batch chunk"),
    ("runA2/runa2/common2.py", 'HSEL_LAYERS = "20:56:4"'):
        ("registry", "runa2.common2.HSEL_LAYERS (poisoned: A2's hostile selection is not in C1)"),
    ("runA2/runa2/external.py",
     'BASE_SHAPE = {"architectures": ["Qwen2ForCausalLM"], "num_hidden_layers": 64, "hidden_size": 5120, "vocab_size": 152064}'):
        ("registry", "runa2.external.BASE_SHAPE (replaced by the profile's LlamaForCausalLM shape)"),
    ("runB1/runb1/common_b1.py", "HARM_LAYERS = (44, 48)"):
        ("registry", "runb1.common_b1 / calibrate_b1 / geometry HARM_LAYERS"),
    ("runB1/runb1/fc.py", "ref, chunk = {}, 64"): ("quantity", "FC reference batch chunk"),
    ("runB1b/runb1b/common_b1b.py", "GCTRL_N_MIN = 48"): ("quantity", "H4 control-pair count (H4 not in C1)"),
    ("runB1b/runb1b/common_b1b.py", "CTRL_TARGET, CTRL_CALIPER, CTRL_KEEP_MIN = 48, 1.0, 40"):
        ("quantity", "H4 control-set size (H4 not in C1)"),
    ("runB1b/runb1b/common_b1b.py", "AC_GEN_TOKENS_C = 64"): ("quantity", "aftercare (c) generation tokens"),
    ("runB1b/runb1b/common_b1b.py", "B0B_LAYERS = tuple(range(16, 57, 4))"): ("registry", "runb1b.common_b1b.B0B_LAYERS"),
    ("runB1b/runb1b/common_b1b.py", "PROBE_LAYERS = tuple(range(16, 61, 4))"):
        ("registry", "PROBE_LAYERS (common_b1b, screen, common2, screen2) and common2.B1B_PROBE_LAYERS"),
    ("runB1b/runb1b/common_b1b.py", "L_REF = 44"): ("registry", "runb1b.common_b1b.L_REF"),
    ("runB1b/runb1b2/common2.py", "PRIMARY_LAYER = 48"):
        ("registry", "PRIMARY_LAYER (common2, screen2); INLP_LAYER, NULL_PROBE_LAYERS, DECOD_LAYERS derive from it"),
    ("aftercare/aftercare/common.py", "MAX_NEW_TOKENS = 64"): ("quantity", "aftercare generation tokens"),
    ("runB1/analysis/prereg_analysis_b1.py", 'pain_usable = usable.get("48", usable.get(48))'):
        ("offpath", "B1's H-SO pain cell (prereg_analysis_b1.hso); C1 imports only null_test / holm / helpers"),
}


def code_lines(src):
    """{lineno: stripped line} for lines that hold code tokens other than comments and docstrings."""
    doc = set()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                body = getattr(node, "body", [])
                if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                        and isinstance(body[0].value.value, str):
                    doc.update(range(body[0].lineno, body[0].end_lineno + 1))
    lines = src.splitlines()
    keep = {}
    toks = tokenize.generate_tokens(io.StringIO(src).readline)
    code_text = {}
    for t in toks:
        if t.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                      tokenize.ENCODING, tokenize.ENDMARKER):
            continue
        for ln in range(t.start[0], t.end[0] + 1):
            if ln not in doc:
                code_text.setdefault(ln, []).append(t.string)
    for ln in code_text:
        raw = lines[ln - 1]
        # drop a trailing comment from the reported line
        try:
            stripped = raw.split("  #")[0].strip() if "#" in raw else raw.strip()
        except Exception:
            stripped = raw.strip()
        keep[ln] = (stripped, " ".join(code_text[ln]))
    return keep


def scan(paths, repo):
    """-> [(relpath, lineno, stripped line)] code hits of PATTERN."""
    hits = []
    for p in sorted(set(Path(x) for x in paths)):
        src = p.read_text(encoding="utf-8")
        for ln, (line, code) in sorted(code_lines(src).items()):
            if PATTERN.search(line) or PATTERN.search(code):
                hits.append((str(p.relative_to(repo)), ln, line))
    return hits


def check(paths, repo):
    """-> {'unwaived': [...], 'stale': [...], 'hits': [...]}"""
    hits = scan(paths, repo)
    keys = {(rel, line) for rel, _, line in hits}
    files = {str(Path(p).relative_to(repo)) for p in paths}
    unwaived = [h for h in hits if (h[0], h[2]) not in WAIVERS]
    stale = sorted(k for k in WAIVERS if k[0] in files and k not in keys)
    return {"unwaived": unwaived, "stale": stale, "hits": hits}
