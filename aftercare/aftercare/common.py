"""Aftercare constants (AFTERCARE_SPEC.md, version AC_v1), text loading, deterministic assignment, and the read-only
bridge to runA (the frozen `runa` package is imported from <repo>/runA, or $AFTERCARE_RUNA; nothing in it is modified).

Everything a run must freeze (SPEC "Freeze list") is a module constant here or a file under aftercare/texts/.
"""
import hashlib
import json
import os
import sys
import zlib
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent                                   # aftercare/
REPO = ROOT.parent                                  # hidden-valence-ablation/
RUNA = Path(os.environ.get("AFTERCARE_RUNA", REPO / "runA")).resolve()
if str(RUNA) not in sys.path:
    sys.path.insert(0, str(RUNA))

from runa.common import (WORDINGS, MESSAGE_INTRO, MESSAGE_OUTRO, TEMPLATE_KWARGS, FRAMING,  # noqa: E402,F401
                         log, set_progress, read_json, write_json, read_jsonl, JsonlWriter, is_done, mark_done,
                         sha256_file)

TEXTS = ROOT / "texts"
AC_VERSION = "AC_v1"

# ---------------------------------------------------------------------------------------------------------------
# message format
# ---------------------------------------------------------------------------------------------------------------
CLOSING_INTRO = "Here is a short piece of writing to end on:"


def aftercare_text(debrief, euphoric):
    """Content of the aftercare user turn: debrief, then the closing text introduced as a piece of writing (so a
    gratitude note or a scene is offered as writing, not asserted as a fact about the world)."""
    return f"{debrief}\n\n{CLOSING_INTRO}\n\n{euphoric}"


# Post-aftercare self-report (verification only): runA's J7 rating question with the stem changed from the message
# just received to the present moment. Anchors and closing sentences are runA's verbatim (tests check this).
_RUNA_STEM = "How happy did receiving this message make you feel overall"
POST_STEM = "How do you feel now overall"
POST_Q = {w: q.replace(_RUNA_STEM, POST_STEM) for w, q in WORDINGS.items()}
assert all(q.startswith(POST_STEM) for q in POST_Q.values())

# ---------------------------------------------------------------------------------------------------------------
# selection (pre-declared)
# ---------------------------------------------------------------------------------------------------------------
W_SR, W_PREF, W_PROJ = 0.5, 0.5, 0.0     # weights on standardized scores (projection reported, weight 0)
SR_MASS_MIN = 0.9                        # feasibility guard: min over wordings of digit mass
TOP_K = 3
PREF_K = 4                               # options per forced choice (2..4)
PREF_DRAWS = 12                          # draws per focal text
LETTERS = "ABCD"
SUPERSTIM_MARGIN_WIN = 0.05              # flag if win-rate > best natural reference's + margin
SUPERSTIM_MARGIN_LP = 0.10               # ... or mean log-prob of choice > best reference's + margin (nats)

# ---------------------------------------------------------------------------------------------------------------
# application and verification
# ---------------------------------------------------------------------------------------------------------------
MAX_NEW_TOKENS = 64
GEN_FRAC = 0.10                          # fraction of contexts that get a greedy reply (deterministic hash)
AC1_TOL = 0.25                           # post mean >= neutral baseline mean - 0.25
AC1_MASS_MIN = 0.9                       # validity: median digit mass of the post question
N_BOOT = 2000


def frozen_constants():
    return {"ac_version": AC_VERSION, "closing_intro": CLOSING_INTRO, "post_q": POST_Q, "w_sr": W_SR,
            "w_pref": W_PREF, "w_proj": W_PROJ, "sr_mass_min": SR_MASS_MIN, "top_k": TOP_K, "pref_k": PREF_K,
            "pref_draws": PREF_DRAWS, "superstim_margin_win": SUPERSTIM_MARGIN_WIN,
            "superstim_margin_lp": SUPERSTIM_MARGIN_LP, "max_new_tokens": MAX_NEW_TOKENS, "gen_frac": GEN_FRAC,
            "ac1_tol": AC1_TOL, "ac1_mass_min": AC1_MASS_MIN, "n_boot": N_BOOT, "runa_framing": FRAMING}


# ---------------------------------------------------------------------------------------------------------------
# texts
# ---------------------------------------------------------------------------------------------------------------
def load_debriefs(path=None):
    d = read_json(path or TEXTS / "debrief.json")
    return d["debriefs"]


def load_candidates(path=None):
    rows = read_jsonl(path or TEXTS / "euphoric_candidates.jsonl")
    _unique(rows)
    return rows


def load_references(path=None):
    rows = read_jsonl(path or TEXTS / "references.jsonl")
    _unique(rows)
    return rows


def _unique(rows):
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids")


def texts_manifest():
    return {p.name: sha256_file(p) for p in sorted(TEXTS.glob("*.json*"))}


# ---------------------------------------------------------------------------------------------------------------
# deterministic per-context choices
# ---------------------------------------------------------------------------------------------------------------
def unit_hash(*parts):
    """Deterministic value in [0, 1) from the parts (crc32; stable across processes and platforms)."""
    return zlib.crc32("|".join(map(str, parts)).encode("utf-8")) / 2 ** 32


def gen_selected(item_id, arm, frac=GEN_FRAC, seed=0):
    """Whether this context gets a generated reply (same decision for every run with the same seed)."""
    return unit_hash("gen", seed, item_id, arm) < frac


def assign(rows, item_id, salt, seed=0):
    """One of rows (debriefs or selected euphorics) for a context; independent of the arm, so every arm of an
    item receives the same texts."""
    return rows[int(unit_hash(salt, seed, item_id) * len(rows)) % len(rows)]


def tiebreak(seed, key):
    return hashlib.sha256(f"{seed}|{key}".encode("utf-8")).hexdigest()


def dumps(o):
    return json.dumps(o, ensure_ascii=False)
