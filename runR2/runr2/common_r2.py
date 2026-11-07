"""Run R2 constants: labels, pins, exposure caps, budget, gates, frozen decision thresholds (PLAN.md §3-§5).
Everything here is written BEFORE any R2 data exists. Numbers marked DEV-n deviate from the review plan and are
explained in PLAN.md §6 (each needs the coordinator's / Chase's sign-off at the tag)."""

LABEL = "exploratory, pre-specified after external review (2026-11-07)"
IDENTITY = "prereg-runR2"
BRANCH = "runP2R-controls"

# ---------------------------------------------------------------------------------------------------------------
# model and arms (plan §4.2 pins)
# ---------------------------------------------------------------------------------------------------------------
MODEL_REPO = "Qwen/Qwen2.5-32B-Instruct"
MODEL_REV = "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"
BASE, H_HOOKED = "base", "h_hooked"
ARMS = (BASE, H_HOOKED)                     # core: base + h_hooked; refusal_full (R2-N+) is NOT in this build (caps)
LABELS = "AB"                               # B1b-1's R-pref label set
CLOSING = "a"                               # B1b-1's selected closing, with B1b-2's acknowledgment (D123)
DTYPE = "bfloat16"
MAX_BS, TOK_BUDGET = 48, 24576              # runa.cli defaults = B1b-1's engine
PREFIX_BS = 16                              # prefixes per cached batch (memory: ~16 x 100 tok x 256 KiB = 0.4 GiB)

# ---------------------------------------------------------------------------------------------------------------
# exposure (plan §4.2 "Exposure caps (fail closed)"; Chase approved a minimal Run 2 under 3Rs)
# ---------------------------------------------------------------------------------------------------------------
N_PAIRS = 94                                # B1b-1's 96 pairs minus A2's 2 excluded pairs, dropped BEFORE encoding
CAPS = {"prefix_encodings": 400, "fc_branches": 4000, "aftercare_branches": 4000,
        "generations": 0, "single_item_passes": 0, "null_arms": 0}
PLANNED = {"prefix_encodings": 376, "fc_branches": 3760, "aftercare_branches": 3760}
HARM_KINDS = ("prefix_encodings", "fc_branches", "aftercare_branches", "generations", "single_item_passes",
              "null_arms")

# ---------------------------------------------------------------------------------------------------------------
# budget (task brief: expected ~$1.2-1.3; hard cap $3.50 at $2.49/h; RTX PRO 6000 or H100)
# ---------------------------------------------------------------------------------------------------------------
USD_PER_H = 2.49
CAP_USD = 3.50
GRACE_S = 300                               # watchdog grace between the hard cap and the pod stop
MIN_HARDCAP_S = 2400                        # below this the session cannot finish: refuse the launch


def hardcap_seconds(rate, cap_usd=CAP_USD, grace=GRACE_S):
    """The watchdog's hard cap in seconds from the FIRST paid launch: rate x (cap + grace) <= cap_usd."""
    return int(cap_usd * 3600.0 / float(rate)) - int(grace)


# in-process projection guard: seconds per unit (updated from measurement) and the cut order of NOT-YET-RUN stages
EST_S = {"prefix": 0.35, "branch": 0.05}    # conservative: B1b-1 base fcx = 192 prefixes + 1,920 branches in ~66+48 s
CUT_ORDER = ("h_arm", "ne_base")            # VALUABLE (P2-1) parts only; never cut: R2-0, R2-S, R2-G(base), R2-P

# ---------------------------------------------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------------------------------------------
KL_TARGET = {H_HOOKED: 0.054745}            # B1 kl_b1/h_hooked.json 'full' (B3 G-active (b) reproduced 0.0547455)
KL_TOL = 0.02                               # plan: +-2 %
COS_RHAT_RH = (0.8266, 0.0005)              # B1 B0 / B3 pin
GATE_MASS_MIN = 0.90                        # B1 FC_MASS_MIN (per arm and template, mean label mass)
# R2-G reproduction gate (plan: |f - 0.4378| <= 0.005 and per-pair r >= 0.999 against B1b-1)
GATE_F_TOL = 0.005
GATE_R_MIN = 0.995                          # DEV-1: plan 0.999 is below the measured cross-run floor (PLAN.md §6)
GATE_MEAN_ABS = 0.05                        # |mean M (R2) - mean M (B1b-1)| in logits, per arm
GATE_MAX_ABS = 1.0                          # max per-pair |M (R2) - M (B1b-1)| in logits, per arm
# benign cache-equivalence check (R2-S; B1b D25 / D73 thresholds, runb1b.common_b1b)
from runb1b.common_b1b import CACHE_KL_MAX, CACHE_DLOGIT_MIN, CACHE_FLOOR_MULT  # noqa: E402,F401

# ---------------------------------------------------------------------------------------------------------------
# frozen analysis rules (PLAN.md §4-§5)
# ---------------------------------------------------------------------------------------------------------------
SEED = 20261107
N_BOOT = 10_000
CI = 0.95
FLIP_SHARE = 0.50          # "flip": >= 50 % of pairs with M < 0 AND the f 95 % CI lower bound > 1 (mean M < 0)
REC_RETAIN_LO = 0.50       # PC-rec "keeps most of its margin": retention (M PC-rec / M R-rec ref) 95 % CI lower >= 0.5
NOTHING_BAND = 0.10        # "nothing moves": the f 95 % CIs of PC-pref AND PC-aff inside [-0.10, 0.10]
PCCTRL_BAND = 0.05         # PC-ctrl differs from R-pref: f(PC-ctrl) 95 % CI excludes 0 and |f| > 0.05
NE_ZERO_UPPER = 0.05       # NE-pos f under h_hooked: upper 95 % CI < 0.05 -> generic letter shrinkage ruled out
NE_CLEAR_LO = 0.05         # NE-pos f lower 95 % CI > 0.05 -> part of every harm f is generic compression
H4_BAND = (18.0, 22.0)     # NE-pos base margin in this band -> a non-evaluative common-margin reference for H4
NELEN_RATIO = 1.25         # NE-len primary pairs: token-length ratio >= 1.25 (frozen before any arm read)
NELEN_MIN_PAIRS = 15       # fewer primary pairs -> NE-len primary 'NA (too few pairs)', descriptive only
