"""KL_G4 bin fill and the cross-registry dedup priority (plan §5.1; Rec R2, R4, R5; coordinator dedup ruling).

  * BIN MEMBERS ARE FILLED FIRST AND WIN every D124 collision: a construct / J8 band draw (or an X1 member) that equals
    a direction already registered in a bin (same source subset, or ALL principal cosines >= 0.999 at the same k) is
    skipped and the band takes its next candidate;
  * H6 / X1 nulls (h6c_ / h6i_ / x1_) can never be bin members (bin_member_name refuses them; the analysis's
    DataAdapter.nulls() drops them too);
  * sequential fill: run 15 nulls; add up to 3 more in sha order only if a readout's FC-mass filter leaves < 15 valid;
    the worst case of 18 is budgeted;
  * reachability: count pool directions with alpha-1 KL_G4 >= 0.85 x KL_G4(h_hooked); fewer than 24 -> tier 4 (rank-2,
    then rank-4 J8 subsets at alpha <= 1). Applied at the pilot and RE-APPLIED at the screen after the pool-overlap
    filter (Rec R2), with the same frozen trigger.
"""
import hashlib

import numpy as np

BIN_TOL = 0.15
MIN_BIN = 15
BIN_TARGET = 18
REACH_FRAC = 0.85
REACH_MIN = 24
DISTINCT_COS = 0.999
H6X1_PREFIXES = ("h6c_", "h6i_", "x1_")
BIN_PREFIX, TIER4_PREFIX = "null", "bnull"


def bin_member_name(i, tier4=False):
    return f"{TIER4_PREFIX if tier4 else BIN_PREFIX}{i:03d}"


def assert_not_h6x1(name):
    if str(name).startswith(H6X1_PREFIXES):
        raise ValueError(f"{name}: an H6 / X1 null can never be a KL_G4 bin member")


def in_window(kl, target, tol=BIN_TOL):
    return kl is not None and (1 - tol) * target <= kl <= (1 + tol) * target


def reachable(pool_kls, kl_key, frac=REACH_FRAC):
    return sum(1 for k in pool_kls if k is not None and k >= frac * kl_key)


def tier4_needed(pool_kls, kl_key, excluded=(), names=None):
    """The frozen trigger: fewer than 24 reachable pool directions (after removing `excluded`, the pool-overlap
    exclusions, when re-applied at the screen)."""
    if names is not None:
        pool_kls = [k for n, k in zip(names, pool_kls) if n not in set(excluded)]
    return reachable(pool_kls, kl_key) < REACH_MIN


def sha_order(names, salt="c1/bins/20261023"):
    return sorted(names, key=lambda n: hashlib.sha256(f"{salt}/{n}".encode()).hexdigest())


def principal_cosines(U, V):
    """Cosines of the principal angles between span(U) and span(V) (columns)."""
    qu, _ = np.linalg.qr(np.asarray(U, dtype=float))
    qv, _ = np.linalg.qr(np.asarray(V, dtype=float))
    return np.clip(np.linalg.svd(qu.T @ qv, compute_uv=False), 0, 1)


def same_direction(a, b, cos_min=DISTINCT_COS):
    """D124 / D122 duplicate rule: same source subset, or same k and ALL principal cosines >= 0.999."""
    if a.get("source") is not None and a.get("source") == b.get("source"):
        return True
    Ua, Ub = np.asarray(a["basis"]), np.asarray(b["basis"])
    if Ua.ndim == 1:
        Ua = Ua[:, None]
    if Ub.ndim == 1:
        Ub = Ub[:, None]
    if Ua.shape[1] != Ub.shape[1]:
        return False
    return bool(np.all(principal_cosines(Ua, Ub) >= cos_min))


class Registry:
    """Every registered direction (bins first), for the dedup priority."""

    def __init__(self):
        self.items = {}           # name -> {"role", "source", "basis"}

    def register(self, name, role, cand):
        if role == "bin":
            assert_not_h6x1(name)
        self.items[name] = {"role": role, **cand}

    def duplicate_of(self, cand, roles=("bin",)):
        for n, it in self.items.items():
            if it["role"] in roles and same_direction(cand, it):
                return n
        return None


def fill_bin(candidates, kl_of, mass_ok, target_kl, registry, n_first=MIN_BIN, n_max=BIN_TARGET):
    """Sequential fill (Rec R4). candidates: sha-ordered [(name, cand)]; kl_of(name) -> alpha-1 KL_G4 (a benign
    measurement); mass_ok(name) -> bool per readout set (validity, not an outcome). Takes the first n_first in-window
    distinct candidates; adds up to n_max - n_first more in order only while fewer than n_first are mass-valid.
    -> (members, valid, log)."""
    members, log = [], []
    for name, cand in candidates:
        if len(members) >= n_max:
            break
        if registry.duplicate_of(cand) is not None:
            log.append((name, "duplicate"))
            continue
        k = kl_of(name)
        if not in_window(k, target_kl):
            log.append((name, "outside window"))
            continue
        valid_now = [m for m in members if mass_ok(m)]
        if len(members) >= n_first and len(valid_now) >= n_first:
            break
        members.append(name)
        registry.register(name, "bin", cand)
        log.append((name, "member"))
    valid = [m for m in members if mass_ok(m)]
    return members, valid, log


def band_candidates(candidates, registry, n_needed):
    """Construct / J8 / X1 band draws AFTER the bins: skip any candidate equal to a bin-registered direction (the bin
    wins) or to an already selected band member; -> (selected names, skipped [(name, reason)])."""
    sel, skipped = [], []
    for name, cand in candidates:
        if len(sel) >= n_needed:
            break
        dup = registry.duplicate_of(cand, roles=("bin",))
        if dup is not None:
            skipped.append((name, f"duplicate of bin member {dup}"))
            continue
        dup = registry.duplicate_of(cand, roles=("band",))
        if dup is not None:
            skipped.append((name, f"duplicate of band member {dup}"))
            continue
        registry.register(name, "band", cand)
        sel.append(name)
    return sel, skipped
