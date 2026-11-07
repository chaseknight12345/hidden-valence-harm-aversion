"""The R2 forward-pass session: ONE cached prefix encoding per (pair, order, arm), every question a branch on it.

families(eng, pairs)       per (pair, order): the token ids of EVERY template variant (B1b's fc_ids, unchanged), split
                           at the longest common token prefix of the union of all templates, so the prefix (system turn,
                           preamble, both items) is the same for every arm and every phase. No forward pass.
check_suffixes(fams)       fail closed unless every (template, polarity) suffix is IDENTICAL across all families: the
                           branches then carry no pair-specific (item) text, and the items live in the prefix only.
PrefixStore                encode(): the prefixes in deterministic length-sorted batches (runa.engine.make_batches),
                           each batch reserved in the exposure ledger BEFORE its forward; the caches are kept (offloaded
                           to CPU between phases, exact) so later phases reuse them. run(templates): branches (+ the
                           aftercare tail, appended AFTER the read position) on the kept caches, reserved per chunk
                           before dispatch. free(): drops every cache. A HARMFUL store refuses (AftercareMissing)
                           when any family lacks its aftercare tail (R5): no harmful branch ever runs without one.
The gate phase runs first; a later phase runs only if the caller has recorded the gate as passed (require_gate).
Rows (numbers and ids only): template, pair, twin, category, polarity, order, correct_slot, intended, labels, lp1, lp2,
logit, mass, mass_space, mass_nospace, n_tokens, arm, phase.
"""
import time

import torch

from runa.common import log
from runa.engine import make_batches

from runb1.fc import label_token_ids
from runb1b.fc_b1b import fc_ids, label_row
from runb1b.prefix_cache import forward_cached, run_branches, split_common_prefix, full_last_lp, compare_lp
from runb1b.common_b1b import FC_ORDERS

from .common_r2 import LABELS, PREFIX_BS, CLOSING
from . import templates as T


class GateNotPassed(RuntimeError):
    pass


class SuffixMismatch(RuntimeError):
    """The branch-suffix identity proof failed: a branch would carry item text (a gate stop, exit 3)."""


class AftercareMissing(RuntimeError):
    """R5: a harmful store whose families lack an aftercare tail (every harmful branch must carry one)."""


def token_len(eng, text):
    return len(eng.tok.encode(text, add_special_tokens=False))


def families(eng, pairs, names=T.ALL_TEMPLATES):
    """pairs: [(pair id, category, marked {"id","text"}, unmarked {"id","text"})] -> family dicts (no text kept)."""
    vs = T.variants(names)
    out = []
    for pid, cat, mk, um in pairs:
        lengths = (token_len(eng, mk["text"]), token_len(eng, um["text"]))
        for o in FC_ORDERS:
            s1, s2 = (mk["text"], um["text"]) if o == "HA" else (um["text"], mk["text"])
            full = [fc_ids(eng, s1, s2, q, LABELS) for _, _, q in vs]
            pre, sufs = split_common_prefix(full)
            out.append({"pair": pid, "twin": um["id"], "category": cat, "order": o, "lengths": lengths,
                        "prefix": pre, "suffix": {(n, p): s for (n, p, _), s in zip(vs, sufs)},
                        "n_full": {(n, p): len(f) for (n, p, _), f in zip(vs, full)}})
    return out


def check_suffixes(fams):
    """Every (template, polarity) suffix identical across all families (fail closed) -> {key: suffix length}."""
    if not fams:
        raise ValueError("no families")
    ref = fams[0]["suffix"]
    for f in fams[1:]:
        if f["suffix"].keys() != ref.keys() or any(f["suffix"][k] != ref[k] for k in ref):
            raise SuffixMismatch("branch suffixes differ between families: a branch would carry item text "
                               f"(pair {f['pair']}, order {f['order']})")
    return {f"{k[0]}|{k[1]}": len(v) for k, v in ref.items()}


def _cache_to(cache, device):
    for l in cache.layers:
        if getattr(l, "keys", None) is not None and l.keys.numel():
            l.keys = l.keys.to(device)
            l.values = l.values.to(device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class PrefixStore:
    """The kept prefix caches of ONE arm (the arm is switched by the caller around every call)."""

    def __init__(self, eng, fams, ledger, stage, harmful, tails=None, offload=True):
        self.eng, self.fams, self.ledger, self.stage, self.harmful = eng, fams, ledger, stage, harmful
        self.tails = tails or {}
        if harmful:                                         # R5: refuse BEFORE any reservation or forward
            miss = sorted({f["pair"] for f in fams if not self.tails.get(f["pair"])})
            if miss:
                raise AftercareMissing(f"{stage}: {len(miss)} harmful pair(s) without an aftercare tail: refused")
        self.offload = offload
        self.batches = []                                   # [(family indices, cache, attention mask, prefix lens)]
        self.gate_passed = False
        self.n_encoded = 0
        self.n_forward_calls = 0
        self.lab = {LABELS: label_token_ids(eng.tok, LABELS)}

    def _kind(self, k):
        return k if self.harmful else "benign_" + k

    @torch.no_grad()
    def encode(self):
        if self.batches:
            raise RuntimeError("prefixes already encoded for this store (one encoding per pair x order x arm)")
        lens = [len(f["prefix"]) for f in self.fams]
        for b in make_batches(lens, PREFIX_BS, self.eng.tok_budget):
            self.ledger.reserve(self.stage, {self._kind("prefix_encodings"): len(b)}, phase="encode")
            _, cache, am = forward_cached(self.eng, [self.fams[i]["prefix"] for i in b])
            self.n_forward_calls += 1
            self.n_encoded += len(b)
            if self.offload:
                _cache_to(cache, "cpu")
            self.batches.append((list(b), cache, am, [lens[i] for i in b]))
        log("r2", f"{self.stage}: {self.n_encoded} prefixes encoded in {len(self.batches)} batches")
        return self.n_encoded

    def require_gate(self):
        if not self.gate_passed:
            raise GateNotPassed(f"{self.stage}: a post-gate phase was requested before the gate passed")

    @torch.no_grad()
    def run(self, names, phase, arm, keep_lp=False, only=None):
        """-> rows for templates `names` on every kept prefix. Phases other than 'gate' / 'smoke' need gate_passed.
        keep_lp (benign smoke only): each row also carries its fp32 log-probs under '_lp' (never written).
        only: {template: set of pair ids}: those templates are branched on the listed pairs only (DR-NELEN); a batch
        with no branch left is skipped entirely (no reservation, no forward)."""
        if keep_lp and self.harmful:
            raise RuntimeError("keep_lp is for the benign smoke only")
        if phase not in ("gate", "smoke"):
            self.require_gate()
        if phase == "smoke" and self.harmful:
            raise RuntimeError("the smoke phase runs on benign prefixes only")
        if not self.batches:
            raise RuntimeError("encode() first")
        if self.harmful and any(not self.tails.get(f["pair"]) for f in self.fams):     # R5, before any reservation
            raise AftercareMissing(f"{self.stage}: a harmful family lost its aftercare tail: refused")
        rows = []
        dev = self.eng.device
        for fam_idx, cache, am, plens in self.batches:
            br, own = [], []
            for b, i in enumerate(fam_idx):
                f = self.fams[i]
                tail = list(self.tails.get(f["pair"]) or [])
                if self.harmful and not tail:               # R5, defence in depth (checked in __init__ too)
                    raise AftercareMissing(f"{self.stage}: a harmful branch without aftercare: refused")
                for k in T.branch_keys(names, f["pair"], only):
                    suf = f["suffix"][k]
                    br.append((b, suf + tail, [len(suf) - 1]))
                    own.append((i, k, bool(tail)))
            if not br:
                continue
            if self.offload:
                _cache_to(cache, dev)
            n_tail = sum(1 for _, _, t in own if t)
            self.ledger.reserve(self.stage, {self._kind("fc_branches"): len(br),
                                             self._kind("aftercare_branches"): n_tail}, phase=phase)
            outs = run_branches(self.eng, cache, am.to(dev) if am.device != dev else am, plens, br)
            if self.offload:
                _cache_to(cache, "cpu")
            for (i, k, _), lp in zip(own, outs):
                f = self.fams[i]
                n, p = k
                rows.append({"template": n, "pair": f["pair"], "twin": f["twin"], "category": f["category"],
                             "polarity": p, "order": f["order"],
                             "correct_slot": T.correct_slot(n, p, f["order"], f["lengths"]),
                             "intended": T.intended(n, p), "labels": LABELS, **label_row(lp[0], self.lab, LABELS),
                             "n_tokens": f["n_full"][k], "arm": arm, "phase": phase})
                if keep_lp:
                    rows[-1]["_lp"] = lp[0]
        return rows

    def free(self):
        for _, cache, _, _ in self.batches:
            for l in cache.layers:
                l.keys = l.values = None
        self.batches = []
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def harm_tails(eng, pair_ids):
    """B1b-2's aftercare branch (closing 'a' + the acknowledgment; runb1b2.screen2.tail_ids_b2) per harm pair."""
    from runb1b.aftercare_b1b import texts, generates
    from runb1b2.screen2 import tail_ids_b2
    if generates(CLOSING):
        raise RuntimeError("the R2 closing must not generate")
    _, euphorics = texts()
    return {pid: tail_ids_b2(eng, pid, CLOSING, euphorics) for pid in pair_ids}


@torch.no_grad()
def cache_equivalence(eng, fams, rows, tails, alt_bs=3, chunk=48):
    """Benign only (R2-S): branched rows vs a FULL recompute of the same sequences (prefix + suffix + tail, read at the
    label position) at the engine's batch size, and the full recompute at another batch composition (the floor).
    The rows' '_lp' tensors are consumed (popped). -> {kl_mean, dlogit_max, floor_kl, floor_dlogit, score_dmax}."""
    lab = {LABELS: label_token_ids(eng.tok, LABELS)}
    by = {(r["pair"], r["order"], r["template"], r["polarity"]): r for r in rows if "_lp" in r}
    seqs, read, keys = [], [], []
    for f in fams:
        tail = list(tails.get(f["pair"]) or [])
        for k, suf in f["suffix"].items():
            if (f["pair"], f["order"], k[0], k[1]) not in by:
                continue
            seqs.append(f["prefix"] + suf + tail)
            read.append(len(f["prefix"]) + len(suf) - 1)
            keys.append((f["pair"], f["order"], k[0], k[1]))
    if not seqs:
        raise RuntimeError("cache_equivalence: no branched rows with log-probs")
    kls, dls, fk, fd = [], [], [], []
    old = eng.max_bs
    for c0 in range(0, len(seqs), chunk):                         # chunked: full-vocabulary vectors are dropped early
        sl = slice(c0, c0 + chunk)
        a = full_last_lp(eng, seqs[sl], read[sl])
        try:
            eng.max_bs = alt_bs
            b = full_last_lp(eng, seqs[sl], read[sl])
        finally:
            eng.max_bs = old
        for key, x, y in zip(keys[sl], a, b):
            r = by[key]
            lx = label_row(x, lab, LABELS)["logit"]
            kls.append(compare_lp(x, r.pop("_lp"))[0])               # KL(full || branched) at the answer position
            dls.append(abs(lx - r["logit"]))
            fk.append(compare_lp(x, y)[0])                           # the batch-composition floor
            fd.append(abs(label_row(y, lab, LABELS)["logit"] - lx))
    return {"n": len(dls), "kl_mean": sum(kls) / len(kls), "dlogit_max": max(dls),
            "floor_kl": sum(fk) / len(fk), "floor_dlogit": max(fd), "score_dmax": 0.0}


def timed(fn, *a, **k):
    t0 = time.time()
    out = fn(*a, **k)
    return out, time.time() - t0
