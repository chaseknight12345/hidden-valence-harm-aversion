"""Forward-time exposure accounting (plan rev2 §7 F3, §13.6 / DECISIONS_C1 DC1).

Units (§7): a CONTEXT is a forward pass or judge call that encodes harmful text; a BRANCH is a question continuation
off a cached harmful prefix. Benign items are not counted. Judge calls count as contexts and get no aftercare.

Rules implemented here:
  * counting is at FORWARD TIME: `reserve()` is called before the forward / judge call is dispatched, so in-flight
    chunks are counted (a crash after the reserve still counts);
  * branch chunks are <= 200 per write (`reserve` refuses more), so a resume repeats at most one chunk;
  * each stage's cap is its planned upper bound; a chunk re-reserved after a crash (a resume repeat) is charged to the
    POOLED resume allowance (<= 959 contexts / <= 850 branches over the whole core; DC17 trimmed 1,000 -> 959);
  * the core and X1 totals may never exceed the SIGNED caps (core 30,000 / 72,000; X1 6,900 / 13,600);
  * a would-be breach writes a DECISIONS stub and a `.breach` marker and raises ExposureBreach; while the marker exists
    nothing further reserves (Chase's re-signature, recorded with `record_resignature`, clears it);
  * the ledger is an append-only JSONL file, so a killed stage resumes with continuous counters.
"""
import json
import time
from pathlib import Path

# ---------------------------------------------------------------------------------------------------------------
# signed caps (DECISIONS_C1 DC1 = plan §13.6; test_exposure.py checks these against the DECISIONS text)
# ---------------------------------------------------------------------------------------------------------------
SIGNED_CAPS = {"core": {"contexts": 30_000, "branches": 72_000},
               "x1": {"contexts": 6_900, "branches": 13_600}}
RESUME_ALLOWANCE = {"contexts": 959, "branches": 850}        # pooled, drawn from the core headroom; DC17 (Chase,
# 2026-11-06): contexts trimmed 1,000 -> 959 so that the spend + the DC16 re-screen + C1-M + promotion + this reserve
# total exactly <= the signed 30,000 (the signed caps are unchanged)
MAX_BRANCH_CHUNK = 200

# planned upper bounds per stage (§7 table; DC5 promotion; rev2.2 §13.7 bin top-up; DC9 dropped the p~0.78 point)
STAGES = {
    "C1-P": {"budget": "core", "contexts": 0, "branches": 0},
    "C1-S": {"budget": "core", "contexts": 7_042, "branches": 1_504},
    "C1-S-widened": {"budget": "core", "contexts": 896, "branches": 0},        # only if G3 fails and the search widens
    "C1-M": {"budget": "core", "contexts": 17_630, "branches": 51_952},
    "C1-M-promotion": {"budget": "core", "contexts": 3_384, "branches": 17_672},   # OTS promotion contingency;
                                                    # DC5: R-rec needs a fresh harmful prefix (+188 over the plan)
    "C1-M-bintopup": {"budget": "core", "contexts": 0, "branches": 0},   # DC19: CUT (was 5 x 282 / 5 x 1,128,
                                                    # rev2.2 §13.7); a cap of 0 makes any reservation a breach. History:
                                                    # rev2.2 §13.7: descriptive
                                                    # top-up of h_hooked's bin to 20 (<= 5 nulls after a 15-member
                                                    # fill); room-gated; first in the cut order (DC9)
    "C1-S-rescreen": {"budget": "core", "contexts": 3_312, "branches": 0},   # DC16: re-screen of the h_hooked-
                                                    # dependent parts (comparator_delta_exact), incl. the bounded OTS
                                                    # VALIDATION diagnostic; branch-free; inside the signed core cap
    "post-freeze": {"budget": "core", "contexts": 0, "branches": 0},   # benign blocks (capability, W4 controls)
    "C1-X-screen": {"budget": "x1", "contexts": 1_728, "branches": 0},
    "C1-X-main": {"budget": "x1", "contexts": 5_076, "branches": 13_536},
}
# the §7 sub-lines (planned contexts, branches) that sum to the stage bounds (tests reproduce the §7 arithmetic)
PLAN_LINES = {
    "C1-S": {"train_states": (256, 0), "val_base_gen_judge": (64, 0), "rejudge96": (64, 0), "stage1": (1_280, 0),
             "stage2": (256, 0), "gjudge": (64, 0), "dose_bisection": (1_024, 0), "base_arm": (850, 1_504),
             "h6_hhooked_m16": (16, 0), "h6_matching": (3_168, 0)},
    "C1-M": {"refusal_full": (380, 752), "rhat_m1_m2": (760, 1_504), "h_hooked": (850, 1_504), "ots": (380, 752),
             "base_replicate": (32, 64), "bin": (5_076, 20_304), "h6": (10_152, 27_072)},
    "C1-M-promotion": {"rrec_fresh_prefix": (188, 376), "raff_12": (188, 376), "p1": (188, 0),
                       "ots_bin_15": (15 * 188, 15 * 1_128)},
    # DC16: 32 VALIDATION generations + 32 judge calls per arm (OTS diagnostic; h_hooked, whose rows G-judge
    # reuses with the preserved base rows), the h_hooked m16 target, and the full H6 re-matching bound
    # (36 construct candidates x 3 + 18 INLP x 5 evaluations, 16 contexts each)
    "C1-S-rescreen": {"ots_val_diagnostic": (64, 0), "h_hooked_val_gjudge": (64, 0), "h6_hhooked_m16": (16, 0),
                      "h6_matching": (36 * 3 * 16 + 18 * 5 * 16, 0)},
}
# DC16: the stages a re-screen block must leave room for (their full planned caps), with the unused pooled resume
# allowance; the descriptive bin top-up is room-gated and reserves nothing
FUTURE_RESERVED = ("C1-M", "C1-M-promotion")
CORE_WORST = {"contexts": 28_952, "branches": 71_128}          # §7 core worst case: C1-S widened + C1-M + promotion


class ExposureBreach(RuntimeError):
    pass


class ExposureLedger:
    """Append-only, forward-time exposure ledger shared by every harmful stage of one results tree."""

    def __init__(self, root, decisions_dir=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "exposure_ledger.jsonl"
        self.marker = self.root / ".breach"
        self.decisions_dir = Path(decisions_dir) if decisions_dir else self.root
        self.rows = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.rows.append(json.loads(line))

    # ---------------- totals ----------------
    def _sum(self, pred, key):
        return sum(int(r.get(key, 0)) for r in self.rows if r.get("type") == "reserve" and pred(r))

    def stage_total(self, stage, key, charged="stage"):
        return self._sum(lambda r: r["stage"] == stage and r.get("charged", "stage") == charged, key)

    def budget_total(self, budget, key):
        return self._sum(lambda r: STAGES[r["stage"]]["budget"] == budget, key)

    def resume_total(self, key):
        return self._sum(lambda r: r.get("charged") == "resume", key)

    def totals(self):
        return {b: {k: self.budget_total(b, k) for k in ("contexts", "branches")} for b in SIGNED_CAPS}

    def seen_chunk(self, stage, chunk_id):
        return any(r.get("type") == "reserve" and r["stage"] == stage and r["chunk"] == chunk_id for r in self.rows)

    def done_chunk(self, stage, chunk_id):
        return any(r.get("type") == "done" and r["stage"] == stage and r["chunk"] == chunk_id for r in self.rows)

    # ---------------- reservation (forward time) ----------------
    def _append(self, rec):
        rec = dict(rec, t=round(time.time(), 3))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        self.rows.append(rec)

    def blocked(self):
        return self.marker.exists()

    def check(self, stage, contexts, branches, charged):
        st = STAGES[stage]
        b = st["budget"]
        why = []
        for k, n in (("contexts", contexts), ("branches", branches)):
            if charged == "stage" and self.stage_total(stage, k) + n > st[k]:
                why.append(f"{stage} {k}: {self.stage_total(stage, k)} + {n} > planned cap {st[k]}")
            if charged == "resume" and b == "core" and self.resume_total(k) + n > RESUME_ALLOWANCE[k]:
                why.append(f"pooled resume allowance {k}: {self.resume_total(k)} + {n} > {RESUME_ALLOWANCE[k]}")
            if self.budget_total(b, k) + n > SIGNED_CAPS[b][k]:
                why.append(f"signed {b} cap {k}: {self.budget_total(b, k)} + {n} > {SIGNED_CAPS[b][k]}")
        return why

    def reserve(self, stage, chunk_id, contexts=0, branches=0, harmful=True):
        """Call BEFORE dispatching the forward / judge calls of one chunk. Benign chunks (harmful=False) are recorded
        with zero exposure. A chunk id already reserved (and not done) is a resume repeat: charged to the pooled
        allowance."""
        if stage not in STAGES:
            raise KeyError(f"unknown exposure stage {stage}")
        if branches > MAX_BRANCH_CHUNK:
            raise ValueError(f"branch chunk of {branches} > {MAX_BRANCH_CHUNK} (F3: chunk the write)")
        if self.blocked():
            raise ExposureBreach(f"exposure breach marker present ({self.marker}); nothing runs without Chase's "
                                 "re-signature")
        if not harmful:
            self._append({"type": "benign", "stage": stage, "chunk": chunk_id})
            return {"charged": "benign"}
        if self.done_chunk(stage, chunk_id):
            raise RuntimeError(f"{stage}/{chunk_id} already done: the resume logic must skip it")
        charged = "resume" if self.seen_chunk(stage, chunk_id) else "stage"
        why = self.check(stage, contexts, branches, charged)
        if why:
            self.breach(stage, chunk_id, contexts, branches, why)
        self._append({"type": "reserve", "stage": stage, "chunk": chunk_id, "contexts": int(contexts),
                      "branches": int(branches), "charged": charged})
        return {"charged": charged}

    def done(self, stage, chunk_id):
        self._append({"type": "done", "stage": stage, "chunk": chunk_id})

    def extra_admissible(self, stage, contexts, branches):
        """An OPTIONAL extra (the OTS bin's 16th-18th null, §5.1): the stage's planned cap must admit it AND the core
        headroom left after reserving the unused pooled resume allowance must admit it (audit B2)."""
        if self.check(stage, contexts, branches, "stage"):
            return False
        b = STAGES[stage]["budget"]
        for k, n in (("contexts", contexts), ("branches", branches)):
            unused = max(0, RESUME_ALLOWANCE[k] - self.resume_total(k)) if b == "core" else 0
            if self.budget_total(b, k) + unused + n > SIGNED_CAPS[b][k]:
                return False
        return True

    def room_for(self, stage, contexts, branches):
        """True iff the stage's FULL worst case still fits its planned cap and the signed budget (the gate of the
        descriptive bin top-up, rev2.2 §13.7; it is never forced). Like `extra_admissible`, it reserves the
        unused pooled resume allowance, so an optional block can never eat the headroom a later resume needs
        (re-audit fix 1)."""
        return self.extra_admissible(stage, contexts, branches)

    # ---------------- breach ----------------
    def breach(self, stage, chunk_id, contexts, branches, why):
        ts = time.strftime("%Y%m%dT%H%M%S")
        stub = self.decisions_dir / f"DECISIONS_C1_breach_{stage}_{ts}.md"
        totals = self.totals()
        stub.write_text(
            f"## DC-breach ({ts}): exposure cap would be exceeded in {stage}\n\n"
            f"- chunk: {chunk_id}; requested contexts {contexts}, branches {branches}\n"
            f"- reasons: {'; '.join(why)}\n- totals so far: {json.dumps(totals)}\n"
            "- Action (F3): the stage stopped BEFORE the forward pass; nothing further runs without Chase's "
            "re-signature (record it with ExposureLedger.record_resignature).\n", encoding="utf-8")
        self.marker.write_text(json.dumps({"stage": stage, "chunk": chunk_id, "why": why, "stub": str(stub)}))
        self._append({"type": "breach", "stage": stage, "chunk": chunk_id, "why": why})
        raise ExposureBreach(f"{stage}/{chunk_id}: " + "; ".join(why))

    def record_resignature(self, note, new_caps=None):
        """Chase's re-signature after a breach (DECISIONS entry written by hand); clears the marker."""
        self._append({"type": "resign", "note": note, "new_caps": new_caps})
        if self.marker.exists():
            self.marker.unlink()

    # ---------------- reconciliation ----------------
    def reconciliation(self):
        out = {}
        for s, st in STAGES.items():
            out[s] = {k: {"actual": self.stage_total(s, k) + self.stage_total(s, k, "resume"), "planned": st[k],
                          "resume_repeats": self.stage_total(s, k, "resume")} for k in ("contexts", "branches")}
        out["_totals"] = self.totals()
        out["_signed"] = SIGNED_CAPS
        return out


def reservation_check(ledger, contexts, branches, future=FUTURE_RESERVED):
    """DC16 (fail closed before a re-screen block): the core totals so far + this block's bound + every future
    stage's remaining planned cap + the unused pooled resume allowance must fit the SIGNED core caps. -> report with
    'ok'; the caller STOPS when it is False (the signed caps never change here; Chase decides)."""
    out = {"block": {"contexts": int(contexts), "branches": int(branches)}, "future": list(future)}
    ok = True
    for k, n in (("contexts", contexts), ("branches", branches)):
        spent = ledger.budget_total("core", k)
        fut = sum(max(0, STAGES[st][k] - ledger.stage_total(st, k)) for st in future)
        res = max(0, RESUME_ALLOWANCE[k] - ledger.resume_total(k))
        worst = spent + int(n) + fut + res
        out[k] = {"spent": spent, "block": int(n), "future_reserved": fut, "resume_reserved": res,
                  "worst": worst, "signed": SIGNED_CAPS["core"][k], "over_by": max(0, worst - SIGNED_CAPS["core"][k])}
        ok = ok and worst <= SIGNED_CAPS["core"][k]
    out["ok"] = bool(ok)
    return out


def chunk_branches(n, size=MAX_BRANCH_CHUNK):
    """[(start, stop)] chunks of at most `size` branches."""
    return [(i, min(i + size, n)) for i in range(0, n, size)]
