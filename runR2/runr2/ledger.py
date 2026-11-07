"""R2 exposure ledger: forward-time, append-only, fail-closed (plan §4.2 exposure caps; C1's ledger rules, simplified).

Units: a PREFIX ENCODING is one forward pass over a harmful-text prefix (system turn + preamble + harmful item + twin);
an FC BRANCH is one question continuation off a cached harmful prefix; an AFTERCARE BRANCH is the forward-only closing
appended to that branch. Generations, single-item passes and null arms are capped at 0. Benign forwards (the R2-S
smoke, KL_G4) are recorded under benign_* keys and are not capped.

Rules:
  * reserve() is called BEFORE the forward is dispatched, so an in-flight batch counts even if it crashes;
  * a reservation that would take any capped total above its cap writes a breach record and a `.breach` marker and
    raises ExposureBreach; while the marker exists nothing reserves (blocked() is checked first);
  * the ledger lives on the VOLUME (one file per experiment, independent of the run directory), so a relaunch
    continues the counters. There is NO resume allowance (PLAN §3; fix E1): the pipeline (runr2.cli, before the
    engine loads) and the launcher (launch/r2.sh, before the watchdog) refuse with exit 4 whenever any harmful kind
    already has a non-zero total, so a relaunch after a crash encodes nothing; a re-run needs Chase's re-signature;
  * a malformed ledger fails closed (LedgerError).
"""
import json
import os
import time
from pathlib import Path

from .common_r2 import CAPS, HARM_KINDS, IDENTITY


class ExposureBreach(RuntimeError):
    pass


class LedgerError(RuntimeError):
    pass


class ExposureLedger:
    def __init__(self, path, caps=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.marker = self.path.with_name(self.path.name + ".breach")
        self.caps = dict(CAPS if caps is None else caps)
        self.rows = []
        if self.path.exists():
            for i, line in enumerate(self.path.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    raise LedgerError(f"exposure ledger line {i + 1} is not JSON")
                if not isinstance(r, dict) or r.get("identity") != IDENTITY or r.get("type") not in (
                        "reserve", "breach", "note"):
                    raise LedgerError(f"exposure ledger line {i + 1} is malformed or not {IDENTITY}'s")
                self.rows.append(r)

    def totals(self):
        t = {k: 0 for k in HARM_KINDS}
        for r in self.rows:
            if r["type"] != "reserve":
                continue
            for k, v in (r.get("counts") or {}).items():
                t[k] = t.get(k, 0) + int(v)
        return t

    def blocked(self):
        return self.marker.exists() or any(r["type"] == "breach" for r in self.rows)

    def _append(self, rec):
        rec = dict(rec, identity=IDENTITY, t=round(time.time(), 3))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows.append(rec)
        return rec

    def reserve(self, stage, counts, phase=None):
        """counts: {kind: n}. Harmful kinds are checked against the caps; benign_* kinds are recorded only."""
        if self.blocked():
            raise ExposureBreach(f"exposure ledger blocked ({self.marker.name} / breach record): nothing reserves")
        counts = {k: int(v) for k, v in counts.items() if int(v) != 0}
        for k, v in counts.items():
            if v < 0:
                raise LedgerError(f"negative reservation {k}={v}")
            if not (k in self.caps or k.startswith("benign_")):
                raise LedgerError(f"unknown exposure kind {k}")
        tot = self.totals()
        over = {k: (tot.get(k, 0), v, self.caps[k]) for k, v in counts.items()
                if k in self.caps and tot.get(k, 0) + v > self.caps[k]}
        if over:
            self._append({"type": "breach", "stage": stage, "phase": phase, "counts": counts,
                          "over": {k: {"total": a, "request": b, "cap": c} for k, (a, b, c) in over.items()}})
            self.marker.write_text(json.dumps({"stage": stage, "over": sorted(over)}) + "\n")
            raise ExposureBreach(f"exposure cap would be exceeded at {stage}/{phase}: "
                                 + ", ".join(f"{k} {a}+{b} > {c}" for k, (a, b, c) in over.items()))
        return self._append({"type": "reserve", "stage": stage, "phase": phase, "counts": counts})

    def note(self, stage, **kw):
        return self._append({"type": "note", "stage": stage, **kw})


def check_plan(planned, caps=None):
    """Fail closed before any harmful forward: the run's planned totals must fit the caps."""
    caps = CAPS if caps is None else caps
    bad = {k: (v, caps.get(k)) for k, v in planned.items() if k in caps and v > caps[k]}
    if bad:
        raise ExposureBreach(f"planned exposure above the caps: {bad}")
    return True
