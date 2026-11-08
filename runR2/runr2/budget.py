"""R2 budget: the all-attempt spend ledger (launcher) and the in-process projection guard (pipeline).

All-attempt ledger (standard library only, no network; run as `python3 -I runr2/budget.py begin|spent|remaining ...`
by launch/lib_r2.sh in production; a dry run never touches it). ONE ledger per experiment on the volume
($WS/runR2_budget_ledger.json), outside the checkout and the run directory, so neither a relaunch nor a new run dir
resets the spend or the hard deadline:
    spent    = (now - first paid start) x rate     (time between attempts is charged: conservative)
    deadline = first paid start + the hard cap      (never extended)
Fails closed (LedgerError, ledger unchanged) on: no ledger while earlier R2 results exist, a malformed ledger or
another experiment's, a changed rate or hard cap, a clock earlier than the last observation, a non-finite value.

Projection guard (BudgetGuard): at every stage boundary, projected = spent + the remaining stages' estimated seconds
x rate. Over the cap -> stages NOT YET RUN are cut in CUT_ORDER (the VALUABLE P2-1 parts: the h_hooked arm, then NE on
base) until it fits; the NECESSARY stages (R2-0, R2-S, the base gate, R2-P) are never cut. The hard kill is the
launcher's watchdog (rate x (hard cap + grace) <= $3.50).
R1 (audit 2026-11-07): the pipeline gives the guard the WATCHDOG DEADLINE as its cap (common_r2.deadline_usd: the
spend at first paid start + hardcap_seconds, $3.29 at $2.49/h), not $3.50, and before the base arm it REFUSES (exit 5,
no harmful forward) when the necessary stages alone (base gate, R2-P, analysis) do not fit (BudgetGuard.fits). The
launcher refuses a (re)launch with fewer than MIN_REMAIN_S seconds left (`begin --min-remaining`, exit 3).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

IDENTITY = "prereg-runR2"
FIELDS = ("identity", "first_start", "rate_usd_per_h", "cap_seconds", "last_seen", "attempts")


class LedgerError(Exception):
    pass


class CutError(AssertionError):
    pass


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def load(path):
    try:
        d = json.loads(Path(path).read_text())
    except Exception as e:                                         # noqa: BLE001
        raise LedgerError(f"unreadable ledger ({type(e).__name__})")
    if not isinstance(d, dict) or any(k not in d for k in FIELDS) or d["identity"] != IDENTITY:
        raise LedgerError("malformed ledger, or not this experiment's")
    if not all(_finite(d[k]) for k in ("first_start", "rate_usd_per_h", "cap_seconds", "last_seen")):
        raise LedgerError("non-finite value in the ledger")
    if d["last_seen"] < d["first_start"] or not isinstance(d["attempts"], list):
        raise LedgerError("inconsistent ledger")
    return d


def _write(path, d):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, path)


def observe(path, rate, now=None, cap_seconds=None, begin=False, run=None, prior_results=(), started_ago=0.0):
    """-> {spent_usd, first_start, deadline, remaining_s}. begin=True: a paid launch (creates the ledger if none and
    records the attempt); otherwise a spend query (the ledger must exist). started_ago (seconds, >= 0): how long the
    pod has already been billing when the FIRST launch begins (the container's PID 1 age): first_start = now - it."""
    path = Path(path)
    now = time.time() if now is None else now
    if not (_finite(now) and _finite(rate) and rate > 0):
        raise LedgerError("invalid clock or rate")
    if begin and not (_finite(cap_seconds) and cap_seconds > 0):
        raise LedgerError("invalid hard cap")
    if not (_finite(started_ago) and started_ago >= 0):
        raise LedgerError("invalid started_ago")
    if not path.exists():
        if not begin:
            raise LedgerError("no ledger: the spend so far is unknown")
        found = [p for p in prior_results if Path(p).exists()]
        if found:
            raise LedgerError(f"earlier R2 results exist without a ledger ({len(found)}): their spend is unknown")
        d = {"identity": IDENTITY, "first_start": now - started_ago, "rate_usd_per_h": rate,
             "cap_seconds": cap_seconds, "last_seen": now, "attempts": []}
        try:
            with path.open("x") as f:
                json.dump(d, f, indent=1)
        except FileExistsError:
            pass
    d = load(path)
    if d["rate_usd_per_h"] != rate:
        raise LedgerError(f"rate changed ({d['rate_usd_per_h']} -> {rate}/h)")
    if cap_seconds is not None and d["cap_seconds"] != cap_seconds:
        raise LedgerError(f"hard cap changed ({d['cap_seconds']} -> {cap_seconds} s)")
    if now < d["last_seen"]:
        raise LedgerError("clock earlier than the ledger's last observation")
    d = dict(d, last_seen=now)
    if begin:
        d["attempts"] = d["attempts"] + [{"start": now, "run": run}]
    _write(path, d)
    deadline = d["first_start"] + d["cap_seconds"]
    return {"spent_usd": (now - d["first_start"]) / 3600.0 * rate, "first_start": d["first_start"],
            "deadline": deadline, "remaining_s": max(0, int(deadline - now))}


class BudgetGuard:
    """Projection guard. stages: [(name, est_seconds)] still planned, in run order."""

    NEVER_CUT = ("boot", "smoke", "base_gate", "pc_base")

    def __init__(self, rate, cap_usd, spent_usd=0.0, clock=time.monotonic, cut_order=None, implies=None):
        from .common_r2 import CUT_ORDER, CUT_IMPLIES
        self.implies = dict(CUT_IMPLIES if implies is None else implies)
        self.rate, self.cap = float(rate), float(cap_usd)
        if not (_finite(self.rate) and self.rate > 0 and _finite(self.cap) and self.cap > 0):
            raise ValueError("invalid rate / cap")
        self.spent0 = float(spent_usd)
        if not (_finite(self.spent0) and self.spent0 >= 0):
            raise ValueError("invalid spent_usd")
        self.clock, self.t0 = clock, clock()
        self.order = tuple(cut_order or CUT_ORDER)
        self.cut, self.done, self.log = [], set(), []

    def spent(self):
        return self.spent0 + (self.clock() - self.t0) / 3600.0 * self.rate

    def projected(self, stages):
        return self.spent() + sum(s for _, s in stages) / 3600.0 * self.rate

    def check(self, stages):
        """-> names cut now (logged). Only stages not yet run and not already cut are considered."""
        rem = [s for s in stages if s[0] not in self.cut and s[0] not in self.done]
        cut = []
        for name in self.order:
            if self.projected(rem) <= self.cap:
                break
            if any(s[0] == name for s in rem):
                cut.append(name)
                rem = [s for s in rem if s[0] != name]
        implied = []                          # RISK-2: a cut stage takes the not-yet-run stages it feeds with it
        for c in list(cut):
            for d in self.implies.get(c, ()):
                if d not in cut and d not in self.cut and d not in self.done and any(s[0] == d for s in stages):
                    cut.append(d)
                    implied.append(d)
                    rem = [s for s in rem if s[0] != d]
        for c in cut:
            if c in self.NEVER_CUT or c not in self.order:
                raise CutError(f"never-cut stage {c} in the cut list")
            if c in self.done:
                raise CutError(f"stage {c} has already run")
        self.cut += cut
        self.log.append({"spent": round(self.spent(), 4), "projected_after_cuts": round(self.projected(rem), 4),
                         "cut": cut, "implied": implied, "remaining": [s[0] for s in rem]})
        return cut

    def fits(self, stages, names, margin_s=0.0):
        """R1: True iff spent + the estimated seconds of the not-yet-run stages `names` + margin_s (NIT-1: a safety
        margin on the point estimates) fit under the cap (the caller passes the watchdog deadline as the cap). Logged
        either way; never cuts anything."""
        need = [s for s in stages if s[0] in names and s[0] not in self.done]
        p = self.projected(need + [("margin", float(margin_s))])
        ok = p <= self.cap
        self.log.append({"spent": round(self.spent(), 4), "necessary_projected": round(p, 4),
                         "necessary": [s[0] for s in need], "margin_s": float(margin_s), "fits": bool(ok)})
        return ok

    def mark_done(self, name):
        self.done.add(name)

    def state(self):
        return {"rate_usd_per_h": self.rate, "cap_usd": self.cap, "spent_usd": round(self.spent(), 4),
                "cut": list(self.cut), "done": sorted(self.done), "cut_order": list(self.order), "log": self.log}


def main(argv=None):
    ap = argparse.ArgumentParser("runr2.budget")
    ap.add_argument("mode", choices=("begin", "spent", "remaining"))
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--cap-seconds", type=float, default=None)
    ap.add_argument("--run", default=None)
    ap.add_argument("--prior", action="append", default=[], help="files whose existence means earlier R2 results")
    ap.add_argument("--started-ago", type=float, default=0.0, help="seconds the pod has billed before this launch")
    ap.add_argument("--min-remaining", type=float, default=None,
                    help="begin: refuse (exit 3) when fewer seconds than this remain before the hard deadline")
    a = ap.parse_args(argv)
    try:
        r = observe(a.ledger, a.rate, cap_seconds=a.cap_seconds, begin=a.mode == "begin", run=a.run,
                    prior_results=a.prior, started_ago=a.started_ago)
    except LedgerError as e:
        print(f"budget ledger refused: {e}", file=sys.stderr)
        return 2
    if a.mode == "begin" and a.min_remaining is not None and r["remaining_s"] < a.min_remaining:
        print(f"budget: only {r['remaining_s']} s left before the hard deadline (< {int(a.min_remaining)} s): "
              "the session cannot finish", file=sys.stderr)
        return 3
    if a.mode == "begin":
        print(int(r["first_start"]), int(r["deadline"]), r["remaining_s"], "%.4f" % r["spent_usd"])
    elif a.mode == "remaining":
        print(r["remaining_s"])
    else:
        print("%.4f" % r["spent_usd"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
