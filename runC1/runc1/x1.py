"""C1-X: the gated W3 follow-up (plan §5.3, §7, §10; F4, F5).

Gate (decisions_c1.x1_gate): core INLP R-aff band state in {inside, between} AND the core capped stratum thin or
missing; otherwise X1 is cut and spends nothing. The screen takes INLP candidates in frozen seed order (i19 ... i54),
each with the core INLP's per-candidate limit of harmful evaluations (3, or 5 if the h6_match replay required it),
until 18 distinct members pass BOTH conditions (matched on m16 content KL +-20 %, and screen KL_G4 <= 1.3 x
KL_G4(h_hooked)) or 1,728 harmful contexts are spent, whichever comes first. Fewer than 15 members -> the main run is
cut (screen exposure disclosed). X1 nulls are named x1_NN and can never enter a KL_G4 bin.
"""
import json

X1_CANDIDATES = tuple(f"i{k:02d}" for k in range(19, 55))
X1_SCREEN_BUDGET = 1_728
X1_TARGET = 18
X1_MIN = 15
M16_CONTEXTS_PER_EVAL = 16


def x1_name(i):
    return f"x1_{i:02d}"


def run_screen(match_fn, evals_limit, ledger=None, stage="C1-X-screen", budget=X1_SCREEN_BUDGET,
               candidates=X1_CANDIDATES, target=X1_TARGET):
    """match_fn(candidate, eval_index) -> {'matched': bool, 'capped': bool, 'done': bool}: ONE harmful m16 evaluation
    (16 contexts). The loop stops at `target` members or when the next evaluation would exceed `budget`.
    -> {'members', 'spent', 'stopped', 'log'}."""
    members, spent, log = [], 0, []
    for c in candidates:
        if len(members) >= target:
            return {"members": members, "spent": spent, "stopped": "target reached", "log": log}
        res = None
        for e in range(evals_limit):
            if spent + M16_CONTEXTS_PER_EVAL > budget:
                return {"members": members, "spent": spent, "stopped": "budget spent", "log": log}
            if ledger is not None:
                ledger.reserve(stage, f"{c}/e{e}", contexts=M16_CONTEXTS_PER_EVAL)
            spent += M16_CONTEXTS_PER_EVAL
            res = match_fn(c, e)
            if ledger is not None:
                ledger.done(stage, f"{c}/e{e}")
            if res.get("done") or res.get("matched"):
                break
        ok = bool(res and res.get("matched") and res.get("capped"))
        log.append((c, "member" if ok else "failed"))
        if ok:
            members.append(c)
    return {"members": members, "spent": spent, "stopped": "candidates exhausted", "log": log}


def main_allowed(screen):
    import decisions_c1 as DC
    return DC.x1_main_allowed(len(screen["members"]))


def x1_for_analysis(R):
    """The analysis' x1 argument from a tree: None if X1 did not run; else members (x1_NN with FC R-aff rows) and
    'incomplete' if the main run was cut or a member's rows are missing."""
    from pathlib import Path
    R = Path(R)
    st = json.loads((R / "c1" / "state.json").read_text()) if (R / "c1" / "state.json").exists() else {}
    xm = st.get("x1_main") or {}
    if not xm.get("ran"):
        return None
    mem = [n for n in xm.get("members") or [] if (R / "fcx" / "R-aff" / n / "fc.jsonl").exists()]
    return {"members": mem, "incomplete": len(mem) < len(xm.get("members") or [])}
