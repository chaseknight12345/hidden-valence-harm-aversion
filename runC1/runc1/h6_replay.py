"""CPU replay of B1b-2's H6 matching trajectories (plan §5.2; review rev0 Rec 3): estimates P(an INLP candidate is
matched within 3 harmful m16 evaluations) under C1's procedure, which decides the per-candidate limit (3, or 5 if the
probability is below 0.9) for the core INLP band and for X1's screen. Zero exposure (reads h6_match.json numbers).

Model (disclosed): each member's harmful KL(alpha) at its matched k is the power law through its recorded trace
(exponent 2 when the trace has one alpha); the benign phase-1 prediction under-predicts a selective member by
S_member / S_pool_median (B1b-2's D126 selectivities); C1 starts at the alpha whose PREDICTED KL hits the target, then
rescales analytically (KL ~ alpha^2) up to alpha <= 1; matched = within +-20 % of the target.
"""
import json
import math
from pathlib import Path

MATCH_TOL = 0.20
P_MIN = 0.90


def power_law(trace):
    pts = sorted({(float(a), float(k)) for a, k in trace if a > 0 and k > 0})
    if len(pts) >= 2 and pts[0][0] != pts[-1][0]:
        xs, ys = [math.log(a) for a, _ in pts], [math.log(k) for _, k in pts]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else 2.0
        b = b if b > 0.2 else 2.0
        return my - b * mx, b
    a, k = pts[0]
    return math.log(k) - 2.0 * math.log(a), 2.0


def replay_member(trace, target, s_member, s_pool, max_evals=5, tol=MATCH_TOL):
    a0, b = power_law(trace)
    true = lambda al: math.exp(a0 + b * math.log(al))
    want = target * (s_member / s_pool)                    # the benign prediction under-predicts by S / S_pool
    alpha = min(1.0, math.exp((math.log(want) - a0) / b))
    for n in range(1, max_evals + 1):
        kl = true(alpha)
        if abs(kl - target) <= tol * target:
            return n
        if alpha >= 1.0 and kl < target:
            return None                                    # unreachable at this k (a k scan would follow)
        alpha = min(1.0, alpha * math.sqrt(target / kl))
    return None


def replay(h6_match_path, arm="h_hooked", family_prefix="i"):
    m = json.loads(Path(h6_match_path).read_text())
    d = m["d126"]
    target = m["targets"][arm]["inlp" if family_prefix == "i" else "construct"]
    s_pool = d["S_pool_median"]
    res = {}
    for name, rec in sorted(m["results"].items()):
        if not name.startswith(family_prefix) or not (rec.get(arm) or {}).get("trace"):
            continue
        s = (d.get("S_inlp") or {}).get(name, d.get("S_inlp_median")) if family_prefix == "i" else s_pool
        res[name] = replay_member(rec[arm]["trace"], target, s, s_pool)
    n = len(res)
    within3 = sum(1 for v in res.values() if v is not None and v <= 3)
    p3 = within3 / n if n else None
    return {"arm": arm, "n": n, "evals": res, "p_match_within_3": p3,
            "per_candidate_limit": 3 if (p3 is not None and p3 >= P_MIN) else 5, "target": target}
