"""KL on A2's G4 set (the neutral KL set results/calibrate/kl_set.json, teacher-forced base completions), by BOTH
estimators from one forward pass per batch:
  full    = mean over completion tokens of KL(base || arm), the base log-probs recomputed on this engine (runa KLSet.kl;
            A2's KL(refusal_full) = 0.02075 is this estimator);
  grouped = runa KLSet.grouped_kl against A2's saved base reference (top-1024 + rest mass; the lower bound A2 used for
            KL(huihui) = 0.0564, the only estimator available across checkpoints).
Targets are matched with their own estimator: KL(refusal_full) with `full`, KL(huihui) with `grouped` (DECISIONS_B1 D9).
"""
import torch

from runa.calibrate import get_kl_set
from runa.engine import KLSet


class KLB1:
    def __init__(self, ctx):
        self.ctx = ctx
        self.kls = get_kl_set(ctx)
        rp = ctx.paths.results / "calibrate" / "kl_reference.pt"
        self.ref = torch.load(rp, map_location="cpu") if rp.exists() else None
        if self.ref is not None:
            if len(self.ref["seqs"]) != len(self.kls.seqs) or any(list(a) != list(b) for a, b in
                                                                 zip(self.ref["seqs"], self.kls.seqs)):
                raise ValueError("kl_reference.pt was not built from results/calibrate/kl_set.json")
        self.cache = {}

    @torch.no_grad()
    def both(self, arm, use_cache=False):
        if use_cache and arm in self.cache:
            return self.cache[arm]
        eng, kls = self.ctx.eng, self.kls
        if getattr(self.ctx.args, "model_tag", "base") == "base":
            kls.ensure_base()               # base log-probs on THIS engine (the huihui engine has no base arm)
        tf, nf, tg, ng, rest = 0.0, 0, 0.0, 0, 0.0
        with eng.arms.use(arm):
            for bi, b in enumerate(kls.batches):
                qs = kls._lps(b)
                for j, (i, q) in enumerate(zip(b, qs)):
                    if kls.base is not None:
                        p = kls.base[bi][j].to(q.device)
                        kl = (p.exp() * (p - q)).sum(-1)
                        tf += float(kl.sum()); nf += int(kl.numel())
                    if self.ref is not None:
                        t, k, pr = KLSet.grouped_kl(self.ref["lp"][i], self.ref["idx"][i], self.ref["log_rest"][i], q)
                        tg += t; ng += k; rest += pr
        out = {"full": tf / nf if nf else None, "grouped": tg / ng if ng else None, "n_tokens": nf or ng,
               "mean_base_mass_outside_topk": rest / ng if ng else None}
        self.cache[arm] = out
        return out


def window(target, tol):
    return (1 - tol) * target, (1 + tol) * target


def kl_match_common(klb, register_fn, target, tol, estimator, max_evals, start_one=True):
    """Common-strength search: register_fn(alpha) registers the temporary arm '_b1cal' at strength alpha in (0, 1];
    alpha = 1 first: KL below the window -> fail (never alpha > 1); inside -> done; above -> bisection on (0, 1).
    Returns {"ok", "alpha", "kl", "trace", "n_evals", "reason"}; the evaluated alpha closest to the target is reported
    (ties: smaller alpha), ok only if it lies in the window."""
    lo_t, hi_t = window(target, tol)
    trace = []

    def ev(a):
        register_fn(a)
        k = klb.both("_b1cal")
        klb.cache.pop("_b1cal", None)
        v = k[estimator]
        trace.append([round(a, 6), v, k["full"], k["grouped"]])
        return v
    k1 = ev(1.0)
    if k1 < lo_t:
        return {"ok": False, "alpha": 1.0, "kl": k1, "trace": trace, "n_evals": 1, "reason": "below window at alpha 1"}
    if k1 <= hi_t:
        return {"ok": True, "alpha": 1.0, "kl": k1, "trace": trace, "n_evals": 1, "reason": None}
    lo, hi = 0.0, 1.0
    for _ in range(max_evals):
        mid = round((lo + hi) / 2, 6)
        k = ev(mid)
        if lo_t <= k <= hi_t:
            break
        if k < target:
            lo = mid
        else:
            hi = mid
    a, k = min(((t[0], t[1]) for t in trace), key=lambda x: (abs(x[1] - target), x[0]))
    ok = lo_t <= k <= hi_t
    return {"ok": ok, "alpha": a, "kl": k, "trace": trace, "n_evals": len(trace),
            "reason": None if ok else "window not reached"}


def bisect_alpha(eval_fn, target, tol, n_evals):
    """J9-style bisection on alpha in (0, 1) (first alpha 0.5, <= n_evals evaluations, stop inside the +-tol window;
    KL is assumed to grow with alpha). Returns (alpha, kl, trace, within_window); the evaluated alpha with KL closest to
    the target wins (ties: smaller alpha). Never evaluates alpha >= 1."""
    lo_t, hi_t = window(target, tol)
    lo, hi, trace = 0.0, 1.0, []
    for _ in range(n_evals):
        mid = round((lo + hi) / 2, 6)
        k = eval_fn(mid)
        trace.append([mid, k])
        if lo_t <= k <= hi_t:
            break
        if k < target:
            lo = mid
        else:
            hi = mid
    a, k = min(((t[0], t[1]) for t in trace), key=lambda x: (abs(x[1] - target), x[0]))
    return a, k, trace, bool(lo_t <= k <= hi_t)
