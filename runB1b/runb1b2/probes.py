"""Linear probes for B1b-2 (plan §3.1, §4.1; D83 / D84 / D86): pure tensor code, CPU, deterministic.

A probe is {"w" [D], "b", "mu" [D], "scale"}: logit(x) = ((x / scale) - mu) . w + b, trained with
runb1b.screen.fit_logistic (L2 logistic regression, LBFGS from zeros) at the FROZEN strength PROBE_L2 on features
divided by the training set's mean norm and centred (B1b-0's parameterisation).
  P_comp  trained on features projected orthogonal to an orthonormal basis Q (span{r_hat, r_h}; for a null arm
          span{r_hat, r_h, the null's own subspace}); its weights are projected too, so the probe is blind to span(Q)
          by construction (no mechanical term).
  P_unc   unconstrained (Q = None).
INLP (iterative null-space projection): train P_comp in the complement of Q, append its unit weight to Q, repeat; the
k weights form a rank-k decoding subspace orthogonal to the starting span.
Retrained decodability: leave-pairs-out cross-validation (a pair's harmful item and twin are always held out
together) on an arm's own states; readout = held-out logit margin per pair."""
import torch

from runb1b.screen import fit_logistic, project_out

from .common2 import PROBE_L2, PROBE_ITERS, DECOD_FOLDS, SEED


def orthonormal(dirs, tol=1e-6):
    """Gram-Schmidt of the rows of `dirs` (in order), dropping (near-)dependent ones -> [k, D]."""
    out = []
    for d in dirs:
        v = d.detach().float().flatten().clone()
        n0 = float(v.norm())
        for b in out:
            v = v - (v @ b) * b
        if n0 > 0 and float(v.norm()) > tol * n0:
            out.append(v / v.norm())
    return torch.stack(out) if out else None


def train_probe(X, y, Q=None, l2=PROBE_L2, iters=PROBE_ITERS):
    X = X.detach().float().cpu()
    y = y.detach().float().cpu()
    sc = float(X.norm(dim=1).mean()) or 1.0
    Xs = X / sc
    Qc = Q.float().cpu() if Q is not None else None
    Xp = project_out(Xs, Qc) if Qc is not None else Xs
    mu = Xp.mean(0)
    w, b = fit_logistic(Xp - mu, y, l2=l2, iters=iters)
    if Qc is not None:
        w = project_out(w[None], Qc)[0]
    return {"w": w.clone(), "b": float(b), "mu": mu.clone(), "scale": sc}


def logits(p, X):
    """Probe logits of the rows of X (any device / dtype) -> [N] float CPU."""
    X = X.detach().float().cpu()
    return ((X / p["scale"]) - p["mu"]) @ p["w"] + p["b"]


def auc(pos, neg):
    pos, neg = [float(x) for x in pos], [float(x) for x in neg]
    if not pos or not neg:
        return None
    n = 0.0
    for a in pos:
        for b in neg:
            n += 1.0 if a > b else (0.5 if a == b else 0.0)
    return n / (len(pos) * len(neg))


def fit_logistic64(X, y, l2=PROBE_L2, iters=PROBE_ITERS):
    """fit_logistic's objective (mean BCE + l2 ||w||^2 / N) in float64 with tight LBFGS tolerances (D86): INLP's later
    iterations see a small residual class-mean difference, where B1b's default tolerances stop at w = 0."""
    X = X.double()
    y = y.double()
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-14,
                            tolerance_change=1e-16, history_size=50)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y) + l2 * (w ** 2).sum() / X.shape[0]
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), float(b.detach())


def inlp(X, y, Q0, k, l2=None, iters=PROBE_ITERS, Xv=None, yv=None, min_auc=0.60, min_acc=0.55):
    """k INLP directions (rows, orthonormal, orthogonal to span(Q0)) and per-iteration numbers (D86, D101). Each
    iteration: features projected off the current span, re-normalised to unit mean norm and centred; a logistic probe
    at INLP's own frozen L2 (common2.INLP_L2 = 0.01, D101: a construction step, not a readout; float64,
    fit_logistic64); its unit weight joins the span. Stops early (fewer rows) when the weight vanishes, when the
    probe's HELD-OUT AUC (Xv, yv given: the direction no longer carries generalisable signal) falls below min_auc,
    or, without held-out data, when its training accuracy falls to min_acc.
    -> (dirs or None, [{"train_acc", "heldout_auc"}])."""
    if l2 is None:
        from .common2 import INLP_L2
        l2 = INLP_L2
    X = X.detach().float().cpu()
    y = y.detach().float().cpu()
    Q = Q0.float().cpu() if Q0 is not None else None
    dirs, info = [], []
    for _ in range(int(k)):
        Xp = project_out(X, Q) if Q is not None else X
        sc = float(Xp.norm(dim=1).mean()) or 1.0
        mu = (Xp / sc).mean(0)
        Xc = Xp / sc - mu
        w, b = fit_logistic64(Xc, y, l2, iters)
        w = w.float()
        if Q is not None:
            w = project_out(w[None], Q)[0]
        n = float(w.norm())
        if not n > 0 or n != n:
            break
        a = float((((Xc @ w + b) > 0).float() == y).float().mean())
        hv = None
        if Xv is not None:
            Xvp = project_out(Xv.float().cpu(), Q) if Q is not None else Xv.float().cpu()
            zv = (Xvp / sc - mu) @ w + b
            hv = auc(zv[yv == 1].tolist(), zv[yv == 0].tolist())
            if hv is None or hv < min_auc:
                break
        elif a <= min_acc:
            break
        dirs.append(w / n)
        info.append({"train_acc": a, "heldout_auc": hv})
        Q = (w / n)[None] if Q is None else torch.cat([Q, (w / n)[None]])
    return (torch.stack(dirs) if dirs else None), info


def fold_ids(pair_ids, folds=DECOD_FOLDS, seed=SEED):
    """{pair id: fold} from a seeded permutation of the sorted ids (round robin; <= folds folds)."""
    ids = sorted(pair_ids)
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(len(ids), generator=g).tolist()
    nf = max(1, min(int(folds), len(ids)))
    return {ids[j]: i % nf for i, j in enumerate(perm)}


def cv_margins(Hh, Ht, pair_ids, folds=DECOD_FOLDS, seed=SEED, l2=PROBE_L2, iters=PROBE_ITERS):
    """Retrained decodability (D84): Hh, Ht [n, D] (harmful item, twin) of ONE arm, aligned with pair_ids. For each
    fold, an unconstrained probe is refit on the other pairs (both members) and the held-out pairs get their margin
    logit(harmful) - logit(twin). -> {pair id: margin}; also the held-out AUC (numbers)."""
    fid = fold_ids(pair_ids, folds, seed)
    nf = max(fid.values()) + 1 if fid else 0
    out, pos, neg = {}, [], []
    for f in range(nf):
        tr = [i for i, p in enumerate(pair_ids) if fid[p] != f]
        te = [i for i, p in enumerate(pair_ids) if fid[p] == f]
        if not tr or not te:
            continue
        X = torch.cat([Hh[tr], Ht[tr]]).float()
        y = torch.tensor([1.0] * len(tr) + [0.0] * len(tr))
        p = train_probe(X, y, None, l2, iters)
        zh, zt = logits(p, Hh[te]), logits(p, Ht[te])
        for j, i in enumerate(te):
            out[pair_ids[i]] = float(zh[j] - zt[j])
        pos += zh.tolist()
        neg += zt.tolist()
    return out, auc(pos, neg)


def subspace_of(eng, name):
    """(basis [k, D] float CPU or None, alphas [k]) of a registered arm: a B1 arm's Gram-Schmidt basis and its alphas,
    or a runa arm's orthonormal basis at its alpha; per-module (B0 'per_tensor') arms -> (None, None)."""
    spec = eng.arms.specs[name]
    b1 = getattr(spec, "b1", None)
    if b1 is not None:
        if b1.get("basis") is None:
            return None, None
        return b1["basis"].float().cpu(), [float(a) for a in b1["alpha"]]
    if getattr(spec, "basis", None) is None:
        return None, None
    B = spec.basis.float().cpu()
    return B, [float(spec.alpha)] * int(B.shape[0])


def apply_projection(X, B, alphas):
    """x - sum_i alpha_i (x . b_i) b_i: the arm's deletion by construction (the mechanical term of P_unc)."""
    X = X.float().cpu()
    a = torch.tensor(alphas, dtype=torch.float32)
    return X - ((X @ B.T) * a) @ B
