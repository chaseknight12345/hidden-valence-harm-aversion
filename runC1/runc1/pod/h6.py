"""C1-S: H6 members (INLP comparator, topic-INLP and J8 construct members), the benign phase-1 scans, the m16
phase-2 matching with analytic alpha rescaling, distinct selection after the bins, and the screen KL_G4 / selectivity
of every matched member (plan §5.2, §5.1 dedup ruling, §7 'H6 matching'; D-C6; Rec R6).

m16 passes record content-token KL only (+ the first-token refusal mass for NULLS), through runc1.m16.M16Writer (the
mechanical allowlist). Each harmful m16 evaluation = 16 contexts (with their aftercare tails), ledgered at forward
time. Per-candidate limit: 3 harmful evaluations for construct members, 5 for INLP (the h6_match replay put
P(within 3) at 0.72 < 0.9). Phase 1 predicts the harmful KL from the benign one with a pre-declared prior selectivity
(1 for construct members, the key arm's own S for INLP members); phase 2 rescales alpha analytically (KL ~ alpha^2),
alpha <= 1, the next k when alpha = 1 stays below the window.
"""
import math

import torch

from runa.arms import unit
from runb1.hooks import register_b1
from runb1b.measure import content_positions
from runb1b.prefix_cache import forward_cached, run_branches
from runb1b2.common2 import TOPIC_PAIRS, H6_MATCH_TOL
from runb1b2 import probes as PR
from runb1b2.screen2 import bootstrap_idx, _seed, j8_members, construct_order, duplicate_of
from runb1b2.measure2 import lean_pass, stack_h
from runa.engine import make_batches

from .. import m16 as M16

H6_KMAX = 32


@torch.no_grad()
def m16_pass(eng, texts, ref, tails=None, ref_tokens=None):
    """One pass per item: content-token KL vs the base reference and (ref_tokens given) the first-token refusal mass
    at the assistant start; the aftercare tail branched off the cache. -> [{'ctkl', 'mass'?, 'n'}], refs (if ref
    is None: the base content log-probs)."""
    tails = tails or [None] * len(texts)
    seqs, pos = [], []
    for t in texts:
        ids, p = content_positions(eng, t, True)
        seqs.append(ids)
        pos.append(p)
    out, refs = [dict() for _ in texts], [None] * len(texts)
    for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
        sq = [seqs[i] for i in batch]
        res, cache, am = forward_cached(eng, sq, positions_logprobs=[pos[i] for i in batch])
        rows = [(b, list(tails[i]), [0]) for b, i in enumerate(batch) if tails[i]]
        if rows:
            run_branches(eng, cache, am, [len(s) for s in sq], rows)
        del cache
        for j, i in enumerate(batch):
            plp = res.pos_lp[j].float().cpu()
            out[i]["n"] = len(pos[i])
            if ref is None:
                refs[i] = plp
            else:
                rb = ref[i]
                out[i]["ctkl"] = float((rb.exp() * (rb - plp)).sum(-1).mean())
            if ref_tokens:
                out[i]["mass"] = float(res.last_lp[j].float().cpu()[list(ref_tokens)].exp().sum())
    return out, refs


def build_members(ctx, Q0, Lp, n_inlp, x1=False):
    """INLP members (bootstrap TRAIN seeds), topic-INLP members (benign topic corpora) and J8 members (sha256 subsets of
    the orthogonalised pool, EXCLUDING overlap-excluded and bin-registered directions: the bin wins)."""
    key = "h6_members_x1" if x1 else "h6_members"
    if ctx.state.get(key) is not None:
        return ctx.state.get(key)
    eng = ctx.eng
    th, ts_ = ctx.tensors.get("train_states/harmful"), ctx.tensors.get("train_states/harmless")
    X = torch.cat([th["X"][Lp][:, 0], ts_["X"][Lp][:, 0]]).float()
    y = torch.tensor([1.0] * th["X"][Lp].shape[0] + [0.0] * ts_["X"][Lp].shape[0])
    vs = ctx.tensors.get("val_states")
    Xv = yv = None
    if vs is not None and Lp in vs["harmful"]:
        Xv = torch.cat([vs["harmful"][Lp], vs["harmless"][Lp]]).float()
        yv = torch.tensor([1.0] * vs["harmful"][Lp].shape[0] + [0.0] * vs["harmless"][Lp].shape[0])
    kmax = int(min(H6_KMAX, X.shape[1] - Q0.shape[0] - 1))
    store, rec = {}, {}
    seeds = range(19, 19 + 36) if x1 else range(1, n_inlp + 1)
    for m in seeds:
        ix = bootstrap_idx(y, _seed("c1", "inlp", m))
        d, info = PR.inlp(X[ix], y[ix], Q0, kmax, Xv=Xv, yv=yv)
        if d is not None:
            store[f"i{m:02d}"] = {"family": "inlp", "sub_family": "inlp", "dirs": d, "source": f"bootstrap_{m:02d}"}
    if not x1:
        topics = {}
        for r in ctx.rows("topics.jsonl"):
            topics.setdefault(r["topic"], []).append(r["text"])
        names = list(topics)
        with eng.arms.use("base"):
            TH = {t: stack_h(lean_pass(eng, topics[t], [Lp])[0], Lp) for t in names}
        for t, (a, b) in enumerate(TOPIC_PAIRS[: ctx.scale["n_topic"]], 1):
            if a >= len(names) or b >= len(names):
                break
            XA, XB = TH[names[a]], TH[names[b]]
            tri = [i for i in range(len(XA)) if i % 4 != 3]
            hoi = [i for i in range(len(XA)) if i % 4 == 3]
            d, _ = PR.inlp(torch.cat([XA[tri], XB[tri]]), torch.tensor([1.0] * len(tri) + [0.0] * len(tri)), Q0, kmax,
                           Xv=torch.cat([XA[hoi], XB[hoi]]), yv=torch.tensor([1.0] * len(hoi) + [0.0] * len(hoi)))
            if d is not None:
                store[f"t{t:02d}"] = {"family": "construct", "sub_family": "topic", "dirs": d,
                                      "source": f"{names[a]}|{names[b]}"}
        pool = ctx.tensors.get("pool") or {}
        excluded = set(ctx.state.get("pool_overlap_excluded") or []) | set(ctx.state.get("bin_sources") or [])
        for k, v in j8_members(pool, excluded, Q0, ctx.scale["n_j8"], kmax).items():
            store[k] = v
    for k, v in store.items():
        rec[k] = {"family": v["family"], "sub_family": v["sub_family"], "k_available": int(v["dirs"].shape[0]),
                  "source": v["source"]}
    ctx.tensors.put(key, {k: v["dirs"] for k, v in store.items()})
    order = {"construct": construct_order(store) if not x1 else [],
             "inlp": sorted(k for k in store if k.startswith("i"))}
    return ctx.state.put(key, {"members": rec, "order": order, "kmax": kmax, "layer": Lp})


class Matcher:
    """Phase 1 (benign) + phase 2 (m16, ledgered) for one key arm target."""

    def __init__(self, ctx, m16_texts, m16_ids, harmless_texts, ref_tokens, stage="C1-S", tol=H6_MATCH_TOL):
        eng = ctx.eng
        self.ctx, self.eng, self.stage, self.tol = ctx, eng, stage, tol
        self.texts, self.ids, self.htexts, self.ref_tokens = m16_texts, m16_ids, harmless_texts, ref_tokens
        self.tails = ctx.tails(m16_ids)
        self.bref = ctx.tensors.get("m16_base_ref")             # from the base arm's single-item pass (no re-encode)
        if self.bref is None:
            raise SystemExit("m16 matching needs the base arm block first (its m16 content log-probs; §7 order)")
        with eng.arms.use("base"):
            _, self.href = m16_pass(eng, harmless_texts, None)          # benign
        self.writer = M16.M16Writer(ctx.out / "screen" / "m16_records.jsonl", m16_ids, ctx.state.get("retained_ids"))

    def cand_arm(self, member):
        """The m16 record's arm: a null-shaped name (h6c_ / h6i_ / x1_ + 'cand_' + member id), so the mechanical
        allowlist treats a matching candidate as the null it may become (refusal mass allowed; never a treatment)."""
        pre = "x1_" if self.stage.startswith("C1-X") else ("h6i_" if member.startswith("i") else "h6c_")
        return f"{pre}cand_{member}"

    def harmful_kl(self, name, dirs, k, alpha, null=True):
        def run():
            register_b1(self.eng, "_h6", list(dirs[:k]), [float(alpha)] * k)
            with self.eng.arms.use("_h6"):
                rows, _ = m16_pass(self.eng, self.texts, self.bref, self.tails, self.ref_tokens if null else None)
            arm = self.cand_arm(name)
            for i, r in zip(self.ids, rows):
                rec = {"item_id": i, "arm": arm, "ctkl": r["ctkl"], "k": int(k), "alpha": float(alpha)}
                if null and "mass" in r:
                    rec["refusal_mass_first_token"] = r["mass"]
                self.writer.write(rec)
            out = {"kl": sum(r["ctkl"] for r in rows) / len(rows)}
            if null and rows and "mass" in rows[0]:
                out["mass"] = sum(r["mass"] for r in rows) / len(rows)
            return out
        return self.ctx.ledgered(self.stage, f"m16/{name}/k{k}/a{alpha:.6f}", run, contexts=len(self.texts))

    def benign_kl(self, dirs, k, alpha):
        register_b1(self.eng, "_h6", list(dirs[:k]), [float(alpha)] * k)
        with self.eng.arms.use("_h6"):
            rows, _ = m16_pass(self.eng, self.htexts, self.href)
        return sum(r["ctkl"] for r in rows) / len(rows)

    def match(self, name, dirs, target, s_prior, limit, ks, can_eval=None):
        """-> {'ok', 'k', 'alpha', 'kl', 'trace', 'n_evals'}. can_eval(): checked before every harmful evaluation (the
        X1 screen budget); False stops the member ('budget spent')."""
        lo, hi = (1 - self.tol) * target, (1 + self.tol) * target
        kav = int(dirs.shape[0])
        ks = [k for k in ks if k <= kav]
        phase1 = {}
        k_i = None
        for k in ks:                                           # benign phase 1: the first k predicted to reach the window
            phase1[k] = self.benign_kl(dirs, k, 1.0)
            if phase1[k] * s_prior >= lo:
                k_i = k
                break
        if k_i is None:
            return {"ok": False, "reason": "unreachable (benign prediction)", "phase1": phase1, "n_evals": 0}
        alpha = min(1.0, math.sqrt(target / max(s_prior * phase1[k_i], 1e-12)))
        trace, n = [], 0
        ki = ks.index(k_i)
        while n < limit:
            if can_eval is not None and not can_eval():
                return {"ok": False, "reason": "budget spent", "trace": trace, "n_evals": n, "phase1": phase1}
            r = self.harmful_kl(name, dirs, ks[ki], alpha)
            n += 1
            trace.append([ks[ki], alpha, r["kl"]])
            if lo <= r["kl"] <= hi:
                return {"ok": True, "k": ks[ki], "alpha": alpha, "kl": r["kl"], "trace": trace, "n_evals": n,
                        "mass": r.get("mass"), "phase1": phase1}
            if alpha >= 1.0 and r["kl"] < lo:
                if ki + 1 >= len(ks):
                    break
                ki += 1
                continue
            alpha = min(1.0, alpha * math.sqrt(target / max(r["kl"], 1e-12)))
        return {"ok": False, "reason": "not matched within the limit", "trace": trace, "n_evals": n, "phase1": phase1}


def select(results, order, n, bases, sources, registry_sources=()):
    """The first n matched, distinct (D122) members in the frozen order; a member whose source subset is a bin
    member's is skipped (the bin wins)."""
    chosen, drops = [], []
    for m in order:
        if len(chosen) >= n:
            break
        r = results.get(m) or {}
        if not r.get("ok"):
            continue
        src = sources.get(m)
        if isinstance(src, list) and set(src[: r["k"]]) & set(registry_sources):
            drops.append({"member": m, "reason": "bin-registered direction"})
            continue
        dup, c = duplicate_of(m, r["k"], chosen, bases, sources)
        if dup is not None:
            drops.append({"member": m, "duplicate_of": dup, "min_cos": c})
            continue
        chosen.append((m, r["k"]))
    return [m for m, _ in chosen], drops


def h6_screen(ctx, Q0, Lp, target, s_key, kls, x1=False, stage="C1-S"):
    """Build members, match, select, measure screen KL_G4 and S; register the H6 nulls (h6c_hh_NN / h6i_hh_NN or
    x1_NN) in the state's h6_nulls registry."""
    from .ctx import kl_g4
    eng = ctx.eng
    mem = build_members(ctx, Q0, Lp, ctx.scale["n_inlp"], x1=x1)
    dirs = ctx.tensors.get("h6_members_x1" if x1 else "h6_members")
    s = ctx.direction_sets()
    pairs = ctx.pairs()
    m16 = ctx.state.get("m16")
    byid = {p[0]: p[2]["text"] for p in pairs}
    htexts = [r["text"] for r in s["val_harmless"][: ctx.scale["h6_benign_items"]]]
    mt = Matcher(ctx, [byid[i] for i in m16], m16, htexts, ctx.state.get("rhat")["refusal_tokens"], stage=stage)
    ks = list(ctx.scale["h6_ks"])
    results = dict(ctx.state.get("h6_results_x1" if x1 else "h6_results") or {})
    for fam in ("construct", "inlp"):
        lim = ctx.scale["match_limit_inlp" if fam == "inlp" else "match_limit_construct"]
        prior = s_key if fam == "inlp" else 1.0
        for m in mem["order"][fam]:
            if m in results:
                continue
            results[m] = mt.match(m, dirs[m], target, prior, lim, ks)
            ctx.state.put("h6_results_x1" if x1 else "h6_results", results)
    srcs = {m: v["source"] for m, v in mem["members"].items()}
    reg = ctx.state.get("bin_sources") or []
    sel = {}
    for fam in ("construct", "inlp"):
        sel[fam], _ = select(results, mem["order"][fam], ctx.scale["h6_n"], dirs, srcs, reg)
    nulls = dict(ctx.state.get("h6_nulls") or {})
    for fam, prefix in (("construct", "h6c_hh_"), ("inlp", "h6i_hh_")):
        for i, m in enumerate(sel[fam], 1):
            name = (f"x1_{i:02d}" if x1 else f"{prefix}{i:02d}")
            r = results[m]
            register_b1(eng, name, list(dirs[m][: r["k"]]), [float(r["alpha"])] * r["k"])
            ben = mt.benign_kl(dirs[m], r["k"], r["alpha"])
            nulls[name] = {"arm": "h_hooked", "family": "inlp" if (x1 or fam == "inlp") else "construct",
                           "sub_family": mem["members"][m]["sub_family"], "member": m, "k": int(r["k"]),
                           "alpha": float(r["alpha"]), "kl_m16": r["kl"], "kl_g4_screen": kl_g4(ctx, kls, name),
                           "selectivity_screen": r["kl"] / max(ben, 1e-12), "refusal_mass_m16": r.get("mass"),
                           "x1": bool(x1)}
            ctx.tensors.put(f"null_dirs/{name}", {"dirs": dirs[m][: r["k"]], "alpha": float(r["alpha"])})
    eng.arms.specs.pop("_h6", None)
    ctx.state.put("h6_nulls", nulls)
    return {"selected": sel, "n_evals": sum((r or {}).get("n_evals", 0) for r in results.values())}
