"""C1-P: the J8 pool at FIXED layers, built WITHOUT the harmful G2 gate (and without G4 / G8), its benign alpha-1
KL_G4 scan, the reachability count, and (C1-S) the pool-overlap filter and the re-applied reachability trigger
(plan §3.3 'J8 pool at fixed layers 10..24 step 2, position -1'; §5.1; review rev0 R9.1, rev1 Rec R2).

Candidates follow A's pre-declared J8 order (runa.directions.null_candidate_pool) with C1's fixed layers in place of
L_ref + offsets: per family the variants 'full', split0a, split0b, ... (A's seeded half-splits, split_indices), each
at every pool layer; families interleaved round-robin in alphabetical order. A candidate direction = mean(pole a) -
mean(pole b) of the base states at the LAST token (position -1) of the rendered pole prompts (benign null-contrast
texts). The pool is the first pool_n candidates (A2's J8 size, 99). Directions are orthogonalised against r_hat at
the screen (A's convention) before any use; pool-overlap exclusion: |cos| > 0.3 with r_h_perp or the harm directions.
"""
import torch

from runa.directions import split_indices
from runa.arms import unit

from .. import profile_llama31 as LL
from .. import bins_c1 as B
from .ctx import kl_g4

OVERLAP_MAX = 0.30


def families(ctx):
    rows = ctx.rows("null_contrasts.jsonl")
    out = {}
    for r in sorted(rows, key=lambda r: (r["family"], r["pole"], r["pair_index"])):
        out.setdefault(r["family"], {"a": [], "b": []})[r["pole"]].append(r["text"])
    return out


def candidate_order(fams, layers, n_splits):
    variants = ["full"] + [f"split{s}{h}" for s in range(n_splits) for h in ("a", "b")]
    names = sorted(fams)
    per = {f: [(f, v, l) for v in variants for l in layers] for f in names}
    n = len(variants) * len(layers)
    return [per[f][k] for k in range(n) for f in names]


@torch.no_grad()
def last_token_states(eng, texts, layers):
    from runa.directions import chat_prompt
    from runa.engine import make_batches
    seqs = [chat_prompt(eng, t) for t in texts]
    X = {l: torch.zeros(len(seqs), eng.D) for l in layers}
    with eng.arms.use("base"):
        for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
            r = eng.forward([seqs[i] for i in batch], tap=("gather", layers, [[len(seqs[i]) - 1] for i in batch]))
            for l in layers:
                X[l][torch.tensor(batch)] = r.taps[l][:, 0].float()
    return X


def build_pool(ctx, layers=None):
    """Benign (zero exposure). -> {'names', 'meta'}; directions in the tensor store under 'pool'."""
    if ctx.state.get("pool") is not None:
        return ctx.state.get("pool")
    from runa.directions import parse_layers
    eng = ctx.eng
    layers = list(layers or ctx.scale["pool_layers"])
    parse_layers(",".join(map(str, layers)), eng.n_layers)               # strict: raises if out of range
    fams = families(ctx)
    order = candidate_order(fams, layers, ctx.scale["j8_splits"])[: ctx.scale["pool_n"]]
    states = {f: {p: last_token_states(eng, fams[f][p], layers) for p in ("a", "b")} for f in fams}
    dirs, meta = {}, {}
    for i, (f, v, l) in enumerate(order, 1):
        na = len(fams[f]["a"])
        if v == "full":
            ia = ib = list(range(na))
        else:
            s_, h = int(v[5:-1]), v[-1]
            a_idx, b_idx = split_indices(f, s_, na)
            ia = ib = a_idx if h == "a" else b_idx
        d = states[f]["a"][l][ia].mean(0) - states[f]["b"][l][ib].mean(0)
        name = f"pool{i:03d}"
        dirs[name] = unit(d)
        meta[name] = {"family": f, "variant": v, "layer": l, "pos": LL.J8_POOL_POSITION}
    ctx.tensors.put("pool_raw", dirs)
    return ctx.state.put("pool", {"names": list(dirs), "meta": meta, "layers": layers})


def orthogonalise_pool(ctx, r_hat):
    """Screen: the pool directions orthogonalised against r_hat (A's convention) -> tensor store 'pool'."""
    raw = ctx.tensors.get("pool_raw")
    r = r_hat / r_hat.norm()
    out = {k: unit(v - (v @ r) * r) for k, v in raw.items()}
    ctx.tensors.put("pool", out)
    return out


def scan_kl(ctx, kls, dirs, prefix="pool"):
    """alpha-1 KL_G4 of every pool direction (benign); memoised in the state."""
    from runb1.hooks import register_b1
    out = {}
    for name, d in dirs.items():
        key = f"kl_g4/{name}"
        if key not in ctx.state:
            register_b1(ctx.eng, "_scan", [d], [1.0])
            ctx.state.put(key, float(kls.kl("_scan")))
        out[name] = ctx.state.get(key)
    ctx.eng.arms.specs.pop("_scan", None)
    return out


def reachability(ctx, pool_kls, kl_key, excluded=()):
    names = list(pool_kls)
    kls_ = [pool_kls[n] for n in names]
    rec = {"kl_key": kl_key, "n_reachable": B.reachable([pool_kls[n] for n in names if n not in set(excluded)], kl_key),
           "tier4": B.tier4_needed(kls_, kl_key, excluded=excluded, names=names), "n_excluded": len(excluded)}
    return rec


def overlap_exclusions(dirs, r_h_perp, harm_dirs):
    """Names with |cos| > 0.3 to r_h_perp or to any harm direction."""
    refs = [unit(r_h_perp)] + [unit(h) for h in harm_dirs]
    return sorted(n for n, d in dirs.items() if any(abs(float(unit(d) @ r)) > OVERLAP_MAX for r in refs))
