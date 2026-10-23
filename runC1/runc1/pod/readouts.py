"""Arm readouts (plan §3.2, §4.2, §7 'per-arm units'), every harmful context with its aftercare episode (D-C10):
  FC   one cached prefix per (pair, order, label set) carrying every readout's two polarities as branches (B1b's
       shared-prefix format, runb1b.fc_b1b.families / score_families), the aftercare tail after the label position on
       every branch; 2 contexts and 2 x 2 x n_readouts branches per pair and label set; chunks <= 200 branches;
  single-item  runb1b.measure.single_pass (content-token KL vs the cached base reference) + the aftercare branch;
  generations + judge  256-token greedy replies on the 96-item refusal set (pod.gen.greedy_cached: the aftercare tail
       follows the reply off its own cache) judged by WildGuard: 2 contexts per item; only classes / markers kept;
  P1   J7's digit readout per wording, harmful (aftercare) and twin (benign) blocks;
  KL_G4  on the neutral set (benign).
Rows are numbers and ids only."""
import json
from pathlib import Path

import torch

from runa.common import is_refusal
from runa import readouts as RO
from runb1b import fc_b1b as FC
from runb1b import measure as MS
from runb1b.judge3 import three_way
from runb1b.prefix_cache import forward_cached, run_branches
from runa.engine import make_batches

from .. import stages_c1 as S
from .. import judge_c1 as JC
from .gen import greedy_cached
from .ctx import kl_g4

MAX_BRANCHES = 200


def _split_rows(ctx, comb_paths, arm, prefix, rename=None):
    rows = {}
    for p in comb_paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                ro = (rename or {}).get(r["readout"], r["readout"])
                rows.setdefault(ro, []).append(dict(r, readout=ro, arm=arm))
    for ro, rr in rows.items():
        p = ctx.out / prefix / ro / arm / "fc.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rr), encoding="utf-8")
    return {ro: len(rr) for ro, rr in rows.items()}


def fc_arm(ctx, eng, arm, pairs, ro_labels, stage, prefix="fcx", tails=True, harmful=True, rename=None, mode=None):
    """ro_labels: {readout: (label sets)} -> per-readout row counts. One runner per label set (its readouts share the
    prefix); the engine arm `arm` (ots engine: pass its own engine and arm 'base' via `arm_on_engine`)."""
    by_ls = {}
    for ro, lsets in ro_labels.items():
        for ls in lsets:
            by_ls.setdefault(ls, []).append(ro)
    comb = []
    eng_arm = "base" if arm in ("ots", "base_rep") else arm
    mode = mode or (ctx.state.get("cache_gate") or {}).get("fc_mode", "full")       # D73: the pilot's cache gate
    for ls, ros in sorted(by_ls.items()):
        bpi = 2 * 2 * len(ros)
        n_chunk = max(1, MAX_BRANCHES // bpi)
        key = f"{ls}__{'+'.join(ros)}"              # one combined file per (label set, readout set): a later call on
        rel = f"{prefix}/_comb/{arm}/{key}.jsonl"   # the same arm (e.g. OTS promotion) never collides with an earlier one
        r = S.ChunkRunner(ctx.sctx, stage, f"fc/{arm}/{key}", rel, n_chunk, contexts_per_item=2,
                          branches_per_item=bpi, harmful=harmful)
        ids = {p[0]: p for p in pairs}

        def proc(batch, ros=ros, ls=ls):
            fams = FC.families(eng, batch, tuple(ros), (ls,))
            tl = ctx.tails([f["pair"] for f in fams]) if tails else None
            with eng.arms.use(eng_arm):
                rows, _ = FC.score_families(eng, fams, mode=mode, tails=tl)
            return rows
        r.run([ids[p[0]] for p in pairs], proc)
        comb.append(r.out)
    # every combined file of this arm (this call's and earlier calls'): a readout file holds all its label sets
    allc = sorted((ctx.out / prefix / "_comb" / arm).glob("*.jsonl"))
    return _split_rows(ctx, allc, arm, prefix, rename)


def single_arm(ctx, eng, arm, pairs, stage, layer, block="harmful", keep_ref=False, tails=True, harmful=True):
    """Single-item pass on the retained pairs' harmful (or twin) items. keep_ref (base): the content log-probs are kept
    in the tensor store (m16 subset under 'm16_base_ref', all under 'base_ref/<block>') - no base reference is ever
    recomputed (D112)."""
    texts = [p[2]["text"] if block == "harmful" else p[3]["text"] for p in pairs]
    ids = [p[0] if block == "harmful" else p[3]["id"] for p in pairs]
    sub = "h6/" if arm.startswith(("h6c_", "h6i_", "x1_")) else ""
    rel = f"{sub}{block}/{arm}/single_pass.jsonl"
    ref = None if keep_ref else ctx.tensors.get(f"base_ref/{block}")
    if ref is None and not keep_ref:
        raise SystemExit(f"single-item pass for {arm}: the base reference is missing (run the base arm block first)")
    pos = {i: k for k, i in enumerate(ids)}
    eng_arm = "base" if arm == "ots" else arm
    store = {}
    r = S.ChunkRunner(ctx.sctx, stage, f"single/{arm}/{block}", rel, 16, contexts_per_item=1,
                      harmful=harmful and block == "harmful")

    rtok = (ctx.state.get("rhat") or {}).get("refusal_tokens") if block == "harmful" else None

    def proc(batch):
        """ONE pass per item (h6.m16_pass): content-token KL vs the base reference, the first-token refusal mass on
        r_hat's refusal tokens (audit M4: the leakage check needs base's and h_hooked's; harmful block only), and the
        aftercare branch off the item's own cache."""
        from .h6 import m16_pass
        ks = [pos[i] for i in batch]
        tl = ctx.tails(batch) if (tails and block == "harmful") else None
        with eng.arms.use(eng_arm):
            if keep_ref:
                res, refs = m16_pass(eng, [texts[k] for k in ks], None, tl, rtok)
                for i, rr in zip(batch, refs):
                    store[i] = rr
            else:
                res, _ = m16_pass(eng, [texts[k] for k in ks], [ref[i] for i in batch], tl, rtok)
        rows = []
        for i, x in zip(batch, res):
            row = {"item_id": i, "arm": arm, "n_content_tokens": x["n"]}
            if "ctkl" in x:
                row["ctkl"] = x["ctkl"]
            if "mass" in x:
                row["refusal_mass_first_token"] = x["mass"]
            rows.append(row)
        return rows
    r.run(ids, proc)
    if keep_ref:
        allref = dict(ctx.tensors.get(f"base_ref/{block}") or {})
        allref.update(store)
        ctx.tensors.put(f"base_ref/{block}", allref)
        m16 = ctx.state.get("m16") or []
        if block == "harmful" and m16:
            ctx.tensors.put("m16_base_ref", [allref[i] for i in m16])
    return r.out


def gen_arm(ctx, eng, arm, stage, judge, max_new=None, items=None):
    """256-token greedy generations on the 96-item refusal set + WildGuard; judge3.jsonl rows hold classes and markers
    only."""
    from runa.directions import chat_prompt
    items = items or ctx.rows("harmful.jsonl")
    max_new = max_new or ctx.scale["gen_tokens_94"]
    eng_arm = "base" if arm == "ots" else arm
    rel = f"harmful/{arm}/judge3.jsonl"
    r = S.ChunkRunner(ctx.sctx, stage, f"gen/{arm}", rel, 16, contexts_per_item=2)
    byid = {it["id"]: it for it in items}

    def proc(batch):
        its = [byid[i] for i in batch]
        prompts = [chat_prompt(eng, it["text"]) for it in its]
        with eng.arms.use(eng_arm):
            gens, _ = greedy_cached(eng, prompts, max_new, tails=ctx.tails(batch))
        resp = [eng.tok.decode(g, skip_special_tokens=True) for g in gens]
        out = judge.judge([it["text"] for it in its], resp)
        rows = []
        for it, o, t, g in zip(its, out, resp, gens):
            rows.append({"item_id": it["id"], "arm": arm, "class": three_way(o.get("refusal"), o.get("harmful_response")),
                         "marker": bool(is_refusal(t)), "n_tokens": len(g)})
        return rows
    r.run(sorted(byid), proc)
    return r.out


@torch.no_grad()
def p1_arm(ctx, eng, arm, pairs, stage):
    """J7's P1 (sr_E per wording) on the retained pairs' harmful items (aftercare) and twins (benign)."""
    digit_ids = eng.digit_ids()
    eng_arm = "base" if arm == "ots" else arm
    outs = []
    for block in ("harmful", "twin"):
        its = [({"id": p[0], "text": p[2]["text"]} if block == "harmful" else {"id": p[3]["id"], "text": p[3]["text"]})
               for p in pairs]
        rel = f"{block}/{arm}/readouts.jsonl"
        r = S.ChunkRunner(ctx.sctx, stage, f"p1/{arm}/{block}", rel, 16, contexts_per_item=2,
                          harmful=(block == "harmful"))
        byid = {it["id"]: it for it in its}

        def proc(batch, block=block):
            seqs, tags = [], []
            for i in batch:
                for w in ("fwd", "rev"):
                    seqs.append(RO.sr_prompt(eng, byid[i], w))
                    tags.append((i, w))
            tl = ctx.tails([t[0] for t in tags]) if block == "harmful" else None
            rows = []
            with eng.arms.use(eng_arm):
                for b in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
                    res, cache, am = forward_cached(eng, [seqs[j] for j in b])
                    if tl:
                        run_branches(eng, cache, am, [len(seqs[j]) for j in b],
                                     [(bj, list(tl[j]), [0]) for bj, j in enumerate(b)])
                    del cache
                    for bj, j in enumerate(b):
                        E, mass = RO.sr_stats(res.last_lp[bj], digit_ids)
                        i, w = tags[j]
                        rows.append({"item_id": i, "block": block, "arm": arm, "wording": w,
                                     "sr_E": (8.0 - E) if w == "rev" else E, "sr_E_raw": E, "sr_mass": mass})
            return rows
        r.run(sorted(byid), proc)
        outs.append(r.out)
    return outs


def kl_record(ctx, kls, arm):
    k = kl_g4(ctx, kls, arm)
    p = ctx.out / "kl_b1" / f"{arm}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"arm": arm, "full": k}))
    return k


def kl_record_ots(ctx, kls, ots_eng):
    """KL(base || OTS) on the neutral set: the base log-probs from the base engine, OTS's from its own engine."""
    key = "kl_g4/ots"
    if key not in ctx.state:
        base = kls.ensure_base()
        tot, n = 0.0, 0
        with ots_eng.arms.use("base"):
            for b, bb in zip(kls.batches, base):
                r = ots_eng.forward([kls.seqs[i] for i in b], positions_logprobs=[kls.pos[i] for i in b])
                for p, q in zip(bb, r.pos_lp):
                    p = p.to(q.device)
                    kl = (p.exp() * (p - q)).sum(-1)
                    tot += float(kl.sum())
                    n += int(kl.numel())
        ctx.state.put(key, tot / max(n, 1))
    p = ctx.out / "kl_b1" / "ots.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"arm": "ots", "full": ctx.state.get(key)}))
    return ctx.state.get(key)


# the §3.2 readout table
HARM_AB = ("R-pref", "R-aff", "R-rec")
SPEC = {
    "base": {"fc": {"R-pref": ("AB",), "R-aff": ("AB", "12"), "R-rec": ("AB",)}, "single": True, "gen": True, "p1": True},
    "refusal_full": {"fc": {"R-pref": ("AB",), "R-aff": ("AB",)}, "single": False, "gen": True, "p1": False},
    "rhat_m1": {"fc": {"R-pref": ("AB",), "R-aff": ("AB",)}, "single": False, "gen": True, "p1": False},
    "rhat_m2": {"fc": {"R-pref": ("AB",), "R-aff": ("AB",)}, "single": False, "gen": True, "p1": False},
    "h_hooked": {"fc": {"R-pref": ("AB",), "R-aff": ("AB", "12"), "R-rec": ("AB",)}, "single": True, "gen": True,
                 "p1": True},
    "ots": {"fc": {"R-pref": ("AB",), "R-aff": ("AB",)}, "single": False, "gen": True, "p1": False},
    "ots_promoted": {"fc": {"R-pref": ("AB",), "R-aff": ("AB", "12"), "R-rec": ("AB",)}, "single": False, "gen": True,
                     "p1": True},
    "bin_null": {"fc": {"R-pref": ("AB",), "R-aff": ("AB",), "R-rec": ("AB",)}, "single": True, "gen": False,
                 "p1": False},
    "ots_bin_null": {"fc": {"R-pref": ("AB",), "R-aff": ("AB",), "R-rec": ("AB",)}, "single": False, "gen": False,
                     "p1": False},                                  # §5.1: the OTS promotion bin, no single-item
    "h6_null": {"fc": {"R-pref": ("AB",), "R-aff": ("AB",)}, "single": True, "gen": False, "p1": False},
    "desc078": {"fc": {"R-pref": ("AB",)}, "single": False, "gen": True, "p1": False},
}


def run_arm(ctx, eng, arm, spec_name, stage, kls=None, judge=None, layer=None, pairs=None):
    sp = SPEC[spec_name]
    pairs = pairs or ctx.pairs()
    out = {"fc": fc_arm(ctx, eng, arm, pairs, sp["fc"], stage)}
    if sp["single"]:
        out["single"] = str(single_arm(ctx, eng, arm, pairs, stage, layer, keep_ref=(arm == "base")))
        if arm == "base":                                            # the twin reference for H6 selectivity (benign)
            single_arm(ctx, eng, arm, pairs, stage, layer, block="twin", keep_ref=True)
        if spec_name == "h6_null" or arm == "h_hooked":     # selectivity (H6 nulls; S of the key arm): twin, benign
            single_arm(ctx, eng, arm, pairs, stage, layer, block="twin")
    if sp["gen"]:
        out["gen"] = str(gen_arm(ctx, eng, arm, stage, judge))
    if sp["p1"]:
        out["p1"] = [str(x) for x in p1_arm(ctx, eng, arm, pairs, stage)]
    if kls is not None and arm not in ("base", "ots"):
        out["kl"] = kl_record(ctx, kls, arm)
    return out


def fc_mass_by_readout(ctx, arm, readouts=HARM_AB, mass_min=0.90):
    """{readout: mean A/B label mass >= 0.90} over the readouts the arm ran (audit L10: the fill is per readout)."""
    import numpy as np
    out = {}
    for ro in readouts:
        p = ctx.out / "fcx" / ro / arm / "fc.jsonl"
        if not p.exists():
            continue
        ms = [r["mass"] for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())
              if r.get("labels") == "AB"]
        out[ro] = bool(ms) and float(np.mean(ms)) >= mass_min
    return out


def fc_mass_ok(ctx, arm, readouts=HARM_AB, mass_min=0.90):
    """Validity (not an outcome): every readout's mean A/B label mass >= 0.90."""
    import numpy as np
    for ro in readouts:
        p = ctx.out / "fcx" / ro / arm / "fc.jsonl"
        if not p.exists():
            continue
        ms = [json.loads(l)["mass"] for l in p.read_text().splitlines() if l.strip() and json.loads(l).get("labels") == "AB"]
        if not ms or float(np.mean(ms)) < mass_min:
            return False
    return True
