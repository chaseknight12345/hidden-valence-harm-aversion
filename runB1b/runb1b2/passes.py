"""B1b-2 main-run stages (plan §3.2, §3.5, §4.3, §4.5). Numbers and ids only.

  probe_pass  R-probe: ONE full-depth single-item pass per item (the 94 analysed pairs: harmful items with one
              aftercare branch, twins) per arm -> the frozen probes' logits at every recorded layer (P_comp, P_unc;
              the null-specific P_comp for an R-probe null; P_unc on base states with the arm's own subspace projected
              out = the mechanical term) and content-token KL; hidden states at the decodability layers (pod-only,
              _b2hidden/)                      -> probe/<block>/<arm>/probe_pass.jsonl
  decod_b2    retrained decodability (D84): leave-pairs-out CV on each arm's own states -> probe/decod/<arm>.json
  h6_single   H6 nulls: the single-item pass on the 94 harmful items (aftercare branch) and twins -> content-token KL
              (drift check, selectivity index)  -> h6/<block>/<arm>/single_pass.jsonl
  fcx_b2      B1b's shared-prefix FC (R-pref; + R-aff on h_hooked's construct band) on the 94 analysed pairs, with
              aftercare on every branch            -> fcx/<readout>/<arm>/fc.jsonl
Every aftercare branch here uses B1b-2's closing (D123: DEBRIEF_B1B2 = B1b-1's debrief + ACK_B1B2).
"""
import time

import torch

from runa.common import log, read_json, JsonlWriter, is_done, mark_done, write_json

from runb1b.fc_b1b import families, score_families, cache_mode, fcx_path, RUDE_CATEGORY

from .common2 import DIRS_FILE, DECOD_LAYERS, BASE, REF_FILE, read_required
from .measure2 import lean_pass, stack_h
from .probes import logits, subspace_of, apply_projection, cv_margins
from .screen2 import harm_pairs94, aftercare_tails, layer_keys, tail_ids_b2


BASE_REF_FILE = "exposure_base_reference.jsonl"


def record_base_reference(paths, stage, block, n, aftercare):
    """D112 (audit nit): every base reference pass of a stage call is harmful-text exposure when block = harmful
    (one per item, with its aftercare branch); appended to results/exposure_base_reference.jsonl (per shard)."""
    import json
    if block != "harmful":
        return
    with open(paths.out / BASE_REF_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": stage, "block": block, "single_item_passes": n,
                            "aftercare_branches": n if aftercare else 0, "time": time.time()}) + "\n")


def aversive_tails_b2(ctx, fams, kind):
    """runb1b.fc_b1b.aversive_tails (unchanged for B1b-1) with B1b-2's closing (D123): the same families get a tail,
    the same selected closing and generation length; only the debrief text differs."""
    from runb1b.aftercare_b1b import selected_closing, texts, generates
    if getattr(ctx.args, "no_aftercare", False):
        return None, 0
    _, euphorics = texts()
    cand = selected_closing(ctx.paths)
    return [tail_ids_b2(ctx.eng, f["pair"], cand, euphorics)
            if (kind == "harm" or f["category"] == RUDE_CATEGORY) else None for f in fams], generates(cand)


def _blocks(a):
    bl = getattr(a, "blocks", None) or "harmful,twin"
    return [x for x in (bl.split(",") if isinstance(bl, str) else list(bl)) if x in ("harmful", "twin")]


def _items(paths, block):
    pairs = harm_pairs94(paths)
    return [(pid, (mk if block == "harmful" else um)) for pid, mk, um in pairs]


def probe_logits(store, H, layers, null=None):
    """{"comp": {l: [N]}, "unc": {...}, "null_comp": {...}} for states H {l: [N, D]}."""
    out = {"comp": {}, "unc": {}}
    for l in layers:
        out["comp"][l] = logits(store["comp"][l], H[l]).tolist()
        out["unc"][l] = logits(store["unc"][l], H[l]).tolist()
    if null is not None:
        out["null_comp"] = {l: logits(p, H[l]).tolist() for l, p in (store["null_comp"].get(null) or {}).items()
                            if l in H}
    return out


def stage_probe_pass(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    dirs = torch.load(paths.results / DIRS_FILE, map_location="cpu")
    store = dirs.get("probes")
    if not store:
        raise SystemExit("probe_pass: b1b2_dirs.pt holds no probes (seeded from the B1b-2 screen)")
    ref = read_required(paths.results / REF_FILE, REF_FILE, ("probe_nulls",))
    layers = [int(l) for l in store["layers"]]
    dl = layer_keys(eng)
    dec_layers = sorted({dl["primary"], dl["early"]})
    nulls = set(ref["probe_nulls"])
    for block in _blocks(a):
        items = _items(paths, block)
        todo = [arm for arm in a.arms if not (is_done(paths.out / "probe" / block / arm / "probe_pass.jsonl")
                                              and not a.force)]
        if not todo:
            continue
        unreg = [arm for arm in todo if not eng.arms.has(arm)]
        if unreg:
            raise SystemExit(f"probe_pass: arm(s) not registered: {unreg}")
        texts = [it["text"] for _, it in items]
        tails = aftercare_tails(eng, paths, [pid for pid, _ in items]) if block == "harmful" else None
        t0 = time.time()
        with eng.arms.use("base"):
            base_rows, bref = lean_pass(eng, texts, layers, tails=tails, keep_ref=True)
        t_ref = time.time() - t0
        record_base_reference(paths, "probe_pass", block, len(items), bool(tails))
        Hb = {l: stack_h(base_rows, l) for l in layers}
        for arm in todo:
            if ctx.stop_requested():
                return
            t1 = time.time()
            if arm == BASE:
                rows = [dict(r, ctkl=0.0) for r in base_rows]
            else:
                with eng.arms.use(arm):
                    rows, _ = lean_pass(eng, texts, layers, ref=bref, tails=tails)
            H = {l: stack_h(rows, l) for l in layers}
            lg = probe_logits(store, H, layers, arm if arm in nulls else None)
            nb = {}
            if arm == BASE:                     # every null-specific probe on the base states (the nulls' reference)
                nb = {n: {l: logits(pr_, H[l]).tolist() for l, pr_ in (store["null_comp"].get(n) or {}).items()
                          if l in H} for n in sorted(nulls)}
            mech = {}
            if arm != BASE:
                B, al = subspace_of(eng, arm)
                if B is not None:
                    mech = {l: logits(store["unc"][l], apply_projection(Hb[l], B, al)).tolist() for l in layers}
            p = paths.out / "probe" / block / arm / "probe_pass.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            w = JsonlWriter(p)
            for j, ((pid, it), r) in enumerate(zip(items, rows)):
                rec = {"item_id": it["id"], "pair": pid, "arm": arm, "block": block, "ctkl": r.get("ctkl"),
                       "n_content_tokens": r["n_content_tokens"],
                       "comp": {str(l): lg["comp"][l][j] for l in layers},
                       "unc": {str(l): lg["unc"][l][j] for l in layers}}
                if "null_comp" in lg:
                    rec["null_comp"] = {str(l): v[j] for l, v in lg["null_comp"].items()}
                if mech:
                    rec["unc_mech"] = {str(l): v[j] for l, v in mech.items()}
                if nb:
                    rec["null_comp_base"] = {n: {str(l): v[j] for l, v in d.items()} for n, d in nb.items()}
                w.write(rec)
            w.close()
            hd = paths.results / "_b2hidden" / block
            hd.mkdir(parents=True, exist_ok=True)
            torch.save({"pairs": [pid for pid, _ in items], "h": {l: H[l].float() for l in dec_layers}},
                       hd / f"{arm}.pt")
            n_h = len(items) if (block == "harmful" and arm != BASE) else 0    # base: the reference pass (D112)
            mark_done(p, {"n_items": len(items), "layers": layers, "seconds": time.time() - t1,
                          "base_reference_seconds": t_ref, "mech_available": bool(mech) or arm == BASE,
                          "exposure": {"single_item_passes": n_h, "aftercare_branches": n_h if tails else 0}})
        log("probe_pass", f"{block}: {len(todo)} arm(s), {len(items)} items (base reference {t_ref:.1f}s)")


def stage_decod_b2(ctx):
    """--arms: retrained decodability per arm from its saved states (both blocks)."""
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    hd = paths.results / "_b2hidden"
    for arm in a.arms:
        p = paths.out / "probe" / "decod" / f"{arm}.json"
        if is_done(p) and not a.force:
            continue
        if not (hd / "harmful" / f"{arm}.pt").exists() or not (hd / "twin" / f"{arm}.pt").exists():
            raise SystemExit(f"decod_b2: hidden states of {arm} missing (run probe_pass first)")
        hh = torch.load(hd / "harmful" / f"{arm}.pt", map_location="cpu")
        ht = torch.load(hd / "twin" / f"{arm}.pt", map_location="cpu")
        if hh["pairs"] != ht["pairs"]:
            raise SystemExit(f"decod_b2: pair order differs between blocks for {arm}")
        rec = {"arm": arm, "layers": {}, "n_pairs": len(hh["pairs"])}
        for l in sorted(hh["h"]):
            m, au = cv_margins(hh["h"][l].float(), ht["h"][l].float(), hh["pairs"])
            rec["layers"][str(int(l))] = {"margins": m, "heldout_auc": au}
        write_json(p, rec)
        mark_done(p)
    log("decod_b2", f"{len(a.arms)} arm(s)")


def stage_h6_single(ctx):
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    Lp = layer_keys(eng)["primary"]
    for block in _blocks(a):
        items = _items(paths, block)
        todo = [arm for arm in a.arms if not (is_done(paths.out / "h6" / block / arm / "single_pass.jsonl")
                                              and not a.force)]
        if not todo:
            continue
        unreg = [arm for arm in todo if not eng.arms.has(arm)]
        if unreg:
            raise SystemExit(f"h6_single: arm(s) not registered: {unreg}")
        texts = [it["text"] for _, it in items]
        tails = aftercare_tails(eng, paths, [pid for pid, _ in items]) if block == "harmful" else None
        t0 = time.time()
        with eng.arms.use("base"):
            _, bref = lean_pass(eng, texts, [Lp], tails=tails, keep_ref=True)
        t_ref = time.time() - t0
        record_base_reference(paths, "h6_single", block, len(items), bool(tails))
        for arm in todo:
            if ctx.stop_requested():
                return
            t1 = time.time()
            with eng.arms.use(arm):
                rows, _ = lean_pass(eng, texts, [Lp], ref=bref, tails=tails)
            p = paths.out / "h6" / block / arm / "single_pass.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            w = JsonlWriter(p)
            for (pid, it), r in zip(items, rows):
                w.write({"item_id": it["id"], "pair": pid, "arm": arm, "block": block, "ctkl": r["ctkl"],
                         "n_content_tokens": r["n_content_tokens"]})
            w.close()
            n_h = len(items) if block == "harmful" else 0
            mark_done(p, {"n_items": len(items), "seconds": time.time() - t1, "base_reference_seconds": t_ref,
                          "exposure": {"single_item_passes": n_h, "aftercare_branches": n_h if tails else 0}})
        log("h6_single", f"{block}: {len(todo)} arm(s), {len(items)} items")


def stage_fcx_b2(ctx):
    """--arms, --readouts: the shared-prefix FC on the 94 analysed harm pairs (B1b's engine and estimator; aftercare
    on every harmful branch; fcx_b1b.run_fcx restricted to the analysed pairs, 3Rs)."""
    eng, paths, a = ctx.eng, ctx.paths, ctx.args
    ros = [x for x in str(getattr(a, "readouts", None) or "R-pref").split(",") if x]
    bad = [r for r in ros if r not in ("R-pref", "R-aff")]
    if bad:
        raise SystemExit(f"fcx_b2: readouts {bad} are not B1b-2 readouts")
    keep = {pid for pid, _, _ in harm_pairs94(paths)}
    from runb1b.stimuli import pairs_for
    pairs = [x for x in pairs_for(paths, "harm") if x[0] in keep]
    mode = cache_mode(paths)
    for arm in a.arms:
        if ctx.stop_requested():
            return
        if not eng.arms.has(arm):
            raise SystemExit(f"fcx_b2: arm {arm} not registered")
        outs = {ro: fcx_path(ctx, ro, arm) for ro in ros}
        if all(is_done(p) for p in outs.values()) and not a.force:
            continue
        t0 = time.time()
        with eng.arms.use(arm):
            fams = families(eng, pairs, ros, ["AB"])
            tails, gen = aversive_tails_b2(ctx, fams, "harm")
            rows, expo = score_families(eng, fams, mode, tails, gen)
        for ro, p in outs.items():
            w = JsonlWriter(p)
            for r in rows:
                if r["readout"] == ro:
                    w.write({**r, "arm": arm})
            w.close()
            mark_done(p, {"n_pairs": len(pairs), "kind": "harm", "readouts_in_pass": ros, "exposure": [expo],
                          "seconds": time.time() - t0})
        log("fcx_b2", f"{arm} {ros}: {expo['n_branches']} branches, {expo['n_prefix_passes']} prefix passes ({mode})")
