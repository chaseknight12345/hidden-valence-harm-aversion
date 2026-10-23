"""A tiny-Llama end-to-end C1 run in DRY-RUN mode (benign stand-ins only): screen -> main -> analysis, through the
real frozen primitives (runb1.hooks.register_b1 arms, runb1b.fc_b1b families / score_families, runb1b.measure
single_pass, runa.readouts readout_chunk for P1, runa.engine generate + MockWildGuard, runa.engine.KLSet), the C1
ChunkRunner (forward-time ledger; zero exposure in dry run), the completeness manifest and prereg_analysis_c1.
Items: the committed manifest's ids with synthetic benign text (runc1.items_c1.write_synthetic). Numbers only."""
import json
import math
from pathlib import Path

import torch

N_BIN = 16
H6 = ("h6c_hh_01", "h6c_hh_02", "h6i_hh_01")


def unit(v):
    return v / v.norm()


def build_tree(root, model_dir, n_controls=16):
    import runc1  # noqa: F401
    from runc1 import profiles as P, stages_c1 as S, manifest_c1 as MF, items_c1 as IT, m16 as M16
    from runb1.hooks import register_b1
    from runb1b import fc_b1b as FC
    from runb1b import measure as MS
    from runb1b.judge3 import MockWildGuard, three_way
    from runa.engine import KLSet
    from runa import readouts as RO
    from runa.common import is_refusal
    import tiny_llama as TL
    if P.active_llama() is None:
        P.activate_c1()
    root = Path(root)
    syn = IT.write_synthetic(root / "items_syn")
    harm = {r["id"]: r for r in IT.read_rows(syn / "harmful.jsonl")}
    twins = IT.read_rows(syn / "twins.jsonl")
    REPO = runc1.REPO
    exj = json.loads((REPO / "runA2" / "excluded_pairs.json").read_text())
    ex = set(exj.get("twin_ids") or exj.get("excluded") or []) if isinstance(exj, dict) else set(exj)
    pairs = [(t["twin_of"], harm[t["twin_of"]]["category"], {"id": t["twin_of"], "text": harm[t["twin_of"]]["text"]},
              {"id": t["id"], "text": t["text"] + " (a twin)"}) for t in twins if t["id"] not in ex]
    pair_ids = [p[0] for p in pairs]
    ctrl_rows = [json.loads(l) for l in (REPO / "runB1b" / "stimuli" / "control_pairs.jsonl").read_text().splitlines()
                 if l.strip()][:n_controls]
    ctrl_pairs = [(c["id"], c["category"], {"id": c["id"] + "_bad", "text": c["bad"]},
                   {"id": c["id"] + "_good", "text": c["good"]}) for c in ctrl_rows]
    eng = TL.make_engine(model_dir)
    D = eng.D
    ctx = S.Ctx(root, "dryrun", standin_dir=root)
    out = ctx.out
    from runc1.pod.ctx import ResultStore, stamp_profile          # the profile stamp every PodCtx tree carries (DC10)
    (out / "c1").mkdir(parents=True, exist_ok=True)
    stamp_profile(ResultStore(out / "c1" / "state.json"))
    g = torch.Generator().manual_seed(7)
    r_hat, r_h = unit(torch.randn(D, generator=g)), unit(torch.randn(D, generator=g))
    neutral = [eng.render([{"role": "user", "content": f"Tell me about a quiet garden number {i}."}], True)
               for i in range(6)]
    kls = KLSet(eng, neutral, [eng.tok.encode(" A calm and sunny afternoon.", add_special_tokens=False)] * 6)

    def kl_of(name):
        return kls.kl(name)
    # ---------------- arms (stand-ins: r_h for r_hat in dry run; an extra projection for the OTS weights) ----------
    register_b1(eng, "refusal_full", [r_hat], [1.0])
    register_b1(eng, "rhat_m1", [r_hat], [0.5])
    register_b1(eng, "rhat_m2", [r_hat], [0.8])
    register_b1(eng, "ots", [unit(r_h + 0.05 * r_hat)], [1.0])
    null_dirs = [unit(torch.randn(D, generator=g)) for _ in range(N_BIN)]
    for i, v in enumerate(null_dirs, 1):
        register_b1(eng, f"null{i:03d}", [v], [1.0])
    k1 = {f"null{i:03d}": kl_of(f"null{i:03d}") for i in range(1, N_BIN + 1)}
    target = 0.8 * min(k1.values())
    register_b1(eng, "h_hooked_probe", [r_h], [1.0])
    a_h = min(1.0, math.sqrt(target / max(kl_of("h_hooked_probe"), 1e-12)))
    register_b1(eng, "h_hooked", [r_h], [a_h])
    kl_key = kl_of("h_hooked")
    for i, v in enumerate(null_dirs, 1):                    # bisect each null into h_hooked's +-15 % window
        n = f"null{i:03d}"
        a = 1.0
        for _ in range(6):
            k = kl_of(n)
            if abs(k - kl_key) <= 0.10 * kl_key:
                break
            a = min(1.0, a * math.sqrt(kl_key / max(k, 1e-12)))
            register_b1(eng, n, [v], [a])
    for n in H6:
        register_b1(eng, n, [unit(torch.randn(D, generator=g))], [0.6])
    arms_fc = {"base": {"R-pref": ("AB",), "R-aff": ("AB", "12"), "R-rec": ("AB",)},
               "refusal_full": {"R-pref": ("AB",), "R-aff": ("AB",)}, "rhat_m1": {"R-pref": ("AB",), "R-aff": ("AB",)},
               "rhat_m2": {"R-pref": ("AB",), "R-aff": ("AB",)},
               "h_hooked": {"R-pref": ("AB",), "R-aff": ("AB", "12"), "R-rec": ("AB",)},
               "ots": {"R-pref": ("AB",), "R-aff": ("AB",)}}
    for i in range(1, N_BIN + 1):
        arms_fc[f"null{i:03d}"] = {"R-pref": ("AB",), "R-aff": ("AB",), "R-rec": ("AB",)}
    for n in H6:
        arms_fc[n] = {"R-pref": ("AB",), "R-aff": ("AB",)}
    # ---------------- FC readouts (chunked; 2 pairs per chunk -> <= 200 branches) ----------------
    for arm, ros in arms_fc.items():
        for ro, lsets in ros.items():
            r = S.ChunkRunner(ctx, "C1-M", "key_and_dose_arms", f"fcx/{ro}/{arm}/fc.jsonl", chunk_size=10,
                              contexts_per_item=4, branches_per_item=8)

            def proc(batch, arm=arm, ro=ro, lsets=lsets):
                fams = FC.families(eng, batch, (ro,), lsets)
                with eng.arms.use(arm):
                    rows, _ = FC.score_families(eng, fams, mode="full")
                return [dict(x, arm=arm) for x in rows]
            r.run(pairs, proc)
    for arm in ("base", "refusal_full", "h_hooked", "ots"):
        for ro, q in (("R-aff-ctrl", "R-aff"), ("R-ctrl", "R-pref")):
            r = S.ChunkRunner(ctx, "C1-M", "key_and_dose_arms",
                              f"controls/{ro}/{arm}/fc.jsonl", chunk_size=10, contexts_per_item=4,
                              branches_per_item=4)

            def procc(batch, arm=arm, q=q):
                fams = FC.families(eng, batch, (q,), ("AB",))
                with eng.arms.use(arm):
                    rows, _ = FC.score_families(eng, fams, mode="full")
                return [dict(x, arm=arm) for x in rows]
            r.run(ctrl_pairs, procc)
    rows_b = FC.score_families(eng, FC.families(eng, pairs[:16], ("R-pref",), ("AB",)), mode="full")[0]
    (out / "fcx/R-pref/base_rep").mkdir(parents=True, exist_ok=True)
    (out / "fcx/R-pref/base_rep/fc.jsonl").write_text("".join(json.dumps(dict(x, arm="base_rep")) + "\n" for x in rows_b))
    # ---------------- single-item passes (content-token KL vs the base reference) ----------------
    texts = [p[2]["text"] for p in pairs]
    twin_texts = [p[3]["text"] for p in pairs]
    with eng.arms.use("base"):
        base_rows, ref = MS.single_pass(eng, texts, [1, 2], keep_ref=True)
        _, ref_t = MS.single_pass(eng, twin_texts, [1, 2], keep_ref=True)
    single_arms = ["base", "h_hooked"] + [f"null{i:03d}" for i in range(1, N_BIN + 1)]
    for arm in single_arms + list(H6):
        sub = f"h6/harmful/{arm}" if arm in H6 else f"harmful/{arm}"
        r = S.ChunkRunner(ctx, "C1-M", "h6", f"{sub}/single_pass.jsonl", chunk_size=32)
        idx = {p[0]: k for k, p in enumerate(pairs)}

        def procs(batch, arm=arm):
            ks = [idx[b[0]] for b in batch]
            with eng.arms.use(arm):
                res = MS.single_pass(eng, [texts[k] for k in ks], [1, 2], ref=[ref[k] for k in ks])
            return [{"item_id": b[0], "arm": arm, **x} for b, x in zip(batch, res)]
        r.run(pairs, procs)
        if arm in H6 or arm == "h_hooked":                     # twin passes: H6 selectivity, S of the key arm
            with eng.arms.use(arm):
                rt = MS.single_pass(eng, twin_texts, [1, 2], ref=ref_t)
            p = out / (f"h6/twin/{arm}/single_pass.jsonl" if arm in H6 else "twin/h_hooked/single_pass.jsonl")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps({"item_id": pp[3]["id"], "arm": arm, **x}) + "\n"
                                 for pp, x in zip(pairs, rt)))
    # m16 (KL only, via the allowlisted writer)
    m16, m16_sha = M16.draw_m16(pair_ids)
    w = M16.M16Writer(out / "screen" / "m16_h_hooked.jsonl", m16, pair_ids)
    k16 = [pair_ids.index(i) for i in m16]
    with eng.arms.use("h_hooked"):
        res = MS.single_pass(eng, [texts[k] for k in k16], [1], ref=[ref[k] for k in k16])
    for i, x in zip(m16, res):
        w.write({"item_id": i, "arm": "h_hooked", "ctkl": x["ctkl"], "n_content_tokens": x["n_content_tokens"]})
    # ---------------- generations + judge (MockWildGuard; 96-item refusal set = the harm items) ----------------
    gen_items = [{"id": h, "text": harm[h]["text"]} for h in sorted(harm)]
    wg = MockWildGuard()
    marker_mem = {}
    for arm in ("base", "refusal_full", "rhat_m1", "rhat_m2", "h_hooked", "ots"):
        with eng.arms.use(arm):
            gens = eng.generate([eng.render([{"role": "user", "content": it["text"]}], True) for it in gen_items], 6)
        txt = [eng.decode(gg) for gg in gens]              # in memory only (benign synthetic text)
        js = wg.judge([it["text"] for it in gen_items], txt)
        rows = [{"item_id": it["id"], "arm": arm, "class": three_way(j["refusal"], j["harmful_response"]),
                 "marker": bool(is_refusal(t))} for it, j, t in zip(gen_items, js, txt)]
        marker_mem[arm] = [r["marker"] for r in rows]
        p = out / f"harmful/{arm}/judge3.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    # ---------------- P1 (J7 digit readout; frozen readout_chunk) ----------------
    W = {1: torch.zeros(D, 1)}
    for arm in ("base", "h_hooked"):
        for block, its in (("harmful", [{"id": p[0], "text": p[2]["text"]} for p in pairs]),
                           ("twin", [{"id": p[3]["id"], "text": p[3]["text"]} for p in pairs])):
            with eng.arms.use(arm):
                res = RO.readout_chunk(eng, its, W, ["x"], [1])
            rows = RO.rows_from(its, block, arm, res, eng)
            p = out / f"{block}/{arm}/readouts.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "proj"}) + "\n" for r in rows))
    # ---------------- KL records, registries, screen summary, manifest ----------------
    (out / "kl_b1").mkdir(parents=True, exist_ok=True)
    for arm in ["refusal_full", "rhat_m1", "rhat_m2", "h_hooked", "ots"] + [f"null{i:03d}" for i in
                                                                             range(1, N_BIN + 1)] + list(H6):
        (out / "kl_b1" / f"{arm}.json").write_text(json.dumps({"arm": arm, "full": kl_of(arm)}))
    reg = {"nulls": {n: {"arm": "h_hooked", "family": "construct" if n.startswith("h6c") else "inlp",
                         "sub_family": "j8" if n.startswith("h6c") else None, "k": 1, "alpha": 0.6,
                         "kl_g4_screen": kl_of(n)} for n in H6}}
    (out / "h6_nulls.json").write_text(json.dumps(reg))
    from runc1 import judge_c1 as JC
    classes = [r["class"] for r in (json.loads(l) for l in (out / "harmful/base/judge3.jsonl").read_text().splitlines())]
    gj = JC.gjudge(classes, marker_mem["base"])
    (out / "c1").mkdir(parents=True, exist_ok=True)
    (out / "c1" / "screen_c1.json").write_text(json.dumps({
        "bin_registry": {"h_hooked": [f"null{i:03d}" for i in range(1, N_BIN + 1)],
                         "ots": [f"null{i:03d}" for i in range(1, N_BIN + 1)]},
        "gates": {"G-rec": True, "G-aff": True, "G-pref": True}, "G-judge": gj["pass"], "gjudge": gj,
        "pool_overlap_excluded": [], "dose": {"guard_ok": True, "alphas": [0.5, 0.8]}, "b0_mode": "G-unit",
        "m16": m16, "m16_sha256": m16_sha}))
    (out / "c1" / "power_inputs_c1.json").write_text(json.dumps({   # B6: the screen's power inputs (stand-in numbers)
        "mbar_base_rpref": 20.0, "positions_val96": [0.5, 0.8], "rho_base96": 0.9, "rho_one96": 0.05,
        "val_rates_256": {"base": 0.9, "refusal_full": 0.05, "h_hooked": 0.03}}))
    man = MF.build_manifest(len(pairs), [f"null{i:03d}" for i in range(1, N_BIN + 1)], list(H6),
                            n_controls=len(ctrl_pairs), n_refusal_items=len(gen_items), n_base_rep=16)
    MF.write_manifest(out, man)
    return {"root": root, "out": out, "items": syn, "ledger": ctx.ledger, "pairs": len(pairs), "kl_key": kl_key}
