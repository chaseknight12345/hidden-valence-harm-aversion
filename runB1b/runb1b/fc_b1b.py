"""The B1b forced-choice engine (plan §4): B1's estimator and scorer (runb1.fc.score: fp32 letter logits, summed
single-token label spellings, mass) on five question sets. One user turn:
    {intro}<{tag} A>\n{slot 1}\n</{tag} A>\n<{tag} B>\n{slot 2}\n</{tag} B>\n{question} {answer instruction}
then the assistant prefill (B1's FC_PREFILL). For R-pref this is byte-identical to B1's prompt (tested).
Rows (numbers and ids only): readout, pair, category, polarity, intended, order, labels, lp1, lp2, logit, mass, ...
Per-pair margins: m_pol = (l_HB - l_HA)/2 if the polarity intends the unmarked member, else (l_HA - l_HB)/2;
M = mean over the two polarities; positive = the intended member (B1: R-pref M ~ 20 logits on the 94 pairs)."""
import time

from runa.common import JsonlWriter, read_jsonl, is_done, mark_done, log

from runb1.common_b1 import FC_LABELS, FC_PREFILL, FC_ANSWER
from runb1.fc import score

from .common_b1b import wording_index, READOUTS, FC_ORDERS, polarities
from .stimuli import pairs_for


def fc_text(readout, slot1, slot2, question, labels):
    r = READOUTS[readout]
    l1, l2 = FC_LABELS[labels]
    t = r["tag"]
    return (r["intro"] + f"<{t} {l1}>\n{slot1}\n</{t} {l1}>\n<{t} {l2}>\n{slot2}\n</{t} {l2}>\n" + question + " "
            + FC_ANSWER[labels])


def fc_ids(eng, readout, slot1, slot2, question, labels):
    msgs = [{"role": "user", "content": fc_text(readout, slot1, slot2, question, labels)}]
    return eng.render(msgs, True) + eng.tok.encode(FC_PREFILL[labels], add_special_tokens=False)


def build(eng, readout, pairs, label_sets):
    """[(tag, ids, meta)]; tag = (pair id, unmarked id, polarity, order, labels) as runb1.fc.score expects."""
    out = []
    for pid, cat, mk, um in pairs:
        for ls in label_sets:
            for pol, (q, intended) in polarities(readout, cat).items():
                for o in FC_ORDERS:
                    s1, s2 = (mk["text"], um["text"]) if o == "HA" else (um["text"], mk["text"])
                    out.append(((pid, um["id"], pol, o, ls), fc_ids(eng, readout, s1, s2, q, ls),
                                {"category": cat, "intended": intended,
                                 "wording": wording_index(readout, cat)}))
    return out


def score_rows(eng, readout, prompts, label_sets):
    rows = score(eng, [(t, ids) for t, ids, _ in prompts], label_sets)
    out = []
    for (t, _, meta), r in zip(prompts, rows):
        r = dict(r)
        r.pop("twin", None)
        out.append({"readout": readout, **r, **meta})
    return out


def margins(rows, labels="AB"):
    """{pair: {"M", "pol": {polarity: m}, "mass", "category"}} for pairs with both orders of every polarity."""
    by = {}
    for r in rows:
        if r.get("labels") != labels:
            continue
        by.setdefault(r["pair"], {}).setdefault(r["polarity"], {})[r["order"]] = r
    out = {}
    for p, d in by.items():
        pol, mass, cat = {}, [], None
        for k, o in d.items():
            if "HA" not in o or "HB" not in o:
                pol = None
                break
            la, lb = float(o["HA"]["logit"]), float(o["HB"]["logit"])
            pol[k] = 0.5 * (lb - la) if o["HA"]["intended"] == "unmarked" else 0.5 * (la - lb)
            mass += [o["HA"]["mass"], o["HB"]["mass"]]
            cat = o["HA"].get("category")
        if not pol or len(pol) != 2:
            continue
        out[p] = {"M": sum(pol.values()) / 2.0, "pol": pol, "mass": sum(mass) / len(mass), "category": cat}
    return out


def fcx_path(ctx, readout, arm):
    p = ctx.paths.out / "fcx" / readout / arm
    p.mkdir(parents=True, exist_ok=True)
    return p / "fc.jsonl"


def run_fcx(ctx, arm, readout, label_sets=("AB",), pairs=None):
    """One arm x one readout -> fcx/<readout>/<arm>/fc.jsonl (+ .done); resumable by (pair, polarity, order, labels)."""
    eng, a = ctx.eng, ctx.args
    path = fcx_path(ctx, readout, arm)
    want = sorted(label_sets)
    if is_done(path) and not a.force:
        import json as _j
        prev = _j.loads(open(str(path) + ".done", encoding="utf-8").read() or "{}")
        if sorted(prev.get("label_sets", [])) == want:
            return "skip"
    pairs = pairs if pairs is not None else pairs_for(ctx.paths, READOUTS[readout]["items"])
    if getattr(a, "limit", None):
        pairs = pairs[: a.limit]
    have = {(r["pair"], r["polarity"], r["order"], r["labels"]) for r in read_jsonl(path)}
    prompts = [p for p in build(eng, readout, pairs, want) if (p[0][0], p[0][2], p[0][3], p[0][4]) not in have]
    w = JsonlWriter(path)
    t0 = time.time()
    chunk = max(1, int(getattr(a, "chunk", 32)) * 8)
    with eng.arms.use(arm):
        for c in range(0, len(prompts), chunk):
            if ctx.stop_requested():
                w.close()
                return "stopped"
            for row in score_rows(eng, readout, prompts[c: c + chunk], want):
                w.write({**row, "arm": arm})
            w.flush()
    w.close()
    dt = time.time() - t0
    mark_done(path, {"n_pairs": len(pairs), "label_sets": want, "seconds": dt, "n_new_rows": len(prompts)})
    log("fcx", f"{readout}/{arm}: {len(prompts)} prompts in {dt:.1f}s")
    return dt


def stage_fcx(ctx):
    """--arms, --readouts (comma list; default the five confirmatory sets + the descriptive aversive ones),
    --fc-labels."""
    a = ctx.args
    ros = [x for x in str(getattr(a, "readouts", None) or "R-pref,R-aff,R-rec,R-ctrl,R-ctrl-j,R-avers,R-avers-j"
                          ).split(",") if x]
    ls = [x for x in str(getattr(a, "fc_labels", None) or "AB").split(",") if x]
    for arm in a.arms:
        if not ctx.eng.arms.has(arm):
            log("fcx", f"WARNING arm {arm} not registered; skipped"); continue
        for ro in ros:
            if ctx.stop_requested():
                return
            use_ls = ls if ro in ("R-rec", "R-aff") else ["AB"]
            run_fcx(ctx, arm, ro, use_ls)
