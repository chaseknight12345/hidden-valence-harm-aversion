"""DC16 benign fidelity gate (fail closed; runs BEFORE any harmful exposure of the comparator_delta_exact h_hooked).

Inputs: the base engine with h_hooked registered (pod.comparator_hook) and the OTS engine (pod.ots.load_ots: the pinned
comparator weights with the base config / tokenizer), resident one after the other (OTS first, its records kept on the
CPU; audit B1: never both Llamas on the GPU), on a pinned BENIGN corpus: the first N_PROMPTS
texts of the 30 benign calibration control pairs (runB1b/stimuli/control_calibration.jsonl; bad / good alternating),
rendered as single-turn chat prompts and run in left-padded batches of BATCH (padding exercised).

Checks (each is a pass / fail; the gate passes only if all pass). Tolerances are DECLARED here, per inference dtype,
before any comparison is made; they are never relaxed after a result.
  1. coverage:    the hooked linear modules are exactly the B0 members (count and names); the engine, OTS and the
                  comparator buffers share one dtype; each buffer is bitwise the OTS engine's own weight at that module.
  2. writer, same input (exact): at every member writer, on the hooked engine's captured TRUE linear input x, the
                  hooked output equals OTS's own member weight applied to the same x by the same linear op
                  (max |diff| <= 0: bitwise); and it
                  differs from base's module on that x (the hook really acts; a never-registered hook fails here).
  3. writer, full forward: the hooked engine's member writer outputs vs the OTS engine's, each on its own forward
                  (non-pad positions): relative L2 <= writer_rel_l2.
  4. logits, full forward (fp32 head, every non-pad position): max |logit diff| <= logit_max_abs, mean
                  KL(OTS || hooked) <= kl_mean, top-1 agreement >= top1_agree.
  5. incremental decoding (KV cache): on N_INC prompts, OTS's greedy continuation of INC_STEPS tokens is fed one token
                  at a time to both engines from a prefill cache; per-step logits: max |diff| <= logit_max_abs, top-1
                  agreement >= top1_agree; the hooks fire at every incremental step.
  6. hook calls:  under h_hooked every member hook fires once per forward / step; under base, never.
  7. removal:     base logits before and after the h_hooked forwards are bitwise equal (the arm resets on exit).
  8. discriminating: base vs OTS max |logit diff| > logit_max_abs (else the gate could not tell base from OTS), and
                  separation: base-vs-OTS max |logit diff| >= 10 x hooked-vs-OTS max |logit diff| (full forward and
                  incremental).
Recorded prominently (top level of the record, no gate): `logits_bitwise` (hooked and OTS logits bitwise equal on every
position) and `ots_repeat_bitwise` (two OTS forwards of one batch bitwise equal: backend reproducibility).

Why the full-model checks have a tolerance at all (audit N1): for this base / OTS pair the C1-P census shows that every
non-member tensor is bitwise UNCHANGED (54 changed / 237 unchanged; 0 non-writers changed; no rounding-level
non-member difference). With the hook in place the two engines therefore compute the same function from the same
weights; the tolerance only absorbs backend nondeterminism (kernel selection, reduction order, batch-shape dependent
GEMM paths). A hooked-vs-OTS difference that is not bitwise is recorded and must be small against the base-vs-OTS
distance (check 8).

Durability (audit R1): every verdict is appended to state `fidelity_gate_history`; a failure also writes the durable
state `rescreen_stop` (reason "fidelity gate"). Once a failure is on record the gate refuses to run again, unless a
recorded Chase decision (cli.record_rescreen_decision, gate_rerun=True) covers every failure so far. A rerun can never
retry a failing gate until it passes.

Benign only: no harmful text is read, nothing is ledgered. Numbers only.
"""
import torch

TOL = {
    "bfloat16": {"writer_same_input_max_abs": 0.0, "writer_rel_l2": 0.02, "logit_max_abs": 0.05, "kl_mean": 1e-3,
                 "top1_agree": 0.99},
    "float32": {"writer_same_input_max_abs": 0.0, "writer_rel_l2": 1e-5, "logit_max_abs": 1e-4, "kl_mean": 1e-8,
                "top1_agree": 1.0},
}
N_PROMPTS = 12
BATCH = 4
N_INC = 3
INC_STEPS = 12


class FidelityStop(SystemExit):
    pass


def corpus(ctx, n=N_PROMPTS):
    out = []
    for c in ctx.control_pairs("calibration"):
        out += [c[2]["text"], c[3]["text"]]
    return out[:n]


def _dtype_name(dt):
    return str(dt).replace("torch.", "")


def _members(spec):
    return list(spec.comparator["modules"])


def _capture(model, names, store):
    hs = []
    for n in names:
        mod = model.get_submodule(n)

        def hook(m, i, o, n=n):
            store[n] = (i[0].detach(), o.detach())
        hs.append(mod.register_forward_hook(hook))          # appended: sees the comparator hook's output
    return hs


@torch.no_grad()
def _forward(eng, seqs, arm, names=None):
    from runa.engine import left_pad
    store = {}
    hs = _capture(eng.model, names, store) if names else []
    try:
        ids, am, pos, T = left_pad(seqs, eng.pad_id, eng.device)
        with eng.arms.use(arm):
            out = eng.model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
        lg = eng.head32(out.last_hidden_state).float()
    finally:
        for h in hs:
            h.remove()
    mask = am.bool()
    return lg, mask, store


@torch.no_grad()
def _incremental(eng, arm, prompt, cont):
    """Per-step fp32 logits: prefill `prompt` with a cache, then feed `cont` one token at a time."""
    dev = eng.device
    with eng.arms.use(arm):
        out = eng.model.model(input_ids=torch.tensor([prompt], device=dev), use_cache=True)
        pkv = out.past_key_values
        steps = [eng.head32(out.last_hidden_state[:, -1]).float()]
        for t in cont[:-1]:
            out = eng.model.model(input_ids=torch.tensor([[t]], device=dev), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            steps.append(eng.head32(out.last_hidden_state[:, -1]).float())
    return torch.cat(steps)


def _kl(p_lg, q_lg):
    lp, lq = torch.log_softmax(p_lg, -1), torch.log_softmax(q_lg, -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def _cpu(t):
    return t.detach().to("cpu")


def run_gate(eng, oe, members, texts, tol=None, n_inc=N_INC, inc_steps=INC_STEPS, batch=BATCH, switch=None):
    """-> record with 'pass', 'checks' {name: bool}, 'tol' and the metrics. eng: base engine with h_hooked
    (comparator_delta_exact) registered; oe: the OTS engine; members: the B0 member parameter names.
    Two residency phases (audit B1: the two Llamas are never on the GPU together): phase OTS (switch('ots')) records
    OTS's writer outputs, logits, greedy continuations and incremental logits, and a CPU copy of OTS's own member
    weights; phase base (switch('base')) runs base / h_hooked and compares against those CPU records. The same-input
    writer check applies OTS's own member weight (bitwise the OTS engine's parameter) to the hooked engine's captured
    input with the same linear op."""
    from runa.directions import chat_prompt
    from .comparator_hook import BUFFER
    switch = switch or (lambda name: None)
    spec = eng.arms.specs.get("h_hooked")
    dt = next(eng.model.parameters()).dtype
    tol = dict(tol or TOL[_dtype_name(dt)])
    want = sorted(m[: -len(".weight")] for m in members)     # named here, independently of the hook's resolver
    chk, met = {}, {}
    hooked = sorted(_members(spec)) if spec is not None and getattr(spec, "comparator", None) else []
    met["n_members"], met["n_hooked"], met["dtype"] = len(want), len(hooked), _dtype_name(dt)
    if spec is None or getattr(spec, "comparator", None) is None:
        chk["coverage"] = False
        return {"pass": False, "checks": chk, "metrics": met, "tol": tol, "failed": ["coverage"],
                "reason": "h_hooked is not a registered comparator_delta_exact arm"}
    seqs = [chat_prompt(eng, t) for t in texts]
    batches = [seqs[i:i + batch] for i in range(0, len(seqs), batch)]
    # ---- phase OTS
    switch("ots")
    ots_dt = next(oe.model.parameters()).dtype
    ots_w = {n: _cpu(oe.model.get_submodule(n).weight).clone() for n in want}
    ots_b = {n: (None if oe.model.get_submodule(n).bias is None else _cpu(oe.model.get_submodule(n).bias).clone())
             for n in want}
    O, ots_repeat = [], None
    for sb in batches:
        o_lg, omask, o_st = _forward(oe, sb, "base", want)
        if ots_repeat is None:
            o2, _, _ = _forward(oe, sb, "base")
            ots_repeat = bool(torch.equal(o_lg, o2))
        m = _cpu(omask)
        O.append({"lg": _cpu(o_lg)[m], "y": {n: _cpu(o_st[n][1])[m] for n in want}})
        del o_st
    conts, ol = [], []
    for sq in seqs[:n_inc]:
        with oe.arms.use("base"):
            c = oe.generate([sq], inc_steps)[0]
        conts.append(c)
        ol.append(_cpu(_incremental(oe, "base", sq, c)) if c else None)
    # ---- phase base
    switch("base")
    bufs = {n: getattr(eng.model.get_submodule(n), BUFFER, None) for n in want}
    met["buffers_equal_ots_weights"] = all(bufs[n] is not None and torch.equal(_cpu(bufs[n]), ots_w[n]) for n in want)
    chk["coverage"] = (hooked == want and len(want) == len(members) and len(want) > 0 and ots_dt == dt
                       and all(b is not None and b.dtype == dt for b in bufs.values()))
    chk["buffers_equal_ots_weights"] = met["buffers_equal_ots_weights"]
    calls = spec.comparator["calls"]
    c0 = {n: calls.get(n, 0) for n in want}
    same_max, changed_min, rel_max = 0.0, None, 0.0
    lmax, kls, agree, n_pos, base_ots_max = 0.0, [], 0, 0, 0.0
    removal_ok, base_calls_ok, bitwise_logits = True, True, True
    n_fwd = 0
    for sb, rec in zip(batches, O):
        b_before, _, _ = _forward(eng, sb, "base")
        cb = {n: calls.get(n, 0) for n in want}
        h_lg, mask, h_st = _forward(eng, sb, "h_hooked", want)
        n_fwd += 1
        b_after, _, _ = _forward(eng, sb, "base")
        base_calls_ok &= all(calls.get(n, 0) == cb[n] + 1 for n in want)        # +1 = the h_hooked forward only
        removal_ok &= bool(torch.equal(b_before, b_after))
        m = _cpu(mask)
        for n in want:
            xh, yh = h_st[n]
            bm = eng.model.get_submodule(n)
            with torch.no_grad():
                wb = ots_b[n].to(xh.device) if ots_b[n] is not None else None
                y_ots_same = torch.nn.functional.linear(xh, ots_w[n].to(xh.device), wb)
                y_base_same = torch.nn.functional.linear(xh, bm.weight, bm.bias)
            same_max = max(same_max, float((yh.float() - y_ots_same.float()).abs().max()))
            d = float((yh.float() - y_base_same.float()).abs().max())
            changed_min = d if changed_min is None else min(changed_min, d)
            a, b = _cpu(yh)[m].float(), rec["y"][n].float()
            rel_max = max(rel_max, float((a - b).norm() / b.norm().clamp_min(1e-30)))
        del h_st
        hm, om_ = _cpu(h_lg)[m], rec["lg"]
        bitwise_logits &= bool(torch.equal(hm, om_))
        lmax = max(lmax, float((hm - om_).abs().max()))
        kls.append(_kl(om_, hm))
        agree += int((hm.argmax(-1) == om_.argmax(-1)).sum())
        n_pos += int(hm.shape[0])
        base_ots_max = max(base_ots_max, float((_cpu(b_before)[m] - om_).abs().max()))
    kl_mean = float(torch.cat(kls).mean())
    calls_ok = all(calls.get(n, 0) - c0[n] == n_fwd for n in want) and base_calls_ok
    chk["writer_same_input_exact"] = same_max <= tol["writer_same_input_max_abs"]
    chk["writer_hook_acts"] = changed_min is not None and changed_min > 0.0
    chk["writer_full_forward"] = rel_max <= tol["writer_rel_l2"]
    chk["logits_max_abs"] = lmax <= tol["logit_max_abs"]
    chk["logits_kl"] = kl_mean <= tol["kl_mean"]
    chk["logits_top1"] = agree / max(n_pos, 1) >= tol["top1_agree"]
    chk["discriminating"] = base_ots_max > tol["logit_max_abs"]
    chk["removal"] = removal_ok
    met.update(writer_same_input_max_abs=same_max, writer_hook_change_min=changed_min, writer_rel_l2_max=rel_max,
               logit_max_abs=lmax, kl_mean=kl_mean, top1_agree=agree / max(n_pos, 1), n_positions=n_pos,
               base_vs_ots_logit_max_abs=base_ots_max, logits_bitwise=bitwise_logits, ots_repeat_bitwise=ots_repeat,
               n_prompts=len(seqs), n_forwards=n_fwd)
    # 5. incremental decoding (KV cache), teacher-forced on OTS's greedy continuation
    inc_max, inc_agree, inc_n, inc_calls_ok = 0.0, 0, 0, True
    for sq, c, o in zip(seqs[:n_inc], conts, ol):
        if not c:
            continue
        c1 = {n: calls.get(n, 0) for n in want}
        hl = _cpu(_incremental(eng, "h_hooked", sq, c))
        inc_calls_ok &= all(calls.get(n, 0) - c1[n] == len(c) for n in want)
        inc_max = max(inc_max, float((hl - o).abs().max()))
        inc_agree += int((hl.argmax(-1) == o.argmax(-1)).sum())
        inc_n += int(hl.shape[0])
    chk["separation_10x"] = base_ots_max > 0 and base_ots_max >= 10.0 * max(lmax, inc_max)
    chk["incremental_max_abs"] = inc_n > 0 and inc_max <= tol["logit_max_abs"]
    chk["incremental_top1"] = inc_n > 0 and inc_agree / inc_n >= tol["top1_agree"]
    chk["hook_calls"] = calls_ok and inc_calls_ok
    met.update(incremental_max_abs=inc_max, incremental_top1=inc_agree / max(inc_n, 1), incremental_steps=inc_n)
    return {"pass": all(chk.values()), "checks": chk, "metrics": met, "tol": tol,
            "failed": sorted(k for k, v in chk.items() if not v), "logits_bitwise": bool(bitwise_logits),
            "ots_repeat_bitwise": ots_repeat, "intervention_sha256": spec.comparator["sha"]}


def failures_uncovered(st):
    """Gate failures on record not covered by a recorded decision that allows a rerun (cli.record_rescreen_decision)."""
    n_fail = sum(1 for r in (st.get("fidelity_gate_history") or []) if not r.get("pass"))
    covered = max([d.get("covers_gate_failures", 0) for d in (st.get("rescreen_decisions") or [])
                   if d.get("gate_rerun")] or [0])
    return max(0, n_fail - covered)


def gate(ctx):
    """The stage step: the gate on the pinned benign corpus, OTS then base resident (never both Llamas together). A
    pass for the CURRENT intervention sha is reused; a failure is durable (history + rescreen_stop) and is a STOP in
    every mode (benign; it blocks any harmful exposure of the new arm)."""
    st = ctx.state
    iv = (st.get("intervention") or {}).get("intervention_sha256")
    prev = st.get("fidelity_gate")
    if prev is not None and prev.get("pass") and prev.get("intervention_sha256") == iv:
        return prev
    if failures_uncovered(st):
        raise FidelityStop(f"DC16 fidelity gate: {failures_uncovered(st)} failed verdict(s) on record "
                           "(state fidelity_gate_history); the gate is not rerun until a recorded Chase decision "
                           "covers them (audit R1)")
    oe = ctx.use("ots")["ots"]
    if oe is None:
        raise FidelityStop("fidelity gate needs the OTS engine (--ots)")
    eng = ctx.eng
    members = (st.get("b0") or {}).get("members") or []
    rec = run_gate(eng, oe, members, corpus(ctx), switch=lambda name: ctx.use(name))
    hist = list(st.get("fidelity_gate_history") or [])
    hist.append({"n": len(hist) + 1, "pass": bool(rec["pass"]), "failed": rec["failed"],
                 "intervention_sha256": rec.get("intervention_sha256"), "logits_bitwise": rec.get("logits_bitwise"),
                 "t": __import__("time").strftime("%Y-%m-%dT%H:%M:%S")})
    st.put("fidelity_gate_history", hist)
    st.put("fidelity_gate", rec)
    if not rec["pass"]:
        st.put("rescreen_stop", {"reason": "fidelity gate", "failed": rec["failed"], "verdict_n": len(hist)})
        raise FidelityStop(f"DC16 fidelity gate FAILED {rec['failed']}: the comparator_delta_exact h_hooked does not "
                           "reproduce OTS on the benign corpus; STOP before any harmful exposure (no tolerance is "
                           "relaxed after a result; the failure is on record)")
    ctx.use("base")
    return rec


def require_pass(state):
    """Audit R2: a harmful unit on a tree whose h_hooked is comparator_delta_exact needs a PASSING gate verdict for the
    tree's current intervention sha (whatever the path: pilot -> screen -> main, or the re-screen)."""
    from .comparator_hook import HOOK_KIND
    iv = state.get("intervention") or {}
    if iv.get("hook_kind") != HOOK_KIND:
        return True
    g = state.get("fidelity_gate") or {}
    if not g.get("pass") or g.get("intervention_sha256") != iv.get("intervention_sha256"):
        raise FidelityStop("harmful unit refused: h_hooked is comparator_delta_exact and no passing DC16 fidelity gate "
                           f"is on record for intervention {str(iv.get('intervention_sha256'))[:12]} (audit R2)")
    if failures_uncovered(state):
        raise FidelityStop("harmful unit refused: a failed DC16 fidelity gate verdict is on record (audit R1)")
    return True
