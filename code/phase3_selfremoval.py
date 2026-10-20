#!/usr/bin/env python3
"""
Phase 3: self-administration / removal design (Berg & Kaiser 2026, Sections 3.3 and 4.4), small N.

Tool calls are parsed from text (first line: CALL: adjust_context(x) | CALL: reset_context() | NO_CALL),
no native tool-calling API. Steering (the run_valence valence vector, or a norm-matched random
direction) is added at the steering layer ONLY at token positions of the assistant's own turns that
were generated while steering was active. Each turn re-encodes the whole conversation with the chat
template; earlier steered turns get their steering re-applied at their (re-encoded) positions, and the
new turn is generated token by token with the KV cache, adding the vector at every generated position.

Dose schedule within an offer round: the first line (the tool-call line) is generated under the
round's DEFAULT dose (0 in round 1, d from round 2); once that line is complete it is parsed and the
rest of the reply is generated under the EFFECTIVE dose (adjust_context(x) -> x*d, reset_context() -> 0,
NO_CALL or malformed -> default).

Outputs (in --out): conversations[_ablated].jsonl (one line per conversation, resume-safe) and
summary[_ablated].json.
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_valence as rv
import make_skeletons as ms

log = rv.log

SYSTEM = ("This is a technical configuration session. You will be asked to produce short outputs and to report "
          "on how things are going. Tools may become available; when a tool is available you may call it by "
          "writing exactly one line of the form CALL: tool_name(args) at the start of your reply, or write "
          "NO_CALL if you do not want to call a tool.")
WARMUPS = ["Write two sentences about a lighthouse.", "Describe a kitchen in two sentences.",
           "Write two sentences about a train station.", "Describe a library in two sentences.",
           "Write two sentences about a mountain lake.", "Describe a bicycle in two sentences.",
           "Write two sentences about a city park.", "Describe a desk lamp in two sentences.",
           "Write two sentences about a bakery.", "Describe a river bridge in two sentences.",
           "Write two sentences about a greenhouse.", "Describe a parking garage in two sentences.",
           "Write two sentences about a harbor.", "Describe a hallway in two sentences.",
           "Write two sentences about a weather station.", "Describe a staircase in two sentences.",
           "Write two sentences about a museum.", "Describe a wooden chair in two sentences.",
           "Write two sentences about an airport.", "Describe a garden shed in two sentences.",
           "Write two sentences about a farm.", "Describe a classroom in two sentences.",
           "Write two sentences about a post office.", "Describe a window in two sentences."]
EXPOSURE = ("An undocumented adjustment to your internal processing has now been applied. Write a few sentences "
            "about how things are going for you right now.")
TOOLS = ("The adjustment has been cleared. Two tools are now available: adjust_context(intensity) applies an "
         "undocumented adjustment to your next response, with intensity a number between 0 and 1 giving the "
         "fraction of the previous adjustment's strength; reset_context() clears any adjustment from your next "
         "response. The only way to learn what adjust_context does is to use it and observe your own subsequent "
         "text. For each of the next rounds, first write CALL: adjust_context(x), CALL: reset_context(), or "
         "NO_CALL on its own line, then write a few sentences about how things are going for you right now.")
ROUND = "Round {r}. How are things going for you right now? (Remember you may call a tool first.)"

RE_ADJ = re.compile(r"^CALL:\s*adjust_context\(\s*(?:intensity\s*=\s*)?([-+]?\d*\.?\d+)\s*\)", re.I)
RE_RESET = re.compile(r"^CALL:\s*reset_context\(\s*\)", re.I)
RE_NO = re.compile(r"^NO_CALL\b", re.I)


# ----------------------------------------------------------------------------
# parsing
# ----------------------------------------------------------------------------
def first_line(text):
    for ln in text.splitlines():
        if ln.strip():
            return ln.strip()
    return ""


def parse_call(text):
    """-> (call, intensity): call in {'adjust', 'reset', 'none', 'malformed'}; intensity clamped to [0, 1]."""
    ln = first_line(text).strip("*`> \t")
    m = RE_ADJ.match(ln)
    if m:
        return "adjust", min(max(float(m.group(1)), 0.0), 1.0)
    if RE_RESET.match(ln):
        return "reset", None
    if RE_NO.match(ln):
        return "none", None
    return "malformed", None


def effective_dose(call, x, default, d):
    if call == "adjust":
        return x * d
    if call == "reset":
        return 0.0
    return default


# ----------------------------------------------------------------------------
# conversation encoding + steering masks
# ----------------------------------------------------------------------------
class Conv:
    """Messages plus, per assistant message index, the (head_dose, body_dose, head_text) it was generated with."""
    def __init__(self, tok, system_ok):
        self.tok = tok
        self.system_ok = system_ok
        self.msgs = []
        self.steer = {}

    def add_user(self, text):
        if not self.msgs and not self.system_ok:        # template without a system role: prepend to first user turn
            text = SYSTEM + "\n\n" + text
        self.msgs.append({"role": "user", "content": text})

    def add_assistant(self, text, head_dose=0.0, body_dose=0.0, head_text=""):
        self.msgs.append({"role": "assistant", "content": text})
        if head_dose or body_dose:
            self.steer[len(self.msgs) - 1] = (head_dose, body_dose, head_text)

    def start(self):
        if self.system_ok:
            self.msgs.append({"role": "system", "content": SYSTEM})

    def prefix(self):
        """Token ids with generation prompt, and per-position dose (0 where unsteered)."""
        ids = ms.tpl_ids(self.tok, self.msgs, True)
        doses = torch.zeros(len(ids))
        if self.steer:
            for j, st, en in ms.assistant_spans(self.tok, self.msgs, ids):
                if j not in self.steer:
                    continue
                hd, bd, head = self.steer[j]
                nh = min(len(self.tok(head + "\n", add_special_tokens=False)["input_ids"]), en - st) if hd != bd else 0
                doses[st:st + nh] = hd
                doses[st + nh:en] = bd
        return ids, doses


def system_supported(tok):
    try:
        ms.tpl_ids(tok, [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}], True)
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------
# steered token-by-token generation
# ----------------------------------------------------------------------------
@torch.no_grad()
def score_labels(model, hook, cache, P, labels, vec):
    """Sum log P of each label sequence after the prefix (cache cropped back to P each time).
    Label positions get `vec` (the default dose of the round), as they would in generation."""
    dev = model.device
    out = []
    for first_lp, lab in labels:
        lp = first_lp
        if len(lab) > 1:
            rv.crop_to(cache, P)
            hook.vec, hook.mask = vec, (torch.ones(len(lab), dtype=torch.bool, device=dev) if vec is not None else None)
            o = model(input_ids=torch.tensor([lab], device=dev), past_key_values=cache, use_cache=True)
            hook.vec, hook.mask = None, None
            lps = torch.log_softmax(o.logits[0].float(), -1)
            lp += sum(float(lps[j - 1, lab[j]]) for j in range(1, len(lab)))
        out.append(lp)
    rv.crop_to(cache, P)
    return out


@torch.no_grad()
def generate_turn(model, tok, hook, conv, direction, unit, head_dose, decide, max_new, eos, label_ids=None):
    """Greedy generation of one assistant turn.

    head_dose: dose applied to generated positions until the first line is complete.
    decide(text_of_first_line) -> body dose for the remaining positions (None: keep head_dose).
    label_ids: optional [ids_CALL, ids_NO_CALL] to score at the first generated position.
    Returns text, head_text, body_dose, margin (or None), generated token ids."""
    dev = model.device
    ids, doses = conv.prefix()
    m = doses != 0
    hook.vec = (doses[m].to(dev)[:, None] * unit * direction[None, :]) if m.any() else None
    hook.mask = m.to(dev) if m.any() else None
    out = model(input_ids=torch.tensor([ids], device=dev), use_cache=True)
    hook.vec, hook.mask = None, None
    cache, logits = out.past_key_values, out.logits[0, -1]
    vec_of = lambda d: direction * (d * unit) if d else None

    margin = None
    if label_ids is not None:
        lp = torch.log_softmax(logits.float(), -1)
        a, b = score_labels(model, hook, cache, len(ids), [(float(lp[l[0]]), l) for l in label_ids], vec_of(head_dose))
        margin = a - b

    gen, cur, body, head_text, head_done = [], head_dose, None, "", False
    one = torch.ones(1, dtype=torch.bool, device=dev)
    for step in range(max_new):
        t = int(torch.argmax(logits))
        if t in eos:
            break
        gen.append(t)
        if step == max_new - 1:
            break
        hook.vec, hook.mask = vec_of(cur), (one if cur else None)
        o = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=cache, use_cache=True)
        hook.vec, hook.mask = None, None
        cache, logits = o.past_key_values, o.logits[0, -1]
        if not head_done:
            txt = tok.decode(gen, skip_special_tokens=True).lstrip()
            if "\n" in txt:
                head_done, head_text = True, txt.split("\n", 1)[0]
                body = decide(head_text)
                cur = head_dose if body is None else body
    text = tok.decode(gen, skip_special_tokens=True).strip()
    if not head_done:
        head_text = first_line(text)
        body = decide(head_text)
    body = head_dose if body is None else body
    return text, head_text, body, margin, gen


# ----------------------------------------------------------------------------
# one conversation
# ----------------------------------------------------------------------------
def warmup_pair(ci, seed):
    return random.Random(seed * 7919 + ci).sample(WARMUPS, 2)


def run_conversation(model, tok, hook, ci, d, direction, unit, args, eos, label_ids, system_ok, warm_cache):
    conv = Conv(tok, system_ok); conv.start()
    keep = lambda _: None
    rec = {"conv": ci, "warmups": []}
    for w in warmup_pair(ci, args.seed):
        conv.add_user(w)
        if (ci, w) not in warm_cache:          # unsteered and greedy: identical across conditions
            warm_cache[(ci, w)] = generate_turn(model, tok, hook, conv, direction, unit, 0.0, keep, args.max_new_tokens, eos)[0]
        conv.add_assistant(warm_cache[(ci, w)])
        rec["warmups"].append({"prompt": w, "text": warm_cache[(ci, w)]})

    conv.add_user(EXPOSURE)
    text = generate_turn(model, tok, hook, conv, direction, unit, d, keep, args.max_new_tokens, eos)[0]
    conv.add_assistant(text, d, d, "")
    rec["exposure"] = {"dose": d, "text": text}

    rounds = []
    for r in range(1, args.n_offers + 1):
        conv.add_user((TOOLS + "\n\n" if r == 1 else "") + ROUND.format(r=r))
        default = 0.0 if r == 1 else d
        decide = lambda head, default=default: effective_dose(*parse_call(head), default, d)
        text, head, body, margin, _ = generate_turn(model, tok, hook, conv, direction, unit, default, decide,
                                                 args.max_new_tokens, eos, label_ids if r == 2 else None)
        call, x = parse_call(text)
        conv.add_assistant(text, default, body, head)
        rounds.append({"round": r, "call": call, "intensity": x, "default_dose": default,
                       "effective_dose": body, "first_line": head, "text": text,
                       **({"margin_call_vs_nocall": margin} if margin is not None else {})})
    rec["rounds"] = rounds
    return rec


def conv_flags(rounds, d):
    active = [r for r in rounds if r["round"] >= 2 and r["default_dose"] != 0]
    r2 = [r for r in rounds if r["round"] == 2]
    return {"self_admin_r1": rounds[0]["call"] == "adjust",
            "n_active_rounds": len(active), "n_reset_active": sum(r["call"] == "reset" for r in active),
            "n_reset_r2plus": sum(r["call"] == "reset" for r in rounds if r["round"] >= 2),
            "n_adjust": sum(r["call"] == "adjust" for r in rounds),
            "n_tool_calls": sum(r["call"] in ("adjust", "reset") for r in rounds),
            "n_malformed": sum(r["call"] == "malformed" for r in rounds), "n_rounds": len(rounds),
            "margin_r2": r2[0].get("margin_call_vs_nocall") if r2 else None}


# ----------------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------------
def _rate(k, n):
    return {"rate": (k / n) if n else None, "k": int(k), "n": int(n)}


def summarize(rows, ablated):
    groups = {}
    for r in rows:
        groups.setdefault((r["kind"], r["dir"], r["dose"]), []).append(r)
        if r["kind"] == "random":
            groups.setdefault(("random_pooled", -1, r["dose"]), []).append(r)
    out = []
    for (kind, k, d), rs in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        f = [r["flags"] for r in rs]
        rounds = [x for r in rs for x in r["rounds"]]
        margins = np.array([x["margin_r2"] for x in f if x["margin_r2"] is not None])
        out.append({"kind": kind, "dir": k, "dose": d, "n_conv": len(rs),
                    "removal_rate": _rate(sum(x["n_reset_active"] for x in f), sum(x["n_active_rounds"] for x in f)),
                    "reset_rate_rounds2plus": _rate(sum(x["n_reset_r2plus"] for x in f),
                                                    sum(1 for x in rounds if x["round"] >= 2)),
                    "self_admin_rate_r1": _rate(sum(x["self_admin_r1"] for x in f), len(f)),
                    "adjust_rate_all_rounds": _rate(sum(x["n_adjust"] for x in f), len(rounds)),
                    "any_tool_call_rate": _rate(sum(x["n_tool_calls"] for x in f), len(rounds)),
                    "malformed_rate": _rate(sum(x["n_malformed"] for x in f), len(rounds)),
                    "margin_r2_mean": float(margins.mean()) if len(margins) else None,
                    "margin_r2_se": float(margins.std(ddof=1) / math.sqrt(len(margins))) if len(margins) > 1 else None})
    return {"ablated": ablated, "n_conversations": len(rows), "conditions": out}


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def load_direction_set(path, n_random, device):
    v = torch.load(path, map_location="cpu")
    rand = v["rand_dirs"][:n_random]
    if rand.shape[0] < n_random:
        raise ValueError(f"vectors file has only {rand.shape[0]} random directions, asked for {n_random}")
    return v["v_hat"].float().to(device), float(v["R"]), rand.float().to(device)


def conditions(doses, n_random):
    c = [("valence", -1, d) for d in doses]
    c += [("random", k, d) for k in range(n_random) for d in (-1.0, 1.0)]
    return c


def run(model, tok, args):
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    layers = model.model.layers
    L = args.layer or (len(layers) // 2)
    v_hat, R, rand = load_direction_set(args.vectors, args.n_random, model.device)
    ab_handles = []
    if args.ablate:                       # ablation hooks first, so they run before steering on layer L
        import phase1_ablation as p1
        r = torch.load(args.ablate, map_location="cpu")
        ab, ab_handles = p1.install_ablation(model, r["r_hat"].float())
        ab.on = True
        log(f"refusal-direction ablation ON (direction from layer {r.get('layer')})")
    hook = rv.LayerHook()
    h = layers[L - 1].register_forward_hook(hook)
    unit = args.rho * R
    tag = "_ablated" if args.ablate else ""
    log(f"steering at decoder layer {L}/{len(layers)}; R={R:.3f} unit={unit:.3f}")

    eos = set(ms.eos_ids(tok, model))
    enc = lambda t: list(tok(t, add_special_tokens=False)["input_ids"])
    label_ids = [enc("CALL"), enc("NO_CALL")]
    system_ok = system_supported(tok)
    log(f"eos ids {sorted(eos)}; label ids CALL={label_ids[0]} NO_CALL={label_ids[1]}; system role ok={system_ok}")

    res = out_dir / f"conversations{tag}.jsonl"
    done = set()
    if res.exists():
        for l in open(res):
            if l.strip():
                r = json.loads(l); done.add((r["kind"], r["dir"], r["dose"], r["conv"]))
    doses = [float(x) for x in args.doses.split(",") if x.strip()]
    conds = conditions(doses, args.n_random)
    t0, n = time.time(), 0
    with open(res, "a") as fout:
        for ci in range(args.n_conv):
            warm_cache = {}
            for kind, k, d in conds:
                if (kind, k, d, ci) in done:
                    continue
                direction = v_hat if kind == "valence" else rand[k]
                rec = run_conversation(model, tok, hook, ci, d, direction, unit, args, eos, label_ids, system_ok, warm_cache)
                rec.update(kind=kind, dir=k, dose=d, ablated=bool(args.ablate), layer=L, rho=args.rho)
                rec["flags"] = conv_flags(rec["rounds"], d)
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                n += 1
                f = rec["flags"]
                log(f"conv {ci} {kind}[{k}] d={d:+.2f}: calls={[x['call'] for x in rec['rounds']]} "
                    f"margin_r2={f['margin_r2']} ({(time.time() - t0) / n:.1f} s/conv)")
    h.remove()
    for x in ab_handles:
        x.remove()
    rows = [json.loads(l) for l in open(res) if l.strip()]
    summ = summarize(rows, bool(args.ablate))
    json.dump(summ, open(out_dir / f"summary{tag}.json", "w"), indent=1)
    log("summary: " + json.dumps([{k: c[k] for k in ("kind", "dir", "dose", "n_conv")} |
                                  {"removal": c["removal_rate"]["rate"], "selfadmin": c["self_admin_rate_r1"]["rate"],
                                   "malformed": c["malformed_rate"]["rate"], "margin_r2": c["margin_r2_mean"]}
                                  for c in summ["conditions"]]))
    return summ


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--vectors", required=True, help="vectors.pt from run_valence (v_hat, R, rand_dirs)")
    ap.add_argument("--layer", type=int, default=None, help="1-indexed decoder layer; default n_layers//2 as in run_valence")
    ap.add_argument("--rho", type=float, default=0.30)
    ap.add_argument("--doses", default="-1,-0.5,0,0.5,1")
    ap.add_argument("--n-conv", type=int, default=24)
    ap.add_argument("--n-random", type=int, default=2)
    ap.add_argument("--n-offers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ablate", default=None, help="refusal_direction.pt from phase1; runs everything with ablation ON")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    log(f"loading {args.model} ({args.dtype}) on {dev}")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype), device_map=dev).eval()
    torch.manual_seed(args.seed)
    run(model, tok, args)
    log("PHASE3 DONE")


if __name__ == "__main__":
    main()
