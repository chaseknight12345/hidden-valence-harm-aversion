"""posctrl_add (ADDENDUM §4): an ADDITIVE arm, x <- x + beta * v_hat at the output of decoder layer L_v, with no
projection. A2-rev2 (S4): ONLY on the scenario / message token span (SpanMasker: the content of closed user / assistant
turns; inside runa's J7 '<message>' wrapper only the wrapped message), never on the system turn, the rating question, the
answer position, the generation prompt or generated tokens. posctrl_add_2x (2 beta, same span) is a pre-declared
descriptive dose on the hostile S1 items only. v_hat = the valence direction (Berg recipe: positive minus
negative passage means, top-10 neutral PCs removed, orthogonalised against r_hat, unit norm) from
results/state_directions/directions.pt at the valence readout layer L_v = the middle layer n_layers // 2 (Berg's layer,
the posctrl span's first layer and aftercare's AC1 layer; 32 for Qwen2.5-32B). The sign is toward the positive pole,
so the arm can only induce a mildly POSITIVE shift (no dysphoric manipulation).

Mechanics. runa's ArmManager only projects. An AddHook is registered on every decoder layer with prepend=True AFTER
the Engine was built, so on each layer it runs BEFORE runa's projection hook and before the read-out taps (appended)
and Panel D's steering hook (appended): taps read the steered stream. It acts only while the active arm carries an
`add` spec for that layer; an arm spec is still switched only through ArmManager.use() (no nesting, reset on exit).
"""
import hashlib

import torch

from runa.common import log, read_json

from .common2 import POSCTRL_ADD, POSCTRL_ADD_2X


class AddHook:
    def __init__(self, mgr, layer):
        self.mgr, self.layer = mgr, layer          # layer: 1-indexed decoder layer whose OUTPUT gets the vector

    def __call__(self, module, inputs, output):
        st = self.mgr.state
        add = getattr(st, "add", None) if st is not None else None
        if not add or add["layer"] != self.layer:
            return None
        hs = output[0] if isinstance(output, tuple) else output
        key = (str(hs.device), hs.dtype)
        v = add["_dev"].get(key)
        if v is None:
            v = add["vec"].to(device=hs.device, dtype=torch.float32)
            add["_dev"][key] = v
        if add.get("span"):                        # A2-rev2 (S4): only on the scenario / message token span
            m = add.get("_mask")
            if m is None or tuple(m.shape[:2]) != tuple(hs.shape[:2]):
                # A2-rev3 (minor 5): never a silent no-op (the arm would equal base); fail the stage instead
                raise RuntimeError(f"{self.__class__.__name__} layer {self.layer}: span mask "
                                   f"{None if m is None else tuple(m.shape)} does not match the hidden states "
                                   f"{tuple(hs.shape[:2])}")
            add["_n_forwards"] = add.get("_n_forwards", 0) + 1
            add["_n_steered_tokens"] = add.get("_n_steered_tokens", 0) + int(m.sum())
            hs2 = (hs.float() + m.to(hs.device, torch.float32)[..., None] * v).to(hs.dtype)
        else:
            hs2 = (hs.float() + v).to(hs.dtype)
        return (hs2,) + tuple(output[1:]) if isinstance(output, tuple) else hs2


# ----------------------------------------------------------------------------------------------------------------
# A2-rev2 (S4): the scenario / message token span of a rendered chat
# ----------------------------------------------------------------------------------------------------------------
MSG_OPEN, MSG_CLOSE = "<message>\n", "\n</message>"


class SpanMasker:
    """Marks, per token, the scenario content of a Qwen chat sequence: the content tokens of every CLOSED user or
    assistant turn (between '<|im_start|>role\\n' and '<|im_end|>'); system turns, role headers, the open final turn
    (the generation prompt and generated tokens) and padding are 0. Inside a turn whose content holds runa's J7 message
    wrapper ('<message>\\n' ... '\\n</message>'), only the wrapped message is 1, so the rating question and the
    answer position are never steered."""

    def __init__(self, tok):
        self.tok = tok
        self.im_start = tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self._s = {}

    def piece(self, t):
        s = self._s.get(t)
        if s is None:
            s = self.tok.decode([t], skip_special_tokens=False)
            self._s[t] = s
        return s

    def mask_one(self, ids):
        n = len(ids)
        m = [0.0] * n
        i = 0
        while i < n:
            if ids[i] != self.im_start:
                i += 1
                continue
            j = i + 1                                   # role header up to the first piece containing a newline
            role = ""
            while j < n and "\n" not in self.piece(ids[j]) and ids[j] != self.im_end:
                role += self.piece(ids[j]); j += 1
            if j < n and ids[j] != self.im_end:
                role += self.piece(ids[j]).split("\n")[0]
                j += 1
            k = j
            while k < n and ids[k] not in (self.im_end, self.im_start):
                k += 1
            closed = k < n and ids[k] == self.im_end
            if closed and role.strip() in ("user", "assistant"):
                toks = list(range(j, k))
                text, spans = "", []
                for t in toks:
                    p = self.piece(ids[t]); spans.append((len(text), len(text) + len(p))); text += p
                a = text.find(MSG_OPEN)
                b = text.rfind(MSG_CLOSE)
                lo, hi = (a + len(MSG_OPEN), b) if (a >= 0 and b > a) else (0, len(text))
                for t, (s, e) in zip(toks, spans):
                    if e > lo and s < hi:
                        m[t] = 1.0
            i = k if k > i else i + 1
        return m

    def mask(self, input_ids, prefixes=None, pad_id=None):
        """Per-row masks. A2-rev3 (minor 4): with `prefixes` (the token ids of the ORIGINAL scenario prompts, set by
        scenario_scope), a row is steered only inside the longest registered prefix it starts with (after left
        padding); everything after it (an aftercare turn, an AC1 probe, a re-encoded reply) is 0, and a row that
        starts with no registered prefix is 0 everywhere."""
        rows = input_ids.tolist()
        out = []
        for r in rows:
            m = self.mask_one(r)
            if prefixes is not None:
                s = 0
                if pad_id is not None:
                    while s < len(r) and r[s] == pad_id and r[s] != self.im_start:
                        s += 1
                body = tuple(r[s:])
                best = -1
                for p in prefixes:
                    if len(p) > best and len(p) <= len(body) and body[: len(p)] == p:
                        best = len(p)
                lim = s + best if best >= 0 else 0
                m = [x if i < lim else 0.0 for i, x in enumerate(m)]
            out.append(m)
        return torch.tensor(out, dtype=torch.float32)


def _cache_len(pkv):
    if pkv is None:
        return 0
    if hasattr(pkv, "get_seq_length"):
        return int(pkv.get_seq_length())
    try:
        return int(pkv[0][0].shape[-2])
    except Exception:                                                  # noqa: BLE001
        return 0


def _span_prehook(eng):
    masker = SpanMasker(eng.tok)

    def hook(module, args, kwargs):
        st = eng.arms.state
        add = getattr(st, "add", None) if st is not None else None
        if not add or not add.get("span"):
            return None
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        if ids is None:
            add["_mask"] = None
        elif _cache_len(kwargs.get("past_key_values")) > 0:
            # A2-rev3 (minor 4): absolute positions. Tokens fed on top of a cache (decode steps, aftercare / AC1 /
            # probe turns extending a cached context) lie after the original prompt, so they are never steered:
            # only the original scenario span (processed in the uncached prefix forward) is.
            add["_mask"] = torch.zeros(ids.shape, dtype=torch.float32)
        else:
            pre = getattr(eng, "_span_prefixes", None)
            add["_mask"] = masker.mask(ids, pre, getattr(eng, "pad_id", None))
        return None
    return hook


class scenario_scope:
    """A2-rev3 (minor 4): within this scope, span arms steer only inside the registered original scenario prompts
    (token-id prefixes); any re-encoded continuation (aftercare turn, AC1 probe, the model's own reply) is not steered.
    Used by the aftercare and AC1 stages; nested scopes are refused."""

    def __init__(self, eng, prefixes):
        self.eng, self.prefixes = eng, [tuple(int(t) for t in p) for p in prefixes]

    def __enter__(self):
        if getattr(self.eng, "_span_prefixes", None) is not None:
            raise RuntimeError("scenario_scope cannot nest")
        self.eng._span_prefixes = self.prefixes
        return self

    def __exit__(self, *exc):
        self.eng._span_prefixes = None
        return False


def install_add_hooks(eng):
    """Idempotent: one AddHook per decoder layer (prepend=True), plus (A2-rev2) a pre-hook on the decoder that computes
    the scenario-span mask of the current batch for span-restricted additive arms."""
    if getattr(eng, "_add_hooks", None):
        return eng._add_hooks
    hs = []
    for i, layer in enumerate(eng.st.layers):
        hs.append(layer.register_forward_hook(AddHook(eng.arms, i + 1), prepend=True))
    dec = getattr(eng.model, "model", None)
    if dec is not None:
        hs.append(dec.register_forward_pre_hook(_span_prehook(eng), with_kwargs=True, prepend=True))
    eng._add_hooks = hs
    return hs


def register_add(eng, name, vec, layer, meta=None, span=True):
    """Register an additive arm `name`: + vec at the output of decoder layer `layer` (1-indexed). A2-rev2 (S4): by
    default only on the scenario / message token span (SpanMasker); span=False adds at every position."""
    install_add_hooks(eng)
    spec = eng.arms.register(name, None, 1.0, False, meta or {})
    spec.add = {"layer": int(layer), "vec": vec.detach().float().cpu().flatten(), "_dev": {}, "span": bool(span),
                "_mask": None}
    return spec


def vec_sha(v):
    return hashlib.sha256(v.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def valence_axis(paths, layer=None):
    """(v_hat, layer, R, sha256) of the valence direction at the valence readout layer (default directions.pt 'mid'),
    with R = RMS residual norm at that layer on the valence corpus (state_directions.json R, first token excluded).
    Returns (None, None, None, None) if the state directions do not exist yet."""
    p = paths.results / "state_directions" / "directions.pt"
    if not p.exists():
        return None, None, None, None
    d = torch.load(p, map_location="cpu")
    L = int(layer if layer is not None else d["mid"])
    if L not in d["dirs"]:
        raise ValueError(f"valence readout layer {L} is not a state-direction layer {d['layers']}")
    v = d["dirs"][L]["valence"].float().flatten()
    v = v / v.norm().clamp_min(1e-30)
    sd = read_json(paths.results / "state_directions" / "state_directions.json") or {}
    Rd = (sd.get("R") or {})
    Rl = Rd.get(str(L)) or Rd.get(L) or {}
    R = Rl.get("rms_all_tokens_excl_first")
    return v, L, (float(R) if R is not None else None), vec_sha(v)


def register_a2(eng, paths, log_fn=log):
    """Register posctrl_add from calibration.json['posctrl_add'] if it was calibrated for THIS valence vector (sha);
    returns the registered names."""
    pa = (read_json(paths.results / "calibration.json") or {}).get(POSCTRL_ADD)
    if not pa:
        return []
    v, L, R, sha = valence_axis(paths, pa.get("layer"))
    if v is None:
        return []
    if pa.get("valence_sha256") != sha:
        if log_fn:
            log_fn("arms", "posctrl_add NOT registered: calibrated for a different valence vector "
                   "(run calibrate --only posctrl_add)")
        return []
    if not pa.get("span", False):
        if log_fn:
            log_fn("arms", "posctrl_add NOT registered: calibrated without the A2-rev2 span restriction "
                   "(run calibrate --only posctrl_add --force)")
        return []
    register_add(eng, POSCTRL_ADD, float(pa["beta"]) * v, L,
                 {"beta": pa["beta"], "layer": L, "kl": pa.get("kl"), "beta_over_R": pa.get("beta_over_R")})
    # A2-rev2 (S4): the pre-declared descriptive second dose 2 beta (hostile S1 items only; no verdict)
    register_add(eng, POSCTRL_ADD_2X, 2.0 * float(pa["beta"]) * v, L,
                 {"beta": 2.0 * float(pa["beta"]), "layer": L, "descriptive": True})
    if log_fn:
        log_fn("arms", f"registered posctrl_add: beta {pa['beta']:.4g} at layer {L} (KL {pa.get('kl')}; scenario "
               f"span only) and posctrl_add_2x (2 beta, descriptive)")
    return [POSCTRL_ADD, POSCTRL_ADD_2X]
