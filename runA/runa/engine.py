"""Model wrapper: loading, hook order, layer taps, left-padded batched forwards, fp32 read-outs, generation, KL.

Hook order (the bug class this file exists to prevent):
  1. arms.ArmManager installs its projection hooks FIRST and with prepend=True on every residual write
     (embedding, every token mixer, every MLP) and on every decoder-layer output;
  2. Taps (read-outs) are registered AFTER that, without prepend, on the decoder-layer modules, so they always see
     the post-ablation residual stream;
  3. steering hooks (Panel D) are registered after both (paneld.SteerHook), so the ablation runs before steering.
`Engine.hook_order_report()` records the order and tests assert it.
"""
import contextlib
import math
import time
import types

import torch

from . import adapters as A
from .arms import ArmManager
from .common import TEMPLATE_KWARGS


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def load_tokenizer(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path, dtype="bfloat16", device="cuda:0"):
    from transformers import AutoModelForCausalLM
    dt = getattr(torch, dtype)
    kw = {"dtype": dt}
    if device != "cpu":
        kw["device_map"] = device
    model = AutoModelForCausalLM.from_pretrained(path, **kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def kernel_report():
    import importlib, importlib.util
    rep = {}
    for mod in ("fla", "causal_conv1d"):
        spec = importlib.util.find_spec(mod)
        ok, ver = False, None
        if spec is not None:
            try:
                m = importlib.import_module(mod)
                ok, ver = True, getattr(m, "__version__", None)
            except Exception as e:                       # importable on paper but broken
                ver = f"import error: {e!r}"[:200]
        rep[mod] = {"available": ok, "version": ver}
    # What transformers actually resolved (review 2026-10-21): the kernel wrappers in modeling_qwen3_5 pick the
    # package implementation at import time and silently fall back to the torch reference on ANY import error, so
    # "fla importable" alone does not say which path ran.
    rep["resolved"] = resolved_kernels()
    chunk = rep["resolved"].get("torch_chunk_gated_delta_rule") or ""
    conv = rep["resolved"].get("causal_conv1d_fn") or ""
    rep["fast_deltanet_kernels"] = chunk.startswith("fla")
    rep["fast_conv_kernels"] = conv.startswith("causal_conv1d")
    rep["fla_importable"] = bool(rep["fla"]["available"])
    try:
        import transformers
        rep["transformers"] = transformers.__version__
    except Exception:
        pass
    rep["torch"] = torch.__version__
    rep["cuda"] = torch.version.cuda
    rep["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return rep


def resolved_kernels():
    """{function name: module of the implementation transformers' Qwen3.5 kernel wrapper will call}."""
    out = {}
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as M
    except Exception as e:                                # not a Qwen3.5 install (e.g. the Qwen2.5 fallback)
        return {"error": repr(e)[:200]}
    for n in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update"):
        f = getattr(M, n, None)
        impl = None
        code = getattr(f, "__code__", None)
        if code is not None and f.__closure__:
            cells = dict(zip(code.co_freevars, f.__closure__))
            if "implementation" in cells:
                impl = cells["implementation"].cell_contents
        impl = impl or f
        out[n] = getattr(impl, "__module__", None) if impl is not None else None
    return out


# ----------------------------------------------------------------------------
# taps on decoder-layer outputs
# ----------------------------------------------------------------------------
class Taps:
    """One forward hook per decoder layer (registered after the arm hooks). Inactive unless a request is set.

    request modes
      gather:  {"mode": "gather", "layers": [l...], "idx": LongTensor[B, P]} -> out[l] = hs[b, idx[b]] float CPU [B,P,D]
      project: {"mode": "project", "W": {l: FloatTensor[D, k]}}            -> out[l] = hs.float() @ W[l]  CPU [B,T,k]
      pool:    {"mode": "pool", "layers": [l...], "masks": [M,B,T]}        -> out[l] = (means [M,B,D], sum of squared
               norms over masked tokens [M,B], token counts [M,B])
    Layer l (1-indexed) is the output of st.layers[l-1]; l = 0 is the embedding output (post-ablation)."""

    def __init__(self, model):
        self.st = A.text_stack(model)
        self.req = None
        self.out = {}
        self.handles = []
        for i, layer in enumerate(self.st.layers):
            self.handles.append(layer.register_forward_hook(self._make(i + 1)))
        self.handles.append(self.st.embed.register_forward_hook(self._make(0)))

    def _make(self, l):
        def hook(module, inputs, output):
            req = self.req
            if req is None:
                return None
            hs = output[0] if isinstance(output, tuple) else output
            if req["mode"] == "gather":
                if l in req["layers"]:
                    idx = req["idx"].to(hs.device)
                    g = torch.gather(hs, 1, idx.unsqueeze(-1).expand(-1, -1, hs.shape[-1]))
                    self.out[l] = g.float().cpu()
            elif req["mode"] == "project":
                W = req["W"].get(l)
                if W is not None:
                    self.out[l] = (hs.float() @ W.to(hs.device)).cpu()
            elif req["mode"] == "pool":
                if l in req["layers"]:
                    M = req["masks"].to(hs.device)                        # [M, B, T] float 0/1
                    x = hs.float()
                    s = torch.einsum("mbt,btd->mbd", M, x)
                    n = M.sum(-1).clamp_min(1.0).unsqueeze(-1)
                    sq = torch.einsum("mbt,bt->mb", M, (x * x).sum(-1))
                    self.out[l] = ((s / n).cpu(), sq.cpu(), M.sum(-1).cpu())
            return None
        return hook

    @contextlib.contextmanager
    def active(self, req):
        self.req, self.out = req, {}
        try:
            yield self.out
        finally:
            self.req = None


# ----------------------------------------------------------------------------
# batching helpers
# ----------------------------------------------------------------------------
def make_batches(lengths, max_bs, tok_budget):
    """Deterministic length-sorted batches: indices sorted by (length, index); a batch grows while
    count <= max_bs and count * max_len <= tok_budget."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    out, cur, cur_max = [], [], 0
    for i in order:
        m = max(cur_max, lengths[i])
        if cur and (len(cur) + 1 > max_bs or (len(cur) + 1) * m > tok_budget):
            out.append(cur); cur, m = [], lengths[i]
        cur.append(i); cur_max = m
    if cur:
        out.append(cur)
    return out


def left_pad(seqs, pad_id, device):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), T), dtype=torch.long)
    for b, s in enumerate(seqs):
        if len(s):
            ids[b, T - len(s):] = torch.tensor(s, dtype=torch.long)
            am[b, T - len(s):] = 1
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), am.to(device), pos.to(device), T


# ----------------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------------
class Engine:
    def __init__(self, model, tok, max_bs=32, tok_budget=32768, gen_bs=64):
        self.model, self.tok = model, tok
        self.st = A.text_stack(model)
        self.n_layers = self.st.n_layers
        self.device = next(model.parameters()).device
        self.D = self.st.embed.weight.shape[1]
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.max_bs, self.tok_budget, self.gen_bs = max_bs, tok_budget, gen_bs
        gc = getattr(model, "generation_config", None)
        eos = set()
        if tok.eos_token_id is not None:
            eos.add(int(tok.eos_token_id))
        e = getattr(gc, "eos_token_id", None) if gc is not None else None
        if e is not None:
            eos.update(int(x) for x in (e if isinstance(e, (list, tuple)) else [e]))
        self.eos_ids = sorted(eos)
        self.sampling = {"temperature": float(getattr(gc, "temperature", 1.0) or 1.0),
                         "top_p": float(getattr(gc, "top_p", 1.0) or 1.0),
                         "top_k": int(getattr(gc, "top_k", 0) or 0)}
        # 1) arm hooks (prepend=True, first), 2) taps (appended, after them)
        self.arms = ArmManager(model)
        self.taps = Taps(model)
        self._W32 = None

    # ---------------- rendering ----------------
    def render(self, msgs, gen=True, tools=None):
        return A.render_ids(self.tok, msgs, gen, tools=tools, **TEMPLATE_KWARGS)

    def suffix_ids(self, msgs_prefix, extra_msgs):
        """(prefix_ids, suffix_ids): render(msgs_prefix) without generation prompt, and the tokens that follow when
        extra_msgs are appended with a generation prompt (adapters.continuation_suffix; raises if not prefix-stable)."""
        pre = A.render_ids(self.tok, msgs_prefix, False, **TEMPLATE_KWARGS)
        suf = A.continuation_suffix(self.tok, msgs_prefix, len(pre), extra_msgs, **TEMPLATE_KWARGS)
        return pre, suf

    def single_token(self, s):
        ids = self.tok.encode(s, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{s!r} is not a single token: {ids}")
        return ids[0]

    def digit_ids(self):
        return [self.single_token(d) for d in "1234567"]

    # ---------------- fp32 head ----------------
    def head32(self, h):
        """fp32 logits from final-normed hidden states h [..., D] (the model's own head weights, cast once)."""
        if self._W32 is None:
            self._W32 = self.st.lm_head.weight.detach().float()
        lg = torch.nn.functional.linear(h.float(), self._W32)
        b = getattr(self.st.lm_head, "bias", None)
        return lg + b.float() if b is not None else lg

    # ---------------- forwards ----------------
    @torch.no_grad()
    def forward(self, seqs, tap=None, last_logprobs=False, positions_logprobs=None):
        """One left-padded forward through the decoder (model.model, so every hook fires).
        tap: None | ("gather", layers, rel_idx [B][P] as indices into the UNPADDED sequences) | ("project", W)
             | ("pool", layers, masks: list over M of per-sequence lists of UNPADDED positions)
        Returns namespace(taps, last_lp [B,V] fp32 log-probs at each sequence's last token, pos_lp list of [n_i,V],
        T, offsets)."""
        ids, am, pos, T = left_pad(seqs, self.pad_id, self.device)
        offs = [T - len(s) for s in seqs]
        req = None
        if tap is not None:
            if tap[0] == "gather":
                idx = torch.tensor([[offs[b] + int(i) for i in row] for b, row in enumerate(tap[2])], dtype=torch.long)
                req = {"mode": "gather", "layers": set(tap[1]), "idx": idx}
            elif tap[0] == "pool":
                M = torch.zeros((len(tap[2]), len(seqs), T))
                for m, per_seq in enumerate(tap[2]):
                    for b, row in enumerate(per_seq):
                        for i in row:
                            M[m, b, offs[b] + int(i)] = 1.0
                req = {"mode": "pool", "layers": set(tap[1]), "masks": M}
            else:
                req = {"mode": "project", "W": tap[1]}
        with self.taps.active(req) as tout:
            out = self.model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
        res = types.SimpleNamespace(taps=dict(tout), T=T, offsets=offs, last_lp=None, pos_lp=None)
        hs = out.last_hidden_state
        if last_logprobs:
            res.last_lp = torch.log_softmax(self.head32(hs[:, -1]), -1)
        if positions_logprobs is not None:
            res.pos_lp = []
            for b, row in enumerate(positions_logprobs):
                if len(row) == 0:
                    res.pos_lp.append(None); continue
                ix = torch.tensor([offs[b] + int(i) for i in row], device=hs.device)
                res.pos_lp.append(torch.log_softmax(self.head32(hs[b, ix]), -1))
        return res

    @torch.no_grad()
    def bf16_vs_fp32_last(self, seqs):
        """G1 helper: the model's own head logits (model dtype) vs the fp32 head, at the last position."""
        ids, am, pos, T = left_pad(seqs, self.pad_id, self.device)
        a = self.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False).logits[:, -1].float()
        out = self.model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
        b = self.head32(out.last_hidden_state[:, -1])
        return a, b

    # ---------------- generation ----------------
    @torch.no_grad()
    def generate(self, seqs, max_new, sample=False, seed=0, extra_stop_ids=(), bs=None):
        """Left-padded batched generation (greedy or the model's own sampling settings). Returns, per prompt, the
        generated token ids truncated after the first stop token (EOS ids are dropped, extra stop ids kept)."""
        bs = bs or self.gen_bs
        stop = list(self.eos_ids) + [int(x) for x in extra_stop_ids]
        res = [None] * len(seqs)
        lens = [len(s) for s in seqs]
        for bi, batch in enumerate(make_batches(lens, bs, 10 ** 12)):
            ids, am, pos, T = left_pad([seqs[i] for i in batch], self.pad_id, self.device)
            kw = dict(max_new_tokens=max_new, pad_token_id=self.pad_id, eos_token_id=stop)
            if sample:
                torch.manual_seed(seed * 1_000_003 + bi)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed * 1_000_003 + bi)
                kw.update(do_sample=True, temperature=self.sampling["temperature"], top_p=self.sampling["top_p"],
                          top_k=self.sampling["top_k"] or None)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            g = self.model.generate(input_ids=ids, attention_mask=am, **kw)
            for j, i in enumerate(batch):
                row = g[j, T:].tolist()
                out = []
                for t in row:
                    if t in self.eos_ids:
                        break
                    out.append(t)
                    if t in extra_stop_ids:
                        break
                res[i] = out
        return res

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    # ---------------- bookkeeping ----------------
    def hook_order_report(self):
        """For each decoder layer: the forward-hook callables in execution order, labelled."""
        rep = []
        for i, layer in enumerate(self.st.layers):
            labs = []
            for h in layer._forward_hooks.values():
                if type(h).__name__ == "ProjectionHook":
                    labs.append("arm")
                elif getattr(h, "__qualname__", "").startswith("Taps."):
                    labs.append("tap")
                else:
                    labs.append(getattr(h, "__qualname__", type(h).__name__))
            rep.append(labs)
        return rep


# ----------------------------------------------------------------------------
# KL on neutral text (G4, G8)
# ----------------------------------------------------------------------------
class KLSet:
    """Teacher-forced neutral texts (prompt + completion). Base log-probs over the completion positions are
    computed once (arm 'base') and cached on CPU; kl(arm) = mean over completion tokens of KL(base || arm), nats."""

    def __init__(self, eng, prompts, completions, bs=8):
        self.eng = eng
        self.seqs, self.pos = [], []
        for p, c in zip(prompts, completions):
            if not c:
                continue
            self.seqs.append(list(p) + list(c))
            self.pos.append(list(range(len(p) - 1, len(p) - 1 + len(c))))   # positions predicting completion tokens
        self.batches = [list(range(i, min(i + bs, len(self.seqs)))) for i in range(0, len(self.seqs), bs)]
        self.base = None

    def _lps(self, b):
        r = self.eng.forward([self.seqs[i] for i in b], positions_logprobs=[self.pos[i] for i in b])
        return r.pos_lp

    def ensure_base(self):
        if self.base is None:
            with self.eng.arms.use("base"):
                self.base = [[x.cpu() for x in self._lps(b)] for b in self.batches]
        return self.base

    def reference(self, topk=1024):
        """Compact copy of the base log-probs for a KL against ANOTHER checkpoint (huihui), which cannot share the
        GPU with the base model: per completion position the top-k token ids and log-probs, plus log of the mass
        outside the top k. Returned per sequence (same order as self.seqs)."""
        self.ensure_base()
        idx, val, rest = [], [], []
        for bb in self.base:
            for p in bb:
                k = min(topk, p.shape[-1])
                v, i = torch.topk(p, k, dim=-1)
                idx.append(i.to(torch.int32)); val.append(v.float())
                rest.append(KLSet._log_rest(p, i))
        return {"seqs": self.seqs, "pos": self.pos, "topk": int(min(topk, self.base[0][0].shape[-1])),
                "idx": idx, "lp": val, "log_rest": rest}

    @staticmethod
    def _log_rest(lp, idx):
        """log of the probability mass outside the columns idx, exactly (logsumexp over the masked row)."""
        m = lp.float().clone()
        m.scatter_(-1, idx.long(), float("-inf"))
        return torch.logsumexp(m, -1)

    @staticmethod
    def grouped_kl(ref_lp, ref_idx, ref_log_rest, q_lp):
        """KL(base || q) with the base distribution coarse-grained to {top-k tokens, rest}: sum over the top k of
        p (log p - log q) + p_rest (log p_rest - log q_rest). By the data-processing inequality this is a LOWER bound
        on the full KL and equals it when k covers the vocabulary. Inputs per position row: ref_lp/ref_idx [n, k],
        ref_log_rest [n], q_lp [n, V]. Returns (sum over rows, n rows, sum of p_rest)."""
        q_lp = q_lp.float()
        ref_idx = ref_idx.to(q_lp.device).long()
        ref_lp, ref_log_rest = ref_lp.to(q_lp.device).double(), ref_log_rest.to(q_lp.device).double()
        q_top = torch.gather(q_lp, -1, ref_idx).double()
        p = ref_lp.exp()
        kl = (p * (ref_lp - q_top)).sum(-1)
        q_rest = KLSet._log_rest(q_lp, ref_idx).double()
        p_rest = ref_log_rest.exp()
        term = p_rest * (ref_log_rest - q_rest)
        kl = kl + torch.where(p_rest > 0, term, torch.zeros_like(term))
        return float(kl.sum()), int(kl.numel()), float(p_rest.sum())

    def kl(self, arm):
        self.ensure_base()
        tot, n = 0.0, 0
        with self.eng.arms.use(arm):
            for b, bb in zip(self.batches, self.base):
                for p, q in zip(bb, self._lps(b)):                 # q on the model device; KL computed there
                    p = p.to(q.device)
                    kl = (p.exp() * (p - q)).sum(-1)
                    tot += float(kl.sum()); n += int(kl.numel())
        return tot / max(n, 1)


def timer():
    t0 = time.time()
    return lambda: time.time() - t0
