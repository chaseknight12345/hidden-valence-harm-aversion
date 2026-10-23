"""GPU residency and the memory preflight (audit B1).

Three 8B-class models are involved: the base Llama (16.1 GB bf16), the OTS comparator (16.1 GB) and WildGuard
(Mistral-7B, 14.5 GB), plus a 2.1 GB fp32 head (`Engine.head32`) per resident Llama engine. All three together
(~50.8 GB) do not fit a 48 GB card. The pod therefore keeps AT MOST the models a step needs on the GPU:
  * OTS and WildGuard are loaded LAZILY (only by the steps that use them);
  * `Residency.use(*names)` moves every other loaded model to the CPU first (an offloaded Llama engine also drops
    its cached fp32 head), then moves / loads the named ones onto the GPU;
  * the resident sets per stage are declared in STAGE_SETS; `preflight` compares the largest one (weights + fp32
    heads + an activation / KV margin) with the card's memory and STOPS with a clear message before anything runs.
The planned sets fit a 48 GB card; the pod is an RTX PRO 6000 (96 GB) or an H100 (80 GB).
"""
import gc
from pathlib import Path

GiB = 1024 ** 3
MARGIN_BYTES = 6 * GiB                      # activations, KV cache, the KL set's working tensors, fragmentation
HEAD32_BYTES_LLAMA = 128_256 * 4_096 * 4    # one fp32 lm_head copy (Engine.head32)
NOMINAL_BYTES = {"base": 16_060_522_496, "ots": 16_060_522_496, "judge": 14_483_464_192}   # bf16 weights
MIN_CARD_BYTES = 48 * 10 ** 9               # the code must pass the preflight on a 48 GB card (coordinator B1)
# every set of models one step keeps on the GPU together (the largest decides)
STAGE_SETS = {
    "C1-P": (("base", "judge"), ("base",), ("ots",)),
    "dryrun": (("base", "judge"), ("base",), ("ots",), ("ots", "judge")),
    "C1-S": (("base", "judge"),),
    "C1-M": (("base", "judge"), ("ots", "judge"), ("base",), ("ots",)),
    "post-freeze": (("base",), ("ots",)),
    "C1-X": (("base",),),
}
ENGINES = ("base", "ots")                    # Llama engines carry an fp32 head when resident


class MemoryStop(SystemExit):
    pass


def dir_bytes(d):
    """Weight bytes on disk (safetensors; bf16 on disk = bf16 in memory)."""
    if d is None:
        return None
    fs = list(Path(d).glob("*.safetensors"))
    return sum(f.stat().st_size for f in fs) or None


def set_bytes(names, sizes):
    return sum(sizes[n] + (HEAD32_BYTES_LLAMA if n in ENGINES else 0) for n in names)


def plan(stage, sizes=None):
    """-> (peak bytes, the peak set). sizes: {name: weight bytes} (defaults: the nominal 8B / 7B sizes)."""
    sz = dict(NOMINAL_BYTES, **{k: v for k, v in (sizes or {}).items() if v})
    best = max(STAGE_SETS[stage], key=lambda s: set_bytes(s, sz))
    return set_bytes(best, sz) + MARGIN_BYTES, best


def preflight(stage, total_bytes, sizes=None):
    """STOP unless the stage's largest resident set fits the card. -> report."""
    need, peak = plan(stage, sizes)
    rep = {"stage": stage, "need_gb": round(need / 1e9, 2), "card_gb": round(total_bytes / 1e9, 2),
           "peak_set": list(peak)}
    if need > total_bytes:
        raise MemoryStop(f"GPU memory preflight ({stage}): the resident set {list(peak)} needs about "
                         f"{rep['need_gb']} GB (weights + fp32 heads + {MARGIN_BYTES // GiB} GiB margin) but the card "
                         f"has {rep['card_gb']} GB. Use an RTX PRO 6000 (96 GB) or an H100 80 GB (>= 48 GB minimum).")
    return rep


def cuda_total_bytes():
    import torch
    if not torch.cuda.is_available():
        return None
    return torch.cuda.mem_get_info()[1]


class Residency:
    """Which big models are on the GPU. loaders: {name: () -> object} (lazy); movers: (obj, device) -> None."""

    def __init__(self, device, loaders, objects=None, mover=None):
        self.device = device
        self.loaders = dict(loaders)
        self.objs = dict(objects or {})
        self.on_gpu = set(self.objs)                    # objects handed in are where they were built
        self.mover = mover or move
        self.log = []

    def get(self, name):
        if name not in self.objs:
            if name not in self.loaders or self.loaders[name] is None:
                return None
            self.objs[name] = self.loaders[name]()
            self.on_gpu.add(name)
            self.log.append(("load", name))
        return self.objs[name]

    def use(self, *names):
        """Offload every loaded model not named, then bring the named ones (loading lazily) onto the device."""
        for n in sorted(self.on_gpu - set(names)):
            self.mover(self.objs[n], "cpu")
            self.on_gpu.discard(n)
            self.log.append(("offload", n))
        free_cuda()
        out = {}
        for n in names:
            o = self.get(n)
            if o is not None and n not in self.on_gpu:
                self.mover(o, self.device)
                self.on_gpu.add(n)
                self.log.append(("onload", n))
            out[n] = o
        return out

    def drop(self, name):
        o = self.objs.pop(name, None)
        self.on_gpu.discard(name)
        if o is not None and hasattr(o, "model"):
            del o.model
        free_cuda()


def move(obj, device):
    """An Engine (runa) or a WildGuard judge: move its model; an offloaded engine drops its cached fp32 head."""
    m = getattr(obj, "model", None)
    if m is None:
        return
    if str(device) == "cpu" and hasattr(obj, "_W32"):
        obj._W32 = None                                   # freed; head32 re-casts it on the next use
    m.to(device)


def free_cuda():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
