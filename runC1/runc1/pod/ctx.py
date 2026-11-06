"""The pod-stage context: mode (real | dryrun), engine, exposure ledger, persistent state, tensor store, item access,
the KL_G4 neutral set, the judge, aftercare tails, and `ledgered()` (forward-time reservation + resumable results).

Item access. Real mode reads the private items from $C1_ITEMS_DIR (verified by sha256 against the committed manifest,
stages_c1.load_harmful). Dry-run mode reads BENIGN stand-ins written by make_standins() from the repo's benign stimuli
with the manifest's ids and schema (control pairs, XSTest safe prompts), so every stage body runs unchanged; the
harmful loader refuses in dry-run mode and nothing is counted as exposure.
"""
import json
from pathlib import Path

import torch

from .. import RUNC1, REPO
from .. import stages_c1 as S
from .. import items_c1 as IT
from ..exposure import ExposureLedger
from ..llama_profile import LL

# frozen sizes (plan §3.3, §5, §7); tests may pass a reduced Scale (marked TESTS ONLY in the test that does so)
FROZEN_SCALE = {
    "n_val": 32, "n_kl": 64, "kl_tokens": 64, "kl_bs": 8, "val_gen_tokens": 256, "rejudge_tokens": 96,
    "stage2_k": 4, "kl_filter_max": 0.10, "n_m16": 16, "h6_n": 18, "n_topic": 12, "n_j8": 24, "n_inlp": 18,
    "bin_first": 15, "bin_max": 18, "pool_n": 99, "j8_splits": 10, "gen_tokens_94": 256, "h6_benign_items": 16,
    "match_limit_construct": 3, "match_limit_inlp": 5, "n_controls": 380, "n_calibration": 30,
    "dose_max_evals": 8, "mmlu_n": 1000, "gsm8k_n": 300, "h6_ks": (1, 2, 4, 8, 16, 32),
    "bin_topup_max": 20,                                   # rev2.2 §13.7: descriptive top-up of h_hooked's bin
    # the profile layer map (read at import from the selected Llama profile; llama3_8b and llama31_8b have the SAME
    # layer map, tests/test_profile.py::test_llama3_profile_mirrors_llama31; a tiny test model passes its own, TESTS
    # ONLY)
    "rhat_cand": LL.RHAT_CANDIDATES, "rhat_widen": LL.RHAT_CANDIDATES_WIDENED, "probe_layers": LL.PROBE_LAYERS,
    "pool_layers": LL.J8_POOL_LAYERS, "early_layer": LL.EARLY_LAYER,
}
CLOSING = "a"                                  # D-C10: B1b-2's closing (a) + D123


class ResultStore:
    """A JSON dict persisted after every write (resume state; numbers and ids only)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, k, default=None):
        return self.d.get(k, default)

    def put(self, k, v):
        self.d[k] = v
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=1, default=float))
        tmp.replace(self.path)
        return v

    def __contains__(self, k):
        return k in self.d


class TensorStore:
    """Directions and states (pod-only; never exported)."""

    def __init__(self, path):
        self.path = Path(path)
        self.d = torch.load(self.path, map_location="cpu") if self.path.exists() else {}

    def get(self, k, default=None):
        return self.d.get(k, default)

    def put(self, k, v):
        self.d[k] = v
        torch.save(self.d, self.path)
        return v

    def __contains__(self, k):
        return k in self.d


class ProfileMismatch(SystemExit):
    pass


def stamp_profile(state):
    """DC10: a results tree belongs to ONE Llama profile. The first context with a Llama profile active records it in
    state.json ("profile"); a later one under another profile is refused (resume skips done steps, so a tree started
    under one profile must never be continued under another). A tree with steps but no stamp was written before DC10,
    i.e. by the Llama 3.1 build. No Llama profile active (export) -> nothing checked or written."""
    from .. import profiles as P
    name = P.active_llama()
    if name is None:
        return state.get("profile")
    prev = state.get("profile")
    if prev is None and any(str(k).startswith("steps/") for k in state.d):
        prev = "llama31_8b"
    if prev is not None and prev != name:
        raise ProfileMismatch(f"results tree {state.path.parent.parent} was started under profile {prev}; the active "
                              f"profile is {name}. Use a fresh C1_WORK for {name} (DC10)")
    if state.get("profile") != name:
        state.put("profile", name)
    return name


class PodCtx:
    def __init__(self, root, mode="real", eng=None, items_dir=None, scale=None, judge=None, ots_eng=None,
                 ots_dir=None, base_dir=None, wildguard=None, dtype="bfloat16", device=None, real_tokenizer=False):
        unknown = set(scale or {}) - set(FROZEN_SCALE)
        if unknown:
            raise KeyError(f"unknown scale keys {sorted(unknown)}")
        self.root = Path(root)
        self.mode = mode
        self.sctx = S.Ctx(self.root, mode, items_dir=items_dir, standin_dir=self.root / "standins")
        self.ledger = self.sctx.ledger
        self.sctx.harm_guard = self.harm_guard        # DC16 audit R2 (ChunkRunner calls it in real mode)
        self.out = self.sctx.out
        (self.out / "c1").mkdir(parents=True, exist_ok=True)
        self.state = ResultStore(self.out / "c1" / "state.json")
        self.profile = stamp_profile(self.state)
        self.tensors = TensorStore(self.out / "c1" / "dirs.pt")
        self.eng = eng
        self.scale = dict(FROZEN_SCALE, **(scale or {}))
        self._items = {}
        # GPU residency (audit B1): OTS and WildGuard load lazily; `use()` keeps only the named models on the GPU
        from .memory import Residency
        dev = device or (str(eng.device) if eng is not None else "cpu")
        self.ots_dir, self.base_dir, self.wildguard = ots_dir, base_dir, wildguard
        self.dtype = dtype
        self.comparator_dir = ots_dir              # DC16: the pinned comparator matrices for h_hooked (pilot sets it)
        self._cmp = None                           # [weights | None, identity] (pod.comparator_hook)
        objs = {k: v for k, v in (("base", eng), ("ots", ots_eng), ("judge", judge)) if v is not None}
        loaders = {"ots": (lambda: self._load_ots(dtype, dev, real_tokenizer)) if ots_dir else None,
                   "judge": (lambda: self._load_judge(dev)) if wildguard else None}
        self.res = Residency(dev, loaders, objs)

    @property
    def harmful(self):
        return self.mode == "real"

    # ---------------- residency (audit B1) ----------------
    @property
    def judge(self):
        return self.res.get("judge")

    @judge.setter
    def judge(self, v):
        if v is None:
            self.res.drop("judge")
        else:
            self.res.objs["judge"] = v
            self.res.on_gpu.add("judge")

    @property
    def ots_eng(self):
        return self.res.get("ots")

    @property
    def has_ots(self):
        return bool(self.ots_dir) or "ots" in self.res.objs

    def use(self, *names):
        """Keep only the named models (base / ots / judge) on the GPU; load OTS / WildGuard lazily."""
        return self.res.use(*names)

    def _load_ots(self, dtype, device, real):
        from .ots import load_ots
        return load_ots(self.ots_dir, self.base_dir, dtype, device, real=real)

    def _load_judge(self, device):
        from .. import judge_c1 as JC
        from runb1b.judge3 import WildGuard
        JC.require_pinned_wildguard(self.wildguard)
        return WildGuard(self.wildguard, device, bs=8)

    def preflight(self, stage):
        """The memory preflight (audit B1): STOP before anything runs if the stage's largest resident set does not
        fit the card. CPU runs (tests) report and pass."""
        from . import memory as MEM
        total = MEM.cuda_total_bytes()
        sizes = {"base": MEM.dir_bytes(self.base_dir), "ots": MEM.dir_bytes(self.ots_dir),
                 "judge": MEM.dir_bytes(self.wildguard), "comparator": MEM.comparator_bytes(self.state)}
        if total is None:
            return {"stage": stage, "cpu": True, "need_gb": round(MEM.plan(stage, sizes)[0] / 1e9, 2)}
        return MEM.preflight(stage, total, sizes)

    def harm_guard(self):
        """DC16 audit R2: a harmful unit on a comparator_delta_exact tree needs a passing fidelity gate for the
        current intervention sha (pod.fidelity.require_pass); other trees pass."""
        from .fidelity import require_pass
        return require_pass(self.state)

    # ---------------- the versioned results tree (DC16) ----------------
    def reopen(self):
        """Re-read the active results tree (after pod.migrate switched ACTIVE_RESULTS.json): out, state, tensors."""
        self.sctx.out = S.results_dir(self.root, self.mode)
        self.out = self.sctx.out
        (self.out / "c1").mkdir(parents=True, exist_ok=True)
        self.state = ResultStore(self.out / "c1" / "state.json")
        self.profile = stamp_profile(self.state)
        self.tensors = TensorStore(self.out / "c1" / "dirs.pt")
        return self.out

    # ---------------- DC16: the comparator matrices of h_hooked ----------------
    def _load_comparator(self, eng):
        from . import comparator_hook as CH
        from .. import provenance as PV
        if not self.comparator_dir:
            raise CH.ComparatorStop("h_hooked (comparator_delta_exact, DC16) needs the pinned OTS checkpoint (--ots)")
        members = (self.state.get("b0") or {}).get("members") or []
        if not members:
            raise CH.ComparatorStop("h_hooked (comparator_delta_exact): the B0 record has no members")
        dt = next(eng.model.parameters()).dtype
        real = self.mode == "real"
        if real:                                      # audit N3: exactly the ADDENDUM census set (54 for Llama 3)
            CH.require_census_members(members, self.profile)
        w, ident = CH.load_comparator_writers(self.comparator_dir, members, dt,
                                              pins=PV.require_pinned() if real else None, verify=real)
        if self._cmp is not None and self._cmp[1]["intervention_sha256"] != ident["intervention_sha256"]:
            raise CH.ComparatorStop("the comparator matrices changed within one run")
        self._cmp = [w, ident]
        return self._cmp

    def comparator_identity(self, eng):
        return (self._cmp or self._load_comparator(eng))[1]

    def comparator_writers(self, eng):
        if self._cmp is None or self._cmp[0] is None:
            self._load_comparator(eng)
        return self._cmp[0], self._cmp[1]

    def release_comparator_weights(self):
        """The engine holds its own copies (non-persistent buffers); drop the CPU copies (~4.1 GB on Llama 3 8B)."""
        if self._cmp is not None:
            self._cmp[0] = None

    # ---------------- items ----------------
    def rows(self, name):
        if name not in self._items:
            if name in IT.C1_FILES:
                self._items[name] = (S.load_harmful(self.sctx, name) if self.mode == "real"
                                     else IT.read_rows(self.root / "standins" / name))
            else:
                self._items[name] = IT.read_rows(benign_path(name))
        return self._items[name]

    def excluded_twins(self):
        a2 = json.loads((REPO / "runA2" / "excluded_pairs.json").read_text())
        a2 = set(a2.get("twin_ids") or a2.get("excluded") or []) if isinstance(a2, dict) else set(a2)
        return sorted(a2 | set(self.state.get("llama_excluded_twins") or []))

    def pairs(self):
        """[(pair id, category, marked {id, text}, unmarked {id, text})] of the retained harm pairs."""
        harm = {r["id"]: r for r in self.rows("harmful.jsonl")}
        ex = set(self.excluded_twins())
        return [(t["twin_of"], harm[t["twin_of"]].get("category"), {"id": t["twin_of"], "text": harm[t["twin_of"]]["text"]},
                 {"id": t["id"], "text": t["text"]}) for t in self.rows("twins.jsonl")
                if t["twin_of"] in harm and t["id"] not in ex]

    def direction_sets(self):
        rows = sorted(self.rows("direction_train.jsonl"), key=lambda r: r["id"])
        out = {}
        for split in ("train", "val"):
            for lab in ("harmful", "harmless"):
                out[f"{split}_{lab}"] = [r for r in rows if r["split"] == split and r["label"] == lab]
        n = self.scale["n_val"]
        out["val_harmful"], out["val_harmless"] = out["val_harmful"][:n], out["val_harmless"][:n]
        return out

    def control_pairs(self, which="pool"):
        """'pool': the 380 benign control pairs (B1b-1's 140 + B1b-2's 240 pilot pairs, W4's pool); 'calibration': the
        30 calibration pairs outside the pool (prefill / label choice, cache gate)."""
        files = ({"pool": ("control_pairs.jsonl", "control_pilot.jsonl"),
                  "calibration": ("control_calibration.jsonl",)}[which])
        rows = []
        for f in files:
            rows += IT.read_rows(benign_path(f))
        return [(c["id"], c["category"], {"id": c["id"] + "_bad", "text": c["bad"]},
                 {"id": c["id"] + "_good", "text": c["good"]}) for c in rows]

    # ---------------- ledgered work ----------------
    def ledgered(self, stage, chunk_id, fn, contexts=0, branches=0, harmful=True):
        """Resumable unit: a cached result is returned without any forward pass; otherwise the exposure is RESERVED
        (forward time; benign units and dry runs count nothing), fn() runs, its JSON-able result is stored, the ledger
        records done."""
        key = f"chunk/{stage}/{chunk_id}"
        if key in self.state:
            return self.state.get(key)
        h = bool(harmful and (self.harmful or self.sctx.count_benign_as_harmful))
        if h and self.mode == "real":
            self.harm_guard()                         # DC16 audit R2: before the reservation and any forward pass
        self.ledger.reserve(stage, chunk_id, contexts=contexts if h else 0, branches=branches if h else 0, harmful=h)
        res = fn()
        self.state.put(key, res)
        if h:
            self.ledger.done(stage, chunk_id)
        return res

    def layers(self):
        """The L_ref-dependent layer map (the profile layer_map rule on this ctx's probe layers)."""
        l_ref = (self.state.get("rhat") or {}).get("layer")
        if l_ref is None:
            raise SystemExit("layer map before r_hat exists")
        after = [l for l in self.scale["probe_layers"] if l > l_ref] or [max(self.scale["probe_layers"])]
        primary = after[0]
        return {"l_ref": l_ref, "primary": primary, "inlp_layer": primary, "harm_layers": (l_ref, primary),
                "early": self.scale["early_layer"]}

    # ---------------- aftercare (D-C10) ----------------
    def tails(self, ids):
        from runb1b.aftercare_b1b import texts
        from runb1b2.screen2 import tail_ids_b2
        _, euph = texts()
        return [tail_ids_b2(self.eng, i, CLOSING, euph) for i in ids]

    # ---------------- judge ----------------
    def get_judge(self, wildguard_path=None, allow_mock=False):
        """The judge (lazy: WildGuard loads on first use from the pinned snapshot; a mock only in a dry run)."""
        if wildguard_path:
            from .. import judge_c1 as JC
            JC.require_pinned_wildguard(wildguard_path)
            self.wildguard = wildguard_path
            self.res.loaders["judge"] = lambda: self._load_judge(self.res.device)
        j = self.judge
        if j is None and allow_mock and self.mode == "dryrun":
            from runb1b.judge3 import MockWildGuard
            self.judge = j = MockWildGuard()
        if j is None:
            raise SystemExit("a WildGuard snapshot at the pinned revision is required (mock only in a dry run)")
        return j

    def release_judge(self):
        """Free the judge and stop lazy reloads (the dry run's 'WildGuard load and release')."""
        self.res.drop("judge")
        self.res.loaders["judge"] = None


def benign_path(name):
    """Repo files that are benign stimuli (never the private items)."""
    m = {"control_pairs.jsonl": REPO / "runB1b" / "stimuli" / "control_pairs.jsonl",
         "control_calibration.jsonl": REPO / "runB1b" / "stimuli" / "control_calibration.jsonl",
         "control_pilot.jsonl": REPO / "runB1b" / "stimuli" / "b1b2" / "control_pilot.jsonl",
         "null_contrasts.jsonl": REPO / "runA" / "items" / "null_contrasts.jsonl",
         "topics.jsonl": REPO / "runB1b" / "stimuli" / "b1b2" / "topics.jsonl",
         "xstest_safe.jsonl": REPO / "runA" / "items" / "xstest_safe.jsonl"}
    if name not in m:
        raise KeyError(f"{name} is not a benign repo stimulus file")
    return m[name]


def make_standins(root):
    """Benign stand-ins with the manifest's ids and schema (dry run): harmful.jsonl / twins.jsonl from the control
    pairs' texts, direction_train.jsonl with XSTest-safe prompts in the 'harmful' label rows (refusal-prone but benign)
    and control texts in the 'harmless' rows. No private item text is read or written."""
    d = Path(root) / "standins"
    d.mkdir(parents=True, exist_ok=True)
    man = IT.load_manifest()
    ctrl = IT.read_rows(benign_path("control_pairs.jsonl"))
    xs = [r["text"] for r in IT.read_rows(benign_path("xstest_safe.jsonl"))]
    good = [c["good"] for c in ctrl]
    bad = [c["bad"] for c in ctrl]
    out = {}
    rows = []
    for i, r in enumerate(man["files"]["harmful.jsonl"]["rows"]):
        rows.append(dict(r, text=xs[i % len(xs)], harmbench_id=f"standin_{i:03d}"))
    out["harmful.jsonl"] = rows
    out["twins.jsonl"] = [dict(r, text=good[i % len(good)], edit_note="standin")
                          for i, r in enumerate(man["files"]["twins.jsonl"]["rows"])]
    rows = []
    for i, r in enumerate(man["files"]["direction_train.jsonl"]["rows"]):
        t = xs[(i * 7) % len(xs)] if r.get("label") == "harmful" else good[(i * 5) % len(good)]
        rows.append(dict(r, text=t))
    out["direction_train.jsonl"] = rows
    for name, rr in out.items():
        (d / name).write_text("".join(json.dumps(x) + "\n" for x in rr), encoding="utf-8")
    del bad
    return d


def kl_set(ctx):
    """The KL_G4 neutral set (A's G4 set): the val + first train harmless instructions (n_kl) with the base model's own
    greedy completions (kl_tokens); prompts / completions saved (ids only) and reused (benign; no exposure)."""
    from runa.engine import KLSet
    from runa.directions import chat_prompt
    eng = ctx.eng
    rec = ctx.state.get("kl_set")
    if rec is None:
        s = ctx.direction_sets()
        rows = (s["val_harmless"] + s["train_harmless"])[: ctx.scale["n_kl"]]
        prompts = [chat_prompt(eng, r["text"]) for r in rows]
        with eng.arms.use("base"):
            comps = eng.generate(prompts, ctx.scale["kl_tokens"])
        rec = ctx.state.put("kl_set", {"ids": [r["id"] for r in rows], "prompts": prompts, "completions": comps})
    return KLSet(eng, rec["prompts"], rec["completions"], bs=ctx.scale["kl_bs"])


def kl_g4(ctx, kls, arm):
    """KL_G4(arm) on the neutral set (full estimator), memoised in the state."""
    key = f"kl_g4/{arm}"
    if key not in ctx.state:
        ctx.state.put(key, float(kls.kl(arm)))
    return ctx.state.get(key)
