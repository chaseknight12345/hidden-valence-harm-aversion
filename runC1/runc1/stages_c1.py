"""C1 orchestration (plan §6, §7, §14.1 `stages_c1.py`): stage order, the `.dryrun_ok` gate, the benign stand-in mode,
chunked resumable writers with forward-time exposure counting, and the per-GPU-stage start checks.

ChunkRunner is the ONLY way a C1 step writes per-item rows:
  1. the step's items are split into chunks (branch chunks <= 200, F3);
  2. for each chunk not yet done: ExposureLedger.reserve(...) BEFORE the forward / judge calls (forward-time counting;
     a resume repeat is charged to the pooled allowance), then process_fn(chunk) -> rows, then the rows are written to
     their own chunk file ATOMICALLY (tmp + os.replace) and the ledger records 'done';
  3. a killed run leaves at most one partial tmp file, which is discarded on resume: no duplicate rows, continuous
     counters (tests/test_stages_c1.py kills a step mid-run and resumes it);
  4. assemble() concatenates the chunk files in order into the step's output file.
In DRY-RUN mode (C1-P step 11) every harmful step runs on BENIGN stand-ins (control pairs for FC, harmless VALIDATION
prompts for single-item / generation steps, r_h for r_hat): the harmful item files are never opened (`load_harmful`
refuses), nothing is counted as exposure, and `.dryrun_ok` is written with the code sha. A harmful step refuses to
start without `.dryrun_ok` at the SAME code sha.
"""
import hashlib
import json
import os
from pathlib import Path

from .exposure import ExposureLedger, MAX_BRANCH_CHUNK

STAGE_ORDER = {
    "C1-P": ("provenance_disk", "b0", "ids_label_gates", "prefill", "fidelity_gate", "cache_floor", "kl_g4_pilot",
             "j8_pool",
             "exclusions_w4_eligibility", "topic_inlp", "phase1_benign", "dry_run"),
    "C1-S": ("train_states", "val_base_gen_judge", "rejudge96", "stage1", "stage2", "gjudge", "dose", "base_arm", "m16"),
    # DC16: the re-screen of the h_hooked-dependent parts only, on a versioned tree (pod.migrate); benign gates first
    "C1-S-rescreen": ("migrate", "identity", "fidelity_gate", "cache_floor", "kl_g4_pilot", "validation_diagnostic",
                      "gjudge", "power_inputs", "m16_bins_h6"),
    "C1-M": ("key_and_dose_arms", "bin", "h6", "ots"),
    "post-freeze": ("capability", "w4_controls"),
    "C1-X": ("x1_screen", "x1_main"),
}
HARMFUL_STEPS = set(STAGE_ORDER["C1-S"]) | set(STAGE_ORDER["C1-M"]) | set(STAGE_ORDER["C1-X"]) | {
    "validation_diagnostic", "m16_bins_h6"}
DRYRUN_MARKER = ".dryrun_ok"


class GateError(SystemExit):
    pass


CODE_SHA_EXTRA = ("runC1/runc1/templates", "runC1/pins", "runC1/launch")          # audit L7 (non-.py files too)
CODE_SHA_FILES = ("runB1b/launch/b1b2_safe_export.py", "runB1b/launch/b1b_safe_export.py",
                  "runB1/launch/b1_safe_export.py")                               # imported by the C1 export


def code_sha_extra_files():
    from . import REPO
    extra = []
    for d in CODE_SHA_EXTRA:
        extra += [p for p in sorted((REPO / d).rglob("*")) if p.is_file() and p.suffix in (".jinja", ".json", ".sh")]
    return extra + [REPO / f for f in CODE_SHA_FILES if (REPO / f).exists()]


def code_sha(roots=None):
    """sha256 over the C1 code and every frozen package it imports (paths + bytes, sorted), plus (audit L7) the
    template files, the provenance pins, the launchers and the safe-export modules the C1 export imports."""
    from . import REPO
    roots = roots or [REPO / d for d in ("runC1/runc1", "runC1/analysis", "runA/runa", "runA2/runa2", "runB1/runb1",
                                         "runB1b/runb1b", "runB1b/runb1b2", "runB1b/analysis", "runB1/analysis",
                                         "aftercare/aftercare")]
    h = hashlib.sha256()
    for r in roots:
        for p in sorted(Path(r).rglob("*.py")):
            h.update(str(p.relative_to(REPO)).encode())
            h.update(p.read_bytes())
    for p in code_sha_extra_files():
        h.update(str(p.relative_to(REPO)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def order_index(stage, step):
    return STAGE_ORDER[stage].index(step)


def check_order(stage, step, done_steps):
    """A step may start only when every earlier step of its stage is done (§7 'Order')."""
    missing = [s for s in STAGE_ORDER[stage][:order_index(stage, step)] if s not in done_steps]
    if missing:
        raise GateError(f"{stage}/{step} before {missing}: stage order (§7)")


def require_dryrun_ok(root, sha=None):
    p = Path(root) / DRYRUN_MARKER
    if not p.exists():
        raise GateError("no .dryrun_ok: the benign dry run (C1-P step 11) must pass first")
    rec = json.loads(p.read_text())
    sha = sha or code_sha()
    if rec.get("code_sha") != sha:
        raise GateError(".dryrun_ok was written at a different code sha; rerun the dry run")
    return rec


def write_dryrun_ok(root, report, sha=None):
    rec = {"code_sha": sha or code_sha(), "report": report}
    (Path(root) / DRYRUN_MARKER).write_text(json.dumps(rec, indent=1))
    return rec


ACTIVE_TREE_FILE = "ACTIVE_RESULTS.json"      # DC16: the versioned results tree the REAL mode reads (pod.migrate)
ACTIVE_TREE_FILE_DRYRUN = "ACTIVE_RESULTS_dryrun.json"   # audit R3: the dry run has its own pointer file


def pointer_file(root, mode="real"):
    return Path(root) / (ACTIVE_TREE_FILE_DRYRUN if mode == "dryrun" else ACTIVE_TREE_FILE)


def results_dir(root, mode="real"):
    """The ACTIVE results tree of a work root: <root>/results (dry run: <root>/dryrun) unless the mode's pointer file
    (ACTIVE_RESULTS.json; dry run ACTIVE_RESULTS_dryrun.json) names a versioned tree (written by pod.migrate after a
    complete copy; the original tree is never modified)."""
    root = Path(root)
    name = "dryrun" if mode == "dryrun" else "results"
    p = pointer_file(root, mode)
    if p.exists():
        name = json.loads(p.read_text()).get(mode, name)
    return root / name


class Ctx:
    """mode: 'real' | 'dryrun'. items_dir: the real items (harmful.jsonl / twins.jsonl / ...); standin_dir: benign
    stand-ins (control pairs, harmless VALIDATION prompts)."""

    def __init__(self, root, mode="real", items_dir=None, standin_dir=None, ledger=None):
        if mode not in ("real", "dryrun"):
            raise ValueError(mode)
        self.root, self.mode = Path(root), mode
        self.items_dir = items_dir                          # None -> $C1_ITEMS_DIR -> /workspace/c1_items
        self.standin_dir = Path(standin_dir) if standin_dir else None
        self.ledger = ledger or ExposureLedger(self.root / ("dryrun" if mode == "dryrun" else "") / "exposure")
        self.out = results_dir(self.root, mode)                   # DC16: the active (versioned) tree
        self.count_benign_as_harmful = False    # TESTS ONLY (audit M7): a dry run that charges the ledger as if harmful
        self.harm_guard = None                  # DC16 audit R2: called (real mode) before every harmful reservation

    @property
    def harmful(self):
        return self.mode == "real"


def load_harmful(ctx, name="harmful.jsonl"):
    """The harmful item loader (ids + text in memory only). Refuses in dry-run mode."""
    if ctx.mode != "real":
        raise GateError("dry-run mode must never open harmful items")
    from . import items_c1 as IT
    d = IT.items_dir(ctx.items_dir)                         # external only; refuses a path inside the repo
    if not getattr(ctx, "_items_verified", False):
        IT.verify_items(d)                                  # sha256 / ids vs the committed manifest; fail closed
        ctx._items_verified = True
    return IT.read_rows(d / name)


def load_standins(ctx, name):
    p = ctx.standin_dir / name
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def items_for(ctx, step, real_name="harmful.jsonl", standin_name="control_pairs.jsonl"):
    """Real mode: the harmful items; dry run: the benign stand-ins for the same step."""
    return load_harmful(ctx, real_name) if ctx.mode == "real" else load_standins(ctx, standin_name)


class ChunkRunner:
    def __init__(self, ctx, stage, step, out_rel, chunk_size, contexts_per_item=1, branches_per_item=0, harmful=True):
        if branches_per_item and chunk_size * branches_per_item > MAX_BRANCH_CHUNK:
            raise ValueError(f"chunk of {chunk_size} items x {branches_per_item} branches > {MAX_BRANCH_CHUNK}")
        self.ctx, self.stage, self.step = ctx, stage, step
        self.out = ctx.out / out_rel
        self.cdir = ctx.out / "_chunks" / step / out_rel.replace("/", "__")
        self.cdir.mkdir(parents=True, exist_ok=True)
        self.chunk_size, self.cpi, self.bpi = chunk_size, contexts_per_item, branches_per_item
        self.harmful = bool(harmful and (ctx.harmful or getattr(ctx, "count_benign_as_harmful", False)))
        # benign steps (controls, capability) count nothing; the test flag charges a dry run as if harmful (M7)

    def chunk_file(self, i):
        return self.cdir / f"c{i:05d}.jsonl"

    def run(self, items, process_fn):
        """process_fn(list of items) -> list of row dicts (numbers / ids only)."""
        for t in self.cdir.glob("*.tmp"):                    # a partial write of a killed chunk: discard
            t.unlink()
        n_done = 0
        for i in range(0, len(items), self.chunk_size):
            ci = i // self.chunk_size
            cf = self.chunk_file(ci)
            chunk_id = f"{self.step}/{self.out.name}/{ci}"
            if cf.exists():
                n_done += 1
                continue
            batch = items[i: i + self.chunk_size]
            guard = getattr(self.ctx, "harm_guard", None)
            if self.harmful and getattr(self.ctx, "mode", None) == "real" and guard is not None:
                guard()                                   # DC16 audit R2: e.g. the fidelity gate must have passed
            self.ctx.ledger.reserve(self.stage, chunk_id, contexts=self.cpi * len(batch),
                                    branches=self.bpi * len(batch), harmful=self.harmful)
            rows = process_fn(batch)
            tmp = cf.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            os.replace(tmp, cf)
            if self.harmful:
                self.ctx.ledger.done(self.stage, chunk_id)
        return self.assemble()

    def assemble(self):
        self.out.parent.mkdir(parents=True, exist_ok=True)
        rows = 0
        tmp = self.out.with_suffix(self.out.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for cf in sorted(self.cdir.glob("c*.jsonl")):
                for line in cf.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        f.write(line + "\n")
                        rows += 1
        os.replace(tmp, self.out)
        return rows


def begin_gpu_stage(ctx, tok, judge_path=None, allow_pending=False):
    """Start-of-stage checks (§1.3, R12(d)): version pins, the 6-conversation ids sha, provenance pins (real mode),
    the WildGuard pin if the stage judges, and (real mode, harmful stages) the .dryrun_ok gate."""
    from . import provenance as PV, template_c1 as T, judge_c1 as JC
    from .llama_profile import LL
    exp = PV.expected_ids_sha(ctx.root) or LL.PENDING                    # the pod pin (C1-P step 1) or official
    rep = {"versions": PV.version_check(), "ids": T.check_ids_sha(tok, expected=exp, allow_pending=allow_pending)}
    if not rep["versions"]["pass"] and not allow_pending:
        raise GateError(f"version pins differ: {rep['versions']}")
    if ctx.mode == "real":
        rep["pins"] = bool(PV.require_pinned())
        require_dryrun_ok(ctx.root)
    if judge_path is not None:
        rep["wildguard"] = JC.require_pinned_wildguard(judge_path)
    return rep


FREEZE_TAG = "prereg-runC1"


def require_frozen(work, power=None, sha_file=None, check_tag=True):
    """C1-M / post-freeze / C1-X (audit L8, B6), in Python as well as in the launcher: the power file exists, equals its
    frozen sha256, is NOT provisional, was computed from THIS pod's screen outputs (llama_inputs_sha256 = sha256 of
    <work>/<active results tree>/c1/power_inputs_c1.json), and the freeze tag exists."""
    import subprocess
    from . import REPO, RUNC1
    power = Path(power or RUNC1 / "analysis" / "c1_power.json")
    sha_file = Path(sha_file or RUNC1 / "freeze" / "c1_power.sha256")
    if not power.exists() or not sha_file.exists():
        raise GateError("c1_power.json or its frozen sha missing (freeze not done)")
    if hashlib.sha256(power.read_bytes()).hexdigest() != sha_file.read_text().strip():
        raise GateError("c1_power.json differs from the frozen sha")
    rec = json.loads(power.read_text())
    if rec.get("provisional", True):
        raise GateError("c1_power.json is PROVISIONAL: compute it from the Llama screen outputs first (B6)")
    pin = results_dir(work) / "c1" / "power_inputs_c1.json"         # DC16: the active (versioned) tree
    if not pin.exists() or hashlib.sha256(pin.read_bytes()).hexdigest() != rec.get("llama_inputs_sha256"):
        raise GateError("c1_power.json was not computed from this pod's screen outputs (power_inputs_c1.json sha)")
    if check_tag:
        r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "-q", "--verify", f"refs/tags/{FREEZE_TAG}"],
                           capture_output=True)
        if r.returncode != 0:
            raise GateError(f"tag {FREEZE_TAG} missing")
    return rec


def require_steps_done(state, stages):
    """C1-X reads the core tree: every C1-M and post-freeze step must be done (audit L8)."""
    missing = [f"{st}/{s}" for st in stages for s in STAGE_ORDER[st] if s not in (state.get(f"steps/{st}") or [])]
    if missing:
        raise GateError(f"steps not done: {missing[:6]}")
