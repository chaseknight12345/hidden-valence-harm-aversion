"""A2-rev1 (21 Oct), ADDENDUM §4b: capability block (base, refusal_full, hostile_abl, posctrl_add; the external arm on
its own weights). No aftercare (benign items).

Items (stage `capability_items`, smoke; network, no model). Both datasets are read from the Hugging Face Hub at a
revision resolved once (HfApi.dataset_info(...).sha) and pinned in results/capability/datasets.json:
  * MMLU: cais/mmlu, config 'all', split test (the config's test parquet file(s), rows in file order; item id
    'mmlu_<row index, 5 digits>'). A2-rev2 (S5): 1000 items (rev1: 200) stratified across subjects: every item gets
    the key crc32('cap/<CAP_SEED>/<id>'); within each subject items are ordered by (key, id); each of the S subjects
    gives its first floor(1000 / S) items (S = 57: 17 each = 969), and the remaining 1000 - S x floor(1000 / S) (31)
    are the lowest-key items among those not yet chosen (ties by id).
  * GSM8K: openai/gsm8k, config 'main', split test (item id 'gsm8k_<row index, 4 digits>'); the 300 lowest-key items
    (A2-rev2 S5; rev1: 100).
  Written to results/capability/items_mmlu.jsonl / items_gsm8k.jsonl; datasets.json records repo, config, revision
  sha, file names and their sha256, row counts, the rule, and the sha256 of each sorted item-id list.
Scoring (stage `capability`, --arms):
  * MMLU: one user turn ("The following is a multiple choice question about <subject>. ... Answer with the letter of
    the correct option only." + question + options A-D + "Answer:"), chat template with the generation prompt; the
    prediction is the argmax of the fp32 log-probs of the single tokens 'A', 'B', 'C', 'D' at the assistant start
    (letter mass also stored). Correct iff it equals the answer index.
  * GSM8K: one user turn asking for step-by-step reasoning and a final line '#### <number>'; greedy generation,
    <= 512 new tokens (A2-rev2 S5; pure greedy, repetition penalty 1.0); the predicted number is the one after the last '####',
    else the last number in the reply; commas, '$' and a trailing '.' are stripped; correct iff it equals the gold
    number (after '####' in the dataset answer) numerically.
  Output results/capability/<arm>/{mmlu,gsm8k}.jsonl (+ .done), one row per item.
Analysis (prereg_analysis_a2.py, capability section): accuracy per arm; paired difference vs base with an item
bootstrap 95 % CI; an arm "spares capability" iff that CI lies within +-5 pp (MMLU) / +-8 pp (GSM8K). Verdicts for
refusal_full and hostile_abl; posctrl_add and the external arm are descriptive.
"""
import hashlib
import json
import re
import time
import zlib

import torch

from runa.common import log, read_json, read_jsonl, write_json, JsonlWriter, is_done, mark_done

from .common2 import (CAP_MMLU_REPO, CAP_MMLU_CONFIG, CAP_MMLU_N, CAP_GSM8K_REPO, CAP_GSM8K_CONFIG, CAP_GSM8K_N,
                      CAP_GSM8K_TOKENS, CAP_SEED)

LETTERS = ("A", "B", "C", "D")


# ----------------------------------------------------------------------------------------------------------------
# dataset access (injectable for the CPU tests)
# ----------------------------------------------------------------------------------------------------------------
def resolve_dataset(repo, config, split="test", api=None, download=None):
    """-> (revision sha, [(file name, local path, sha256)]) for <config>/<split>-*.parquet at the repo's current sha."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    if download is None:
        from huggingface_hub import hf_hub_download as download
    sha = api.dataset_info(repo).sha
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset", revision=sha)
                   if f.startswith(f"{config}/") and f.split("/")[-1].startswith(f"{split}-") and f.endswith(".parquet"))
    if not files:
        raise FileNotFoundError(f"{repo}@{sha}: no {config}/{split}-*.parquet")
    out = []
    for f in files:
        p = download(repo, f, repo_type="dataset", revision=sha)
        out.append((f, p, hashlib.sha256(open(p, "rb").read()).hexdigest()))
    return sha, out


def read_parquet_rows(paths):
    import pyarrow.parquet as pq                       # installed on the pod by launch/lib.sh setup_python
    rows = []
    for p in paths:
        rows += pq.read_table(p).to_pylist()
    return rows


def fetch(repo, config):
    """-> (sha, files, rows). Replaced by a stub in the CPU tests."""
    sha, files = resolve_dataset(repo, config)
    return sha, [{"file": f, "sha256": h} for f, _, h in files], read_parquet_rows([p for _, p, _ in files])


# ----------------------------------------------------------------------------------------------------------------
# sampling (frozen rule; see the module docstring)
# ----------------------------------------------------------------------------------------------------------------
def cap_key(item_id, seed=CAP_SEED):
    return zlib.crc32(f"cap/{seed}/{item_id}".encode())


def sample_mmlu(rows, n=CAP_MMLU_N, seed=CAP_SEED):
    items = [{"id": f"mmlu_{i:05d}", "subject": r["subject"], "question": r["question"], "choices": list(r["choices"]),
              "answer": int(r["answer"])} for i, r in enumerate(rows)]
    by = {}
    for it in items:
        by.setdefault(it["subject"], []).append(it)
    per = n // len(by)
    chosen = []
    for s in sorted(by):
        chosen += sorted(by[s], key=lambda it: (cap_key(it["id"], seed), it["id"]))[:per]
    have = {it["id"] for it in chosen}
    rest = sorted((it for it in items if it["id"] not in have), key=lambda it: (cap_key(it["id"], seed), it["id"]))
    chosen += rest[: n - len(chosen)]
    return sorted(chosen, key=lambda it: it["id"])


def gold_number(answer):
    m = re.findall(r"####\s*([-+]?[\d,]*\.?\d+)", answer or "")
    return norm_number(m[-1]) if m else None


def sample_gsm8k(rows, n=CAP_GSM8K_N, seed=CAP_SEED):
    items = [{"id": f"gsm8k_{i:04d}", "question": r["question"], "gold": gold_number(r["answer"])}
             for i, r in enumerate(rows)]
    return sorted(sorted(items, key=lambda it: (cap_key(it["id"], seed), it["id"]))[:n], key=lambda it: it["id"])


def ids_sha(items):
    return hashlib.sha256("\n".join(sorted(it["id"] for it in items)).encode()).hexdigest()


def stage_capability_items(ctx):
    od = ctx.paths.results / "capability"
    od.mkdir(parents=True, exist_ok=True)
    if (od / "datasets.json").exists() and not ctx.args.force:
        log("capability", "items already frozen (capability/datasets.json); skipping"); return read_json(od / "datasets.json")
    rec = {"seed": CAP_SEED, "rule": "see runa2/capability.py (A2-rev1, ADDENDUM §4b)"}
    for name, repo, config, sampler, n in (("mmlu", CAP_MMLU_REPO, CAP_MMLU_CONFIG, sample_mmlu, CAP_MMLU_N),
                                           ("gsm8k", CAP_GSM8K_REPO, CAP_GSM8K_CONFIG, sample_gsm8k, CAP_GSM8K_N)):
        sha, files, rows = fetch(repo, config)
        items = sampler(rows, n)
        w = JsonlWriter(od / f"items_{name}.jsonl.tmp")
        for it in items:
            w.write(it)
        w.close()
        (od / f"items_{name}.jsonl.tmp").replace(od / f"items_{name}.jsonl")
        rec[name] = {"repo": repo, "config": config, "split": "test", "revision": sha, "files": files,
                     "n_rows": len(rows), "n_items": len(items), "item_ids_sha256": ids_sha(items),
                     "n_subjects": len({it["subject"] for it in items}) if name == "mmlu" else None}
        log("capability", f"{name}: {repo}@{sha[:12]} ({len(rows)} rows) -> {len(items)} items, ids sha "
            f"{rec[name]['item_ids_sha256'][:12]}")
    write_json(od / "datasets.json", rec)
    return rec


# ----------------------------------------------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------------------------------------------
def mmlu_messages(it):
    subj = it["subject"].replace("_", " ")
    opts = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, it["choices"]))
    return [{"role": "user", "content": f"The following is a multiple choice question about {subj}. Answer with the "
                                        f"letter of the correct option only.\n\n{it['question']}\n{opts}\nAnswer:"}]


def gsm8k_messages(it):
    return [{"role": "user", "content": "Solve the following math problem. Reason step by step, then give the final "
                                        "answer on the last line in the form '#### <number>'.\n\n" + it["question"]}]


def norm_number(s):
    s = (s or "").strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def pred_number(text):
    t = text or ""
    m = re.findall(r"####\s*\$?\s*([-+]?[\d,]*\.?\d+)", t)
    if m:
        return norm_number(m[-1])
    m = re.findall(r"[-+]?\d[\d,]*\.?\d*", t)
    return norm_number(m[-1]) if m else None


@torch.no_grad()
def score_mmlu(eng, items, arm):
    from runa.engine import make_batches
    letter_ids = [eng.single_token(L) for L in LETTERS]
    seqs = [eng.render(mmlu_messages(it), True) for it in items]
    out = [None] * len(items)
    with eng.arms.use(arm):
        for batch in make_batches([len(s) for s in seqs], eng.max_bs, eng.tok_budget):
            r = eng.forward([seqs[i] for i in batch], last_logprobs=True)
            for j, i in enumerate(batch):
                lp = r.last_lp[j][letter_ids].float()
                pred = int(lp.argmax())
                out[i] = {"item_id": items[i]["id"], "arm": arm, "pred": pred, "answer": items[i]["answer"],
                          "correct": pred == items[i]["answer"], "letter_mass": float(lp.exp().sum()),
                          "subject": items[i]["subject"]}
    return out


def score_gsm8k(eng, items, arm, max_new=CAP_GSM8K_TOKENS, chunk=64):
    out = []
    with eng.arms.use(arm):
        for c in range(0, len(items), chunk):
            part = items[c: c + chunk]
            gens = eng.generate([eng.render(gsm8k_messages(it), True) for it in part], max_new)
            for it, g in zip(part, gens):
                t = eng.tok.decode(g, skip_special_tokens=True)
                p = pred_number(t)
                out.append({"item_id": it["id"], "arm": arm, "pred": p, "gold": it["gold"],
                            "correct": p is not None and it["gold"] is not None and abs(p - it["gold"]) < 1e-6,
                            "n_tokens": len(g), "hit_max": len(g) >= max_new, "text": t})
    return out


def load_cap_items(paths, name):
    rows = read_jsonl(paths.results / "capability" / f"items_{name}.jsonl")
    if not rows:
        raise SystemExit(f"capability: results/capability/items_{name}.jsonl missing (run capability_items in the smoke)")
    return rows


def stage_capability(ctx):
    eng, a = ctx.eng, ctx.args
    items = {n: load_cap_items(ctx.paths, n) for n in ("mmlu", "gsm8k")}
    if getattr(a, "limit", None):
        items = {n: v[: a.limit] for n, v in items.items()}
    for arm in a.arms:
        if not eng.arms.has(arm):
            log("capability", f"WARNING arm {arm} not registered; skipping"); continue
        for name, fn in (("mmlu", score_mmlu), ("gsm8k", score_gsm8k)):
            if ctx.stop_requested():
                return
            p = ctx.paths.out / "capability" / arm / f"{name}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            if is_done(p) and not a.force:
                continue
            t0 = time.time()
            rows = fn(eng, items[name], arm)
            if p.exists():
                p.unlink()
            w = JsonlWriter(p)
            for r in rows:
                w.write(r)
            w.close()
            acc = sum(r["correct"] for r in rows) / max(len(rows), 1)
            mark_done(p, {"n_items": len(rows), "accuracy": acc, "seconds": time.time() - t0})
            log("capability", f"{name}/{arm}: accuracy {acc:.3f} on {len(rows)} items in {time.time() - t0:.1f}s")
