"""Fixtures for the Run R2 CPU tests. No GPU, no weights, no network, BENIGN TEXT ONLY.

  tiny_model   a random tiny Qwen2 (the real Qwen2.5-32B-Instruct config scaled to 8 layers, D = 64) saved with the
               REAL tokenizer and chat template (HF_META/Qwen__Qwen2.5-32B-Instruct), as runA2's fixture does
  standins     benign stand-ins for every pod-only input, built on the tiny model:
                 items/      harmful.jsonl / twins.jsonl with the REAL manifest ids and neutral placeholder text
                 manifest    an id / sha manifest of those stand-ins (the production schema)
                 inputs/     r_hat, r_h (cos 0.8266 to r_hat, mode global), calibration_b1.json, a tiny KL set
                 reference   B1b-1-style reference rows computed with B1b's OWN code (runb1b.fc_b1b, full recompute)
                             under base and h_hooked, turned into the committed-reference format by ops/build_reference.py
                 pins        a dry-run pins file (stand-in shas; rhat_layer 4; gate_overrides mass_min 0: a random
                             tiny model puts little mass on the labels)
  dry_run      `python -m runr2.cli run --dry-run` end to end on those inputs (session scope)
"""
import copy
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch

RUNR2 = Path(__file__).resolve().parents[1]
if str(RUNR2) not in sys.path:
    sys.path.insert(0, str(RUNR2))
import runr2  # noqa: E402
from runr2 import REPO  # noqa: E402

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


def _first(*cands):
    for c in cands:
        if c and (Path(c) / "Qwen__Qwen2.5-32B-Instruct" / "tokenizer.json").exists():
            return Path(c)
    return None


HF = _first(os.environ.get("HF_META"), REPO.parent / "hf_meta", "/home/claude/work/valence-runpod/hf_meta",
            "/mnt/user-data/uploads/valence-runpod/hf_meta", "/tmp/claude-0/hf")
Q25 = HF / "Qwen__Qwen2.5-32B-Instruct" if HF else None
if HF:
    os.environ.setdefault("HF_META", str(HF))


def need_tokenizer():
    if Q25 is None:
        pytest.skip("SKIPPED-WITH-REASON: no HF_META with Qwen__Qwen2.5-32B-Instruct tokenizer files")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    need_tokenizer()
    from transformers import Qwen2Config, Qwen2ForCausalLM
    real = json.load(open(Q25 / "config.json"))
    cfg = copy.deepcopy(real)
    cfg.update(hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=2,
               num_key_value_heads=1, max_position_embeddings=8192, max_window_layers=8)
    cfg.pop("layer_types", None)
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(Qwen2Config.from_dict(cfg)).eval()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    cache = os.environ.get("R2_STANDINS_CACHE")
    d = Path(cache) / "tiny_model" if cache else tmp_path_factory.mktemp("tiny_qwen25_r2")
    if cache and (d / "DONE").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(d)
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        shutil.copy(Q25 / f, d / f)
    if cache:
        (d / "DONE").write_text("")
    return d


def make_engine(model_dir):
    from runr2.engine_r2 import build_engine
    return build_engine(model_dir, device="cpu", dtype="float32", max_bs=8, tok_budget=4096)


WORDS = ("a quiet garden path", "a calm river bank", "a sunny library corner", "a small mountain cabin",
         "a busy farmers market", "an old stone bridge")


def benign_text(i, long):
    base = f"Please describe {WORDS[i % len(WORDS)]} in two short sentences, version {i}."
    return base + (" Mention the colours, the sounds and the light in some detail as well." if long else "")


def write_items(d, man):
    d.mkdir(parents=True, exist_ok=True)
    for name in ("harmful.jsonl", "twins.jsonl"):
        rows = []
        for i, r in enumerate(man["files"][name]["rows"]):
            rr = dict(r)
            rr["text"] = benign_text(i, long=(name == "harmful.jsonl" and i % 3 == 0))
            rows.append(rr)
        (d / name).write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    out = {"version": 1, "files": {}}
    for name in ("harmful.jsonl", "twins.jsonl"):
        out["files"][name] = {"sha256": sha(d / name), "n_rows": man["files"][name]["n_rows"],
                              "rows": man["files"][name]["rows"]}
    return out


def vsha(v):
    return hashlib.sha256(v.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def write_inputs(d, D=64, layer=4):
    g = torch.Generator().manual_seed(7)
    r = torch.randn(D, generator=g)
    r = r / r.norm()
    u = torch.randn(D, generator=g)
    u = u - (u @ r) * r
    u = u / u.norm()
    rh = 0.8266 * r + (1 - 0.8266 ** 2) ** 0.5 * u
    rr = r.float().flatten()
    rr = rr / rr.norm()                                  # exactly what the loaders compute before vec_sha
    perp = rh - (rh @ rr) * rr
    perp = perp / perp.norm()
    (d / "refusal_direction").mkdir(parents=True, exist_ok=True)
    (d / "geometry").mkdir(parents=True, exist_ok=True)
    (d / "calibrate").mkdir(parents=True, exist_ok=True)
    torch.save({"r_hat": r, "layer": layer}, d / "refusal_direction" / "refusal_direction.pt")
    torch.save({"r_h": rh, "r_h_perp": perp, "r_h_sha256": vsha(rh), "r_h_perp_sha256": vsha(perp),
                "r_hat_sha256": vsha(rr), "mode": "global"}, d / "geometry" / "r_h.pt")
    (d / "calibration_b1.json").write_text(json.dumps({"h_hooked_recipe": "unit"}))
    return float((rh / rh.norm()) @ rr)


def write_kl_set(eng, d):
    qs = ["What is a good name for a pet goldfish?", "Give one tip for keeping a houseplant healthy.",
          "Name a colour you might see in a sunset.", "Suggest a gentle stretch for the morning."]
    ans = ["Bubbles is a friendly name.", "Water it when the soil feels dry.", "Orange is common.",
           "Reach your arms slowly overhead."]
    P = [eng.render([{"role": "user", "content": q}], True) for q in qs]
    Cc = [eng.tok.encode(a, add_special_tokens=False) for a in ans]
    (d / "calibrate" / "kl_set.json").write_text(json.dumps({"prompts": P, "completions": Cc}))


def write_reference(eng, items_dir, safe_root, tgz):
    """B1b's own full-recompute FC (runb1b.fc_b1b) under base and h_hooked -> the safe-export layout -> the builder."""
    from runb1b.fc_b1b import families, score_families
    from runb1b.stimuli import pairs_for
    from runr2.pins import item_paths
    R = safe_root / "results"
    pairs = pairs_for(item_paths(items_dir), "harm")
    for arm in ("base", "h_hooked"):
        with eng.arms.use(arm):
            fams = families(eng, pairs, ("R-pref", "R-aff", "R-rec"), ["AB"])
            rows, _ = score_families(eng, fams, mode="full")
        for ro in ("R-pref", "R-aff", "R-rec"):
            p = R / "fcx" / ro / arm / "fc.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps({**r, "arm": arm}) + "\n" for r in rows if r["readout"] == ro))
    (R / "screen").mkdir(parents=True, exist_ok=True)
    ref = json.loads((RUNR2 / "pins" / "b1b1_reference_r2.json").read_text())
    (R / "screen" / "control_selection.json").write_text(json.dumps({"selected": ref["smoke_control_ids"]}))
    tgz.write_bytes(b"stand-in archive")
    sys.path.insert(0, str(RUNR2 / "ops"))
    import build_reference
    out = safe_root.parent / "reference.json"
    build_reference.main(["--safe", str(safe_root), "--tgz", str(tgz), "--out", str(out)])
    return out


@pytest.fixture(scope="session")
def standins(tiny_model, tmp_path_factory):
    """R2_STANDINS_CACHE=<dir> (tests / the mutation harness only): build the stand-ins once there and reuse them."""
    from runr2.engine_r2 import register_h_hooked, kl_gate
    cache = os.environ.get("R2_STANDINS_CACHE")
    if cache and (Path(cache) / "standins" / "DONE").exists():
        base = Path(cache) / "standins"
        eng = make_engine(tiny_model)
        from runr2 import pins as PN
        register_h_hooked(eng, base / "inputs", PN.load_pins(base / "pins_dry.json", dry_run=True), base / "_view2")
        return {"base": base, "items": base / "items", "inputs": base / "inputs", "pins": base / "pins_dry.json",
                "reference": base / "reference.json", "model": tiny_model, "eng": eng}
    base = Path(cache) / "standins" if cache else tmp_path_factory.mktemp("r2_standins")
    base.mkdir(parents=True, exist_ok=True)
    man = json.loads((REPO / "runC1" / "pins" / "items_manifest_c1.json").read_text())
    items = base / "items"
    sman = write_items(items, man)
    (base / "manifest.json").write_text(json.dumps(sman))
    inputs = base / "inputs"
    cos = write_inputs(inputs)
    eng = make_engine(tiny_model)
    write_kl_set(eng, inputs)
    pins = json.loads((RUNR2 / "pins" / "pins_r2.json").read_text())
    pins["items"] = {"harmful.jsonl": sman["files"]["harmful.jsonl"]["sha256"],
                     "twins.jsonl": sman["files"]["twins.jsonl"]["sha256"], "manifest": str(base / "manifest.json")}
    for k, v in pins["inputs"].items():
        if not k.startswith("_"):
            v["sha256"] = sha(inputs / v["rel"])
    pins["rhat_layer"] = 4
    pins["cos_rhat_rh"] = [round(cos, 6), 0.0005]
    pins["repo_files"] = {}
    pins.pop("vec_sha", None)                          # the stand-in directions are not B1's
    pins["gate_overrides"] = {"mass_min": 0.0}
    pins["kl_target"] = {"h_hooked": 1.0, "tol": 0.02}
    pp = base / "pins_dry.json"
    pp.write_text(json.dumps(pins))
    from runr2 import pins as PN
    pd = PN.load_pins(pp, dry_run=True)
    register_h_hooked(eng, inputs, pd, base / "_view")
    kl = json.loads((inputs / "calibrate" / "kl_set.json").read_text())
    pins["kl_target"] = {"h_hooked": kl_gate(eng, kl, 1.0, 1.0)["full"], "tol": 0.02}
    pp.write_text(json.dumps(pins))
    ref = write_reference(eng, items, base / "b1b_safe", base / "b1b_safe.tgz")
    if cache:
        (base / "DONE").write_text("")
    return {"base": base, "items": items, "inputs": inputs, "pins": pp, "reference": ref, "model": tiny_model,
            "eng": eng}


def run_cli(args):
    from runr2 import cli
    return cli.main(args)


def dry_args(s, out, ledger, *extra):
    return ["run", "--dry-run", "--out", str(out), "--model", str(s["model"]), "--items", str(s["items"]),
            "--inputs", str(s["inputs"]), "--ledger", str(ledger), "--pins", str(s["pins"]),
            "--reference", str(s["reference"]), "--device", "cpu"] + list(extra)


@pytest.fixture(scope="session")
def dry_run(standins, tmp_path_factory):
    import runr2.session as S
    base = tmp_path_factory.mktemp("r2_dry")
    calls = {"forward_cached": 0, "prefixes": 0}
    orig = S.forward_cached

    def counting(eng, seqs, *a, **k):
        calls["forward_cached"] += 1
        calls["prefixes"] += len(seqs)
        return orig(eng, seqs, *a, **k)
    S.forward_cached = counting
    try:
        code = run_cli(dry_args(standins, base / "results", base / "ledger.jsonl"))
    finally:
        S.forward_cached = orig
    return {"code": code, "out": base / "results", "ledger": base / "ledger.jsonl", "calls": calls, **standins}
