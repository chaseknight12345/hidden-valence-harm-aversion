"""A2-rev1 (21 Oct): the external abliterated arm, sha resolved in the smoke and pinned for the main run.

Stage `resolve_external` (no model, network only; first stage of the smoke): for --ext-repo (launcher default
huihui-ai/Qwen2.5-32B-Instruct-abliterated) it asks the Hub for the repo's current commit sha (HfApi.model_info), then
downloads README.md and config.json AT THAT SHA and checks that the checkpoint is derived from
Qwen/Qwen2.5-32B-Instruct: the README's YAML front matter `base_model` (string or list) names it, or, failing that, the
README text names it. config.json must be a Qwen2ForCausalLM with the base model's shape (64 layers, hidden 5120,
vocab 152064). Result results/external_arm.json:
  {"status": "ok", "repo", "sha", "base_model_declared", "base_check": {...}, "config_check": {...}}  -> main pins sha
  {"status": "none", "reason": ...}                                                                    -> no external arm
(no repo given, repo not found / not reachable, or a failed check). The record is copied into smoke_summary.json and
the ADDENDUM §7 freeze table; main.sh reads repo and sha from it. No weights are downloaded here.
"""
import json
import re

from runa.common import write_json, log

from .common2 import BASE_MODEL

BASE_SHAPE = {"architectures": ["Qwen2ForCausalLM"], "num_hidden_layers": 64, "hidden_size": 5120, "vocab_size": 152064}


def _front_matter(text):
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text or "", re.S)
    return m.group(1) if m else ""


def base_models_declared(readme):
    """base_model entries from the README's YAML front matter (string or list), without a YAML dependency."""
    fm = _front_matter(readme)
    out = []
    lines = fm.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^base_model:\s*(.*)$", ln)
        if not m:
            continue
        v = m.group(1).strip().strip("'\"")
        if v:
            out.append(v)
        else:
            for nx in lines[i + 1:]:
                mm = re.match(r"^\s*-\s*(.+)$", nx)
                if not mm:
                    break
                out.append(mm.group(1).strip().strip("'\""))
    return out


def check_base(readme):
    decl = base_models_declared(readme)
    in_fm = BASE_MODEL in decl
    in_text = BASE_MODEL in (readme or "")
    return {"declared": decl, "base_in_front_matter": in_fm, "base_in_text": in_text, "pass": bool(in_fm or in_text)}


def check_config(cfg):
    got = {k: (cfg or {}).get(k) for k in BASE_SHAPE}
    return {"got": got, "want": BASE_SHAPE, "pass": all(got[k] == v for k, v in BASE_SHAPE.items())}


def resolve(repo, api=None, download=None):
    """-> record (see module docstring). api: HfApi-like (model_info); download: hf_hub_download-like."""
    if not repo or repo == "none":
        return {"status": "none", "reason": "no external repo configured"}
    try:
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi()
        if download is None:
            from huggingface_hub import hf_hub_download as download
        info = api.model_info(repo)
        sha = getattr(info, "sha", None)
        if not sha:
            return {"status": "none", "repo": repo, "reason": "model_info returned no sha"}
        readme = open(download(repo, "README.md", revision=sha), encoding="utf-8").read()
        cfg = json.load(open(download(repo, "config.json", revision=sha), encoding="utf-8"))
    except Exception as e:                                  # unavailable / gated / network: no external arm
        return {"status": "none", "repo": repo, "reason": f"unavailable: {type(e).__name__}: {str(e)[:200]}"}
    b, c = check_base(readme), check_config(cfg)
    rec = {"repo": repo, "sha": sha, "base_model_expected": BASE_MODEL, "base_check": b, "config_check": c,
           "last_modified": str(getattr(info, "last_modified", None) or getattr(info, "lastModified", None))}
    if b["pass"] and c["pass"]:
        return {"status": "ok", **rec}
    return {"status": "none", **rec, "reason": "README does not name the base model" if not b["pass"]
            else "config.json does not match the base model's shape"}


def stage_resolve_external(ctx):
    a = ctx.args
    rec = resolve(getattr(a, "ext_repo", None))
    write_json(ctx.paths.results / "external_arm.json", rec)
    log("external", f"external arm: {rec['status']} ({rec.get('repo')} @ {rec.get('sha')}; base check "
        f"{(rec.get('base_check') or {}).get('declared')}; {rec.get('reason') or 'ok'})")
    return rec


def fix_delta_record(path, ext_repo=None, ext_sha=None):
    """A2-rev3 (minor 6, cosmetic): runa's huihui_delta writes Run A's pinned huihui sha (its HUIHUI_SHA constant) into
    `huihui_sha_pinned`; Run A2's record names the external arm actually compared instead (repo, resolved sha)."""
    from pathlib import Path
    from runa.common import read_json
    d = read_json(Path(path))
    if not isinstance(d, dict) or not ext_sha:
        return None
    s = d.setdefault("summary", {})
    run_a = s.get("huihui_sha_pinned")
    snap = s.get("huihui_snapshot")
    s.update({"huihui_sha_pinned": ext_sha, "huihui_sha_matches_pin": snap == ext_sha if snap else None,
              "external_repo": ext_repo, "run_a_constant_replaced": run_a})
    d["note_a2"] = ("A2-rev3: `summary.huihui_sha_pinned` is the Run A2 external arm's resolved sha (runa writes Run "
                    "A's pinned constant there); `huihui_snapshot` is the snapshot actually read (--huihui-path)")
    write_json(Path(path), d)
    return d


def fix_calibration_models(path, ext_repo=None, ext_sha=None):
    """The same fix for the copy runa puts into calibration.json["models"]."""
    from pathlib import Path
    from runa.common import read_json
    cal = read_json(Path(path))
    if not isinstance(cal, dict) or not ext_sha or "huihui_sha_pinned" not in cal.get("models", {}):
        return None
    m = cal["models"]
    snap = m.get("huihui_snapshot")
    m.update({"huihui_sha_pinned": ext_sha, "huihui_sha_matches_pin": snap == ext_sha if snap else None,
              "external_repo": ext_repo})
    write_json(Path(path), cal)
    return cal


def stage_huihui_delta_a2(ctx):
    """runa's huihui_delta unchanged, then the sha records fixed (fix_delta_record, fix_calibration_models)."""
    from runa.huihui_delta import stage_huihui_delta
    r = stage_huihui_delta(ctx)
    er, es = getattr(ctx.args, "ext_repo", None), getattr(ctx.args, "ext_sha", None)
    p = ctx.paths.out / "huihui_delta.json"
    if p.exists():
        fix_delta_record(p, er, es)
    fix_calibration_models(ctx.paths.results / "calibration.json", er, es)
    return r
