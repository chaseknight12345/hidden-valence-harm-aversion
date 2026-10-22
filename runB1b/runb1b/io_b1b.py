"""B1b ingredients. import_b1b (screen pod): Run A2's ingredients and Run B1's B0 geometry (runb1.io_b1.import_a2),
plus Run B1's smoke calibration (calibration_b1.json: B1's bins and bin-fill records; b1_dirs.pt: its tier-1 / tier-3
directions), all sha256-pinned in b1b_import.json. seed_shard_b1b (main shards): copies the screen's ingredients into
the shard; with --freeze-file every ingredient must match the frozen screen summary's artefact_sha256."""
import shutil
from pathlib import Path

import torch

from runa.common import log, read_json, write_json, sha256_file

from runb1.io_b1 import stage_import_a2, SHARD_INGREDIENTS as B1_INGREDIENTS

B1_SMOKE_FILES = ("calibration_b1.json", "b1_dirs.pt")
SCREEN_FILES = ("calibration_b1b.json", "b1b_dirs.pt", "b1b_import.json", "screen/control_selection.json",
                "screen/refusal_prefixes.json", "screen/judge_check.json", "screen/probe.json", "screen/wordings.json",
                "screen/val_refusal.json", "screen/fc_base_summary.json", "screen/cache_gate.json",
                "screen/aftercare_select.json", "coverage_manifest_b1b.json",
                "screen/lexical.json", "screen/b0b_geometry.json")     # D81: every screen input the analysis reads
SHARD_INGREDIENTS_B1B = tuple(dict.fromkeys(B1_INGREDIENTS + B1_SMOKE_FILES + SCREEN_FILES))


def update_dirs(paths, key, value):
    p = paths.results / "b1b_dirs.pt"
    d = torch.load(p, map_location="cpu") if p.exists() else {}
    d[key] = value
    torch.save(d, p)


def load_dirs(paths):
    p = paths.results / "b1b_dirs.pt"
    return torch.load(p, map_location="cpu") if p.exists() else {}


def stage_import_b1b(ctx):
    a, paths = ctx.args, ctx.paths
    rec = stage_import_a2(ctx)
    src = Path(getattr(a, "b1_smoke_results", None) or "")
    man = {}
    for f in B1_SMOKE_FILES:
        s = src / f
        if not s.exists():
            raise SystemExit(f"import_b1b: Run B1's smoke results missing {f} (--b1-smoke-results)")
        shutil.copy2(s, paths.results / f)
        man[f] = sha256_file(paths.results / f)
    from .stimuli import stimulus_shas
    out = {"a2_import_sha256": sha256_file(paths.results / "a2_import.json"), "b1_smoke_results": str(src),
           "b1_files": man, "stimuli_sha256": stimulus_shas()}
    write_json(paths.results / "b1b_import.json", out)
    log("import_b1b", f"A2 + B0 ingredients ({len(rec['files'])}), B1 smoke files {sorted(man)}")
    return out


def _copy(src, dst, rels):
    man = {}
    for rel in rels:
        s = Path(src) / rel
        if not s.exists():
            continue
        d = Path(dst) / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        man[rel] = sha256_file(d)
    return man


def stage_seed_shard_b1b(ctx):
    a, paths = ctx.args, ctx.paths
    if not a.seed_from:
        raise SystemExit("seed_shard_b1b needs --seed-from (the screen's results/)")
    src = Path(a.seed_from)
    if not (src / "screen_summary_b1b.json").exists():
        raise SystemExit(f"{src}/screen_summary_b1b.json missing: the screen has not finished")
    if not (src / "coverage_manifest_b1b.json").exists():               # D67
        raise SystemExit(f"{src}/coverage_manifest_b1b.json missing: refusing to seed a shard without the manifest")
    ff = getattr(a, "freeze_file", None)
    frozen = None
    if ff:
        frozen = (read_json(ff) or {}).get("artefact_sha256") or {}
        if not frozen:
            raise SystemExit(f"{ff} holds no artefact_sha256")
        diff = sorted(f for f, h in frozen.items() if not (src / f).exists() or sha256_file(src / f) != h)
        unpinned = sorted(r for r in SHARD_INGREDIENTS_B1B if (src / r).exists() and r not in frozen)
        if diff or unpinned:
            raise SystemExit(f"seed_shard_b1b: screen artefacts differ from the freeze: {diff}; not pinned: {unpinned}")
    man = _copy(src, paths.results, SHARD_INGREDIENTS_B1B)
    if frozen is not None:
        bad = sorted(r for r, h in man.items() if frozen.get(r) != h)
        if bad:
            raise SystemExit(f"seed_shard_b1b: copied ingredients differ from the freeze: {bad}")
    prev = read_json(paths.results / "seed_manifest.json")
    if prev and prev.get("files") != man:
        raise SystemExit("seed_shard_b1b: the screen's ingredients changed since this shard was seeded")
    write_json(paths.results / "seed_manifest.json", {"seed_from": str(src), "files": man, "shard": a.shard,
                                                      "freeze_checked": bool(ff)})
    log("seed_shard_b1b", f"shard {a.shard}: {len(man)} ingredient files")
    return man
