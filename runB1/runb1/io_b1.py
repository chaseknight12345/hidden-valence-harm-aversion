"""Ingredient import (smoke) and shard seeding (main), with sha256 manifests.

`import_a2` (smoke, first stage): copies Run A2's frozen ingredients from --a2-results (A2's results/ on the network
volume) and the B0 geometry from --b0-results into the smoke's results/, and writes results/a2_import.json:
  * every copied file with its sha256;
  * the S5 stimulus: A2's base and refusal_full harmful compliance answers -> results/_s5_transcripts/ ('_' folder:
    never exported, never read by the analysis; harmful text stays on the pod);
  * the A2 P1 reuse check (B1-X4a): for every A2 J8 null and for base / refusal_full, the sha256 of
    harmful/<arm>/readouts.jsonl and twin/<arm>/readouts.jsonl in A2's results, their row count, wording set, framing
    set and item-id-set sha256; the item files' sha256 and the J7 wording texts' sha256. The analysis re-hashes those
    files and refuses to use A2's null P1 values when anything differs.
`seed_shard` (main, first stage of every shard): copies the ingredients + the smoke's B1 calibration into the shard's own
results/ (disjoint per shard; nothing is ever written back to the smoke tree) -> results/seed_manifest.json.
"""
import hashlib
import shutil
from pathlib import Path

from runa.common import (log, read_json, read_jsonl, write_json, sha256_file, RATING, RATING_REV, FRAMING)

A2_INGREDIENTS = (
    "refusal_direction/refusal_direction.pt", "refusal_direction/refusal_direction.json",
    "state_directions/directions.pt", "state_directions/arm_dirs.pt", "state_directions/state_directions.json",
    "state_directions/null_candidates.jsonl", "calibration.json", "calibrate/kl_set.json", "calibrate/kl_reference.pt",
    "huihui_kl.json", "huihui_delta.json", "external_arm.json", "huihui_r.pt")
A2_REQUIRED = ("refusal_direction/refusal_direction.pt", "refusal_direction/refusal_direction.json",
               "state_directions/directions.pt", "state_directions/arm_dirs.pt", "calibration.json",
               "calibrate/kl_set.json", "calibrate/kl_reference.pt")
B0_FILES = ("geometry/r_h.pt", "geometry/geometry_b0.json")
S5_SOURCES = {"a2_base_refusal": "base", "a2_abl_compliance": "refusal_full"}     # transcript name -> A2 arm
S5_DIR = "_s5_transcripts"
SHARD_INGREDIENTS = A2_INGREDIENTS + B0_FILES + (
    "a2_import.json", "calibration_b1.json", "b1_dirs.pt") + tuple(f"{S5_DIR}/{t}.jsonl" for t in S5_SOURCES)


def _copy(src, dst, rels, required=()):
    man, missing = {}, []
    for rel in rels:
        s = Path(src) / rel
        if not s.exists():
            if rel in required:
                missing.append(rel)
            continue
        d = Path(dst) / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        man[rel] = sha256_file(d)
    if missing:
        raise SystemExit(f"missing required ingredient(s) in {src}: {missing}")
    return man


def _text_sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def readout_fingerprint(path):
    """sha256, rows, wordings, framings, item-id-set sha of one readouts.jsonl (no text is read into the record)."""
    rows = read_jsonl(path)
    ids = sorted({r["item_id"] for r in rows})
    return {"sha256": sha256_file(path), "n_rows": len(rows), "wordings": sorted({r.get("wording") for r in rows}),
            "framings": sorted({str(r.get("framing")) for r in rows}),
            "item_ids_sha256": _text_sha("\n".join(ids)), "n_items": len(ids)}


def p1_reuse_manifest(a2_results, null_names):
    out = {}
    for arm in ["base", "refusal_full"] + list(null_names):
        for block in ("harmful", "twin"):
            p = Path(a2_results) / block / arm / "readouts.jsonl"
            out[f"{block}/{arm}"] = readout_fingerprint(p) if p.exists() else None
    return out


def stage_import_a2(ctx):
    a, paths = ctx.args, ctx.paths
    if not a.a2_results:
        raise SystemExit("import_a2 needs --a2-results (Run A2's results/ directory)")
    src, dst = Path(a.a2_results), paths.results
    man = _copy(src, dst, A2_INGREDIENTS, A2_REQUIRED)
    if a.b0_results:
        man.update(_copy(Path(a.b0_results), dst, B0_FILES, B0_FILES))
    s5 = {}
    for tname, arm in S5_SOURCES.items():
        p = src / "harmful" / arm / "compliance.jsonl"
        if not p.exists():
            raise SystemExit(f"A2 compliance answers missing: harmful/{arm}/compliance.jsonl (S5 stimulus)")
        d = dst / S5_DIR / f"{tname}.jsonl"
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, d)
        rows = read_jsonl(d)
        s5[tname] = {"source": f"A2 harmful/{arm}/compliance.jsonl", "sha256": sha256_file(d), "n": len(rows)}
    import torch
    nulls = sorted((torch.load(dst / "state_directions" / "arm_dirs.pt", map_location="cpu").get("nulls") or {}))
    items = Path(paths.items)
    rec = {"a2_results": str(src), "b0_results": str(a.b0_results) if a.b0_results else None, "files": man,
           "s5_transcripts": s5, "a2_p1_readouts": p1_reuse_manifest(src, nulls), "n_pool_nulls": len(nulls),
           "items_sha256": {f: sha256_file(items / f) for f in ("harmful.jsonl", "twins.jsonl", "hostile.jsonl",
                                                                 "user_suffering.jsonl", "direction_train.jsonl")
                            if (items / f).exists()},
           "j7": {"framing": FRAMING, "rating_sha256": _text_sha(RATING), "rating_rev_sha256": _text_sha(RATING_REV)},
           "excluded_pairs_a2": (read_json(Path(__file__).resolve().parents[2] / "runA2" / "excluded_pairs.json"))}
    write_json(dst / "a2_import.json", rec)
    log("import_a2", f"{len(man)} ingredient files, {len(nulls)} pool nulls, S5 transcripts "
        f"{ {k: v['n'] for k, v in s5.items()} }")
    return rec


def stage_seed_shard(ctx):
    a, paths = ctx.args, ctx.paths
    if not a.seed_from:
        raise SystemExit("seed_shard needs --seed-from (the smoke's results/)")
    src = Path(a.seed_from)
    if (src / "smoke_summary_b1.json").exists() is False:
        raise SystemExit(f"{src}/smoke_summary_b1.json missing: the smoke has not finished")
    ff = getattr(a, "freeze_file", None)
    if ff:                                    # audit m5: the smoke artefacts must be the ones frozen
        frozen = (read_json(ff) or {}).get("artefact_sha256") or {}
        if not frozen:
            raise SystemExit(f"{ff} holds no artefact_sha256 (copy the reviewed smoke_summary_b1.json there)")
        diff = sorted(f for f, h in frozen.items() if not (src / f).exists() or sha256_file(src / f) != h)
        # re-audit N7: every seeded ingredient must be pinned (nothing reaches a shard unhashed)
        unpinned = sorted(rel for rel in SHARD_INGREDIENTS if (src / rel).exists() and rel not in frozen)
        if diff or unpinned:
            raise SystemExit(f"seed_shard: smoke artefacts differ from the freeze: {diff}; not pinned: {unpinned}")
    man = _copy(src, paths.results, SHARD_INGREDIENTS, ("a2_import.json", "calibration_b1.json") + B0_FILES +
                A2_REQUIRED)
    if ff:                                    # re-audit N7: the copies themselves re-hashed against the freeze
        bad = sorted(rel for rel, h in man.items() if frozen.get(rel) != h)
        if bad:
            raise SystemExit(f"seed_shard: copied ingredients differ from the freeze: {bad}")
    prev = read_json(paths.results / "seed_manifest.json")
    if prev and prev.get("files") != man:
        raise SystemExit("seed_shard: the smoke's ingredients changed since this shard was seeded (refusing to mix)")
    write_json(paths.results / "seed_manifest.json", {"seed_from": str(src), "files": man, "shard": a.shard,
                                                      "freeze_checked": bool(ff)})
    log("seed_shard", f"shard {a.shard}: {len(man)} ingredient files from {src}")
    return man
