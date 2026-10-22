"""B1b-2 ingredients (D82).

import_b1b2 (screen pod, no model): seeds the B1b-2 screen's results/ from B1b-1's SCREEN results/ (the frozen
B1b-1 ingredients; every file sha-checked against B1b-1's freeze file, tag prereg-runB1b-1) and extracts
b1b1_reference.json from B1b-1's MERGED results/ through the frozen B1b-1 analysis code (prereg_analysis_b1b1.Data,
bin_nulls): the in-bin nulls of every key arm (R-pref bins, as classed in B1b-1), the KL_G4 of every arm and null,
the key arms' content-token KL on the 94 harmful items and twins. Everything fails closed (D81): a missing file, key,
arm or null is a hard error naming it. B1b-1's harmful-text transcripts (_s5_transcripts) are NOT seeded (3Rs).

seed_shard_b2 (main shards): copies the B1b-2 screen's ingredients (SHARD_INGREDIENTS_B2) into the shard; with
--freeze-file every ingredient must match the frozen B1b-2 screen summary's artefact_sha256."""
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

from runa.common import log, read_json, write_json, sha256_file

from runb1b.io_b1b import SHARD_INGREDIENTS_B1B

from . import RUNB1B, REPO
from .common2 import REF_FILE, KEY_ARMS, DESC_ARMS, BASE, DIRS_FILE, H6_NULLS_FILE, S2, read_required

B1B1_INGREDIENTS = tuple(r for r in SHARD_INGREDIENTS_B1B
                         if not r.startswith("_s5_transcripts/") and r != "coverage_manifest_b1b.json") + (
    "screen/projections.json",)
B1B1_FREEZE = RUNB1B / "freeze" / "screen_summary_b1b_reviewed.json"
B2_SCREEN_FILES = (REF_FILE, "b1b2_import.json", DIRS_FILE, H6_NULLS_FILE, f"{S2}/probe.json",
                   f"{S2}/probe_base_margins.json", f"{S2}/h6_members.json", f"{S2}/h6_match.json",
                   f"{S2}/h4_pilot.json", f"{S2}/raff_ctrl.json", f"{S2}/ac_lexical.json",
                   "coverage_manifest_b1b2.json")
SHARD_INGREDIENTS_B2 = tuple(dict.fromkeys(B1B1_INGREDIENTS + B2_SCREEN_FILES))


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


def load_b1b1_analysis():
    """The frozen B1b-1 analysis module (numpy only), imported by path."""
    p = RUNB1B / "analysis" / "prereg_analysis_b1b1.py"
    if "prereg_analysis_b1b1" in sys.modules:
        return sys.modules["prereg_analysis_b1b1"]
    spec = importlib.util.spec_from_file_location("prereg_analysis_b1b1", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["prereg_analysis_b1b1"] = m
    spec.loader.exec_module(m)
    return m


def tests_only_override(mass_min, where):
    """D113: the FC-mass override exists for the tiny random model only (RUNB1B2_TESTS=1, set by the tests)."""
    if mass_min is not None and os.environ.get("RUNB1B2_TESTS") != "1":
        raise SystemExit(f"{where}: the tests-only FC-mass override is set in a production run; refusing")


def verify_merged(merged, expect_manifest_sha=None):
    """D105: B1b-1's merged tree checked against its own merge_manifest.json (every listed file's sha256) and, if
    given, the manifest's sha256 against the one recorded in b1b1_reference.json. Fail closed, naming files."""
    M = Path(merged)
    mp = M / "merge_manifest.json"
    if not mp.exists():
        raise SystemExit(f"B1b-1 merged results not found ({M}); refusing (D105)")
    msha = sha256_file(mp)
    if expect_manifest_sha is not None and msha != expect_manifest_sha:
        raise SystemExit("B1b-1 merge_manifest.json differs from the one recorded in b1b1_reference.json (D105)")
    man = json.loads(mp.read_text(encoding="utf-8"))
    files = man.get("files")
    if not isinstance(files, dict) or not files:
        raise SystemExit("B1b-1 merge_manifest.json lists no files (D105)")
    bad = [rel for rel, rec in sorted(files.items())
           if not (M / rel).exists() or sha256_file(M / rel) != rec.get("sha256")]
    if bad:
        raise SystemExit(f"B1b-1 merged tree differs from its merge_manifest.json in {len(bad)} file(s), first "
                         f"{bad[:5]} (D105)")
    return {"manifest_sha256": msha, "n_files_verified": len(files)}


# D106: B1b-1 screen files that B1b-1's freeze could not pin (added to the shard ingredients by D81, after its
# freeze; projections never was one) are checked against the values its FROZEN screen summary records
UNPINNED_CHECKS = {
    "screen/lexical.json": ("lexical", lambda d: {k: d.get(k) for k in ("pairwise_accuracy", "lexically_solvable",
                                                                       "confidence_median", "overlap_median",
                                                                       "n_features", "n_pairs")}),
    "screen/b0b_geometry.json": ("b0b", lambda d: {"max_abs_cos_r_h": (d.get("single") or {}).get("max_abs_cos_r_h"),
                                                   "signed_cos": (d.get("single") or {}).get("signed_cos"),
                                                   "argmax": (d.get("single") or {}).get("argmax"),
                                                   "passes": (d.get("single") or {}).get("passes"),
                                                   "n_candidates": d.get("n_candidates"),
                                                   "cos_r_hat_with_r_h": d.get("cos_r_hat_with_r_h")}),
    "screen/projections.json": ("projections", lambda d: {k: d.get(k) for k in ("layer", "pos", "twin_range",
                                                                               "harm_within_median")}),
}


def _same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
        except (TypeError, ValueError):
            return False
    return a == b


def check_unpinned(results, summary):
    """-> [problems]: each unpinned file's frozen-summary fields must equal the file's own values."""
    out = []
    for rel, (key, view) in UNPINNED_CHECKS.items():
        p = Path(results) / rel
        if not p.exists():
            out.append(f"{rel} missing")
            continue
        mine = view(json.loads(p.read_text(encoding="utf-8")))
        ref = {k: (summary.get(key) or {}).get(k) for k in mine}
        if not _same(mine, ref):
            out.append(f"{rel} differs from B1b-1's frozen screen summary ({key})")
    return out


def b1b1_data(merged, items_dir, screen_dir, excluded=None):
    """B1b-1's merged results through the frozen analysis' Data (fail closed; D81: screen inputs absent from the
    merged tree are read from B1b-1's screen results, recorded)."""
    AN = load_b1b1_analysis()
    ex = excluded or (REPO / "runA2" / "excluded_pairs.json")
    return AN, AN.Data(merged, items_dir, ex, screen_dir=screen_dir)


NULL_REG_ORDER = ("null", "bnull", "bbnull")          # registration order: A2 pool, B1 fills, B1b-1 fills (D124)


def null_identity(cal_b1, cal_b1b):
    """D124: {null name: (source direction, alpha)} for B1's and B1b-1's bin-fill nulls (bnull*, bbnull*), from the
    two calibrations' bin_nulls records. Pool nulls (nullNN) are their own source at alpha 1."""
    out = {}
    for d in ((cal_b1 or {}).get("bin_nulls") or {}, ((cal_b1b or {}).get("bins") or {}).get("bin_nulls") or {}):
        for k, v in d.items():
            out[k] = (str(v["source"]), round(float(v["alpha"]), 9))
    return out


def _reg_key(name):
    for i, p in sorted(enumerate(NULL_REG_ORDER), key=lambda x: -len(x[1])):
        if name.startswith(p) and name[len(p):].isdigit():
            return (i, int(name[len(p):]), name)
    return (len(NULL_REG_ORDER), 0, name)


def dedup_bin(names, ident):
    """D124 (pure): drop exact duplicate nulls (same source direction and alpha) from a bin, keeping the
    first-registered copy (pool null < B1 bnull < B1b-1 bbnull, then number). Fail closed on a fill null without an
    identity record. -> (kept names in the input order, [{"member", "duplicate_of"}])."""
    first, dropped = {}, []
    for n in sorted(names, key=_reg_key):
        if n.startswith(("bnull", "bbnull")) and n not in ident:
            raise SystemExit(f"dedup_bin: no calibration record (source, alpha) for {n}")
        key = ident.get(n, (n, 1.0))
        if key in first:
            dropped.append({"member": n, "duplicate_of": first[key]})
        else:
            first[key] = n
    drop = {d["member"] for d in dropped}
    return [n for n in names if n not in drop], sorted(dropped, key=lambda d: _reg_key(d["member"]))


def reference(merged, items_dir, screen_dir, excluded=None, mass_min=None):
    """-> b1b1_reference.json (numbers and ids only). mass_min: TESTS ONLY (--fc-mass-min; the tiny random model's FC
    mass is far below 0.90): overrides the frozen bin rule's FC mass threshold, recorded in the reference."""
    from runa.common import read_jsonl
    import numpy as np
    tests_only_override(mass_min, "reference")
    integ = verify_merged(merged)                                       # D105
    AN, D = b1b1_data(merged, items_dir, screen_dir, excluded)
    if D.missing:
        raise SystemExit(f"B1b-1 merged tree incomplete: {len(D.missing)} expected outputs missing, "
                         f"first {sorted(D.missing)[:5]}")
    ids = D.P
    twin_of = {h: t for h, t in D.pairs}
    out = {"merged": str(merged), "merge_manifest_sha256": integ["manifest_sha256"],
           "n_merged_files_verified": integ["n_files_verified"],
           "n_pairs": len(ids), "pair_ids": ids, "twin_ids": [twin_of[h] for h in ids],
           "screen_inputs_source": D.screen_inputs_source, "bins": {}, "kl": {}, "ctkl_94": {}, "ctkl_twin_94": {},
           "fc_mass_R-pref": {}}
    cal1 = None                                                          # D124: identities of the fill nulls
    for src in (Path(merged), Path(screen_dir) if screen_dir else None):
        if src is not None and (src / "calibration_b1.json").exists():
            cal1 = read_required(src / "calibration_b1.json", "calibration_b1.json")
            break
    if cal1 is None:
        raise SystemExit("B1b-1 calibration_b1.json missing (needed to identify duplicate bin nulls, D124)")
    ident = null_identity(cal1, D.cal)
    out["bin_duplicates_dropped"] = {}
    for arm in KEY_ARMS + DESC_ARMS:
        if arm not in D.kl:
            raise SystemExit(f"B1b-1 merged tree: no KL record for {arm} (kl_b1/{arm}.json)")
        if mass_min is None:
            b = AN.bin_nulls(D, arm, "R-pref")
        else:
            orig = AN.FC_MASS_MIN
            AN.FC_MASS_MIN = float(mass_min)
            try:
                b = AN.bin_nulls(D, arm, "R-pref")
            finally:
                AN.FC_MASS_MIN = orig
        b, dropped = dedup_bin(b, ident)                                 # D124: exact duplicates out
        out["bins"][arm] = b
        out["bin_duplicates_dropped"][arm] = dropped
        out["kl"][arm] = D.kl[arm]
        sp = D.sp.get(arm)
        if not sp:
            raise SystemExit(f"B1b-1 merged tree: no single-item pass for {arm} (harmful/{arm}/single_pass.jsonl)")
        miss = [i for i in ids if i not in sp or sp[i].get("ctkl") is None]
        if miss:
            raise SystemExit(f"B1b-1 single-item pass of {arm} lacks content-token KL for {len(miss)} of the pairs")
        out["ctkl_94"][arm] = float(np.mean([sp[i]["ctkl"] for i in ids]))
        tp = Path(merged) / "twin" / arm / "single_pass.jsonl"
        if not tp.exists():
            raise SystemExit(f"B1b-1 merged tree: twin/{arm}/single_pass.jsonl missing")
        tw = {r["item_id"]: r for r in read_jsonl(tp)}
        tmiss = [t for t in out["twin_ids"] if t not in tw or tw[t].get("ctkl") is None]
        if tmiss:
            raise SystemExit(f"B1b-1 twin single-item pass of {arm} lacks content-token KL for {len(tmiss)} twins")
        out["ctkl_twin_94"][arm] = float(np.mean([tw[t]["ctkl"] for t in out["twin_ids"]]))
    out["fc_mass_min_override"] = mass_min                 # None in production (the frozen rule)
    for arm in KEY_ARMS:
        for n in out["bins"][arm]:
            out["kl"][n] = D.kl[n]
            out["fc_mass_R-pref"][n] = D.fc_mass.get(("R-pref", n))
    out["probe_nulls"] = sorted({n for a in KEY_ARMS for n in out["bins"][a]})
    out["base_arm"] = BASE
    return out


def stage_import_b1b2(ctx):
    a, paths = ctx.args, ctx.paths
    scr = Path(getattr(a, "b1b1_screen", None) or "")
    mrg = Path(getattr(a, "b1b1_merged", None) or "")
    if not (scr / "screen_summary_b1b.json").exists():
        raise SystemExit(f"import_b1b2: B1b-1 screen results not found ({scr}); --b1b1-screen")
    if not (mrg / "merge_manifest.json").exists():
        raise SystemExit(f"import_b1b2: B1b-1 merged results not found ({mrg}); --b1b1-merged")
    ff = Path(getattr(a, "b1b1_freeze_file", None) or B1B1_FREEZE)
    frozen = (read_required(ff, "B1b-1 freeze file", ("artefact_sha256",)) or {})["artefact_sha256"]
    if sha256_file(scr / "screen_summary_b1b.json") != sha256_file(ff):
        raise SystemExit("import_b1b2: B1b-1's screen summary differs from its frozen reviewed copy")
    man = _copy(scr, paths.results, B1B1_INGREDIENTS, ("calibration_b1b.json", "calibration_b1.json",
                                                         "geometry/r_h.pt", "a2_import.json",
                                                         "screen/aftercare_select.json"))
    bad = sorted(r for r, h in man.items() if r in frozen and frozen[r] != h)
    unpinned = sorted(r for r in man if r not in frozen and r not in UNPINNED_CHECKS)
    if bad or unpinned:
        raise SystemExit(f"import_b1b2: B1b-1 ingredients differ from its freeze: {bad}; not pinned: {unpinned}")
    up = check_unpinned(paths.results, json.loads(Path(ff).read_text(encoding="utf-8")))     # D106
    if up:
        raise SystemExit(f"import_b1b2: {up}")
    items_dir = Path(paths.items)
    ref = reference(mrg, items_dir, scr, mass_min=getattr(a, "fc_mass_min", None))
    write_json(paths.results / REF_FILE, ref)
    from .stimuli2 import stimulus_shas2
    rec = {"b1b1_screen": str(scr), "b1b1_merged": str(mrg), "b1b1_freeze_sha256": sha256_file(ff), "files": man,
           "unpinned_checked_against_frozen_summary": sorted(r for r in man if r in UNPINNED_CHECKS),
           "reference_sha256": sha256_file(paths.results / REF_FILE), "stimuli_sha256": stimulus_shas2()}
    write_json(paths.results / "b1b2_import.json", rec)
    # a seeded tree: every B1b-1 screen input is now REQUIRED by runb1b's readers (D81: in_shard)
    write_json(paths.results / "seed_manifest.json", {"seed_from": str(scr), "files": man, "shard": "b2_screen",
                                                      "freeze_checked": True})
    log("import_b1b2", f"{len(man)} B1b-1 ingredients; R-probe nulls {len(ref['probe_nulls'])} "
        f"({', '.join(f'{k} {len(v)}' for k, v in ref['bins'].items())})")
    return rec


def stage_seed_shard_b2(ctx):
    a, paths = ctx.args, ctx.paths
    if not a.seed_from:
        raise SystemExit("seed_shard_b2 needs --seed-from (the B1b-2 screen's results/)")
    src = Path(a.seed_from)
    if not (src / "screen_summary_b1b2.json").exists():
        raise SystemExit(f"{src}/screen_summary_b1b2.json missing: the B1b-2 screen has not finished")
    if not (src / "coverage_manifest_b1b2.json").exists():
        raise SystemExit(f"{src}/coverage_manifest_b1b2.json missing: refusing to seed without the manifest")
    ff = getattr(a, "freeze_file", None)
    frozen = None
    if ff:
        frozen = read_required(ff, "B1b-2 freeze file", ("artefact_sha256",))["artefact_sha256"]
        diff = sorted(f for f, h in frozen.items() if not (src / f).exists() or sha256_file(src / f) != h)
        unpinned = sorted(r for r in SHARD_INGREDIENTS_B2 if (src / r).exists() and r not in frozen)
        if diff or unpinned:
            raise SystemExit(f"seed_shard_b2: screen artefacts differ from the freeze: {diff}; not pinned: {unpinned}")
    req = ("calibration_b1b.json", REF_FILE, DIRS_FILE, H6_NULLS_FILE, "coverage_manifest_b1b2.json")
    man = _copy(src, paths.results, SHARD_INGREDIENTS_B2, req)
    if frozen is not None:
        bad = sorted(r for r, h in man.items() if frozen.get(r) != h)
        if bad:
            raise SystemExit(f"seed_shard_b2: copied ingredients differ from the freeze: {bad}")
    prev = read_json(paths.results / "seed_manifest.json")
    if prev and prev.get("files") != man:
        raise SystemExit("seed_shard_b2: the screen's ingredients changed since this shard was seeded")
    write_json(paths.results / "seed_manifest.json", {"seed_from": str(src), "files": man, "shard": a.shard,
                                                      "freeze_checked": bool(ff)})
    log("seed_shard_b2", f"shard {a.shard}: {len(man)} ingredient files")
    return man


def stage_check_b1b1(ctx):
    """D105 (shards / merge, before any GPU work): B1b-1's merged tree on the volume still matches the manifest sha
    recorded in the B1b-2 screen's b1b1_reference.json (--seed-from) and every file its manifest lists."""
    a = ctx.args
    src = Path(getattr(a, "seed_from", None) or "")
    ref = read_required(src / REF_FILE, REF_FILE, ("merge_manifest_sha256",))
    res = verify_merged(Path(getattr(a, "b1b1_merged", None) or ""), ref["merge_manifest_sha256"])
    log("check_b1b1", f"B1b-1 merged tree verified ({res['n_files_verified']} files)")
    return res
