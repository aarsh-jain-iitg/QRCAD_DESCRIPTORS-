"""
================================================================================
FILE: eval_abc.py
================================================================================
PURPOSE:
    Precision test for the QRCAD app's retrieval engine on the real ABC CAD
    dataset. ABC ships no category labels, so there is no off-the-shelf
    "P@1 / mAP" for it. Two label-free-to-weak ground truths stand in:

    1. auto    : perturb a kept part (rigid pose, mirror, scale, re-mesh,
                 decimate, vertex noise) and query with the perturbed copy;
                 does the true original come back first? No labels needed,
                 runs unattended.
    2. judge   : pool the top-10 hits of 50 random queries at two descriptor
                 levels, render them as thumbnails, and let the user mark
                 which ones are actually the same kind of part. Gives real
                 category P@1 / P@5 / P@10, at the cost of ~20 min of the
                 user's time.

    Runs on the app's own engine (00_exe_app/01_code/src), the same code the
    desktop app ships, so the numbers describe the app. Never touches the
    app's own cache under %LOCALAPPDATA%\\QRCAD: everything here is copied
    into cache/eval_abc/ first.

INPUTS:
    - CLI: one of {prepare, auto, judge-make, judge-score, report}.
    - ABC_SRC_DIR (real STL files) and APP_ABC_CACHE (the app's existing
      descriptor cache for ABC, read-only).

OUTPUTS:
    - cache/eval_abc/{unique,u3k}/...   scratch databases + fitted indexes.
    - outputs/eval_abc/unique.json      dedup report.
    - outputs/eval_abc/auto_results.json, judge/ (judge.html + thumbnails),
      judge_results.json, report.md.

DEPENDENCIES:
    stdlib      : argparse, concurrent.futures, dataclasses, json, logging,
                  os, random, shutil, statistics, sys, tempfile
    third-party : numpy, trimesh, matplotlib
    internal    : 00_exe_app/01_code/src (cache, config, levels, orchestrator,
                  preprocessing, descriptors) -- the app engine, imported by
                  putting its folder on sys.path; never edited.

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-07
================================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import sys
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent              # NEW_QCAD/
ENGINE_DIR = ROOT_DIR / "00_exe_app" / "01_code"                # the app's own engine
ABC_SRC_DIR = Path(r"C:\Users\aarsh\Desktop\PARIKALP\04_datasets\ABC")
APP_ABC_CACHE = Path(r"C:\Users\aarsh\AppData\Local\QRCAD\db\6740dfc224\ABC")  # read-only
EVAL_DIR = ROOT_DIR / "cache" / "eval_abc"                      # scratch databases
OUT_DIR = ROOT_DIR / "outputs" / "eval_abc"                     # reports, judge page
UNIQUE_ROOT = EVAL_DIR / "unique"
U3K_ROOT = EVAL_DIR / "u3k"

sys.path.insert(0, str(ENGINE_DIR))
from src.cache import DatasetCache                               # noqa: E402
from src.config import DEFAULT_CONFIG, load_config                # noqa: E402
from src.descriptors import REGISTRY                              # noqa: E402
from src.levels import LEVELS, descriptors_for, weights_for       # noqa: E402
from src.orchestrator import (_run_jobs, build, load_state,       # noqa: E402
                              loo_metrics, rank_matrix)

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
HIGH_DESCS = ("d2", "triangle", "d4", "shps", "lbe", "mts", "phd")  # need the "u3k" subset
U3K_TARGET_N = 1500                            # size of the Balanced/High/Maximum test database
DEDUPE_WORKERS = min(8, os.cpu_count() or 4)   # plain mesh loads: light, no sample pools
FP_DECIMALS = 3                                # sig-figs kept in the geometry fingerprint
AUTO_N_PER_SET = 300                           # queries per perturbation kind
AUTO_SEED = 0
JUDGE_N = 50
JUDGE_SEED = 1
JUDGE_LEVELS = ("fast", "maximum")

logger = logging.getLogger("eval_abc")


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def _geometry_fingerprint(path: str) -> tuple[float, float, float, float, float]:
    """
    Pose-invariant signature of one mesh: (area, |volume|, sorted principal
    moments of inertia), each rounded to FP_DECIMALS significant figures.

    Two files with the same fingerprint are the same part up to a rigid
    motion, a mirror, or re-tessellation (scale is NOT normalised out, so an
    M5 and an M6 bolt stay distinct). Any file the loader chokes on gets a
    fingerprint built from its own path, so it merges with nothing.

    Parameters
    ----------
    path : str
        STL file.

    Returns
    -------
    tuple of 5 floats
        (area, volume, lambda_1, lambda_2, lambda_3), rounded.
    """
    def sig(x: float) -> float:
        if x == 0.0 or not np.isfinite(x):
            return 0.0
        from math import floor, log10
        d = FP_DECIMALS - 1 - floor(log10(abs(x)))
        return round(x, max(d, 0))

    try:
        mesh = trimesh.load(path, process=False, force="mesh")
        area = float(mesh.area)
        volume = abs(float(mesh.volume))
        lam = np.sort(np.linalg.eigvalsh(mesh.moment_inertia))
        return (sig(area), sig(volume), sig(lam[0]), sig(lam[1]), sig(lam[2]))
    except Exception:
        return (hash(path), 0.0, 0.0, 0.0, 0.0)


def _hardlink_tree(names: list[str], dest: Path) -> None:
    """Hard-link ABC_SRC_DIR/<name> into dest/<name> for every name (no copy, same bytes)."""
    dest.mkdir(parents=True, exist_ok=True)
    for n in names:
        link = dest / n
        if not link.exists():
            os.link(ABC_SRC_DIR / n, link)


def _seed_cache_from_app(dataset_cache_dir: Path) -> None:
    """Copy the app's ABC cache into dataset_cache_dir, dropping MemoryError failures."""
    dataset_cache_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(APP_ABC_CACHE / "manifest.json", dataset_cache_dir / "manifest.json")
    shutil.copy2(APP_ABC_CACHE / "vectors.npz", dataset_cache_dir / "vectors.npz")
    cache = DatasetCache.load(dataset_cache_dir)
    before = len(cache.failures)
    cache.failures = {k: v for k, v in cache.failures.items() if "MemoryError" not in v}
    cache.save()
    logger.info("%s: dropped %d MemoryError failures for retry", dataset_cache_dir, before - len(cache.failures))


def base_engine_cfg():
    """The app's default config, used only as a template for dataclasses.replace()."""
    return load_config(DEFAULT_CONFIG, ENGINE_DIR)


def cfg_for(level: str, data_root: Path, dataset: str, cache_dir: Path):
    """One level's pipeline config, same recipe as the app's own server.py:db_cfg()."""
    return replace(base_engine_cfg(), dataset_root=data_root, datasets=(dataset,), cache_dir=cache_dir,
                  enabled=descriptors_for(level), weights=weights_for(level), index_dir=f"_index_{level}")


def sha_to_name(manifest_files: dict[str, dict]) -> dict[str, str]:
    """{sha256: filename}, lowest filename wins a collision (there should be none for shas)."""
    out: dict[str, str] = {}
    for name, e in sorted(manifest_files.items()):
        out.setdefault(e["sha256"], name)
    return out


# ── CORE CLASSES / MAIN FUNCTIONS ─────────────────────────────────────────────
def cmd_prepare(_args: argparse.Namespace) -> None:
    """Dedupe ABC, build ABC_unique / ABC_u3k, seed their caches, and build() every level."""
    manifest = json.loads((APP_ABC_CACHE / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]  # name -> {sha256, size, mtime_ns}, 22340 entries
    logger.info("app cache: %d files, %d failures", len(files), len(manifest["failures"]))

    by_sha = sha_to_name(files)
    sha_dupes = len(files) - len(by_sha)

    logger.info("geometry fingerprinting %d distinct-content files (%d workers)...",
               len(by_sha), DEDUPE_WORKERS)
    names = list(by_sha.values())
    paths = [str(ABC_SRC_DIR / n) for n in names]
    with ProcessPoolExecutor(max_workers=DEDUPE_WORKERS) as ex:
        fps = list(ex.map(_geometry_fingerprint, paths, chunksize=32))
    groups: dict[tuple, list[str]] = {}
    for n, fp in zip(names, fps):
        groups.setdefault(fp, []).append(n)
    kept = sorted(min(g) for g in groups.values())
    geo_dupes = len(names) - len(kept)

    report = {"total_files": len(files), "distinct_sha256": len(by_sha), "sha_duplicates": sha_dupes,
              "geometry_groups": len(groups), "geometry_duplicates": geo_dupes, "kept_unique": len(kept),
              "largest_groups": sorted(groups.values(), key=len, reverse=True)[:10]}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "unique.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    logger.info("kept %d unique parts out of %d files (%d exact-byte dupes, %d geometry dupes)",
               len(kept), len(files), sha_dupes, geo_dupes)

    # the subset that already has EVERY "higher than Fast" descriptor cached (an earlier,
    # unfinished build reached different files for different descriptors, so this is an
    # intersection, not the ~3350-file union); prefer those, then top up to U3K_TARGET_N
    # with a random sample of the rest so Balanced/High need little or no new extraction.
    z = np.load(APP_ABC_CACHE / "vectors.npz")
    shas_per_desc = [{str(k).split(":")[0] for k in z.get(f"{d}__keys", [])} for d in HIGH_DESCS]
    fully_cached_shas = set.intersection(*shas_per_desc) if shas_per_desc else set()
    fully_cached = [n for n in kept if files[n]["sha256"] in fully_cached_shas]
    fully_cached_set = set(fully_cached)
    rest = [n for n in kept if n not in fully_cached_set]
    rng = random.Random(0)
    rng.shuffle(rest)
    kept_high = sorted((fully_cached + rest)[:U3K_TARGET_N])
    logger.info("%d of %d kept parts already have every higher-level descriptor cached; "
               "u3k database = %d parts", len(fully_cached), len(kept), len(kept_high))

    _hardlink_tree(kept, UNIQUE_ROOT / "data" / "ABC_unique")
    _hardlink_tree(kept_high, U3K_ROOT / "data" / "ABC_u3k")
    _seed_cache_from_app(UNIQUE_ROOT / "cache" / "ABC_unique")
    _seed_cache_from_app(U3K_ROOT / "cache" / "ABC_u3k")

    logger.info("building ABC_unique @ fast...")
    r = build(cfg_for("fast", UNIQUE_ROOT / "data", "ABC_unique", UNIQUE_ROOT / "cache"))
    logger.info("  %d/%d indexed, %d new vectors, %.1fs", r.n_indexed, r.n_files, r.n_vectors_computed, r.seconds)

    # maximum first: it extracts all 15 descriptors in one prepare_mesh pass per file.
    # fast/balanced/high after that are pure cache hits -- they only fit + save their
    # own index (different descriptor subset/weights), no re-extraction.
    for level in ("maximum", "fast", "balanced", "high"):
        logger.info("building ABC_u3k @ %s...", level)
        r = build(cfg_for(level, U3K_ROOT / "data", "ABC_u3k", U3K_ROOT / "cache"))
        logger.info("  %d/%d indexed, %d new vectors, %.1fs, failures=%d",
                   r.n_indexed, r.n_files, r.n_vectors_computed, r.seconds, len(r.failures))
        if r.failures:
            for name, msg in r.failures[:5]:
                logger.warning("  failure: %s: %s", name, msg)


def _perturb(mesh: trimesh.Trimesh, kind: str, rng: np.random.Generator) -> trimesh.Trimesh:
    """
    Apply one same-part perturbation; the result is a different file, same part.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    kind : {"rigid", "retess", "decimate", "noise", "all"}
    rng : np.random.Generator

    Returns
    -------
    trimesh.Trimesh
        A new mesh (the input is not mutated).
    """
    m = mesh.copy()
    d = float(m.bounding_sphere.primitive.radius) * 2.0 or 1.0
    if kind in ("rigid", "all"):
        from scipy.spatial.transform import Rotation
        v = np.asarray(m.vertices) @ Rotation.random(rng=rng).as_matrix().T
        if rng.random() < 0.5:                                   # mirror
            v[:, 0] *= -1.0
            m.faces = m.faces[:, ::-1]
        v = v * rng.uniform(0.1, 10.0) + rng.uniform(-d, d, 3)    # scale + shift
        m.vertices = v
    if kind in ("retess", "all"):
        m = m.subdivide()                                        # uniform 1:4 refinement
    if kind in ("decimate", "all"):
        try:
            m = m.simplify_quadric_decimation(face_count=max(4, len(m.faces) // 2))
        except Exception:                                         # fast_simplification absent etc.
            pass
    if kind in ("noise", "all"):
        m.vertices = np.asarray(m.vertices) + rng.normal(0.0, 0.001 * d, m.vertices.shape)
    return m


def cmd_auto(args: argparse.Namespace) -> None:
    """Perturbed-copy test: does the true original rank #1 against the ABC_u3k database?"""
    cfgs = {lv: cfg_for(lv, U3K_ROOT / "data", "ABC_u3k", U3K_ROOT / "cache") for lv in LEVELS}
    states = {lv: load_state(cfgs[lv]) for lv in LEVELS}           # (state, comp, store) per level
    maximum_cfg = cfgs["maximum"]
    all_names = descriptors_for("maximum")

    rng = np.random.default_rng(AUTO_SEED)
    ids = list(states["maximum"][0].ids)                          # "ABC_u3k/<name>.stl"
    one_per_model = {}
    for i in rng.permutation(len(ids)):
        model = Path(ids[i]).name.split("_")[0].split(".")[0]
        one_per_model.setdefault(model, i)
    pool = list(one_per_model.values())
    rng.shuffle(pool)
    sample = pool[: args.n]
    logger.info("auto test: %d queries x %d perturbation kinds", len(sample), 5)

    with tempfile.TemporaryDirectory(prefix="qrcad_eval_") as tmp:
        tmp = Path(tmp)
        jobs = []
        for kind in ("rigid", "retess", "decimate", "noise", "all"):
            for i in sample:
                mesh = trimesh.load(str(U3K_ROOT / "data" / "ABC_u3k" / Path(ids[i]).name), process=False)
                qpath = tmp / f"{kind}_{i}.stl"
                _perturb(mesh, kind, np.random.default_rng([AUTO_SEED, i, zlib.crc32(kind.encode())])).export(qpath)
                jobs.append({"path": str(qpath), "names": list(all_names), "kind": kind, "i": i})

        device = "cpu"
        extracted: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        for job, res in _run_jobs(jobs, maximum_cfg, device):
            key = (job["kind"], job["i"])
            if res["file_error"] or res["err"]:
                logger.warning("extraction failed for %s: %s", key, res["file_error"] or res["err"])
                continue
            extracted[key] = {n: v for n, (v, _ms) in res["ok"].items()}

    results: dict[str, Any] = {}
    for level in LEVELS:
        state, _comp, _store = states[level]
        blocks_db = {n: state.block(n, state.raw[n]) for n in state.names}
        fused_db = state.fuse(blocks_db)
        per_kind: dict[str, dict[str, float]] = {}
        for kind in ("rigid", "retess", "decimate", "noise", "all"):
            ranks = []
            for i in sample:
                vec = extracted.get((kind, i))
                if vec is None:
                    continue
                qb = {n: state.block(n, vec[n][None, :]) for n in state.names}
                qfused = state.fuse(qb)[0]
                sims = fused_db @ qfused
                order = np.argsort(-sims, kind="stable")
                ranks.append(int(np.where(order == i)[0][0]) + 1)
            if ranks:
                ranks = np.array(ranks)
                per_kind[kind] = {"n": len(ranks), "top1": float((ranks == 1).mean()),
                                  "r5": float((ranks <= 5).mean()), "r10": float((ranks <= 10).mean()),
                                  "mrr": float(np.mean(1.0 / ranks)), "median_rank": float(np.median(ranks))}
        results[level] = per_kind

    # per-descriptor robustness at maximum (which blocks survive which perturbation)
    state = states["maximum"][0]
    per_desc: dict[str, dict[str, float]] = {}
    for n in state.names:
        Xb = state.block(n, state.raw[n])
        per_kind = {}
        for kind in ("rigid", "retess", "decimate", "noise", "all"):
            ranks = []
            for i in sample:
                vec = extracted.get((kind, i))
                if vec is None:
                    continue
                qb = state.block(n, vec[n][None, :])[0]
                sims = Xb @ qb
                order = np.argsort(-sims, kind="stable")
                ranks.append(int(np.where(order == i)[0][0]) + 1)
            if ranks:
                per_kind[kind] = float((np.array(ranks) == 1).mean())
        per_desc[n] = per_kind
    results["_per_descriptor_top1"] = per_desc

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "auto_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    logger.info("auto test done -> %s", OUT_DIR / "auto_results.json")


def _render_thumb(args: tuple[str, Path]) -> None:
    """Render one isometric grey thumbnail (matplotlib Poly3DCollection) to a PNG."""
    path, png = args
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    mesh = trimesh.load(path, process=False, force="mesh")
    if len(mesh.faces) > 5000:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=5000)
        except Exception:
            pass
    v = np.asarray(mesh.vertices) - mesh.vertices.mean(axis=0)
    cov = v.T @ v
    _, axes = np.linalg.eigh(cov)
    v = v @ axes                                                  # PCA-align, pose stays comparable

    fig = plt.figure(figsize=(2.2, 2.2), dpi=96)
    ax = fig.add_subplot(111, projection="3d")
    poly = Poly3DCollection(v[mesh.faces], facecolor="#b7c4cf", edgecolor="#5a6b78", linewidths=0.05)
    ax.add_collection3d(poly)
    lim = np.abs(v).max() or 1.0
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.view_init(elev=22, azim=35)
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    fig.savefig(png, transparent=True)
    plt.close(fig)


def cmd_judge_make(args: argparse.Namespace) -> None:
    """Pool top-10 hits at two levels for 50 queries, render thumbnails, write judge.html."""
    cfgs = {lv: cfg_for(lv, U3K_ROOT / "data", "ABC_u3k", U3K_ROOT / "cache") for lv in JUDGE_LEVELS}
    loaded = {lv: load_state(cfgs[lv]) for lv in JUDGE_LEVELS}

    rng = random.Random(JUDGE_SEED)
    ids = loaded[JUDGE_LEVELS[0]][0].ids
    by_model: dict[str, int] = {}
    order = list(range(len(ids)))
    rng.shuffle(order)
    for i in order:
        model = Path(ids[i]).name.split("_")[0].split(".")[0]
        by_model.setdefault(model, i)
    sample = list(by_model.values())
    rng.shuffle(sample)
    sample = sample[: args.n]

    judge_dir = OUT_DIR / "judge"
    img_dir = judge_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    thumb_jobs: list[tuple[str, Path]] = []
    queries = []
    for qi in sample:
        pools: dict[int, dict[str, Any]] = {}
        for lv in JUDGE_LEVELS:
            state, _comp, _store = loaded[lv]
            blocks = {n: state.block(n, state.raw[n]) for n in state.names}
            fused = state.fuse(blocks)
            sims = fused @ fused[qi]
            sims[qi] = -np.inf
            top = np.argsort(-sims, kind="stable")[:10]
            for i in top:
                pools.setdefault(int(i), {"levels": []})["levels"].append(lv)
        qpath = Path(state.paths[qi])
        qpath = (ENGINE_DIR / qpath) if not qpath.is_absolute() else qpath
        qimg = f"q{qi}.png"
        thumb_jobs.append((str(qpath), img_dir / qimg))
        cands = []
        for i, meta in pools.items():
            cpath = Path(loaded[JUDGE_LEVELS[0]][0].paths[i])
            cpath = (ENGINE_DIR / cpath) if not cpath.is_absolute() else cpath
            cimg = f"c{qi}_{i}.png"
            thumb_jobs.append((str(cpath), img_dir / cimg))
            cands.append({"i": i, "img": f"img/{cimg}", "levels": meta["levels"]})
        rng.shuffle(cands)
        queries.append({"q": qi, "img": f"img/{qimg}", "candidates": cands})

    logger.info("rendering %d thumbnails...", len(thumb_jobs))
    with ProcessPoolExecutor(max_workers=DEDUPE_WORKERS) as ex:
        list(ex.map(_render_thumb, thumb_jobs, chunksize=4))

    (judge_dir / "queries.json").write_text(json.dumps(queries, indent=1), encoding="utf-8")
    (judge_dir / "judge.html").write_text(_judge_html(), encoding="utf-8")
    logger.info("judge page ready: %s", judge_dir / "judge.html")


def _judge_html() -> str:
    """Self-contained judging page: reads queries.json, writes judgments.json on click."""
    return """<!DOCTYPE html><html><head><meta charset="utf-8"><title>QRCAD ABC judging</title>
<style>
body{font-family:system-ui,sans-serif;background:#1b1f23;color:#e6e6e6;margin:0;padding:16px}
h1{font-size:16px} p.rule{color:#aab;max-width:700px}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;border-top:1px solid #333;padding:10px 0}
.tile{width:88px;text-align:center}
.tile img{width:80px;height:80px;background:#fff;border-radius:4px;cursor:pointer;border:3px solid transparent}
.tile.query img{cursor:default;border-color:#888}
.tile.relevant img{border-color:#2ecc71}
#dl{position:fixed;top:10px;right:10px;padding:8px 14px;background:#2ecc71;color:#111;border:none;
   border-radius:6px;font-weight:600;cursor:pointer}
#status{position:fixed;top:48px;right:10px;color:#9f9}
</style></head><body>
<button id="dl">Download judgments.json</button><div id="status"></div>
<h1>QRCAD / ABC: is this the same kind of part?</h1>
<p class="rule">For each query (left, grey border) click every candidate to its right that you would
accept as a useful hit for that query &mdash; same function or shape family. Size and small
features may differ. Candidates from both tested levels are mixed and shuffled; you are not told
which level found which hit.</p>
<div id="rows"></div>
<script>
let judgments = {};
fetch("queries.json").then(r => r.json()).then(qs => {
  const rows = document.getElementById("rows");
  qs.forEach(q => {
    judgments[q.q] = {};
    const row = document.createElement("div"); row.className = "row";
    const qt = document.createElement("div"); qt.className = "tile query";
    qt.innerHTML = `<img src="${q.img}"><div>query</div>`;
    row.appendChild(qt);
    q.candidates.forEach(c => {
      const t = document.createElement("div"); t.className = "tile";
      t.innerHTML = `<img src="${c.img}"><div>${c.i}</div>`;
      t.onclick = () => { t.classList.toggle("relevant"); judgments[q.q][c.i] = t.classList.contains("relevant"); };
      row.appendChild(t);
    });
    rows.appendChild(row);
  });
});
document.getElementById("dl").onclick = () => {
  const blob = new Blob([JSON.stringify(judgments, null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "judgments.json";
  a.click();
  document.getElementById("status").textContent = "saved judgments.json";
};
</script></body></html>"""


def cmd_judge_score(args: argparse.Namespace) -> None:
    """Score judgments.json against queries.json: P@1/P@5/P@10/AP@10 per level, bootstrap CI."""
    queries = json.loads((OUT_DIR / "judge" / "queries.json").read_text(encoding="utf-8"))
    judgments = json.loads(Path(args.judgments).read_text(encoding="utf-8"))

    rng = np.random.default_rng(0)
    per_level: dict[str, list[list[int]]] = {lv: [] for lv in JUDGE_LEVELS}
    coverage = {"judged": 0, "total": 0}
    for q in queries:
        rel = {int(k): bool(v) for k, v in judgments.get(str(q["q"]), {}).items()}
        for lv in JUDGE_LEVELS:
            ranked = [c["i"] for c in q["candidates"] if lv in c["levels"]][:10]
            per_level[lv].append([1 if rel.get(i, False) else 0 for i in ranked])
            coverage["total"] += len(ranked)
            coverage["judged"] += sum(1 for i in ranked if i in rel)

    def precision_ap(rows: list[list[int]]) -> dict[str, float]:
        p1 = np.mean([r[0] if r else 0 for r in rows])
        p5 = np.mean([np.mean(r[:5]) if r else 0 for r in rows])
        p10 = np.mean([np.mean(r[:10]) if r else 0 for r in rows])
        ap = []
        for r in rows:
            hits, s = 0, 0.0
            for k, rel in enumerate(r, start=1):
                if rel:
                    hits += 1
                    s += hits / k
            ap.append(s / hits if hits else 0.0)
        return {"P@1": float(p1), "P@5": float(p5), "P@10": float(p10), "AP@10": float(np.mean(ap))}

    def bootstrap_ci(rows: list[list[int]], key_fn, n=2000) -> tuple[float, float]:
        n_q = len(rows)
        vals = []
        for _ in range(n):
            idx = rng.integers(0, n_q, n_q)
            vals.append(key_fn([rows[i] for i in idx]))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(lo), float(hi)

    results = {}
    for lv, rows in per_level.items():
        metrics = precision_ap(rows)
        metrics["P@1_CI95"] = bootstrap_ci(rows, lambda rs: np.mean([r[0] if r else 0 for r in rs]))
        results[lv] = metrics
    results["_coverage"] = {"judged_of_pooled": coverage["judged"], "pooled_total": coverage["total"]}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "judge_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))


def cmd_report(_args: argparse.Namespace) -> None:
    """Combine auto_results.json + judge_results.json (+ an ablation) into report.md."""
    auto = json.loads((OUT_DIR / "auto_results.json").read_text(encoding="utf-8"))
    judge_path = OUT_DIR / "judge_results.json"
    judge = json.loads(judge_path.read_text(encoding="utf-8")) if judge_path.exists() else None
    unique = json.loads((OUT_DIR / "unique.json").read_text(encoding="utf-8"))

    lines = ["# QRCAD precision on ABC", "",
            f"Unique parts: {unique['kept_unique']} of {unique['total_files']} files "
            f"({unique['sha_duplicates']} exact-byte duplicates, {unique['geometry_duplicates']} "
            f"geometry duplicates removed).", "",
            "## Automatic (perturbed-copy) test: does the true original come back at #1?", "",
            "| Level | Perturbation | n | Top-1 | R@5 | R@10 | MRR | median rank |",
            "|---|---|---|---|---|---|---|---|"]
    for level in LEVELS:
        for kind, m in auto.get(level, {}).items():
            lines.append(f"| {level} | {kind} | {m['n']} | {m['top1']:.3f} | {m['r5']:.3f} | "
                        f"{m['r10']:.3f} | {m['mrr']:.3f} | {m['median_rank']:.0f} |")

    lines += ["", "## Per-descriptor Top-1 (level = maximum)", "",
             "| Descriptor | rigid | retess | decimate | noise | all |", "|---|---|---|---|---|---|"]
    for n, pk in auto.get("_per_descriptor_top1", {}).items():
        row = " | ".join(f"{pk.get(k, float('nan')):.3f}" for k in ("rigid", "retess", "decimate", "noise", "all"))
        lines.append(f"| {n} | {row} |")

    if judge:
        lines += ["", "## Human-judged category precision (50 pooled queries)", "",
                 "| Level | P@1 | P@5 | P@10 | AP@10 | P@1 95% CI |", "|---|---|---|---|---|---|"]
        for lv in JUDGE_LEVELS:
            m = judge[lv]
            lines.append(f"| {lv} | {m['P@1']:.3f} | {m['P@5']:.3f} | {m['P@10']:.3f} | {m['AP@10']:.3f} | "
                        f"[{m['P@1_CI95'][0]:.3f}, {m['P@1_CI95'][1]:.3f}] |")
        cov = judge["_coverage"]
        lines.append(f"\nJudged {cov['judged_of_pooled']} of {cov['pooled_total']} pooled slots.")
    else:
        lines += ["", "## Human-judged category precision", "", "Not run yet: `judge-make`, judge, `judge-score`."]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("report -> %s", OUT_DIR / "report.md")


def _self_check() -> None:
    """Toy 3x3 similarity matrix with a known leave-one-out answer."""
    S = np.array([[1.0, 0.9, 0.1], [0.9, 1.0, 0.2], [0.1, 0.2, 1.0]])
    labels = np.array(["a", "a", "b"])
    m = loo_metrics(S, labels)
    # item 0 and 1 (class a) are each other's nearest neighbour -> 2/3; item 2 (the
    # only "b") has no same-class neighbour to find, so it always misses.
    assert abs(m["P@1"] - 2 / 3) < 1e-9, m
    R = rank_matrix(np.array([[0, 2, 1], [2, 0, 1], [1, 2, 0]], dtype=float))
    assert R[0, 1] == 1 and R[0, 2] == 2 and R[1, 0] == 1  # highest value -> rank 1
    print("self-check ok")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p_auto = sub.add_parser("auto")
    p_auto.add_argument("--n", type=int, default=AUTO_N_PER_SET)
    p_jm = sub.add_parser("judge-make")
    p_jm.add_argument("--n", type=int, default=JUDGE_N)
    p_js = sub.add_parser("judge-score")
    p_js.add_argument("judgments", type=str)
    sub.add_parser("report")
    sub.add_parser("self-check")
    args = ap.parse_args()

    {"prepare": cmd_prepare, "auto": cmd_auto, "judge-make": cmd_judge_make,
     "judge-score": cmd_judge_score, "report": cmd_report,
     "self-check": lambda _a: _self_check()}[args.cmd](args)


if __name__ == "__main__":
    main()

# ==============================================================================
# END OF FILE: eval_abc.py
# ==============================================================================
# SUMMARY:
#   Precision test for the QRCAD app's own engine on ABC: a label-free
#   perturbed-copy test (automatic) and a pooled top-10 human-judged category
#   test, combined into outputs/eval_abc/report.md.
#
# USAGE EXAMPLE:
#   $ python scripts/eval_abc.py self-check
#   $ python scripts/eval_abc.py prepare
#   $ python scripts/eval_abc.py auto --n 300
#   $ python scripts/eval_abc.py judge-make --n 50
#   (open outputs/eval_abc/judge/judge.html, judge, download judgments.json)
#   $ python scripts/eval_abc.py judge-score path\to\judgments.json
#   $ python scripts/eval_abc.py report
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Geometry dedup fingerprint is a few rounded scalars, not a full
#         pose-invariant hash; two different parts could coincide (rare for
#         CAD-scale area/volume/inertia).
#   - [ ] judge-score scores unjudged pooled hits as not relevant; coverage
#         is reported alongside the numbers so this is visible.
#   - [ ] decimate perturbation silently no-ops if fast_simplification is
#         not installed (matches src/blr/augment.py's own fallback).
#
# CHANGELOG:
#   2026-12-07  Initial implementation
# ==============================================================================
