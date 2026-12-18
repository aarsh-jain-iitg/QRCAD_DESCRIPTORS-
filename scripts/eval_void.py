"""
================================================================================
FILE: eval_void.py
================================================================================
PURPOSE:
    CAD-native precision of the CADFinder engine: "someone brings in a part
    that was edited, do we find the part it came from?". The gallery is the
    271 original CAD parts; every query is a variant of one of them with
    hidden internal voids cut into it (04_datasets/STL). A query is correct
    when its own source part is ranked first out of all 271.

    This is the test that decides whether the two PSB findings - rank fusion
    beating weighted z-score, and uniform weights beating the PDF prior -
    also hold on real mechanical CAD, before any shipped default is changed.
    All 16 combinations (4 levels x 2 weightings x 2 fusions) are scored from
    one Maximum-level index, so the comparison costs one extraction.

INPUTS:
    - CLI: prepare | evaluate, --void-dir (the variants folder), --n-queries.
    - 04_datasets/STL/originals/*.stl        gallery
    - 04_datasets/STL/file-15-void-5/*.stl   variants (default; most voids)

OUTPUTS:
    - cache/eval_void/data/VOID/{gallery,query}/*.stl
    - cache/eval_void/cache/ + _index_maximum
    - outputs/eval_void/results.json, outputs/eval_void/report.md

DEPENDENCIES:
    stdlib      : argparse, json, logging, random, re, shutil, sys, dataclasses, pathlib
    third-party : numpy
    internal    : 00_exe_app/01_code/src (config, levels, orchestrator), the app
                  engine, imported via sys.path and never edited.

PHYSICS / DOMAIN CONTEXT:
    - A hidden internal void leaves the outer surface almost untouched, so the
      surface descriptors should still match; T1 (genus / cavity count) and MTS
      (wall thickness) are the blocks that actually see the void.
    - Ground truth from the filename: "<stem>_<k>_void.stl" came from "<stem>.stl".

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-16
================================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent                  # NEW_QCAD/
ENGINE_DIR = ROOT_DIR / "00_exe_app" / "01_code"
STL_DIR = ROOT_DIR.parent / "04_datasets" / "STL"
ORIGINALS_DIR = STL_DIR / "originals"
VARIANTS_DIR = STL_DIR / "file-15-void-5"
EVAL_DIR = ROOT_DIR / "cache" / "eval_void"
DATA_ROOT = EVAL_DIR / "data"
CACHE_DIR = EVAL_DIR / "cache"
OUT_DIR = ROOT_DIR / "outputs" / "eval_void"
ABC_DATA_DIR = ROOT_DIR / "cache" / "eval_abc" / "u3k" / "data" / "ABC_u3k"
ABC_CACHE_DIR = ROOT_DIR / "cache" / "eval_abc" / "u3k" / "cache" / "ABC_u3k"

sys.path.insert(0, str(ENGINE_DIR))
from src.cache import DatasetCache
from src.config import DEFAULT_CONFIG, load_config                 # noqa: E402
from src.levels import LEVELS, descriptors_for, weights_for        # noqa: E402
from src.orchestrator import RRF_K, build, load_state, rank_matrix   # noqa: E402

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
DATASET = "VOID"
GALLERY, QUERY = "gallery", "query"
VARIANT_RE = re.compile(r"^(.*)_\d+_void$", re.IGNORECASE)   # "<stem>_<k>_void" -> "<stem>"
N_QUERIES = 400                    # [-] sampled variants; the gallery is always all 271
SAMPLE_SEED = 0
N_BOOT = 2000                      # [-] bootstrap resamples over queries
BOOT_SEED = 0

logger = logging.getLogger("eval_void")


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95 % percentile CI of the mean, resampling queries."""
    idx = rng.integers(0, len(values), (N_BOOT, len(values)))
    lo, hi = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def cfg_maximum():
    """The app's own recipe (server.py db_cfg) for this dataset at Maximum."""
    return replace(load_config(DEFAULT_CONFIG, ENGINE_DIR), dataset_root=DATA_ROOT, datasets=(DATASET,),
                   cache_dir=CACHE_DIR, enabled=descriptors_for("maximum"),
                   weights=weights_for("maximum"), index_dir="_index_maximum")


def source_stem(variant_name: str) -> str | None:
    """'5414790_1_2_void.stl' -> '5414790_1'; None when the name is not a variant."""
    m = VARIANT_RE.match(Path(variant_name).stem)
    return m.group(1) if m else None


def rank_of_truth(S: np.ndarray, truth_col: np.ndarray) -> np.ndarray:
    """
    1-based rank of each query's own source part among all gallery parts.

    Parameters
    ----------
    S : np.ndarray, shape (Q, G)
        Query-to-gallery similarities, higher = closer.
    truth_col : np.ndarray, shape (Q,)
        Gallery column index of each query's source part.

    Returns
    -------
    np.ndarray, shape (Q,)
    """
    order = np.argsort(-S, axis=1, kind="stable")
    return (order == truth_col[:, None]).argmax(axis=1) + 1


def summarise(ranks: np.ndarray, rng: np.random.Generator) -> dict[str, object]:
    """Top-1 / R@5 / R@10 / MRR / median rank, with a CI on Top-1."""
    return {"n": int(len(ranks)), "top1": float((ranks == 1).mean()),
            "r5": float((ranks <= 5).mean()), "r10": float((ranks <= 10).mean()),
            "mrr": float(np.mean(1.0 / ranks)), "median_rank": float(np.median(ranks)),
            "top1_CI95": bootstrap_ci((ranks == 1).astype(float), rng)}


# ── CORE CLASSES / MAIN FUNCTIONS ─────────────────────────────────────────────
def cmd_prepare(args: argparse.Namespace) -> None:
    """Copy gallery + sampled variants into one dataset and build the Maximum index."""
    originals = {p.stem: p for p in args.originals.iterdir() if p.suffix.lower() == ".stl"}
    logger.info("gallery: %d original parts", len(originals))

    variants = [p for p in args.void_dir.iterdir()
                if p.suffix.lower() == ".stl" and (source_stem(p.name) or "") in originals]
    rng = random.Random(SAMPLE_SEED)
    rng.shuffle(variants)
    variants = variants[: args.n_queries]
    logger.info("queries: %d variants of %d distinct parts",
                len(variants), len({source_stem(p.name) for p in variants}))

    for sub, paths in ((GALLERY, originals.values()), (QUERY, variants)):
        d = DATA_ROOT / DATASET / sub
        d.mkdir(parents=True, exist_ok=True)
        for p in paths:
            dst = d / f"{p.stem}.stl"           # normalise the .STL / .stl suffix
            if not dst.exists():
                shutil.copy2(p, dst)

    r = build(cfg_maximum())
    logger.info("Maximum build: %d/%d indexed, %d vectors, %.0f s, %d failures",
                r.n_indexed, r.n_files, r.n_vectors_computed, r.seconds, len(r.failures))
    for name, msg in r.failures[:20]:
        logger.warning("  %s: %s", name, msg)


def cmd_distract(args: argparse.Namespace) -> None:
    """
    Enlarge the gallery with ABC parts whose Maximum vectors are already cached.

    The cache is content-addressed, so hard-linking the same bytes and merging
    the other cache's vectors makes every distractor a cache hit: the gallery
    grows without a single new extraction.
    """
    src_data = args.abc_data
    src_cache = args.abc_cache
    files = [p for p in src_data.iterdir() if p.suffix.lower() == ".stl"]
    logger.info("distractors available: %d", len(files))

    dst = DATA_ROOT / DATASET / f"{GALLERY}_abc"
    dst.mkdir(parents=True, exist_ok=True)
    for p in files:
        link = dst / p.name
        if not link.exists():
            os.link(p, link)                       # same bytes -> same sha -> cache hit

    own = DatasetCache.load(CACHE_DIR / DATASET)
    other = DatasetCache.load(src_cache)
    before = len(own.vectors)
    own.vectors.update(other.vectors)
    own.timing_ms.update(other.timing_ms)
    own.save()
    logger.info("merged %d cached vectors (%d -> %d)",
                len(other.vectors), before, len(own.vectors))

    r = build(cfg_maximum())
    logger.info("Maximum build: %d/%d indexed, %d newly computed, %.0f s, %d failures",
                r.n_indexed, r.n_files, r.n_vectors_computed, r.seconds, len(r.failures))


def cmd_evaluate(_args: argparse.Namespace) -> None:
    """Score all 16 level x weighting x fusion combinations from the one index."""
    state, _, _ = load_state(cfg_maximum())
    ids = np.array(state.ids)
    is_gal = np.array([i.split("/")[1].startswith(GALLERY) for i in ids])
    gal_stem = {Path(ids[j]).stem: k for k, j in enumerate(np.flatnonzero(is_gal))}

    q_idx, truth = [], []
    for i in np.flatnonzero(~is_gal):
        k = gal_stem.get(source_stem(Path(ids[i]).name) or "")
        if k is not None:                      # its source part must be in the index too
            q_idx.append(i)
            truth.append(k)
    q_idx, truth = np.array(q_idx), np.array(truth)
    g_idx = np.flatnonzero(is_gal)
    logger.info("scoring %d queries against %d gallery parts", len(q_idx), len(g_idx))

    blocks = {n: state.block(n, state.raw[n]) for n in state.names}
    sims = {n: blocks[n][q_idx] @ blocks[n][g_idx].T for n in state.names}   # (Q, G) per block
    ranks = {n: rank_matrix(sims[n]) for n in state.names}
    rng = np.random.default_rng(BOOT_SEED)

    res: dict[str, object] = {"n_queries": int(len(q_idx)), "n_gallery": int(len(g_idx)),
                              "n_indexed": int(len(ids)), "combos": {}, "descriptors": {},
                              "ms_per_mesh": state.timing_ms}
    for level in LEVELS:
        wp = weights_for(level)
        for wname, w in (("pdf", wp), ("uniform", {n: 1.0 for n in wp})):
            S = sum(w[n] * sims[n] for n in w) / sum(w.values())
            res["combos"][f"{level}/{wname}/zscore"] = summarise(rank_of_truth(S, truth), rng)
            rrf = sum(w[n] / (RRF_K + ranks[n]) for n in w)
            res["combos"][f"{level}/{wname}/rrf"] = summarise(rank_of_truth(rrf, truth), rng)
    for n in state.names:
        res["descriptors"][n] = summarise(rank_of_truth(sims[n], truth), rng)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT_DIR / "report.md").write_text(render_report(res), encoding="utf-8")
    print(render_report(res))


def render_report(res: dict) -> str:
    """Markdown tables of results.json, best combination first."""
    def row(name: str, m: dict) -> str:
        return (f"| {name} | {m['top1']:.3f} | {m['r5']:.3f} | {m['r10']:.3f} | {m['mrr']:.3f} | "
                f"{m['median_rank']:.0f} | [{m['top1_CI95'][0]:.3f}, {m['top1_CI95'][1]:.3f}] |")

    head = "| | Top-1 | R@5 | R@10 | MRR | median rank | Top-1 95% CI |\n|---|---|---|---|---|---|---|"
    out = ["# CADFinder on the void set (find the source part after a CAD edit)\n",
           f"{res['n_queries']} void variants queried against {res['n_gallery']} original parts "
           f"({res['n_indexed']} meshes indexed).\n",
           "## All level / weighting / fusion combinations, best first\n", head]
    out += [row(k, m) for k, m in sorted(res["combos"].items(), key=lambda kv: -kv[1]["top1"])]
    out += ["\n## Single descriptors (Maximum index)\n", head]
    out += [row(n, m) for n, m in sorted(res["descriptors"].items(), key=lambda kv: -kv[1]["top1"])]
    return "\n".join(out) + "\n"


def _self_check() -> None:
    """Ground-truth parsing, and a 2x2 similarity matrix with a known answer."""
    assert source_stem("5414790_1_2_void.stl") == "5414790_1"
    assert source_stem("5709416_4_11_void.STL") == "5709416_4"
    assert source_stem("5414790_1.stl") is None, "an original must not parse as a variant"
    S = np.array([[0.9, 0.1], [0.2, 0.8]])        # each query closest to its own source
    assert (rank_of_truth(S, np.array([0, 1])) == 1).all()
    assert (rank_of_truth(S, np.array([1, 0])) == 2).all()
    print("self-check ok")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="CADFinder precision on the hidden-void CAD set")
    ap.add_argument("cmd", choices=("prepare", "distract", "evaluate", "self-check"))
    ap.add_argument("--originals", type=Path, default=ORIGINALS_DIR)
    ap.add_argument("--void-dir", type=Path, default=VARIANTS_DIR)
    ap.add_argument("--n-queries", type=int, default=N_QUERIES)
    ap.add_argument("--abc-data", type=Path, default=ABC_DATA_DIR)
    ap.add_argument("--abc-cache", type=Path, default=ABC_CACHE_DIR)
    args = ap.parse_args()
    {"prepare": cmd_prepare, "distract": cmd_distract, "evaluate": cmd_evaluate, "self-check": lambda _a: _self_check()}[args.cmd](args)


if __name__ == "__main__":
    main()

# ==============================================================================
# END OF FILE: eval_void.py
# ==============================================================================
# SUMMARY:
#   Does an edited CAD part still retrieve the part it came from? Top-1 / R@5 /
#   MRR over 16 level x weighting x fusion combinations, from one extraction.
#
# USAGE EXAMPLE:
#   $ python scripts/eval_void.py self-check
#   $ python scripts/eval_void.py prepare --n-queries 400
#   $ python scripts/eval_void.py evaluate
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] One variants folder per run; file-5/file-10 would show a void-count trend.
#   - [ ] Z-score statistics are fitted over gallery + queries together, as the
#         app fits them over its own database.
#
# CHANGELOG:
#   2026-12-16  Initial implementation
# ==============================================================================
