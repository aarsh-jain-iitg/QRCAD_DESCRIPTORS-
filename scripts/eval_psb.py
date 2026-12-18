"""
================================================================================
FILE: eval_psb.py
================================================================================
PURPOSE:
    Category precision of the CADFinder engine on the Princeton Shape Benchmark
    (PSB, base classification, test split: 907 models, 92 leaf classes).
    Converts the test models from OFF to STL into class folders, builds the
    engine's Maximum index once, then scores every level (Fast, Balanced,
    High, Maximum) from that one index by leave-one-out retrieval: each model
    queries all the others and a hit counts when its class matches.

    All levels are scored on the same models (those that got every descriptor)
    with the same z-score statistics, so level differences are the descriptor
    set and weights only. Labels are used for scoring, never for tuning.

INPUTS:
    - CLI: prepare | evaluate, --psb-dir (PSB "benchmark" folder).
    - PSB_DIR/classification/v1/base/test.cla, PSB_DIR/db/<id//100>/m<id>/m<id>.off

OUTPUTS:
    - cache/eval_psb/data/PSB_test/<class>/m<id>.stl   converted models
    - cache/eval_psb/cache/                            engine cache + _index_maximum
    - outputs/eval_psb/results.json, outputs/eval_psb/report.md

DEPENDENCIES:
    stdlib      : argparse, json, logging, math, sys, dataclasses, pathlib
    third-party : numpy, trimesh
    internal    : 00_exe_app/01_code/src (config, levels, orchestrator), the app
                  engine, imported via sys.path and never edited.

PHYSICS / DOMAIN CONTEXT:
    - Similarity S_ij = <f_i, f_j>, f = concat(sqrt(w_b) xhat_b) / ||.||, the
      cosine the app's flat index returns (compression "none").
    - Metrics per query i with R_i = |class(i)| - 1 relevant items:
      P@k, AP, First Tier (recall@R_i), Second Tier (recall@2R_i), normalised
      DCG (rel_1 + sum_{r>=2} rel_r / log2 r) as in Shilane et al. 2004 (PSB).

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-16
================================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import trimesh

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent                 # NEW_QCAD/
ENGINE_DIR = ROOT_DIR / "00_exe_app" / "01_code"                   # CADFinder engine
PSB_DIR = ROOT_DIR.parent / "04_datasets" / "PSB" / "benchmark"   # default --psb-dir
EVAL_DIR = ROOT_DIR / "cache" / "eval_psb"
DATA_ROOT = EVAL_DIR / "data"
CACHE_DIR = EVAL_DIR / "cache"
OUT_DIR = ROOT_DIR / "outputs" / "eval_psb"

sys.path.insert(0, str(ENGINE_DIR))
from src.config import DEFAULT_CONFIG, load_config                # noqa: E402
from src.levels import LEVELS, descriptors_for, weights_for       # noqa: E402
from src.orchestrator import RRF_K, build, load_state, rank_matrix  # noqa: E402

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
DATASET = "PSB_test"
CLA_REL = Path("classification") / "v1" / "base" / "test.cla"
N_BOOT = 2000                     # [-] bootstrap resamples over queries
BOOT_SEED = 0
METRICS = ("NN", "P@5", "P@10", "mAP", "FT", "ST", "DCG")

logger = logging.getLogger("eval_psb")


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def bootstrap_ci(per_query: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95 % percentile CI of the mean of per-query values, resampling queries."""
    idx = rng.integers(0, len(per_query), (N_BOOT, len(per_query)))
    lo, hi = np.percentile(per_query[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def cfg_maximum():
    """The app's own recipe (server.py db_cfg) for this dataset at Maximum."""
    return replace(load_config(DEFAULT_CONFIG, ENGINE_DIR), dataset_root=DATA_ROOT, datasets=(DATASET,),
                   cache_dir=CACHE_DIR, enabled=descriptors_for("maximum"),
                   weights=weights_for("maximum"), index_dir="_index_maximum")


def parse_cla(path: Path) -> list[tuple[str, int]]:
    """
    (class, model id) pairs of a PSB .cla file; parent classes with 0 models are skipped.

    Format: "PSB 1", "<n_classes> <n_models>", then per class a header line
    "<name> <parent> <count>" followed by <count> model-id lines.
    """
    lines = [ln.split() for ln in path.read_text().splitlines() if ln.strip()]
    pairs, cls, left = [], None, 0
    for tok in lines[2:]:
        if left == 0:
            cls, left = tok[0], int(tok[2])
        else:
            pairs.append((cls, int(tok[0])))
            left -= 1
    return pairs


def psb_metrics(S: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    """
    Per-query leave-one-out metrics from a similarity matrix.

    Parameters
    ----------
    S : np.ndarray, shape (N, N)
        Similarities, higher = closer; the diagonal is ignored.
    labels : np.ndarray, shape (N,)
        Class labels.

    Returns
    -------
    dict[str, np.ndarray]
        Each value has shape (Q,), Q = queries whose class has another member.
    """
    S = np.array(S, dtype=np.float64)
    np.fill_diagonal(S, -np.inf)
    N = len(S)
    order = np.argsort(-S, axis=1, kind="stable")[:, : N - 1]
    rel = (labels[order] == labels[:, None]).astype(np.float64)
    R = rel.sum(axis=1).astype(int)                        # = class size - 1
    keep = R > 0
    rel, R = rel[keep], R[keep]
    q = np.arange(len(R))
    hits = np.cumsum(rel, axis=1)
    ranks = np.arange(1, N)
    disc = np.where(ranks == 1, 1.0, 1.0 / np.log2(np.maximum(ranks, 2)))  # DCG: rel_1 + rel_r / log2 r
    return {
        "NN": rel[:, 0],
        "P@5": rel[:, :5].mean(axis=1),
        "P@10": rel[:, :10].mean(axis=1),
        "mAP": (hits / ranks * rel).sum(axis=1) / R,
        "FT": hits[q, R - 1] / R,
        "ST": hits[q, np.minimum(2 * R, N - 1) - 1] / R,
        "DCG": (rel * disc).sum(axis=1) / np.cumsum(disc)[R - 1],
    }


def summarise(per_query: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, object]:
    """Means plus 95 % bootstrap CIs for NN, mAP and FT."""
    out: dict[str, object] = {m: float(per_query[m].mean()) for m in METRICS}
    for m in ("NN", "mAP", "FT"):
        out[f"{m}_CI95"] = bootstrap_ci(per_query[m], rng)
    return out


# ── CORE CLASSES / MAIN FUNCTIONS ─────────────────────────────────────────────
def cmd_prepare(args: argparse.Namespace) -> None:
    """Convert the PSB test split to STL class folders and build the Maximum index."""
    pairs = parse_cla(args.psb_dir / CLA_REL)
    logger.info("PSB test split: %d models, %d classes", len(pairs), len({c for c, _ in pairs}))
    bad = 0
    for cls, mid in pairs:
        dst = DATA_ROOT / DATASET / cls / f"m{mid}.stl"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = args.psb_dir / "db" / str(mid // 100) / f"m{mid}" / f"m{mid}.off"
        try:
            trimesh.load(src, process=False, force="mesh").export(dst)
        except Exception as exc:                       # report, do not abort the run
            bad += 1
            logger.warning("could not convert %s: %s", src, exc)
    logger.info("converted; %d conversion failures", bad)

    r = build(cfg_maximum())
    logger.info("Maximum build: %d/%d indexed, %d vectors computed, %.0f s, %d failures",
                r.n_indexed, r.n_files, r.n_vectors_computed, r.seconds, len(r.failures))
    for name, msg in r.failures[:20]:
        logger.warning("  %s: %s", name, msg)


def cmd_evaluate(_args: argparse.Namespace) -> None:
    """Score every level, fusion and single descriptor from the one Maximum index."""
    state, _, _ = load_state(cfg_maximum())
    labels = np.asarray(state.labels)
    blocks = {n: state.block(n, state.raw[n]) for n in state.names}
    sims = {n: blocks[n] @ blocks[n].T for n in state.names}
    ranks = {}
    for n in state.names:
        Sn = sims[n].copy()
        np.fill_diagonal(Sn, -np.inf)
        ranks[n] = rank_matrix(Sn)
    rng = np.random.default_rng(BOOT_SEED)
    sizes = np.unique(labels, return_counts=True)[1]

    res: dict[str, object] = {
        "n_models": len(labels), "n_classes": int(len(sizes)),
        "n_expected": len(parse_cla(PSB_DIR / CLA_REL)),
        "P@10_ceiling": float(np.mean([min(10, c - 1) / 10 for c in sizes for _ in range(c)])),
        "levels": {}, "rank_fusion": {}, "descriptors": {},
        "ms_per_mesh": state.timing_ms}
    for level in LEVELS:
        w = weights_for(level)
        # S = sum_b w_b <xhat_b(i), xhat_b(j)> / sum_b w_b  (== cosine of the fused vectors)
        S = sum(w[n] * sims[n] for n in w) / sum(w.values())
        res["levels"][level] = summarise(psb_metrics(S, labels), rng)
        rrf = sum(w[n] / (RRF_K + ranks[n]) for n in w)    # reciprocal rank fusion
        res["rank_fusion"][level] = summarise(psb_metrics(rrf, labels), rng)
    for n in state.names:
        res["descriptors"][n] = summarise(psb_metrics(sims[n], labels), rng)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT_DIR / "report.md").write_text(render_report(res), encoding="utf-8")
    print(render_report(res))


def render_report(res: dict) -> str:
    """Markdown tables of results.json."""
    def row(name: str, m: dict) -> str:
        return (f"| {name} | " + " | ".join(f"{m[k]:.3f}" for k in METRICS)
                + f" | [{m['NN_CI95'][0]:.3f}, {m['NN_CI95'][1]:.3f}] |")

    head = "| | " + " | ".join(METRICS) + " | NN 95% CI |\n|---|" + "---|" * (len(METRICS) + 1)
    out = [f"# CADFinder on PSB (base, test split)\n",
           f"{res['n_models']} of {res['n_expected']} models indexed, {res['n_classes']} classes. "
           f"P@10 ceiling (small classes): {res['P@10_ceiling']:.3f}.\n",
           "## Levels, weighted z-score fusion (what the app ranks by)\n", head]
    out += [row(lv, m) for lv, m in res["levels"].items()]
    out += ["\n## Levels, reciprocal rank fusion\n", head]
    out += [row(lv, m) for lv, m in res["rank_fusion"].items()]
    out += ["\n## Single descriptors (Maximum index)\n", head]
    out += [row(n, m) for n, m in sorted(res["descriptors"].items(), key=lambda kv: -kv[1]["NN"])]
    return "\n".join(out) + "\n"


def _self_check() -> None:
    """Two classes of two, perfectly separated: every metric must be 1."""
    S = np.array([[1, .9, .1, .1], [.9, 1, .1, .1], [.1, .1, 1, .8], [.1, .1, .8, 1]])
    m = psb_metrics(S, np.array(["a", "a", "b", "b"]))
    assert all(np.allclose(m[k], 1.0) for k in ("NN", "mAP", "FT", "ST", "DCG")), m
    m = psb_metrics(-S, np.array(["a", "a", "b", "b"]))        # worst ranking
    assert np.allclose(m["NN"], 0.0) and np.allclose(m["FT"], 0.0), m
    print("self-check ok")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="CADFinder precision on the Princeton Shape Benchmark")
    ap.add_argument("cmd", choices=("prepare", "evaluate", "self-check"))
    ap.add_argument("--psb-dir", type=Path, default=PSB_DIR)
    args = ap.parse_args()
    {"prepare": cmd_prepare, "evaluate": cmd_evaluate, "self-check": lambda _a: _self_check()}[args.cmd](args)


if __name__ == "__main__":
    main()

# ==============================================================================
# END OF FILE: eval_psb.py
# ==============================================================================
# SUMMARY:
#   Leave-one-out category precision (NN, P@k, mAP, FT, ST, DCG) of the
#   CADFinder engine on the PSB test split, per level, fusion and descriptor.
#
# USAGE EXAMPLE:
#   $ python scripts/eval_psb.py self-check
#   $ python scripts/eval_psb.py prepare      (~45 min, Maximum extraction)
#   $ python scripts/eval_psb.py evaluate
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Scores only the base (92 leaf) classes, not the coarse hierarchies.
#   - [ ] Z-score stats fitted on the test split itself (transductive, as the
#         app does on its own database).
#
# CHANGELOG:
#   2026-12-16  Initial implementation
# ==============================================================================
