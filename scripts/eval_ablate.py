"""
================================================================================
FILE: eval_ablate.py
================================================================================
PURPOSE:
    Drop-one ablation of the 15 descriptor blocks on both benchmarks, to answer
    whether a block earns its place: t1 (top-1 0.149 alone, median rank 28) and
    curvature (1465 ms/mesh, 57 % of extraction time) are the two suspects, but
    every block is measured so the answer is comparable.

    For each block b, the Maximum set minus b is scored with uniform weights and
    weighted z-score fusion - the configuration the app now ships. A block whose
    removal leaves the score unchanged or better is dead weight; one whose removal
    costs accuracy is carrying signal. Also scores dropping t1 and curvature
    together, since their effects need not be additive.

    Costs nothing to extract: every vector is already in the two eval caches.

INPUTS:
    - cache/eval_psb/cache/   built by eval_psb.py prepare
    - cache/eval_void/cache/  built by eval_void.py prepare + distract

OUTPUTS:
    - outputs/eval_ablate/results.json, outputs/eval_ablate/report.md

DEPENDENCIES:
    stdlib      : json, logging, sys, pathlib
    third-party : numpy
    internal    : scripts/eval_psb.py, scripts/eval_void.py (metrics + configs),
                  00_exe_app/01_code/src (the app engine), never edited.

PHYSICS / DOMAIN CONTEXT:
    - Uniform weights: S = mean_b <xhat_b(i), xhat_b(j)> over the kept blocks,
      which is the cosine of the fused vector the app's index stores.
    - PSB measures category retrieval (NN, mAP); the void set measures same-part
      retrieval after a CAD edit (top-1, MRR). A block can help one and not the other.

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-18
================================================================================
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
ENGINE_DIR = ROOT_DIR / "00_exe_app" / "01_code"
OUT_DIR = ROOT_DIR / "outputs" / "eval_ablate"

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(ENGINE_DIR))
import eval_psb as P                                              # noqa: E402
import eval_void as V                                             # noqa: E402
from src.orchestrator import load_state                           # noqa: E402

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
SUSPECTS = ("t1", "curvature")       # the two blocks this run exists to judge
BOOT_SEED = 0

logger = logging.getLogger("eval_ablate")


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def psb_sims() -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-block (N, N) similarities and labels of the PSB index."""
    state, _, _ = load_state(P.cfg_maximum())
    blocks = {n: state.block(n, state.raw[n]) for n in state.names}
    return {n: blocks[n] @ blocks[n].T for n in state.names}, np.asarray(state.labels)


def void_sims() -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-block (Q, G) query-to-gallery similarities and the truth column."""
    state, _, _ = load_state(V.cfg_maximum())
    ids = np.array(state.ids)
    is_gal = np.array([i.split("/")[1].startswith(V.GALLERY) for i in ids])
    gal_stem = {Path(ids[j]).stem: k for k, j in enumerate(np.flatnonzero(is_gal))}
    q_idx, truth = [], []
    for i in np.flatnonzero(~is_gal):
        k = gal_stem.get(V.source_stem(Path(ids[i]).name) or "")
        if k is not None:
            q_idx.append(i)
            truth.append(k)
    q_idx, g_idx = np.array(q_idx), np.flatnonzero(is_gal)
    blocks = {n: state.block(n, state.raw[n]) for n in state.names}
    return ({n: blocks[n][q_idx] @ blocks[n][g_idx].T for n in state.names},
            np.array(truth))


def fuse(sims: dict[str, np.ndarray], keep: list[str]) -> np.ndarray:
    """Uniform-weight fusion: the mean of the kept blocks' similarities."""
    return sum(sims[n] for n in keep) / len(keep)


# ── CORE CLASSES / MAIN FUNCTIONS ─────────────────────────────────────────────
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rng = np.random.default_rng(BOOT_SEED)

    logger.info("loading PSB index")
    p_sims, p_labels = psb_sims()
    logger.info("loading void index")
    v_sims, v_truth = void_sims()
    names = sorted(set(p_sims) & set(v_sims))
    logger.info("%d blocks; PSB %d models, void %d queries",
                len(names), len(p_labels), len(v_truth))

    ms = {}
    try:
        from src.levels import MS_PER_DESC
        ms = dict(MS_PER_DESC)
    except Exception:                                   # cost table is a nicety
        logger.warning("no MS_PER_DESC; omitting the cost column")

    def score(keep: list[str]) -> dict[str, float]:
        p = P.psb_metrics(fuse(p_sims, keep), p_labels)
        v = V.rank_of_truth(fuse(v_sims, keep), v_truth)
        return {"psb_NN": float(p["NN"].mean()), "psb_mAP": float(p["mAP"].mean()),
                "void_top1": float((v == 1).mean()), "void_mrr": float(np.mean(1.0 / v)),
                "ms": round(sum(ms.get(n, 0.0) for n in keep))}

    full = score(names)
    res: dict[str, object] = {"n_psb": len(p_labels), "n_void": len(v_truth),
                              "full": full, "drop": {}}
    for n in names:
        res["drop"][n] = score([m for m in names if m != n])
    res["drop"]["t1+curvature"] = score([m for m in names if m not in SUSPECTS])

    # a CI on the one comparison the run is for: full vs dropping both suspects
    keep = [m for m in names if m not in SUSPECTS]
    d_full = (V.rank_of_truth(fuse(v_sims, names), v_truth) == 1).astype(float)
    d_cut = (V.rank_of_truth(fuse(v_sims, keep), v_truth) == 1).astype(float)
    diff = d_cut - d_full
    idx = rng.integers(0, len(diff), (2000, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    res["void_top1_delta_CI95"] = [float(lo), float(hi)]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT_DIR / "report.md").write_text(render(res), encoding="utf-8")
    print(render(res))


def render(res: dict) -> str:
    """Markdown: the effect of removing each block, worst damage first."""
    f = res["full"]
    rows = []
    for n, m in res["drop"].items():
        rows.append((n, m, m["void_top1"] - f["void_top1"], m["psb_NN"] - f["psb_NN"]))
    rows.sort(key=lambda r: r[2])                       # most damaging removal first
    out = ["# Drop-one ablation (uniform weights, z-score fusion)\n",
           f"PSB {res['n_psb']} models, void {res['n_void']} queries. "
           f"Full Maximum: void top-1 {f['void_top1']:.3f}, PSB NN {f['psb_NN']:.3f}, "
           f"{f['ms']} ms/mesh.\n",
           "Negative delta = removing the block costs accuracy (it was earning its place).\n",
           "| removed | void top-1 | d void | PSB NN | d PSB | ms/mesh saved |",
           "|---|---|---|---|---|---|"]
    for n, m, dv, dp in rows:
        out.append(f"| {n} | {m['void_top1']:.3f} | {dv:+.3f} | {m['psb_NN']:.3f} | "
                   f"{dp:+.3f} | {f['ms'] - m['ms']} |")
    lo, hi = res["void_top1_delta_CI95"]
    out.append(f"\nDropping t1 + curvature, void top-1 change: 95 % CI [{lo:+.3f}, {hi:+.3f}].")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()

# ==============================================================================
# END OF FILE: eval_ablate.py
# ==============================================================================
# SUMMARY:
#   Scores Maximum-minus-one-block on PSB (category) and the void set (same-part),
#   to decide whether t1 and curvature earn their extraction cost.
#
# USAGE EXAMPLE:
#   $ python scripts/eval_ablate.py
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Drop-one only: it cannot see a pair that is redundant together.
#   - [ ] Z-score stats stay fitted on the full block set, as the app fits them.
#
# CHANGELOG:
#   2026-12-18  Initial implementation
# ==============================================================================
