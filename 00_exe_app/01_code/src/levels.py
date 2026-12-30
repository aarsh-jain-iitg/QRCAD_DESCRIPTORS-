"""
================================================================================
FILE: levels.py
================================================================================
PURPOSE:
    The four cache levels of the CADFinder app. Each level is a superset of the one
    below, so building a higher level only extracts the new descriptors (the
    cache is per (file, descriptor)). Order = discrimination per millisecond:
    separations /18 from DOCS/QRCAD_Descriptor_Keep_Weight_Analysis.pdf over
    ms/mesh from README.md.

INPUTS:
    - level name: "fast" | "balanced" | "high" | "maximum".

OUTPUTS:
    - descriptor name tuples and per-level weights.

DEPENDENCIES:
    stdlib      : -
    third-party : -
    internal    : src.descriptors

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-11-27
================================================================================
"""

from __future__ import annotations

from src.descriptors import REGISTRY

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
# Retired from the levels on 2026-12-18, measured by a drop-one ablation over both
# benchmarks (scripts/eval_ablate.py). The classes stay in REGISTRY and keep their
# config sections and tests, so either can be put back by deleting it from this tuple.
#   curvature  1465 ms/mesh, 56 % of Maximum's cost; removing it moved same-part
#              top-1 by 0.000 and raised PSB NN by 0.019 [+0.003, +0.035].
#   t1         4 integers, cannot separate 1771 parts: top-1 0.149 alone, median
#              rank 28; removing it raised PSB mAP by 0.023 [+0.018, +0.028].
# Together: PSB NN +0.036, mAP +0.029, same-part -0.003 [-0.008, +0.000], i.e. unchanged.
RETIRED = ("t1", "curvature")

FAST = ("dad", "d1", "crs_r", "paf")
BALANCED = FAST + ("phd", "d2", "triangle", "shps")
HIGH = BALANCED + ("lbe", "mts", "d4")
MAXIMUM = tuple(n for n in REGISTRY if n not in RETIRED)

LEVELS: dict[str, tuple[str, ...]] = {"fast": FAST, "balanced": BALANCED,
                                      "high": HIGH, "maximum": MAXIMUM}

# Keep/Weight PDF section 6. Stop-gap prior: retire when the BLR re-ranker ships.
# Uniform: measured 2026-12-18 to beat the PDF prior in 13 of 16 comparisons over
# two benchmarks (PSB categories, hidden-void same-part), with no loss above noise.
# Biggest gain at fast (void top-1 0.799 -> 0.892); at maximum 0.974 -> 0.992.
# The PDF prior, kept for the BLR re-ranker to compare against:
#   lbe 1.00, t1 .67, mts .60, phd .49, shps .43, d4 .40, crs_r .35, triangle .33,
#   d1 .30, crs_a .27, ncf .26, d2 .25, curvature .25, paf .20, dad .10
WEIGHTS: dict[str, float] = {n: 1.0 for n in MAXIMUM}

# Mean extraction cost per part [ms, 1 core], measured 2026-11-27 on dataset/small_set
# (713 real parts, 13 workers). PREPROCESS_MS = load + weld + repair + sampling, paid once per file:
# it dominates the Fast level (713 parts: 19.5 s Fast, +44.7 s Balanced, +56.8 s High, +246.5 s Maximum).
MS_PER_DESC: dict[str, float] = {
    "d1": 7, "d2": 38, "triangle": 66, "d4": 111, "shps": 285, "ncf": 816, "lbe": 287, "dad": 5,
    "curvature": 3252, "crs_r": 7, "t1": 5, "phd": 72, "crs_a": 139, "paf": 23, "mts": 385,
}
PREPROCESS_MS = 300


# ── CORE CLASSES / MAIN FUNCTIONS ─────────────────────────────────────────────
def descriptors_for(level: str) -> tuple[str, ...]:
    """Descriptor names of a level, in REGISTRY order (the fused-vector order)."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}: expected one of {list(LEVELS)}")
    return tuple(n for n in REGISTRY if n in LEVELS[level])


def ms_per_part(level: str) -> float:
    """Estimated CPU cost of one part at this level [ms], from a cold cache."""
    return PREPROCESS_MS + sum(MS_PER_DESC[n] for n in descriptors_for(level))


def weights_for(level: str) -> dict[str, float]:
    """Weights of a level. Fusion L2-normalises, so no renormalisation is needed."""
    return {n: WEIGHTS[n] for n in descriptors_for(level)}


if __name__ == "__main__":
    assert set(FAST) < set(BALANCED) < set(HIGH) < set(MAXIMUM) == set(WEIGHTS)
    assert len(MAXIMUM) == 13 and sum(REGISTRY[n]().dim for n in MAXIMUM) == 680
    assert not set(RETIRED) & set(MAXIMUM) and set(RETIRED) < set(REGISTRY)

# ==============================================================================
# END OF FILE: levels.py
# ==============================================================================
# SUMMARY:
#   Four cumulative descriptor sets (fast < balanced < high < maximum) + weights.
#
# USAGE EXAMPLE:
#   from src.levels import descriptors_for, weights_for
#   cfg = replace(cfg, enabled=descriptors_for("fast"), weights=weights_for("fast"))
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Weights are uniform, not fitted; replace with BLR's when it ships.
#   - [ ] CRS-A is the most valuable block measured (PSB NN -0.039 without it) yet has a
#         known fault on axisymmetric parts: fix it rather than retire it (BLR Phase 6).
#
# CHANGELOG:
#   2026-11-27  Initial implementation
#   2026-12-18  Uniform weights: the PDF prior measured worse on both benchmarks
#   2026-12-18  Retired t1 and curvature from the levels (classes kept): both measured
#               net-harmful, and curvature was 56 % of Maximum's extraction cost
# ==============================================================================
