"""
================================================================================
FILE: levels.py
================================================================================
PURPOSE:
    The four cache levels of the QRCAD app. Each level is a superset of the one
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
FAST = ("dad", "t1", "d1", "crs_r", "paf")
BALANCED = FAST + ("phd", "d2", "triangle", "shps")
HIGH = BALANCED + ("lbe", "mts", "d4")
MAXIMUM = tuple(REGISTRY)

LEVELS: dict[str, tuple[str, ...]] = {"fast": FAST, "balanced": BALANCED,
                                      "high": HIGH, "maximum": MAXIMUM}

# Keep/Weight PDF section 6. Stop-gap prior: retire when the BLR re-ranker ships.
WEIGHTS: dict[str, float] = {
    "lbe": 1.00, "t1": 0.67, "mts": 0.60, "phd": 0.49, "shps": 0.43, "d4": 0.40,
    "crs_r": 0.35, "triangle": 0.33, "d1": 0.30, "crs_a": 0.27, "ncf": 0.26,
    "d2": 0.25, "curvature": 0.25, "paf": 0.20, "dad": 0.10,
}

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
    assert len(MAXIMUM) == 15 and sum(REGISTRY[n]().dim for n in MAXIMUM) == 781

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
#   - [ ] Weights are the PDF prior, not fitted; replace with BLR's when it ships.
#
# CHANGELOG:
#   2026-11-27  Initial implementation
# ==============================================================================
