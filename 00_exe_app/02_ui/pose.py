"""
================================================================================
FILE: pose.py
================================================================================
PURPOSE:
    Put a matched part in the same pose as the user's part (one of the 24
    right-angle turns) and measure the overall sizes, wall, surface and
    volume shown next to the two.

INPUTS:
    - line_up(query, match) : two trimesh.Trimesh.
    - measure(mesh, turn)   : a trimesh.Trimesh and a 3x3 turn.

OUTPUTS:
    - line_up -> (turn, fit). turn acts on column vectors (p' = turn @ p);
      fit is the sum of the two mean nearest distances, in box diagonals.
    - measure -> dict in file units (STL has none; the screen reads them as mm).

DEPENDENCIES:
    stdlib      : itertools, logging
    third-party : numpy, scipy, trimesh (embreex for fast rays)
    internal    : none

PHYSICS / DOMAIN CONTEXT:
    - fit <= FIT_LIMIT means the two can be drawn in one pose. Above it each
      part is drawn as its file is saved.
    - wall is the median length of rays cast inward from the surface.

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-30
================================================================================
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import trimesh
from scipy.spatial import cKDTree

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
# none: meshes come in already loaded

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
FIT_LIMIT = 0.08          # [box diagonals] above this the parts are not lined up
FIT_POINTS = 1500         # surface points per part for the line-up
OFFSET_STEPS = 8          # nearest-point averaging steps per turn
WALL_RAYS = 6000          # surface points for the wall thickness
RAY_START = 1e-5          # [box diagonals] step off the surface before casting
SEED = 0

logger = logging.getLogger(__name__)


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def _right_angle_turns() -> list[np.ndarray]:
    """The 24 signed permutation matrices with determinant +1 (no mirroring)."""
    turns = []
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            turn = np.zeros((3, 3))
            turn[range(3), axes] = signs
            if np.linalg.det(turn) > 0:
                turns.append(turn)
    return turns


def _points(mesh: trimesh.Trimesh) -> np.ndarray:
    """Seeded surface points, centred on the box and divided by its diagonal."""
    pts = trimesh.sample.sample_surface(mesh, FIT_POINTS, seed=SEED)[0]
    return (np.asarray(pts) - mesh.bounds.mean(axis=0)) / np.linalg.norm(mesh.extents)


def _wall(mesh: trimesh.Trimesh, inside_out: bool) -> float | None:
    """Median distance from the surface to the other side [file units]."""
    pts, faces = trimesh.sample.sample_surface(mesh, WALL_RAYS, seed=SEED)
    into = mesh.face_normals[faces] * (1.0 if inside_out else -1.0)
    step = RAY_START * float(np.linalg.norm(mesh.extents))
    start = pts + step * into
    hits, rays, _ = mesh.ray.intersects_location(start, into, multiple_hits=False)
    if len(rays) == 0:
        logger.debug("no ray hit the other side; no wall thickness")
        return None
    return float(np.median(np.linalg.norm(hits - start[rays], axis=1)) + step)


# ── CORE CLASSES / MAIN FUNCTIONS ─────────────────────────────────────────────
def line_up(query: trimesh.Trimesh, match: trimesh.Trimesh) -> tuple[np.ndarray, float]:
    """
    Find the right-angle turn of `match` that lies closest to `query`.

    Both are centred on their boxes and scaled to a unit box diagonal, so size
    does not count. Returns (turn 3x3, fit); lower fit is closer.
    """
    a, b = _points(query), _points(match)
    tree_a = cKDTree(a)
    best_turn, best_fit = np.eye(3), np.inf
    for turn in _right_angle_turns():
        moved = b @ turn.T
        for _ in range(OFFSET_STEPS):
            nearest = tree_a.query(moved)[1]
            moved += (a[nearest] - moved).mean(axis=0)
        fit = tree_a.query(moved)[0].mean() + cKDTree(moved).query(a)[0].mean()
        if fit < best_fit:
            best_turn, best_fit = turn, float(fit)
    return best_turn, best_fit


def measure(mesh: trimesh.Trimesh, turn: np.ndarray) -> dict:
    """
    Sizes of one part after `turn`.

    length, width, height are the box along x, y, z. volume is None unless the
    mesh is closed with consistent winding; wall is None if no ray hits.
    """
    size = np.ptp(mesh.vertices[mesh.faces].reshape(-1, 3) @ np.asarray(turn).T, axis=0)
    closed = bool(mesh.is_watertight and mesh.is_winding_consistent)
    volume = float(mesh.volume) if closed else None
    return {
        "length": float(size[0]),
        "width": float(size[1]),
        "height": float(size[2]),
        "wall": _wall(mesh, inside_out=closed and volume < 0),
        "area": float(mesh.area),
        "volume": None if volume is None else abs(volume),
    }

# ==============================================================================
# END OF FILE: pose.py
# ==============================================================================
# SUMMARY:
#   Right-angle line-up of two parts and the size table for one part.
#
# USAGE EXAMPLE:
#   from pose import FIT_LIMIT, line_up, measure
#   turn, fit = line_up(query_mesh, match_mesh)
#   sizes = measure(match_mesh, turn if fit <= FIT_LIMIT else np.eye(3))
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Only right-angle turns: a part saved at another angle is not lined up.
#   - [ ] A mirrored pair is never lined up (no reflections, on purpose).
#   - [ ] Without embreex the wall rays are very slow on detailed meshes.
#
# CHANGELOG:
#   2026-12-30  Initial implementation
# ==============================================================================
