"""
================================================================================
FILE: test_pose.py
================================================================================
PURPOSE:
    Checks for 02_ui/pose.py: a right-angle turn is undone, unrelated parts
    stay above the fit limit, and the measured sizes are right.

INPUTS:
    - None (meshes are built with trimesh.creation).

OUTPUTS:
    - pytest results.

DEPENDENCIES:
    stdlib      : pathlib, sys
    third-party : numpy, pytest, trimesh
    internal    : pose

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-30
================================================================================
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
UI_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(UI_DIR))

from pose import FIT_LIMIT, line_up, measure  # noqa: E402


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def l_bracket() -> trimesh.Trimesh:
    """Two boxes making an L with three different overall sizes."""
    base = trimesh.creation.box((40, 20, 4))
    base.apply_translation((20, 10, 2))
    post = trimesh.creation.box((6, 12, 30))
    post.apply_translation((3, 6, 19))
    return trimesh.util.concatenate([base, post])


def quarter_turn(axis: str) -> np.ndarray:
    """4x4 transform, 90 degrees about x, y or z."""
    return trimesh.transformations.rotation_matrix(np.pi / 2, np.eye(3)["xyz".index(axis)])


# ── TESTS ─────────────────────────────────────────────────────────────────────
def test_line_up_undoes_a_right_angle_turn():
    a = l_bracket()
    b = a.copy()
    b.apply_transform(quarter_turn("x"))
    b.apply_scale(1.6)
    turn, fit = line_up(a, b)
    m = measure(b, turn)
    assert fit < 0.04
    assert np.allclose([m["length"], m["width"], m["height"]], a.extents * 1.6, rtol=1e-3)
    assert np.isclose(np.linalg.det(turn), 1)                       # never a mirror image


def test_unrelated_parts_are_not_lined_up():
    assert line_up(l_bracket(), trimesh.creation.icosphere())[1] > FIT_LIMIT


def test_measure_box():
    m = measure(trimesh.creation.box((40, 20, 2)), np.eye(3))
    assert m["wall"] == pytest.approx(2, rel=.01)
    assert m["volume"] == pytest.approx(1600)
    assert m["area"] == pytest.approx(1840)


def test_open_mesh_has_no_volume():
    m = trimesh.creation.box((40, 20, 2))
    m.update_faces(np.arange(len(m.faces)) > 0)
    assert measure(m, np.eye(3))["volume"] is None

# ==============================================================================
# END OF FILE: test_pose.py
# ==============================================================================
# SUMMARY:
#   Line-up and measurement checks for pose.py.
#
# USAGE EXAMPLE:
#   $ python -m pytest 00_exe_app/02_ui/redesign/tests/test_pose.py -q
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Real-part fit ranges are checked by hand, not here.
#
# CHANGELOG:
#   2026-12-30  Initial implementation
# ==============================================================================
