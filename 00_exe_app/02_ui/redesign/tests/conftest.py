"""
================================================================================
FILE: conftest.py
================================================================================
PURPOSE:
    Shared pytest fixtures for the redesign tests. Points CADFINDER_HOME at a
    throwaway folder before anything can import server.py, whose import may
    otherwise rename the user's real app-data folder.

INPUTS:
    - None (every part is generated).

OUTPUTS:
    - Fixtures: srv (server module, all paths and state reset to tmp_path),
      lib (folder with 4 different solids).

DEPENDENCIES:
    stdlib      : atexit, copy, dataclasses, os, pathlib, shutil, sys, tempfile
    third-party : pytest, trimesh
    internal    : server

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-30
================================================================================
"""

from __future__ import annotations

import atexit
import copy
import os
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import trimesh

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
UI_DIR = Path(__file__).resolve().parents[2]
SAFE_HOME = tempfile.mkdtemp(prefix="cadfinder-test-")
os.environ["CADFINDER_HOME"] = SAFE_HOME          # must stay above every import of server
atexit.register(shutil.rmtree, SAFE_HOME, ignore_errors=True)
sys.path.insert(0, str(UI_DIR))


# ── FIXTURES ──────────────────────────────────────────────────────────────────
@pytest.fixture
def lib(tmp_path: Path) -> Path:
    """A folder with 4 different solids."""
    d = tmp_path / "lib"
    d.mkdir()
    for name, mesh in {"box": trimesh.creation.box((40, 20, 5)),
                       "cone": trimesh.creation.cone(10, 30, sections=24),
                       "ring": trimesh.creation.annulus(8, 20, 6, sections=24),
                       "rod": trimesh.creation.cylinder(4, 60, sections=24)}.items():
        mesh.export(d / f"{name}.stl")
    return d


@pytest.fixture
def srv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The server module with every path, STATE, JOB, QUEUE and HISTORY reset; one worker, no pool."""
    import server
    home = tmp_path / "home"
    home.mkdir()
    for name, path in {"HOME_DIR": home, "DB_CACHE_DIR": home / "db", "APP_DIR": home / "app",
                       "STATE_FILE": home / "app" / "state.json", "HISTORY_FILE": home / "app" / "history.json",
                       "QUERY_DIR": home / "app" / "queries", "BATCH_DIR": home / "app" / "batch"}.items():
        monkeypatch.setattr(server, name, path)
    for name in ("STATE", "JOB", "HISTORY", "QUEUE"):
        if hasattr(server, name):
            monkeypatch.setattr(server, name, copy.deepcopy(getattr(server, name)))
    server.CANCEL.clear()
    cfg = server.base_cfg
    monkeypatch.setattr(server, "base_cfg", lambda: replace(cfg(), workers=1))
    return server

# ==============================================================================
# END OF FILE: conftest.py
# ==============================================================================
# SUMMARY:
#   Safe app-data folder, a clean server module and a small library per test.
#
# USAGE EXAMPLE:
#   def test_x(srv, lib): db = srv.register(lib)
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Builds run in this process (workers = 1); the process pool is covered
#         by 01_code/tests.
#
# CHANGELOG:
#   2026-12-30  Initial implementation
# ==============================================================================
