"""
================================================================================
FILE: test_corrupt_files.py
================================================================================
PURPOSE:
    Corrupt STL files are rejected during discovery, with a reason, before a
    worker ever sees them - and every sound file in the same folder still
    indexes. Covers both the serial path and the process pool, because the
    guard runs in the parent and must not depend on the pool.

INPUTS:
    - Generated sample dataset (conftest.sample_dir) and temp folders.

OUTPUTS:
    - pytest results.

DEPENDENCIES:
    stdlib      : dataclasses, shutil, struct
    third-party : pytest
    internal    : src.levels, src.orchestrator

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-07
================================================================================
"""

from __future__ import annotations

import shutil
import struct
from dataclasses import replace

import pytest

from src.levels import descriptors_for, weights_for
from src.orchestrator import build, stl_problem

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
N_GOOD = 6              # [-] sound files copied in; "fast" level keeps the run short
HUGE_COUNT = 90_000_000  # [-] triangle count no 1 KB file can hold


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def planted_folder(tmp_path, sample_dir):
    """dataset/parts/ with N_GOOD sound STLs and four distinct kinds of corruption."""
    folder = tmp_path / "data" / "parts"
    folder.mkdir(parents=True)
    good = sorted(sample_dir.rglob("*.stl"))[:N_GOOD]
    assert len(good) == N_GOOD, "sample dataset too small for this test"
    for i, src in enumerate(good):
        shutil.copy(src, folder / f"good_{i:02d}.stl")

    raw = (folder / "good_00.stl").read_bytes()
    (folder / "bad_empty.stl").write_bytes(b"")                     # zero bytes
    (folder / "bad_tiny.stl").write_bytes(b"solid")                 # shorter than a header
    (folder / "bad_truncated.stl").write_bytes(raw[: len(raw) // 2])  # half a file
    header = bytearray(raw[:84])                                     # count vs size mismatch
    header[80:84] = struct.pack("<I", HUGE_COUNT)
    (folder / "bad_hugecount.stl").write_bytes(bytes(header) + raw[84:])
    return folder


# ── TESTS ─────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("workers", [1, 2], ids=["serial", "pool"])
def test_corrupt_files_rejected_sound_files_indexed(tmp_path, sample_dir, make_cfg, workers):
    """Four corrupt files fail with a reason; the N_GOOD sound ones index anyway."""
    folder = planted_folder(tmp_path, sample_dir)
    cfg = replace(make_cfg(folder.parent, workers=workers),
                  datasets=(folder.name,),
                  enabled=descriptors_for("fast"), weights=weights_for("fast"),
                  index_dir=f"_index_fast_{workers}")

    report = build(cfg)

    assert report.n_indexed == N_GOOD
    assert len(report.failures) == 4
    assert all("bad_" in str(f) for f in report.failures)


def test_stl_problem_names_the_fault(tmp_path, sample_dir):
    """The guard is cheap and specific: a reason for every bad file, None for the good ones."""
    folder = planted_folder(tmp_path, sample_dir)
    for bad in sorted(folder.glob("bad_*.stl")):
        assert stl_problem(bad), f"{bad.name} not rejected"
    for ok in sorted(folder.glob("good_*.stl")):
        assert stl_problem(ok) is None, f"{ok.name} wrongly rejected"


# ==============================================================================
# END OF FILE: test_corrupt_files.py
# ==============================================================================
# SUMMARY:
#   Plants four kinds of broken STL beside sound ones; asserts the build rejects
#   exactly the broken ones, serially and through the pool, and that
#   stl_problem() names the fault for each.
#
# USAGE EXAMPLE:
#   $ python -m pytest tests/test_corrupt_files.py -q
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] ASCII STLs pass the header check by design; a malformed ASCII body is
#         caught later, by trimesh, as a per-file failure.
#
# CHANGELOG:
#   2026-12-06  Initial version (standalone script with hardcoded paths)
#   2026-12-07  Rewritten as real pytest tests on the shared fixtures
# ==============================================================================
