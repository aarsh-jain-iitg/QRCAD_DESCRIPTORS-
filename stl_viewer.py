"""
================================================================================
FILE: stl_viewer.py
================================================================================
PURPOSE:
    Spinning ASCII-art preview of one STL file in the terminal. No GUI, no
    trimesh: a minimal binary/ASCII STL parser and a software rasterizer
    straight to terminal characters, for a quick look without opening a
    full viewer.

INPUTS:
    - CLI: optional STL path (default: DEFAULT_STL below).

OUTPUTS:
    - Terminal: a spinning shaded render, redrawn in place until Ctrl+C.

DEPENDENCIES:
    stdlib      : math, os, shutil, struct, sys, time
    third-party : numpy

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-11-24
================================================================================
"""

import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent                              # project root
DEFAULT_STL = ROOT_DIR / "testing files" / "R02B_spider_paired.stl"     # used if no CLI arg

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
CHARS = np.array(list(".,-~:;=!*#$@"))  # dark -> bright
SPIN_STEP = 0.08          # [rad/frame] rotation per redraw
FRAME_DELAY_S = 0.05      # [s] redraw interval
TILT_DEG = 30.0           # [deg] fixed downward tilt
LIGHT_DIR = np.array([-0.4, -1.0, 0.6])  # unnormalised light direction
MAX_SAMPLE_STEPS = 300    # cap on per-triangle fill resolution


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def load_stl(path):
    """Read a binary or ASCII STL into a (n_tris, 3, 3) float array of vertices."""
    with open(path, "rb") as f:
        data = f.read()
    # Binary STL: 80-byte header, triangle count, then 50 bytes per triangle
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + n * 50 == len(data):
            dt = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            return np.frombuffer(data, dt, count=n, offset=84)["v"].astype(float)
    # ASCII STL
    text = data.decode(errors="ignore").splitlines()
    verts = [line.split()[1:4] for line in text if line.strip().startswith("vertex")]
    return np.array(verts, dtype=float).reshape(-1, 3, 3)


def render(tris, angle, W, H, radius):
    """Rasterize the mesh at the given spin angle into a (H, W) text frame."""
    # Spin around the vertical (Z) axis, then tilt to look from above
    ca, sa = math.cos(angle), math.sin(angle)
    ct, st = math.cos(math.radians(TILT_DEG)), math.sin(math.radians(TILT_DEG))
    rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    p = tris @ (rx @ rz).T  # x = right, y = depth, z = up
    a, b, c = p[:, 0], p[:, 1], p[:, 2]

    # Brightness from the angle between each face and the light
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)
    shade = np.round(np.abs(n @ light) * (len(CHARS) - 1)).astype(int)

    # Terminal characters are about twice as tall as wide
    scale = 0.95 * min(W / 4, H / 2) / radius
    sx, sy = p[:, :, 0] * scale * 2, p[:, :, 2] * scale

    # Fill each triangle with enough sample points to cover its screen area
    edge = np.max(np.abs(np.stack([sx - np.roll(sx, 1, 1), sy - np.roll(sy, 1, 1)])), axis=(0, 2))
    steps = np.clip(np.ceil(edge).astype(int) + 1, 1, MAX_SAMPLE_STEPS)

    cols, rows, depths, shades = [], [], [], []
    for s in np.unique(steps):
        idx = np.where(steps == s)[0]
        i, j = np.meshgrid(np.arange(s + 1), np.arange(s + 1))
        keep = i + j <= s
        u, v = i[keep] / s, j[keep] / s
        w = 1 - u - v
        pts = (w[None, :, None] * a[idx, None] + u[None, :, None] * b[idx, None]
               + v[None, :, None] * c[idx, None])
        cols.append(np.round(pts[..., 0] * scale * 2 + W / 2).astype(int).ravel())
        rows.append(np.round(H / 2 - pts[..., 2] * scale).astype(int).ravel())
        depths.append(pts[..., 1].ravel())
        shades.append(np.repeat(shade[idx], len(u)))

    col, row = np.concatenate(cols), np.concatenate(rows)
    depth, sh = np.concatenate(depths), np.concatenate(shades)
    ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    col, row, depth, sh = col[ok], row[ok], depth[ok], sh[ok]

    # Draw far points first so near points overwrite them
    order = np.argsort(-depth)
    img = np.full(H * W, " ", dtype="<U1")
    img[(row * W + col)[order]] = CHARS[sh[order]]
    return "\n".join("".join(r) for r in img.reshape(H, W))


# ── CLI ENTRYPOINT ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_STL
    tris = load_stl(path)
    pts = tris.reshape(-1, 3)
    tris = tris - (pts.min(0) + pts.max(0)) / 2  # center the model
    radius = np.linalg.norm(tris.reshape(-1, 3), axis=1).max() or 1.0

    os.system("")  # enables colors/cursor codes on Windows
    print("\033[2J\033[?25l", end="")  # clear screen, hide cursor
    angle = 0.0
    try:
        while True:
            W, H = shutil.get_terminal_size()
            frame = render(tris, angle, W, H - 1, radius)
            sys.stdout.write("\033[H" + frame)
            sys.stdout.flush()
            angle += SPIN_STEP
            time.sleep(FRAME_DELAY_S)
    except KeyboardInterrupt:
        print("\033[?25h")  # show cursor again

# ==============================================================================
# END OF FILE: stl_viewer.py
# ==============================================================================
# SUMMARY:
#   Loads one STL and renders a spinning shaded ASCII preview in the terminal.
#
# USAGE EXAMPLE:
#   $ python stl_viewer.py
#   $ python stl_viewer.py "testing files/R02B_spider_paired.stl"
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] No camera controls; fixed tilt and spin rate.
#
# CHANGELOG:
#   2026-11-24  Added required header/footer, PATH VARIABLES/CONSTANTS blocks;
#               dropped the hardcoded absolute default path. No logic changes.
# ==============================================================================
