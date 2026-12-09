"""
================================================================================
FILE: abc_step_to_stl.py
================================================================================
PURPOSE:
    Mesh ABC STEP models into STL parts. Runs *inside* FreeCAD's interpreter
    (freecadcmd), not the project's: Part and MeshPart are compiled against
    FreeCAD's bundled Python 3.11 and cannot be imported by the 3.12 that runs
    the rest of QRCAD. fetch_abc.py spawns one of these per worker.

    Why STEP and not ABC's published stl2 meshes: the stl2 chunk is 9.15 GB and
    the NYU mirror honours no Range request on any endpoint, so a dropped
    connection restarts it and mod_qos cuts every attempt short. The step chunk
    is 1.56 GB and arrives in one connection. Meshing it ourselves also gives a
    single tessellation rule for every part, and exact solid bodies: a model's
    separate parts come from shape.Solids rather than being guessed back out of
    a merged mesh by connected component.

INPUTS:
    - Environment (set by the parent; freecadcmd treats argv as documents to
      open, so arguments cannot be used):
        ABC_STEP_LIST  text file, one absolute STEP path per line
        ABC_OUT        output folder for the STL files
        ABC_SPLIT      "1" to write one STL per solid body, "0" for one per model
        ABC_LINEAR     linear deflection, relative to the shape's size [-]
        ABC_ANGULAR    angular deflection [rad]

OUTPUTS:
    - <ABC_OUT>/<abc-id>.stl, or <abc-id>_<nn>.stl when a model has several
      solid bodies and ABC_SPLIT is "1".
    - One line per model on stdout: "OK <n written> <name>" or "FAIL <name>: <e>",
      which the parent counts. FreeCAD's own banner and progress share the stream
      and omit trailing newlines, so each line is prefixed with one.

DEPENDENCIES:
    stdlib      : os, re
    third-party : FreeCAD's Part and MeshPart (provided by freecadcmd)
    internal    : (none; the parent passes everything through the environment)

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-06
================================================================================
"""

import os
import re

import Part
import MeshPart

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
STEP_LIST = os.environ["ABC_STEP_LIST"]
OUT_DIR = os.environ["ABC_OUT"]

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
SPLIT_BODIES = os.environ.get("ABC_SPLIT", "1") == "1"
LINEAR_DEFLECTION = float(os.environ.get("ABC_LINEAR", "0.005"))    # [-] relative to shape size
ANGULAR_DEFLECTION = float(os.environ.get("ABC_ANGULAR", "0.5"))    # [rad]
MIN_FACETS = 12                    # [-] below this a "body" is debris, not a part
NL = chr(10)                       # FreeCAD's progress output carries no trailing newline


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def safe_stem(path):
    """
    A filename-safe stem for one ABC model: its numeric id where there is one.

    ABC names files like "00000050_80d90bfdd2e74e709956122a_step_000.step"; the
    leading id is what identifies the model, and the rest only repeats the
    Onshape hash. Falls back to a scrubbed stem for anything unexpected.
    """
    name = os.path.basename(path)
    match = re.match(r"(\d{4,})", name)
    if match:
        return match.group(1)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(name)[0]).strip("_. ")
    return cleaned or "part"


def mesh_of(shape):
    """Tessellate one shape with the run's single deflection rule, or None if empty."""
    mesh = MeshPart.meshFromShape(Shape=shape,
                                  LinearDeflection=LINEAR_DEFLECTION,
                                  AngularDeflection=ANGULAR_DEFLECTION,
                                  Relative=True)
    return mesh if mesh.CountFacets >= MIN_FACETS else None


# ── CORE CLASSES / MAIN FUNCTIONS ─────────────────────────────────────────────
def convert(step_path):
    """
    Write the solid bodies of one STEP model as STL files. Returns how many.

    A model with one body keeps the bare id as its name so the common case reads
    cleanly; only genuinely multi-body models get the _<nn> suffix.
    """
    shape = Part.Shape()
    shape.read(step_path)
    stem = safe_stem(step_path)

    bodies = list(shape.Solids) if SPLIT_BODIES else []
    if len(bodies) < 2:                    # one body, or splitting off: mesh the whole shape
        bodies = [shape]

    written = 0
    for i, body in enumerate(bodies):
        mesh = mesh_of(body)
        if mesh is None:
            continue
        suffix = ".stl" if len(bodies) == 1 else "_%02d.stl" % i
        mesh.write(os.path.join(OUT_DIR, stem + suffix))
        written += 1
    return written


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("START %s" % STEP_LIST, flush=True)
    with open(STEP_LIST, "r") as handle:
        paths = [line.strip() for line in handle if line.strip()]

    for path in paths:
        name = os.path.basename(path)
        try:
            # one broken model must not take the whole worker down with it
            written = convert(path)
            # NL first: the progress text FreeCAD just printed has no trailing newline,
            # and it is emitted during convert(), so the break has to come after it
            print(NL + "OK %d %s" % (written, name), flush=True)
        except Exception as exc:
            print(NL + "FAIL %s: %s" % (name, exc), flush=True)


# freecadcmd *imports* the script it is given instead of running it as __main__,
# so the usual guard would never fire and the worker would silently do nothing.
main()

# ==============================================================================
# END OF FILE: abc_step_to_stl.py
# ==============================================================================
# SUMMARY:
#   Meshes a list of ABC STEP models into STL parts inside FreeCAD's
#   interpreter, one file per solid body.
#
# USAGE EXAMPLE:
#   $ ABC_STEP_LIST=w0.txt ABC_OUT=out freecadcmd scripts/abc_step_to_stl.py
#   (normally not run by hand: fetch_abc.py --format step spawns it per worker)
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Deflection is relative to each shape's own size, so triangle density
#         is comparable across parts but not an absolute tolerance in mm.
#   - [ ] A STEP model with no solids (surfaces only) is meshed as one shape;
#         it may still come out empty and is then reported as 0 written.
#   - [ ] No per-model timeout: a pathological shape can keep one worker busy
#         indefinitely, and the parent waits for every worker before it returns.
#         Kill that worker to finish; its models are the only ones lost.
#
# CHANGELOG:
#   2026-12-06  Initial implementation
# ==============================================================================
