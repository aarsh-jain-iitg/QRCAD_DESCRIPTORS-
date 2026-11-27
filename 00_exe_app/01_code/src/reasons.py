"""
================================================================================
FILE: reasons.py
================================================================================
PURPOSE:
    Turn a hit's per-descriptor numbers into plain sentences: which geometric
    properties make it similar to the query and which make it different.
    No model, no LLM: z = how unusually similar this hit is on a descriptor
    compared with the whole database, for this query.

INPUTS:
    - Hit.per_descriptor {name: {similarity, rank, z}}, weights, database size.

OUTPUTS:
    - {"similar": [str], "different": [str]} (at most 3 each).
    - INFO / CARDS: the descriptor glossary the UI shows, via /api/info.

DEPENDENCIES:
    stdlib      : -
    third-party : -
    internal    : -

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-11-27
================================================================================
"""

from __future__ import annotations

from typing import Any

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
# name -> (short label, what it measures); shared with the UI via /api/info
INFO: dict[str, tuple[str, str]] = {
    "d1": ("D1 radial", "how far the surface lies from the centre"),
    "d2": ("D2 distances", "how far apart pieces of the surface are"),
    "triangle": ("A3/D3 triangles", "angles and areas of surface triangles (line-like vs spread out)"),
    "d4": ("D4 volume", "how three-dimensional the part is (flat vs bulky)"),
    "shps": ("SHPS facing", "which directions the surface faces"),
    "ncf": ("NCF normals", "how opposite walls face each other by distance"),
    "lbe": ("LBE vibration", "how the surface connects along long paths (slits, cuts)"),
    "dad": ("DAD edges", "how sharp the folds between faces are"),
    "curvature": ("Curvature", "convex vs concave, cylinders vs spheres, tight vs gentle rounds"),
    "crs_r": ("CRS-R rings", "diameters about the part axis and concentricity"),
    "t1": ("T1 topology", "number of bodies, through-holes and sealed cavities"),
    "phd": ("PHD holes", "where the holes are and how large they are"),
    "crs_a": ("CRS-A pattern", "how features repeat around the axis (teeth, bolt circles)"),
    "paf": ("PAF planes", "parallel machined planes and coplanarity"),
    "mts": ("MTS thickness", "wall thickness of the material"),
}
# Plain-English card for each descriptor, shown on the "What the descriptors mean" page.
# The A/B pairs and the "earlier descriptor cannot" line come from the measured deck
# 01_relevent pdfs/Descriptor_Alignment.pptx; blind spots from QRCAD_Descriptor_Blind_Spots.pdf
# and the known limitations in CLAUDE.md. name -> (part A, part B, apart, blind spot, why added).
CARDS: dict[str, tuple[str, str, str, str, str]] = {
    "d1": ("Ball", "Cube",
           "The cube's corners sit further from its centre than its faces do; a ball's surface is "
           "all at one distance. The two give completely different pictures.",
           "It only measures distance from the centre, never direction. A three-arm and a "
           "four-arm star of the same reach look identical.",
           "The first and cheapest descriptor: it catches gross changes in how far material "
           "reaches out."),
    "d2": ("Four spokes at 90 degrees", "Paired spokes",
           "Both have four arms of the same length, so D1 sees one part. Measuring distances "
           "between pairs of points shows that the paired spokes sit close together.",
           "The coarsest descriptor. It sees the overall spread, not features: a plain block and "
           "the same block with holes score nearly the same.",
           "D1 measures each point against the centre only, so it misses how the arms are "
           "arranged around it."),
    "triangle": ("Straight pin", "Bowed pin",
                 "Both are the same length, so D2 sees one part. Triangles drawn on the bowed pin "
                 "are not flat, and that shows up as different angles and areas.",
                 "It measures proportion, not detail: two parts with the same slenderness but "
                 "different features still match.",
                 "D2 uses two points at a time, which cannot tell a straight pin from a gently "
                 "curved one of the same length."),
    "d4": ("Flat strip", "Cambered strip",
           "Both are the same size and both are thin, so triangles alone see one part. Four "
           "points on the cambered strip enclose a real volume; on the flat strip they do not.",
           "A measure of bulk only. Any two solid, bulky parts look alike whatever their shape.",
           "Triangles lie in a plane, so they cannot detect a slight curve out of that plane."),
    "shps": ("Plain knob", "V-grooved knob",
             "Both have the same bulk, so D4 sees one part. The grooves add surfaces facing new "
             "directions, which changes the spread of normals.",
             "It counts directions, not where they are: moving a face elsewhere on the part does "
             "not change the result.",
             "D4 measures how space is filled, which a shallow groove barely changes."),
    "ncf": ("Solid cube", "Hollow cube, 1 mm wall",
            "From outside they are the same cube, so SHPS sees one part. The hollow one has an "
            "inner wall facing back at the outer wall, 1 mm away.",
            "The weakest descriptor measured: it separated 3 of 18 test pairs. Supporting "
            "evidence, never a verdict on its own.",
            "SHPS counts which directions surfaces face, but not that two of them sit a wall "
            "thickness apart facing each other."),
    "lbe": ("Plain plate", "Slotted plate",
            "Both are the same plate with the same walls, so NCF sees one part. A slot forces any "
            "path across the plate to go around it, which changes the whole surface's behaviour.",
            "The strongest discriminator here, but it answers how a shape is connected, not how "
            "big it is: two parts cut the same way match at different sizes.",
            "A slot removes very little material and adds no new facing walls, so the earlier "
            "descriptors barely notice it."),
    "dad": ("Sharp block", "Chamfered block",
            "Almost all the material is the same, so LBE sees one part. The chamfer replaces "
            "90 degree edges with two shallower folds.",
            "Exact, but it reads the triangle mesh rather than the real surface. Re-exporting the "
            "same part at another mesh quality can change it, so it never leads an explanation.",
            "A chamfer changes neither the connectivity nor the bulk, only the edges."),
    "curvature": ("Plate with a boss", "Plate with a pocket",
                  "A raised boss and a sunk pocket have identical edges, so DAD sees one part. "
                  "Curvature knows a dome from a dish: one bulges out, the other caves in.",
                  "It reads curvature at a fixed small radius, so a very coarse mesh reads as "
                  "flat and blends gentler than that radius are missed.",
                  "Edge angles cannot tell added material from removed material."),
    "crs_r": ("Concentric shaft", "Eccentric shaft",
              "Both are built from the same cylinders with the same blends, so curvature sees one "
              "part. Measuring distance from the shaft's own axis shows that one is off-centre.",
              "It needs a clear long axis. On a cube or a sphere there is no unique axis, so its "
              "answer there is unreliable.",
              "Curvature is local: it sees each surface patch, never where that patch sits "
              "relative to the axis."),
    "t1": ("Four through-holes", "Four blind holes",
           "The holes are at the same places with the same diameter, so CRS-R sees one part. A "
           "through-hole pierces the plate; a blind hole does not.",
           "It counts holes but not their size or position: four small holes and four large ones "
           "count the same.",
           "Every earlier descriptor measures shape by distance or curvature. None of them asks "
           "whether a hole actually goes through."),
    "phd": ("Bolt circle at R25", "Bolt circle at R35",
            "Both plates have the same count of identical through-holes, so T1 sees one part. "
            "Their bolt circles differ in radius.",
            "Like CRS-R it leans on the part's axis, so on a symmetric part the placement it "
            "reports is arbitrary.",
            "T1 counts holes; it has no idea where they are."),
    "crs_a": ("Six holes, equal pitch", "Six holes in two groups",
              "Same six holes on the same bolt circle, so PHD sees one part. One has them evenly "
              "spaced, the other clustered into two groups.",
              "On a part with nothing repeating around its axis, such as a plain washer, it has "
              "almost no signal and its score is close to noise.",
              "PHD sees how far out the holes are, not how they are spaced around the circle."),
    "paf": ("Coplanar feet", "Stepped feet",
            "The feet are the same size at the same angles, so CRS-A sees one part. On one they "
            "all sit in a single plane; on the other they are stepped.",
            "It needs faces that are genuinely flat in the mesh. A finely triangulated curved "
            "surface can read as many small planes.",
            "Angular spacing is unchanged when a foot moves up or down, so CRS-A cannot see it."),
    "mts": ("Dome cover, 1 mm wall", "Dome cover, 2 mm wall",
            "Same outline, same faces, same flat rim, so PAF sees one part. Rays cast through the "
            "material measure the wall and find 1 mm against 2 mm.",
            "It measures thickness only: a thin round disc and a thin square plate look the same.",
            "Nothing before it measures through the material, so wall thickness is invisible to "
            "all of them."),
}
Z_SIMILAR = 1.0       # [-] z at or above: a reason the hit matches
Z_DIFFERENT = -0.5    # [-] z at or below: a way the hit differs
NO_LEAD = {"dad"}     # exact but not invariant (eps_b = 0.97): never the first reason
MAX_REASONS = 3


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _sentence(verb: str, name: str, d: dict[str, float], n_models: int) -> str:
    label, meaning = INFO.get(name, (name, name))
    return (f"{verb} {label}: {meaning}. Similarity {d['similarity']:.2f}, "
            f"{_ordinal(int(d['rank']))} of {n_models}.")


# ── CORE CLASSES / MAIN FUNCTIONS ─────────────────────────────────────────────
def explain(per_descriptor: dict[str, dict[str, float]], weights: dict[str, float],
            n_models: int, exact_match: bool = False) -> dict[str, Any]:
    """
    Reasons a database part is similar to / different from the query.

    Parameters
    ----------
    per_descriptor : {name: {"similarity", "rank", "z"}}
        From orchestrator.Hit.
    weights : {name: w}
    n_models : int
        Database size (for "ranked k of N").
    exact_match : bool
        Same file bytes as the query.

    Returns
    -------
    {"similar": [str], "different": [str]}
    """
    pd = per_descriptor
    sim = sorted((n for n in pd if pd[n]["z"] >= Z_SIMILAR),
                 key=lambda n: (n in NO_LEAD, -weights.get(n, 1.0) * pd[n]["z"]))
    diff = sorted((n for n in pd if pd[n]["z"] <= Z_DIFFERENT), key=lambda n: pd[n]["z"])
    similar = [_sentence("Matches on", n, pd[n], n_models) for n in sim[:MAX_REASONS]]
    if not similar:
        similar = ["No single property stands out: the match comes from the overall combination."]
    if exact_match:
        similar.insert(0, "Identical file: same bytes as the query.")
    return {"similar": similar,
            "different": [_sentence("Differs in", n, pd[n], n_models) for n in diff[:MAX_REASONS]]}


if __name__ == "__main__":
    pd = {"dad": {"similarity": .99, "rank": 1, "z": 3.0}, "mts": {"similarity": .97, "rank": 2, "z": 2.0},
          "d2": {"similarity": .40, "rank": 300, "z": -1.2}, "d1": {"similarity": .8, "rank": 50, "z": 0.1}}
    r = explain(pd, {"dad": .1, "mts": .6, "d2": .25, "d1": .3}, 713)
    assert r["similar"][0].startswith("Matches on MTS") and "2nd of 713" in r["similar"][0], r
    assert len(r["different"]) == 1 and "D2" in r["different"][0]
    ex = explain(pd, {}, 713, exact_match=True)["similar"]
    assert ex[0].startswith("Identical") and ex[1].startswith("Matches on"), ex
    assert _ordinal(11) == "11th" and _ordinal(22) == "22nd"
    assert set(CARDS) == set(INFO) and all(len(c) == 5 and all(c) for c in CARDS.values())

# ==============================================================================
# END OF FILE: reasons.py
# ==============================================================================
# SUMMARY:
#   Per-hit "matches on / differs in" sentences from per-descriptor z-scores.
#
# USAGE EXAMPLE:
#   from src.reasons import explain
#   explain(hit.per_descriptor, weights, n_models=713, exact_match=hit.exact_match)
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] No warning yet for axis-based blocks (crs_r, crs_a, phd) on parts whose
#         covariance is isotropic: needs the eigen-gap carried into the Hit.
#
# CHANGELOG:
#   2026-11-27  Initial implementation
#   2026-11-27  CARDS: the measured A/B pair, blind spot and reason each descriptor
#               exists, from DOCS + the Descriptor_Alignment deck
# ==============================================================================
