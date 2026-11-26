# T1 (Genus/Topology) and PHD (Persistent Homology) Descriptors — Research Notes

Scope: mathematical motivation, literature origin, design-space, exact pipeline, and symbol glossary
for the two purely-topological descriptors in the QRCAD 15-descriptor fusion (`src/descriptors/t1_genus.py`,
`src/descriptors/phd_persistent_homology.py`). Written for a report-writer assembling the full
15-descriptor reference doc; no other descriptor is covered here.

---

## PART 1 — T1: Genus / Topology Descriptor

### 1. WHY the formula was chosen

Every other descriptor in this codebase (D1 radial distance, D2 pairwise distance, curvature, CRS-R,
etc.) is built from the *positions* of sampled points on the mesh surface — distances, angles, curvature
values. All of those are blind to a specific kind of shape difference: **topology**. A solid cube and a
cube with a cylindrical hole drilled straight through it can have nearly identical point-sampling
statistics (similar surface area, similar point-to-point distance histograms, similar curvature almost
everywhere) yet they are fundamentally different objects for retrieval purposes — one is a solid block,
the other is a bracket/washer/manifold-like part. The only way to see that difference reliably is to
count **holes** (through-holes, i.e. handles) and **separate pieces** (disconnected solid bodies, or
sealed internal voids/cavities) directly from the mesh's connectivity, not its geometry.

This is exactly the gap that classical "content based 3D shape retrieval" literature identifies for
CAD/mechanical parts: two parts can be geometrically close in a distance-based sense while being
functionally and topologically very different (a blind pocket vs. a through-hole; a solid boss vs. a
hollow boss), and CAD databases in particular are full of parts distinguished mainly by hole count,
hole-through-ness, and multi-body/cavity structure rather than by subtle geometric detail. The Euler
characteristic — "a number you get by counting a shape's corners, edges and faces and alternately
adding and subtracting them" — is the classical tool for this because it is a **topological invariant**:
it does not change under translation, rotation, uniform scaling, or mirroring (it only changes if you
actually cut, glue, or puncture the surface), which is exactly the T/R/S/M invariance this project needs
from every descriptor. Combined with a boundary-loop count (to separate "holes in the mesh itself" —
missing patches of a non-watertight scan — from "holes through the solid"), the Euler characteristic
gives a genus, and genus directly answers "how many handles/through-holes does this piece have."
Stacking on a cavity count (sealed internal voids) and a body count (disconnected solid pieces) turns
this into a compact 4-number topological fingerprint that complements, rather than duplicates, the
other 14 geometry-based descriptors. The retrieval problem T1 solves is: *separate CAD/mesh shapes that
distance-geometry descriptors see as "similar" but that differ in handle count, piece count, or
hollow-void structure* — a tube vs. a rod, a bracket with 2 bolt-holes vs. one with 4, a single casting
vs. an assembly of several disconnected bodies, a sealed hollow shell vs. a solid block.

### 2. Sources

1. **Tangelder, J. W. H. & Veltkamp, R. C.** — *"A Survey of Content Based 3D Shape Retrieval Methods."*
   Shape Modeling International 2004 (journal version: Multimedia Tools and Applications, 2008). Free
   PDF (hosted by Princeton CS, course mirror): https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf
   — states explicitly that for CAD models, topological properties such as the number of holes are
   often *more important for retrieval* than small geometric differences, motivating topology-specific
   descriptors for mechanical/CAD domains (the same domain this codebase targets).

2. **Symonova, O., Dao, M.-S., de Amicis, R., & Ucelli, G.** — *"Topological Descriptor for CAD Model
   with Inner Cavities."* Proceedings of the Fourth Eurographics Italian Chapter Conference, University
   of Catania, Italy, 22–24 Feb 2006. Free PDF (ResearchGate):
   https://www.researchgate.net/publication/221210462_Topological_Descriptor_for_CAD_Model_with_Inner_Cavities
   — proposes a topological (Reeb-graph-based) descriptor explicitly built to represent CAD models that
   have inner cavities and arbitrary genus, for use directly in a shape-retrieval pipeline — the closest
   literature match to T1's combination of genus + cavity count for CAD parts.

3. **Biasotti, S., Giorgi, D., Spagnuolo, M., & Falcidieno, B.** — *"Reeb Graphs for Shape Analysis and
   Applications."* Theoretical Computer Science, 392(1–3), pp. 5–22, 2008. Free PDF (ResearchGate):
   https://www.researchgate.net/publication/220148370_Reeb_graphs_for_shape_analysis_and_applications
   — a widely-cited survey (400+ citations) of topology-based shape descriptors, including how genus and
   Euler-characteristic-type information is encoded via level-set/Reeb-graph structures for shape
   matching and retrieval; useful general grounding for "why topology, not just geometry, matters for
   retrieval."

### 3. What can be changed (design-space menu)

- **Cavity-detection rule.** The codebase uses *sign of signed volume computed about the component's own
  centroid* (negative ⇒ inward-facing normals ⇒ hollow void). Alternatives:
  - A **ray-casting / point-in-solid containment test**: check whether a sealed component's centroid (or
    sample points) lies *inside* the enclosed volume of another component, instead of relying on normal
    orientation — more robust to a mesh whose face winding is inconsistent, but more expensive (needs an
    inclusion test against every other body instead of one volume-sign check).
  - A **generalized winding number** test (robust even on slightly non-manifold or self-intersecting
    meshes) in place of a simple divergence-theorem signed-volume sum — same idea as the sign test but
    numerically more stable on messy STL input.
  - A **face-normal-consistency / outward-flux** check instead of a volume integral — mathematically
    equivalent (both reduce to the divergence theorem) but computed as a different numerical pathway,
    which changes which floating-point edge cases flip sign near zero.
- **Open/non-watertight tolerance.** Currently a single scale-matched constant,
  `1e-9 · (surface area)^1.5` (chosen so the tolerance scales with the object's own size rather than
  being a fixed absolute number — area^1.5 has the same units as volume, making the test
  scale-invariant). Alternatives: tie the tolerance to bounding-box volume instead of surface area; use a
  fixed absolute constant (simpler, but breaks scale-invariance across differently-sized parts in the
  same database); or make it a configurable `config.toml` parameter instead of a hard-coded constant.
- **Combining multi-body genus into one number.** Currently `log(1 + Σ g_c)` — summing genus across all
  bodies then log-compressing. Alternatives:
  - `max(g_c)` across bodies — emphasizes the single most topologically complex body rather than total
    complexity (useful if one tiny high-genus fastener shouldn't dominate a mostly-simple assembly's
    score, or conversely if it should).
  - A **surface-area- or volume-weighted sum** of `g_c` — so a high-genus but tiny sub-part contributes
    less than a high-genus dominant body.
  - Keep a **small per-body histogram of genus values** (e.g. counts of bodies with genus 0, 1, 2, ≥3)
    instead of collapsing everything to one scalar — richer but no longer a fixed 1-dim summary.
  - Use `sqrt(Σ g_c)` instead of `log1p` — a different scale-compression curve (log compresses large
    genus more aggressively than sqrt; both prevent one lattice-like, very-high-genus part from
    dominating the fused vector).
- **Using Betti numbers directly instead of an ad hoc genus+cavity split.** Genus and the cavity-sign
  test are essentially a hand-built way of recovering Betti numbers β0 (components), β1 (independent
  loops/handles), β2 (enclosed cavities) for closed orientable surfaces. An alternative design is to
  compute β0/β1/β2 directly (e.g. via a boundary-matrix rank computation, which is also machinery PHD
  already uses) rather than deriving genus per component and testing cavity-hood by volume sign — this
  would unify T1's logic with the same homology machinery PHD is built on, at the cost of losing T1's
  current "exact, cheap, whole-mesh" computation in favor of something closer to PHD's cost profile.

### 4. How it works (pipeline)

1. **Connected-component decomposition.** Flood-fill the mesh's face/edge adjacency graph to split it
   into disjoint connected components. Each component `c` is a candidate "body" (or, after step 5,
   possibly reclassified as a "cavity").
2. **Per-component Euler characteristic.** For each component, count its vertices `V_c`, edges `E_c`,
   and faces `F_c`, and compute `χ_c = V_c − E_c + F_c`. This classic alternating sum is exactly the
   "count corners, minus edges, plus faces" invariant: for a closed, genus-`g` orientable surface it
   always equals `2 − 2g` regardless of how finely or coarsely the surface happens to be triangulated —
   that mesh-independence is *why* it is usable as a shape descriptor rather than an artifact of
   tessellation density.
3. **Per-component boundary-loop count `b_c`.** Count the number of closed boundary-edge cycles — edges
   that belong to only one triangle instead of two. These represent **holes in the mesh skin itself**
   (gaps/missing patches, e.g. in a non-watertight scan), which is a *different* notion from a
   "through-hole in the solid" captured by genus. `b_c = 0` means the component is watertight/sealed.
4. **Genus per component.** For a surface with boundary, the Euler-characteristic/genus/boundary
   relationship generalizes to `χ_c = 2 − 2g_c − b_c`, which rearranges to the formula actually used:
   `g_c = (1/2)·(2 − χ_c − b_c)`. This is the step that turns a basic topological count (χ) into the
   intuitive "number of handles/through-holes" quantity people actually mean by "genus."
5. **Cavity vs. body classification.** For each **sealed** component (`b_c = 0`, i.e. watertight), compute
   its signed volume with the integration origin placed at *that component's own centroid* (not the
   mesh's global origin — this matters because signed-volume-about-an-arbitrary-point is not what flips
   sign consistently for a nested inner shell). If this signed volume comes out **negative**, the
   component's face normals are, in aggregate, pointing *inward* — the telltale sign of an internal void
   (a hollow shell seen from outside its own cavity) rather than an outward-facing solid lump — so it is
   counted as a **cavity**, not a body. For **open** (non-watertight) components, a different test
   applies: because such a component has no well-defined "inside," its computed volume is just numerical
   noise unless it clears the scale-matched tolerance `1e-9 · A_c^1.5` (`A_c` = that component's surface
   area) — this tolerance exists to stop tiny floating-point-noise volumes on ragged/non-watertight scan
   fragments from being misclassified.
6. **Aggregate into the 4-dim vector.** Across all components: `[n_bodies, log(1 + Σ g_c), n_cavities,
   Σ b_c]` — i.e. (1) how many separate solid pieces the mesh has, (2) a log-compressed total
   handle/through-hole count summed over all solid bodies, (3) how many fully sealed internal voids were
   found, (4) the total count of boundary-loop "holes-in-the-skin" across every component (a data-quality
   / mesh-closedness signal as much as a shape signal).

### 5. Plain-language symbol glossary

| Symbol | Full name | What it physically represents | Effect of changing it |
|---|---|---|---|
| `c` | connected component | One "piece" of the mesh you could pick up separately without cutting anything | N/A — this is how the mesh is partitioned before anything else is measured |
| `V_c, E_c, F_c` | vertex / edge / face counts (of component `c`) | The raw count of corners, edges and triangles making up that piece | These are read directly off the mesh; no tunable parameter here, but a different mesh resolution changes none of them in combination (Euler characteristic is resolution-independent) |
| `χ_c` (chi) | Euler characteristic of component `c` | A single number that tells you, loosely, "how many holes/handles does this piece have," computed purely by counting corners/edges/faces | It is *derived*, not tuned — but note it only has this clean meaning for a 2-manifold surface; non-manifold mesh defects corrupt it |
| `b_c` | boundary-loop count of component `c` | The number of separate "ragged edges" / open rims on that piece — i.e., holes in the *mesh skin itself* from missing patches, not holes through the solid | Zero means the piece is watertight (sealed); a non-zero value flags a mesh-quality problem as much as a shape feature |
| `g_c` | genus of component `c` | The number of handles / through-holes that piece has (a torus/donut has genus 1, a sphere has genus 0, a pretzel has genus 3, etc.) | Larger genus = topologically more "holey" / handle-rich; this is the main shape signal T1 is built to capture |
| `n_bodies` | number of solid bodies | How many separate solid pieces make up the whole mesh (after removing anything reclassified as a cavity) | A multi-part assembly scores higher here than a single casting; distinguishes "one part" from "several loose parts" |
| `n_cavities` | number of enclosed cavities | How many fully sealed internal voids (hollow pockets you can't see from outside) the mesh contains | Higher means more "shell-like"/hollow internal structure (e.g. a casting with cored-out weight-saving pockets) |
| `Σ b_c` | total boundary-loop count | Sum of "holes in the mesh skin" across every component | High values usually indicate scan/mesh defects (non-watertight geometry) rather than an intentional shape feature — a data-quality flag riding along in the descriptor |
| signed volume (about own centroid) | — | The volume integral of a sealed component computed with its own centroid as the coordinate origin; its *sign* depends on whether the component's triangle normals point outward (positive) or inward (negative) | This is the deciding test for cavity vs. body — compute it about the *wrong* origin and the sign test becomes meaningless for an off-center nested shell |
| `1e-9 · A_c^1.5` | open-component volume tolerance | A size-matched noise floor: `A_c` is that component's surface area, raised to the 1.5 power so the tolerance has the same units as a volume and scales with the object's own size | Raising this tolerance makes T1 more forgiving of ragged/non-watertight meshes (fewer false "cavities"); lowering it makes it stricter (more sensitive to true small voids, but also to numerical noise) |

**Gotcha — the "v2" fix.** Before this project's current version, a sealed component with a tiny,
numerically-noisy near-zero volume could be miscounted as an extra separate **solid body** rather than
correctly recognized as a micro-void/cavity (or discarded as noise). The fix made in v2 is precisely the
rule in step 5 above: *a sealed component only counts as a solid body if its own-centroid signed volume
is non-negative; a negative signed volume reclassifies it as a cavity instead.* This matters a lot for
retrieval stability — without it, trivial floating-point jitter in a mesh's normals could silently inflate
`n_bodies` for parts that are, functionally, a single solid piece with an internal void, corrupting
cross-part comparisons that should be insensitive to such noise.

---

## PART 2 — PHD: Persistent Homology Descriptor (Persistence Image)

### 1. WHY the formula was chosen

T1 answers "how many holes/handles/pieces does this shape have" — a coarse *count*. It cannot say
anything about how big, prominent, or "real" each hole is, nor can it see structure that emerges only at
particular *scales*. Two shapes could have identical genus (same hole count) while one has a single huge,
obviously-intentional through-hole and the other has the same count made up of several tiny, almost
noise-level dimples — T1's 4 numbers cannot tell these apart, but a human looking at the parts obviously
could. **Persistent homology** (the core tool of topological data analysis, TDA) is designed exactly to
close this gap: instead of asking "does a hole exist, yes/no," it asks "as I slowly grow/fill the shape
from nothing to everything, when does each hole (or each separate blob) first appear, and when does it
later disappear (get merged or filled in)?" The gap between those two moments — a feature's
**persistence** — is a direct, continuous measure of how prominent and real that feature is: a feature
that appears and almost immediately vanishes again is noise; a feature that survives across a wide range
of scales is a genuine, large-scale structural feature of the shape. This is the plain-language version
of a **sublevel-set filtration**: imagine slowly raising the water level over a 3D landscape (the mesh,
scored by some scalar function such as height) — islands (connected components) appear and later merge
together, and lakes/holes (loops) appear and later get submerged/filled. Recording every such
birth/death event as the water rises produces a **persistence diagram**: a scatter of (birth, death)
points, one per topological feature, whose distance from the diagonal line (`death = birth`) is exactly
that feature's persistence/prominence.

Turning this into something usable in a shape-retrieval vector pipeline, though, requires solving a
second problem: a persistence diagram is a variable-size, unordered set of points — not a fixed-length
vector you can put next to the other 14 descriptors and L2-normalize, z-score, or feed to FAISS. The
**persistence image** construction (Adams et al.) solves exactly that: smear each diagram point into a
small 2D Gaussian "blob" (so the representation becomes continuous and robust to small coordinate
jitter — a near-miss match on birth/persistence still overlaps), weight each blob by that point's
persistence (so prominent, long-lived features dominate the image and near-zero-persistence noise points
contribute almost nothing), sum the blobs onto a fixed grid, and flatten that grid into a fixed-length
vector. The retrieval problem PHD solves, in one sentence: *give the fusion pipeline a stable,
fixed-size, multi-scale "fingerprint of how prominent every topological feature of this shape is" —
richer than T1's bare counts, but still just as insensitive to translation/rotation/scale/reflection as
every other descriptor, because the underlying filtration and homology computation are themselves
geometry-invariant when built from an invariant scalar field.*

### 2. Sources

1. **Adams, H., Chepushtanova, S., Emerson, T., Hanson, E., Kirby, M., Motta, F., Neville, R., Peterson,
   C., Shipman, P., & Ziegelmeier, L.** — *"Persistence Images: A Stable Vector Representation of
   Persistent Homology."* Journal of Machine Learning Research, 18(8), pp. 1–35, 2017 (also arXiv
   preprint 2015, arXiv:1507.06217). Free PDF: https://jmlr.csail.mit.edu/papers/volume18/16-337/16-337.pdf
   (mirror / landing page: https://jmlr.org/papers/v18/16-337.html; arXiv:
   https://arxiv.org/abs/1507.06217) — **this is the source of the persistence-image construction
   itself**: converting a persistence diagram into a finite-dimensional vector by Gaussian-smoothing
   persistence-weighted points onto a grid, and proving this transformation is *stable* (small
   perturbations in the input shape produce small changes in the resulting image) — exactly the property
   this descriptor needs for retrieval robustness.

2. **Cohen-Steiner, D., Edelsbrunner, H., & Harer, J.** — *"Extending Persistence Using Poincaré and
   Lefschetz Duality."* Foundations of Computational Mathematics, 9(1), pp. 79–103, 2009. Free PDF:
   https://webhomes.maths.ed.ac.uk/~v1ranick/papers/edelcseh.pdf (also mirrored at
   https://www.researchgate.net/publication/226382543_Extending_Persistence_Using_Poincare_and_Lefschetz_Duality)
   — the foundational paper for **extended persistence**, the technique behind this descriptor's `Ext1`
   variant: ordinary persistent homology only captures features that eventually die (get filled in)
   during a one-directional filtration sweep, so a handle/through-hole that is topologically "essential"
   (never fills in) would otherwise be invisible; this paper's up-then-down sweep (using Poincaré and
   Lefschetz duality) assigns a proper birth/death pair to those essential classes too.

3. **Di Fabio, B. & Landi, C.** — *"Persistent Homology and Partial Similarity of Shapes."* (Related
   published version: *"A Mayer–Vietoris Formula for Persistent Homology with an Application to Shape
   Recognition in the Presence of Occlusions,"* Foundations of Computational Mathematics, 11(5), 2011.)
   Free PDF (AMS Acta, University of Bologna open archive): http://amsacta.unibo.it/2973/1/DiFabio_Landi_AMS_CTIC2010.pdf
   — applies persistence diagrams directly to **3D shape comparison/recognition**, showing persistence
   diagrams can reveal partial similarity between shapes (e.g. under occlusion) via shared sub-structure
   in the diagram — the direct literature precedent for using persistent homology, rather than coarse
   topological counts, as a shape-retrieval signal.

### 3. What can be changed (design-space menu)

- **Gaussian kernel width `sigma`.** Fixed at `0.05` in this codebase. Alternatives: a *persistence-
  dependent* bandwidth (wider kernels for more persistent/confident features, narrower for marginal ones,
  as discussed as an option in Adams et al.), or a bandwidth tied to the local density of diagram points
  (adaptive KDE-style) instead of one global constant. A larger fixed sigma blurs the image more (smaller
  diagrams look more similar to each other, reducing discriminative power but increasing noise
  robustness); a smaller sigma sharpens it (more discriminative, more sensitive to exact birth/persistence
  coordinates and therefore to mesh noise).
- **Grid resolution / coordinate range.** Fixed at birth ∈ [0, 0.5], persistence ∈ [0, 0.25] here.
  Alternatives: a finer grid (more bins ⇒ more discriminative but higher-dimensional and noisier per
  bin), a coarser grid (fewer bins ⇒ smoother, more robust, less detailed), non-uniform/log-spaced bins
  that devote more resolution to the small-persistence region (where most "borderline real vs. noise"
  decisions live), or data-driven ranges fit to the actual database's diagram-point distribution instead
  of fixed absolute numbers.
- **Weighting function `w(p)`.** This codebase weights each diagram point's contribution by its
  persistence (bigger, more prominent features contribute more). Adams et al.'s paper itself discusses
  alternative weighting functions — e.g. a function that ramps linearly from 0 at `p = 0` up to 1 at some
  cutoff and stays flat at 1 above it (so extremely persistent features don't dominate *arbitrarily*
  more than moderately persistent ones), or a weighting proportional to `p^2` (more aggressive
  suppression of near-diagonal/noise points), or an arctan-type saturating weight.
- **`p_max` clamp.** Fixed at `0.1` here (any persistence above this is clamped down before plotting,
  so one extremely long-lived feature can't blow out the whole image's scale). Alternatives: a higher or
  lower clamp, or a smooth saturating transform (e.g. `tanh(p / p0)`) instead of a hard clamp, avoiding
  the discontinuity a hard clamp introduces right at `p = p_max`.
- **Which homology dimensions / variants to include.** Currently `PD0`, `PD1`, `Ext1`. Alternatives:
  add **H2** (persistent cavities/voids — a prominence-aware generalization of T1's binary cavity count,
  capturing *how big/deep* a sealed void is, not just whether it exists); add **Ext0** (extended
  0-dimensional persistence, the dual essential-component analogue of Ext1); or drop `PD0` on the
  reasoning that connected-component information is already well covered by T1's body count, freeing
  dimensions for a richer H1/H2 treatment.
- **Filtration function.** The description above uses height/sublevel-set as the illustrative example
  ("slowly raising the water level"), but the actual scalar field swept need not be height. Alternatives:
  **distance-to-centroid** (a radial filtration — captures features structured around the object's
  center, at the cost of needing a well-defined center, which runs into the same isotropic-shape
  axis-ambiguity problem noted elsewhere in this codebase for CRS-R/CRS-A/PHD's own axis-dependent
  blocks); a **curvature-based filtration** (sweeps by how sharply curved the surface is, which would
  make persistence track feature *sharpness* — useful for CAD parts where fillets, edges and chamfers are
  the meaningful "shape" rather than raw extent); a **geodesic-distance-from-a-source-point** filtration;
  or a **heat-kernel/diffusion** filtration (smoother, less sensitive to a single reference point or
  direction than a plain height sweep).

### 4. How it works (pipeline)

1. **Filtration (the "rising water level").** Pick a scalar function defined over the mesh's vertices
   (e.g. height along some axis) and sweep a threshold from its lowest to its highest value. At each
   threshold `t`, keep only the **sublevel set** — the part of the mesh where the scalar function is
   `≤ t` — exactly like slowly flooding a landscape and watching which parts of the terrain are still
   above the waterline.
2. **Track topological events as the threshold rises.** As the kept region grows:
   - A new disconnected piece appearing (an "island" emerging from the water) is the **birth** of a
     connected-component (`H0`) feature.
   - Two separate pieces merging into one (two islands joined by rising water covering the saddle
     between them) is the **death** of the younger of the two components.
   - A loop/handle closing up for the first time (water surrounding and isolating a "lake," or a handle's
     hole becoming topologically sealed as flooded terrain wraps all the way around it) is the **birth**
     of a loop (`H1`) feature.
   - That loop later disappearing — getting completely filled/submerged — is its **death**.
3. **Persistence diagram.** Collect every (birth, death) pair recorded during the full sweep into a
   scatter of points in the plane. **Persistence** `p = death − birth` for each point measures how long
   that feature survived the sweep, i.e. how prominent/structurally real it is (points near the diagonal,
   `p ≈ 0`, are short-lived — likely noise or minor surface detail; points far from the diagonal are
   long-lived, large-scale, "real" shape features).
4. **Three variants capture different phenomena, computed separately:**
   - **PD0** — the *ordinary* 0-dimensional persistence diagram: purely component-birth/merge events
     (islands appearing and joining).
   - **PD1** — *ordinary* 1-dimensional persistence **plus relative 1-dimensional homology**. Plain
     ordinary persistence only sees a loop if it both forms *and* later gets filled in before the
     filtration ends; "relative" homology (computed relative to the filtration's end state rather than
     in isolation) recovers additional loop-type classes that a purely ordinary sweep would miss or
     mis-time, giving a fuller account of every loop-like feature, not just the subset that happens to
     die cleanly within the sweep.
   - **Ext1** — *extended* 1-dimensional persistence. Some loops/handles are topologically **essential**:
     they never die under an ordinary one-directional sweep because they represent a genuine hole that
     persists all the way to the finished (fully-flooded) shape — e.g. the through-hole of a true torus/
     handle, closely related to what T1's genus is counting. Ordinary persistence has no death event to
     pair these with, so it would normally discard them entirely. Extended persistence (via the
     up-then-down sweep construction from Cohen-Steiner, Edelsbrunner & Harer, source 2 above) continues
     the sweep past the top and back down through the *relative* complex, giving every essential loop a
     proper, well-defined (birth, death) pair instead of silently dropping it. Having all three variants
     side by side means PHD sees (a) blob-merging structure, (b) ordinary+relative loop structure, and
     (c) permanently-essential handle structure — three genuinely different topological phenomena that a
     single diagram type cannot represent all at once.
5. **Coordinate transform.** Re-express each diagram point as **(birth `b`, persistence `p = d − b`)**
   instead of (birth, death) — putting "how prominent is this feature" directly on one axis.
6. **Persistence image construction.** Build a fixed grid of `(x, y) = (birth, persistence)` sample
   locations spanning birth ∈ [0, 0.5] and persistence ∈ [0, 0.25] (any point whose persistence exceeds
   `p_max = 0.1` is clamped down to `0.1` first, so one unusually long-lived feature can't dominate the
   whole image's dynamic range). At every diagram point `(b, p)`, place a 2D Gaussian kernel of width
   `sigma = 0.05`, scaled by a weight `w(p)` that grows with persistence (so prominent features cast a
   taller, wider-reaching "blob" and near-zero-persistence points barely register), and sum the
   contributions of *every* diagram point at *every* grid location to get the smooth image:
   `I(x, y) = Σ_points w(p) · exp(−((x − b)² + (y − p)²) / (2·sigma²))`.
7. **Vectorization.** Each of PD0, PD1, Ext1 produces its own small image on this grid; each image's
   grid cells are flattened in a fixed order into histogram-like dims and concatenated, together with 2
   extra scalar summary dims, giving the full `75 + 2 = 77`-dimensional output. Because these flattened
   grid values behave like a (non-negative) density/histogram, the Hellinger metric (square-root the
   bins, then compare like any other histogram block in this project's eq. 31 fusion) is used for the
   75 histogram-like dims, matching the convention used by every other histogram-bearing descriptor in
   this codebase (D1, D2, triangle, D4, DAD, curvature, CRS-R, MTS).

**Explicitly flagged — project's own empirical choices, not from a published formula.** The specific
numeric values `birth range = [0, 0.5]`, `persistence range = [0, 0.25]`, `sigma = 0.05`, and
`p_max = 0.1` are stated in this project's own configuration/documentation as choices made for this
dataset/pipeline, **not** values drawn from Adams et al. or any other cited paper — those papers specify
*the method* (Gaussian-smoothed, persistence-weighted points on a grid; extended persistence for
essential classes) but leave the grid range, kernel bandwidth, and clamp value as free parameters to be
tuned per application. This is a genuine design gap in the published literature, intentionally filled in
by this project rather than inherited from any single source.

### 5. Plain-language symbol glossary

| Symbol | Full name | What it physically represents | Effect of changing it |
|---|---|---|---|
| filtration | — | The sweep of a threshold from low to high over a scalar function defined on the mesh (the "rising water level" over the landscape) | A different scalar function (height vs. curvature vs. distance-to-centroid) changes *which* topological events get tracked and emphasized |
| sublevel set | — | The part of the mesh at or below the current threshold — the "land still above/below the current waterline" | N/A — this is the mechanism of the sweep itself, not a tunable value |
| birth `b` | birth threshold | The threshold value at which a topological feature (a component or a loop) first appears | A feature's birth coordinate locates *where in the sweep* (e.g. how "low down" on the shape) that feature sits |
| death `d` | death threshold | The threshold value at which that feature disappears (merges into another component, or gets filled in) | N/A — combined with birth it defines persistence |
| persistence `p = d − b` | persistence | How long a feature survived the sweep — a direct measure of how prominent/structurally real that feature is, versus how likely it is to be noise | Clamping or re-scaling `p` changes how much weight prominent-vs-marginal features get in the final image |
| persistence diagram | — | The full scatter of (birth, death) points, one per topological feature found during the sweep | This is the raw, variable-size output that still needs to be turned into a fixed-size vector (step 6 above) |
| `H0`, `H1` (Betti-number dimensions) | 0th / 1st homology | `H0` = connected components (separate blobs); `H1` = independent loops/handles | Including/excluding a dimension decides whether component-merging or loop/handle structure (or both) shows up in the descriptor |
| essential class | — | A topological loop/handle that never dies under an ordinary one-directional sweep because it genuinely persists to the fully-formed shape (a true through-hole) | Without extended persistence, these would be silently discarded — `Ext1` exists specifically to keep them |
| Gaussian kernel, `sigma` | kernel bandwidth | The "fuzziness radius" of the blob drawn at each diagram point — how far its influence spreads across nearby grid cells | Larger sigma = smoother/blurrier image (more noise-tolerant, less discriminative); smaller sigma = sharper image (more discriminative, more sensitive to small coordinate shifts) |
| weight `w(p)` | persistence weighting function | How strongly a diagram point's blob is scaled by its own persistence before being added to the image | Choosing a steeper/flatter weighting curve changes how much more a very prominent feature counts versus a moderately prominent one |
| `p_max` | persistence clamp | The ceiling value persistence is capped at before plotting, so one freak long-lived feature can't dominate the image's dynamic range | Raising it lets exceptionally persistent features stand out more; lowering it compresses all strongly-persistent features into looking similar |
| grid range (birth ∈ [0, 0.5], persistence ∈ [0, 0.25]) | image extent | The fixed rectangular window of (birth, persistence) space that gets sampled into the image | A narrower/wider range changes which part of feature-space the image actually "looks at"; points outside the range simply fall off the edge of the image and stop contributing detail there |
| `I(x, y)` | persistence image | The final smooth 2D function (evaluated on the grid) summing every diagram point's weighted Gaussian contribution | This is what gets flattened into the vector's histogram-like dims |
| PD0 | ordinary 0-dim persistence diagram | Connected-component birth/merge events only | Captures "how many blobs form and join, and when" |
| PD1 | ordinary + relative 1-dim persistence diagram | Loop/handle birth/death events, including loop classes that ordinary persistence alone would mis-time or miss | Captures "how many loops form and later close up, including edge cases ordinary persistence handles awkwardly" |
| Ext1 | extended 1-dim persistence diagram | Permanently essential loops/handles (true through-holes that never die in an ordinary sweep) | Captures the handle/through-hole structure most closely related to T1's genus, but with a prominence value attached instead of a bare count |
| Hellinger metric | — | A similarity measure for histogram-like vectors (compare square-rooted bin values) | Matches the convention used for every other histogram block in this project's fusion scheme; changing it would require re-deriving the fusion math for this block |

**Why three variants, in one sentence each.** `PD0` tells you how the shape's material is distributed
and clumps together as you sweep through it; `PD1` tells you about loops/handles in the fullest sense
ordinary persistence can offer (including awkward edge-case loops relative homology recovers); `Ext1`
specifically rescues the "a true through-hole never dies" case that would otherwise vanish from the
descriptor entirely — together they prevent persistent homology from silently losing exactly the kind of
feature (a genuine handle) that T1's genus count is built to detect, while additionally attaching a
continuous *prominence* value to it that T1 cannot express.

---

## Summary cross-reference

Both descriptors are purely topological, computed exactly (not sampled) on T/R/S/M-invariant inputs
(vertex/edge/face connectivity for T1; a mesh scalar field + its induced simplicial filtration for PHD),
and both exist to catch shape differences that none of the other 13 geometry/curvature-based descriptors
in this codebase can see. T1 gives a cheap, coarse, exact 4-number topological signature (bodies, total
genus, cavities, boundary loops); PHD gives a richer, multi-scale, 77-dimensional "fingerprint of feature
prominence" that subsumes and extends what T1 can express for loops/handles (via `Ext1`) and components
(via `PD0`), at substantially higher computational and conceptual cost. The project's own documentation
is explicit that PHD's specific numeric grid/kernel parameters (`[0,0.5]`, `[0,0.25]`, `sigma=0.05`,
`p_max=0.1`) are empirical choices made for this pipeline, not values taken from any cited paper — the
cited literature establishes the *method*, not these specific numbers.
