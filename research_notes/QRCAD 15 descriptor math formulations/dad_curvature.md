# DAD (Dihedral Angle Distribution) and Curvature Shape-Index/Curvedness: Mathematical Formulation, Literature Origin, and Design Space

Scope note: this file covers descriptors #8 (`dad`, `src/descriptors/dad_dihedral_angle.py`) and #9
(`curvature`, `src/descriptors/curvature_shape_index.py`) of the QRCAD 15-descriptor pipeline. Formulas
below are cross-checked against the actual source files, not just the PDF/prompt paraphrase, and any
discrepancy between the prompt's simplified formula and the shipped code is flagged explicitly.

---

## PART 1 — DAD: Dihedral Angle Distribution

### 1. WHY the formula was chosen

Mechanical/CAD parts are overwhelmingly built from flat, cylindrical, or other developable patches that
meet at sharp, nearly-exact edges — box corners, fillets, chamfers, bores, ribs, pockets. Freeform/organic
shapes (sampled animals, terrain, sculpted surfaces) almost never have this property: their surfaces bend
*gradually*. The angle between the two face normals meeting at a mesh edge — the **dihedral angle** — is
precisely the local quantity that tells you "how sharply, and in which rotational sense (bulging outward
or folding inward), does the surface crease right here." Measuring it at every edge and histogramming the
result over the whole mesh gives a part-level "fingerprint" of how much faceted/creased structure the part
has and what the mix of corner angles looks like (e.g. a box is dominated by a spike at 90°, a cylinder
has almost none, a gear has many creases at a shared angle). This is exactly the signal CAD feature-
recognition and segmentation algorithms already use (dihedral-angle thresholding to find feature
boundaries), repurposed here as a retrieval descriptor instead of a segmentation rule.

It is also a "free" invariance: because it only depends on the two adjacent face unit normals (a ratio of
vectors with no absolute position, scale, or orientation baked in — only intrinsic to the two faces), it is
automatically translation/rotation/scale/reflection invariant once the length/area terms are ratio-
normalized. That fits the project's requirement (CLAUDE.md) that every descriptor block be space-invariant.

The two scalar dims (`Lambda`, `H`) exist because a histogram alone answers "what *shape* is the angle
distribution" but discards two useful single-number summaries that the histogram's bin boundaries and
Hellinger metric do not expose directly: how much total sharp-edge material the part has (`Lambda`,
scale-normalized by `sqrt(area)`), and whether the part's edges net out convex (bulging, like a sphere or
boss) or concave (netting inward, like a part dominated by pockets/cavities) — `H`, the length-weighted,
area-normalized sum of signed bending, which is a discrete surface-integral analogue of total mean
curvature (mean curvature of a piecewise-planar mesh is a measure concentrated entirely on its edges,
weighted by edge length times the fold angle — this is the discrete-differential-geometry fact the `H`
formula is built on).

### 2. SOURCES (exactly 3)

1. **Li, H.S., Sun, L., Wu, X.Q., Cai, Q., Du, J.P. (2017). "Non-rigid 3D shape retrieval based on inner
   dihedral angle histogram." Journal of Computer-Aided Design & Computer Graphics.**
   Publisher page (official, open-access CAS journal — free PDF download button on the article page):
   https://www.jcad.cn/en/article/id/59d1932e-c0dc-4870-b010-91947bd7650f
   This is the most directly on-topic paper found: it proposes a dihedral-angle-histogram feature
   descriptor explicitly to capture concave/convex surface structure for 3D shape retrieval — the same
   core idea (histogram of signed fold angles) used in this codebase's DAD block. Citation details (title,
   full author list, venue, year) were independently confirmed via a citing paper's bibliography on
   ResearchGate: https://www.researchgate.net/publication/339093428_Research_on_3D_CAD_Model_Retrieval_Algorithm_Based_on_Global_and_Local_Similarity
   (free ResearchGate page; lists the Li et al. reference verbatim). Note: the jcad.cn article page itself
   returned a bot/CAPTCHA wall to automated fetch during this research, so the free-PDF claim rests on the
   journal's own "open access, CAS-published" policy plus the ResearchGate secondary confirmation, not on
   a verified direct download in this session — flagged as a minor access gap below.

2. **Zakani, F.R., Bouksim, M., Arhid, K., Gadi, T. et al. (2026). "A New Approach for 3D Shape Retrieval
   Based on an Explainable Boosting Classifier." International Journal of Advanced Computer Science and
   Applications (IJACSA), DOI 10.14569/IJACSA.2026.0170549.**
   Free full-text PDF via ResearchGate:
   https://www.researchgate.net/publication/406082577_A_New_Approach_for_3D_Shape_Retrieval_Based_on_an_Explainable_Boosting_Classifier/fulltext/6a22fd696824f455fa58538a/A-New-Approach-for-3D-Shape-Retrieval-Based-on-an-Explainable-Boosting-Classifier.pdf
   IJACSA is itself a fully open-access journal (The Science and Information Organization), so the PDF is
   also freely downloadable from the publisher directly. This paper explicitly lists the dihedral angle
   `θ` between adjacent face normals as one of the engineered geometric features feeding its 3D shape
   retrieval classifier — direct evidence that dihedral-angle features remain an active, current (2026)
   component of 3D shape-retrieval pipelines, not just a historical one.

3. **Fu, R., Zhang, Y., Yang, J., Sun, J., Zhang, F., Lai, Y.-K., Gao, L. (2024). "ROSA-Net: Rotation-Robust
   Structure-Aware Network for Fine-grained 3D Shape Retrieval."**
   Free PDF via Cardiff University's ORCA open-access repository (Lai is Cardiff-affiliated):
   https://orca.cardiff.ac.uk/id/eprint/169482/1/ROSA-Net.pdf
   This paper encodes each mesh edge's **edge length and dihedral angle** as the raw rotation-invariant,
   scale-sensitive geometric feature fed into a variational-autoencoder-based shape descriptor
   ("PartVAE") for fine-grained 3D object retrieval — confirming, in a learned-descriptor context, the
   same intuition this codebase uses in a training-free context: dihedral angle (paired with edge length)
   is a sufficient, pose-invariant primitive for discriminating fine shape structure.

### 3. WHAT CAN BE CHANGED (design-space menu)

- **Binning kernel — hard vs. soft/linear**: the codebase deliberately uses *soft* (linear-interpolation)
  binning (`soft_hellinger_hist`), splitting each edge's angle mass between its two nearest bin centers in
  proportion to proximity. The alternative — hard (nearest-bin, one-hot) binning — is simpler and what most
  textbook shape-distribution descriptors use, but was rejected here because it is unstable exactly at
  angles that CAD parts land on constantly (90°, which with 36 bins of 10° each sits exactly on a bin
  boundary): a tiny numerical rotation/rounding can flip the edge into the neighboring bin, which the
  project measured as an 11% change in the whole feature vector for a rotated box under hard binning.
- **Number of bins**: currently 36 (10° each) over the sharp-edge range (crease edges only, `|θ−π| >
  τ=20°`). Fewer bins (e.g. 16–18) would be more robust to noise but blur together distinct common CAD
  angles (45°, 90°, 120°); more bins (e.g. 72, 5° each) would resolve near-duplicate angles better but
  increase variance and sampling/meshing noise sensitivity.
- **Sharp-edge threshold `τ`**: currently 20° (edges with fold angle within 20° of flat, i.e. 160°–200° in
  the `θ=π+σ·angle` convention, are excluded from the histogram entirely, not binned near the flat center).
  A smaller `τ` would admit more near-flat but technically-creased edges (closer to a continuous dihedral
  histogram over *all* edges, closer to the literature's typical formulation); a larger `τ` would restrict
  the descriptor to only the most obviously "feature" edges, discarding mild curvature noise but risking
  missing gentle CAD fillets.
- **Weighting of histogram mass**: currently each crease edge contributes weight = its 3D edge length
  (so one long sharp edge counts more than many short jagged ones from mesh noise). Alternatives: unweighted
  edge count (pure topology, ignores physical size of each crease — more sensitive to mesh tessellation
  density); weight by the *face area* adjacent to the edge instead of edge length; weight by `length / D_diam`
  only (already implicit via the overall scale normalization elsewhere) vs. an edge-length-squared weighting
  to emphasize long creases even more.
- **Scalar summary statistics beyond `Lambda`/`H`**: currently `Lambda` = total length of sharp (crease)
  edges / `sqrt(area)` (a crease-*density* scalar, not literally a sum of angle deviations — see the "exact
  code" note under Section 4), and `H` = (1/2)·Σ over **all** edges of `(π−θ)·length / sqrt(area)` (signed,
  length-weighted, area-normalized total bending — a discrete mean-curvature integral). Plausible additions:
  skewness/kurtosis of the crease-angle distribution (captures whether creases cluster tightly around one
  angle, typical of a single repeated CAD feature, vs. spread out); entropy of the histogram (captures how
  "concentrated" vs. "diffuse" the crease-angle profile is — low entropy = few dominant angle families, as
  in most machined parts); counts (or weighted mass) at specific canonical CAD angles (45°, 90°, 120°,
  135°) as dedicated extra scalar dims, since these are the angles mechanical designers actually use; the
  maximum single-edge fold magnitude (captures the single sharpest feature, robust-max rather than sum).
- **Signed vs. unsigned treatment**: the convention here keeps the convex/concave sign (`σ_e`) inside the
  histogram's domain (0 to 2π, with π = flat), so convex and concave creases of the same magnitude occupy
  different, symmetric-around-π bins. An alternative is to fold the histogram in half and track only
  *unsigned* foldedness `|π−θ|` (one histogram over 0°–180° of "how sharp," discarding convex/concave
  identity) paired with a separate signed scalar (much like `H` already is) — this would halve the
  histogram's bin budget for the same angular resolution, trading away some discriminative power for a
  more compact vector.

### 4. HOW IT WORKS (pipeline, grounded in the shipped code)

1. **Raw geometric quantity extracted**: for every mesh edge shared by exactly two triangles (`trimesh`'s
   `face_adjacency`; edges shared by more than two faces, e.g. non-manifold geometry, are skipped), take the
   two adjacent triangles' unit face normals `n̂_i`, `n̂_j`. Compute the unsigned angle between them,
   `angle = arccos(n̂_i·n̂_j)`, and a sign `σ_e = sign((centroid_j − centroid_i)·n̂_i)` that tells you whether
   face j's centroid sits on the outward (+1, convex) or inward (−1, concave) side of face i's plane.
2. **Fold angle construction (eq. 17)**: `θ_e = π + σ_e · angle`. This maps a perfectly flat edge (normals
   identical, `angle=0`) to exactly `θ_e = π`; an outside/convex corner (e.g. the outer edge of a box) lands
   *below* π; an inside/concave corner (e.g. the inner edge of an L-bracket) lands *above* π. `θ_e` ranges
   over `[0, 2π]`.
3. **Exhaustive, not sampled**: every qualifying edge of the mesh contributes — there is no random
   sub-sampling for this descriptor, unlike most of the other 14 blocks. This matters because sharp edges
   are typically a small, information-dense subset of all mesh geometry (most of a CAD part's surface is
   flat/smooth, with the interesting signal concentrated on relatively few feature edges); sampling points
   instead of edges would likely miss or under-represent them.
4. **Crease filtering**: only edges whose fold departs from flat by more than `τ_deg = 20°` (i.e.
   `|θ_e − π| > 20°` in radians) are kept as "sharp" and go into the histogram; mildly bent (near-flat,
   low-poly-tessellation-noise) edges are dropped entirely rather than binned near the center. This is the
   same `τ_deg` threshold reused by the Curvature descriptor (see Part 2) to decide which surface points sit
   "next to a sharp edge" and should be skipped there — the two descriptors are designed to partition the
   mesh's second-order information between them (DAD gets the sharp/discrete part, Curvature gets the
   smooth/continuous part) rather than double-count it.
5. **Soft histogram binning**: the surviving crease angles, weighted by their 3D edge length, are
   distributed into 36 bins spanning `[0, 2π]` (10° per bin) using linear-interpolation ("soft") binning —
   each edge's angle contributes a fractional count to its two nearest bin centers, proportional to how
   close the angle sits to each center, rather than an all-or-nothing vote for one bin. This is the explicit
   "v2" engineering fix: with ordinary hard (nearest-bin) histogramming, an exact 90° crease — extremely
   common in CAD because 90° falls exactly on a bin edge with 36 bins of 10° — would nondeterministically
   flip whole-bin membership under the kind of sub-degree numerical noise introduced by float32 STL vertex
   quantization or a rigid rotation, which the project measured as an 11% change in the full descriptor
   vector purely from rotating a box. Soft binning makes the histogram's response to such a boundary-
   straddling angle continuous and stable instead.
6. **Hellinger/Bhattacharyya metric on the histogram part**: the 36-dim histogram is treated (per the
   project's block-transform, PDF eq. 31) as a left-as-is Hellinger-embedded vector, so comparing two such
   vectors by inner product approximates the Bhattacharyya coefficient between the two parts' crease-angle
   distributions — a similarity measure well-suited to comparing histograms/distributions rather than raw
   coordinates.
7. **Two scalar dims appended on top, exactly as implemented** (note: this is more precise than, and in one
   place slightly different from, the task's paraphrase, which described `Lambda` as "a sum of
   `|π−θ_e|`"): the code instead computes
   - `Λ (Lambda) = (Σ over sharp/crease edges of edge length) / sqrt(surface area)` — i.e. the *total
     physical length of sharp edges on the part*, scale-normalized by `sqrt(area)` (eq. 18) so a bigger copy
     of the same part doesn't automatically score a bigger `Λ`. This is a crease-*density* scalar: how much
     "edge-ness" the part has relative to its own size, large for highly faceted/machined parts, near zero
     for smooth/organic shapes.
   - `H = ½ · (Σ over **all** edges of `(π − θ_e) · length`) / sqrt(area)` — note this sum runs over every
     edge, not just the sharp/crease subset used for `Λ` and the histogram, so it also senses very mild,
     sub-threshold curvature trends across the whole part. Because `(π−θ_e)` is positive for convex edges
     and negative for concave ones, `H` nets out to positive for a part that is, on balance, convex/bulging
     (sphere-like, boss-like) and negative for one dominated by concave features (deep pockets, cavities) —
     a discrete surface integral of mean curvature (mean curvature on a piecewise-flat mesh lives entirely
     on the edges, each contributing its fold angle times its length), scale-normalized the same way as
     `Λ`.

### 5. PLAIN-LANGUAGE SYMBOL GLOSSARY

- **Edge `e`** — the line segment where exactly two flat triangle faces of the mesh meet. Physically: a
  potential "fold line" of the surface. Changing which edges count (e.g. including non-manifold edges
  shared by >2 faces) would change how much of a messy/non-watertight mesh gets measured at all.
- **Face normal `n̂_i`, `n̂_j`** — the unit arrow pointing straight out of each of the two triangles sharing
  edge `e`, perpendicular to that triangle's flat surface. Physically: which way each adjoining little flat
  panel is "facing." If the mesh's normals are inconsistently oriented (not all pointing outward), the
  convex/concave sign `σ_e` becomes meaningless — this is why the pipeline requires normals already fixed
  "outward" by preprocessing before DAD runs.
- **Dihedral/fold angle `θ_e`** — in plain terms: how much a flat sheet of paper would have to be bent, and
  in which direction, to go from lying flush with one face to lying flush with the other, at that edge.
  `θ_e = π` (180°) means the paper doesn't bend at all (the two faces are coplanar — a flat panel that just
  happens to be split into two triangles). Smaller `θ_e` (toward 0°) means an increasingly sharp *outward*
  (convex) fold, like the edge of a cardboard box. Larger `θ_e` (toward 360°) means an increasingly sharp
  *inward* (concave) fold, like the inside corner where two walls of a room meet. Making the mesh coarser
  (bigger triangles) tends to push measured fold angles toward more extreme, noisier values at genuine
  feature edges, since fine curved detail gets approximated by fewer, sharper facets.
- **Sign `σ_e`** — a simple +1/−1 flag recording which of the two directions (bulge-out vs. fold-in) the
  edge goes. Flipping it (a bug, or a mesh with backward normals) would silently swap every convex feature
  for a concave one and vice versa in the resulting histogram and in `H`'s sign.
- **Crease threshold `τ_deg` (20°)** — the cutoff, in degrees away from perfectly flat, that an edge must
  exceed to be treated as a genuine "sharp" feature at all (otherwise it's ignored as flat/noise). Lowering
  it admits gentler creases (more sensitive, noisier); raising it keeps only the most obviously sharp
  features (more robust, but could miss real but shallow CAD fillets/chamfers).
- **Soft (linear-interpolation) binning** — instead of each edge's angle "voting" entirely for the single
  nearest histogram bin, it splits its vote between the two nearest bins in proportion to how close it is to
  each bin's center. Gotcha this is specifically guarding against: an *exact* 90° crease (the single most
  common angle in machined/CAD parts) sits precisely on the boundary between two of the 36 bins; with hard
  (winner-take-all) binning, the tiniest numerical jitter (a rotation, a float32 rounding error) can flip
  which bin gets the vote, making the descriptor unstable for exactly the shapes it's meant to characterize
  well. Soft binning removes that instability by never fully committing to one side of a boundary.
- **Histogram bins (36, of 10° each)** — how finely the 0°–360° fold-angle range is sliced before counting.
  More bins = finer angular resolution but each bin gets less data (noisier); fewer bins = coarser but more
  stable per-bin statistics.
- **Edge length weighting** — each sharp edge contributes to the histogram, to `Λ`, and inside the sum for
  `H`, proportionally to its own physical length (in the part's own units, before the `sqrt(area)`
  normalization). A long sharp edge (e.g. the full seam around a lid) counts for more than a short jagged
  one (e.g. mesh-tessellation noise at a vertex), which is deliberate: it keeps the descriptor from being
  dominated by mesh-resolution artifacts rather than real design features.
- **`Λ` (Lambda, "total crease length")** — one number: how much sharp-edge material (relative to the
  part's own size) the whole part has. A part that is all right angles and ribs will have a large `Λ`; a
  smoothly rounded, nearly featureless blob will have a `Λ` near zero.
- **`H` ("net bending" / discrete mean curvature)** — one signed number: does the part net out convex
  (bulging outward overall, positive `H`) or concave (net inward, cavity-dominated, negative `H`), scaled so
  it doesn't just grow with the part's absolute size.
- **`sqrt(area)`** — the normalizer used to make `Λ` and `H` dimensionless/scale-invariant (so making the
  same part twice as big in every direction doesn't automatically change these two scalars).
- **Hellinger / Bhattacharyya metric** — the way two histograms (or histogram-shaped vectors) are compared:
  by treating each bin's (square-rooted) value as a coordinate and taking an inner product, which behaves
  like measuring the overlap between two probability distributions rather than their raw Euclidean
  difference — more forgiving of small shifts in where exactly the "mass" sits, and naturally bounded.

---

## PART 2 — Curvature: Shape Index + Curvedness

### 1. WHY the formula was chosen

The goal of this descriptor is different from DAD's: instead of finding discrete sharp *edges*, it wants to
characterize the *continuous, smooth* parts of the surface — at every sampled point, "what kind of local
shape is this patch of surface, and how strongly curved is it." A single point on a surface can locally
look like a dome (sphere-like bump), a ridge (cylinder-like, curves one way but is flat the other), a saddle
(curves up one way, down the other — like a Pringle chip or the middle of a horse saddle), a flat plane, a
groove (cylinder-like but concave), or a pit (dome-like but concave/dented in). This six-way (plus
continuum) classification of local shape *type* is a different axis of information than "how sharply curved
is it" (a huge gentle dome and a tiny sharp dome are the same *type* but very different *magnitude*).
Keeping these two axes (type vs. magnitude) as two separate, interpretable, bounded numbers — rather than
working directly with the raw pair of principal curvatures `(κ1, κ2)`, whose ratio/relationship is not
directly comparable across different absolute curvature scales — is exactly the design problem Koenderink
and van Doorn's shape index/curvedness decomposition was invented to solve, and it is reused here for the
same reason: it gives a shape-type histogram that is naturally bounded in `[-1, 1]` (clean for binning and
cross-mesh comparison) and a separate, independently normalized "how curved" scalar, so the retrieval
descriptor can distinguish, e.g., a part dominated by gentle fillets from one dominated by sharp fillets
even if both have a similar mix of convex/concave/saddle shape *types*.

### 2. SOURCES (exactly 3)

1. **Koenderink, J.J., van Doorn, A.J. (1992). "Surface shape and curvature scales." Image and Vision
   Computing, 10(8), 557–564.**
   This is the origin paper that defines both the "shape index" and "curvedness" exactly as used by the
   codebase (`SI = (2/π)·atan2(κ1+κ2, κ1−κ2)`, `CV = sqrt((κ1²+κ2²)/2)`).
   ScienceDirect (publisher, paywalled for the typeset version):
   https://www.sciencedirect.com/science/article/pii/026288569290076F
   Free full PDF mirrors (same paper, freely downloadable):
   https://forums.fast.ai/uploads/default/original/2X/a/a4ef2b9b5d71c83ff887680800b0b58feae42d35.pdf
   and https://www.academia.edu/70641745/Surface_shape_and_curvature_scales
   (Semantic Scholar's page, which links the same open PDF, is also useful for metadata:
   https://www.semanticscholar.org/paper/Surface-shape-and-curvature-scales-Koenderink-Doorn/a4ef2b9b5d71c83ff887680800b0b58feae42d35)

2. **Tang, S., Godil, A. (2012). "An evaluation of local shape descriptors for 3D shape retrieval." IS&T/SPIE
   Electronic Imaging 2012, Proc. SPIE Vol. 8290 ("Three-Dimensional Image Processing (3DIP) and Applications
   II"), paper 8290-22. DOI: 10.1117/12.912153.**
   Free PDF via arXiv (arXiv:1202.2368):
   https://arxiv.org/pdf/1202.2368
   This paper systematically benchmarks local 3D shape descriptors, explicitly including **shape index and
   curvedness**, on the SHREC 2011 non-rigid watertight mesh retrieval dataset using a bag-of-words
   pipeline — direct evidence, from an empirical retrieval-benchmark paper (not just the original
   differential-geometry paper), that the shape-index/curvedness pair is used and evaluated specifically as
   a *3D shape-retrieval* descriptor, which is this codebase's actual use case.

3. **Matsuyama, K., Shimizu, T., Kato, T. (2023). "Systematic Classification of Curvature and Feature
   Descriptor of 3D Shape and Its Application to 'Complexity' Quantification Methods." Entropy, 25(4), 624.
   DOI: 10.3390/e25040624.**
   Free PDF (Entropy/MDPI is a fully open-access journal) via PubMed Central:
   https://pmc.ncbi.nlm.nih.gov/articles/PMC10137503/
   (also directly from the publisher at mdpi.com, same open-access article). This recent (2023) paper
   systematically classifies curvature-based feature descriptors — including Gaussian curvature, mean
   curvature, Casorati curvature, and the **shape index** — and studies how they can be used to quantify
   geometric "complexity" of 3D shapes, situating the shape-index-based approach used here within the
   broader modern landscape of curvature-based shape descriptors and their design trade-offs.

   *(Additional, non-counted context found during research: J.W.H. Tangelder & R.C. Veltkamp's widely-cited
   survey "A Survey of Content Based 3D Shape Retrieval Methods" explicitly discusses histograms of shape-
   index values computed over a mesh as a local-feature-based 3D retrieval method — free PDF:
   https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf — useful corroborating
   context but not counted as one of the 3 primary sources above.)*

### 3. WHAT CAN BE CHANGED (design-space menu)

- **Neighborhood radius**: currently `r = 0.02 · D_diam` (2% of the part's overall diameter), capped at
  `k_max = 30` nearest neighbors. A larger fraction would smooth over more local detail (good for noisy
  meshes, bad for small genuine features, which would get blurred into "flat"); a smaller fraction would
  resolve finer detail but become more sensitive to mesh-tessellation noise and to having too few sample
  points in the patch. An alternative to a fixed fraction of `D_diam`: an *adaptive* radius tied to local
  feature size (e.g. local sampling density, or the local edge length scale) rather than one global number
  for the whole part — this would behave better on parts that mix very large flat regions with very small
  filleted details, which a single global radius cannot serve well simultaneously.
- **k-NN cap (30)**: bounds compute cost and avoids over-smoothing on very dense samplings even when the
  radius is large. Removing the cap (pure radius-based neighbors) would make the patch fit use all nearby
  points, at higher cost and risk of degraded conditioning in dense regions; a pure k-NN approach (no radius
  at all, always exactly k nearest regardless of distance) would make the patch size adapt to local sampling
  density automatically but could pull in points much farther away than intended in sparsely sampled
  regions.
- **Flat threshold (`flat_eps = 0.1` on curvedness)**: currently an absolute cutoff — curvedness below 0.1
  (after the `sqrt(area/4π)` normalization that makes a unit sphere read as curvedness 1) is called "flat"
  and excluded from the 2D histogram, contributing only to the separate flat-share scalar. An alternative
  is a *relative*/percentile threshold computed per-mesh (e.g. "flat" = bottom x% of this mesh's own
  curvedness distribution) instead of one fixed absolute number shared across all parts regardless of their
  overall curvature profile.
- **Sharp-edge/crease exclusion threshold (`tau_deg = 20°`)**: points whose patch contains a neighbor more
  than 20° away in normal direction are treated as "near a sharp edge" and skipped entirely from the
  curvature descriptor (handed off to DAD instead). Changing this threshold shifts the division of labor
  between DAD and Curvature: a smaller `tau_deg` pushes more borderline points toward being "skipped as
  near an edge" (DAD's territory), a larger one lets Curvature attempt a (less reliable) curvature fit
  closer to real creases.
- **Thin-wall backface exclusion cosine (`BACKFACE_COS = -0.5`, i.e. >120° normal divergence)**: this is the
  deliberate v2 fix that drops a candidate neighbor whose normal is more than 120° away from the center
  point's normal, specifically so that a thin wall's opposite-facing surface (which can fall inside the
  Euclidean search radius even though it is not locally continuous with the center point) does not corrupt
  the patch fit. The threshold itself (-0.5 / 120°) could be tuned looser or tighter. A more fundamentally
  different alternative fix to the *same* underlying bug is to switch from a pure Euclidean-ball neighbor
  search to a **geodesic-distance-based** neighbor search (walking along the surface rather than through
  3D space) — this would correctly exclude the far side of a thin wall without needing an ad hoc normal-
  angle cutoff at all, at the cost of being significantly more expensive to compute (requires something like
  a local geodesic/graph-distance computation instead of a simple k-d tree query).
- **Curvature estimator**: the code currently uses local **quadric (osculating-paraboloid) least-squares
  fitting** — fitting `z = a·x² + b·xy + c·y² + d·x + e·y` in each point's own tangent frame and reading
  `κ1, κ2` off the quadratic (`a,b,c`) coefficients. Literature alternatives: the **normal-cycle** method
  (Cohen-Steiner & Morvan-style), which estimates curvature from the angle-weighted distribution of edge
  normals around a vertex without an explicit surface-patch fit, tends to be more robust to irregular/noisy
  triangulations but gives less smooth results on coarse meshes; **cubic (higher-order) polynomial patch
  fitting**, which adds third-order terms to the local fit and can better separate true curvature from
  noise at the cost of needing more neighbors/higher compute and being more sensitive to very small patches;
  and discrete-differential-geometry operators (e.g. cotangent-weighted discrete mean/Gaussian curvature at
  mesh vertices), which avoid an explicit local coordinate-frame fit altogether but require a reasonably
  regular, well-conditioned mesh connectivity to be accurate.
- **Log-bin range for curvedness (`[0.1, 100]`)**: explicitly called out in the code and docs as empirically
  chosen, not derived from a specific paper. Alternatives: auto-scaling the bin edges to each mesh's own
  observed curvedness range (percentile-based bins) rather than one fixed global range for every part
  regardless of its actual curvature scale; a different log base or a hybrid linear-near-flat / log-for-
  larger-values binning scheme to give extra resolution right above the flat threshold where many CAD parts
  cluster (gentle fillets).
- **Histogram granularity / structure**: currently a 12×8 joint 2D histogram over (shape index, log-
  curvedness), flattened to 96 dims. Alternatives: separate 1D histograms of shape index and of curvedness
  (loses the joint type×magnitude correlation, which is valuable — e.g. distinguishing "lots of sharp domes"
  from "lots of gentle domes" — but is cheaper and avoids the sparsity of a 2D grid); different (si_bins,
  cv_bins) splits trading resolution between the two axes; adding skewness/kurtosis of the shape-index
  distribution as extra scalar summaries on top of the single flat-share scalar currently used.

### 4. HOW IT WORKS (pipeline, grounded in the shipped code)

1. **Raw geometric quantity**: at each of 20,000 sampled surface points, a local patch of nearby points
   (within radius `r = 0.02·D_diam`, capped at the 30 nearest) is fit with a local quadratic (Monge-patch)
   surface model, in a coordinate frame aligned to that point's own normal: `z = a·x² + b·xy + c·y²
   (+ d·x + e·y)`, where `z` is measured along the point's outward normal and `x,y` span the tangent plane.
   This is a least-squares fit (with a tiny ridge/regularization term added for numerical stability when
   neighbors are nearly collinear).
2. **Neighbor filtering before the fit (two deliberate exclusions)**:
   - *Thin-wall exclusion ("v2" fix, `BACKFACE_COS = -0.5`)*: any candidate neighbor whose normal is more
     than 120° away from the center point's own normal is dropped before the fit. Rationale: for a wall or
     plate thinner than the patch radius, the "other side" of the wall is geometrically close in 3D space
     (within the radius) but is not part of the same local surface patch — including it would make a flat
     thin plate's curvature fit see what looks like an extremely sharp fold (or, in the pre-v2 code, could
     leave too few usable neighbors and degrade to an empty/degenerate feature vector for that point). This
     exclusion happens *before* the crease check below, i.e. it is applied first to clean the neighbor set.
   - *Crease skip (shared `tau_deg = 20°` threshold with DAD)*: among the remaining (post-thin-wall-filter)
     neighbors, if any still has a normal more than 20° away from the center point's normal, the whole point
     is marked as sitting next to a sharp edge and is **skipped entirely** from the curvature computation
     (its DAD counterpart is expected to characterize that edge instead). Points left with fewer than
     `min_neighbors = 6` valid neighbors after filtering are also skipped (not enough data to fit a
     meaningful quadratic).
3. **Principal curvature extraction**: from the fitted coefficients `a, b, c`, the mean of the two principal
   curvatures is `mean = −(a+c)` and their half-difference is `rad = sqrt((a−c)² + b²)`, giving
   `κ1 = mean + rad` (larger/more "convex-leaning") and `κ2 = mean − rad` (smaller/more "concave-leaning"),
   with the sign convention that positive means the surface bulges outward along the normal (so a sphere's
   outward-facing patch gives positive `κ1, κ2`).
4. **Shape index (Koenderink's rescaling)**: `SI = (2/π)·atan2(κ1+κ2, κ1−κ2)`. This takes the *ratio*
   information in `(κ1, κ2)` (specifically, the angle of the vector `(κ1−κ2, κ1+κ2)`) and rescales it onto a
   fixed, bounded `[-1, 1]` range, completely independent of how large `κ1, κ2` actually are in absolute
   terms. `SI ≈ +1` is a dome/cup (`κ1 ≈ κ2 > 0`, bulging equally in every direction — sphere-like convex),
   `SI ≈ −1` is a pit (same but concave/dented in), `SI ≈ 0` is a perfect saddle (`κ1 > 0 > κ2` in balance —
   curving oppositely in two directions, like a Pringle chip), and values in between smoothly interpolate
   through ridge-like and groove-like (cylindrical) shapes. Because it's an `atan2`-based ratio, a huge
   gentle dome and a tiny sharp dome give the *same* `SI`.
5. **Curvedness (magnitude, separately, size-normalized by the whole mesh's own area)**: `CV =
   sqrt((κ1²+κ2²)/2) · sqrt(area / (4π))`. The first factor is the root-mean-square of the two principal
   curvatures — "how curved, period, regardless of type." The second factor, `sqrt(area/4π)`, is a whole-
   mesh normalizer: it is exactly the radius of a sphere whose surface area equals the mesh's total area, so
   multiplying by it makes a perfect sphere of *any* size read `CV = 1` everywhere on its surface — i.e. `CV`
   is deliberately *scale-free with respect to the whole object*, not just a raw inverse-length curvature
   value. (Note: the task's prompt framing gave the simpler textbook formula `CV = sqrt((κ1²+κ2²)/2)` without
   this area-normalization factor; the shipped code includes the `sqrt(area/4π)` term explicitly as part of
   making the descriptor scale-invariant, consistent with every other block in this pipeline being
   normalized by the part's own size.)
6. **Flat classification and the 2D histogram**: points with `CV < flat_eps = 0.1` are classified as "flat"
   and excluded from the main 2D histogram (their count instead rolls up into a single separate scalar, the
   flat-area *share* of all valid/curved-eligible points). The remaining "curved" points' `SI` (clipped to
   `[-1,1]`) and `log10(CV)` (clipped to `[log10(0.1), log10(100)]`, i.e. log-binned over the empirically
   chosen range `[0.1, 100]`) are jointly histogrammed into a 12×8 grid (12 shape-index bins × 8 log-
   curvedness bins), flattened to 96 numbers, and passed through the same Hellinger embedding used by DAD's
   histogram (so comparison again approximates a Bhattacharyya/distribution-overlap similarity). The
   remaining single scalar dimension (97th) is the flat-area share: what fraction of all curvature-eligible
   sample points on this mesh were classified as flat. Together these distinguish a part that is "mostly
   flat panels with a few sharp domes" from one that is "uniformly gently curved everywhere," which neither
   number alone could.

### 5. PLAIN-LANGUAGE SYMBOL GLOSSARY

- **Sampled point** — one of 20,000 points scattered over the mesh's surface where this descriptor is
  evaluated (not every vertex — a fixed-size random sample for speed/consistency across meshes of different
  resolutions). Using more samples would give a less noisy histogram at higher compute cost; fewer samples
  would be faster but noisier, especially for small/intricate parts.
- **Local patch / neighborhood** — the small cluster of nearby sampled points (within the radius, capped at
  30) used to estimate the surface's local bend at one point. Physically: "zoom in on a small disk of the
  surface around this point and see how it curves."
  Changing the radius changes how "zoomed in" that disk is — bigger radius = looking at a bigger, blurrier
  patch (it averages over more of the surface, so small sharp features get smoothed away and the method
  may also start to "see" an entirely different nearby surface, like the far side of a thin wall); smaller
  radius = looking at a tinier, more detailed patch (truer to fine features, but with fewer points to
  average over, and more easily thrown off by mesh noise).
- **Principal curvatures `κ1`, `κ2`** — the maximum and minimum amount the surface bends, measured in the
  two perpendicular directions where bending is most and least extreme at that point (for a cylinder, one
  direction is dead flat along the axis — curvature 0 — and the other wraps tightly around it — a large
  curvature; for a sphere, both directions bend equally). Physically: think of slicing the surface with a
  thin plane through the point in every possible direction and measuring how curved each slice is — `κ1`
  is the sharpest slice, `κ2` the flattest.
- **Shape index `SI`** — a single number in `[-1, 1]` that answers "what *kind* of local bump is this,"
  completely separate from how big or sharp it is: `+1` = dome/sphere bump (bulges out evenly in all
  directions), `0` = saddle (bends up one way, down the other, like a horse saddle or a Pringle chip),
  `-1` = pit/dent (sinks in evenly in all directions), with ridges, cylinders, and grooves filling in the
  values in between. Changing nothing about `SI` itself is possible — it's a derived, bounded quantity — but
  choosing a different curvature *estimator* upstream (quadric fit vs. normal-cycle vs. cubic fit) changes
  how accurately/robustly `κ1, κ2`, and therefore `SI`, are measured on a noisy or coarse mesh.
- **Curvedness `CV`** — a single non-negative number that answers "how strongly curved is this point,
  *regardless* of what type of bump it is" — a huge gentle dome and a tiny sharp pit can have the same `SI`-
  defining shape family but very different `CV`. Normalized here so that a perfect sphere, of any size,
  always reads `CV ≈ 1` everywhere on its surface.
- **Flat threshold (`flat_eps = 0.1`)** — the cutoff below which a point's curvedness is considered
  negligible/"flat" and is routed to the separate flat-share scalar instead of the main histogram. Gotcha:
  with a fixed `0.02·D_diam` patch radius, any genuinely flat facet of the mesh that happens to be *wider*
  than the patch radius will correctly read as flat — but so will any facet that is simply *coarser* than
  the sampling/patch radius even if the underlying real-world surface is actually gently curved (the patch
  radius is too small to "see" the curvature of a very low-poly mesh region). So "reads as flat" conflates
  "truly flat" with "too coarsely meshed to resolve the curvature present."
- **Sharp-edge threshold (`tau_deg = 20°`)** — shared with DAD: if a point's own neighborhood still contains
  a neighbor whose normal differs by more than this after thin-wall filtering, the point is judged to be
  sitting right next to a genuine crease and is skipped here (left for DAD to characterize instead), rather
  than letting the quadric-fit machinery try (and likely fail) to model a sharp fold as a smooth curve.
- **Thin-wall backface exclusion (`BACKFACE_COS = -0.5`, i.e. neighbor normal more than 120° opposed)** —
  the deliberate v2 fix: before anything else, drop any candidate neighbor that faces more than 120° away
  from the center point. Gotcha this exists to prevent: on a thin wall (say a 2 mm plate), a point on the
  front face and the geometrically nearby point directly behind it on the back face are close together in
  3D space (within the patch radius) but belong to two different, nearly-opposite-facing surfaces — without
  this exclusion, the curvature fit would effectively try to fit a single smooth surface through *both*
  faces of the wall, which looks like an impossibly sharp fold (or, before this v2 fix was added, could
  leave the point with no usable, consistent neighbor set at all, producing an empty/degenerate feature
  instead of a correct "flat" reading).
- **`min_neighbors = 6`** — the fewest usable (post-filtering) neighbors required to even attempt a
  curvature fit at a point; below this, the point is skipped (not enough information to reliably estimate
  two principal curvatures from a 5-parameter quadratic fit).
- **2D histogram (12 shape-index bins × 8 log-curvedness bins = 96 dims)** — jointly tabulates, across all
  valid curved sample points, how much of the surface falls into each (shape-type, curvature-strength)
  combination. The joint (rather than two separate 1D) histogram preserves information like "this part has
  lots of *sharp* domes but only *gentle* saddles," which two independent histograms would lose.
- **Flat-area share (the 97th/last scalar)** — one number: what fraction of all curvature-eligible sample
  points on the whole mesh were classified as flat rather than curved. A flat plate scores near 1; a fully
  rounded/organic shape scores near 0.

---

## Cross-descriptor note (useful context for both)

Both DAD and Curvature share the exact same `tau_deg = 20°` sharp-edge threshold constant by deliberate
design: it is the dividing line the pipeline uses to decide whether a given piece of local surface geometry
is "edge-like" (handed to DAD, which measures discrete fold angles exactly) or "smooth-like" (handed to
Curvature, which fits a continuous local quadratic surface). This avoids both double-counting the same
geometric feature in two different descriptor blocks and under-counting it in neither (a point that would
produce a meaningless, unstable curvature fit right at a crease is excluded from Curvature and left entirely
to DAD, which is built to handle exactly that case robustly).

## Gaps / access caveats

- The Li et al. (2017) "Inner Dihedral Angle Histogram" paper's own publisher page (jcad.cn) returned an
  automated-access CAPTCHA during this research session, so its free-PDF-download status could not be
  directly confirmed by fetching the page; the citation details were instead cross-confirmed via a
  secondary ResearchGate source that quotes the full reference. If a fully verified, directly-downloadable
  copy is required, this is worth a manual check.
- The exact curvature estimator cited in the "WHAT CAN BE CHANGED" alternatives (normal-cycle, cubic
  fitting) are described from general knowledge of the discrete-differential-geometry literature rather than
  from a specific additional paper fetched in this session — the Matsuyama et al. (2023) Entropy paper
  surveys several curvature definitions (Gaussian, mean, Casorati, shape index) but was not independently
  checked in this session for whether it specifically compares quadric-fit vs. normal-cycle vs. cubic-fit
  *estimators* (as opposed to curvature *definitions*); flagging this distinction so the report-writer does
  not over-attribute the estimator-comparison framing to that specific source.
