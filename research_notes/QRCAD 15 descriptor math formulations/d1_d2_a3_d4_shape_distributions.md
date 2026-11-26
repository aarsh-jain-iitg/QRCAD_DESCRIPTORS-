# D1 / D2 / A3-D3 / D4 — the "Shape Distribution" Family

These four descriptors are the classic Osada-style **shape distributions**: instead of
measuring one number about a 3D shape, you measure a simple geometric quantity
(a distance, an angle, an area, a volume) on thousands of randomly sampled point
groups, and keep the whole *distribution* of those measurements as a histogram. Two
shapes are compared by comparing histograms, not single numbers. This file covers
D1 (point-to-centroid distance), D2 (point-to-point distance), A3/D3 (triangle
angle + area), and D4 (tetrahedron volume), exactly as implemented in this
codebase (`src/descriptors/d1_radial_distance.py`, `d2_pairwise_distance.py`,
`triangle_a3_d3.py`, `d4_tetrahedron_volume.py`).

---

## D1 — Radial (centroid) distance distribution

### 1. Why this formula was chosen

The idea behind every "shape distribution" descriptor, D1 included, is that you don't
need to understand a shape's topology, parametrize its surface, or align it to a
canonical pose to compare it to another shape — you just need to turn the shape into
a *probability distribution of a simple measurement* and compare distributions
statistically. Osada et al.'s original motivating argument (SMI 2001 / TOG 2002) was
that prior 3D-matching methods required either a global parametrization of the
surface (hard for arbitrary meshes with holes, multiple components, or non-manifold
geometry) or exact pose alignment (expensive and ambiguous for near-symmetric parts).
A distribution built from randomly sampled points sidesteps both problems: it works
on any mesh you can sample points from (even non-manifold, multi-body ones), and
because the measured quantity (here, distance to the centroid) is itself invariant
to rotation and reflection, you get rotation/reflection invariance "for free" without
ever computing a canonical orientation.

D1 specifically ("distance from a fixed point to a random surface point") was chosen
because the centroid is the cheapest, most natural "fixed point" every shape has
(no landmark detection needed), and the resulting histogram directly encodes how
mass/area is distributed radially — bulky, roughly-spherical parts give a tight,
peaked histogram; flat or elongated parts give a wide or multi-modal one. It is the
simplest of the shape functions Osada et al. define (A3, D1, D2, D3, D4) and acts as
a cheap, almost-free-to-compute companion to the pairwise-distance D2.

### 2. Sources

1. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2001). "Matching 3D Models
   with Shape Distributions." Proc. Shape Modeling International (SMI) 2001.**
   Free PDF: https://www.cs.princeton.edu/~funk/smi01.pdf (mirror:
   https://graphics.stanford.edu/courses/cs468-01-fall/Papers/osada_funkhouser_chazelle_dobkin.pdf).
   This is the paper that introduces D1 as one of five candidate "shape functions"
   and explains why distance-based distributions were chosen as shape signatures.
2. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2002). "Shape
   Distributions." ACM Transactions on Graphics, 21(4), 807–832.**
   Free PDF: https://www.cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf
   (ACM's own page also marks this "Free access": https://dl.acm.org/doi/10.1145/571647.571648).
   The extended journal version, with the fuller statistical justification for using
   histograms of a scalar shape function and the stated invariance properties.
3. **Li, B., Lu, Y., Godil, A., et al. (2013). "SHREC'13 Track: Large Scale
   Sketch-Based 3D Shape Retrieval." Eurographics Workshop on 3D Object Retrieval
   (3DOR) 2013.**
   Free PDF (NIST, government host): https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=913607.
   Used here because it defines and uses a centroid-distance descriptor
   (`C = dist(X − xc, Y − yc)`, their eq. 1) explicitly as one of the retrieval
   descriptors benchmarked, i.e. a direct downstream user of the D1 idea.

### 3. What can be changed

- **Reference point:** centroid (center of mass) is one choice; alternatives used in
  the literature include the bounding-box center, the medial-axis center, or (for
  CAD parts) a feature-specific point such as a bore axis or mounting-hole center.
  Changing it changes what "distance" measures — centroid distance is pose-free and
  cheap; a feature point adds semantic meaning but breaks generality across classes.
- **Number of sample points** (here n = 2×10⁴): more points reduce histogram noise
  (variance ∝ 1/n) but cost more compute; very thin/small features may need more
  points to be represented at all.
- **Sampling distribution over the surface:** uniform-by-area (standard, used here)
  vs. uniform-by-vertex (biases toward finely tessellated regions — a meshing
  artifact, not a shape property) vs. volumetric sampling (fills the interior, not
  just the surface — changes what the descriptor "sees" for hollow vs. solid parts).
- **Normalization constant:** dividing by `max_j(d_j)` (the sample's own maximum
  radius, used here) is one option; alternatives are dividing by the shape diameter
  D∅ (as D2/A3/D4 do here), by the RMS radius, or by the bounding-sphere radius.
  Max-of-sample is cheap but is itself a random variable (one outlier point changes
  the whole histogram's scale); diameter- or RMS-based normalization is more stable
  across repeated sampling of the same shape.
- **Number of histogram bins** (32 here): more bins = finer resolution but noisier
  per-bin counts and higher dimensionality; fewer bins = smoother but coarser.
- **Histogram comparison metric:** Hellinger/Bhattacharyya (used here, and in this
  codebase's shared inner-product convention) vs. Osada et al.'s original
  Minkowski/L_p-norm-on-the-CDF comparison, vs. chi-squared, vs. Earth Mover's
  Distance (which accounts for *how far apart* bins are, not just whether they
  match) — EMD is more forgiving of small shifts but much more expensive to compute
  for many pairs.
- **Weighting by local curvature or saliency:** instead of sampling uniformly,
  sampling could be biased toward high-curvature (feature-rich) regions to make the
  descriptor more sensitive to small but functionally important geometry — a known
  limitation of plain shape distributions (see Tangelder & Veltkamp, below, §3 under
  D2) is that two very different shapes can produce nearly identical D1/D2
  histograms.

### 4. How it works (pipeline)

1. **Raw geometric quantity:** Euclidean distance from each of n sampled surface
   points `p_i` to the shape's centroid `c`: `‖p_i − c‖`.
2. **Translation invariance:** achieved implicitly — the centroid moves with the
   shape, so the *distances* to it don't change if you translate the whole shape.
3. **Rotation/reflection invariance:** also implicit — a Euclidean distance between
   two points doesn't care about the orientation of the coordinate frame, and
   mirroring a shape doesn't change any point's distance to the centroid.
4. **Scale invariance:** enforced explicitly by normalizing: `d̂_i = ‖p_i − c‖ /
   max_j(d_j)`, dividing every point's centroid-distance by the single largest
   centroid-distance observed in the sample. This rescales all values into (0, 1]
   regardless of whether the part is measured in millimeters or meters.
5. **Aggregation into a histogram:** the n normalized distances `d̂_i` are binned
   into 32 equal-width bins spanning [0, 1]; each bin's count (normalized to a
   probability, i.e. counts divided by n) becomes one of the 32 output dimensions.
   All 32 output dimensions are histogram bins (there is no separate scalar part for
   D1, unlike D4).
6. **Post-processing / comparison:** because the output is a probability histogram,
   it is compared with a Hellinger/Bhattacharyya-style metric, which treats each bin
   value as `√(bin probability)` so that the inner product of two such vectors
   directly estimates how much the two distributions overlap (a value of 1 for
   identical histograms, 0 for histograms that share no mass). The codebase's block
   fusion formula treats all 32 of D1's dimensions as "histogram dims" (`n_hist =
   32`), so no z-scoring is applied to this descriptor — only L2-normalization and
   weighting.

### 5. Plain-language symbol glossary

| Symbol | Full name | What it physically is | What changes if you change it |
|---|---|---|---|
| `p_i` | sample point *i* | one of 20,000 points scattered evenly over the mesh's outer surface (not inside it) | More points = smoother, less noisy histogram but slower to compute; too few points and small features get missed entirely. |
| `c` | centroid | the "center of mass" of the sampled points — roughly, the average position, i.e. where the shape would balance if it had uniform density | Using a different reference point (bounding-box center, a specific hole/axis) changes what "far from center" means and may or may not stay rotation-invariant. |
| `‖p_i − c‖` | Euclidean (straight-line) distance | the physical distance, in the mesh's own units, from one sampled point to the centroid | This is the raw signal; everything else just rescales or counts it. |
| `d_i` | raw radial distance for point *i* | same thing as above, just named for use in the formula | — |
| `max_j(d_j)` | the largest radial distance in the whole sample | whichever single sampled point ends up farthest from the centroid (often a corner, tip, or protrusion) | This is the normalizer. If the sampling happens to miss the true farthest point (unlucky draw), the whole histogram's scale shifts slightly — a known noise source, which is why the codebase uses a large sample (20,000 points) to make this unlikely. |
| `d̂_i` | normalized radial distance | `d_i` divided by the sample's max, so it's always between 0 and 1 | This is what actually goes into the histogram; it is what makes the descriptor scale-invariant (same histogram whether the part is 1 cm or 1 m across). |
| 32 histogram bins | the output vector | 32 numbers, each saying "what fraction of sampled points had a normalized distance in this range" | More bins = finer detail about the radial shape but more numbers to compare and more sensitive to sampling noise per bin; this codebase fixes it at 32 for all histogram-type descriptors for consistency. |
| Hellinger / Bhattacharyya metric | the comparison rule | a way of comparing two histograms that is mathematically well-behaved for probability distributions (related to how much the two distributions "overlap") | Swapping to a different metric (e.g. chi-squared or Earth Mover's Distance) changes how forgiving the comparison is to small shifts in the histogram's shape, at a cost/benefit tradeoff in compute time and interpretability. |

**Gotchas / assumptions:** (a) the centroid is computed from the *sampled points*,
not from the mesh's exact analytic volume centroid, so it inherits whatever bias the
sampling has (uniform-by-area sampling gives an area-weighted centroid, which is the
intended behavior here, consistent with D2/A3/D4 also using area-weighted samples).
(b) Normalizing by the sample's own max (rather than a shape-level diameter D∅, as
the other three descriptors do) means D1's scale reference is itself a random
variable estimated from the same 20,000-point draw — this is a design choice specific
to D1 in this codebase, distinct from D2/A3/D4's use of the more stable, separately
estimated diameter D∅.

---

## D2 — Pairwise point-distance distribution

### 1. Why this formula was chosen

D2 is the best-known and (per Osada et al.'s own experiments) the single most
effective of the shape-distribution family for coarse shape discrimination. The
underlying idea is that the distribution of distances between *pairs* of randomly
chosen surface points captures a shape's overall "bulkiness" and proportions far more
richly than D1 does, because it implicitly samples relationships *across* the whole
surface rather than just relative to one center point — e.g., a thin plate, a sphere,
and a long thin rod of the same volume produce very different D2 histograms (the
plate and rod show many small intra-local-patch distances and a long tail of
diagonal distances; the sphere shows a tight unimodal distribution), whereas their
D1 histograms can look more similar. Because the quantity measured — a distance
between two points — is already translation-, rotation-, and reflection-invariant on
its own, D2 (like D1, A3, D4) achieves full rigid-body + mirror invariance without
needing to align poses, which was the central design goal of the whole shape-
distribution approach: avoid the expensive and brittle problem of finding a
canonical pose for an arbitrary 3D mesh.

### 2. Sources

1. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2001). "Matching 3D Models
   with Shape Distributions." SMI 2001.** Free PDF:
   https://www.cs.princeton.edu/~funk/smi01.pdf. This is the original source of D2
   ("distance between two random points on the surface") and the paper's own
   experiments found D2 to be the most discriminating of their five shape functions.
2. **Cheng, H.-C., et al. (2011). "Shape similarity measurement for 3D mechanical
   part using D2 shape distribution and negative feature decomposition." Computer-
   Aided Design, 43(3).**
   Free PDF (ResearchGate mirror):
   https://www.researchgate.net/publication/220594182_Shape_similarity_measurement_for_3D_mechanical_part_using_D2_shape_distribution_and_negative_feature_decomposition
   (ScienceDirect record, paywalled abstract only: https://www.sciencedirect.com/science/article/abs/pii/S0166361510001296).
   Directly relevant: this is a CAD/mechanical-part retrieval paper that uses D2 as
   its base descriptor and augments it with a "negative feature decomposition" to
   better discriminate mechanical parts that differ mainly in internal pockets/holes
   — exactly the retrieval problem this codebase targets.
3. **Li, Haisheng, et al. (2014). "An Area Weighted Surface Sampling Method for 3D
   Model Retrieval."**
   Free PDF (ResearchGate):
   https://www.researchgate.net/publication/288772730_An_Area_Weighted_Surface_Sampling_Method_for_3D_Model_Retrieval
   (also indexed via IEEE: https://ieeexplore.ieee.org/iel8/9970761/10851194/10851195.pdf).
   Directly relevant to the "what can be changed" section below: it studies how the
   *sampling strategy* feeding a D2-style pairwise-distance histogram affects
   retrieval accuracy, proposing area-weighted (rather than vertex-uniform) sampling
   — which is exactly the sampling convention this codebase already uses for D2.

### 3. What can be changed

- **Number of sampled points (n)** and **number of pairs (S):** this codebase draws
  n = 2×10⁴ points and S = 2×10⁵ pairs from them (so each point participates in ~20
  pairs on average). Increasing S reduces histogram noise but increases compute
  quadratically if pairs were drawn from all `n choose 2` combinations rather than a
  fixed random subsample (as done here).
- **Sampling strategy:** uniform-by-surface-area (used here and recommended by Li et
  al. above) vs. uniform-by-mesh-vertex (biased by tessellation density — a common
  pitfall for CAD meshes with uneven triangle sizes) vs. farthest-point / Poisson-
  disk sampling (more even coverage, fewer points needed for the same accuracy, but
  slower to compute than i.i.d. random sampling).
- **Normalization constant D∅:** "shape diameter," here the maximum pairwise
  distance (or a robust estimate of it) — alternatives include the bounding-box
  diagonal, the RMS radius ×2, or a percentile-based robust diameter (e.g. 99th
  percentile distance, to avoid one noisy outlier point dominating the scale, which
  the codebase's `scale_rule` config option already supports as `bbox_diagonal` vs
  `rms_radius`).
- **Binning:** linear/equal-width bins (used here, 32 bins) vs. the original Osada
  et al. choice of equal-area/equal-probability-mass bins (so that each bin,
  a-priori, is expected to receive the same number of samples for a "typical"
  shape) vs. log-spaced bins (useful if most distances cluster near zero, e.g. for
  shapes with fine surface detail plus one large body).
- **Metric:** Hellinger/Bhattacharyya (used here) vs. the Minkowski L_p-distance on
  cumulative distributions originally proposed by Osada et al., vs. chi-squared
  distance, vs. Earth Mover's Distance / Wasserstein distance (more robust to small
  bin-boundary shifts, more expensive to compute).
- **Weighting pairs by curvature/feature saliency:** as with D1, uniform random
  pairs treat every part of the surface equally; weighting toward high-curvature or
  edge regions could make D2 more sensitive to small functional features (e.g.
  small bosses, slots) that matter for CAD retrieval but get diluted in a purely
  area-weighted random sample on a large flat face.
- **Restricting pairs to a maximum/minimum separation** ("local D2") — sampling
  only nearby pairs captures local curvature/texture; sampling only far pairs
  captures gross elongation; the unrestricted version (used here) mixes both scales
  into one histogram.

### 4. How it works (pipeline)

1. **Raw geometric quantity:** for S = 2×10⁵ randomly chosen pairs `(i, j)` drawn
   from n = 2×10⁴ surface samples, the Euclidean distance `‖p_i − p_j‖` between the
   two points in the pair.
2. **Translation/rotation/reflection invariance:** automatic, because a distance
   between two points doesn't depend on where the shape sits, how it's turned, or
   whether it's mirrored.
3. **Scale invariance:** enforced by dividing by `D∅`, the shape's diameter (the
   largest pairwise distance across the whole shape, or a robust estimate of it —
   see config `scale_rule`): `d̂_ij = ‖p_i − p_j‖ / D∅`. This produces values in
   (0, 1], comparable across parts of any absolute size.
4. **Aggregation into a histogram:** the S normalized pairwise distances are binned
   into 32 equal-width bins over [0, 1]; the bin probabilities form all 32 output
   dimensions (there is no separate scalar part).
5. **Post-processing / comparison:** treated purely as a histogram (`n_hist = 32`),
   so it is L2-normalized, weighted by √w (its descriptor weight), and compared
   using the Hellinger/Bhattacharyya inner product (same convention as D1).

### 5. Plain-language symbol glossary

| Symbol | Full name | What it physically is | What changes if you change it |
|---|---|---|---|
| `p_i, p_j` | a pair of sample points | two of the 20,000 points scattered over the surface, picked at random (with repetition across different pairs) | Larger n gives a richer pool to draw pairs from, reducing the chance two "pairs" are really near-duplicates. |
| `‖p_i − p_j‖` | distance between the pair | the straight-line distance between the two points, in the mesh's native units (e.g. mm) | This is the raw measurement; shapes with many long "reach-across" distances (e.g. a long bracket) will show a longer tail here than compact shapes (e.g. a cube). |
| `S` | number of pairs sampled | how many (point, point) combinations are measured — 200,000 here | More pairs = smoother histogram, more compute; too few and the histogram becomes noisy / unreliable for comparison. |
| `D∅` (D-empty) | shape diameter | an estimate of the largest distance across the whole part — "how big is this thing overall" | Dividing by a bigger D∅ shrinks all the normalized distances; this is what makes the histogram the same whether the part is measured in millimeters or meters — but if D∅ is estimated badly (e.g. from a noisy outlier vertex) every distance in the histogram shifts together. |
| `d_ij` | raw pairwise distance | same as `‖p_i − p_j‖`, named for the formula | — |
| `d̂_ij` | normalized pairwise distance | the raw distance divided by D∅, always between 0 and 1 | This is what actually goes into the histogram. |
| 32 histogram bins | the output vector | 32 numbers, each the fraction of the 200,000 sampled pairs whose normalized distance fell in that bin's range | This is literally what the famous "D2 shape distribution" plot looks like (a bell-ish curve for a sphere, a bimodal curve for a dumbbell shape, etc.). |

**Gotchas / assumptions:** D2 is known (per the Tangelder & Veltkamp survey, see A3/D3
section below) to sometimes rate visually different shapes as similar, because very
different surfaces can produce coincidentally similar pairwise-distance histograms —
this is precisely why this codebase fuses D2 with 14 other descriptors rather than
relying on it alone. Also, because both points of a pair are drawn from the *same*
sample pool as D1's points, D1 and D2 are not statistically independent measurements
of the same shape, even though they capture different geometric information.

---

## A3/D3 — Triangle angle + area distribution

### 1. Why this formula was chosen

Where D1 and D2 use 1 or 2 random points, A3 and D3 step up to 3, because a single
triangle formed by three random surface points captures *shape* information that
pairwise distances alone cannot: an angle is scale-invariant on its own (no
normalization constant needed, unlike distances or areas), and together with the
triangle's area it tells you something about local versus global "spikiness" and
flatness that pure distance histograms miss. Osada et al. originally proposed A3
("measures the angle between 3 random points on the surface") specifically because
many shape classes are better separated by angular statistics than by distances —
e.g., two shapes of similar size and diameter can still have very different surface
"bumpiness," which shows up as different angle distributions (lots of near-0° and
near-180° angles for spiky/thin shapes, more uniform angles for round shapes) well
before it shows up in D1/D2. This codebase pairs A3 with a D3-like area term in the
same descriptor (rather than keeping them fully separate, as Osada's original five
functions do) because the angle and the area of the *same* sampled triangle are two
different projections of one random draw, so computing and histogramming both from
one sampled triangle is essentially "free" (no extra sampling cost) and gives two
complementary 32-bin histograms for the price of one triangle-sampling pass.

### 2. Sources

1. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2001/2002). "Matching 3D
   Models with Shape Distributions" (SMI 2001) / "Shape Distributions" (ACM TOG
   2002).** Free PDFs: https://www.cs.princeton.edu/~funk/smi01.pdf and
   https://www.cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf. Source of
   both A3 ("angle between three random points") and D3 ("square root of the area
   of the triangle between three random points, area-weighted sampling").
2. **Tangelder, J.W.H., Veltkamp, R.C. (2004/2008). "A Survey of Content Based 3D
   Shape Retrieval Methods."** (Proc. Shape Modeling International 2004; extended
   version in Multimedia Tools and Applications, 2008.)
   Free PDF: https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf.
   Discusses Ohbuchi et al.'s "Absolute Angle-Distance" (AAD) histogram, an explicit
   extension of the D2/A3 idea that combines a distance and an angle into one
   2-parameter histogram, and reports it outperforming plain D2 in their evaluation
   — direct literature support for combining angle and a second quantity (here,
   area) in one descriptor, as this codebase does.
3. **Zou, K.S., et al. (2011). "3D model retrieval approach by using fuzzy shape
   distributions." Scientific Research and Essays (Academic Journals), 6(?).**
   Free full-text PDF (open-access journal):
   https://academicjournals.org/journal/SRE/article-full-text-pdf/0AEE97839261.
   Relevant to "what can be changed": proposes replacing hard histogram bin edges
   (as used by this codebase and by Osada et al.) with fuzzy/soft bin membership for
   angle-distance-style shape distributions, directly addressing the bin-edge
   sensitivity issue noted below.

### 3. What can be changed

- **Which three-point statistic to keep:** this codebase keeps both the angle (A3)
  and the area (D3-like); Osada et al.'s original formulation treats A3 and D3 as
  two entirely separate descriptors, each with its own 1D histogram and weight in
  the overall match score. Keeping them paired (as here) assumes they should always
  be weighted together; keeping them separate allows the retrieval system to learn
  that, say, angle statistics matter more than area statistics for a given dataset.
  There's also a 4th option, D3's original strict definition (square root of area)
  vs. this codebase's own choice (unnormalized half-cross-product area), as explained
  in the glossary below.
- **Number of triples sampled (S = 2×10⁵ here)** and **pool size (n = 2×10⁴):**
  more triples → smoother histograms, especially important here since there are two
  36-dimensional histograms (well, 32+32) to fill from the same draws, doubling the
  effective "bins to fill" compared to D1/D2 for the same S.
  this doubles the effective need for samples compared to a single-histogram
  descriptor, since both the angle and area histograms are estimated from the same
  triples.
- **Sampling of the three points:** area-weighted uniform sampling of each of the 3
  points independently (used here, consistent with D1/D2) vs. Osada et al.'s
  specific recommendation for D3 to additionally weight the *triangle selection
  itself* by its own area (so bigger, "more representative" triangles are favored) —
  a second, nested area-weighting step this codebase does not apply.
- **Angle definition:** `atan2(‖u×w‖, u·w)` (used here, numerically stable, always
  returns the angle in [0, π] regardless of vector ordering) vs. the plain
  `arccos((u·w)/(‖u‖‖w‖))` form (mathematically equivalent but numerically unstable
  near 0° and 180°, and undefined for zero-length edges without extra guard code).
- **Which of the triangle's three angles to use:** A3 as defined picks *one*
  canonical angle per sampled triangle (here, the angle at the vertex where edges
  `u` and `w` meet); an alternative is to compute and histogram *all three* interior
  angles of each triangle (3× more angle samples per triangle sampled, but
  correlated with each other since they always sum to 180°).
- **Area normalization:** this codebase divides by `D∅²` (diameter squared, so the
  units work out to a dimensionless ratio) — alternatives include normalizing by the
  shape's total surface area, or by the mean/maximum triangle area observed in the
  same sample (self-normalizing, like D1's `max_j(d_j)` convention).
- **Binning and metric:** same options as D1/D2 above (bin count, equal-width vs.
  equal-probability-mass bins, hard vs. fuzzy bin edges — see Zou et al. above,
  Hellinger vs. chi-squared vs. EMD).

### 4. How it works (pipeline)

1. **Raw geometric quantities:** for S = 2×10⁵ randomly chosen triples of points
   drawn from the n = 2×10⁴ pool, form two edge vectors `u` and `w` of the triangle
   defined by the three points (e.g. `u = p2 − p1`, `w = p3 − p1`). From these:
   - the triangle's **interior angle** at the shared vertex:
     `θ = atan2(‖u × w‖, u · w)`
   - the triangle's (unnormalized) **area term**: `Â = ½‖u × w‖ / D∅²`
2. **Translation invariance:** both quantities depend only on edge *vectors*
   (differences between points), not absolute positions, so translating the whole
   shape changes nothing.
3. **Rotation/reflection invariance:** the cross-product magnitude `‖u×w‖` and dot
   product `u·w` are both unaffected by rotating the whole configuration; mirroring
   flips the sign of the cross product's *direction* but not its *magnitude*, and
   `atan2` here is applied to the magnitude of the cross product (not its signed
   component), so A3 is also mirror-invariant by construction — no handedness signal
   leaks through.
4. **Scale invariance:** the angle `θ` is already scale-invariant (angles don't
   change when you resize a shape uniformly) — no normalization needed. The area
   term is explicitly rescaled by dividing by `D∅²` (diameter squared, matching the
   fact that area scales as length²), giving a dimensionless `Â` comparable across
   parts of any size.
5. **Aggregation into histograms:** θ is binned into 32 bins spanning its natural
   range [0, π]; `Â` is binned into 32 bins spanning its observed range. These two
   32-dimensional histograms are concatenated into one 64-dimensional vector (32
   angle bins + 32 area bins).
6. **Post-processing / comparison:** both halves are histogram dims (`n_hist = 64`,
   the whole vector), so the full 64-D vector is treated as the Hellinger/
   Bhattacharyya-comparable "all-histogram" block in the codebase's fusion step — no
   z-scoring is applied anywhere in this descriptor.

### 5. Plain-language symbol glossary

| Symbol | Full name | What it physically is | What changes if you change it |
|---|---|---|---|
| triple of points | three randomly sampled surface points | three dots scattered on the mesh's surface, picked together to form one triangle | More triples sampled (S) → smoother, more reliable angle/area histograms; too few and rare angle/area values (e.g. very flat, near-180° triangles from nearly collinear points) get under-represented. |
| `u`, `w` | the triangle's two edge vectors | arrows pointing from one chosen corner of the sampled triangle to the other two corners | These are intermediate quantities — not directly output — used to compute both the angle and the area of the same triangle. |
| `u × w` (cross product) | the "turning" vector between the two edges | a vector perpendicular to the triangle, whose *length* equals twice the triangle's area and whose *direction* would indicate which way the triangle "faces" (handedness) — but only the length is used here | Using the cross product's length (not its signed direction) is exactly what makes both the angle and the area mirror-invariant; if a future version used the signed/directional part, mirror invariance would break. |
| `u · w` (dot product) | how much the two edges point the "same way" | a single number that's large and positive when the two edges point in similar directions (small angle), negative when they point in roughly opposite directions (wide angle near 180°) | Combined with the cross product length via `atan2`, this is what turns two edge vectors into one angle number. |
| `θ` (theta) | the triangle's interior angle (A3) | how "pointy" or "wide" the sampled triangle is at one of its corners, in radians (0 to π, i.e. 0° to 180°) | Small θ values mean the three sampled points formed a narrow, needle-like triangle (common on spiky or thin-ribbed shapes); θ near π/2 is common on more "regular" surfaces; the distribution's shape across many triangles is the actual descriptor. |
| `Â` (A-hat, the area term, "D3-like") | normalized triangle area | how big the sampled triangle is, relative to the whole shape's size | A shape with lots of large flat regions produces many large-area triangles (histogram mass toward higher bins); a shape with lots of fine detail/curvature produces smaller, more varied triangle areas from the same point spacing. |
| `D∅` | shape diameter | same meaning as in D2 — an estimate of the shape's overall size, used here squared because area scales with length² | A bad diameter estimate rescales the entire area histogram, same caveat as in D2. |
| 64-dim output (32+32) | concatenated angle + area histograms | the final descriptor: first 32 numbers describe the angle distribution, next 32 describe the area distribution | Splitting them into separately-weighted descriptors (as Osada et al.'s original A3 and D3 do) instead of concatenating them with one shared weight (as here) would let the retrieval system weight "shape spikiness" (angle) differently from "flat-patch size" (area). |

**Gotchas / assumptions:** `atan2(‖u×w‖, u·w)` always returns a value in [0, π]
regardless of how the three points are ordered or labeled, which is why it's
preferred over a plain arccos formula (which can produce NaN from floating-point
rounding when the angle is exactly 0 or π). The area term `Â` as implemented here is
*not* literally Osada's original D3 definition (which takes the *square root* of the
triangle's area, to make D3's units match D1/D2/D4's length-like units before
binning) — this codebase instead keeps the area itself (normalized by `D∅²`, a
length² quantity), a deliberate departure worth flagging explicitly if this
descriptor is ever compared numerically against literature D3 results.

---

## D4 — Tetrahedron volume distribution

### 1. Why this formula was chosen

D4 extends the same shape-distribution logic one step further: four randomly sampled
points define a tetrahedron, and its volume is the natural "next" simple geometric
measurement after distance (D1/D2) and angle/area (A3/D3) — Osada et al. list it as
their most information-rich (and most expensive to compute and interpret) shape
function, because volume integrates information about point spread in all three
spatial dimensions simultaneously, in a way that two or three points cannot. A
single random tetrahedron's volume reflects local "3-D spread" of the sampled
points: four points that happen to lie nearly on the same plane give a near-zero
volume; four points spread apart across a bulky 3-D region give a large volume. Over
many random draws, the *distribution* of these volumes differentiates shapes that
have similar surface area or diameter but different "fullness" (e.g. a thin shell
vs. a solid block of the same outer size will have noticeably different D4
histograms, because the shell's sampled points are much more likely to end up nearly
coplanar). This codebase additionally keeps the distribution's **skewness** (a
single extra number describing whether the volume distribution has a longer tail on
the small or large side) as a 33rd scalar dimension, capturing asymmetry information
that the 32-bin histogram alone compresses away.

Critically, **this codebase's D4 uses the unsigned volume `|V|`, by deliberate
design ("v2", per `CLAUDE.md`)**: this is a decision to make D4 blind to chirality/
handedness so it matches the mirror-invariance (M) requirement shared by all 15
descriptors in this pipeline — a signed-volume D4 would instead *add* a handedness
cue (useful only if the retrieval task cared about distinguishing a part from its
mirror image, which this CAD-retrieval use case does not).

### 2. Sources

1. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2001/2002). "Matching 3D
   Models with Shape Distributions" (SMI 2001) / "Shape Distributions" (ACM TOG
   2002).** Free PDFs: https://www.cs.princeton.edu/~funk/smi01.pdf and
   https://www.cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf. Original
   source of D4 ("measures the volume of the tetrahedron formed by four random
   points on the surface, and takes the cube root").
2. **Blomley, R., Weinmann, M., Leitloff, J., Jutzi, B. (2014). "Shape distribution
   features for point cloud analysis – a geometric histogram approach on multiple
   scales." ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial
   Information Sciences, II-3, 9–16.**
   Free PDF (open-access journal): https://isprs-annals.copernicus.org/articles/II-3/9/2014/
   (also: https://d-nb.info/1145337546/34). Directly discusses D4 (the cube root of
   tetrahedron volume between four random points) as one of the core shape-
   distribution features, and studies it at multiple neighborhood scales — relevant
   background for how D4 behaves at different sampling/locality scales.
3. **Wei, L., et al. (2006). "3D Shape Similarity Comparison Using Multi-level
   Spherical Moments." Computer-Aided Design & Applications (CAD Journal), 3(1-4),
   307–314.**
   Free PDF (open-access CAD journal): https://www.cad-journal.net/files/vol_3/CAD_3(1-4)_2006_307-314.pdf.
   Discusses Osada's five shape functions (A3, D1, D2, D3, D4) directly in a CAD
   shape-comparison context and proposes higher-order "spherical moment" features
   as a complementary statistic to the raw distribution — supporting evidence for
   adding higher statistical moments (like this codebase's skewness term) alongside
   a histogram.

### 3. What can be changed

- **Signed vs. unsigned volume:** this is the single most consequential design
  choice for D4. The raw determinant `det[p2−p1, p3−p1, p4−p1]` is *signed*: its
  sign flips under a mirror reflection (because reflection reverses orientation/
  "handedness" of the point ordering) but stays the same under any proper rotation.
  **This codebase deliberately takes the absolute value `|V|`** (unsigned), so that
  mirror-reflected copies of a part produce identical D4 histograms — required for
  this pipeline's stated T/R/S/M invariance goal. The alternative, a **signed**
  volume, would retain a (weak, only-detectable-in-aggregate) handedness/chirality
  cue — useful only for applications that must distinguish a part from its mirror
  image (e.g. left-hand vs. right-hand brackets), which breaks mirror invariance and
  is explicitly *not* wanted here.
- **Cube-root vs. no cube-root vs. other power:** Osada et al.'s original D4 takes
  the cube root of the raw volume before histogramming, to bring its units back down
  to a length-like scale comparable to D1/D2/D3 (volume scales as length³). This
  codebase follows that convention (`cuberoot(V / D∅³)`), but a different choice —
  e.g. histogramming `V` directly, or using `V^(1/2)` — would change how heavily
  large-volume outlier tetrahedra skew the histogram (cube root compresses large
  values much more than no transform at all).
- **Statistical moment kept alongside the histogram:** this codebase keeps
  **skewness** (3rd standardized moment, measuring tail asymmetry) as the 33rd
  dimension. Alternatives: kurtosis (4th moment, measuring tail "heaviness"/outlier
  propensity), variance/standard deviation (2nd moment, already implicitly visible
  in the histogram's spread but could be kept as an explicit scalar for z-scoring),
  or no extra moment at all (as D1/D2/A3-D3 do, which keep purely histogram vectors).
- **Number of quadruples sampled (S = 2×10⁵)** and **pool size (n = 2×10⁴):** same
  tradeoffs as the other descriptors — more quadruples reduce histogram and skewness-
  estimate noise at higher compute cost; D4 already samples the fewest *effective*
  independent volumes per compute unit of all four descriptors here, since 4-tuples
  from a fixed pool of 20,000 points are far less numerous combinatorially relative
  to S than pairs or triples are.
- **Normalization constant:** `D∅³` (diameter cubed, used here) vs. the shape's
  total enclosed volume (if known/computable) vs. bounding-box volume — diameter-
  based normalization (as used consistently across D2/A3/D4 here) is cheaper and
  more robust to small gaps/non-manifold defects than a true volume computation.
- **Binning and metric:** same options as the other three descriptors (equal-width
  vs. equal-probability bins, bin count, Hellinger vs. chi-squared vs. EMD).

### 4. How it works (pipeline)

1. **Raw geometric quantity:** for S = 2×10⁵ randomly chosen quadruples of points
   drawn from the n = 2×10⁴ pool, the (unsigned) volume of the tetrahedron they
   define: `V = (1/6)·|det[p2−p1, p3−p1, p4−p1]|`. The determinant of the 3×3
   matrix formed from three edge vectors (relative to the first point) measures the
   signed volume of the parallelepiped those three edges span; dividing by 6 converts
   that to the tetrahedron's volume, and the absolute value strips the sign
   (handedness) — this is the deliberate unsigned/mirror-invariant choice described
   above.
2. **Translation invariance:** guaranteed because the determinant is computed from
   *edge vectors* (`p2−p1` etc.), which don't change if the whole shape is shifted.
3. **Rotation invariance:** guaranteed because determinants of vectors transform
   predictably under rotation in a way that leaves the *volume magnitude* unchanged
   (rotation matrices have determinant +1).
4. **Reflection (mirror) invariance:** this is where the explicit `|·|` (absolute
   value) matters — a mirror reflection has determinant −1, which would flip the
   sign of the raw signed volume; taking the absolute value removes that sign,
   making `V` identical for a shape and its mirror image.
5. **Scale invariance:** enforced by normalizing: the histogrammed quantity is
   `∛(V / D∅³)` — the cube root of the volume divided by the diameter cubed — which
   rescales volumes (which scale as length³) back down to a length-like,
   dimensionless quantity comparable across parts of any absolute size.
6. **Aggregation into a histogram + scalar:** the S cube-rooted, normalized volumes
   are binned into 32 equal-width bins, forming the first 32 output dimensions.
   Separately, the **skewness** `γ₁` of the *raw* volume distribution (before
   binning) is computed as a single number and appended as the 33rd dimension.
7. **Post-processing / comparison:** the first 32 dims are histogram dims
   (`n_hist = 32` out of `dim = 33`), compared via Hellinger/Bhattacharyya like the
   other descriptors' histogram parts; the 33rd dimension (skewness) is a plain
   scalar, so in this codebase's block-transform fusion step it is z-scored against
   the database's mean/std for that dimension (not treated as a histogram bin) before
   being folded into the fused vector.

### 5. Plain-language symbol glossary

| Symbol | Full name | What it physically is | What changes if you change it |
|---|---|---|---|
| quadruple of points | four randomly sampled surface points | four dots on the mesh's surface, picked together to define one tetrahedron (a 4-cornered 3-D shape, like a pyramid with a triangular base) | More quadruples sampled (S) → smoother volume histogram and more reliable skewness estimate; too few and rare large/small volumes get under- or over-represented by chance. |
| `p1, p2, p3, p4` | the four sampled points | the four corners of one sampled tetrahedron | — |
| `det[...]` (determinant) | the determinant of the 3×3 matrix of edge vectors | a single number computed from the three edges `p2−p1, p3−p1, p4−p1` that measures (up to a sign and a factor of 6) how much 3-D space those three edges enclose together with the implied fourth point | If you kept this number's *sign* instead of discarding it (see `|...|` below), you would get a handedness/chirality signal — which this descriptor deliberately avoids. |
| `V` | tetrahedron volume | literally how much 3-D space the four-cornered shape (tetrahedron) occupies, in the mesh's cubic units (e.g. mm³) | Larger V means the four sampled points were spread far apart in all three dimensions — typical of "bulky," solid regions; near-zero V means the four points landed nearly in one flat plane — typical of thin shells, flat plates, or points that happened to cluster. |
| `\|...\|` (absolute value) | "make it unsigned / discard the sign" | strips away whether the four points were in a "clockwise" or "counter-clockwise" (right-handed/left-handed) arrangement, keeping only the size of the volume | This is the "v2" design decision (per `CLAUDE.md`): it is what makes a part and its mirror image produce identical D4 values. Removing this step (keeping the signed volume) would add a weak handedness cue but break mirror invariance. |
| `D∅` | shape diameter | same meaning as in D2/A3-D3 — an estimate of the shape's overall size | Because volume scales as length³, this is used *cubed* (`D∅³`) to normalize V down to a dimensionless, size-independent ratio. |
| `∛(V / D∅³)` (cube root) | normalized, cube-rooted volume | the quantity actually histogrammed — a "linear-length-like" measure of how much 3-D spread four random points showed, relative to the shape's overall size | Taking the cube root (rather than histogramming raw `V/D∅³`) compresses large outlier volumes so they don't dominate the histogram's bin spacing — matching the length-like scale used by D1/D2/A3's angle-less terms. |
| 32 histogram bins | first 32 output dimensions | the distribution of normalized tetrahedron volumes across all S sampled quadruples | Same tradeoffs as D1/D2/A3's histograms (bin count, equal-width vs. equal-probability binning, comparison metric). |
| `γ₁` (gamma-one) | skewness | one number describing whether the volume measurements are more "spread out toward small values with a long tail toward large ones," or vice versa, or symmetric | A shape where most sampled tetrahedra are small but a few are huge (e.g. a part with one big solid chunk and lots of thin fins) will have high positive skewness; this single number adds information the 32-bin histogram alone partly discards by binning. |
| 33rd dimension (scalar) | the skewness value | the one non-histogram number in D4's output vector | Because this is a scalar (not a histogram bin), the codebase's fusion step z-scores it against the database's own mean/std for this dimension, unlike the 32 histogram bins which are left as Hellinger-comparable probabilities. |

**Gotchas / assumptions:** (a) the unsigned-volume choice is the one place in this
descriptor family where "what can be changed" and "what the codebase actually does"
most need to be kept distinct — per `CLAUDE.md`, this is a deliberate, already-made
v2 decision (dropping an earlier "R04" signed-volume-pair design), not an open
question; (b) since `V` can be extremely close to zero whenever four sampled points
land nearly coplanar (common for samples drawn from thin, flat, or shell-like
regions), the cube-root transform is important precisely because it keeps these
near-zero volumes from collapsing indistinguishably at the bottom histogram bin —
cube root spreads small values out more than it spreads large ones; (c) skewness,
like any higher statistical moment, is more sensitive to a small number of extreme
outlier samples than the histogram counts are, so a noisy or degenerate mesh (e.g.
one with a few badly placed sample points due to self-intersections) can distort the
33rd dimension more than it distorts any single histogram bin.

---

## Cross-cutting notes (applies to all four descriptors)

- All four are part of Osada et al.'s original family of five "shape functions"
  (A3, D1, D2, D3, D4) — this codebase implements D1, D2, a combined A3/D3, and D4,
  consistent naming with the original paper.
- All four achieve T(ranslation)/R(otation)/S(cale)/M(irror) invariance by the same
  general recipe: (1) pick a raw geometric quantity (distance, angle, area, volume)
  that is already translation/rotation/mirror-invariant by construction (differences
  of points, or magnitudes of cross/dot products rather than signed/oriented
  quantities), then (2) divide by a size-matched normalizing constant (the sample's
  own max for D1; the shape diameter `D∅`, raised to the matching power, for
  D2/A3-D3/D4) to add scale invariance.
  D4's unsigned-volume step is the one place mirror invariance needs an *explicit*
  extra operation (the absolute value) rather than coming for free from the raw
  quantity's definition, because a *signed* volume is the one quantity among the
  four that would otherwise carry a real (if faint) handedness signal.
- All four are compared via the Hellinger/Bhattacharyya metric in this codebase
  (per the project's block-transform convention, PDF eq. 31), because all of their
  dimensions (or, for D4, all but the one skewness scalar) are histogram bins
  representing probabilities rather than raw scalar measurements.
- A general, well-documented limitation of the whole family (noted in Tangelder &
  Veltkamp's survey, cited above under A3/D3): shape distributions discard all
  *spatial arrangement* information — two very differently shaped objects can,
  by coincidence, produce nearly identical D1/D2/A3/D4 histograms if their point-to-
  point, angle, and volume statistics happen to match in aggregate. This is the
  core motivation, in this codebase's own design, for fusing these four descriptors
  with eleven other, more locally/structurally sensitive descriptors (curvature,
  dihedral angle, Laplace-Beltrami spectrum, persistent homology, etc.) rather than
  relying on the shape-distribution family alone.

## Gaps / things not independently verifiable from the sources found

- No source was found that discusses this exact codebase's specific choice to pair
  A3 and D3 into one combined descriptor rather than keeping them separate (as
  Osada et al.'s original formulation and most follow-up literature do) — this
  appears to be a design choice specific to this project, not something attested in
  the literature searched.
- No source was found that discusses adding skewness specifically (as opposed to
  other moments) to a D4-style volume histogram as a design choice — the CAD-journal
  "multi-level spherical moments" paper (Wei et al., 2006) supports the general idea
  of adding higher statistical moments to a shape-distribution histogram, but does
  not specifically validate skewness over kurtosis or other alternatives for D4.
- The exact area-vs-sqrt-area convention used by this codebase's D3-like term
  (`Â = ½‖u×w‖ / D∅²`, i.e. the normalized area itself) versus Osada's original D3
  (square root of the area, matching D1/D2/D4's length-like scaling) is noted above
  as a deliberate departure from the literature; no external source was found that
  specifically recommends or analyzes this un-square-rooted variant, so its
  implications (e.g. for how heavily large flat-patch triangles dominate the
  histogram's tail, compared to the sqrt'd version) should be treated as this
  project's own, currently undocumented-in-literature choice.
