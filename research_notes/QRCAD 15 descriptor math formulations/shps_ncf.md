# SHPS and NCF — mathematical formulation, literature origin, design-space

Scope note: this file covers exactly the two descriptors named in the task — **SHPS**
(`shps_orientation_spectrum.py`, spherical harmonic power spectrum, dim 15, l2 metric,
no histogram dims) and **NCF** (`ncf_normal_correlation.py`, normal correlation
function, dim 32, l2 metric, no histogram dims). Formulas quoted are the ones given
in the assignment / `src/descriptors/`, not re-derived from scratch.

---

# PART 1 — SHPS (Spherical Harmonic Power Spectrum)

## 1. Why the formula was chosen

Several classic 3D shape descriptors are naturally expressed as **a function defined
on the unit sphere** once a mesh has been centered and scaled: the Extended Gaussian
Image (the distribution of surface-normal directions, weighted by the area that
faces that direction), shape histograms (density of points along each ray from the
center), spherical extent functions (how far the surface reaches along each ray),
and so on. All of these move with the model: rotate the mesh, and the spherical
function rotates with it. The traditional fix was to first **cancel the rotation**
by aligning the model to its principal axes (PCA) before building the function — but
Kazhdan, Funkhouser & Rusinkiewicz showed this alignment is unreliable whenever the
object's mass distribution is close to rotationally symmetric (e.g. spheres, cubes,
many mechanical parts), because PCA's eigenvectors become numerically unstable or
simply undefined when eigenvalues are close to equal — this is exactly the
"axis-based ambiguity" this codebase's own `CLAUDE.md` documents for CRS‑R/PHD/CRS‑A.

Their solution — the one SHPS implements — is to never align the sphere at all.
Instead, decompose the spherical function into **spherical harmonics** (the sphere's
analogue of a Fourier/sine-cosine basis) and keep only a combination of the
coefficients that is provably unchanged by any rotation: the **sum of the squared
coefficients within one fixed harmonic degree** (its "energy" or "power"). This is a
direct generalization of the classical 1‑D trick of using a Fourier **power
spectrum** (magnitude only, phase discarded) to get a signal descriptor that doesn't
care where in time the signal started — here "where" becomes "which way the object
was rotated." It solves the practical retrieval problem of comparing 3D models that
arrive in arbitrary, unknown poses without first solving a hard rigid-registration
problem, and without being fooled by near-symmetric parts where pose-alignment breaks
down.

## 2. Sources

1. **Kazhdan, M., Funkhouser, T., & Rusinkiewicz, S. (2003).** "Rotation Invariant
   Spherical Harmonic Representation of 3D Shape Descriptors." *Eurographics
   Symposium on Geometry Processing (SGP) 2003.*
   Free PDF: https://www.cs.jhu.edu/~misha/MyPapers/SGP03.pdf
   (mirror: https://www.researchgate.net/publication/2476331_Rotation_Invariant_Spherical_Harmonic_Representation_of_3D_Shape_Descriptors)
   — **Correction to the task brief:** the task description names this paper's third
   author as "Malladi"; the paper's actual authors, confirmed from the PDF itself and
   from the Princeton publication page (https://gfx.cs.princeton.edu/pubs/kazhdan_2003_ris/index.php),
   are **Kazhdan, Funkhouser, and Rusinkiewicz** — there is no Malladi on this paper.
   This is the paper that introduces the rotation-invariant power-spectrum trick that
   SHPS implements; its related-work table explicitly lists the Extended Gaussian
   Image (Horn, 1984) as one of the spherical functions it makes rotation-invariant.

2. **Saupe, D., & Vranić, D. V. (2001).** "3D Model Retrieval with Spherical
   Harmonics and Moments." *Pattern Recognition — Proceedings of the 23rd DAGM
   Symposium (DAGM 2001)*, Munich, Germany, pp. 392–397.
   Free PDF: http://www.informatik.uni-leipzig.de/~vranic/my_papers/sv-dagm2001.pdf
   (mirror: https://link.springer.com/content/pdf/10.1007/3-540-45404-7_52.pdf;
   ResearchGate: https://www.researchgate.net/publication/221114104_3D_Model_Retrieval_with_Spherical_Harmonics_and_Moments)
   — An earlier (2001), independent use of spherical-harmonic coefficients of a
   shape function for 3D retrieval, cited directly in Kazhdan et al.'s reference
   list (ref. 6) as one of the descriptors their invariance method improves.

3. **Funkhouser, T., Min, P., Kazhdan, M., Chen, J., Halderman, A., Dobkin, D., &
   Jacobs, D. (2003).** "A Search Engine for 3D Models." *ACM Transactions on
   Graphics*, 22(1), 83–105.
   Free PDF: https://www.cs.princeton.edu/~funk/tog03.pdf
   (project page: https://pixl.cs.princeton.edu/pubs/Funkhouser_2003_ASE/index.php)
   — The companion systems paper (same Princeton group, same year) that deploys the
   spherical-harmonic descriptor (there called SHD) inside an actual end-to-end 3D
   search engine, giving the applied retrieval-system context for why a compact,
   rotation-invariant, fixed-length vector descriptor was wanted in the first place.

## 3. What can be changed

- **Maximum degree cutoff.** The codebase uses l = 2..16 (15 values). A higher cutoff
  (e.g. l up to 32, as used in some retrieval systems) captures finer surface detail
  at the cost of higher dimensionality and more sensitivity to mesh
  resolution/sampling noise; a lower cutoff is more robust to noise but blurs out
  fine shape differences.
- **Inclusion of l = 0 and l = 1.** The codebase explicitly skips these ("volume/
  centroid position and are invariant-trivial or translation-sensitive"). An
  alternative design keeps l = 0 as a size-sanity check even after scale
  normalization, or keeps l = 1 deliberately when translation invariance is *not*
  wanted (e.g. detecting off-center features).
  - **Project-documented ambiguity** (from this repo's own `CLAUDE.md`): the PDF's
    prose says only *even* l should be used, but the PDF's own formula/vector length
    implies l = 2..16 *including odd* l (15 values); the codebase deliberately keeps
    odd l to match the stated vector length. This is a real fork in the design space,
    not just a hypothetical one.
- **Which spherical function is expanded.** SHPS's "all faces (exact)" sampling and
  its file name ("orientation spectrum") point to an Extended-Gaussian-Image‑style
  function (area-weighted distribution of outward face normals over direction).
  Alternatives from the cited literature: a radial/extent function (how far the
  surface reaches along each direction — Vranić & Saupe's and Kazhdan et al.'s
  "Spherical Extent Function"), a voxel/occupancy function, or a curvature-weighted
  function.
- **How the coefficients are estimated.** Exact face-integration (as here) vs.
  resampling the function onto a fixed-resolution spherical grid and running a
  spherical FFT (the approach Kazhdan et al. use, with grid size trading accuracy for
  speed).
- **Power spectrum vs. bispectrum/full coefficients.** The power spectrum
  deliberately discards phase (the internal m-structure), which is exactly what
  makes it rotation-invariant and compact — but two genuinely different shapes can in
  principle share the same per-degree power (an aliasing risk inherent to any
  magnitude-only spectral descriptor). A bispectrum or higher-order invariant keeps
  more discriminative information at the cost of a larger, more complex descriptor.
- **Normalization constant.** 4π/(2l+1) is the natural normalization tied to the
  spherical-harmonic addition theorem; alternatives include normalizing by the total
  energy across all degrees (to get a "shape of the spectrum" independent of overall
  magnitude) or leaving the raw unnormalized sum Σ_m c_lm².
- **Distance metric.** The codebase compares the 15-value vector with plain
  Euclidean/L2 distance; alternatives include cosine similarity, or a χ²/log-ratio
  distance if the vector is treated as an unnormalized "spectrum shape."

## 4. How it works — pipeline

1. **Raw geometric quantity captured.** A function on the unit sphere summarizing
   how the mesh's surface is *oriented* (and/or extended) in every direction from the
   shape's center — built using every face of the mesh exactly, not a sampled subset.
2. **Basis expansion.** That spherical function is projected onto the real spherical
   harmonics Y_l^m, a hierarchy of fixed "wave patterns" on the sphere, indexed by a
   degree l (coarse → fine angular scale) and an order m (2l+1 values per degree).
   This produces one coefficient c_{l,m} per basis pattern — exactly analogous to a
   Fourier transform producing one coefficient per frequency/phase pair, but on a
   sphere instead of a line.
3. **Why summing within a degree is rotation-invariant.** A rigid rotation of the
   underlying shape rotates the spherical function, which in turn mixes the m
   coefficients *within* a fixed degree l into new linear combinations of each other
   — but it never mixes coefficients belonging to *different* degrees l. This is a
   structural property of the rotation group acting on spherical harmonics (the same
   fact used in the "addition theorem" for Legendre polynomials). Consequently, the
   sum of squares Σ_m c_{l,m}² — the total "length" of the degree-l coefficient
   vector — cannot change under rotation, even though the individual c_{l,m} values
   do. This is the exact 3‑D analogue of how the power at one frequency bin of an
   audio spectrum doesn't change if you slide the recording in time (phase is lost,
   energy per frequency band is kept).
4. **Mirror/reflection invariance comes along for free.** Reflections are also
   orthogonal (length-preserving) transformations of the sphere, like rotations, so
   the same degree-by-degree energy argument carries over — a mirrored shape gives
   (in principle) the same power spectrum.
5. **Normalization.** Multiplying by 4π/(2l+1) rescales each degree's raw energy sum
   by the size of that degree's subspace (there are 2l+1 independent m-values at
   degree l), so that a degree with more orders doesn't automatically look more
   "powerful" purely from having more terms to add up.
6. **Translation and scale invariance** come from upstream mesh preprocessing (the
   mesh is centered and scale-normalized before the spherical function is built), not
   from the harmonic decomposition itself.
7. **Degree range / final vector.** Degrees l = 0 and l = 1 are dropped (l = 0 is an
   overall average that scale-normalization already neutralizes; l = 1 is the
   "dipole" term tied to how well the mesh is centered, i.e. translation-sensitive
   by construction), leaving l = 2..16 → 15 scalar values, P̃₂ … P̃₁₆.
8. **Aggregation / comparison.** These 15 non-negative "orientation energy per
   angular scale" numbers form the descriptor directly (no histogram binning, so no
   Hellinger/Bhattacharyya treatment applies) and are compared with ordinary
   Euclidean (L2) distance.

## 5. Plain-language symbol glossary

| Symbol | Full name | Physically represents | Effect of changing it |
|---|---|---|---|
| l ("ell") | harmonic degree | Which angular "pitch"/scale of orientation detail is being measured — low l = broad, big-picture bumps and dents; high l = fine wrinkles and sharp local detail, like low vs. high notes in a sound spectrum. | Using more high-l terms resolves finer shape detail but makes the descriptor noisier/more sensitive to mesh resolution; using only low l gives a coarse, robust but less discriminative descriptor. |
| m | harmonic order | Within one degree l, indexes the 2l+1 different "rotational phases" of that same angular scale — not meaningful on its own, only the combination of all m at a fixed l is physically stable. | Changing how many m-terms are kept at a degree (there's always 2l+1) isn't optional — it's fixed by l; what *is* a choice is whether to use the individual c_{l,m} (pose-dependent) or only their sum of squares (pose-independent, what SHPS does). |
| Y_l^m | real spherical harmonic basis function | A fixed wavy pattern painted on the surface of a sphere — the sphere's version of a sine/cosine wave. | Swapping in a different basis (e.g. complex spherical harmonics, or a wavelet basis as in later follow-up work) changes the math details but serves the same role: a fixed dictionary of patterns to measure the shape against. |
| c_{l,m} | spherical-harmonic coefficient | How strongly the shape's orientation function matches one specific wave pattern. | A single c_{l,m} by itself is not reusable across different poses of the same object — it changes value when the object is rotated. That's exactly the problem the power spectrum step fixes. |
| P̃_l (also written P_l in the task brief) | power (or "energy") at degree l | A single number saying "how much orientation/shape detail exists at this one angular scale," regardless of which way the object is turned — like the loudness of one musical pitch, ignoring when exactly the note started. | This is the actual feature value used for retrieval; computing it at more degrees gives a longer, more detailed "spectrum" of the shape. |
| 4π/(2l+1) | normalization constant | A per-degree correction factor accounting for the fact that higher degrees have more orders (m-values) to sum over. | Without it, high-l degrees would look artificially "louder" just because they have more terms; removing it would bias the descriptor toward fine detail regardless of its actual geometric importance. |
| l = 2..16 (15 values) | the angular-frequency range kept | The band of "pitches" actually used to describe the shape — deliberately excludes the lowest two bands. | l = 0 is dropped because it is just the function's overall average (already handled by scale normalization, so it carries no useful shape information); l = 1 is dropped because it mainly reflects how well the mesh is centered on its centroid (a translation artifact), not genuine shape. Extending the range upward trades robustness for fine detail; this repo's `CLAUDE.md` flags that whether l should run over *all* integers or only *even* ones is itself ambiguous in the source material — the code keeps both even and odd, to match the stated 15-value vector length. |

**Gotchas / assumptions worth flagging:**
- The power spectrum keeps only magnitude, not the relative "phase" (m-structure) of
  the coefficients. Two shapes with different detailed geometry can in principle
  produce an identical or very similar power spectrum (a magnitude-only descriptor is
  not injective) — this is a known structural limitation of this whole family of
  descriptors, not a bug specific to this implementation.
- SHPS depends on the mesh being centered/scaled correctly upstream; any residual
  mis-centering leaks primarily into the (discarded) l = 1 term, but asymmetric
  sampling/meshing artifacts can still leak into higher-l terms.
- Because the descriptor is built from "all faces exact," its cost and numerical
  behavior depend on mesh triangulation density/quality in a way that sampled
  descriptors in this same codebase (built from `mesh.samples`) do not.

---

# PART 2 — NCF (Normal Correlation Function)

## 1. Why the formula was chosen

NCF sits between two older families of shape-retrieval ideas. The first is **shape
distributions** (Osada, Funkhouser, Chazelle & Dobkin, 2002): instead of solving the
hard problem of matching two whole 3D shapes directly, randomly sample many pairs of
points from the surface and compute one simple scalar measurement per pair (e.g.
the distance between them, or the angle at a third point); then compare the
resulting 1‑D histograms of that scalar between two shapes. This turns an
intractable matching problem into cheap statistics, and any measurement that is
itself rigid-motion invariant (like a point-to-point distance) automatically makes
the whole histogram rotation/translation invariant too. The classic version (their
"D2" distribution) only ever looks at *distance*, which means it is blind to local
surface texture: a smooth sphere and a bumpy sphere of the same size can have very
similar distance distributions even though they look completely different up close.

The second family uses **surface normals** directly as the measurement, because
local orientation encodes curvature/texture that pure distance throws away. Johnson
& Hebert's spin images (1999) compare surfaces by correlating how points are
distributed relative to a reference point's normal direction; normal-angle
histogram methods for retrieval (e.g. Jiang, 2015) classify mesh triangles by the
angle between a vertex normal and its neighboring facet and build a shape
distribution out of that angle instead of distance.

NCF fuses both ideas directly: rather than histogramming distance alone (losing
curvature) or histogramming normal alignment alone (losing the notion of scale/
distance), it measures **how correlated two points' normals are, as a function of
how far apart those two points are**. This directly answers "at what length scale
does the local surface stop being flat/parallel?" — a compact proxy for curvature
and surface roughness at every scale simultaneously — solving the retrieval problem
of telling apart shapes that have similar size and point-distance statistics but
different local smoothness/faceting (e.g., a dome vs. a geodesic-faceted dome of the
same silhouette).

## 2. Sources

1. **Jiang, L. (2015).** "3D Shape Retrieval Method based on Normal-Angle
   Histogram." *Applied Mathematics & Information Sciences*, 9(2), 1017–1025
   (received 30 Jun 2014, published online 1 Mar 2015).
   Free PDF: https://www.naturalspublishing.com/files/published/13pjk92zk2ri52.pdf
   (landing page: https://www.naturalspublishing.com/download.asp?ArtcID=8143)
   — Directly on point: a 3D-model-retrieval descriptor built from the angle between
   mesh vertex normals and adjacent triangle facets, classified and histogrammed,
   then compared against a benchmark (the Purdue Engineering Shape Benchmark) and
   shown to outperform plain D2 shape distributions — the clearest literature
   precedent for "turn normal-direction agreement into a shape-distribution-style
   retrieval feature."

2. **Osada, R., Funkhouser, T., Chazelle, B., & Dobkin, D. (2002).** "Shape
   Distributions." *ACM Transactions on Graphics*, 21(4), 807–832.
   Free PDF: https://www.cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf
   (mirror: https://graphics.stanford.edu/courses/cs468-01-fall/Papers/osada_funkhouser_chazelle_dobkin.pdf)
   — The foundational point-pair-sampling / random-pair-statistics methodology that
   NCF's "S sampled pairs of n sampled points, binned and averaged" structure
   directly follows, just with the per-pair scalar measurement changed from distance
   to normal-dot-product.

3. **Johnson, A. E., & Hebert, M. (1999).** "Using Spin Images for Efficient Object
   Recognition in Cluttered 3D Scenes." *IEEE Transactions on Pattern Analysis and
   Machine Intelligence*, 21(5), 433–449.
   Free PDF: https://www.cs.jhu.edu/~misha/Papers/Johnson99.pdf
   (mirror: https://www.cs.princeton.edu/courses/archive/spr04/cos429/papers/johnson_hebert.pdf)
   — The classic use of a point's surface normal as the reference frame for encoding
   and then *correlating* (their matching step explicitly computes a correlation
   coefficient between spin images) how nearby surface geometry is laid out relative
   to local orientation — the conceptual ancestor of "measure surface similarity via
   a normal-referenced correlation."

## 3. What can be changed

- **Number of bins (M).** The codebase uses 32 distance bins. Fewer bins (coarser)
  are less noisy per bin but blur where exactly flatness breaks down; more bins
  (finer) resolve the correlation curve more precisely but each bin gets fewer
  pairs, raising variance — directly tunable against the sample counts S and n.
- **Binning scheme for the pairwise distance.** Equal-width linear bins over the
  normalized distance range (what the formula as given implies) vs. log-spaced bins
  (more resolution at short range, where curvature information is concentrated, less
  at long range) vs. geodesic (surface-following) distance bins instead of straight
  Euclidean chord distance — geodesic distance would better separate "close on the
  surface but far through the interior" cases (e.g. opposite sides of a thin wall),
  which this project's own `mts_wall_thickness.py` descriptor handles with a related
  but distinct ray-based approach.
- **Sampling density.** n = 2e4 base points and S = 2e5 pairs are both tunable; more
  points/pairs reduce sampling noise (at compute cost), fewer are faster but noisier
  — the project's invariance-test tolerances are explicitly set relative to this
  "seed noise" per the repo's own `CLAUDE.md`.
- **Correlation kernel.** The dot product n̂ᵢ·n̂ⱼ (cosine of the angle) is the
  simplest choice; alternatives include the raw angle itself (linear in angle rather
  than its cosine), the squared dot product (removes sign, so convex vs. concave
  pairs collapse together — trading away some discriminative power for extra
  robustness to any ambiguity in outward-normal orientation), or binning jointly on
  angle *and* a curvature sign to keep that information instead of only an averaged
  cosine.
- **Normalization of the separation.** Dividing by the mesh diameter D_diam (as here)
  is one scale-invariant choice; alternatives include normalizing by the square root
  of surface area, or by an RMS/median pairwise distance.
- **Aggregation statistic per bin.** The codebase averages the dot product (a mean).
  Alternatives: keep the full histogram of dot-product values per distance bin
  (richer, but higher-dimensional), or keep higher moments (variance of the dot
  product per bin) to additionally capture how *consistently* flat/curved the
  surface is at that scale, not just the average.
- **Oriented vs. unsigned normals.** Using signed outward normals (as implied) keeps
  convex/concave distinction; using unsigned normals (treating n and −n the same)
  would trade that distinction away for extra robustness to inconsistent face
  winding.
- **Weighting.** Uniform point sampling (implied by "n samples") vs. area-weighted or
  curvature-weighted sampling, which would concentrate statistical power on
  high-curvature regions that matter most for shape discrimination.

## 4. How it works — pipeline

1. **Raw geometric quantity captured.** Pairs of sampled surface locations together
   with the local surface orientation (unit outward normal) at each — i.e., *how
   consistent is local facing direction, as a function of how far apart two spots on
   the surface are.*
2. **Sampling.** n = 2e4 points are drawn from the surface (consistent with other
   sampled descriptors in this codebase using `mesh.samples`), each carrying its
   normal; S = 2e5 random pairs (i, j) are drawn from these n points — far more pairs
   than points, so that every point participates in many pairs and the averaged
   statistic per distance bin is reasonably stable, while avoiding the full O(n²)
   all-pairs cost.
3. **Per-pair distance and binning.** For each pair, the separation between p_i and
   p_j is normalized by the mesh diameter D_diam (giving a dimensionless 0..1-ish
   value, "r̂ᵢⱼ"), and that normalized distance decides which of the 32 bins B_m the
   pair is counted into.
4. **Per-pair correlation value.** The dot product n̂ᵢ·n̂ⱼ (cosine of the angle
   between the two unit normals) is computed for the pair — +1 if the two spots face
   exactly the same way, 0 if they face perpendicular ways (e.g. straddling a sharp
   corner), −1 if they face directly opposite ways (e.g. two sides of a thin wall, or
   deep inside a fold).
5. **Aggregation.** g(m) is the mean of n̂ᵢ·n̂ⱼ over every pair whose distance landed
   in bin m. The result is a 32-point curve: how "orientation-correlated" are two
   surface points, as that pair's separation grows. A smooth convex shape (sphere)
   gives a curve that decays gently with distance; a shape with sharp features
   (cube) shows abrupt drops where pairs start crossing an edge, and can dip toward
   −1 at the largest within-object separations (opposite faces); a thin flat plate
   stays near +1 at most separations but can dip sharply only where pairs land on
   opposite faces of the plate.
6. **Translation invariance.** Only the *difference* in position (via distance) and
   the normals themselves (direction vectors, not positions) enter the formula — an
   absolute shift of the whole mesh changes neither.
7. **Rotation invariance.** A rigid rotation preserves both the pairwise Euclidean
   distance ‖pᵢ − pⱼ‖ (rotations preserve lengths) and the dot product of the two
   normals (rotating both normals by the same rotation preserves their mutual angle)
   — so every ingredient of g(m) is individually rotation-invariant.
8. **Scale invariance.** Dividing the separation by D_diam before binning removes
   absolute size from the binning step; the dot product of unit vectors is already
   scale-free by construction (normals are unit length regardless of mesh scale).
9. **Mirror/reflection invariance.** A reflection is a length- and angle-preserving
   (orthogonal) map, just like a rotation, so it preserves both the pairwise distance
   and the dot product of the (correspondingly reflected) normals — NCF needs no
   special handling to be mirror-invariant, unlike handedness-sensitive quantities
   (e.g. this codebase's D4 tetrahedron-volume descriptor, which is documented
   elsewhere in `CLAUDE.md` as deliberately made unsigned/mirror-invariant by taking
   |V|).
10. **Final vector / comparison.** The 32 bin averages g(1)..g(32) form the
    descriptor directly. Because these are signed correlation values (range
    [−1, 1]), not non-negative histogram mass, they are compared with plain
    Euclidean (L2) distance rather than the Hellinger/Bhattacharyya treatment used
    for this codebase's histogram-type descriptor dimensions.

## 5. Plain-language symbol glossary

| Symbol | Full name | Physically represents | Effect of changing it |
|---|---|---|---|
| i, j | pair indices | Just labels for "the first sampled point" and "the second sampled point" in one random pair — not physical quantities. | Nothing to tune here; it's bookkeeping, not a parameter. |
| p_i, p_j | sampled surface points | Two spots picked (at random, area-weighted) on the mesh's surface. | Sampling more points (n) gives a more representative set of spots to pick pairs from. |
| n̂_i, n̂_j | unit surface normals at i and j | Which way a tiny arrow sticking straight out of the surface would point at that spot — physically, "which direction that patch of material is facing." | If the normals are computed inconsistently (e.g. flipped on some faces by bad mesh winding), the sign of the correlation at affected pairs flips, corrupting the curve. |
| r̂ᵢⱼ | normalized pairwise separation | How far apart the two points are, measured as a fraction of the whole object's overall size (its diameter D∅), so "far apart" means the same thing on a small part and a huge one. | Using a different normalizer (surface area, median distance, etc.) rescales which physical distances map to which bins, but the shape-comparison idea stays the same. |
| S | number of sampled pairs (2×10⁵) | How many random (point, point) pairs are used to build the statistic. | More pairs → smoother, less noisy g(m) curve but slower to compute; fewer pairs → faster but noisier, especially in bins that only a few pairs land in. |
| n | number of sampled points (2×10⁴) | How many distinct surface locations are available to draw pairs from. | Too few points starves some distance bins (especially the largest separations on big or oddly-shaped parts) of enough independent pairs to be statistically meaningful. |
| B_m, m = 1..32 | distance bins | 32 buckets that sort pairs by "how far apart (relative to object size)" they are — like 32 concentric distance rings. | More bins = finer distance resolution but noisier averages per bin (fewer pairs each); fewer bins = smoother but coarser. |
| g(m) | the correlation-function value for bin m | The *average* "facing agreement" of all pairs whose separation landed in that distance range — the descriptor's actual output values. | This is literally the final feature; everything upstream exists to compute these 32 numbers precisely and robustly. |
| n̂ᵢ·n̂ⱼ | dot product of the two unit normals | The cosine of the angle between the two facing directions — "how aligned are these two patches." +1 = same direction (locally flat/parallel), 0 = perpendicular (e.g. an edge/corner between them), −1 = opposite (e.g. two sides of a thin wall). | Swapping this for the raw angle, its square, or a different kernel changes how strongly large vs. small misalignments are weighted in the average. |
| 1[r̂ᵢⱼ ∈ B_m] | indicator / binning switch | A simple "yes/no, does this pair belong in bucket m" test. | Not itself a tunable quantity — it is what the bin-width/bin-scheme choice (above) actually controls. |

**Gotchas / assumptions worth flagging:**
- NCF is a **statistical estimate**, not an exact computation (unlike, e.g., this
  codebase's SHPS, DAD, or T1 descriptors, which are computed exactly over all faces/
  edges). Its reproducibility across runs relies entirely on the deterministic
  seeded RNG (`rng = default_rng([seed, crc32(name)])`) described in this project's
  own cache-key/determinism scheme; a different seed gives a slightly different
  vector for the same mesh.
- Because g(m) is only a **mean** per bin, it discards the spread/variance of
  correlation values within a bin — two shapes could have the same mean alignment at
  a given distance scale while differing in how consistent that alignment is
  (a known information-loss trade-off shared with any "collapse a distribution to
  its mean" design, parallel to the phase-loss issue noted for SHPS's power
  spectrum).
- Normal consistency (outward-facing, not flipped) must hold across the whole mesh
  for the sign of g(m) to be physically meaningful; a non-manifold or inconsistently
  oriented mesh would corrupt specific pairs' contributions without necessarily being
  visible in the final averaged curve.
- Using straight-line (Euclidean) separation rather than geodesic (surface-following)
  distance means two points that are geometrically close through empty space but far
  apart *along the surface* (e.g. opposite sides of a thin wall, or across a deep
  slot) are binned as "close," even though a human description of "surface
  correlation at this scale" might expect them treated as far apart on the surface.

---

## Research-process notes (for the report writer)

- All six sources above were confirmed to be hosted as directly-downloadable PDFs
  (author personal/university pages, Springer open PDF link, or an open-access
  journal site), not paywalled abstract-only pages, satisfying the
  ScienceDirect/ResearchGate/Google-Scholar/free-PDF sourcing constraint.
- One correction was made to the task brief: the Kazhdan et al. 2003 SGP paper's
  third author is **Rusinkiewicz**, not "Malladi" as stated in the assignment — see
  Part 1, Source 1, for the verification trail (PDF title page + Princeton
  publication page).
- No numeric reference values (e.g. "SHPS gives X for a cube") were available to
  verify independently from these three SHPS sources or three NCF sources within the
  scope of this research pass — the exact 4π/(2l+1), S/n sample counts, 32-bin
  scheme, and l = 2..16 range are this project's own implementation choices (per the
  task's own formula statement and this repo's `CLAUDE.md`), not quoted from the
  cited papers verbatim; the papers establish the *methodological lineage* (rotation-
  invariant spherical-harmonic power spectra; random-pair shape-distribution
  statistics; normal-based correlation/alignment measurement), which is the gap this
  note set out to fill.
