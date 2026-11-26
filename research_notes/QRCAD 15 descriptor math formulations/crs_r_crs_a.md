# CRS-R and CRS-A: research notes (ring/radial profile and angular Fourier spectrum descriptors)

Scope: the two axis-based descriptors in `src/descriptors/crs_r_ring_profile.py` (dim 128,
Hellinger histogram) and `src/descriptors/crs_a_angular_spectrum.py` (dim 128, L2,
normalized Fourier magnitude). Per `CLAUDE.md`, both are documented as **not rotation
invariant** for isotropic/symmetric parts because of the eigen-solver axis-selection
ambiguity in "PDF eq. 22" — this is treated throughout as a known, accepted limitation,
not a defect to silently patch.

---

## PART 1 — CRS-R (ring / radial profile around a principal axis)

### 1. Why this formula was chosen

A huge fraction of mechanical CAD parts — shafts, bushings, bolts, bosses, counterbores,
turned housings, pins, flanges — are built around **one dominant rotational axis**: the
part is a "solid of revolution" or close to it, produced by turning, drilling, or
extrusion along a spin axis. For such parts, the single most discriminating fact about a
surface point isn't its absolute position but **how far it sits from the spin axis** —
exactly what a lathe operator, or a CNC turning program, cares about. CRS-R measures that
directly: for every sampled surface point it computes the perpendicular distance from the
part's principal axis, then histograms those distances over the whole part.

The retrieval problem this solves: two parts that are the "same kind of thing" (e.g. two
stepped shafts with different numbers of steps, or two flanged bosses) will have a similar
*profile* of radii-vs-amount-of-surface, even if their exact silhouettes, step counts, or
absolute sizes differ. A histogram of radial distance is a compact, permutation- and
point-order-independent summary of that profile — it is the natural 3D shape analogue of
looking at a part's engineering drawing and reading off "how much of this part is skinny
near the axis vs. how much flares out far from it."

This is a direct descendant of the classical idea of **shape histograms built from a
reference point/axis inside the object** rather than from pairwise point relationships:
Ankerst et al.'s shell/sector/combined histograms partition 3D space into concentric
shells around the centroid (and angular sectors around an axis) and count how much surface
falls in each bin — CRS-R is the "shell"-style half of that idea, specialized to use the
*axis* distance (not centroid distance) as the binning variable, which is what makes it
sensitive to cylindrical/rotational structure rather than just general "bulkiness."

### 2. Sources (3, all free-PDF / open-access)

1. **Ankerst, M., Kastenmüller, G., Kriegel, H.-P., Seidl, T. (1999). "3D Shape Histograms
   for Similarity Search and Classification in Spatial Databases."** In *Advances in
   Spatial Databases (SSD '99)*, LNCS 1651, Springer, pp. 207–226.
   Free PDF: https://www.cs.jhu.edu/~misha/Papers/Ankerst99.pdf
   (mirror: https://www.cs.princeton.edu/courses/archive/fall09/cos429/papers/ankerst.pdf)
   — the foundational paper introducing shell histograms (distance-from-reference-point
   bins) and sector histograms (angle-around-an-axis bins) for 3D shape similarity search;
   CRS-R's "radial distance from an axis, histogrammed" is a direct conceptual descendant
   of this shell/sector construction, applied to axis distance instead of point distance.

2. **Tangelder, J. W. H., Veltkamp, R. C. (2008). "A Survey of Content Based 3D Shape
   Retrieval Methods."** *Multimedia Tools and Applications*, 39(3), 441–471 (originally
   Shape Modeling International 2004).
   Free PDF: https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf
   — Section 2 explicitly surveys "shape histograms" built from axis-relative quantities,
   including "the moment of inertia about the axis" and "the average distance from the
   surface to the axis" as one of the three component histograms of a combined descriptor,
   directly paralleling CRS-R's "perpendicular distance to axis" measurement; the survey
   also flags (Section 2.8) that principal-axis eigenvectors become ambiguous when
   eigenvalues coincide — the same caveat this codebase documents for CRS-R/CRS-A.

3. **Burić, M., Pernot, J.-P., et al. (2023). "A Framework for Detection of Exact Global
   and Partial Symmetry in 3D CAD Models."** *Symmetry* (MDPI), 15(5), 1058.
   Open access: https://www.mdpi.com/2073-8994/15/5/1058
   — grounds the *mechanical-CAD* motivation: machined/turned parts routinely carry global
   axisymmetric (rotational) structure that is worth detecting and exploiting explicitly;
   this paper's framework for finding axisymmetry in B-rep CAD models is the engineering-
   CAD-retrieval counterpart to why a retrieval descriptor would want to summarize surface
   distribution relative to a candidate rotation axis in the first place.

### 3. What can be changed (design-space menu for CRS-R)

- **Number of radial bins.** Currently 128 (all histogram dims, no scalar tail). Fewer
  bins (e.g. 32 or 64, matching d1's 32-bin radial-distance-from-centroid histogram) trade
  resolution for noise robustness and smaller vectors; more bins (256+) resolve finer step
  structure (e.g. distinguishing a 3-step vs. 4-step shaft) but become sensitive to sampling
  noise and need more points per bin to stay smooth.
- **Which axis to use.** The codebase picks "one of the shape's principal axes" from the
  eigen-decomposition of the point-sample covariance (PCA-style, PDF eq. 22). Alternatives:
  - the **axis of greatest elongation** (largest-eigenvalue eigenvector) — intuitive for
    long shafts;
  - the **axis of least elongation** (smallest eigenvalue) — better for flat, disk-like
    turned parts where the spin axis is the short axis;
  - a **detected symmetry/revolution axis** instead of a statistical PCA axis (e.g. fitting
    a best rotational axis the way Buric et al. 2023 or dedicated turning-axis detectors
    do) — more expensive, but not subject to the PCA tie-breaking ambiguity for isotropic
    shapes, and directly meaningful for genuinely axisymmetric parts;
  - a **reflective-symmetry-refined axis** (PCA axis corrected by reflective symmetry, à la
    Sfikas/Theoharis-style pose normalization) for extra stability on near-symmetric parts.
- **How many axes to combine.** Currently exactly one axis (e_a) is used. A design could
  instead compute the ring/radial histogram against *all three* principal axes and
  concatenate (3× the dims) or average, trading dimensionality for extra robustness when
  the "correct" axis choice is ambiguous — this would partially mask (not fix) the
  ambiguity by making the result a symmetric function of the full frame rather than a
  single arbitrarily-chosen axis.
- **Normalization denominator.** Currently normalized by D_empty (shape diameter) for scale
  invariance; alternatives used elsewhere in the literature include RMS radius, bounding-box
  diagonal, or surface-area-based scale (√A), each giving slightly different sensitivity to
  outlier "spike" geometry (e.g. one thin long pin skewing the diameter).
- **Binning scheme.** Linear bins over [0, max radius] (current, implied by uniform
  histogram) vs. log-spaced bins (more resolution near the axis, where most turned-part
  mass often sits) vs. adaptive/quantile bins (equal-count rather than equal-width).

### 4. How it works — pipeline breakdown

1. **Axis selection.** Sample n points on the mesh surface; compute their centroid `c` and
   the covariance (second-moment) matrix of the sample positions relative to `c`. Eigen-
   decompose this 3×3 matrix; one eigenvector is chosen as the principal axis `e_a` (a unit
   vector through `c`). This is the "PCA axis" — the direction along which the point cloud's
   spread is extremal (maximal or minimal variance, depending on which eigenvector is
   chosen).
2. **Distance-from-axis computation.** For each sampled point `p`, form the vector `p - c`
   (point relative to the centroid) and take its cross product with `e_a`:
   `(p − c) × e_a`. The cross product of two vectors produces a new vector whose *length*
   equals the area of the parallelogram the two vectors span — equivalently, the length of
   `(p−c) × e_a` is exactly the perpendicular (shortest) distance from point `p` to the
   infinite line that passes through `c` in direction `e_a`. This is the standard
   point-to-line distance formula; it answers "how far is this point from the spin axis,"
   not "how far is this point from the centroid" (which would just be `‖p − c‖`).
3. **Scale normalization.** Divide that perpendicular distance by `D_empty`, the shape's
   diameter (a scale reference computed once per shape), giving a dimensionless ratio
   `ρ = ‖(p−c) × e_a‖ / D_empty`. This makes two geometrically similar parts at different
   physical sizes produce the same ρ distribution — scale invariance.
4. **Histogramming.** Collect ρ over all n = 2×10⁴ sampled points and bin them into 128
   histogram bins spanning the observed range of ρ. The resulting 128-dim vector is a
   normalized distribution ("how much of the surface sits at each radial distance from the
   axis"), which is the full CRS-R descriptor (no separate scalar tail — `n_hist = 128 =
   dim`).
5. **Comparison metric.** Because the output is a probability-like histogram, it is
   compared with the Hellinger / Bhattacharyya inner product (per the project's block-
   transform convention: histogram dims are left as-is because their inner product directly
   computes Bhattacharyya affinity between the two distance distributions).

Translation/rotation/scale/mirror invariance: translating or rotating the whole part moves
`c` and `e_a` together with it, so `(p−c)×e_a` is unchanged in magnitude; uniform scaling
scales both the numerator and `D_empty` together, canceling in ρ; mirroring flips the sign
of the cross product but not its length, so ρ (and the histogram) is unaffected — all as
claimed by the "T R S M" invariance flags, **except** for the eigenvector tie-breaking
ambiguity described in Part 3 below, which can make `e_a` itself not consistently
reproducible under rotation for isotropic shapes.

### 5. Plain-language symbol glossary

| Symbol | Full name | What it physically represents | Effect of changing it |
|---|---|---|---|
| `p` | sample point | One of 20,000 points scattered over the mesh's outer surface, standing in for "the shape" | Using fewer points makes the histogram noisier/blockier; more points smooths it but costs more compute. |
| `c` | centroid | The "average position" / center of mass of the sampled points — roughly where the shape balances | If computed from a biased or non-uniform sample, the centroid (and everything downstream) shifts, distorting radii. |
| `e_a` | principal axis (unit vector) | The chosen "spin direction" through the centroid — the line the radial distances are measured from, picked via eigen-decomposition of the point spread (similar to PCA) | Picking a different principal axis (e.g. the long axis vs. the short axis) changes which direction counts as "radial" vs. "axial," completely changing the histogram's shape — this is the single most consequential design choice in the descriptor. |
| `(p − c)` | point relative to centroid | The arrow from the shape's center to a given surface point | N/A — purely a bookkeeping step before the cross product. |
| `×` (cross product) | cross product | A way to measure distance from a line: crossing `(p−c)` with the axis direction `e_a` produces a vector whose *length* is exactly how far `p` sits from the infinite axis line (not from the centroid point) | This is a fixed mathematical operation, not a tunable choice — but note it measures distance **to the axis-line**, which is different from (and usually smaller than) the point-to-centroid distance `‖p−c‖` used by other descriptors like D1. |
| `ρ` (rho) | normalized radial distance | The final per-point number: "how far from the spin axis, as a fraction of the shape's overall size" | This is the quantity that gets histogrammed; it is what makes the descriptor describe "how cylindrical/thin/flared" the shape is at each radius. |
| `D_empty` (D∅) | shape diameter | The largest distance between any two points on the shape — the project's chosen scale reference | Using a different scale reference (e.g. RMS radius or bounding-box diagonal — see Part 3) changes how sensitive ρ is to one outlier far-flung point (like a thin stray pin). |
| 128 histogram bins | — | How finely the range of radial distances is divided for counting | Fewer bins = smoother but coarser profile; more bins = sharper detail but noisier with a fixed point budget. |

**Shared gotcha (see Part 3 below, PDF eq. 22):** when the sample covariance matrix is
*isotropic* — i.e. the shape has no single dominant spread direction, as with a cube,
sphere, or other regular solid — the eigen-decomposition has **no unique answer**: any
rotation of the eigenvectors within the degenerate eigenspace is an equally valid solution.
The eigensolver's numerical tie-breaking then picks *some* axis, but which one it picks is
essentially arbitrary and can change under an otherwise harmless rotation of the input
shape. Because CRS-R's entire histogram is built relative to that axis, the descriptor is
**not perfectly rotation-invariant for such symmetric shapes** — this is documented in the
project as a known limitation (PDF eq. 22), not something to be quietly "fixed," since there
genuinely is no principled unique axis to fall back on for a perfectly isotropic shape.

---

## PART 2 — CRS-A (angular / azimuthal Fourier spectrum around a principal axis)

### 1. Why this formula was chosen

Many machined parts carry **repeating angular features around their spin axis**: a hex
bolt head repeats every 60°, a 6-bolt flange repeats every 60°, a 4-slot coupling repeats
every 90°, a splined shaft repeats many times per revolution. The retrieval-relevant fact
about such a part isn't the *absolute* angular position of any one feature (which depends
on an arbitrary choice of "zero angle" when the part was modeled/scanned) but the **order of
rotational symmetry** — how many times the pattern repeats per full turn. CRS-A is built to
extract exactly that number (and its strength) directly from geometry, without ever needing
to know where the modeler happened to put "angle zero."

The approach: compute each surface point's azimuthal angle around the chosen axis, build an
angular histogram over 0–360°, and take its Discrete Fourier Transform (DFT). A DFT
decomposes any repeating (periodic) signal into a sum of pure, single-frequency "rhythms" —
much like breaking a musical chord apart into its individual notes. A 6-fold-symmetric bolt
pattern turns into a strong spike at frequency m = 6 in that decomposition (plus weaker
harmonics at 12, 18, …), independent of which angle the histogram happened to start
counting from, because a DFT's magnitude spectrum is invariant to where the periodic signal
is "cut open" (a circular shift in angle only changes the *phase* of each frequency
component, not its *magnitude*). This solves the retrieval problem of matching parts that
share the same rotational-feature count (same bolt-circle order, same number of splines)
even though they were modeled or scanned starting from different, unrelated zero angles.

### 2. Sources (3, all free-PDF / open-access)

1. **Zhang, D., Lu, G. (2002). "A Comparative Study on Shape Retrieval Using Fourier
   Descriptors with Different Shape Signatures."** Gippsland School of Computing and
   Information Technology, Monash University (conference paper, widely cited, ~474
   citations for the closely related companion paper "Shape Retrieval Using Fourier
   Descriptors").
   Free PDF: https://cis.temple.edu/~lakaemper/courses/cis595_2004/papers/fourierShape.pdf
   (mirror: https://www.academia.edu/29296988/A_Comparative_Study_on_Shape_Retrieval_Using_Fourier_Descriptors_with_Different_Shape_Signatures)
   — states plainly that "rotation invariance of the Fourier Descriptors is achieved by
   ignoring the phase information and by taking only the magnitude values," which is
   exactly CRS-A's "take |â_q(m)|, discard phase" design; the paper also compares different
   underlying shape signatures (the function you take the DFT of), directly analogous to
   CRS-A's choice of an azimuthal surface-area histogram as its signal.

2. **Lee, S., Collins, R. T., Liu, Y. (2008). "Rotation Symmetry Group Detection via
   Frequency Analysis of Frieze-Expansions."** *IEEE Conference on Computer Vision and
   Pattern Recognition (CVPR) 2008*, pp. 1–8. DOI: 10.1109/CVPR.2008.4587831.
   Free PDF: https://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/IEEE_CVPR_2008/data/papers/491.pdf
   (abstract/landing page: https://publications.ri.cmu.edu/rotation-symmetry-group-detection-via-frequency-analysis-of-frieze-expansions)
   — converts rotational symmetry *order* (fold number) detection into a frequency-analysis
   problem: once a periodic angular signal is built around a center, its Fourier/frequency
   spectrum directly reveals which rotational fold orders are present and how strongly,
   which is precisely the "a hex bolt head shows a strong peak at m = 6" interpretation
   CRS-A relies on.

3. **Ankerst, M., Kastenmüller, G., Kriegel, H.-P., Seidl, T. (1999). "3D Shape Histograms
   for Similarity Search and Classification in Spatial Databases."** In *Advances in
   Spatial Databases (SSD '99)*, LNCS 1651, Springer, pp. 207–226.
   Free PDF: https://www.cs.jhu.edu/~misha/Papers/Ankerst99.pdf
   — included again here because its "sector histogram" (binning surface by azimuthal
   angle around an axis, into angular wedges) is the direct geometric precursor of the raw
   angular histogram that CRS-A feeds into the DFT; CRS-A can be read as "take Ankerst's
   sector histogram, then Fourier-transform it and keep only the magnitude" to add rotation
   invariance that the raw sector histogram itself does not have.

### 3. What can be changed (design-space menu for CRS-A)

- **Number of Fourier coefficients retained.** Currently m = 1..128 (dim 128, no histogram
  dims). Keeping fewer coefficients (e.g. only m = 1..32) captures coarse symmetry orders
  (bolt circles, flats) and is more robust to high-frequency sampling noise; keeping more
  resolves finer repeating detail (e.g. fine splines/knurling) but amplifies sensitivity to
  mesh-sampling jitter at high frequencies.
- **Azimuthal histogram resolution before the DFT.** The angular histogram's bin count sets
  the Nyquist ceiling on which symmetry orders are even representable (e.g. you cannot
  resolve m = 100-fold symmetry with only 64 angular bins). A coarser pre-DFT histogram is
  cheaper and smoother but caps the highest detectable fold order; a finer one raises that
  ceiling at the cost of noisier high-frequency bins from point-sampling variance.
- **Magnitude-only vs. also using phase.** CRS-A currently discards phase entirely (keeps
  only `|â_q(m)|`, normalized by `|â_q(0)|`) specifically to gain invariance to "which angle
  you called zero." An alternative is a *phase-preserving* Fourier descriptor (as explored
  for 2D contour retrieval) that keeps relative phase differences between coefficients,
  which can add discriminative power (e.g. distinguishing a pattern from its mirror/rotated
  arrangement) at the cost of needing an explicit, consistent rotation-alignment step before
  comparison — reintroducing the very ambiguity magnitude-only was designed to avoid.
  Phase-preserving variants are an active alternative design in the Fourier-descriptor
  literature (e.g. "phase preserving Fourier descriptor for shape-based image retrieval,"
  ScienceDirect, Pattern Recognition Letters 2016).
- **Normalization term.** Dividing by `|â_q(0)|` (the DC/average term) gives invariance to
  how much total surface area the part has — alternatives include normalizing by the total
  L2 energy of the spectrum (Parseval-style normalization) or not normalizing the DC term at
  all and instead normalizing the whole histogram to unit area before the DFT.
- **What signal gets Fourier-transformed.** CRS-A's signal is "surface area per azimuthal
  bin." Alternatives used elsewhere include a boundary/silhouette radius-vs-angle signature
  (classic 2D Fourier-descriptor style, as in Zhang & Lu's shape signatures), a normal-
  direction histogram around the axis, or a curvature-weighted azimuthal histogram — each
  changes what kind of repeating feature the descriptor is most sensitive to.

### 4. How it works — pipeline breakdown

1. **Axis selection.** Identical to CRS-R: an eigen-decomposition of the point-sample
   covariance picks a principal axis `e_a` through centroid `c` (same PDF eq. 22
   construction, same ambiguity for isotropic shapes).
2. **Azimuthal angle computation.** For each of n = 2×10⁵ sampled points, project the
   point's offset from the axis into the plane perpendicular to `e_a` and compute its angle
   around that plane (0°–360°) — this is the point's "clock position" when looking straight
   down the spin axis.
3. **Angular histogramming.** Bin all sampled points' azimuthal angles into a fixed set of
   angular bins, weighting by the surface area each point represents, producing a periodic
   function of angle: "how much surface area sits at each angular position around the
   axis." A part with 6 evenly spaced bolt holes produces 6 evenly spaced bumps in this
   function.
4. **Discrete Fourier Transform (DFT).** Treat the angular histogram as one full period of a
   repeating signal and decompose it into its frequency components. In plain language: a
   DFT is a way of breaking a repeating pattern into its component rhythms, the way breaking
   a musical chord apart reveals the individual notes that make it up. Each "note" here is a
   candidate fold-count m (m = 1 means the pattern repeats once per revolution, m = 6 means
   six times per revolution, etc.); the DFT produces one complex number `â_q(m)` per
   candidate fold-count, whose size says how strongly that fold-count is present in the
   shape and whose angle (phase) says where around the circle that pattern happens to start.
5. **Keep magnitude, drop phase, normalize.** The descriptor keeps only the *sizes*
   `|â_q(m)|` of these complex numbers for m = 1..128, discarding their phase angles
   entirely, and divides every size by `|â_q(0)|` (the m = 0 "DC"/average term, representing
   the total amount of surface regardless of angle). Dropping phase is exactly what makes
   the descriptor rotation-invariant about the axis: rotating the part about `e_a` only
   shifts *where* the angular histogram's pattern starts (a phase shift in Fourier terms),
   it never changes *how strong* each fold-count is present (the magnitude) — so two
   otherwise-identical parts scanned starting from different "angle zero" positions produce
   the same CRS-A vector. Dividing by the DC term normalizes away how much total surface
   area the part has, leaving a pure "shape of rotational pattern" signature.

Translation/scale/mirror invariance: translating along or rotating the frame around `e_a`
leaves azimuthal angles (and hence the histogram and its Fourier magnitudes) unchanged by
construction; uniform scaling doesn't change angles at all; mirroring reverses the direction
angles are measured in, which reverses frequency sign but not magnitude, so `|â_q(m)|` is
unaffected — matching the "T R S M" invariance flags, again **except** for the same
axis-selection ambiguity described below.

### 5. Plain-language symbol glossary

| Symbol | Full name | What it physically represents | Effect of changing it |
|---|---|---|---|
| `e_a`, `c` | principal axis, centroid | Same as in CRS-R: the chosen spin direction and center the angle is measured around | A different axis choice reorganizes which features count as "around the axis" vs. "along it," changing which repeating pattern (if any) the histogram picks up. |
| azimuthal angle | angle around the axis | A point's "clock position" (0°–360°) when looking straight down the spin axis — like reading where on a dial a feature sits | The *starting point* (what's called 0°) is arbitrary and differs between scans/models — this is exactly the ambiguity the Fourier-magnitude step is designed to remove. |
| angular histogram | — | A 360°-wide tally of "how much surface area is at each angle" — the raw repeating signal before the Fourier step | Finer angular bins resolve finer repeating detail (more spokes/splines) but need more samples to stay smooth; coarser bins are robust but blur fine repeating features together. |
| DFT (Discrete Fourier Transform) | frequency decomposition | A method for breaking a repeating pattern into its component rhythms — like splitting a musical chord into its individual notes | This is a fixed mathematical transform, not a tunable choice; what *can* be tuned is which "notes" (frequencies m) are kept afterward. |
| `m` | frequency / fold number | Which repeating rhythm is being measured: m = 6 asks "how strongly does this pattern repeat 6 times per full turn" — e.g. a hex bolt head rings loudly at m = 6 | Keeping only low m values detects coarse symmetry (hex heads, bolt circles); keeping high m values detects fine repeating texture (splines, knurling) but is noisier. |
| `â_q(m)` (a-hat sub q of m) | complex Fourier coefficient | The "how much of rhythm m is present, and where around the circle it starts" number that the DFT produces for each candidate fold count | Its size (magnitude) is what's kept; its angle (phase) is thrown away — see below. |
| `\|â_q(m)\|` | Fourier magnitude | Just the *strength* of fold-pattern m, with "where it starts" removed | This is the part of the Fourier coefficient that doesn't change when the part is rotated about the axis — it is what makes CRS-A rotation-invariant about `e_a`. |
| phase (discarded) | Fourier phase angle | The "where around the circle this rhythm starts" information | Throwing this away is a deliberate choice for rotation invariance; keeping it (see Part 3) would add detail but reintroduce dependence on an arbitrary zero-angle choice, requiring an explicit alignment step to remove again. |
| `\|â_q(0)\|` | DC / zero-frequency term | The plain average amount of surface area around the whole circle, with no pattern | Dividing by this removes the effect of "how much total surface this part has," leaving a pure shape-of-pattern signature; using a different normalizer (e.g. total spectral energy) would normalize differently. |
| 128 | number of retained frequencies (m = 1..128) | How many different fold-counts are checked for | More retained frequencies can represent finer repeating detail but add noise-sensitive dimensions; fewer keeps only coarse, robust symmetry information. |

**Shared gotcha (same as CRS-R, PDF eq. 22):** CRS-A inherits the exact same axis-selection
problem as CRS-R, because both start from the same eigen-decomposition of the point-sample
covariance matrix to pick `e_a`. For a shape whose point distribution is rotationally
symmetric or isotropic in all directions — a cube, a sphere, a regular polyhedron — there is
no single eigenvector that the covariance matrix "prefers": any direction within the
degenerate eigenspace is an equally correct principal axis. The eigensolver still returns
*some* specific vector (due to floating-point tie-breaking / its internal iteration order),
but that particular choice is arbitrary and not guaranteed to rotate consistently with the
shape. Since the entire azimuthal angle computation — and therefore the whole angular
histogram and its Fourier spectrum — depends on exactly which axis was picked, CRS-A (like
CRS-R) is **not perfectly rotation-invariant for such highly symmetric shapes**. This is
explicitly documented in the project (`CLAUDE.md`, "Axis-based blocks" decision; PDF eq. 22)
as an accepted, known limitation rather than a bug: there is no principled way to make the
choice non-arbitrary when the underlying geometry genuinely has no preferred axis, short of
switching to a fundamentally different (non-PCA) axis-selection rule, which the project has
not adopted.

---

## Summary table

| | CRS-R | CRS-A |
|---|---|---|
| Measures | Perpendicular distance from each surface point to the chosen axis, histogrammed | Azimuthal angle of each surface point around the chosen axis, histogrammed, then Fourier-transformed |
| Captures | "How thin/fat is the part at each radius from the spin axis" — turning/revolution profile | "How many-fold rotationally symmetric is the part around the spin axis" — bolt-circle/spline/flat count |
| Output form | 128-dim histogram, Hellinger metric | 128-dim normalized Fourier-magnitude spectrum, L2 metric |
| Rotation-about-axis invariance mechanism | Distance to the axis line doesn't depend on angle around it | DFT magnitude doesn't depend on where the angular signal starts (phase discarded) |
| Shared limitation | Both depend on the same PCA-style axis choice (PDF eq. 22), which is ambiguous — and therefore not perfectly rotation-invariant — for isotropic/symmetric shapes (cube, sphere, regular solids) |

## Gaps / notes for the report writer

- No source was found that documents the *exact* CRS-R/CRS-A formulation (axis-distance
  histogram feeding Hellinger metric; azimuthal-histogram-DFT feeding normalized-magnitude
  L2 metric) as a single named descriptor in the literature — these appear to be the
  project's own synthesis of (a) Ankerst-style axis-relative shape histograms and (b)
  Fourier-descriptor rotation-invariance tricks from 2D contour/image retrieval, adapted to
  3D CAD parts. The three sources per descriptor substantiate each *component idea*
  (axis-relative histograms; PCA axis ambiguity; Fourier magnitude-for-rotation-invariance;
  Fourier-frequency-for-fold-order detection) rather than one paper describing the combined
  descriptor verbatim.
- The Zhang & Lu (2002) PDF's exact publication venue (which specific conference
  proceedings) could not be fully confirmed beyond "Gippsland School of Computing and
  Information Technology, Monash University" conference paper, ~2002; multiple closely
  related Zhang/Lu Fourier-descriptor papers exist from the same research group and year,
  so the precise venue name should be treated as approximate if cited formally.
