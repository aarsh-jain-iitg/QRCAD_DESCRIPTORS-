# QRCAD: the maths behind all fifteen shape descriptors

**A printed reference for the 781-dimensional training-free CAD/STL retrieval vector.**
Every formula in this document has been checked line-by-line against the shipped code in
`src/descriptors/`. Where the earlier research notes, the design PDF, or `CLAUDE.md`
disagree with the code, **the code wins** and the difference is flagged in italics.

Last verified against the repository on 2026-11-24.

---

## How to read this document

You are about to read fifteen chapters of mathematics. This section gives you the
vocabulary that all fifteen share, so that each chapter can get straight to its own idea.
Read this once; after that you can jump to any single chapter and it will make sense on
its own.

### What a descriptor is, and what the feature vector is

A **descriptor** is a recipe that turns one 3D part into a short, fixed-length list of
numbers. "Fixed-length" is the important word: a 900-triangle bracket and a 900,000-triangle
turbine housing must both come out as a list of exactly the same length, otherwise you
cannot compare them. That list of numbers is called a **feature vector**, or just a
**vector**. Each number in it is called a **dimension** or **dim**.

QRCAD runs fifteen independent descriptors on every part. Their fifteen little vectors are
glued end-to-end into one long vector of **781 numbers**. Searching the database then means:
take the query part's 781 numbers, and find the stored parts whose 781 numbers point in the
most similar direction. No training, no labels, no neural network — just geometry measured
the same way every time.

A critical design rule of this project: **a descriptor never looks at the class label.**
Labels exist only to score how well retrieval worked.

### T, R, S, M — the four invariances

Every chapter lists which of four transformations the descriptor is blind to. "Blind to"
means: do this to the part, and the descriptor's numbers do not change.

| Tag | Name | What you physically do to the part | Why you want blindness to it |
|---|---|---|---|
| **T** | translation | slide the part somewhere else without turning it | the same bracket exported with a different origin must still match |
| **R** | rotation | turn the part to a different orientation | a shaft modelled lying down must match the same shaft modelled standing up |
| **S** | scale | make the part uniformly bigger or smaller | a part exported in inches must match itself exported in millimetres |
| **M** | mirror (reflection) | flip the part into its mirror image, like a left hand becoming a right hand | a left-hand and right-hand bracket are the "same kind of part" for retrieval |

Most descriptors get T, R and M **for free**, because they are built out of quantities that
simply do not care: a *distance between two points*, an *angle between two directions*, a
*count of holes*. None of those change if you slide, turn, or mirror the whole part. Scale
invariance (S) is the one that almost always has to be *forced*, by dividing by a reference
length — see $D_\varnothing$ below.

Two descriptors carry an asterisk, honestly documented in `CLAUDE.md`:

- **CRS-R, CRS-A and PHD** all choose a single axis from the part's own point spread. When
  a part is equally fat in all three directions (a cube, a sphere, a regular polyhedron),
  there is no mathematically preferred axis, and the eigen-solver's arbitrary tie-break
  leaks into the result. For such parts these three blocks are **not** rotation invariant.
  This is a real limitation, not a bug to be quietly patched: for a perfect cube there
  genuinely is no principled "correct" axis to pick.
- **PAF** is exactly T/R/S/M invariant in every one of its 31 numbers **except one**: the
  direction-spread entropy $H$, which is computed on a fixed grid of 2562 directions pinned
  to world axes. Turning the part shuffles its normals between neighbouring grid cells, so
  $H$ wobbles slightly. The project's invariance tests allow 0.02 of drift on it.

### Histogram dims versus scalar dims

Inside each descriptor's vector, the dimensions come in two flavours, and the first
`n_hist` of them are always the histogram ones.

A **histogram** answers "how was this quantity distributed across the part?" You measure
some number (a distance, an angle, a thickness) at twenty thousand places, slice the range
of possible values into bins, and count how many measurements landed in each bin. Divide
every count by the total so the bins sum to 1, and you have a **probability histogram** —
a shape "profile" that is independent of how many measurements you took.

A **scalar dim** is a single summary number that is not a bin count: a skewness, a total
crease length, a flat-area share, a count of bodies. These are not probabilities and they
live on wildly different numeric scales (a body count of 3 versus a skewness of 0.02), so
they get treated differently in fusion (see below).

Of QRCAD's 781 dimensions, **527 are histogram dims** and **254 are scalar dims**.

### Hellinger versus L2, and why histograms use Hellinger

Every histogram block in this codebase is stored **square-rooted**. If a bin holds
probability $h_k$, the stored number is $\sqrt{h_k}$. This is called the **Hellinger
embedding**, and it exists for one beautifully practical reason:

$$\langle \sqrt{h}, \sqrt{h'} \rangle = \sum_k \sqrt{h_k}\,\sqrt{h'_k} = \text{BC}(h, h')$$

That is, **the plain dot product of two square-rooted histograms is exactly the
Bhattacharyya coefficient** between the two original distributions: 1 when they are
identical, 0 when they share no mass at all, and smoothly in between. So the search index
can do the cheapest possible thing — a dot product — and get a statistically principled
distribution-overlap score for free. This is implemented in `base.py::hellinger()`.

Descriptors whose output is *not* a probability distribution are tagged **l2** instead:
SHPS (energies per angular scale), NCF (signed correlations that can go negative), LBE
(log-frequencies that can go negative), T1 (counts), CRS-A (Fourier magnitudes), PAF
(eigenvalue ratios). These are compared with ordinary Euclidean distance, which on
unit-length vectors ranks identically to cosine similarity.

### $D_\varnothing$, the part diameter, and why nearly everything divides by it

$D_\varnothing$ (written `D_diam` in the code, pronounced "D-diameter") is **the longest
straight-line distance between any two points on the part** — a bolt's length, a flange's
outer diagonal. It is QRCAD's single reference length, computed once per part in
`preprocessing.py::diameter`.

*Implementation detail worth knowing:* it is not computed exhaustively. The code starts at
the sample point farthest from the centroid, then repeatedly jumps to the farthest sample
from wherever it currently is (the "double-normal iteration"), keeping the largest distance
seen. This matches the exact convex-hull diameter to about 0.02% at linear rather than
quadratic cost.

Almost every length-like quantity in this document is divided by $D_\varnothing$; areas are
divided by $D_\varnothing^2$; volumes by $D_\varnothing^3$. That division is what delivers
the **S** in T/R/S/M: a part and its scaled copy produce identical numbers. Two descriptors
use a different size reference because it suits them better — DAD and Curvature normalise
by $\sqrt{A}$ and $\sqrt{A/4\pi}$ respectively, where $A$ is total surface area — and D1
normalises by its own sample maximum.

(Separately, the whole mesh is pre-scaled on load by the `scale_rule` setting, by default
`rms_radius`, so that the welding tolerance behaves the same for a 1 mm part and a 1 m part.
Because every descriptor re-normalises internally, this pre-scaling does not change any
output.)

### What "n = 2e4 samples" means in practice

Nine of the fifteen descriptors do not look at the mesh triangles directly. Instead they
work on a cloud of **20,000 points scattered evenly over the part's outer surface**, each
carrying the outward normal of the triangle it landed on. "Evenly" means **area-weighted**:
a triangle that is ten times bigger receives about ten times as many points. This matters
enormously for CAD meshes, where a single huge flat face might be two triangles and a small
fillet might be two hundred — sampling per-vertex instead would let the fillet drown out the
face, which is a meshing artefact, not a shape property.

The sampling is **deterministic**: the generator is seeded by `(seed, 0x5A4D, n)`, so the
same part always yields the same 20,000 points regardless of which descriptors ran first.
Repeated runs give byte-identical vectors, which is what makes the content-addressed cache
possible.

Practically: more points means smoother, less noisy histograms (noise falls as $1/\sqrt{n}$)
at linearly more compute. 20,000 is the PDF's recommendation and the project's default.
CRS-A alone draws a bigger pool of 200,000, because it slices points into four radial rings
and then into 256 angular bins — 1024 cells that each need enough points to be meaningful.

Some descriptors instead run **exactly** over the whole mesh, with no sampling at all:
SHPS (every triangle), DAD (every edge), T1 (every vertex/edge/face), PHD (every simplex),
PAF (every triangle), LBE (every vertex). These are reproducible by construction but their
cost and numerical behaviour depend on triangulation density in a way the sampled ones do not.

### The fusion step: block transform, z-scoring, $\sqrt{w}$, L2 (project equation 31)

This is the one piece of maths that touches all fifteen descriptors, so it is worth
understanding once. Given a part's fifteen raw vectors, the pipeline does this
(`orchestrator.py::IndexState.block` and `.fuse`):

**Step 1 — leave histogram dims alone.** The first `n_hist` dims of each block are already
square-rooted probabilities. Touching them would destroy the Bhattacharyya property. So
they pass straight through.

**Step 2 — z-score the scalar dims against the database.** For each scalar dim, the pipeline
computes the mean $\mu$ and standard deviation $\sigma$ **over the whole database**, then
replaces the raw value $x$ with

$$z = \frac{x - \mu}{\sigma}$$

In plain words: "how many standard deviations above or below typical is this part on this
one measurement?" This is what makes a body count of 3 and a skewness of 0.02 comparable at
all. (A consequence worth naming: the statistics are fitted on the full database, so
evaluation in this project is *transductive* — the z-score stats have seen the test parts'
geometry, though never their labels.)

**Step 3 — make each block unit length.** Each of the fifteen blocks is divided by its own
L2 norm. Without this, CRS-A's 128 numbers would simply shout louder than T1's 4 numbers
just by having more of them.

**Step 4 — weight by $\sqrt{w}$ and concatenate.** Each block $b$ is multiplied by
$\sqrt{w_b}$, where $w_b$ is that descriptor's weight from `[pipeline.weights]` (all 1.0 by
default), and the fifteen blocks are glued into one 781-long vector.

**Step 5 — make the whole 781-vector unit length.** Final L2 normalisation.

The square root in step 4 is not cosmetic. It is there so that the dot product of two
fused vectors comes out as the *weighted average of the per-block similarities*:

$$\langle x, x' \rangle = \frac{\sum_b w_b \langle \hat{x}_b, \hat{x}'_b \rangle}{\sum_b w_b}$$

So one dot product in one FAISS index gives you exactly the weighted multi-descriptor score
you wanted, with no per-block search loop. That is project equation 31.

(An alternative fusion mode, `rank_fusion`, skips all of this and instead does reciprocal
rank fusion $\sum_b w_b/(60 + \text{rank}_b)$ over fifteen separate exact rankings. It is
slower but immune to scale pathologies in any one block.)

### Summary table of all fifteen descriptors

| # | Name (config key) | dim | n_hist | Metric | Invariances | What it captures, in one phrase |
|---|---|---|---|---|---|---|
| 1 | D1 radial distance (`d1`) | 32 | 32 | hellinger | T R S M | how far surface material sits from the part's centre |
| 2 | D2 pairwise distance (`d2`) | 32 | 32 | hellinger | T R S M | the part's overall bulk and proportions |
| 3 | Triangle A3–D3 (`triangle`) | 64 | 64 | hellinger | T R S M | spikiness (angles) and patch size (areas) of random triangles |
| 4 | D4 tetrahedron volume (`d4`) | 33 | 32 | hellinger | T R S M | how three-dimensionally "full" versus shell-like the part is |
| 5 | SHPS orientation spectrum (`shps`) | 15 | 0 | l2 | T R S M | the directional pattern of surface facing, by angular scale |
| 6 | NCF normal correlation (`ncf`) | 32 | 0 | l2 | T R S M | at what distance the surface stops being locally parallel |
| 7 | LBE Laplace–Beltrami (`lbe`) | 30 | 0 | l2 | T R S M | the part's natural vibration frequencies — its "shape DNA" |
| 8 | DAD dihedral angle (`dad`) | 38 | 36 | hellinger | T R S M | how much sharp-edged, creased, machined structure the part has |
| 9 | Curvature shape index (`curvature`) | 97 | 96 | hellinger | T R S M | what kinds of smooth bumps, saddles and pits cover the surface |
| 10 | CRS-R ring profile (`crs_r`) | 128 | 128 | hellinger | T R S M (axis caveat) | the turned/lathe profile: how much material sits at each radius |
| 11 | T1 genus / topology (`t1`) | 4 | 0 | l2 | T R S M | bodies, through-holes, sealed cavities, open mesh rims |
| 12 | PHD persistent homology (`phd`) | 77 | 75 | hellinger | T R S M (axis caveat) | how prominent each topological feature is, across all scales |
| 13 | CRS-A angular spectrum (`crs_a`) | 128 | 0 | l2 | T R S M (axis caveat) | rotational repeat counts: hex heads, bolt circles, gear teeth |
| 14 | PAF planar families (`paf`) | 31 | 0 | l2 | T R S M ($H$ approx. R) | faceted-versus-round, and families of parallel flat faces |
| 15 | MTS wall thickness (`mts`) | 40 | 32 | hellinger | T R S M | thin-shell versus chunky-solid material distribution |

**Total: 781 dimensions**, of which 527 are histogram dims and 254 are scalar dims.

---

## 1. D1 — radial distance distribution

**File:** `src/descriptors/d1_radial_distance.py` · **version 1** · **dim 32** ·
**n_hist 32** · **metric hellinger** · **T R S M**

$$\hat{d}_i = \frac{\lVert p_i - c \rVert}{\max_j d_j}, \qquad
\text{output} = \sqrt{\text{hist}_{32}\!\left(\hat{d};\,[0,1]\right)}$$

### Why this formula

The whole family of "shape distribution" descriptors — D1, D2, Triangle, D4 — rests on one
liberating insight from Osada, Funkhouser, Chazelle and Dobkin: **you do not need to
understand a shape to compare it.** You just need to turn it into a probability
distribution of some simple measurement, and then compare distributions statistically
([Osada et al., SMI 2001](https://www.cs.princeton.edu/~funk/smi01.pdf)).

The problem they were escaping is worth stating plainly, because it is still the problem
QRCAD faces. Before shape distributions, matching two 3D models meant either (a) building a
global parametrisation of each surface — hopeless for arbitrary STL meshes with holes,
multiple bodies, or non-manifold junk — or (b) aligning the two models into a common pose
first, which is expensive, and *ambiguous* exactly for the near-symmetric parts that fill
mechanical CAD libraries. A distribution built from randomly sampled points sidesteps both.
It works on anything you can scatter points on, and because the measured quantity is itself
rotation- and mirror-blind, you get R and M invariance without ever computing a pose.

D1 specifically asks the simplest possible question: **how far is each surface point from
the part's centre?** The centroid is chosen as the reference point because it is the one
"landmark" every shape has for free — no feature detection, no user input, and it moves with
the part so translation invariance is automatic. The resulting histogram directly reads out
how material is spread radially: a ball puts everything in the top bin (every surface point
is equidistant from the centre); a cube spreads over roughly $[0.58, 1]$, because
$1/\sqrt{3} \approx 0.577$ is the ratio of face-centre distance to corner distance; a long
thin bracket gives a wide, lumpy profile.

Its retrieval job in the fused vector is to be the cheap, almost-free radial companion to
D2. It costs one `norm` call over 20,000 points.

### Where it came from

1. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2001). "Matching 3D Models with
   Shape Distributions." *Proc. Shape Modeling International (SMI) 2001*.**
   Free PDF: [cs.princeton.edu/~funk/smi01.pdf](https://www.cs.princeton.edu/~funk/smi01.pdf)
   — introduces D1 as one of five candidate shape functions and argues why
   distance-based distributions make good signatures.
2. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2002). "Shape Distributions."
   *ACM Transactions on Graphics*, 21(4), 807–832.**
   Free PDF: [cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf](https://www.cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf)
   — the extended journal version, with the fuller statistical justification for
   histogramming a scalar shape function and the formal invariance claims.
3. **Li, B., Lu, Y., Godil, A., et al. (2013). "SHREC'13 Track: Large Scale Sketch-Based 3D
   Shape Retrieval." *Eurographics Workshop on 3D Object Retrieval (3DOR) 2013*.**
   Free PDF (NIST): [tsapps.nist.gov/publication/get_pdf.cfm?pub_id=913607](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=913607)
   — defines and benchmarks a centroid-distance descriptor as one of its retrieval
   features, i.e. a direct downstream user of the D1 idea.

### How it works, part by part

Walk the formula left to right.

**Stage 1 — capture the raw geometry: $\lVert p_i - c \rVert$.**
Take each of the 20,000 area-weighted surface sample points $p_i$ and measure its
straight-line distance to the centroid $c$. In code:
`d = np.linalg.norm(mesh.samples.points - mesh.centroid, axis=1)`.
The centroid used is the **area-weighted surface centroid**
$c = \sum_t A_t b_t / A$ (triangle areas $A_t$ times triangle barycentres $b_t$), not the
solid-volume centroid — a deliberate choice that keeps it consistent with the area-weighted
sampling the rest of the pipeline uses.

**Stage 2 — translation invariance, for free.** The centroid is computed *from this part*,
so it slides with the part. Distances to it never change when you move the part.

**Stage 3 — rotation and mirror invariance, also for free.** A distance between two points
is a single number with no direction in it. Turning the coordinate frame cannot change it;
mirroring cannot change it. Nothing in the code enforces this; it falls out of using
$\lVert\cdot\rVert$.

**Stage 4 — normalise for scale: divide by $\max_j d_j$.**
Here D1 is deliberately different from its three siblings. Instead of dividing by the part
diameter $D_\varnothing$, it divides by **the largest centroid-distance in its own sample**,
`dmax = float(d.max())`. Every value is pushed into $(0, 1]$, with exactly one sample
sitting at 1.0 by construction. If every sample coincides with the centroid (a degenerate
mesh), the code raises `DescriptorError`.

**Stage 5 — bin and aggregate: 32 equal-width bins on $[0, 1]$.**
`hellinger_hist(d / dmax, 32, 0.0, 1.0)`. Counts are divided by their total, giving
probabilities, then square-rooted. Values outside $[0,1]$ would be clipped into the end
bins, though by construction none are.

**Stage 6 — reduce to scalars: none.** All 32 dims are histogram dims
(`self.dim = self.n_hist = 32`). D1 contributes nothing to the z-scored scalar pool. In
fusion it is left as-is, L2-normalised, and weighted.

### What you could change

- **The reference point.** The centroid is the pose-free, cheap choice. Alternatives in the
  literature: the bounding-box centre (sensitive to one stray vertex), the medial-axis
  centre (expensive, but genuinely "inside" the material for C-shaped parts), or a
  semantic CAD landmark such as a bore axis or mounting-hole centre (meaningful within one
  part family, useless across families).
- **The normalising constant — the single most questionable choice in this descriptor.**
  Using the sample's own maximum makes the scale reference *itself a random variable* drawn
  from the same 20,000 points. One unlucky draw that misses the true farthest tip shifts the
  entire histogram's scale. Dividing by $D_\varnothing$ (as D2, Triangle and D4 do), by the
  RMS radius, or by the 99th-percentile radius would all be more stable across repeated
  sampling of the same mesh.
- **Sample count.** 20,000 now; histogram variance scales as $1/n$. Thin features need more
  points to appear at all.
- **Sampling distribution.** Area-uniform (current) versus vertex-uniform (biased by
  tessellation density — generally wrong for CAD) versus volumetric interior sampling
  (changes the descriptor's meaning entirely for hollow versus solid parts).
- **Bin count.** 32 now. More bins resolve finer radial structure but make each bin noisier
  and the vector longer.
- **Comparison metric.** Hellinger/Bhattacharyya here. Osada et al. originally compared
  Minkowski $L_p$ distances on the *cumulative* distribution; $\chi^2$ and Earth Mover's
  Distance are the other standard options. EMD is far more forgiving of a histogram that
  has merely *shifted* by a bin, because it knows bins have an order — but it is much more
  expensive for millions of comparisons.
- **Non-uniform sampling by saliency.** Biasing samples toward high-curvature regions would
  make D1 notice small but functionally important features (bosses, slots) that currently
  get diluted across a large flat face.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $p_i$ | sample point $i$ | one of 20,000 dots scattered evenly over the part's outer skin (not inside it) | more dots → smoother, less noisy histogram, linearly slower; too few and small features vanish |
| $c$ | centroid | the part's balance point, computed as the area-weighted average of all triangle centres — where the surface would balance if it were a uniform sheet of metal | a different reference point changes what "far from centre" means and can break pose-independence |
| $\lVert \cdot \rVert$ | Euclidean norm, "length of" | the ordinary straight-line distance you would measure with a ruler; $\lVert p_i - c\rVert$ is the ruler distance from dot $i$ to the centre | this is the raw signal — it is why the descriptor is automatically blind to turning and mirroring |
| $d_i$ | raw radial distance | the same ruler distance, named for use in the formula, in the part's own units | — |
| $\max_j d_j$ | the largest radial distance in the sample | whichever single dot ended up farthest from the centre — usually a corner, tip or protrusion | this is the scale normaliser; it is itself a random draw, so an unlucky sample shifts the whole histogram slightly |
| $\hat{d}_i$ | normalised radial distance | $d_i$ rescaled so the farthest dot reads exactly 1.0 and everything else is a fraction of that | this is what gets binned; it is the step that makes a 1 cm part and a 1 m part identical |
| $\text{hist}_{32}$ | 32-bin histogram | slice $[0,1]$ into 32 equal slots and count what fraction of dots fell in each | more slots = finer radial detail but noisier per-slot counts |
| $\sqrt{\cdot}$ (on the histogram) | Hellinger embedding | store the square root of each bin's probability, so that a plain dot product of two stored vectors measures distribution overlap directly | removing it would break the Bhattacharyya interpretation and force a special distance function in the index |

**Also keep in mind**

- The centroid comes from the *area-weighted* surface, not the enclosed solid. For a part
  with a thin large flange and a chunky small hub, the area-weighted centre sits closer to
  the flange than the mass centre would.
- Normalising by the sample's own maximum is unique to D1 in this codebase. If you ever
  compare D1 numbers against published literature values, check which normaliser that paper
  used.
- D1 is entirely direction-blind. Swinging one arm of a part around the centroid, keeping
  every point's distance to the centre the same, leaves D1 completely unchanged. This is
  by design and is noted in the file's own "known limitations".
- D1 and D2 are drawn from the *same* 20,000-point pool, so their sampling noise is
  correlated. They are not independent measurements of the same part.

---

## 2. D2 — pairwise point-distance distribution

**File:** `src/descriptors/d2_pairwise_distance.py` · **version 1** · **dim 32** ·
**n_hist 32** · **metric hellinger** · **T R S M**

$$\hat{d}_{ij} = \frac{\lVert p_i - p_j \rVert}{D_\varnothing}, \qquad
\text{output} = \sqrt{\text{hist}_{32}\!\left(\hat{d};\,[0,1]\right)}$$

with $S = 2\times10^5$ random pairs drawn from $n = 2\times10^4$ surface samples.

### Why this formula

D2 is the famous one. In Osada et al.'s own experiments across their five candidate shape
functions, **the distribution of distances between pairs of random surface points was the
single most discriminating** ([Osada et al., SMI 2001](https://www.cs.princeton.edu/~funk/smi01.pdf)).

The reason is that pairs see the shape *across itself*, where D1 only sees it *relative to
one centre*. Take three parts with identical volume: a sphere, a flat plate, and a long thin
rod. Their D1 histograms can look confusingly similar. Their D2 histograms do not. The
sphere gives a smooth unimodal hump. The plate gives a mass of short in-plane distances plus
a pronounced edge at its diagonal. The rod gives a long flat tail out to its own length,
because a huge fraction of its point pairs are "one end to somewhere along the length". D2
is, in effect, a statistical fingerprint of the part's proportions.

And like every member of this family, the measured quantity — a distance between two points
— is already translation-, rotation- and mirror-invariant on its own, so full rigid-body
plus mirror invariance comes without ever solving the pose-alignment problem that motivated
the whole approach.

For CAD retrieval specifically, D2 has a documented track record: Cheng et al. built a
mechanical-part similarity system on D2 as its base descriptor, then had to bolt on a
"negative feature decomposition" precisely because D2 alone cannot see internal
pockets and holes well ([Cheng et al., CAD 2011](https://www.researchgate.net/publication/220594182_Shape_similarity_measurement_for_3D_mechanical_part_using_D2_shape_distribution_and_negative_feature_decomposition)).
That weakness is exactly why QRCAD fuses D2 with fourteen other blocks instead of trusting
it alone.

### Where it came from

1. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2001). "Matching 3D Models with
   Shape Distributions." *SMI 2001*.**
   Free PDF: [cs.princeton.edu/~funk/smi01.pdf](https://www.cs.princeton.edu/~funk/smi01.pdf)
   — the original source of D2, and the paper whose experiments found it the most
   discriminating of their five shape functions.
2. **Cheng, H.-C., et al. (2011). "Shape similarity measurement for 3D mechanical part using
   D2 shape distribution and negative feature decomposition." *Computer-Aided Design*,
   43(3).**
   Free PDF (ResearchGate): [researchgate.net/publication/220594182](https://www.researchgate.net/publication/220594182_Shape_similarity_measurement_for_3D_mechanical_part_using_D2_shape_distribution_and_negative_feature_decomposition)
   · ScienceDirect record: [sciencedirect.com/science/article/abs/pii/S0166361510001296](https://www.sciencedirect.com/science/article/abs/pii/S0166361510001296)
   — a CAD/mechanical-part retrieval system built on D2, augmented to discriminate parts
   differing mainly in internal pockets and holes: QRCAD's exact target problem.
3. **Li, Haisheng, et al. (2014). "An Area Weighted Surface Sampling Method for 3D Model
   Retrieval."**
   Free PDF (ResearchGate): [researchgate.net/publication/288772730](https://www.researchgate.net/publication/288772730_An_Area_Weighted_Surface_Sampling_Method_for_3D_Model_Retrieval)
   — studies how the *sampling strategy* feeding a D2-style histogram affects retrieval
   accuracy, and recommends area-weighted rather than vertex-uniform sampling: exactly the
   convention QRCAD already uses.

### How it works, part by part

**Stage 1 — draw the pairs.** `distinct_tuples(rng, n, 200000, 2)` draws 200,000 random
index pairs from the 20,000-point pool, *discarding any pair that repeats a point* (which
would give a distance of zero and pollute the first bin). Roughly $k^2/2n$ of the draws are
dropped this way — about 0.01% for pairs — so the surviving count $S'$ is slightly under
200,000, and the code divides by the surviving count. Each point participates in about 20
pairs on average.

**Stage 2 — capture the raw geometry: $\lVert p_i - p_j \rVert$.**
The straight-line distance between the two points of each pair. In code:
`np.linalg.norm(P[idx[:,0]] - P[idx[:,1]], axis=1)`. There is an optional CUDA path
(`_distances_torch`) that computes the same thing in float64 on the GPU; it is numerically
identical and off by default.

**Stage 3 — T, R, M invariance, for free.** As with D1: a point-to-point distance has no
position, no orientation and no handedness in it.

**Stage 4 — normalise for scale: divide by $D_\varnothing$.**
Every distance is divided by the part diameter, landing in $[0, 1]$, with the pair that
realises the diameter sitting at 1.0.

**Stage 5 — bin and aggregate: 32 equal-width bins on $[0, 1]$.**
`hellinger_hist(d, 32, 0.0, 1.0)` — probabilities, then square-rooted.

**Stage 6 — reduce to scalars: none.** All 32 dims are histogram dims.

### What you could change

- **Pair count $S$ and pool size $n$.** QRCAD draws $S = 2\times10^5$ pairs from
  $n = 2\times10^4$ points, i.e. a tiny random subsample of the
  $\binom{n}{2} \approx 2\times10^8$ possible pairs. More pairs smooth the histogram at
  linear cost. Using *all* pairs would be quadratic and pointless at this accuracy.
- **Sampling strategy.** Area-weighted (current, and recommended by
  [Li et al.](https://www.researchgate.net/publication/288772730_An_Area_Weighted_Surface_Sampling_Method_for_3D_Model_Retrieval))
  versus vertex-uniform (tessellation-biased) versus farthest-point or Poisson-disk
  sampling (more even coverage, fewer points needed for the same accuracy, slower to
  generate than i.i.d. draws).
- **The scale reference.** $D_\varnothing$ is the max pairwise distance. The `scale_rule`
  config already offers `bbox_diagonal`, `rms_radius` and `unit_area` for the pre-scaling
  step; a percentile-based robust diameter (99th percentile rather than maximum) would stop
  one noisy outlier vertex from compressing every distance in the histogram.
- **Binning scheme.** Equal-width bins (current) versus Osada et al.'s equal-probability-mass
  bins (every bin expected to receive the same count for a "typical" shape, so no bin is
  wasted) versus log-spaced bins (useful when most distances cluster near zero).
- **Metric.** Hellinger here; Minkowski-on-the-CDF (original), $\chi^2$, or Earth Mover's
  Distance are the alternatives, with the same trade-off described under D1.
- **Restricting the pair separation — "local D2".** Keeping only *nearby* pairs turns D2
  into a local curvature/texture descriptor; keeping only *far* pairs turns it into a pure
  elongation descriptor. The unrestricted version mixes both scales into one histogram and
  can therefore be dominated by whichever scale has more surface area.
- **Saliency weighting of pairs.** As with D1, uniform random pairs treat a large plain face
  and a small critical slot as equally important.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $p_i, p_j$ | the two points of a pair | two of the 20,000 surface dots, picked at random; different pairs reuse the same dots | a bigger pool means fewer near-duplicate pairs and better coverage of the largest separations |
| $\lVert p_i - p_j \rVert$ | distance between the pair | the ruler distance between the two dots, in the part's own units | this is the raw signal; long "reach-across" parts show a long tail here, compact parts do not |
| $S$ | number of pairs sampled | how many (dot, dot) combinations get measured — 200,000 here | more pairs = smoother histogram, linearly more compute; too few and the histogram becomes unreliable |
| $D_\varnothing$ | part diameter | the longest distance across the whole part — "how big is this thing overall" | a bigger $D_\varnothing$ shrinks every normalised distance together; a badly estimated one shifts the entire histogram as a block |
| $\hat{d}_{ij}$ | normalised pairwise distance | the raw distance as a fraction of the part's overall size, always in $[0,1]$ | this is what gets binned, and the step that delivers scale invariance |
| $\text{hist}_{32}$ | 32-bin histogram | the fraction of the 200,000 pairs whose normalised distance landed in each slot | this is literally the classic "D2 shape distribution" plot: a hump for a sphere, two humps for a dumbbell |
| $\sqrt{\cdot}$ | Hellinger embedding | square-root each bin probability so dot products measure overlap | see the front matter; shared by every histogram block |

**Also keep in mind**

- D2's documented weakness, from the Tangelder & Veltkamp survey, is that **visually very
  different parts can produce nearly identical D2 histograms** by coincidence, because the
  histogram throws away all spatial arrangement. This is the single strongest argument for
  QRCAD's fifteen-block fusion.
- The file's own "known limitations" note names a concrete failure: *a bent bar and a
  straight bar look alike* to D2. Bending redistributes where the material is, but barely
  changes the multiset of pairwise distances.
- D1 and D2 share the same sample pool, so their errors are correlated; adding both buys
  less independent information than adding one of them plus an unrelated block.

---

## 3. Triangle — A3 angle + D3 area distribution

**File:** `src/descriptors/triangle_a3_d3.py` · **version 1** · **dim 64** ·
**n_hist 64** · **metric hellinger** · **T R S M**

$$\theta = \operatorname{atan2}\!\left(\lVert u \times w \rVert,\; u \cdot w\right),
\qquad
a = \sqrt{\frac{\lVert u \times w \rVert}{2\,D_\varnothing^2}}$$

$$\text{output} = \Big[\;\sqrt{\text{hist}_{32}(\theta;\,[0,\pi])}
\;\big|\;
\sqrt{\text{hist}_{32}\!\left(a;\,[0,\sqrt[4]{3}/2\,\right)}\;\Big]$$

where $u = p_2 - p_1$, $w = p_3 - p_1$, and $S = 2\times10^5$ random triples are drawn from
the $n = 2\times10^4$ sample pool.

> *Correction against the research notes.* The notes state that this codebase histograms the
> **un-square-rooted** normalised area $\hat{A} = \tfrac{1}{2}\lVert u\times w\rVert / D_\varnothing^2$,
> and flag that as a deliberate departure from Osada's original D3. **The code does not do
> that.** `triangle_a3_d3.py` line 88 reads
> `a = np.sqrt(0.5 * cross / mesh.diameter ** 2)` — it takes the square root, exactly as
> Osada's D3 prescribes, bringing the quantity back to a length-like scale before binning.
> The histogram's upper limit `SQRT_AREA_MAX = sqrt(sqrt(3)/4) ≈ 0.6580` is the
> square-rooted normalised area of the largest triangle that can fit in a part of diameter
> $D_\varnothing$, namely the equilateral one with side $D_\varnothing$. The `CLAUDE.md`
> table's entry `Â = ½‖u×w‖ / D∅²` describes the *area* that is then square-rooted, not the
> binned quantity. Present the square-rooted version.

### Why this formula

Where D1 uses one point and D2 uses two, A3 and D3 step up to three — because a triangle
formed from three random surface points carries information that no pairwise distance can.

Two things make this worth doing. First, **an angle is already scale-invariant on its own.**
It needs no normalising constant, no diameter, nothing. That makes A3 structurally different
from every distance-based descriptor: it cannot be corrupted by a bad size estimate. Second,
angles separate shape classes that distances cannot. Osada et al. proposed A3 because many
shape families differ in surface "spikiness" long before they differ in size or diameter.
Three points sampled on a spiky, thin-ribbed part land nearly collinear far more often than
three points on a smooth blob, producing a pile-up of near-0° and near-180° angles. A round
part gives a far more even angular spread.

The area term then adds the complementary fact: *how big* were those triangles. A part with
large flat panels produces many large triangles; a part covered in fine detail produces
smaller, more varied ones from the same point spacing.

QRCAD's design choice here is to **compute both from the same sampled triangle and
concatenate them into one 64-dim block**, where Osada et al. keep A3 and D3 as two separate
descriptors with independent weights. The reason is pure economy: the expensive part is
drawing and gathering 200,000 triples, and once you have the cross product and dot product
of $u$ and $w$ you have both the angle and the area for free. The cost is that the retrieval
system can no longer learn that, say, angle statistics matter more than area statistics for
this dataset, because the two share one weight.

Literature support for *combining* an angle with a second quantity in one descriptor comes
from the Tangelder & Veltkamp survey's account of Ohbuchi et al.'s "Absolute Angle-Distance"
histogram, which fuses a distance and an angle into one 2-parameter histogram and
outperformed plain D2 in their evaluation
([Tangelder & Veltkamp, survey](https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf)).

### Where it came from

1. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2001 / 2002). "Matching 3D Models
   with Shape Distributions" (*SMI 2001*) / "Shape Distributions" (*ACM TOG* 21(4)).**
   Free PDFs: [smi01.pdf](https://www.cs.princeton.edu/~funk/smi01.pdf) ·
   [ShapeDistributions.pdf](https://www.cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf)
   — the source of both A3 ("the angle between three random points on the surface") and D3
   ("the square root of the area of the triangle between three random points").
2. **Tangelder, J.W.H., Veltkamp, R.C. (2004 / 2008). "A Survey of Content Based 3D Shape
   Retrieval Methods." *SMI 2004*; extended in *Multimedia Tools and Applications* 39(3).**
   Free PDF: [cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf](https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf)
   — discusses Ohbuchi et al.'s Absolute Angle-Distance histogram, an explicit
   angle-plus-second-quantity extension of D2/A3 that beat plain D2; also the canonical
   statement of the whole family's limitations.
3. **Zou, K.S., et al. (2011). "3D model retrieval approach by using fuzzy shape
   distributions." *Scientific Research and Essays* (open access).**
   Free full-text PDF: [academicjournals.org/journal/SRE/article-full-text-pdf/0AEE97839261](https://academicjournals.org/journal/SRE/article-full-text-pdf/0AEE97839261)
   — proposes replacing hard histogram bin edges with fuzzy/soft bin membership for
   angle-distance shape distributions, directly addressing the bin-edge sensitivity that
   QRCAD solves differently (hard bins here, soft bins in DAD).

### How it works, part by part

**Stage 1 — draw the triples and build two edge vectors.**
`distinct_tuples(rng, n, 200000, 3)` draws 200,000 triples with no repeated point. For each
triple, the code forms the two sides meeting at the first corner:
$u = p_2 - p_1$ and $w = p_3 - p_1$.

**Stage 2 — capture the raw geometry: one cross product and one dot product.**
```
cross = np.linalg.norm(np.cross(u, w), axis=1)   # = ‖u × w‖ = 2 × triangle area
dot   = np.einsum("ij,ij->i", u, w)              # = u · w
```
These two numbers contain everything the descriptor needs. $\lVert u \times w\rVert$ is
twice the triangle's area; $u \cdot w$ says how much the two sides point the same way.

**Stage 3 — translation invariance, for free.** Both quantities are built from *differences*
of points. Sliding the whole part changes nothing.

**Stage 4 — rotation and mirror invariance, by taking only the magnitude.**
Rotating the triple rotates $u$ and $w$ together, which leaves $u\cdot w$ untouched and
rotates $u \times w$ without changing its length. Mirroring flips the *direction* of
$u \times w$ (that is the handedness signal) but not its *length* — and the code only ever
uses `np.linalg.norm(np.cross(...))`. **This is the single line that makes the Triangle
descriptor mirror-blind.** If a future version used the signed cross-product component
along some reference direction, M invariance would break.

**Stage 5a — the angle: $\theta = \operatorname{atan2}(\lVert u\times w\rVert, u\cdot w)$.**
`atan2(y, x)` is the "safe" two-argument arctangent: it takes the vertical and horizontal
legs of a right triangle and returns the angle, correctly handling every quadrant and never
dividing by zero. Because the first argument (a cross-product length) is always
non-negative, $\theta$ always lands in $[0, \pi]$ — that is, $0°$ to $180°$ — no matter how
the three points were ordered.

The alternative textbook form $\arccos\!\big((u\cdot w)/(\lVert u\rVert \lVert w\rVert)\big)$
is mathematically identical but numerically fragile: near $0°$ and $180°$ the argument of
`arccos` approaches $\pm 1$ and floating-point rounding pushes it *past* $\pm1$, producing
`NaN`. It also needs guard code for zero-length edges. `atan2` needs neither.

**Stage 5b — the area, scale-normalised and square-rooted:**
$a = \sqrt{\lVert u\times w\rVert / (2 D_\varnothing^2)}$.
Divide twice-the-area by $2D_\varnothing^2$ to get a dimensionless area ratio (areas scale
as length², hence the square on $D_\varnothing$), then take the square root to bring it back
to a length-like scale comparable with D1/D2's distances and D4's cube-rooted volumes. This
is Osada's D3 convention exactly.

**Stage 6 — bin both into 32 bins each, and concatenate.**
$\theta$ goes into 32 equal bins over its natural range $[0, \pi]$. $a$ goes into 32 equal
bins over $[0, \sqrt{\sqrt{3}/4}]$, the maximum reachable value. Both are turned into
probabilities and square-rooted *independently* (so each half sums to 1 before the square
root), then glued into one 64-long vector: angle bins first, area bins second.

**Stage 7 — reduce to scalars: none.** `self.dim = self.n_hist = 64`. The whole block is
histogram dims.

### What you could change

- **Which three-point statistic to keep, and whether to keep them together.** Osada et al.
  keep A3 and D3 as two separately-weighted descriptors. Splitting QRCAD's block in two
  would let the system weight "spikiness" differently from "patch size" — a real and cheap
  improvement to try, since the computation is already shared.
- **Which of the triangle's three angles to use.** A3 as implemented keeps only the angle at
  $p_1$. You could histogram all three interior angles per triangle, tripling the angle
  samples per draw — but they are strongly correlated (they always sum to 180°), so the
  effective information gain is much less than 3×.
- **The area convention.** Square root (current, Osada's D3) versus the raw area ratio
  (which would let large flat-patch triangles dominate the upper tail much more heavily)
  versus normalising by total surface area or by the sample's own mean/maximum triangle area
  (self-normalising, like D1's convention).
- **Nested area-weighting of the triangle selection.** Osada et al. recommend, for D3
  specifically, additionally weighting the *choice of triangle* by its own area, so that
  larger and "more representative" triangles are favoured. QRCAD does not apply this second
  weighting — each of the three points is drawn area-uniformly and independently.
- **Triple count.** $S = 2\times10^5$ triples now fill **two** 32-bin histograms rather than
  one, so each bin receives roughly half the data a D1 or D2 bin does for the same $S$.
  Raising $S$ matters more here than for D1/D2.
- **The angle definition.** `atan2` (current, stable, always in $[0,\pi]$) versus `arccos`
  (equivalent on paper, fragile in floating point).
- **Binning.** Equal-width (current) versus equal-mass bins; hard bin edges (current)
  versus the fuzzy/soft membership of
  [Zou et al.](https://academicjournals.org/journal/SRE/article-full-text-pdf/0AEE97839261) —
  worth noting that QRCAD *does* use soft binning in DAD, for exactly the bin-edge
  instability reason, but has not applied it here.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $p_1, p_2, p_3$ | a triple of sample points | three surface dots picked together to form one triangle floating through the part | more triples → smoother angle and area histograms; too few and rare near-collinear triangles get under-represented |
| $u, w$ | the triangle's two edge vectors | arrows from the chosen corner $p_1$ out to the other two corners | intermediate quantities only; both the angle and the area are read off them |
| $\times$ | cross product | an operation on two arrows that produces a third arrow, perpendicular to both, whose **length** equals twice the triangle's area and whose **direction** would say which way the triangle faces | using only the length (never the direction) is exactly what makes the descriptor mirror-blind |
| $\lVert u \times w \rVert$ | cross-product magnitude | twice the triangle's area, as a plain positive number | this is the raw area signal |
| $\cdot$ | dot product | an operation on two arrows that produces one number: large and positive when they point similarly, zero at right angles, negative when they point roughly opposite | combined with the cross-product length by `atan2`, this is what converts two arrows into one angle |
| $\operatorname{atan2}(y,x)$ | two-argument arctangent | the numerically safe way to get an angle from a pair of "vertical, horizontal" legs; handles every quadrant and never divides by zero | swapping to `arccos` gives the same answer on paper but can return `NaN` at exactly $0°$ and $180°$ |
| $\theta$ | triangle interior angle (A3) | how pointy or wide the sampled triangle is at corner $p_1$, in radians from 0 to $\pi$ (i.e. 0° to 180°) | small $\theta$ means a needle-like triangle, common on spiky or thin-ribbed parts; the full distribution across many triangles is the actual feature |
| $a$ | square-rooted normalised area (D3) | the triangle's size, expressed as a length-like fraction of the part's own size | parts with big flat panels push mass to the high bins; finely detailed parts stay low |
| $D_\varnothing$ | part diameter | the part's overall size; used **squared** here because area scales as length² | a bad diameter estimate rescales the whole area histogram together |
| $\sqrt{\cdot}$ (on the area) | square root | brings an area back down to a length-like scale, so the area histogram's bin spacing behaves like D1/D2's | dropping it would heavily stretch the low end and compress the high end of the area histogram |
| $\pi$ | pi $\approx 3.14159$ | here, simply 180° expressed in radians — the top of the angle histogram's range | fixed by geometry, not a tunable |
| $\sqrt[4]{3}/2$ | $=\sqrt{\sqrt{3}/4} \approx 0.6580$ | the top of the area histogram: the square-rooted normalised area of the biggest triangle that fits in a part of diameter $D_\varnothing$ (the equilateral one with side $D_\varnothing$) | setting it too low would clip real large triangles into the last bin; too high wastes bins |

**Also keep in mind**

- `atan2` with a non-negative first argument guarantees $\theta \in [0,\pi]$ regardless of
  how the three points happened to be labelled. There is no ambiguity about "which of the
  two supplementary angles" you got.
- The two halves of the 64-dim vector are normalised to sum to 1 *separately*, so the angle
  and area histograms are equally loud inside this block regardless of their bin counts.
- The file's own "known limitations" note is apt: the Triangle descriptor cannot tell how far
  a shape is from flat, because three points always lie in *some* plane. That is precisely
  the gap D4 exists to fill.
- Like all of this family, it discards spatial arrangement entirely.

---

## 4. D4 — tetrahedron volume distribution

**File:** `src/descriptors/d4_tetrahedron_volume.py` · **version 2** · **dim 33** ·
**n_hist 32** · **metric hellinger** · **T R S M**

$$V = \frac{1}{6}\left|\det\!\left[\,p_2 - p_1,\; p_3 - p_1,\; p_4 - p_1\,\right]\right|
= \frac{\left|(e_1 \times e_2)\cdot e_3\right|}{6}$$

$$\text{output} = \Big[\;\sqrt{\text{hist}_{32}\!\left(\sqrt[3]{V/D_\varnothing^3};\;
\left[0,\,(6\sqrt{2})^{-1/3}\right]\right)}\;\big|\;\gamma_1(V)\;\Big]$$

with $S = 2\times10^5$ random quadruples from the $n = 2\times10^4$ sample pool, and
$(6\sqrt{2})^{-1/3} \approx 0.4903$.

### Why this formula

D4 takes the shape-distribution logic to its natural conclusion: four random points define a
tetrahedron, and a volume is the next simple geometric measurement after distance and
angle/area. Osada et al. list it as their most information-rich and most expensive shape
function, because **a volume integrates point spread across all three spatial dimensions at
once**, which no two- or three-point measurement can.

Here is the physical intuition that makes D4 earn its place in the fused vector. Pick four
points at random on a thin sheet-metal bracket: they will almost always come out nearly
coplanar, so the tetrahedron they span is nearly flat and its volume is nearly zero. Pick
four points at random on a solid machined block of the same outer dimensions: they spread
through three dimensions and span a healthy volume. **D4 therefore reads "shell versus
solid", or more precisely "how three-dimensionally full is this part's surface
distribution"** — information that D1, D2 and Triangle all miss, because their measurements
are blind to the fourth point.

QRCAD adds one thing the published D4 does not have: a **33rd dimension holding the
skewness** of the raw volume distribution. Skewness is a single number saying whether the
distribution of volumes has a long tail toward large values, a long tail toward small
values, or is symmetric. A part that is one big solid chunk plus a lot of thin fins produces
mostly tiny volumes with occasional huge ones — strongly positive skewness — a pattern the
32-bin histogram partly flattens away.

**The deliberate unsigned choice.** The raw determinant is *signed*: its sign flips under a
mirror reflection, because reflection reverses the handedness of the point ordering, while
any proper rotation leaves it alone. Taking the absolute value throws that sign away. This is
version 2 of the file and a settled decision recorded in `CLAUDE.md`: QRCAD requires mirror
invariance from every block, so a left-hand and right-hand bracket must produce identical
D4 vectors. The earlier design that kept the sign (and the "R04 signed pair" in the BLR
plan) is **dropped**. There is no handedness signal anywhere in this pipeline.

### Where it came from

1. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2001 / 2002). "Matching 3D Models
   with Shape Distributions" / "Shape Distributions."**
   Free PDFs: [smi01.pdf](https://www.cs.princeton.edu/~funk/smi01.pdf) ·
   [ShapeDistributions.pdf](https://www.cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf)
   — original source of D4: "the volume of the tetrahedron formed by four random points on
   the surface," cube-rooted before histogramming.
2. **Blomley, R., Weinmann, M., Leitloff, J., Jutzi, B. (2014). "Shape distribution features
   for point cloud analysis — a geometric histogram approach on multiple scales." *ISPRS
   Annals*, II-3, 9–16.** Open access.
   Free PDF: [isprs-annals.copernicus.org/articles/II-3/9/2014/](https://isprs-annals.copernicus.org/articles/II-3/9/2014/)
   — treats the cube root of tetrahedron volume as a core shape-distribution feature and
   studies its behaviour across multiple neighbourhood scales: useful background for how D4
   responds to sampling locality.
3. **Wei, L., et al. (2006). "3D Shape Similarity Comparison Using Multi-level Spherical
   Moments." *Computer-Aided Design & Applications*, 3(1–4), 307–314.** Open access.
   Free PDF: [cad-journal.net/files/vol_3/CAD_3(1-4)_2006_307-314.pdf](https://www.cad-journal.net/files/vol_3/CAD_3(1-4)_2006_307-314.pdf)
   — discusses Osada's five shape functions in a CAD comparison context and proposes
   higher-order moment features as a complement to the raw distribution: the general
   argument for QRCAD's added skewness term, though not specifically for skewness over
   kurtosis.

### How it works, part by part

**Stage 1 — draw the quadruples and form three edge vectors.**
`distinct_tuples(rng, n, 200000, 4)` draws 200,000 quadruples with no repeated point (about
0.03% of draws are rejected). For each, the code forms three edges from the first corner:
$e_1 = p_2 - p_1$, $e_2 = p_3 - p_1$, $e_3 = p_4 - p_1$.

**Stage 2 — capture the raw geometry: the scalar triple product.**
```
V = np.abs(np.einsum("ij,ij->i", np.cross(e1, e2), e3)) / 6.0
```
$(e_1 \times e_2)\cdot e_3$ is the **scalar triple product**, algebraically the same thing as
$\det[e_1, e_2, e_3]$. Geometrically it is the signed volume of the parallelepiped (a
squashed box) spanned by the three edges; a tetrahedron is exactly one sixth of that box,
hence the $/6$.

**Stage 3 — translation invariance, for free.** The determinant is built from edge vectors,
so sliding the part changes nothing.

**Stage 4 — rotation invariance, for free.** A rotation matrix has determinant $+1$, so
rotating all three edges multiplies the determinant by $+1$: unchanged.

**Stage 5 — mirror invariance, by the explicit absolute value.** A reflection matrix has
determinant $-1$, so mirroring the part flips the sign of every raw volume. `np.abs()`
strips that sign. **This is the one place in the entire shape-distribution family where
mirror invariance requires an explicit extra operation** rather than falling out of the
measured quantity's definition — because signed volume is the one quantity among the four
that genuinely carries handedness.

**Stage 6 — normalise for scale and compress: $\sqrt[3]{V/D_\varnothing^3}$.**
Volumes scale as length³, so dividing by $D_\varnothing^3$ gives a dimensionless ratio. The
cube root then brings it back to a length-like scale, matching D1/D2's distances and
Triangle's square-rooted area.

The cube root does a second, subtler job. Because four samples drawn from a thin or
shell-like region land nearly coplanar, $V$ piles up extremely close to zero. A cube root
*spreads small values out* far more than it spreads large ones — $\sqrt[3]{10^{-6}} = 10^{-2}$
— so near-zero volumes get resolved across several bins instead of collapsing
indistinguishably into bin 1. For QRCAD's thin-walled CAD parts this matters a lot.

**Stage 7 — bin and aggregate: 32 equal bins on $[0, (6\sqrt{2})^{-1/3}]$.**
The upper limit is the cube-rooted normalised volume of the largest tetrahedron that fits in
a part of diameter $D_\varnothing$: the regular one with edge $D_\varnothing$, whose volume
is $D_\varnothing^3/(6\sqrt 2)$. Probabilities, then square root.

**Stage 8 — reduce to one scalar: $\gamma_1(V)$, the skewness.**
```
return np.append(h, skewness(V))
```
Note carefully: the skewness is computed on the **raw volumes $V$**, not on the cube-rooted
normalised values, and not on the histogram. `base.py::skewness` computes
$\mathbb{E}\!\left[\left((x-\mu)/\sigma\right)^3\right]$, returning 0.0 when fewer than
three samples exist or the spread is numerically zero. This is dim 33, the only scalar dim,
and so the only part of D4 that gets z-scored against the database in fusion.

*Note on scale:* because skewness is a **standardised** third moment (it divides by
$\sigma^3$), it is already dimensionless and scale-free even though it is computed on the
un-normalised $V$. Scaling the part multiplies every $V$ by the same factor, which cancels.

### What you could change

- **Signed versus unsigned volume — settled, not open.** Unsigned (current) gives mirror
  invariance. Signed would add a faint, only-detectable-in-aggregate handedness cue, useful
  only if you needed to distinguish left-hand from right-hand brackets. `CLAUDE.md` records
  this as decided: no handedness anywhere.
- **Cube root versus other powers.** Cube root (current, Osada's convention) versus raw
  $V/D_\varnothing^3$ (large outliers dominate the bin spacing) versus $V^{1/2}$
  (intermediate compression). This choice entirely determines how the thin/shell end of the
  distribution is resolved.
- **Which statistical moment to append.** Skewness (current, 3rd standardised moment,
  measures tail asymmetry) versus kurtosis (4th, measures tail heaviness and outlier
  propensity) versus explicit variance (2nd — already implicit in the histogram's spread,
  but an explicit z-scored scalar behaves differently in fusion) versus none at all (as
  D1/D2/Triangle do).
- **Quadruple count and pool size.** $S = 2\times10^5$ quadruples from a 20,000-point pool
  is, combinatorially, the thinnest sampling of any descriptor in this family — 4-tuples are
  vastly more numerous than pairs. More draws reduce noise in both the histogram and the
  (outlier-sensitive) skewness.
- **The scale reference.** $D_\varnothing^3$ (current, cheap, robust to small mesh defects)
  versus the part's true enclosed volume (meaningful but requires a watertight mesh) versus
  bounding-box volume (orientation-dependent).
- **Binning and metric.** Same menu as D1/D2.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $p_1,p_2,p_3,p_4$ | a quadruple of sample points | four surface dots picked together; they define one tetrahedron — a pyramid with a triangular base, the simplest possible 3D solid | more quadruples → smoother histogram and a more trustworthy skewness; too few and the skewness in particular becomes unreliable |
| $e_1,e_2,e_3$ | the three edge vectors | arrows from corner $p_1$ out to the other three corners | intermediate quantities; the volume is read off them |
| $\det[\cdot]$ | determinant | a single number computed from three arrows that measures how much 3D space they enclose together; it is zero exactly when the three arrows are flat (coplanar) | its **sign** encodes handedness; discarding the sign is what makes D4 mirror-blind |
| $(e_1\times e_2)\cdot e_3$ | scalar triple product | the same number as the determinant, computed as "cross the first two, dot with the third" — this is literally what the code does | identical to the determinant; just a faster way to get it for many tuples at once |
| $\lvert\cdot\rvert$ | absolute value, "make it positive" | throws away whether the four points were arranged clockwise or counter-clockwise, keeping only the size of the volume | **the version-2 decision.** Without it a part and its mirror twin give sign-flipped volumes and different histograms |
| $1/6$ | one sixth | converts the parallelepiped (squashed box) volume the determinant gives into the tetrahedron volume, which is exactly one sixth of it | a fixed geometric constant, not a tunable |
| $V$ | tetrahedron volume | how much 3D space the four-cornered pyramid occupies, in the part's own cubic units | large $V$ means the four dots spread through all three dimensions (bulky, solid regions); near-zero $V$ means they landed almost in a plane (thin shells, flat plates) |
| $D_\varnothing$ | part diameter | the part's overall size; used **cubed** here because volume scales as length³ | normalises $V$ into a dimensionless ratio |
| $\sqrt[3]{\cdot}$ | cube root | undoes the cubing, bringing the volume ratio back to a length-like number; crucially it stretches tiny values apart much more than large ones | removing it collapses every thin-plate tetrahedron into the bottom bin and makes D4 nearly useless on sheet-metal parts |
| $(6\sqrt{2})^{-1/3}$ | $\approx 0.4903$ | the top of the histogram range: the cube-rooted normalised volume of the biggest tetrahedron that fits in a part of diameter $D_\varnothing$ — the regular one with edge $D_\varnothing$ | setting it wrong wastes bins or clips real large volumes into the last bin |
| $\gamma_1$ | skewness (3rd standardised moment) | one number describing lopsidedness: positive when most volumes are small with a few very large ones, negative in the reverse case, zero when symmetric | a part with one big chunk and many thin fins scores strongly positive; this is information the histogram's binning partly discards |
| $\mathbb{E}[\cdot]$, $\mu$, $\sigma$ | expectation (average), mean, standard deviation | $\gamma_1 = \mathbb{E}\!\left[((V-\mu)/\sigma)^3\right]$: subtract the average, divide by the spread, cube, and average — cubing is what makes it sensitive to one-sided tails | dividing by $\sigma^3$ is what makes skewness dimensionless, so it needs no $D_\varnothing$ normalisation |

**Also keep in mind**

- The skewness is the only dim in D4 that is z-scored in fusion; the 32 histogram dims are
  left as Hellinger probabilities.
- Higher moments are much more sensitive to a handful of extreme samples than bin counts
  are. A mesh with self-intersections or a few badly placed samples can distort dim 33 far
  more than it distorts any one histogram bin.
- The CPU and optional CUDA paths both run in float64 and agree to about $10^{-15}$ per
  volume (the file's own measurement). `CLAUDE.md` records that the GPU path measured *no
  faster* than CPU (86 ms versus 77 ms) plus about 5 s of CUDA start-up per worker, which is
  why `device = "auto"` resolves to CPU.
- Memory: all $2\times10^5 \times 4$ points are gathered at once, about 80 MB peak. The
  file's own TODO suggests chunking at $10^4$ if that matters.
- D4 is **deliberately blind to handedness**. If you ever need left/right discrimination,
  it must come from a new block, not from relaxing this one.

---

## 5. SHPS — spherical harmonic power spectrum

**File:** `src/descriptors/shps_orientation_spectrum.py` · **version 1** · **dim 15** ·
**n_hist 0** · **metric l2** · **T R S M**

$$c_{\ell m} = \sum_{t \in \text{faces}} w_t \, Y_\ell^m(\hat{n}_t),
\qquad w_t = \frac{A_t}{A}$$

$$\tilde{P}_\ell = \frac{4\pi}{2\ell + 1} \sum_{m=-\ell}^{\ell} \left| c_{\ell m} \right|^2,
\qquad \text{output} = \left[\tilde{P}_2, \tilde{P}_3, \ldots, \tilde{P}_{16}\right]$$

Every triangle of the mesh contributes exactly; nothing is sampled.

### Why this formula

Many classic 3D descriptors are naturally written as **a function painted on the surface of
a sphere**. The Extended Gaussian Image is one: for each direction, record how much surface
area faces that way. Spherical extent functions are another: for each direction, record how
far the surface reaches. Shape histograms are a third.

All of them share one fatal problem for retrieval: **they rotate with the model.** Turn the
part and the sphere-painting turns with it, so two copies of the same part in different
poses produce different descriptors.

The traditional fix was to cancel the rotation first, by aligning the model to its principal
axes with PCA. Kazhdan, Funkhouser and Rusinkiewicz showed that this fix is unreliable
exactly where you need it most: **whenever the object's mass distribution is close to
rotationally symmetric, PCA's eigenvectors become numerically unstable or simply
undefined**, because the eigenvalues coincide
([Kazhdan et al., SGP 2003](https://www.cs.jhu.edu/~misha/MyPapers/SGP03.pdf)). Spheres,
cubes, and a great many mechanical parts fall in that category. (This is the very same
ambiguity `CLAUDE.md` documents as a known limitation of QRCAD's own CRS-R, CRS-A and PHD
blocks — see chapters 10, 12 and 13.)

Their solution, and SHPS's, is to **never align the sphere at all.** Instead, decompose the
spherical function into spherical harmonics — the sphere's version of a Fourier sine/cosine
basis — and keep only a combination of the coefficients that cannot change under *any*
rotation: the sum of the squared coefficients within one harmonic degree, that degree's
**energy** or **power**.

The one-dimensional analogue makes the idea concrete. If you want to describe an audio
signal in a way that does not care *when* the recording started, you take its Fourier
**power spectrum**: keep the loudness at each frequency, throw away the phase. Sliding the
recording in time changes every phase but no loudness. SHPS does the same thing, with
"where in time it started" replaced by "which way the part was turned".

SHPS's particular spherical function, per the file name and the code, is the
**area-weighted distribution of outward face normals** — an Extended-Gaussian-Image-style
"which directions does this part's surface face, and how much of it". A cube's normals form
six sharp spikes 90° apart; a ball's normals cover the sphere smoothly. The spectrum tells
those apart at a glance: the code's own documented reference values for a cube are
$\tilde P_4 = 0.583$, $\tilde P_6 = 0.125$, $\tilde P_8 = 0.516$, while a ball gives
approximately zero at every degree.

### Where it came from

1. **Kazhdan, M., Funkhouser, T., Rusinkiewicz, S. (2003). "Rotation Invariant Spherical
   Harmonic Representation of 3D Shape Descriptors." *Eurographics Symposium on Geometry
   Processing (SGP) 2003*.**
   Free PDF: [cs.jhu.edu/~misha/MyPapers/SGP03.pdf](https://www.cs.jhu.edu/~misha/MyPapers/SGP03.pdf)
   · project page: [gfx.cs.princeton.edu/pubs/kazhdan_2003_ris/](https://gfx.cs.princeton.edu/pubs/kazhdan_2003_ris/index.php)
   — the paper that introduces the rotation-invariant power-spectrum trick SHPS implements,
   and that lists the Extended Gaussian Image among the spherical functions it makes
   rotation-invariant. *(Note: the original task brief named the third author "Malladi";
   the paper's actual third author is Rusinkiewicz.)*
2. **Saupe, D., Vranić, D. V. (2001). "3D Model Retrieval with Spherical Harmonics and
   Moments." *Pattern Recognition — Proc. DAGM 2001*, 392–397.**
   Free PDF: [informatik.uni-leipzig.de/~vranic/my_papers/sv-dagm2001.pdf](http://www.informatik.uni-leipzig.de/~vranic/my_papers/sv-dagm2001.pdf)
   · Springer open PDF: [link.springer.com/content/pdf/10.1007/3-540-45404-7_52.pdf](https://link.springer.com/content/pdf/10.1007/3-540-45404-7_52.pdf)
   — an earlier, independent use of spherical-harmonic coefficients of a shape function for
   3D retrieval, cited directly in Kazhdan et al.'s reference list as one of the descriptors
   their invariance method improves.
3. **Funkhouser, T., Min, P., Kazhdan, M., Chen, J., Halderman, A., Dobkin, D., Jacobs, D.
   (2003). "A Search Engine for 3D Models." *ACM Transactions on Graphics*, 22(1), 83–105.**
   Free PDF: [cs.princeton.edu/~funk/tog03.pdf](https://www.cs.princeton.edu/~funk/tog03.pdf)
   — the companion systems paper that deploys the spherical-harmonic descriptor inside a
   real end-to-end 3D search engine: the applied argument for why a compact, fixed-length,
   rotation-invariant vector was wanted at all.

### How it works, part by part

**Stage 1 — capture the raw geometry: every face's normal and area.**
```
n = mesh.face_normals            # unit outward normal per triangle
w = mesh.face_areas / mesh.area  # area weights, summing to 1
```
Each triangle contributes a single direction $\hat n_t$ on the unit sphere, carrying weight
$w_t$ equal to its share of the total surface area. There is no sampling: this is exact over
all faces. Normals are already unit length and already position-free, so translation and
scale invariance come from the input itself, and are additionally guaranteed by the
preprocessing step that centres and scale-normalises the mesh before any descriptor runs.

**Stage 2 — convert each normal to spherical coordinates.**
```
theta = np.arccos(np.clip(n[:, 2], -1.0, 1.0))   # polar angle from the z axis
phi   = np.arctan2(n[:, 1], n[:, 0])             # azimuth around the z axis
```
The `clip` guards against a normal whose $z$ component rounds to $1.0000000001$, which would
make `arccos` return `NaN`.

**Stage 3 — project onto the spherical-harmonic basis.**
```
Y = sph_harm_y_all(L, L, theta_chunk, phi_chunk)
c += Y @ w_chunk
```
A spherical harmonic $Y_\ell^m$ is a fixed wavy pattern painted on a sphere: the sphere's
equivalent of a sine wave. The **degree** $\ell$ sets how fine the wave is (low $\ell$ =
broad lobes, high $\ell$ = fine ripples), and the **order** $m$ indexes the $2\ell+1$
different rotational phases of that same fineness. The coefficient $c_{\ell m}$ measures how
strongly the part's normal distribution matches one specific pattern.

SciPy's `sph_harm_y_all` evaluates *all* harmonics up to degree $L$ in one pass; the file's
own note records that this is 27× faster than calling once per harmonic. Faces are processed
in chunks of 4096 to bound memory.

**Stage 4 — why summing within a degree is rotation-invariant.** This is the mathematical
heart of the descriptor, so here it is in plain terms. When you rotate the underlying part,
the spherical function rotates with it, and the coefficients change — **but they only mix
*within* a fixed degree $\ell$.** A rotation turns the $2\ell+1$ coefficients at degree 4
into new linear combinations of each other; it never leaks any of degree 4's content into
degree 5. More precisely, that mixing is an orthogonal (length-preserving) transformation of
the degree-$\ell$ coefficient vector. Therefore the **length** of that vector —
$\sum_m |c_{\ell m}|^2$ — cannot change, even though every individual $c_{\ell m}$ does.
That sum is the degree's energy, and it is the invariant SHPS keeps.

**Stage 5 — mirror invariance, also for free.** A reflection is also an orthogonal
transformation of the sphere, so the same degree-by-degree energy argument carries over
unchanged. SHPS needs no special handling for M.

**Stage 6 — normalise per degree: the $4\pi/(2\ell+1)$ factor.**
Degree $\ell$ has $2\ell+1$ orders to sum over, so higher degrees would look artificially
"louder" simply by having more terms. The factor $4\pi/(2\ell+1)$ rescales each degree by the
size of its own subspace. It is the natural constant from the spherical-harmonic addition
theorem, and it is what keeps every $\tilde P_\ell$ in $[0,1]$.

**Stage 7 — drop the two lowest degrees and keep $\ell = 2 \ldots 16$.**
`return P[2:]` with $L = 16$ gives 15 numbers. Degree 0 is the function's overall average,
which area-weight normalisation ($\sum w_t = 1$) has already fixed to a constant, so it
carries no shape information. Degree 1 is the "dipole" term, which mainly reflects how well
the mesh is centred on its centroid — a translation artefact, not geometry. Both are
discarded.

**Stage 8 — reduce to scalars: all 15 of them.**
`self.n_hist = 0`. SHPS produces no histogram dims at all. All 15 energies are scalar dims,
z-scored against the database in fusion, and compared by L2.

*Documented ambiguity, honestly flagged.* The design PDF's prose says only **even** degrees
should be used (2, 4, 6, …), but the PDF's own formula and its stated vector length of 15
require $\ell = 2 \ldots 16$ **including odd degrees**. The code keeps every $\ell$, to match
the stated length. This is recorded in `CLAUDE.md` as a real fork in the design space, not a
hypothetical one. If the prose is right, 8 of these 15 dims are spurious; if the formula is
right, the code is correct.

### What you could change

- **The maximum degree $L$.** 16 now, giving 15 dims. Higher (some retrieval systems use 32)
  captures finer surface detail at the cost of dimensionality and much greater sensitivity
  to mesh resolution; lower is more robust to noise but blurs fine differences.
- **Whether to include odd degrees** — the live ambiguity above. Keeping only even $\ell$
  would halve the vector to 8 dims.
- **Whether to keep $\ell = 0$ and $\ell = 1$.** $\ell = 0$ could be retained as a
  size-sanity check even after scale normalisation; $\ell = 1$ is worth keeping if
  translation invariance is explicitly *not* wanted (e.g. to detect off-centre features).
- **Which spherical function to expand.** Area-weighted face normals (current, an
  Extended-Gaussian-Image-style orientation function). Alternatives from the cited
  literature: a radial/extent function (how far the surface reaches in each direction —
  Vranić & Saupe's and Kazhdan et al.'s spherical extent function), a voxel occupancy
  function, or a curvature-weighted function. Each sees a genuinely different property.
- **How the coefficients are estimated.** Exact per-face evaluation (current) versus
  resampling onto a fixed-resolution spherical grid and running a spherical FFT (Kazhdan
  et al.'s approach, where grid size trades accuracy for speed).
- **Power spectrum versus bispectrum or full coefficients.** The power spectrum discards
  phase — which is exactly what buys rotation invariance and compactness, but also means
  **two genuinely different shapes can in principle share an identical spectrum.** A
  bispectrum or higher-order rotational invariant keeps more discriminative information at
  the cost of a much larger, more complex descriptor.
- **The normalisation constant.** $4\pi/(2\ell+1)$ (natural, from the addition theorem)
  versus normalising by total energy across all degrees (giving a pure "spectrum shape"
  independent of overall magnitude) versus leaving the raw sum $\sum_m c_{\ell m}^2$.
- **The distance metric.** Plain L2 now; cosine, or a $\chi^2$/log-ratio distance treating
  the vector as an unnormalised spectrum shape, are alternatives.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $\hat{n}_t$ | unit face normal of triangle $t$ | the direction an arrow would point if you stuck it straight out of that triangle, with the length set to 1 so only direction matters | if the mesh's normals are inconsistently oriented, the spherical function is corrupted; preprocessing fixes normals outward before SHPS runs |
| $A_t$, $A$ | triangle area, total surface area | how big one triangle is, and how big the whole surface is | — |
| $w_t$ | area weight, $A_t/A$ | how much of the part's total surface this one triangle represents; all the $w_t$ sum to 1 | switching to unweighted faces would make the descriptor sensitive to triangulation density instead of real surface area |
| $\ell$ ("ell") | harmonic degree | which angular "pitch" of orientation detail is being measured: low $\ell$ = broad bumps and dents, high $\ell$ = fine wrinkles and sharp local detail — exactly like low versus high notes in a sound spectrum | more high-$\ell$ terms resolve finer detail but are noisier and more mesh-resolution-dependent |
| $m$ | harmonic order | within one degree, indexes the $2\ell+1$ different rotational *phases* of that same pitch; meaningless on its own | not a free choice — it is fixed at $2\ell+1$ by $\ell$; what *is* a choice is whether to keep individual $c_{\ell m}$ (pose-dependent) or only their squared sum (pose-free) |
| $Y_\ell^m$ | spherical harmonic basis function | a fixed wavy pattern painted on the surface of a sphere; the sphere's version of a sine or cosine wave | swapping in a different basis (complex harmonics, wavelets) changes the maths details but serves the same role: a fixed dictionary of patterns to measure the shape against |
| $c_{\ell m}$ | spherical-harmonic coefficient | how strongly the part's normal distribution matches one specific wave pattern | a single $c_{\ell m}$ is useless across poses — it changes when the part turns. That is exactly the problem the next step fixes |
| $\sum_{m}$ | sum over all orders at this degree | add up the squared coefficients of all $2\ell+1$ phases at one pitch | this summation is the invariance mechanism: rotation shuffles the terms but cannot change their total |
| $\lvert \cdot \rvert^2$ | squared magnitude | the "energy" or "loudness" of one coefficient, discarding its sign/phase | squaring is what discards the phase, and discarding phase is what buys rotation invariance |
| $\tilde{P}_\ell$ | power (energy) at degree $\ell$ | a single number saying "how much orientation detail exists at this one angular scale", regardless of which way the part is turned — like the loudness of one musical pitch, ignoring when the note started | this is the actual feature value; computing it at more degrees gives a longer, more detailed spectrum |
| $4\pi/(2\ell+1)$ | per-degree normalisation | a correction factor accounting for the fact that higher degrees have more phases to sum over | without it, high degrees look louder purely from having more terms, biasing the descriptor toward fine detail regardless of its real importance |
| $\theta$ (theta) | polar angle | how far a normal tilts away from the $z$ axis: 0 at the north pole, $\pi$ at the south | just a coordinate; not a tunable |
| $\phi$ (phi) | azimuthal angle | the normal's "clock position" when looking down the $z$ axis | just a coordinate |
| $\ell = 2 \ldots 16$ | the degree band kept | the span of pitches actually used, deliberately skipping the two lowest | $\ell=0$ is the overall average (already fixed by area-weight normalisation); $\ell=1$ mainly reflects mis-centring. Extending upward trades robustness for fine detail |

**Also keep in mind**

- **The power spectrum is not injective.** Keeping only magnitudes and not phases means two
  shapes with different geometry can produce identical spectra. This is a structural
  limitation of every magnitude-only spectral descriptor, not a bug in this implementation.
- The file's own "known limitations" note puts the real constraint well: SHPS knows **which
  directions the surfaces face, not where those surfaces are.** A boss and a matching pocket
  with identical normals in identical proportions look alike.
- Because the computation is exact over all faces, its cost and its numerical behaviour
  depend on triangulation density in a way that sampled descriptors in this codebase do not.
  A million-triangle import will be slower here even though the shape is simple.
- Residual mis-centring from preprocessing leaks primarily into the discarded $\ell=1$ term,
  but asymmetric meshing artefacts can still leak into higher degrees.
- The optional CUDA path (`_band_powers_torch`) recomputes the associated Legendre
  polynomials by a three-term recurrence rather than calling SciPy, and matches the CPU
  result to about $10^{-12}$.
- The specific choices $4\pi/(2\ell+1)$, $L = 16$, and "all $\ell$ not just even" are the
  project's reading of its design PDF. The three cited papers establish the *methodology*
  (rotation-invariant spherical-harmonic power spectra of a shape function); none of them
  prescribes these exact numbers.

---

## 6. NCF — normal correlation function

**File:** `src/descriptors/ncf_normal_correlation.py` · **version 1** · **dim 32** ·
**n_hist 0** · **metric l2** · **T R S M**

$$g(m) = \frac{1}{S}\sum_{(i,j)} \left(\hat{n}_i \cdot \hat{n}_j\right)\,
\mathbb{1}\!\left[\hat{r}_{ij} \in B_m\right],
\qquad \hat{r}_{ij} = \frac{\lVert p_i - p_j \rVert}{D_\varnothing},
\qquad m = 1\ldots 32$$

with $S = 2\times10^5$ random pairs from $n = 2\times10^4$ samples.

> *Correction against the research notes.* The notes describe $g(m)$ as the **mean** of
> $\hat n_i \cdot \hat n_j$ over the pairs that landed in bin $m$. **The code divides by the
> total number of pairs $S$, not by the bin's own count:**
> `g = np.bincount(m, weights=dots, minlength=self.dim); return g / len(idx)`.
> So $g(m)$ is a *density-weighted* correlation — a bin's summed agreement scaled by the
> global pair count, which means a bin that few pairs fall into contributes a small value
> even if those few pairs agree perfectly. This matches the formula in `CLAUDE.md`'s own
> table exactly. The practical difference is real: under the code's convention $g$ carries
> **both** how aligned the surface is at each scale **and** how much of the pair mass sits at
> that scale, and for a closed part all 32 bins sum to approximately zero (the file says so
> explicitly). Under the "mean per bin" convention it would carry only the alignment.

### Why this formula

NCF sits deliberately between two older families of ideas.

The first is **shape distributions** (chapters 1–4): sample random pairs, measure one scalar
per pair, histogram it. Osada et al.'s D2 does this with *distance*. The limitation is that
distance alone is blind to local surface texture: a smooth sphere and a geodesic-faceted
sphere of the same size produce nearly identical distance distributions even though they
look nothing alike up close.

The second family uses **surface normals** as the measurement instead, because local
orientation encodes exactly the curvature and faceting that distance throws away. Johnson &
Hebert's spin images correlate how surrounding geometry is laid out relative to a reference
point's normal; normal-angle histogram methods for retrieval classify mesh triangles by the
angle between a vertex normal and its neighbouring facet and build a shape distribution from
*that* instead of distance. Jiang reports such a descriptor outperforming plain D2 on the
Purdue Engineering Shape Benchmark
([Jiang, 2015](https://www.naturalspublishing.com/files/published/13pjk92zk2ri52.pdf)) —
which is a mechanical-CAD benchmark, so directly relevant here.

NCF fuses both ideas. Rather than histogramming distance alone (losing curvature) or normal
agreement alone (losing any sense of scale), it measures **how much two points' normals
agree, as a function of how far apart those two points are.** That single curve answers a
question nothing else in this pipeline answers directly: *at what length scale does this
part's surface stop being locally flat?*

Read the curve physically. For a smooth convex blob, nearby pairs face almost the same way
and the agreement decays gently as separation grows. For a cube, it drops abruptly at the
separation where pairs start straddling an edge, and can go negative at the largest
separations where pairs land on opposite faces. For a thin flat plate, it stays high at
almost every separation — until pairs start landing on *opposite faces of the plate*, where it
dips sharply negative. That is a genuinely different signature from anything D1–D4 produces.

### Where it came from

1. **Jiang, L. (2015). "3D Shape Retrieval Method based on Normal-Angle Histogram."
   *Applied Mathematics & Information Sciences*, 9(2), 1017–1025.**
   Free PDF: [naturalspublishing.com/files/published/13pjk92zk2ri52.pdf](https://www.naturalspublishing.com/files/published/13pjk92zk2ri52.pdf)
   — a 3D-retrieval descriptor built from angles between mesh vertex normals and adjacent
   facets, histogrammed and benchmarked against the Purdue Engineering Shape Benchmark,
   shown to beat plain D2. The clearest literature precedent for turning normal-direction
   agreement into a shape-distribution-style retrieval feature.
2. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2002). "Shape Distributions."
   *ACM TOG*, 21(4), 807–832.**
   Free PDF: [cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf](https://www.cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf)
   — the random-pair-statistics methodology NCF's "$S$ sampled pairs of $n$ sampled points,
   binned and aggregated" structure follows directly, with the per-pair scalar changed from
   distance to normal dot product.
3. **Johnson, A. E., Hebert, M. (1999). "Using Spin Images for Efficient Object Recognition
   in Cluttered 3D Scenes." *IEEE TPAMI*, 21(5), 433–449.**
   Free PDF: [cs.jhu.edu/~misha/Papers/Johnson99.pdf](https://www.cs.jhu.edu/~misha/Papers/Johnson99.pdf)
   — the classic use of a point's surface normal as the reference frame for encoding nearby
   geometry, with a matching step that explicitly computes a *correlation coefficient*
   between descriptors: the conceptual ancestor of "measure surface similarity via a
   normal-referenced correlation."

### How it works, part by part

**Stage 1 — draw the pairs, carrying normals.**
`distinct_tuples(rng, len(s.points), 200000, 2)` draws 200,000 pairs with no repeated point
from the shared 20,000-sample pool. Each sample already carries `s.normals`, the face normal
of the triangle it landed on. (Note: these are **face** normals, not smoothed vertex
normals, so every sample on one flat panel shares exactly the same normal.)

**Stage 2 — capture the raw geometry: two quantities per pair.**
```
r    = np.linalg.norm(s.points[i] - s.points[j], axis=1)     # separation
dots = np.einsum("ij,ij->i", s.normals[i], s.normals[j])     # normal agreement
```
The dot product of two **unit** vectors is exactly the cosine of the angle between them:
$+1$ when the two patches face the same way, $0$ when they face at right angles (e.g.
straddling a sharp corner), $-1$ when they face directly opposite ways (e.g. the two sides
of a thin wall, or deep inside a fold).

**Stage 3 — translation invariance, for free.** Only the *difference* in position enters
(via the separation), and normals are directions with no position in them at all.

**Stage 4 — rotation invariance, for free.** A rotation preserves lengths, so
$\lVert p_i - p_j\rVert$ is unchanged; and it rotates both normals by the same amount, so
their mutual angle — and hence the dot product — is unchanged. Every ingredient is
individually rotation-invariant.

**Stage 5 — mirror invariance, for free.** A reflection is also length- and
angle-preserving, so both ingredients survive it unchanged. Unlike D4, NCF needs no explicit
absolute value.

**Stage 6 — normalise for scale, then bin by separation.**
```
m = np.clip((r / mesh.diameter * self.dim).astype(np.int64), 0, self.dim - 1)
```
Divide the separation by $D_\varnothing$ to get a dimensionless $\hat r_{ij}$ in roughly
$[0,1]$, multiply by 32, and truncate: that is the bin index. So bin $m$ covers normalised
separations $[m/32, (m+1)/32)$ — equal-width linear bins. The dot product itself needs no
scale normalisation at all, since unit normals have unit length whatever the part's size.

**Stage 7 — aggregate: sum the agreements per bin, divide by the total pair count.**
```
g = np.bincount(m, weights=dots, minlength=self.dim)
return g / len(idx)
```
This is the step the correction above concerns. The result is a 32-number curve.

**Stage 8 — reduce to scalars: all 32 of them.**
`self.n_hist = 0`. Because $g(m)$ can be **negative**, these are emphatically not histogram
probabilities, so the Hellinger embedding is inapplicable. All 32 are scalar dims, z-scored
in fusion and compared by L2.

### What you could change

- **Bin count $M$.** 32 now. Fewer bins are less noisy per bin but blur *where exactly*
  flatness breaks down; more bins resolve the curve more precisely but each bin receives
  fewer pairs. Tunable against $S$ and $n$.
- **The binning scheme for separation.** Equal-width linear bins (current) versus log-spaced
  bins (more resolution at short range, where curvature information is concentrated) versus
  **geodesic** (surface-following) distance instead of straight-line chord distance. The
  geodesic variant would correctly treat "opposite sides of a thin wall" as *far apart on the
  surface* rather than close — the single most conceptually interesting change available
  here, and the most expensive. (QRCAD handles the thin-wall case with a different tool
  entirely: MTS, chapter 15.)
- **The correlation kernel.** The dot product $\hat n_i \cdot \hat n_j$ (cosine of the angle)
  is the simplest. Alternatives: the raw angle itself (linear in angle rather than its
  cosine, so it weights large misalignments differently); the **squared** dot product (which
  removes the sign, collapsing convex and concave pairs together — trading discriminative
  power for robustness against any ambiguity in normal orientation); or binning jointly on
  angle *and* a curvature sign to keep that information rather than averaging it away.
- **The aggregation statistic per bin.** The current summed-and-globally-scaled value. You
  could instead keep the per-bin *mean* (pure alignment, losing the density information);
  keep the full histogram of dot-product values per distance bin (much richer, much
  higher-dimensional); or add the per-bin *variance* to capture how *consistently* flat or
  curved the surface is at each scale, not just how flat on average.
- **The separation normaliser.** $D_\varnothing$ (current) versus $\sqrt{A}$ versus an
  RMS or median pairwise distance.
- **Oriented versus unsigned normals.** Signed outward normals (current) keep the
  convex/concave distinction; treating $\hat n$ and $-\hat n$ as identical would trade that
  away for robustness against inconsistent face winding.
- **Sampling weight.** Area-uniform (current) versus curvature-weighted sampling, which
  would concentrate statistical power on the high-curvature regions that matter most for
  discrimination.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $i, j$ | pair indices | just labels for "first point" and "second point" of one random pair | bookkeeping, not a parameter |
| $p_i, p_j$ | the two sampled surface points | two spots picked at random (area-weighted) on the part's skin | more points gives a richer pool and better coverage of the largest separations |
| $\hat{n}_i, \hat{n}_j$ | unit surface normals at those points | which way a tiny arrow sticking straight out of the surface would point at each spot — "which direction that patch of material is facing" | if normals are flipped on some faces by bad mesh winding, the sign of the correlation at affected pairs flips and corrupts the curve |
| $\hat{n}_i \cdot \hat{n}_j$ | dot product of two unit normals | the cosine of the angle between the two facing directions: $+1$ same way (locally flat or parallel), $0$ at right angles (a corner between them), $-1$ opposite (two sides of a thin wall) | swapping it for the raw angle, its square, or another kernel changes how strongly large versus small misalignments are weighted |
| $\lVert p_i - p_j \rVert$ | separation | the ruler distance between the pair, in the part's own units | the raw scale axis of the whole descriptor |
| $D_\varnothing$ | part diameter | the part's overall size | a different normaliser rescales which physical distances map into which bins |
| $\hat{r}_{ij}$ | normalised separation | how far apart the pair is, as a fraction of the part's overall size, so "far apart" means the same thing on a tiny bushing and a huge casting | this is what chooses the bin |
| $S$ | number of sampled pairs | 200,000 here | more pairs → smoother, less noisy $g$; fewer → faster but noisier, especially in sparsely populated bins |
| $n$ | number of sampled points | 20,000 here | too few starves the largest-separation bins of independent pairs |
| $B_m$ | distance bin $m$ | one of 32 buckets sorting pairs by normalised separation — like 32 concentric distance rings | more bins = finer distance resolution but noisier values per bin |
| $\mathbb{1}[\cdot]$ | indicator function | a yes/no switch: 1 if this pair belongs in bucket $m$, 0 otherwise. It is how a sum over *all* pairs is turned into a sum over *one bucket's* pairs | not itself tunable — it is what the bin-width choice controls |
| $\sum$ | summation | add up one term for every pair | — |
| $g(m)$ | the correlation-function value for bin $m$ | the total facing-agreement contributed by all pairs at that separation range, scaled by the global pair count — the descriptor's actual 32 output numbers | this is literally the final feature; everything upstream exists to compute these 32 numbers robustly |
| $1/S$ | the global scale factor | divide by the **total** number of pairs (not the bin's own count) | this is the flagged implementation detail: it bakes "how much pair mass sits at this scale" into the value, and makes the 32 bins sum to about zero for a closed part |

**Also keep in mind**

- **For a closed part, all 32 bins sum to approximately zero.** The file states this
  explicitly, and it is a useful sanity check: over a closed surface the average of
  $\hat n_i \cdot \hat n_j$ over *all* pairs vanishes. It also means the descriptor's
  information lives entirely in *how* that zero total is distributed across scales.
- NCF is a **statistical estimate**, not an exact computation like SHPS, DAD or T1. Its
  reproducibility rests entirely on the deterministic seeded generator; a different seed
  gives a slightly different vector for the same mesh. The project's invariance-test
  tolerances are set relative to exactly this seed noise.
- Using straight-line rather than surface-following separation means two points on opposite
  faces of a thin wall are binned as "close". Depending on your intuition that is either a
  bug or the descriptor's best feature — it is precisely what makes the thin-plate signature
  (high agreement everywhere, then a sharp negative dip) so distinctive.
- Normal consistency across the whole mesh is a hard requirement for the sign of $g$ to mean
  anything. Preprocessing runs `trimesh.repair.fix_normals` before any descriptor sees the
  mesh.
- The file's own limitation note: NCF uses positions and directions only, **not which
  surfaces are connected.** Two separate bodies sitting close together look, to NCF, like
  one body with a crack.
- The specific numbers (32 bins, $S = 2\times10^5$, $D_\varnothing$ normalisation) are the
  project's own implementation choices. The three cited papers establish the methodological
  lineage, not these values.

---

## 7. LBE — Laplace–Beltrami spectrum ("Shape-DNA")

**File:** `src/descriptors/lbe_laplace_beltrami.py` · **version 1** · **dim 30** ·
**n_hist 0** · **metric l2** · **T R S M**

$$L\,\phi_k = \lambda_k\,M\,\phi_k,
\qquad
\text{output}_k = \log\!\left(\frac{\lambda_k \, A}{4\pi k}\right), \quad k = 1 \ldots 30$$

Computed exactly on all mesh vertices; meshes under 1000 vertices are midpoint-subdivided
first.

### Why this formula

Every other descriptor in this pipeline measures the part as it sits in space — distances,
angles, normals, thicknesses. LBE measures something categorically different: **what the
part would sound like if you could ring it like a drum.**

That is not a metaphor bolted on afterwards; it is the literal origin of the method. Mark
Kac's famous 1966 question, *"Can one hear the shape of a drum?"*, asked whether a membrane's
shape could be reconstructed from the set of frequencies at which it vibrates. Reuter,
Wolter and Peinecke built their descriptor directly on that question and on Hermann Weyl's
1911/1912 results about how those frequencies grow, and named the result **"Shape-DNA": a
numerical fingerprint of any 2D or 3D manifold obtained by taking the eigenvalues of the
Laplace–Beltrami operator**
([Reuter, Wolter & Peinecke, CAD 2006](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf)).

Why does retrieval want this? Because the spectrum is an **isometry invariant**. In plain
words: it depends only on distances measured *along the surface*, never on how the surface is
folded up in 3D space. The paper states it directly — "since the spectrum is an isometry
invariant, it is independent of the object's representation including size and spatial
position" (same source, abstract). So bending a part without stretching it leaves LBE
completely unchanged, while every extrinsic descriptor in QRCAD's other fourteen blocks
would score the bent and straight versions as different.

That is exactly why LBE belongs in the fused vector. The other fourteen blocks are mostly
extrinsic point statistics in the embedding space; LBE is the one block that is robust to
articulation, re-posing and bending. And because it comes out of an eigenvalue problem
rather than sampled points, it needs no alignment, no canonical pose and no choice of
reference point — T, R and M invariance fall out of the mathematics rather than needing a
PCA step that could fail on symmetric parts.

### Where it came from

1. **Reuter, M., Wolter, F.-E., Peinecke, N. (2006). "Laplace–Beltrami spectra as
   'Shape-DNA' of surfaces and solids." *Computer-Aided Design*, 38(4), 342–366.**
   ScienceDirect record: [sciencedirect.com/science/article/abs/pii/S0010448505001867](https://www.sciencedirect.com/science/article/abs/pii/S0010448505001867)
   · Free PDF mirror (Stanford course page): [graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf)
   — the primary source: defines Shape-DNA, derives the Weyl-law-based normalisation,
   discusses isospectrality, and gives the full FEM numerical treatment.
2. **Reuter, M., Wolter, F.-E., Shenton, M., Niethammer, M. (2009). "Laplace–Beltrami
   eigenvalues and topological features of eigenfunctions for statistical shape analysis."
   *Computer-Aided Design*, 41(10), 739–755.**
   Free PDF (ResearchGate): [researchgate.net/publication/223933853](https://www.researchgate.net/publication/223933853_Laplace-Beltrami_Eigenvalues_and_Topological_Features_of_Eigenfunctions_for_Statistical_Shape_Analysis)
   · Harvard DASH mirror: [dash.harvard.edu/bitstreams/7312037d-ecbb-6bd4-e053-0100007fdf3b/download](https://dash.harvard.edu/bitstreams/7312037d-ecbb-6bd4-e053-0100007fdf3b/download)
   — extends pure-eigenvalue Shape-DNA by also encoding topological features of the
   eigenfunctions, motivated by the pose/bending variation of anatomical structures: a
   strictly richer alternative to QRCAD's eigenvalues-only vector.
3. **Reuter, M., Wolter, F.-E., Peinecke, N. (2005). "Laplace-spectra as fingerprints for
   shape matching." *Proc. ACM Symposium on Solid and Physical Modeling (SPM '05)*, 101–106.**
   Free PDF (JHU mirror): [cs.jhu.edu/~misha/Fall07/Papers/Reuter05.pdf](https://www.cs.jhu.edu/~misha/Fall07/Papers/Reuter05.pdf)
   · authors' institutional copy: [gdv.uni-hannover.de/fileadmin/forschung/publikationen/shapematching.pdf](http://www.gdv.uni-hannover.de/fileadmin/forschung/publikationen/shapematching.pdf)
   — the original conference paper framing Laplace spectra explicitly as a shape-matching
   and retrieval tool.

### How it works, part by part

**Stage 0 — refine the mesh if it is too coarse.**
```
for _ in range(MAX_SUBDIVISIONS):           # at most 8 rounds
    if len(V) >= min_vertices: break        # min_vertices = 1000
    V, F = trimesh.remesh.subdivide(V, F)
```
A CAD box has 8 vertices. You cannot read 30 distinct vibration modes off 8 vertices. So any
mesh under 1000 vertices gets each triangle split into four, repeatedly, up to 8 times.
**Midpoint subdivision does not change the shape at all** — it only adds vertices on existing
edges and faces — so this is a pure discretisation refinement, not a geometric edit.

**Stage 1 — build the two matrices: $L$ and $M$.**
```
L, M = robust_laplacian.mesh_laplacian(V, F)
```
$L$ is the **stiffness matrix**, the discrete Laplace–Beltrami operator: it encodes how a
quantity (heat, or a vibration displacement) spreads *along* the surface at each vertex,
using only distances and angles measured along the mesh. $M$ is the **mass matrix**: how
much material (area) is associated with each vertex, exactly like how much physical mass each
patch of a real drum skin carries — heavier patches vibrate more slowly.

QRCAD uses the `robust_laplacian` library, which builds these on an **intrinsic Delaunay
triangulation** with a **barycentric lumped** (diagonal) mass matrix giving each vertex one
third of each incident triangle's area. The original paper instead builds a full FEM
stiffness/mass pair from linear, quadratic or cubic polynomial basis functions on the
original triangulation — "a discrete generalized eigenvalue problem $Ax = \lambda Bx$ with
two large and sparse symmetric positive (semi-)definite matrices A and B"
([Reuter et al., 2006, §6](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf)).
The intrinsic-Delaunay/lumped scheme QRCAD uses is a genuinely different discretisation
family, chosen because it survives imperfect STL meshes; both agree on fine meshes.

**Stage 2 — solve the generalised eigenvalue problem.**
```
lam = eigsh(L, k=K+beta0, M=M, sigma=SHIFT, which="LM",
            v0=rng.standard_normal(len(V)), return_eigenvectors=False)
```
$L\phi_k = \lambda_k M \phi_k$ asks: for which patterns $\phi_k$ does the surface's internal
"stiffness" response come out exactly proportional to its "mass" response? Those patterns are
the standing-wave modes, and the $\lambda_k$ are (up to constants) the squared resonant
frequencies. The solver is shift-inverted at `SHIFT = -1e-8`, just below zero, so it
converges on the *lowest* frequencies.

**Stage 3 — drop the trivial zero modes.**
```
beta0, _ = connected_components(L, directed=False)
lam = np.sort(lam)[beta0:]
```
Every connected piece of the surface contributes exactly one zero eigenvalue (the mode where
the whole piece just sits still). A two-body STL has two zeros. The code counts the connected
components $\beta_0$ from $L$'s sparsity structure and discards exactly that many of the
smallest eigenvalues, keeping the first 30 genuinely nonzero ones. If any survivor is still
numerically zero, it logs a warning.

**Stage 4 — normalise for scale and flatten the growth trend.**

$$\text{output}_k = \log\!\left(\frac{\lambda_k A}{4\pi k}\right)$$

This single expression does three jobs at once.

*Scale invariance, via $A$.* Laplace–Beltrami eigenvalues scale as the inverse of area:
shrink a drum and its pitch rises, exactly as physics demands. Multiplying $\lambda_k$ by the
surface area $A$ cancels that dependence, giving a dimensionless number that is identical
whether the part was measured in millimetres or metres.

*Trend flattening, via $4\pi k$.* **Weyl's law** says that for a 2D surface of area $A$, the
eigenvalues grow roughly linearly with their index: $\lambda_k \approx 4\pi k / A$ for large
$k$. The paper derives this and notes that "the slope of the fitting line is a rough
approximation to $4\pi/A$"
([Reuter et al., 2006, §6](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf)).
Dividing by exactly that expected growth makes the sequence approximately *flat* across $k$.
Without it, the raw $\lambda_{30}$ would be about 30× larger than $\lambda_1$ and would simply
dominate any Euclidean comparison. With it, index 1 and index 30 are compared on equal
footing, and what remains in the vector is each shape's *deviation from the generic trend* —
which is precisely the shape signal.

*Symmetric comparison, via $\log$.* The logarithm turns multiplicative deviations into
additive ones: "twice the expected frequency" and "half the expected frequency" become
$+0.69$ and $-0.69$, symmetric around zero. That is exactly what you want before taking a
Euclidean distance. `np.maximum(lam, 1e-12)` guards the log against a numerically-zero
survivor.

**Stage 5 — reduce to scalars: all 30 of them.**
`self.n_hist = 0`. The values can be negative, so no Hellinger embedding. All 30 are scalar
dims, z-scored in fusion, compared by L2.

### What you could change

Nearly every stage of this pipeline is a documented design choice in the literature rather
than a mathematical necessity.

- **The Laplacian/mass discretisation.** Intrinsic-Delaunay with barycentric lumped mass
  (current, via `robust_laplacian`) versus the primary paper's full FEM with linear,
  quadratic or cubic basis functions versus the classic **cotangent Laplacian** with mixed
  Voronoi-cell areas (Pinkall & Polthier; Meyer et al.). Each shifts every $\lambda_k$
  slightly and trades numerical robustness on messy meshes against accuracy on clean ones.
- **How many eigenvalues to keep.** 30 now. The primary paper's own text contemplates
  wanting "100 or even 1000" in some contexts
  ([Reuter et al., §4](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf)).
  More eigenvalues give more discriminative power, but the higher modes need finer,
  noise-free meshes before they are numerically trustworthy at all.
- **The scale-normalisation scheme.** Weyl-law $\log(\lambda_k A/4\pi k)$ (current) versus
  dividing every eigenvalue by the first nonzero one $\lambda_1$ (a relative spectrum,
  scale-invariant without needing the area) versus pre-rescaling the mesh to unit area
  before solving (so the $\lambda_k$ are already comparable) versus dropping the log and
  comparing raw normalised ratios.
- **Eigenvalues only, versus eigenvalues plus eigenfunction topology.** The 2009 follow-up
  adds topological features of the eigenfunctions $\phi_k$ themselves (nodal-domain
  structure) for extra discriminative power
  ([Reuter et al., 2009](https://www.researchgate.net/publication/223933853_Laplace-Beltrami_Eigenvalues_and_Topological_Features_of_Eigenfunctions_for_Statistical_Shape_Analysis)).
  QRCAD discards $\phi_k$ entirely.
- **Global spectrum versus per-point signatures.** The Heat Kernel Signature family uses the
  same eigendecomposition (eigenvalues *and* eigenfunctions) to build multiscale
  *per-vertex* descriptors. QRCAD's one global 30-vector sits at the simplest, most compact
  end of that design space. *(The specific HKS/WKS papers were noted but not independently
  verified by the researchers; treat them as adjacent context rather than a cited finding.)*
- **The mesh-refinement policy.** Midpoint subdivision below 1000 vertices (current) versus
  the primary paper's adaptive, non-uniform refinement, which exists because uniform
  refinement grows triangle counts exponentially.
- **Boundary conditions for open surfaces.** The primary paper uses Dirichlet conditions;
  Neumann is the documented alternative not taken.
- **A vertex budget.** There is currently none, and `CLAUDE.md` records the cost as growing
  as roughly $V^{1.3}$, so a very fine mesh can hit the per-file timeout. Decimating above
  some vertex count would bound that.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $L$ | Laplace–Beltrami operator / stiffness matrix | the curved-surface version of the ordinary Laplacian: it encodes how heat or a vibration spreads *along* the surface at each point, using only distances measured along the surface, never through space | a different discretisation (cotangent weights, FEM) changes which discrete approximation of "how curved and connected the surface is locally" feeds the eigenvalue problem, shifting every $\lambda_k$ slightly |
| $M$ | mass matrix | how much material (area) belongs to each vertex, exactly like how much mass each small patch of a real drum skin has — heavier patches vibrate more slowly | lumped versus mixed-Voronoi versus full FEM changes how area is distributed across vertices, affecting both stability and the exact eigenvalues |
| $\phi_k$ | the $k$-th eigenfunction, a "vibration mode" | the pattern of how every point on the surface would move if the whole part rang at its $k$-th resonant frequency — the surface version of the standing-wave nodes and antinodes on a real drum skin | QRCAD discards these entirely; the 2009 paper shows their topology carries extra independent shape information |
| $\lambda_k$ | the $k$-th eigenvalue, a resonant frequency | the frequency (squared, up to constants) at which the part would naturally ring in the pattern $\phi_k$. Low $\lambda_k$ = slow, whole-part vibrations, a drum's deepest tone. High $\lambda_k$ = fast, fine-grained vibrations sensitive to small local detail | keeping fewer trades detail for robustness; keeping more needs a finer, cleaner mesh for the high modes to mean anything |
| $k$ | eigenvalue index | simply "which mode, counted from the lowest tone up", $k = 1 \ldots 30$ | it appears in the denominator purely to cancel Weyl's law's expected linear-in-$k$ growth, so mode 1 and mode 30 are compared fairly |
| $A$ | total surface area | "how big the drum is" | multiplied into each $\lambda_k$ because eigenvalues shrink as 1/area under scaling (a bigger drum has a deeper pitch); this is what makes the output size-independent |
| $4\pi$ | Weyl's constant | a fixed geometric constant from the mathematics of how 2D-surface eigenvalues grow on average ($\lambda_k \approx 4\pi k/A$) — **not** a tunable parameter | it is not yours to change; it is a theorem |
| $\log(\cdot)$ | natural logarithm | compresses the dynamic range and turns multiplicative deviations ("twice the expected frequency", "half") into symmetric additive ones ($+0.69$, $-0.69$) | dropping it makes the vector asymmetric about the expected trend and worse-behaved under Euclidean distance |
| $\beta_0$ | number of connected components | how many separate pieces the surface has; each contributes exactly one trivial zero-frequency mode (the piece sitting still) | mis-counting it would leave zeros in the vector and produce $\log(0) = -\infty$; the code counts it from $L$'s structure and drops exactly that many |
| $K$ | how many eigenvalues to keep | 30 | the descriptor's dimension |
| `min_vertices` | refinement threshold | 1000 — below this, triangles are split in four repeatedly (up to 8 rounds) so there are enough vertices to resolve 30 modes | lower risks an unstable spectrum on coarse CAD meshes; higher costs time on meshes that did not need it |

**Also keep in mind**

- **Noise sensitivity.** `CLAUDE.md` records that LBE is "sensitive at ~4e-4 to float32-level
  vertex noise (Delaunay ties)". The reason: a tiny jitter in vertex positions can flip which
  edges the intrinsic-Delaunay triangulation chooses, which perturbs the whole spectrum
  slightly. This is the noisiest block in the pipeline, and the project's invariance
  tolerances are set with it in mind.
- **Isospectral but non-isometric shapes exist.** The primary paper explicitly presents "two
  non-isometric but isospectral solids that cannot be distinguished by their spectra"
  ([Reuter et al., 2006, abstract](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf)).
  Such constructed counterexamples are vanishingly unlikely among real CAD parts, but they
  are a genuine theoretical ceiling on how uniquely identifying the spectrum can be. The
  paper's own analogy: non-identical twins sharing one DNA signature.
- **Numerical ties on symmetric shapes.** A perfect sphere or cube has eigenvalues that
  repeat exactly. The solver then has no principled way to order the tied modes, and its
  internal tie-breaking leaks into the result — the same general phenomenon as the axis
  ambiguity in CRS-R/CRS-A/PHD, arriving by a different route.
- **Intrinsic means bump-versus-dent blind.** The file's own limitation note: LBE "cannot
  tell a bump from a matching dent (boss vs pocket)". Pushing a dome inward without
  stretching the surface is an isometry, so the spectrum does not move. The extrinsic blocks
  (Curvature, DAD, NCF) exist partly to cover this.
- **Cost.** No vertex budget, cost roughly $V^{1.3}$. Very fine meshes may hit the
  60-second per-file timeout.
- The solver is seeded from the descriptor's own generator (`v0=rng.standard_normal(...)`),
  so even this eigen-solve is reproducible run to run.

---

## 8. DAD — dihedral angle distribution

**File:** `src/descriptors/dad_dihedral_angle.py` · **version 2** · **dim 38** ·
**n_hist 36** · **metric hellinger** · **T R S M**

$$\theta_e = \pi + \sigma_e \arccos\!\left(\hat{n}_i \cdot \hat{n}_j\right),
\qquad
\sigma_e = \operatorname{sign}\!\left[(b_j - b_i)\cdot \hat{n}_i\right]$$

$$\text{crease}(e) \iff \left|\theta_e - \pi\right| > \tau = 20°$$

$$\Lambda = \frac{\displaystyle\sum_{e \,\in\, \text{crease}} \ell_e}{\sqrt{A}},
\qquad
H = \frac{1}{2}\cdot\frac{\displaystyle\sum_{e \,\in\, \textbf{all edges}} (\pi - \theta_e)\,\ell_e}{\sqrt{A}}$$

$$\text{output} = \Big[\;\underbrace{\sqrt{\text{soft-hist}_{36}\!\left(\theta_e;\,[0,2\pi],\,
\text{weights}=\ell_e,\ \text{creases only}\right)}}_{36\ \text{dims}}\;\Big|\;\Lambda\;\Big|\;H\;\Big]$$

Computed exactly over every edge shared by exactly two triangles; nothing is sampled.

> *Two corrections the researchers already flagged, confirmed line by line against the code.*
> **(1)** $\Lambda$ is **not** a sum of $|\pi - \theta_e|$ angle deviations. It is the plain
> **total length of the sharp (crease) edges, divided by $\sqrt{A}$**:
> `lam = float(length[crease].sum()) / sqrtA`. It is a crease-*density* number, with units of
> length over length — dimensionless. **(2)** $H$ sums over **every** edge, not just the
> creases, and weights each by its length:
> `H = 0.5 * float(((math.pi - theta) * length).sum()) / sqrtA`. So $H$ also senses very
> mild, sub-threshold curvature trends across the whole part, which $\Lambda$ and the
> histogram deliberately ignore.

### Why this formula

Mechanical and CAD parts differ from organic shapes in one highly specific, highly
exploitable way: **they are built from flat, cylindrical and other developable patches that
meet at sharp, nearly-exact edges.** Box corners, fillets, chamfers, bores, ribs, pockets —
all of them are creases. A sampled animal, a terrain patch or a sculpted surface almost
never has this property; those surfaces bend *gradually*.

The **dihedral angle** — the angle between the two face normals meeting at a mesh edge — is
precisely the local quantity that answers "how sharply, and in which rotational sense
(bulging out or folding in), does the surface crease right here?" Measure it at every edge,
weight by edge length, histogram the result, and you get a part-level fingerprint of how
much faceted structure the part has and what the mix of corner angles looks like. A box is
dominated by a spike at 90°. A cylinder has almost nothing. A gear has many creases sharing
one angle. This is the same signal that CAD feature-recognition and segmentation algorithms
already threshold on to find feature boundaries — repurposed here as a retrieval descriptor
rather than a segmentation rule.

It is also a "free" invariance. Because the measurement depends only on the two adjacent
unit face normals — a relationship between two directions, with no absolute position, scale
or orientation in it — it is automatically T/R/S/M invariant once the length and area terms
are ratio-normalised.

**Why two scalars on top of the histogram.** A histogram answers "what *shape* is the angle
distribution", but it discards two single-number facts that the Hellinger metric does not
expose:

- $\Lambda$ answers **how much sharp-edge material the part has, relative to its own size.**
  A machined part covered in right angles and ribs scores high; a smooth rounded blob scores
  near zero. This is a magnitude the probability histogram has literally normalised away.
- $H$ answers **does the part net out convex or concave?** It is a discrete surface integral
  of mean curvature, built on a genuinely elegant fact from discrete differential geometry:
  **on a piecewise-flat mesh, mean curvature is zero everywhere on the flat triangles and
  lives entirely on the edges, each edge contributing its fold angle times its length.** So
  $\tfrac{1}{2}\sum_e (\pi - \theta_e)\ell_e$ *is* the total mean curvature, exactly. It nets
  positive for a part that is on balance bulging (sphere-like, boss-like) and negative for
  one dominated by inward features (deep pockets, cavities).

### Where it came from

1. **Li, H.S., Sun, L., Wu, X.Q., Cai, Q., Du, J.P. (2017). "Non-rigid 3D shape retrieval
   based on inner dihedral angle histogram." *Journal of Computer-Aided Design & Computer
   Graphics*.**
   Publisher page (open-access CAS journal): [jcad.cn/en/article/id/59d1932e-c0dc-4870-b010-91947bd7650f](https://www.jcad.cn/en/article/id/59d1932e-c0dc-4870-b010-91947bd7650f)
   · reference verified via a citing paper's bibliography on [ResearchGate](https://www.researchgate.net/publication/339093428_Research_on_3D_CAD_Model_Retrieval_Algorithm_Based_on_Global_and_Local_Similarity)
   — the most directly on-topic paper found: it proposes a dihedral-angle-histogram feature
   explicitly to capture concave/convex surface structure for 3D shape retrieval, which is
   the same core idea as this block. *Access caveat: the jcad.cn page returned a bot/CAPTCHA
   wall during research, so the free-PDF claim rests on the journal's open-access policy plus
   the secondary ResearchGate confirmation, not on a verified direct download.*
2. **Zakani, F.R., Bouksim, M., Arhid, K., Gadi, T., et al. (2026). "A New Approach for 3D
   Shape Retrieval Based on an Explainable Boosting Classifier." *IJACSA*,
   DOI 10.14569/IJACSA.2026.0170549.** Fully open access.
   Free PDF: [researchgate.net/…/A-New-Approach-for-3D-Shape-Retrieval-Based-on-an-Explainable-Boosting-Classifier.pdf](https://www.researchgate.net/publication/406082577_A_New_Approach_for_3D_Shape_Retrieval_Based_on_an_Explainable_Boosting_Classifier/fulltext/6a22fd696824f455fa58538a/A-New-Approach-for-3D-Shape-Retrieval-Based-on-an-Explainable-Boosting-Classifier.pdf)
   — explicitly lists the dihedral angle between adjacent face normals as one of the
   engineered geometric features feeding its 3D shape retrieval classifier: direct evidence
   that dihedral-angle features remain a current, active component of retrieval pipelines.
3. **Fu, R., Zhang, Y., Yang, J., Sun, J., Zhang, F., Lai, Y.-K., Gao, L. (2024). "ROSA-Net:
   Rotation-Robust Structure-Aware Network for Fine-grained 3D Shape Retrieval."**
   Free PDF (Cardiff ORCA open-access repository): [orca.cardiff.ac.uk/id/eprint/169482/1/ROSA-Net.pdf](https://orca.cardiff.ac.uk/id/eprint/169482/1/ROSA-Net.pdf)
   — encodes each mesh edge's **edge length and dihedral angle** as the raw rotation-invariant
   geometric feature fed into a learned shape descriptor, confirming in a *learned* context
   the same intuition this training-free block uses: dihedral angle paired with edge length
   is a sufficient, pose-invariant primitive for fine shape structure.

### How it works, part by part

**Stage 1 — capture the raw geometry: every two-triangle edge.**
```
fa = np.asarray(tm.face_adjacency)   # (E2, 2) edges with exactly two triangles
ni, nj = N[fa[:, 0]], N[fa[:, 1]]
ang = np.arccos(np.clip(np.einsum("ij,ij->i", ni, nj), -1.0, 1.0))
```
For every edge shared by **exactly two** triangles, take the two adjacent unit face normals
and compute the unsigned angle between them. Edges shared by more than two triangles
(non-manifold junk) are skipped, as trimesh skips them. The `clip` guards `arccos` against
floating-point overshoot past $\pm 1$.

**Stage 2 — find the sign: convex or concave?**
```
sigma = np.sign(np.einsum("ij,ij->i", B[fa[:,1]] - B[fa[:,0]], ni))
```
Take the vector from triangle $i$'s centroid to triangle $j$'s centroid and dot it with
triangle $i$'s outward normal. If face $j$ sits on the *outward* side of face $i$'s plane,
the dot product is positive and $\sigma_e = +1$: a **convex** (outside) corner, like the edge
of a cardboard box. If it sits on the inward side, $\sigma_e = -1$: a **concave** (inside)
corner, like where two walls of a room meet.

**Stage 3 — build the fold angle (project equation 17): $\theta_e = \pi + \sigma_e \cdot \text{ang}$.**
This maps the whole range of folds onto $[0, 2\pi]$ with **$\pi$ (180°) meaning perfectly
flat**:
- normals identical, ang = 0 → $\theta_e = \pi$ exactly: a flat panel that just happens to be
  split into two triangles;
- convex corner → $\theta_e$ **below** $\pi$, approaching 0 for an infinitely sharp outward
  fold;
- concave corner → $\theta_e$ **above** $\pi$, approaching $2\pi$ for an infinitely sharp
  inward fold.

So convex and concave creases of the same sharpness occupy different bins, symmetric about
the middle of the histogram.

**Stage 4 — exhaustive, not sampled.** Every qualifying edge contributes. This matters
enormously: sharp edges are a small, information-dense subset of a CAD part's geometry — most
of the surface is flat or smooth, with the interesting signal concentrated on relatively few
feature edges. Sampling *points* instead of *edges* would under-represent them badly.

**Stage 5 — crease filtering at $\tau = 20°$.**
```
crease = np.abs(theta - math.pi) > math.radians(20.0)
```
Only edges whose fold departs from flat by more than 20° (i.e. outside 160°–200°) enter the
histogram. Mildly bent edges — the tessellation noise of a curved surface approximated by
flat triangles — are dropped entirely rather than binned near the centre, which would swamp
the histogram with meaningless mass. **This same $\tau = 20°$ constant is shared with the
Curvature descriptor (chapter 9), by deliberate design**: it is the dividing line the
pipeline uses to decide whether a piece of local geometry is "edge-like" (DAD's territory) or
"smooth-like" (Curvature's), so that no feature is double-counted and none is missed.

**Stage 6 — soft histogram binning, weighted by edge length (the version-2 fix).**
```
h = soft_hellinger_hist(theta[crease], 36, 0.0, 2.0*math.pi, weights=length[crease])
```
36 bins over $[0, 2\pi]$ means **10° per bin**. Each crease contributes weight equal to its
own 3D length, so one long sharp seam counts for more than many short jagged edges from mesh
noise — deliberate, and it keeps the descriptor from being dominated by tessellation
artefacts.

The **soft** binning is the interesting part, and it is a real engineering fix, not a
flourish. With 36 bins of 10°, **an exact 90° crease — by far the most common angle in
machined parts — lands precisely on a bin boundary.** Under ordinary hard (winner-take-all)
binning, the tiniest sub-degree numerical noise from float32 STL vertex quantisation or from
a rigid rotation flips the whole edge's weight from one bin to its neighbour. The project
**measured this as an 11% change in the full descriptor vector purely from rotating a box.**

Soft binning splits each edge's weight between its two nearest bin *centres* in proportion to
proximity (`base.py::soft_hellinger_hist`), so an angle sitting exactly on a boundary lands
half in each bin and the histogram's response to a boundary-straddling angle becomes
continuous instead of a cliff.

**Stage 7 — reduce to two scalars, normalised by $\sqrt{A}$ (project equation 18).**
```
sqrtA = math.sqrt(mesh.area)
lam = float(length[crease].sum()) / sqrtA
H   = 0.5 * float(((math.pi - theta) * length).sum()) / sqrtA
```
$\sqrt{A}$ is the natural normaliser here because it has units of length: dividing a total
*length* by it gives a dimensionless ratio, so doubling the part in every direction (which
doubles every edge length and quadruples the area) leaves both scalars unchanged.

Note the asymmetry between the two: $\Lambda$ sums over creases only, $H$ over **all** edges.
$(\pi - \theta_e)$ is positive for convex edges and negative for concave ones, so the signs
cancel across the part and $H$ nets out the balance.

**Stage 8 — assembly.** `np.concatenate([h, [lam, H]])` → 36 histogram dims (Hellinger,
untouched in fusion) plus 2 scalar dims (z-scored in fusion). Degenerate case: if the mesh
has no two-triangle edges at all, the whole 38-vector is zeros.

### What you could change

- **Hard versus soft binning.** Soft (current) for the reason above; hard is simpler and is
  what most textbook shape-distribution descriptors use, but the project measured it as
  unstable at exactly the angles CAD parts land on constantly.
- **Bin count.** 36 bins of 10° now. Fewer (16–18) would be more noise-robust but would blur
  together distinct common CAD angles — 45°, 90°, 120° would start sharing bins. More (72
  bins of 5°) would separate near-duplicate angles better at the cost of variance.
- **The crease threshold $\tau$.** 20° now. Smaller admits gentler creases, moving the
  descriptor closer to the literature's typical "histogram over *all* edges" formulation,
  but at the cost of filling the histogram with tessellation noise. Larger restricts it to
  only the most obviously-feature edges, discarding mild noise but risking missing real
  shallow CAD fillets and chamfers. **Changing it also changes the DAD/Curvature division of
  labour**, since both read the same constant.
- **The histogram weighting.** Edge length (current, physical and tessellation-robust)
  versus unweighted edge count (pure topology, highly sensitive to mesh density) versus the
  adjacent face area versus edge length *squared* (emphasising long creases even more).
- **Signed versus folded histogram.** The current convention keeps the convex/concave sign
  *inside the histogram's domain*, so a 36-bin histogram over $[0, 2\pi]$ gives 10° angular
  resolution. Folding it in half — histogramming only unsigned foldedness $|\pi - \theta_e|$
  over 0°–180°, and relying on $H$ alone for the convex/concave balance — would give 5°
  resolution for the same 36 bins, trading some discriminative power for compactness.
- **More scalar summaries.** Plausible additions: skewness or kurtosis of the crease-angle
  distribution (does the part's creases cluster tightly around one angle, typical of a single
  repeated feature, or spread out?); the **entropy** of the histogram (low entropy = a few
  dominant angle families, as in most machined parts); dedicated dims counting weighted mass
  at the canonical CAD angles 45°, 90°, 120°, 135° — the angles mechanical designers actually
  use; or the maximum single-edge fold magnitude (a robust-max rather than a sum, capturing
  the single sharpest feature).

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $e$ | an edge | the line segment where exactly two flat triangles of the mesh meet — physically, a potential fold line of the surface | including non-manifold edges (shared by more than two faces) would change how much of a messy mesh gets measured at all |
| $\hat{n}_i, \hat{n}_j$ | the two face normals | the unit arrows pointing straight out of the two triangles sharing the edge, each perpendicular to its own flat panel | if the mesh's normals are inconsistently oriented, the convex/concave sign becomes meaningless — this is why preprocessing fixes normals outward first |
| $\cdot$ | dot product | multiplies two arrows into one number saying how much they point the same way | here it converts "two facing directions" into "how much they agree", from which the angle follows |
| $\arccos$ | inverse cosine | converts a dot product of unit arrows back into the actual angle between them, in radians | the `clip` around it exists because floating point can hand `arccos` a value like 1.0000000002, which would return `NaN` |
| $b_i, b_j$ | triangle centroids | the middle points of the two triangles; the vector between them is how the code tells which side of face $i$ face $j$ sits on | — |
| $\sigma_e$ | the convex/concave sign | a $+1$ / $-1$ flag: $+1$ for a bulge-out (convex) fold, $-1$ for a fold-in (concave) one | flipping it — a bug, or a mesh with backward normals — would silently swap every convex feature for a concave one and flip $H$'s sign |
| $\operatorname{sign}$ | the sign function | returns $+1$, $0$ or $-1$ depending only on whether its input is positive, zero or negative | — |
| $\theta_e$ | fold (dihedral) angle | how much a flat sheet of paper would have to be bent, and in which direction, to go from lying flush with one face to lying flush with the other. $\theta_e = \pi$ (180°) = no bend at all; smaller = sharper **outward** fold like a box edge; larger = sharper **inward** fold like a room corner | coarsening the mesh pushes measured fold angles toward more extreme values at real feature edges, since fine curved detail gets approximated by fewer, sharper facets |
| $\pi$ | pi $\approx 3.14159$ | here, 180° in radians — the "perfectly flat" centre of the angle range | fixed by geometry |
| $\tau$ | crease threshold, 20° | how far from perfectly flat an edge must bend before it counts as a genuine sharp feature rather than noise | lowering it admits gentler creases (more sensitive, noisier); raising it keeps only obvious features but may miss real shallow fillets. Shared with Curvature |
| $\ell_e$ | edge length | the physical length of one edge, in the part's own units | long seams count more than short jagged noise edges — deliberate, and what keeps the descriptor from being a mesh-resolution measurement |
| soft binning | linear-interpolation histogram | instead of each edge voting entirely for its single nearest bin, it splits its vote between the two nearest bin centres in proportion to closeness | this is the version-2 fix for the 90°-on-a-bin-boundary instability (an 11% vector change on a rotated box under hard binning) |
| 36 bins of 10° | the histogram resolution | how finely the 0°–360° fold range is sliced | more bins = finer angular resolution, less data per bin; fewer = coarser but steadier |
| $A$, $\sqrt{A}$ | total surface area, and its square root | $\sqrt{A}$ has units of *length*, which is exactly what you need to divide a total edge length by to get a dimensionless number | this is what makes $\Lambda$ and $H$ size-independent; scaling the part doubles lengths and doubles $\sqrt{A}$ too |
| $\Lambda$ (Lambda) | total crease length, normalised | **one number: how much sharp-edge material the part has relative to its own size.** All-right-angles-and-ribs → large; smoothly rounded blob → near zero | this is the magnitude the probability histogram normalises away, which is exactly why it is kept separately |
| $H$ | net bending / discrete total mean curvature | **one signed number: does the part net out convex (bulging, positive) or concave (cavity-dominated, negative)?** It sums $(\pi-\theta_e)\ell_e$ over *every* edge, so it also senses sub-threshold curvature trends | the $\tfrac12$ factor is the standard discrete-mean-curvature constant; summing over all edges rather than creases only is what gives $H$ its sensitivity to gentle overall shape |
| $\sum$ | summation | add one term per edge | $\Lambda$ sums over creases only; $H$ sums over all edges — the difference is deliberate |

**Also keep in mind**

- The **DAD/Curvature partition** is the key architectural idea here. Both read
  `tau_deg = 20°`. DAD takes the discrete, sharp part of the surface's second-order
  information; Curvature takes the smooth, continuous part. A point that would produce a
  meaningless, unstable curvature fit right at a crease is excluded from Curvature and left
  entirely to DAD, which handles exactly that case exactly.
- Edges shared by more than two triangles are silently skipped (the file's own stated
  limitation). On a badly non-manifold import, DAD measures less of the part than you think.
- $H$'s sign is only meaningful if the mesh's normals are consistently outward. Preprocessing
  enforces this, but a pathological non-orientable or self-intersecting mesh can defeat it.
- The 36-bin histogram is normalised to sum to 1 *before* the square root, so $\Lambda$ (not
  the histogram) is the only carrier of "how much crease there is in absolute terms".
- The specific values — 36 bins, $\tau = 20°$, soft rather than hard binning, length
  weighting, $\sqrt{A}$ normalisation — are **the project's own engineering choices**. The
  three cited papers establish that dihedral-angle histograms are a legitimate and current
  retrieval primitive; none of them prescribes this exact parameterisation.

---

## 9. Curvature — shape index and curvedness

**File:** `src/descriptors/curvature_shape_index.py` · **version 2** · **dim 97** ·
**n_hist 96** · **metric hellinger** · **T R S M**

Local quadric (Monge-patch) fit at each sampled point, in that point's own tangent frame:

$$z = a x^2 + b xy + c y^2 + d x + e y$$

$$\mu = -(a + c), \quad \rho = \sqrt{(a-c)^2 + b^2},
\quad \kappa_1 = \mu + \rho, \quad \kappa_2 = \mu - \rho$$

$$\mathrm{SI} = \frac{2}{\pi}\operatorname{atan2}\!\left(\kappa_1 + \kappa_2,\;
\kappa_1 - \kappa_2\right) \in [-1, 1]$$

$$\mathrm{CV} = \sqrt{\frac{\kappa_1^2 + \kappa_2^2}{2}} \;\cdot\;
\sqrt{\frac{A}{4\pi}}$$

$$\text{output} = \Big[\;
\underbrace{\sqrt{\text{hist2D}_{12\times 8}\!\left(\mathrm{SI},\ \log_{10}\mathrm{CV}\right)}}_{96\ \text{dims}}
\;\Big|\;\text{flat share}\;\Big]$$

with 20,000 sampled points, patch radius $r = 0.02\,D_\varnothing$, at most 30 neighbours.

> *Correction the researchers already flagged, confirmed in the code.* The textbook
> curvedness is just $\sqrt{(\kappa_1^2+\kappa_2^2)/2}$, which has units of 1/length and is
> therefore **not** scale-invariant. **The shipped code multiplies by an extra whole-mesh
> factor $\sqrt{A/(4\pi)}$:**
> `ccv = np.sqrt(0.5*(k1**2 + k2**2)) * math.sqrt(mesh.area / (4.0*math.pi))`.
> That factor is exactly **the radius of a sphere whose surface area equals the mesh's total
> area**. Multiplying by it makes a perfect sphere **of any size** read $\mathrm{CV} \approx 1$
> everywhere on its surface. So in this codebase $\mathrm{CV}$ is a *relative* curvedness —
> "how curved is this patch compared with a ball of the same total area" — not a raw inverse
> length. Everything downstream (the flat threshold 0.1, the log bin range $[0.1, 100]$) is
> expressed in those units.

### Why this formula

Where DAD hunts for discrete sharp *edges*, Curvature characterises the **smooth continuous**
parts of the surface. At each sampled point it asks two separate questions, and the whole
design turns on keeping them separate.

**Question one: what *kind* of local shape is this patch?** A point on a surface can locally
look like a dome (bulges equally in every direction), a ridge (curves one way, flat the
other — cylinder-like), a saddle (curves up one way and down the other, like a Pringle chip
or the middle of a horse saddle), a flat plane, a groove (cylinder-like but concave), or a
pit (dome-like but dented in). That is a continuum, and it is one axis of information.

**Question two: how *strongly* curved is it?** A huge gentle dome and a tiny sharp dome are
the same *type* but vastly different *magnitude*.

Working directly with the raw pair of principal curvatures $(\kappa_1, \kappa_2)$ conflates
the two: the ratio that tells you the type is not directly comparable across different
absolute curvature scales. **This is precisely the design problem Koenderink and van Doorn's
shape-index / curvedness decomposition was invented to solve**, and QRCAD reuses it for the
same reason. The decomposition gives:

- a **shape index** that is naturally bounded in $[-1, 1]$ — clean for binning and for
  cross-mesh comparison — and completely independent of magnitude;
- a separate, independently normalised **curvedness** saying how hard the bending is.

With both axes kept and histogrammed **jointly**, the retrieval system can distinguish a part
dominated by *gentle* fillets from one dominated by *sharp* fillets even when both have the
same mix of convex/concave/saddle types. Two separate 1D histograms could not: they would
lose the correlation.

That the pair works specifically for *retrieval*, not just as differential geometry, is
established empirically: Tang & Godil benchmark local 3D shape descriptors on the SHREC 2011
non-rigid watertight mesh retrieval dataset and explicitly include shape index and curvedness
([Tang & Godil, SPIE 2012](https://arxiv.org/pdf/1202.2368)).

### Where it came from

1. **Koenderink, J.J., van Doorn, A.J. (1992). "Surface shape and curvature scales."
   *Image and Vision Computing*, 10(8), 557–564.**
   ScienceDirect: [sciencedirect.com/science/article/pii/026288569290076F](https://www.sciencedirect.com/science/article/pii/026288569290076F)
   · free full PDF mirror: [forums.fast.ai/uploads/default/original/2X/a/a4ef2b9b5d71c83ff887680800b0b58feae42d35.pdf](https://forums.fast.ai/uploads/default/original/2X/a/a4ef2b9b5d71c83ff887680800b0b58feae42d35.pdf)
   · metadata/open PDF link: [semanticscholar.org/paper/…/a4ef2b9b5d71c83ff887680800b0b58feae42d35](https://www.semanticscholar.org/paper/Surface-shape-and-curvature-scales-Koenderink-Doorn/a4ef2b9b5d71c83ff887680800b0b58feae42d35)
   — **the origin paper**, defining both the shape index and curvedness exactly as this code
   uses them.
2. **Tang, S., Godil, A. (2012). "An evaluation of local shape descriptors for 3D shape
   retrieval." *Proc. SPIE* 8290 (IS&T/SPIE Electronic Imaging 2012).**
   Free PDF (arXiv:1202.2368): [arxiv.org/pdf/1202.2368](https://arxiv.org/pdf/1202.2368)
   — systematically benchmarks local 3D shape descriptors including **shape index and
   curvedness** on SHREC 2011 non-rigid watertight mesh retrieval, in a bag-of-words
   pipeline: empirical evidence from a *retrieval* benchmark, not just a differential-geometry
   paper, which is QRCAD's actual use case.
3. **Matsuyama, K., Shimizu, T., Kato, T. (2023). "Systematic Classification of Curvature and
   Feature Descriptor of 3D Shape and Its Application to 'Complexity' Quantification
   Methods." *Entropy*, 25(4), 624.** Fully open access.
   Free PDF (PMC): [pmc.ncbi.nlm.nih.gov/articles/PMC10137503/](https://pmc.ncbi.nlm.nih.gov/articles/PMC10137503/)
   — classifies curvature-based feature descriptors (Gaussian, mean, Casorati, shape index)
   and studies how they quantify geometric complexity, situating the shape-index approach in
   the modern landscape. *(Caveat flagged by the researchers: this paper surveys curvature
   **definitions**, and was not independently checked for whether it compares quadric-fit
   versus normal-cycle versus cubic-fit **estimators** — do not over-attribute the
   estimator-comparison framing below to it.)*

   *(Additional non-counted context: the Tangelder & Veltkamp survey explicitly discusses
   histograms of shape-index values over a mesh as a local-feature 3D retrieval method —
   [free PDF](https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf).)*

### How it works, part by part

**Stage 1 — find each point's neighbourhood.**
```
dist, idx = cKDTree(P).query(P, k=k_max+1, distance_upper_bound=r)
idx, dist = idx[:, 1:], dist[:, 1:]          # drop the point itself
```
At each of the 20,000 sampled points, find the nearby points within radius
$r = 0.02\,D_\varnothing$ (2% of the part's diameter), capped at the 30 nearest. Physically:
zoom in on a small disk of surface around this point and see how it curves.

**Stage 2 — filter the neighbours, twice, before fitting anything.**

*Filter A — the thin-wall backface exclusion (`BACKFACE_COS = -0.5`, i.e. 120°). This is the
version-2 fix.*
```
valid &= cosang >= BACKFACE_COS
```
Consider a 2 mm sheet-metal plate. A point on the front face and the point directly behind it
on the back face are geometrically *close in 3D space* — well within the patch radius — but
they belong to two different, nearly opposite-facing surfaces. Including the back-face point
in the fit would make the plate look like it has an impossibly sharp fold. (Worse: before the
v2 fix, such a point could be left with no usable consistent neighbour set at all, producing
an empty/degenerate feature vector for the whole plate.) So any candidate neighbour whose
normal faces more than 120° away from the centre point's normal is dropped **first**, before
anything else.

*Filter B — the crease skip, at the shared $\tau = 20°$.*
```
crease = np.any(valid & (cosang < cos_tau), axis=1)
smooth = ~crease & (valid.sum(axis=1) >= min_nb)
```
Among the *surviving* neighbours, if **any** still has a normal more than 20° away, the whole
point is judged to be sitting next to a genuine sharp edge and is **skipped entirely** — DAD
is expected to characterise that edge instead. Points left with fewer than
`min_neighbors = 6` valid neighbours are also skipped: a 5-parameter quadratic cannot be
reliably fitted from fewer than 6 data points.

**Stage 3 — build a local coordinate frame and fit the quadric (project equation 19).**
```
ex, ey = _tangent_frames(N)                  # two directions lying flat on the surface
d = P[safe] - P[:, None, :]
x, y, z = d·ex, d·ey, d·N                    # neighbour offsets in the local frame
A = np.stack([x*x, x*y, y*y, x, y], axis=2) * valid[:, :, None]
... np.linalg.solve(AtA + ridge, Atz)[:, :3]
```
Each neighbour's offset is re-expressed in a frame where $z$ runs along the centre point's own
outward normal and $x, y$ span the tangent plane. Then least squares fits
$z = ax^2 + bxy + cy^2 + dx + ey$ — a **Monge patch**, the standard local surface model. A
tiny ridge term `1e-12 * trace(AtA)` is added so that nearly-collinear neighbour sets still
produce a solvable system instead of a singular matrix. Only the three quadratic coefficients
$a, b, c$ are kept; $d$ and $e$ are nuisance parameters absorbing any slight tilt.

**Stage 4 — read the principal curvatures off $a, b, c$.**
```
mean = -(a + c);  rad = np.sqrt((a-c)**2 + b**2)
k1, k2 = mean + rad, mean - rad
```
The Hessian (second-derivative matrix) of the fitted patch at the origin is
$\begin{pmatrix} 2a & b \\ b & 2c \end{pmatrix}$, whose eigenvalues are
$(a+c) \pm \sqrt{(a-c)^2 + b^2}$. The leading minus sign flips the convention so that
**positive means the surface bulges outward along the normal**: an outward-facing patch of a
sphere gives positive $\kappa_1, \kappa_2$. By construction $\kappa_1 \geq \kappa_2$ and
$\kappa_1 - \kappa_2 = 2\rho \geq 0$ always — which is exactly what keeps the `atan2` in the
next step inside $[-\pi/2, \pi/2]$.

**Stage 5 — the shape index: Koenderink's rescaling.**
$$\mathrm{SI} = \frac{2}{\pi}\operatorname{atan2}(\kappa_1 + \kappa_2,\;\kappa_1 - \kappa_2)$$
This takes the *ratio* information in $(\kappa_1, \kappa_2)$ — specifically the angle of the
2D vector $(\kappa_1 - \kappa_2,\ \kappa_1 + \kappa_2)$ — and rescales it onto a bounded
$[-1, 1]$ range, completely independent of how large the curvatures are in absolute terms.
Read it as:

| SI | Local shape |
|---|---|
| $+1$ | **dome / cap** — $\kappa_1 \approx \kappa_2 > 0$, bulging equally in every direction (sphere-like convex) |
| $+0.5$ | **ridge** — cylinder-like, curving one way, flat the other, convex |
| $0$ | **perfect saddle** — $\kappa_1 > 0 > \kappa_2$ in balance, curving up one way and down the other (Pringle chip) |
| $-0.5$ | **groove** — cylinder-like but concave |
| $-1$ | **pit / dent** — sinking in equally in every direction |

Because it is an `atan2` of a ratio, **a huge gentle dome and a tiny sharp dome give exactly
the same SI.** That is the point.

**Stage 6 — curvedness: the magnitude, normalised by the whole mesh.**
$$\mathrm{CV} = \sqrt{\tfrac{1}{2}(\kappa_1^2 + \kappa_2^2)} \cdot \sqrt{A/(4\pi)}$$
The first factor is the root-mean-square of the two principal curvatures: "how curved,
period, regardless of type." The second is the flagged whole-mesh normaliser — the radius of
an equal-area sphere — which turns an inverse length into a dimensionless relative number
with $\mathrm{CV} = 1$ for a sphere of any size.

**Stage 7 — classify flat points and split them off.**
```
curved = ccv >= flat_eps          # flat_eps = 0.1
flat_share = 1.0 - float(curved.mean())
```
Points with $\mathrm{CV} < 0.1$ — ten times flatter than a ball of the same area — are called
flat and **excluded from the main histogram**. Their count instead rolls up into the single
97th scalar dim. Note: `curved.mean()` is taken over the points that got a *fit*, so the flat
share is the fraction of **curvature-eligible** samples (not of all 20,000) that read flat.

**Stage 8 — the joint 2D histogram.**
```
H, _, _ = np.histogram2d(np.clip(si[curved], -1.0, 1.0),
                         np.clip(np.log10(ccv[curved]), log10(0.1), log10(100.0)),
                         bins=[12, 8], range=[[-1,1],[log10(0.1), log10(100.0)]])
return np.append(hellinger(H.ravel()), flat_share)
```
12 shape-index bins × 8 log-curvedness bins = **96 dims**, flattened and Hellinger-embedded.
Curvedness is binned on a $\log_{10}$ scale over $[0.1, 100]$ — three decades — because
curvature spans orders of magnitude and a linear histogram would waste nearly every bin on the
sharp end.

**Stage 9 — reduce to one scalar: the flat share**, the 97th dim, z-scored in fusion. A flat
plate scores near 1; a fully rounded organic shape near 0. Together with the histogram, this
distinguishes "mostly flat panels with a few sharp domes" from "uniformly gently curved
everywhere" — which neither number alone could do.

### What you could change

- **The neighbourhood radius.** $0.02\,D_\varnothing$ now. Larger smooths over more detail
  (good for noisy meshes, bad for small genuine features, which blur into "flat"); smaller
  resolves finer detail but becomes sensitive to tessellation noise and to having too few
  points in the patch. A fundamentally better option: an **adaptive** radius tied to local
  feature size (local sampling density, or local edge-length scale) rather than one global
  number, since a part that mixes very large flat regions with very small filleted details
  cannot be served well by a single radius.
- **The k-NN cap (30).** It bounds cost and prevents over-smoothing in densely sampled
  regions. Removing it (pure radius-based) uses every nearby point, at higher cost. Pure
  k-NN with no radius at all would adapt automatically to local density but could pull in
  points far outside the intended scale in sparse regions.
- **The flat threshold (`flat_eps = 0.1`).** An absolute cutoff in the normalised CV units.
  A relative/percentile threshold computed per mesh ("flat = bottom x% of *this* part's
  curvedness distribution") would adapt to parts whose overall curvature profile differs.
- **The crease exclusion threshold (`tau_deg = 20°`).** Shared with DAD. Smaller pushes more
  borderline points into "skipped as near an edge" (DAD's territory); larger lets Curvature
  attempt a less reliable fit closer to real creases.
- **The thin-wall cosine (`BACKFACE_COS = -0.5`).** Tunable looser or tighter. A
  fundamentally different fix for the *same* underlying problem: switch from a Euclidean-ball
  neighbour search to a **geodesic** (surface-walking) one, which would exclude the far side
  of a thin wall correctly without any ad hoc normal-angle cutoff — at the cost of a local
  graph-distance computation instead of a single k-d tree query.
- **The curvature estimator.** Local quadric least squares (current). Literature
  alternatives: the **normal-cycle** method (Cohen-Steiner & Morvan-style), which estimates
  curvature from the angle-weighted distribution of edge normals around a vertex without any
  explicit patch fit — more robust to irregular triangulations, less smooth on coarse meshes;
  **cubic** (higher-order) polynomial patch fitting, which separates true curvature from noise
  better but needs more neighbours; and discrete-differential-geometry operators
  (cotangent-weighted discrete mean/Gaussian curvature at vertices), which avoid the local
  frame entirely but demand well-conditioned mesh connectivity.
- **The log bin range $[0.1, 100]$** — **explicitly the project's own empirical choice, not
  from any paper.** Alternatives: percentile-based bin edges fitted per mesh; a different log
  base; or a hybrid linear-near-flat / log-for-larger scheme giving extra resolution just
  above the flat threshold, where many CAD parts (gentle fillets) cluster.
- **Histogram structure.** A 12×8 joint grid now. Separate 1D histograms of SI and CV would
  be cheaper and denser but would lose the joint type×magnitude correlation that is the whole
  reason for a 2D grid. Different (si_bins, cv_bins) splits trade resolution between axes.
  Adding skewness/kurtosis of the SI distribution as extra scalars is another option.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| sampled point | one of 20,000 evaluation sites | a dot scattered over the surface where the local bend is measured (not every vertex — a fixed-size random sample, so meshes of wildly different resolution are treated alike) | more samples = less noisy histogram, linearly slower; fewer = noisier, especially on small intricate parts |
| local patch | the neighbourhood used for the fit | the small cluster of nearby dots (within the radius, at most 30) used to estimate the surface's bend at one point. Physically: zoom in on a small disk of surface and see how it curves | bigger radius = a blurrier, more averaged disk (small sharp features smooth away, and the method can start "seeing" an unrelated nearby surface); smaller = truer to fine features but with fewer points to average and more easily fooled by mesh noise |
| $r$ | patch radius, $0.02\,D_\varnothing$ | the physical size of that disk: 2% of the part's overall diameter | see above |
| $x, y, z$ | local frame coordinates | $z$ runs straight out along the point's own normal; $x$ and $y$ lie flat on the surface. Every neighbour's offset is re-measured in these | this frame is what makes the fit a *local* statement about bending rather than a statement about where the part sits in space |
| $a, b, c, d, e$ | quadric fit coefficients | the five numbers of the best-fitting bowl/saddle shape $z = ax^2 + bxy + cy^2 + dx + ey$ through the neighbour cloud. $a, b, c$ carry the curvature; $d, e$ just absorb a slight tilt | a higher-order fit (cubic) would add more coefficients and separate curvature from noise better, at the cost of needing more neighbours |
| $\kappa_1, \kappa_2$ (kappa) | principal curvatures | the maximum and minimum amounts the surface bends, measured in the two perpendicular directions where bending is most and least extreme. For a cylinder: one direction is dead flat along the axis (curvature 0) and the other wraps tightly around it (large). For a sphere: both bend equally. Physically: slice the surface with a thin plane through the point in every possible direction and measure how curved each slice is — $\kappa_1$ is the sharpest slice, $\kappa_2$ the flattest | these are derived, not tuned; but changing the *estimator* upstream changes how accurately they are measured on a noisy or coarse mesh |
| $\mu$ | mean of the two curvatures | $-(a+c)$, the average bend; the minus sign is the sign convention making outward bulges positive | — |
| $\rho$ | half-difference of the curvatures | $\sqrt{(a-c)^2+b^2}$, how much the two principal bends differ; always $\geq 0$ | being always non-negative is what keeps `atan2`'s second argument non-negative and SI inside $[-1,1]$ |
| $\mathrm{SI}$ | shape index | **one bounded number in $[-1,1]$ answering "what *kind* of bump is this?", completely separate from how big or sharp it is.** $+1$ dome, $+0.5$ ridge, $0$ saddle, $-0.5$ groove, $-1$ pit | a derived, bounded quantity; you cannot really change SI itself, only the estimator feeding it |
| $\operatorname{atan2}$ | two-argument arctangent | the safe way to turn a pair of numbers into an angle; used here on $(\kappa_1+\kappa_2, \kappa_1-\kappa_2)$ to extract the *ratio* information while discarding the magnitude | — |
| $2/\pi$ | rescaling constant | `atan2` with a non-negative second argument returns $[-\pi/2, \pi/2]$; multiplying by $2/\pi$ maps that exactly onto $[-1, 1]$ | a pure convenience, fixing the output range for clean binning |
| $\mathrm{CV}$ | curvedness | **one non-negative number answering "how strongly curved is this point, regardless of what type?"** A huge gentle dome and a tiny sharp pit share an SI family but differ hugely in CV | normalised here so a perfect sphere of **any** size reads $\mathrm{CV} \approx 1$ everywhere |
| $\sqrt{A/(4\pi)}$ | whole-mesh size normaliser | the radius of a sphere whose surface area equals this mesh's total area — **the flagged extra factor the textbook formula omits.** It converts an inverse-length curvature into a dimensionless "relative to a ball of my own area" number | without it, CV is in units of 1/length and the descriptor is not scale-invariant; with it, the flat threshold and log bin range have fixed, part-independent meaning |
| `flat_eps` | flat threshold, 0.1 | the cutoff below which a point counts as flat and is routed to the flat-share scalar instead of the histogram. 0.1 means "ten times flatter than a ball of the same area" | lower calls fewer points flat, filling the histogram's low-curvature bins with marginal data; higher sweeps more of the part into the single flat number |
| `cv_max` | log-bin ceiling, 100 | the top of the log-curvedness range; CV values above it are clipped into the last bin | project's own empirical choice, as is 0.1 at the bottom |
| $\log_{10}$ | base-10 logarithm | spreads three decades of curvedness ($0.1$ to $100$) evenly across 8 bins; without it a linear histogram would put nearly every point in the first bin | changing the base or dropping the log changes how finely gentle versus sharp curvature is resolved |
| `tau_deg` | crease threshold, 20° | shared with DAD: if a neighbour's normal still differs by more than this after thin-wall filtering, the point is judged to sit next to a genuine crease and is skipped here, left for DAD | shifts the DAD/Curvature division of labour |
| `BACKFACE_COS` | thin-wall exclusion cosine, $-0.5$ (120°) | drop any candidate neighbour facing more than 120° away from the centre point, **before** anything else: it is the far skin of a wall thinner than the patch radius, geometrically close but not part of the same local surface | the v2 fix; without it a thin plate reads as an impossibly sharp fold, or (pre-v2) produced an empty vector |
| `min_neighbors` | 6 | the fewest usable neighbours needed to attempt a fit at all; below this the point is skipped | a 5-parameter quadratic needs at least 6 points; raising it makes fits more reliable but skips more of the surface |
| 12 × 8 grid | joint 2D histogram, 96 dims | tabulates jointly how much of the surface falls into each (shape-type, curvature-strength) combination | the **joint** grid preserves facts like "this part has lots of *sharp* domes but only *gentle* saddles", which two independent 1D histograms would destroy |
| flat share | the 97th scalar dim | what fraction of all curvature-eligible samples read as flat. A flat plate scores near 1; a fully rounded shape near 0 | the only z-scored dim in this block |

**Also keep in mind**

- **"Reads as flat" conflates two different things.** With a fixed $0.02\,D_\varnothing$ patch
  radius, a genuinely flat facet wider than the radius correctly reads flat — but so does a
  facet that is merely *coarser* than the radius, even if the real underlying surface is
  gently curved. On a very low-poly region the patch is too small to see the curvature that
  is actually there. The file's own limitation note says it plainly: triangles wider than
  $0.02\,D_\varnothing$ look flat.
- The quadric fit assumes the Monge patch's first fundamental form is the identity at the
  origin, which is only exactly true when $d = e = 0$. The code fits $d$ and $e$ and then
  ignores them, so the curvature read-off is a first-order approximation. On a well-sampled
  smooth patch the error is negligible; on a strongly tilted patch it is not.
- The flat share's denominator is the set of points that got a fit, **not** all 20,000
  samples. Points skipped for being near a crease or having too few neighbours appear in
  neither the histogram nor the flat share. A part that is almost all creases will therefore
  have most of its surface represented in DAD and almost none in Curvature.
- If **no** point survives filtering, the whole 97-vector is returned as zeros.
- Memory: all patches are fitted at once (about 25 MB at defaults). The file's TODO suggests
  chunking if the sample count grows.
- The project's own empirical choices here — the log range $[0.1, 100]$, the flat threshold
  $0.1$, the $12\times 8$ grid split, $\mathrm{CV}$'s extra $\sqrt{A/4\pi}$ normalisation —
  are **not** from Koenderink and van Doorn or from any other cited paper. The literature
  supplies SI and CV as definitions; the binning and thresholding are this project's
  engineering.

---

## 10. CRS-R — ring / radial profile around the principal axes

**File:** `src/descriptors/crs_r_ring_profile.py` · **version 1** · **dim 128** ·
**n_hist 128** · **metric hellinger** · **T R S M, with the axis caveat**

Axis selection (project equation 22), from the sample covariance eigenvalues
$\lambda_1 \geq \lambda_2 \geq \lambda_3$:

$$s = \arg\min_{a \in \{1,2,3\}} \frac{\left|\lambda_{a+1} - \lambda_{a+2}\right|}{\lambda_1}
\quad (\text{indices mod } 3)$$

Per-point radial distance from an axis line:

$$\rho^{(a)} = \frac{\left\lVert (p - c) \times e_a \right\rVert}{D_\varnothing}$$

$$\text{output} = \Big[\;
\underbrace{\sqrt{\text{hist}_{64}\!\left(\rho^{(s)};[0,0.75]\right)}}_{\text{turning axis}}
\;\Big|\;
\underbrace{\sqrt{\text{hist}_{32}\!\left(\rho^{(o_1)}\right)}}_{\text{axis 2}}
\;\Big|\;
\underbrace{\sqrt{\text{hist}_{32}\!\left(\rho^{(o_2)}\right)}}_{\text{axis 3}}
\;\Big]$$

over all 20,000 surface samples.

> *Major correction against the research notes.* The notes describe CRS-R as **one** 128-bin
> histogram of distance to **one** principal axis, with the axis chosen as the largest- or
> smallest-eigenvalue eigenvector. **The code does neither.** It computes **three** separate
> histograms — **64 bins for the chosen turning axis, plus 32 bins for each of the other two
> axes** — each independently normalised and square-rooted, then concatenated to 128 dims.
> And the axis is chosen by `symmetry_axis()`, which picks **the axis whose *other two*
> eigenvalues are most nearly equal**, not the largest or smallest. The histogram range is a
> fixed $[0, 0.75]$, not the observed range. See "How it works" for why each of those choices
> is the right one.
>
> *This chapter and chapter 13 (CRS-A) are siblings:* both call the same
> `symmetry_axis()` and `axis_distance()` helpers, both live in or import from this file, and
> both inherit the same axis-ambiguity limitation. CRS-R measures **distance from** the axis;
> CRS-A measures **angle around** it.

### Why this formula

A huge fraction of mechanical CAD parts are built around **one dominant rotational axis**.
Shafts, bushings, bolts, bosses, counterbores, turned housings, pins, flanges — all of them
are solids of revolution or close to it, produced by turning, drilling or extruding along a
spin axis. For such a part, the single most discriminating fact about a surface point is not
its absolute position but **how far it sits from the spin axis** — exactly what a lathe
operator or a CNC turning program cares about.

CRS-R measures that directly: for every sampled surface point, the perpendicular distance to
the axis line, histogrammed over the whole part. The retrieval problem it solves: two parts
that are "the same kind of thing" — two stepped shafts with different step counts, two
flanged bosses — have a similar *profile* of radius-versus-amount-of-surface even when their
exact silhouettes and absolute sizes differ. A radial histogram is a compact, point-order-
independent summary of that profile. It is the 3D analogue of looking at a part's engineering
drawing and reading off "how much of this part is skinny near the axis, how much flares out".

The lineage is Ankerst et al.'s **shape histograms**, which partition 3D space into concentric
shells around a reference point and angular sectors around an axis, and count how much
surface falls into each bin
([Ankerst et al., SSD '99](https://www.cs.jhu.edu/~misha/Papers/Ankerst99.pdf)). CRS-R is the
"shell"-style half of that construction, specialised to use *axis* distance rather than
*centroid* distance — which is precisely what makes it sensitive to cylindrical and
rotational structure rather than to general bulkiness (which is D1's job, chapter 1).

**Why three axes and not one.** Computing the profile against all three principal axes and
concatenating does two things. It keeps genuinely different information — a flange's profile
looks very different measured along its spin axis than measured across it — and it partially
masks the axis-selection ambiguity, because the result is a function of the whole frame
rather than of one arbitrarily chosen member of it. (Masks, not fixes: the *ordering* of the
three histograms still depends on which axis was picked as $s$.)

**Why the chosen axis gets 64 bins and the others 32.** A turned part's radial profile is the
information-dense one — step diameters, groove radii, flange outer diameters all show up as
sharp peaks — so it deserves double the resolution. The off-axis profiles are broader and
smoother and 32 bins suffice.

### Where it came from

1. **Ankerst, M., Kastenmüller, G., Kriegel, H.-P., Seidl, T. (1999). "3D Shape Histograms
   for Similarity Search and Classification in Spatial Databases." *Advances in Spatial
   Databases (SSD '99)*, LNCS 1651, 207–226.**
   Free PDF: [cs.jhu.edu/~misha/Papers/Ankerst99.pdf](https://www.cs.jhu.edu/~misha/Papers/Ankerst99.pdf)
   · mirror: [cs.princeton.edu/courses/archive/fall09/cos429/papers/ankerst.pdf](https://www.cs.princeton.edu/courses/archive/fall09/cos429/papers/ankerst.pdf)
   — the foundational paper introducing shell histograms (distance-from-reference bins) and
   sector histograms (angle-around-an-axis bins) for 3D shape similarity search. CRS-R's
   "radial distance from an axis, histogrammed" is a direct conceptual descendant.
2. **Tangelder, J.W.H., Veltkamp, R.C. (2008). "A Survey of Content Based 3D Shape Retrieval
   Methods." *Multimedia Tools and Applications*, 39(3), 441–471.**
   Free PDF: [cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf](https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf)
   — surveys shape histograms built from axis-relative quantities, explicitly including "the
   moment of inertia about the axis" and "the average distance from the surface to the axis"
   as component histograms of a combined descriptor, directly paralleling CRS-R. It also flags
   (§2.8) that **principal-axis eigenvectors become ambiguous when eigenvalues coincide** —
   the same caveat this project documents.
3. **Burić, M., Pernot, J.-P., et al. (2023). "A Framework for Detection of Exact Global and
   Partial Symmetry in 3D CAD Models." *Symmetry* (MDPI), 15(5), 1058.** Open access.
   [mdpi.com/2073-8994/15/5/1058](https://www.mdpi.com/2073-8994/15/5/1058)
   — grounds the mechanical-CAD motivation: machined and turned parts routinely carry global
   axisymmetric structure worth detecting and exploiting explicitly. Its framework for finding
   axisymmetry in B-rep models is the engineering counterpart to why a retrieval descriptor
   would summarise surface distribution relative to a candidate rotation axis at all.

### How it works, part by part

**Stage 1 — build the principal frame.** This happens once per mesh, in
`preprocessing.py::axes`, and is shared by CRS-R, CRS-A and PHD:
```
center = P.mean(axis=0)
C = X.T @ X / len(X)                   # 3x3 covariance of the sample positions
w, V = np.linalg.eigh(C)               # eigenvalues w, eigenvectors as columns of V
```
The covariance matrix of the 20,000 sample positions about their mean records how the point
cloud is spread in every direction. Its three eigenvectors are the mutually perpendicular
directions of extremal spread — the part's natural length, width and height directions — and
the eigenvalues say how much spread there is along each. Eigenvector *signs* are then fixed
by a skewness convention and the frame is made right-handed, but the axis-based descriptors
only use the axis as a *line*, so those signs do not matter to them.

**Stage 2 — pick the turning axis (project equation 22).**
```
gaps = [abs(eigvals[(a+1)%3] - eigvals[(a+2)%3]) / lam1 for a in range(3)]
s = int(np.argmin(gaps))
```
This is the clever bit, and worth reading carefully. **A round, turned part is equally wide
in the two directions perpendicular to its spin axis.** So the spin axis is identified not by
being longest or shortest, but by being *the axis whose other two spreads are most nearly
equal*. For a shaft, the two cross-axes have identical spread and the gap is zero; for a
flat turned disc, the spin axis is the *short* one and again the two in-plane spreads match.
A rule based on "largest eigenvalue" would get the shaft right and the disc completely wrong.
The gap is divided by $\lambda_1$ to make the comparison scale-free.

**Stage 3 — capture the raw geometry: the point-to-line distance, via a cross product.**
```
X = mesh.samples.points - center
rho = np.linalg.norm(np.cross(X, V[:, a]), axis=1) / mesh.diameter
```
The cross product $(p - c) \times e_a$ produces a vector whose **length equals the area of the
parallelogram spanned by the two inputs**. Since $e_a$ is a *unit* vector, that parallelogram
has base 1, so its area equals its height — which is exactly the perpendicular distance from
$p$ to the infinite line through $c$ in direction $e_a$. This is the standard point-to-line
distance formula, and it answers a genuinely different question from D1's
$\lVert p - c \rVert$: *how far from the spin axis*, not *how far from the centre point*. For
a long shaft those two numbers are wildly different.

**Stage 4 — translation and rotation invariance.** Translating or rotating the part moves
$c$ and all three $e_a$ along with it, so the cross-product magnitude is unchanged.

**Stage 5 — mirror invariance.** Mirroring flips the *direction* of the cross product but not
its *length*, and $\rho$ uses only the length.

**Stage 6 — normalise for scale: divide by $D_\varnothing$.** Gives a dimensionless ratio, so
geometrically similar parts at different physical sizes produce the same profile.

**Stage 7 — bin into three histograms on the fixed range $[0, 0.75]$.**
```
for a, bins in ((s, 64), (others[0], 32), (others[1], 32)):
    parts.append(hellinger_hist(rho, int(bins), 0.0, 0.75))
```
The fixed upper bound of 0.75 is justified in the file: **no point of a part can be more than
about 0.75 $D_\varnothing$ from its centre**, so nothing is clipped. (Jung's theorem gives the
tight bound $D/\sqrt{3} \approx 0.577$ for the enclosing ball of a set of diameter $D$; 0.75
is a safe margin.) The design PDF gives no range, so this is the project's own choice —
but a principled one, and it matters: a *fixed* range means two parts' histograms are directly
comparable bin-for-bin, whereas a per-mesh observed range would make bin $k$ mean something
different for every part.

Each of the three histograms is normalised to sum to 1 and square-rooted **independently**,
so all three are equally loud inside the block.

**Stage 8 — reduce to scalars: none.** `self.dim = self.n_hist = 128`. The whole block is
histogram dims.

### What you could change

- **Bin allocation.** 64 + 32 + 32 now. More bins on the turning axis would resolve finer
  step structure (distinguishing a 3-step from a 4-step shaft) but need more points per bin;
  fewer would be smoother. You could also give all three axes equal bins.
- **Which axis to call the turning axis.** The minimal-eigenvalue-gap rule (current) versus
  the axis of greatest elongation (intuitive for long shafts, wrong for discs) versus the
  axis of least elongation (right for discs, wrong for shafts) versus a **detected
  symmetry/revolution axis** fitted directly, in the spirit of
  [Burić et al.](https://www.mdpi.com/2073-8994/15/5/1058) or a dedicated turning-axis
  detector — more expensive, but **not subject to the PCA tie-breaking ambiguity** and
  directly meaningful for genuinely axisymmetric parts. A reflective-symmetry-refined axis
  (Sfikas/Theoharis-style pose normalisation) is another option for near-symmetric parts.
- **How many axes to use.** Three now. Using only the turning axis would cut the block to 64
  dims; averaging the three instead of concatenating would make the result a fully symmetric
  function of the frame, fully masking the ordering ambiguity at the price of losing the
  distinction between along-axis and across-axis structure.
- **The scale denominator.** $D_\varnothing$ now; RMS radius, bounding-box diagonal and
  $\sqrt{A}$ are alternatives, each with different sensitivity to one thin stray pin skewing
  the diameter.
- **The histogram range.** Fixed $[0, 0.75]$ now. A tighter fixed bound (0.6) would use the
  bins more efficiently; a per-mesh observed range would waste no bins at all but would
  destroy bin-for-bin comparability across parts.
- **Binning scheme.** Linear bins (current) versus log-spaced (more resolution near the axis,
  where much of a turned part's surface sits) versus adaptive/quantile bins (equal count
  rather than equal width).

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $p$ | sample point | one of 20,000 dots scattered over the part's outer surface | fewer dots makes the histogram blockier; more smooths it at linear cost |
| $c$ | centre of the sample cloud | the mean position of the 20,000 dots — roughly where the part balances. (Note: this is the *sample mean*, slightly different from the area-weighted centroid D1 uses) | a biased sample shifts the centre and distorts every radius downstream |
| $e_a$ | principal axis $a$ (a unit vector) | one of the part's three natural directions — its length, width and height axes — found from the spread of the dot cloud, like PCA | which axis you treat as "the" turning axis completely changes the 64-bin histogram's shape; this is the single most consequential design choice in the descriptor |
| $\lambda_1 \geq \lambda_2 \geq \lambda_3$ | covariance eigenvalues | how much the dot cloud spreads along each of the three axes, largest first | their *relative* sizes are what the axis-selection rule reads |
| $s$ | index of the chosen turning axis | the axis whose **other two spreads are most nearly equal** — because a round turned part is equally wide in the two directions perpendicular to its spin axis | a rule based on "longest axis" would pick correctly for a shaft and incorrectly for a turned disc; this rule gets both |
| $o_1, o_2$ | the other two axis indices | in order of decreasing spread | their 32-bin histograms occupy fixed positions in the block, so their *ordering* still depends on which axis was chosen as $s$ |
| $p - c$ | point relative to the centre | the arrow from the part's centre out to one surface dot | pure bookkeeping before the cross product |
| $\times$ | cross product | an operation on two arrows producing a third arrow whose **length** is the area of the parallelogram they span. Because $e_a$ has length 1, that area equals the **perpendicular distance from the point to the axis line** | a fixed mathematical operation, not a tunable — but note it measures distance to the **axis line**, which is different from (and usually smaller than) the point-to-centre distance D1 uses |
| $\lVert \cdot \rVert$ | length of a vector | the ordinary ruler length | taking the length (and discarding the cross product's direction) is what gives mirror invariance |
| $\rho$ (rho) | normalised radial distance | **the final per-point number: how far from the axis, as a fraction of the part's overall size** | this is the quantity that gets histogrammed; it is what makes the descriptor describe how cylindrical, thin or flared the part is at each radius |
| $D_\varnothing$ | part diameter | the project's scale reference | using a different reference changes how sensitive $\rho$ is to one far-flung outlier like a thin stray pin |
| 0.75 | the fixed histogram ceiling | the upper bound of the radial range, chosen because no point of a part can sit further than about $0.75\,D_\varnothing$ from its centre, so nothing is ever clipped | a **fixed** range is what makes bin $k$ mean the same physical thing for every part in the database; a per-mesh range would break that |
| 64 / 32 / 32 bins | the three histogram resolutions | the chosen turning axis gets double resolution because a turned part's radial profile is the information-dense one | more bins = sharper step detail, noisier with a fixed point budget |

**Also keep in mind**

- **The axis ambiguity, stated plainly.** When the sample covariance is **isotropic** — the
  part is equally spread in all three directions, as with a cube, a sphere, or a regular
  polyhedron — the eigen-decomposition has **no unique answer**: any rotation of the
  eigenvectors within the degenerate eigenspace is an equally valid solution. The
  eigen-solver still returns *some* specific vector, by floating-point tie-breaking, but which
  one it returns is arbitrary and can change under an otherwise harmless rotation of the
  input. Because CRS-R's whole histogram is built relative to that axis, **CRS-R is not
  perfectly rotation-invariant for such parts.** `preprocessing.py` logs this at DEBUG level
  whenever the relative eigen-gap falls below `AXIS_DEGENERACY_TOL = 1e-3`. `CLAUDE.md`
  records it as an accepted known limitation, not a bug to patch quietly — for a perfect cube
  there genuinely is no principled unique axis to fall back on.
- The minimal-gap rule has a second-order version of the same problem: if two of the three
  gaps are nearly equal, which axis gets called $s$ can flip, reshuffling which histogram
  lands in which position of the 128-vector. Even on a non-isotropic part, a near-tie in the
  *gaps* is enough to destabilise the block.
- CRS-R's reference point $c$ is the **sample mean**, while D1's is the **area-weighted
  centroid**. On a part with very uneven triangle sizes these differ slightly. Both are
  translation-invariant, so neither is wrong, but they are not the same number.
- See chapter 13 for CRS-A, which reuses this exact axis to measure angle *around* the axis
  instead of distance *from* it, and chapter 12 for PHD, which uses this axis as its
  filtration function.
- **No single paper describes CRS-R verbatim.** The three sources substantiate its *component
  ideas* — axis-relative shape histograms, and the PCA-degeneracy caveat. The combination
  (three-axis radial histogram, minimal-gap axis rule, fixed $[0,0.75]$ range, 64/32/32 split,
  Hellinger metric) is **this project's own synthesis.**

---

## 11. T1 — genus, bodies, cavities and boundary loops

**File:** `src/descriptors/t1_genus.py` · **version 2** · **dim 4** ·
**n_hist 0** · **metric l2** · **T R S M**

Per connected component $c$:

$$\chi_c = V_c - E_c + F_c, \qquad
g_c = \max\!\left(0,\;\frac{2 - \chi_c - b_c}{2}\right)$$

Cavity test, per component, using signed volume taken about **that component's own centroid**:

$$\text{cavity}(c) \iff
\begin{cases}
\mathrm{Vol}_c < 0 & \text{if } b_c = 0 \ (\text{sealed})\\
\mathrm{Vol}_c < -10^{-9} A^{3/2} & \text{if } b_c > 0 \ (\text{open sheet})
\end{cases}$$

$$\text{output} = \Big[\;n_{\text{bodies}},\;\;
\log\!\left(1 + \textstyle\sum_c g_c\right),\;\;
n_{\text{cavities}},\;\;
\textstyle\sum_c b_c \;\Big]$$

with $n_{\text{bodies}} = n_{\text{components}} - n_{\text{cavities}}$. Computed exactly;
nothing is sampled.

> *Correction against the research notes.* The notes state the open-sheet tolerance uses
> **that component's** surface area, $A_c^{1.5}$. **The code uses the whole mesh's area:**
> `tol = VOLUME_TOL * mesh.area ** 1.5`. One global tolerance for every component, scaled to
> the whole part's size. The notes also omit the `max(0, ...)` clamp on $g_c$, which the code
> applies so that a broken mesh can never report a negative hole count.

### Why this formula

Every other descriptor in this pipeline is built from the *positions* of points on the
surface — distances, angles, curvatures, thicknesses. All of them are blind to one specific
and, for CAD, enormously important kind of difference: **topology**.

Consider a solid cube and a cube with a cylindrical hole drilled straight through it. They
have nearly identical surface area, nearly identical point-to-point distance histograms,
nearly identical curvature almost everywhere. Thirteen of QRCAD's blocks will score them as
similar. But they are fundamentally different objects for retrieval: one is a block, the other
is a bracket or a bushing. The only reliable way to see that difference is to **count holes
and pieces directly from the mesh's connectivity**, not from its geometry.

This is a gap the classical retrieval literature identifies specifically for CAD. Tangelder
& Veltkamp's survey states that for CAD models, topological properties such as the number of
holes are **often more important for retrieval than small geometric differences**
([Tangelder & Veltkamp](https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf)).
CAD databases are full of parts distinguished mainly by hole count, hole-through-ness, and
multi-body or cavity structure.

The **Euler characteristic** is the classical tool for this, and it is the right one for a
beautiful reason: it is a **topological invariant**. Count the corners, subtract the edges,
add the faces, and the answer does not change if you translate, rotate, scale or mirror the
part. It only changes if you actually cut, glue or puncture the surface. That is exactly the
T/R/S/M invariance this project demands from every block, arriving for free with no
normalisation step at all.

Combining the Euler characteristic with a boundary-loop count — which separates "holes in the
mesh skin itself", i.e. missing patches of a non-watertight scan, from "holes through the
solid" — gives a genus. Stacking on a cavity count and a body count turns this into a compact
four-number topological fingerprint that **complements rather than duplicates** the other
fourteen blocks. The retrieval problem T1 solves: separate a tube from a rod, a 2-bolt-hole
bracket from a 4-bolt-hole one, a single casting from an assembly of loose bodies, and a
sealed hollow shell from a solid block.

### Where it came from

1. **Tangelder, J.W.H., Veltkamp, R.C. (2004 / 2008). "A Survey of Content Based 3D Shape
   Retrieval Methods."**
   Free PDF: [cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf](https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf)
   — states explicitly that for CAD models, topological properties such as hole count are
   often more important for retrieval than small geometric differences, motivating
   topology-specific descriptors for exactly the mechanical/CAD domain QRCAD targets.
2. **Symonova, O., Dao, M.-S., de Amicis, R., Ucelli, G. (2006). "Topological Descriptor for
   CAD Model with Inner Cavities." *Proc. Fourth Eurographics Italian Chapter Conference*,
   Catania.**
   Free PDF (ResearchGate): [researchgate.net/publication/221210462](https://www.researchgate.net/publication/221210462_Topological_Descriptor_for_CAD_Model_with_Inner_Cavities)
   — proposes a topological (Reeb-graph-based) descriptor built explicitly to represent CAD
   models with inner cavities and arbitrary genus, for use in a retrieval pipeline: the
   closest literature match to T1's genus-plus-cavity combination for CAD parts.
3. **Biasotti, S., Giorgi, D., Spagnuolo, M., Falcidieno, B. (2008). "Reeb Graphs for Shape
   Analysis and Applications." *Theoretical Computer Science*, 392(1–3), 5–22.**
   Free PDF (ResearchGate): [researchgate.net/publication/220148370](https://www.researchgate.net/publication/220148370_Reeb_graphs_for_shape_analysis_and_applications)
   — a widely-cited survey of topology-based shape descriptors, covering how genus and
   Euler-characteristic information is encoded via level-set/Reeb-graph structures for shape
   matching: general grounding for why topology, not just geometry, matters for retrieval.

### How it works, part by part

**Stage 1 — split the mesh into connected components.**
```
n_comp, comp = _components(nF, np.asarray(tm.face_adjacency))
```
Flood-fill the face adjacency graph: two triangles are connected if they share an edge. Each
resulting component is one "piece" you could pick up separately without cutting anything. It
is a candidate body — or, after stage 5, possibly a cavity.

**Stage 2 — count $V_c$, $E_c$, $F_c$ per component.** The code does this with an integer-key
trick (`comp * nV + vertex_index`) so that one `np.unique` pass handles all components at
once, instead of looping. Edges are counted as unique sorted vertex pairs within each
component.

**Stage 3 — compute the Euler characteristic $\chi_c = V_c - E_c + F_c$.**
This is the classic alternating sum: count corners, subtract edges, add faces. **For a closed
orientable surface of genus $g$ it always equals $2 - 2g$ regardless of how finely or coarsely
the surface happens to be triangulated.** A sphere gives 2 whether it has 20 triangles or
20 million. A torus gives 0. That mesh-independence is precisely *why* it works as a shape
descriptor rather than as an artefact of tessellation density.

**Stage 4 — count boundary loops $b_c$.**
```
bkeys = ekeys[ecount == 1]          # edges belonging to only one triangle
... _components(len(verts), inv.reshape(-1, 2))    # chain them into closed loops
```
An edge belonging to only one triangle is a **boundary edge**: the mesh skin ends there. The
code chains those edges into connected cycles and counts the cycles. These represent **holes
in the mesh skin itself** — gaps, missing patches, the signature of a non-watertight scan or
a badly exported STL — which is a completely *different* notion from a through-hole in the
solid. $b_c = 0$ means the component is watertight.

**Stage 5 — genus per component (project equation 24).**
For a surface with boundary, the Euler/genus/boundary relation generalises to
$\chi_c = 2 - 2g_c - b_c$, which rearranges to
$$g_c = \tfrac{1}{2}\left(2 - \chi_c - b_c\right)$$
The code clamps this at $\max(0, \cdot)$, so a mesh so broken that the formula would return
a negative hole count reports zero instead. This is the step that converts a bare counting
invariant into the intuitive quantity people actually mean by "how many handles or
through-holes does this piece have".

**Stage 6 — classify cavity versus body (the version-2 fix).**
```
cen = <per-component centroid>
tri = tri - cen[comp][:, None, :]
vol = np.einsum("ij,ij->i", tri[:,0], np.cross(tri[:,1], tri[:,2])) / 6.0
Vol = np.bincount(comp, weights=vol, minlength=n_comp)
tol = VOLUME_TOL * mesh.area ** 1.5
cavities = int(np.sum(np.where(bc == 0, Vol < 0.0, Vol < -tol)))
```
Each component's enclosed volume is computed by the divergence theorem: sum the signed
tetrahedron volumes from an origin to each triangle. The **sign** of that total tells outward
from inward: if the component's face normals point, in aggregate, *inward*, the volume comes
out negative — the telltale signature of an internal void (a hollow shell seen from outside
its own cavity) rather than an outward-facing solid lump.

**Why the integration origin must be the component's own centroid.** Signed volume about an
arbitrary far-away origin is not what flips sign consistently for a small nested inner shell:
the contributions from the shell's far side can swamp the near side. Re-centring each
component on itself first makes the sign test correct even for a tiny void sitting far from
the mesh origin. This is the version-2 fix and it matters: **before it, a sealed component
with a tiny, numerically noisy near-zero volume could be miscounted as an extra separate solid
body**, so trivial floating-point jitter in a mesh's normals could silently inflate
$n_{\text{bodies}}$ for a part that is functionally one solid piece with an internal void.

For a **sealed** component ($b_c = 0$), the sign alone decides — so even a micro-void counts
as a cavity. For an **open** component, its "volume" is largely numerical noise (an open sheet
has no well-defined inside), so it is only called a cavity if its volume is *clearly*
negative, past the tolerance $10^{-9} A^{3/2}$. The exponent $3/2$ is there because
$A^{3/2}$ has the units of a *volume*, which makes the tolerance scale with the part's own
size rather than being a fixed absolute number.

**Stage 7 — assemble the four numbers (project equation 25).**
```
return np.array([n_comp - cavities, math.log1p(float(g.sum())), cavities, float(bc.sum())])
```
- **dim 1, $n_{\text{bodies}}$:** how many separate solid pieces, after reclassifying cavities
  out of the count.
- **dim 2, $\log(1 + \sum_c g_c)$:** the total handle/through-hole count across all
  components, log-compressed. The `log1p` keeps a lattice-like part with hundreds of holes
  from dominating the fused vector purely by magnitude, and maps genus 0 to exactly 0.
- **dim 3, $n_{\text{cavities}}$:** how many fully sealed internal voids.
- **dim 4, $\sum_c b_c$:** total boundary loops across every component — as much a
  **data-quality flag** as a shape feature.

**Stage 8 — reduce to scalars: all four.** `self.n_hist = 0`. These are counts, not
probabilities, so all four are scalar dims, z-scored against the database in fusion and
compared by L2.

### What you could change

- **The cavity-detection rule.** Signed-volume sign about the component's own centroid
  (current, cheap, exact). Alternatives: a **ray-casting / point-in-solid containment test**
  (check whether a sealed component's centroid lies inside another component's volume) —
  robust to inconsistent face winding, but it needs an inclusion test against every other
  body instead of one volume-sign check; a **generalised winding number** test, which is the
  same idea but numerically far more stable on slightly non-manifold or self-intersecting
  STL input; or a **face-normal-consistency / outward-flux** check, mathematically equivalent
  by the divergence theorem but computed through a different numerical pathway, so a
  different set of floating-point edge cases flips sign near zero.
- **The open-component tolerance.** $10^{-9} A^{3/2}$ (current, whole-mesh area, scale-matched
  by construction). Alternatives: tie it to bounding-box volume; use a fixed absolute constant
  (simpler, but breaks scale invariance across differently-sized parts in one database); or
  expose it as a `config.toml` parameter instead of the hard-coded `VOLUME_TOL`.
- **How multi-body genus is combined into one number.** $\log(1 + \sum_c g_c)$ now.
  Alternatives: $\max_c g_c$ (emphasise the single most topologically complex body rather
  than the total — useful if one tiny high-genus fastener should not dominate a mostly simple
  assembly, or exactly the opposite, depending on your retrieval goal); a surface-area- or
  volume-weighted sum (so a high-genus but tiny sub-part contributes less); a small per-body
  **histogram** of genus values (counts of bodies with genus 0, 1, 2, ≥3) — richer, but no
  longer a one-dim summary; or $\sqrt{\sum_c g_c}$, a gentler compression curve than $\log$.
- **Using Betti numbers directly.** Genus plus the cavity sign test is essentially a
  hand-built way of recovering the Betti numbers $\beta_0$ (components), $\beta_1$
  (independent loops/handles) and $\beta_2$ (enclosed cavities) for closed orientable
  surfaces. Computing them directly via a boundary-matrix rank computation — machinery PHD
  (chapter 12) already carries — would unify the two blocks' logic, at the cost of losing
  T1's current cheap, exact, whole-mesh computation in favour of something closer to PHD's
  cost profile.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $c$ | connected component | one "piece" of the mesh you could pick up separately without cutting anything; triangles joined through shared edges | this is how the mesh is partitioned before anything is measured; non-manifold edges split pieces that should be one, which is the file's stated limitation |
| $V_c, E_c, F_c$ | vertex, edge and face counts of component $c$ | the raw count of corners, edges and triangles making up that piece | read directly off the mesh; no tunable here. Individually they change wildly with mesh resolution — but their *alternating sum* does not |
| $\chi_c$ (chi) | Euler characteristic | a single number from counting corners minus edges plus faces. For a closed genus-$g$ surface it always equals $2 - 2g$, **however finely the surface is triangulated** | derived, not tuned — but it only has this clean meaning for a proper 2-manifold surface; non-manifold mesh defects corrupt it |
| $-$ and $+$ in $V - E + F$ | the alternating signs | corners count positive, edges negative, faces positive. The alternation is what makes the total immune to subdivision: split one triangle into three and you add 1 vertex, 3 edges and 2 faces, and $+1 - 3 + 2 = 0$ | not a choice; it is the definition, and the cancellation is the whole point |
| $b_c$ | boundary-loop count | the number of separate ragged rims on that piece — i.e. **holes in the mesh skin itself**, from missing patches, not holes through the solid | zero means watertight; non-zero flags a mesh-quality problem as much as a shape feature |
| $g_c$ | genus of component $c$ | **the number of handles or through-holes that piece has.** A sphere is genus 0, a donut genus 1, a pretzel genus 3 | the main shape signal T1 is built to capture; the `max(0, ...)` clamp stops a broken mesh reporting a negative count |
| $\max(0, \cdot)$ | clamp at zero | refuse to report a negative hole count, which only arises from a corrupted mesh | removing it would let garbage input produce nonsense negative dims that then get z-scored into the fused vector |
| $n_{\text{bodies}}$ | number of solid bodies | how many separate solid pieces the file holds, after anything reclassified as a cavity is removed from the count | a multi-part assembly scores higher than a single casting; this is what distinguishes "one part" from "several loose parts in one STL" |
| $n_{\text{cavities}}$ | number of enclosed cavities | how many fully sealed internal voids — hollow pockets you cannot see from outside | higher means more shell-like internal structure, e.g. a casting with cored-out weight-saving pockets |
| $\sum_c b_c$ | total boundary loops | the sum of skin-holes across every piece | high values usually mean scan or export defects rather than an intentional feature — a data-quality signal riding along inside the descriptor |
| $\log(1 + x)$, `log1p` | logarithm of one plus $x$ | compresses the total hole count so that a lattice-like part with 500 holes does not swamp the fused vector; and it maps 0 holes to exactly 0, which a plain $\log$ could not | $\sqrt{\cdot}$ compresses less aggressively; $\max$ instead of a sum changes the question from "total complexity" to "most complex single body" |
| $\mathrm{Vol}_c$ | signed volume about the component's own centroid | the volume integral of a sealed piece, with that piece's own centre as the origin. Its **sign** says whether the triangle normals point outward (positive, a solid lump) or inward (negative, the wall of an internal void) | **this sign is the deciding test for cavity versus body.** Computed about the *wrong* origin, the test becomes meaningless for an off-centre nested shell — which is exactly the version-2 fix |
| $\det$ / $\times$ / $\cdot$ inside the volume sum | determinant, cross and dot products | the standard divergence-theorem volume formula: for each triangle, $\tfrac{1}{6} p_0 \cdot (p_1 \times p_2)$ sums to the enclosed volume | a fixed formula; what is tunable is the *origin* it is taken about |
| $10^{-9} A^{3/2}$ | open-component volume tolerance | a size-matched noise floor. $A^{3/2}$ has the units of a volume, so the tolerance scales with the part's own size rather than being a fixed absolute number | raising it makes T1 more forgiving of ragged meshes (fewer false cavities); lowering it catches smaller true voids but also more numerical noise |
| $A$ | total surface area of the **whole mesh** | the scale reference for the tolerance — note: the whole mesh, not the individual component | the flagged implementation detail; a per-component area would make the tolerance adapt to tiny fragments |

**Also keep in mind**

- **The version-2 fix, in one sentence:** a sealed component now counts as a solid body only
  if its own-centroid signed volume is non-negative; a negative one reclassifies it as a
  cavity. Before this, trivial floating-point jitter in a mesh's normals could silently
  inflate $n_{\text{bodies}}$ for parts that are functionally one solid piece with an
  internal void, corrupting comparisons that should have been insensitive to such noise.
- **T1 is the only block whose dims are small integers** (plus one log). After z-scoring they
  behave fine, but it is worth remembering that a single mis-detected cavity moves two of
  T1's four dims at once, and this block has only four dims to begin with, so one error has
  proportionally large effect inside the block before weighting.
- Edges shared by more than two triangles split surfaces that should be one piece, so on a
  badly non-manifold import the hole count may come out **too low**. This is the file's own
  stated limitation.
- $\chi_c$ only has its clean meaning for a proper 2-manifold. Non-manifold junk corrupts it
  silently — there is no error, just a wrong number.
- Dim 4 is as much a mesh-health readout as a shape feature. If retrieval starts clustering
  parts by export tool rather than by shape, this is the dim to suspect.
- See chapter 12: PHD subsumes and extends what T1 expresses for loops/handles (via `Ext1`)
  and components (via `PD0`), attaching a continuous *prominence* value to each feature
  instead of a bare count — at substantially higher computational cost. T1 remains valuable
  because it is exact, cheap, and does not depend on an axis choice.

---

## 12. PHD — persistent homology descriptor (persistence images)

**File:** `src/descriptors/phd_persistent_homology.py` · **version 1** · **dim 77** ·
**n_hist 75** · **metric hellinger** · **T R S M, with the axis caveat**

Filtration value at each vertex — the **distance from the turning axis**, normalised:

$$f(v) = \frac{\left\lVert (v - c) \times e_s \right\rVert}{D_\varnothing}$$

with an edge or triangle entering when its last vertex does: $f(\text{simplex}) = \max_{v} f(v)$.

Persistence image, evaluated on a $5\times5$ grid of cell centres:

$$I(x, y) = \sum_{\text{features}} w(p)\,
\exp\!\left(-\frac{(x - b)^2 + (y - p)^2}{2\sigma^2}\right),
\qquad w(p) = \min\!\left(1, \frac{p}{p_{\max}}\right)$$

$$\text{output} = \Big[\;
\underbrace{\sqrt{I_{\mathrm{PD0}}}}_{25}\;\Big|\;
\underbrace{\sqrt{I_{\mathrm{PD1}}}}_{25}\;\Big|\;
\underbrace{\sqrt{I_{\mathrm{Ext1}}}}_{25}\;\Big|\;
n_{\text{loops}}\;\Big|\;\textstyle\sum p \;\Big]$$

with $b_{\max} = 0.5$, $p_{\text{grid max}} = 0.25$, $\sigma = 0.05$, $p_{\max} = 0.1$,
loop threshold 0.02. Computed exactly over every vertex, edge and triangle; nothing is
sampled.

> *Three corrections against the research notes, all confirmed in the code.*
> **(1) The filtration is not a height sweep.** The notes use "rising water level over a
> landscape, scored by height" as the illustrative example. The code's actual filtration
> function is **each vertex's distance from the turning axis** (the same axis CRS-R and CRS-A
> use), divided by $D_\varnothing$. The right mental picture is **a cylinder around the spin
> axis that slowly gets wider**, keeping only the surface inside it. This is why PHD inherits
> the axis-ambiguity caveat.
> **(2) The weight $w(p)$ is a capped linear ramp, not a clamp on the plotted coordinate.**
> `w = np.minimum(1.0, p / p_max)` with $p_{\max} = 0.1$: weight grows linearly with
> persistence up to 0.1 and is flat at 1 above it. Persistence itself is **not** clamped — the
> grid's $y$ axis simply spans $[0, 0.25]$ and anything beyond falls off the edge. (This ramp
> is in fact one of the weighting functions Adams et al. themselves discuss.)
> **(3) The two scalar dims are specific.** They are the **count of loops (PD1 plus Ext1)
> whose lifetime exceeds 0.02**, and the **total lifetime summed over all features in all
> three diagrams** — not generic "summary stats".
> Also: the grid is $5\times5$, giving $3 \times 25 = 75$ histogram dims.

### Why this formula

T1 (chapter 11) answers "how many holes, handles and pieces does this part have" — a coarse
*count*. It cannot say how big, prominent or *real* any of them is. Two parts could have
identical genus while one has a single huge, obviously intentional through-hole and the other
has the same count made up of several tiny near-noise dimples. T1's four numbers cannot tell
those apart; a human looking at the parts obviously could.

**Persistent homology** is designed exactly to close that gap. Instead of asking "does a hole
exist, yes or no", it asks: **as I slowly grow the shape from nothing to everything, when does
each feature first appear, and when does it later disappear?** The gap between those two
moments — a feature's **persistence** — is a continuous measure of how prominent and real it
is. A feature that appears and almost immediately vanishes is noise. A feature that survives
across a wide range of scales is genuine large-scale structure.

The classic plain-language picture is a **rising water level over a landscape**: islands
appear and later merge, lakes appear and later get submerged, and you record every birth and
death as the water rises. **In QRCAD the "water level" is radius from the turning axis.**
Picture a cylinder centred on the part's spin axis, starting infinitely thin and slowly
widening. At each radius, keep only the surface inside the cylinder. A flange's rim appears
as a ring at its own radius and survives until the cylinder engulfs it; a shallow groove
appears and dies quickly. **This radial filtration is a natural choice for turned CAD parts
precisely because their features live at specific radii** — which is also exactly what CRS-R
measures, but CRS-R sees only *how much* surface sits at each radius, while PHD sees *what
topological structure* appears and disappears there.

Turning this into something usable in a fixed-length vector pipeline requires solving a second
problem. A persistence diagram is a variable-size, unordered *set* of points — you cannot
L2-normalise it, z-score it, or hand it to FAISS. The **persistence image** construction
solves exactly that: smear each diagram point into a small 2D Gaussian blob (so the
representation becomes continuous and a near-miss on birth/persistence still overlaps),
weight each blob by that point's persistence (so prominent features dominate and near-zero
persistence noise barely registers), sum onto a fixed grid, and flatten. Adams et al. prove
this transformation is **stable** — small perturbations of the input produce small changes in
the image — which is precisely the property retrieval robustness needs
([Adams et al., JMLR 2017](https://jmlr.csail.mit.edu/papers/volume18/16-337/16-337.pdf)).

### Where it came from

1. **Adams, H., Chepushtanova, S., Emerson, T., Hanson, E., Kirby, M., Motta, F., Neville, R.,
   Peterson, C., Shipman, P., Ziegelmeier, L. (2017). "Persistence Images: A Stable Vector
   Representation of Persistent Homology." *JMLR*, 18(8), 1–35.**
   Free PDF: [jmlr.csail.mit.edu/papers/volume18/16-337/16-337.pdf](https://jmlr.csail.mit.edu/papers/volume18/16-337/16-337.pdf)
   · landing page: [jmlr.org/papers/v18/16-337.html](https://jmlr.org/papers/v18/16-337.html)
   · arXiv: [arxiv.org/abs/1507.06217](https://arxiv.org/abs/1507.06217)
   — **the source of the persistence-image construction itself**: Gaussian-smoothing
   persistence-weighted diagram points onto a grid, with a stability proof. It is also the
   source of the capped-linear weighting function the code uses.
2. **Cohen-Steiner, D., Edelsbrunner, H., Harer, J. (2009). "Extending Persistence Using
   Poincaré and Lefschetz Duality." *Foundations of Computational Mathematics*, 9(1), 79–103.**
   Free PDF: [webhomes.maths.ed.ac.uk/~v1ranick/papers/edelcseh.pdf](https://webhomes.maths.ed.ac.uk/~v1ranick/papers/edelcseh.pdf)
   · mirror: [researchgate.net/publication/226382543](https://www.researchgate.net/publication/226382543_Extending_Persistence_Using_Poincare_and_Lefschetz_Duality)
   — the foundational paper for **extended persistence**, the technique behind this
   descriptor's `Ext1` variant. Ordinary persistent homology only captures features that
   eventually die; a topologically *essential* handle would otherwise be invisible. The
   up-then-down sweep assigns a proper birth/death pair to those essential classes too.
3. **Di Fabio, B., Landi, C. "Persistent Homology and Partial Similarity of Shapes."**
   (Related published version: "A Mayer–Vietoris Formula for Persistent Homology with an
   Application to Shape Recognition in the Presence of Occlusions," *FoCM* 11(5), 2011.)
   Free PDF (AMS Acta, University of Bologna open archive): [amsacta.unibo.it/2973/1/DiFabio_Landi_AMS_CTIC2010.pdf](http://amsacta.unibo.it/2973/1/DiFabio_Landi_AMS_CTIC2010.pdf)
   — applies persistence diagrams directly to **3D shape comparison and recognition**,
   showing they reveal partial similarity between shapes (e.g. under occlusion) via shared
   sub-structure in the diagram: the direct precedent for using persistent homology, rather
   than coarse topological counts, as a retrieval signal.

### How it works, part by part

**Stage 1 — build the filtration function.**
```
center, w, V = mesh.axes
s, _ = symmetry_axis(w)
f = axis_distance(verts - center, V[:, s]) / mesh.diameter
```
Each vertex gets a "time" equal to its distance from the turning axis, divided by
$D_\varnothing$ so the times are dimensionless and comparable across parts. This reuses
CRS-R's exact axis helpers.

**Stage 2 — build the simplicial complex with those times.**
```
st = gudhi.SimplexTree()
st.insert_batch(np.arange(len(f))[None, :], f)        # vertices
st.insert_batch(edges.T, f[edges].max(axis=1))        # edges
st.insert_batch(faces.T, f[faces].max(axis=1))        # triangles
```
An edge or triangle **appears when its last vertex does** — the `max` rule. This is the
standard lower-star filtration, and it is what makes the growing-cylinder picture exact:
a triangle only counts as "inside the cylinder" once all three of its corners are.

**Stage 3 — extend the filtration and compute extended persistence.**
```
st.extend_filtration()
ordinary, relative, ext_plus, ext_minus = st.extended_persistence(min_persistence=1e-9)
```
GUDHI returns **four** lists. The code combines them into three diagrams:

- **PD0** = the dimension-0 part of `ordinary`: **connected-component** births and merges.
  As the cylinder widens, separate pieces of surface appear ("islands emerging") and later
  join. This records when.
- **PD1** = the dimension-1 part of `ordinary` **plus** `relative`: **loops**. Plain ordinary
  persistence only sees a loop if it both forms *and* later gets filled in before the sweep
  ends. "Relative" homology — computed relative to the filtration's end state rather than in
  isolation — recovers additional loop-type classes that an ordinary sweep alone would miss
  or mis-time, giving a fuller account of every loop-like feature.
- **Ext1** = the dimension-1 part of `ext_plus` **plus** `ext_minus`: **extended** loops.
  Some handles are topologically **essential** — they never die under a one-directional sweep
  because they represent a genuine hole that survives into the finished shape (the
  through-hole of a true torus, closely related to what T1's genus counts). Ordinary
  persistence has no death event to pair them with and would silently discard them.
  Cohen-Steiner, Edelsbrunner and Harer's up-then-down construction continues the sweep past
  the top and back down through the relative complex, giving every essential loop a proper,
  well-defined (birth, death) pair.

Having all three side by side means PHD sees three genuinely different topological phenomena
that no single diagram type can represent at once: how material clumps together, how loops
form and close, and which handles are permanent.

**Stage 4 — convert each (birth, death) pair to (birth, persistence).**
```
a = np.column_stack([a.min(axis=1), np.abs(a[:, 1] - a[:, 0])])
```
The code takes $b = \min(\text{birth}, \text{death})$ and $p = |\text{death} - \text{birth}|$.
Using `min` and `abs` rather than the raw pair is deliberate: **extended-persistence pairs can
come back reversed** (death before birth), and this normalisation handles both orientations
uniformly. Non-finite pairs are filtered out. Putting persistence directly on one axis means
"how prominent is this feature" becomes a coordinate rather than something you must compute.

**Stage 5 — build the persistence image (project equation 26).**
```
xs = (np.arange(5) + 0.5) * 0.5  / 5       # birth-axis cell centres
ys = (np.arange(5) + 0.5) * 0.25 / 5       # persistence-axis cell centres
w  = np.minimum(1.0, p / 0.1)              # capped linear weight
gx = np.exp(-(xs - b)**2 / (2*sigma**2))
gy = np.exp(-(ys - p)**2 / (2*sigma**2))
img = np.einsum("n,nx,ny->xy", w, gx, gy)
return hellinger(img.ravel())
```
A $5\times5$ grid is laid over (birth, persistence) space, spanning birth $\in [0, 0.5]$ and
persistence $\in [0, 0.25]$. At each diagram point, a 2D Gaussian blob of width
$\sigma = 0.05$ is placed, scaled by the weight $w(p)$, and all blobs are summed at every grid
cell centre. The result is Hellinger-embedded like any histogram block. An empty diagram
returns 25 zeros.

The Gaussian is what makes the representation **stable**: without it, two nearly identical
parts whose features sit a hair apart in (birth, persistence) would land in different cells
and score as unrelated. With it, their blobs overlap heavily.

The weight is what makes it **noise-suppressing**: a feature with persistence 0.001 gets
weight 0.01 and barely registers; anything with persistence at or above 0.1 gets full weight 1.

**Stage 6 — reduce to two scalars.**
```
loops = np.concatenate([pd1[:, 1], ext1[:, 1]])
n_loops = float(np.sum(loops > 0.02))
total   = float(pd0[:,1].sum() + pd1[:,1].sum() + ext1[:,1].sum())
```
- **$n_{\text{loops}}$:** how many loop-type features (from PD1 and Ext1 together) lasted
  longer than 0.02 — a prominence-filtered loop count, which is PHD's noise-robust answer to
  the same question T1's genus dim asks.
- **$\sum p$:** the total lifetime of every feature across all three diagrams — a single
  "total topological complexity" number.

**Stage 7 — assembly.** 75 histogram dims (3 images × 25 cells, Hellinger) plus 2 scalar dims
(z-scored in fusion) = 77.

**Stability note.** The code's own header states the key property: moving the mesh points by a
small amount moves every feature by at most that amount. That is the Cohen-Steiner stability
theorem for persistence diagrams, combined with Adams et al.'s stability result for the image.

### What you could change

- **The Gaussian width $\sigma$.** Fixed at 0.05. Larger blurs the image more (small diagrams
  look more alike, reducing discriminative power but increasing noise robustness); smaller
  sharpens it (more discriminative, more sensitive to exact coordinates and therefore to mesh
  noise). Alternatives discussed by Adams et al.: a *persistence-dependent* bandwidth (wider
  for more confident features) or a bandwidth adapted to the local density of diagram points.
- **Grid resolution and coordinate ranges.** $5\times5$ over birth $\in [0, 0.5]$, persistence
  $\in [0, 0.25]$. A finer grid is more discriminative but higher-dimensional and noisier per
  cell; a coarser one is smoother and less detailed. Non-uniform or log-spaced bins would give
  more resolution in the small-persistence region, where most "real versus noise" decisions
  live. Data-driven ranges fitted to the database's actual diagram distribution would use the
  grid better than fixed absolute numbers.
- **The weighting function $w(p)$.** Capped linear ramp now (and one of Adams et al.'s own
  suggestions). Alternatives from the same paper: $p^2$ weighting (more aggressive suppression
  of near-diagonal noise points), or an arctan-type saturating weight (smooth rather than
  kinked at the cap).
- **$p_{\max}$, the ramp saturation point.** 0.1 now. Raising it lets exceptionally persistent
  features stand out more; lowering it compresses all strongly-persistent features into
  looking equally important. A smooth $\tanh(p/p_0)$ would avoid the slope discontinuity the
  hard cap introduces exactly at $p = p_{\max}$.
- **Which homology dimensions and variants to include.** PD0, PD1, Ext1 now. Options: add
  **H2** (persistent cavities — a prominence-aware generalisation of T1's binary cavity count,
  saying how *big and deep* a sealed void is, not just that it exists); add **Ext0** (the
  essential-component dual of Ext1); or **drop PD0** on the grounds that component information
  is already well covered by T1's body count, freeing 25 dims for a richer H1/H2 treatment.
- **The filtration function — the biggest lever.** Distance-from-the-turning-axis now, which
  is natural for turned parts but inherits the axis ambiguity. Alternatives:
  **distance-to-centroid** (a radial filtration needing no axis at all, so **fully rotation
  invariant** — arguably the single most valuable change available in this chapter, since it
  would remove PHD from the axis-caveat list entirely, at the cost of losing sensitivity to
  axis-aligned structure); a **curvature-based** filtration (sweeps by how sharply curved the
  surface is, making persistence track feature *sharpness* — attractive for CAD parts where
  fillets, edges and chamfers are the meaningful shape); a **geodesic-distance-from-a-source**
  filtration; or a **heat-kernel/diffusion** filtration (smoother, less dependent on any single
  reference point or direction).
- **`min_persistence`** (currently $10^{-9}$) and the **loop threshold** (0.02) are both
  prominence cut-offs that trade sensitivity against noise.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| filtration | the sweep | the process of slowly raising a threshold and keeping only the part of the mesh below it. **Here the threshold is distance from the turning axis**, so the picture is a cylinder around the spin axis that slowly gets wider | a different filtration function changes *which* topological events get tracked and emphasised — the single most consequential choice in this descriptor |
| $f(v)$ | filtration value at vertex $v$ | that vertex's "time of arrival": its distance from the turning axis, divided by the part diameter | normalising by $D_\varnothing$ is what makes the birth/persistence coordinates comparable across parts of different sizes |
| $e_s$, $c$ | the turning axis and the sample centre | the same axis CRS-R chooses (chapter 10), and the same centre | **this is where PHD's axis-ambiguity caveat comes from**; a centroid-distance filtration would remove it |
| $\max_v$ | maximum over the simplex's vertices | an edge or triangle "arrives" only when its *last* corner arrives | the standard lower-star rule; it is what makes the growing-cylinder picture mathematically exact |
| sublevel set | the kept region | the part of the mesh at or below the current threshold — "what is inside the cylinder right now" | the mechanism of the sweep, not a tunable |
| birth $b$ | birth threshold | the radius at which a feature (a separate piece, or a loop) first appears | a feature's birth coordinate says *where in the part*, radially, that feature sits |
| death $d$ | death threshold | the radius at which that feature disappears — merges into another piece, or gets filled in | combined with birth it defines persistence |
| persistence $p = \lvert d - b \rvert$ | persistence / lifetime | **how long a feature survived the sweep — a direct measure of how prominent and structurally real it is, versus how likely it is to be noise.** Points near zero persistence are short-lived surface detail; large persistence means genuine large-scale structure | this is the axis the weighting function acts on; everything about noise suppression happens here |
| $\lvert \cdot \rvert$ and $\min$ in the conversion | absolute value and minimum | used because extended-persistence pairs can come back reversed (death before birth); taking min and abs handles both orientations uniformly | without them, extended pairs would produce negative persistences |
| persistence diagram | the raw output | the full scatter of (birth, death) points, one per topological feature found during the sweep | a variable-size unordered set — which is exactly why it must be turned into a fixed grid before it can join the other fourteen blocks |
| $H_0$, $H_1$, $H_2$ | homology dimensions | $H_0$ = connected pieces; $H_1$ = independent loops and handles; $H_2$ = enclosed cavities | including or excluding a dimension decides whether piece-merging, loop structure, or void structure shows up at all. QRCAD uses $H_0$ and $H_1$; $H_2$ is an available addition |
| PD0 | ordinary 0-dim diagram | piece births and merges: how the part's material clumps together as the cylinder widens | captures "how many separate patches form and join, and at what radius" |
| PD1 | ordinary + relative 1-dim diagram | loop births and deaths, **including** loop classes that ordinary persistence alone would mis-time or miss | captures "how many loops form and later close up", with the awkward edge cases relative homology recovers |
| Ext1 | extended 1-dim diagram | permanently **essential** loops: true through-holes that never die in an ordinary one-directional sweep | **this exists specifically to rescue the case that ordinary persistence silently drops** — the genuine handle structure T1's genus counts, but with a prominence value attached |
| essential class | a feature that never dies | a loop or handle that survives all the way to the finished shape | without extended persistence these vanish from the descriptor entirely |
| Gaussian kernel, $\exp(-r^2/2\sigma^2)$ | the blob | a soft bump centred on each diagram point, fading with distance. $\sigma$ is its "fuzziness radius" | larger $\sigma$ = smoother, more noise-tolerant, less discriminative; smaller = sharper, more discriminative, more sensitive to small coordinate shifts. **The Gaussian is what makes the whole representation stable** |
| $\sigma$ (sigma) | kernel bandwidth, 0.05 | how far one feature's influence spreads across the grid | see above |
| $w(p)$ | persistence weight, $\min(1, p/p_{\max})$ | **a linear ramp: weight grows in proportion to persistence up to 0.1, then stays flat at 1.** So noise points near the diagonal barely register and prominent features cast full-strength blobs | a steeper or flatter curve changes how much more a very prominent feature counts than a moderately prominent one; $p^2$ would suppress noise harder |
| $p_{\max}$ | ramp saturation, 0.1 | the persistence at which the weight reaches its ceiling of 1 | **note: this caps the *weight*, not the plotted persistence.** The grid's $y$ axis still runs to 0.25 and features beyond that simply fall off the edge |
| $x, y$ | grid cell centre coordinates | $x$ runs along birth ($[0,0.5]$ in 5 cells), $y$ along persistence ($[0,0.25]$ in 5 cells); the Gaussians are evaluated at cell centres, not integrated over cells | a wider or narrower window changes which part of feature space the image actually looks at |
| $I(x,y)$ | persistence image | the final smooth 2D function on the grid, summing every feature's weighted blob | this is what gets flattened into 25 histogram-like dims per diagram |
| $\sum$ | summation | add one weighted blob per diagram feature | — |
| $n_{\text{loops}}$ | prominent loop count | how many loop features (PD1 + Ext1) lasted longer than 0.02 — a noise-filtered hole count | raising the 0.02 threshold counts only the most obvious holes; lowering it admits marginal ones |
| $\sum p$ | total persistence | the summed lifetime of every feature in all three diagrams — one "total topological complexity" number | a part with many long-lived features scores high; this is the block's only unbounded scalar |
| 5 × 5 × 3 = 75 | histogram dims | three images, 25 cells each, flattened in fixed order | a finer grid is richer but noisier per cell and makes the block longer |

**Also keep in mind**

- **The axis ambiguity applies here too.** Because the filtration function is distance from
  the turning axis, PHD inherits CRS-R's degeneracy: on a cube or sphere the axis choice is
  arbitrary and the whole descriptor can shift under a harmless rotation. The file's own
  limitation note says exactly this. Switching the filtration to centroid distance would fix
  it outright.
- **PHD's grid and kernel numbers are explicitly the project's own empirical choices**, not
  taken from Adams et al. or any other cited paper. Birth range $[0, 0.5]$, persistence range
  $[0, 0.25]$, $\sigma = 0.05$, $p_{\max} = 0.1$, loop threshold 0.02 — the published papers
  specify *the method* (Gaussian-smoothed persistence-weighted points on a grid; extended
  persistence for essential classes) and deliberately leave the grid range, bandwidth and
  weight parameters as free application-specific parameters. This is a genuine gap in the
  literature filled in by this project. `CLAUDE.md` says so, and so does this report.
- **Cost.** The file's own note: worst case is cubic in mesh size. Not observed on real
  meshes, but a pathological input could hit the 60-second timeout.
- PHD and T1 overlap by design but not redundantly: Ext1 and PD0 cover the same phenomena as
  T1's genus and body dims, with prominence attached; T1 remains valuable because it is exact,
  cheap, and axis-free.
- The two scalar dims are the only unbounded numbers in this block; after z-scoring they
  behave, but a part with hundreds of long-lived features will sit far out on $\sum p$.

---

## 13. CRS-A — angular (azimuthal) Fourier spectrum around the axis

**File:** `src/descriptors/crs_a_angular_spectrum.py` · **version 1** · **dim 128** ·
**n_hist 0** · **metric l2** · **T R S M, with the axis caveat**

Per point, the azimuthal angle around the turning axis and the radial distance from it:

$$\varphi = \operatorname{atan2}\!\left((p - c)\cdot e_{b},\;(p - c)\cdot e_{c}\right),
\qquad
\rho = \left\lVert (p - c) \times e_s \right\rVert$$

Radial band assignment, then a 256-bin angular histogram per band, then its DFT:

$$q = \min\!\left(\left\lfloor \frac{\rho}{\rho_{\max}}\cdot 4 \right\rfloor,\;3\right),
\qquad
\hat{a}_q = \mathrm{DFT}\!\left[\text{hist}_{256}(\varphi_{\,|\,\text{band }q};\,[-\pi,\pi])\right]$$

$$\text{output}_{q,m} = \frac{\left|\hat{a}_q(m)\right|}{\left|\hat{a}_q(0)\right|},
\qquad q = 0\ldots3,\quad m = 1\ldots32$$

over a dedicated pool of $n = 2\times10^5$ surface samples.

> *Major correction against the research notes.* The notes describe CRS-A as a **single**
> angular histogram whose DFT magnitudes are kept for $m = 1 \ldots 128$. **The code does
> something structurally different and better:** it splits the points into **4 radial bands**
> (concentric rings outward from the axis), builds a **separate 256-bin angular histogram in
> each band**, takes each one's real FFT, and keeps **32 harmonics per band**. So the 128 dims
> are $4 \text{ bands} \times 32 \text{ harmonics}$, not 128 harmonics of one histogram. This
> matters a great deal for interpretation: a flange with 6 bolt holes near its rim and a plain
> bore at its centre produces a strong $m = 6$ peak **in the outer band only**, which the
> single-histogram version would smear across the whole part.
>
> One further implementation detail the notes do not mention: **the four band edges are set by
> the part's own observed maximum radius** (`rho / max(rho.max(), EPS) * nb`), not by
> $D_\varnothing$. So the bands always span the part's full radial extent, whatever its
> proportions — which is what makes band $q$ mean "the $q$-th quarter of this part's radius"
> consistently across parts.
>
> *This chapter is the sibling of chapter 10 (CRS-R).* Both call `symmetry_axis()` and
> `axis_distance()` from `crs_r_ring_profile.py`, and both inherit the same axis-ambiguity
> caveat. CRS-R measures **distance from** the axis; CRS-A measures **angle around** it.

### Why this formula

Many machined parts carry **repeating angular features around their spin axis**. A hex bolt
head repeats every 60°. A 6-bolt flange repeats every 60°. A 4-slot coupling repeats every
90°. A splined shaft repeats many times per revolution. A 20-tooth gear repeats every 18°.

The retrieval-relevant fact about such a part is **not** the absolute angular position of any
one feature — that depends entirely on where the modeller happened to put "angle zero", which
is arbitrary and differs between every export of the same design. The relevant fact is the
**order of rotational symmetry**: how many times the pattern repeats per full turn. CRS-A is
built to extract exactly that number, and its strength, directly from geometry, without ever
needing to know where angle zero is.

The mechanism is a **Discrete Fourier Transform**, and the standard analogy is the right one:
**a DFT breaks a repeating pattern into its component rhythms, the way breaking a musical
chord apart reveals the individual notes that make it up.** Build an angular histogram of
"how much surface sits at each angle around the axis" — a periodic signal over one full
revolution — and take its DFT. A 6-fold-symmetric bolt pattern turns into a strong spike at
frequency $m = 6$, plus weaker harmonics at 12 and 18.

And here is the crucial property: **a DFT's magnitude spectrum does not care where the
periodic signal was cut open.** Rotating the part about its axis only shifts *where* the
angular pattern starts, which in Fourier terms changes each component's *phase* but never its
*magnitude*. So **keep the magnitudes, throw away the phases, and you get rotation
invariance about the axis for free.** Zhang & Lu state this plainly for 2D shape retrieval:
"rotation invariance of the Fourier Descriptors is achieved by ignoring the phase information
and by taking only the magnitude values"
([Zhang & Lu, 2002](https://cis.temple.edu/~lakaemper/courses/cis595_2004/papers/fourierShape.pdf)).

The idea of reading symmetry *order* off a frequency spectrum is itself established: Lee,
Collins and Liu convert rotational-symmetry-order detection into a frequency-analysis problem,
showing that once a periodic angular signal is built around a centre, its spectrum directly
reveals which rotational fold orders are present and how strongly
([Lee, Collins & Liu, CVPR 2008](https://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/IEEE_CVPR_2008/data/papers/491.pdf)).

**Why four radial bands.** Because real parts carry *different* symmetry orders at different
radii. A gear has 20 teeth at its outer radius, a 6-bolt circle at mid radius, and a plain
round bore at the centre. One global angular histogram would mix all three into one spectrum
and muddy every peak. Four bands keep them separate and give the retrieval system a genuinely
richer signature: the block effectively answers "what symmetry order does this part have, *at
each quarter of its radius*".

### Where it came from

1. **Zhang, D., Lu, G. (2002). "A Comparative Study on Shape Retrieval Using Fourier
   Descriptors with Different Shape Signatures."** Gippsland School of Computing and
   Information Technology, Monash University (conference paper, widely cited).
   Free PDF: [cis.temple.edu/~lakaemper/courses/cis595_2004/papers/fourierShape.pdf](https://cis.temple.edu/~lakaemper/courses/cis595_2004/papers/fourierShape.pdf)
   · mirror: [academia.edu/29296988](https://www.academia.edu/29296988/A_Comparative_Study_on_Shape_Retrieval_Using_Fourier_Descriptors_with_Different_Shape_Signatures)
   — states explicitly that rotation invariance of Fourier descriptors comes from ignoring
   phase and keeping only magnitudes, which is exactly CRS-A's design; it also compares
   different underlying *shape signatures* (the function you transform), directly analogous to
   CRS-A's choice of an azimuthal surface histogram as its signal. *Caveat: the exact
   publication venue could not be fully confirmed beyond "Monash University conference paper,
   c. 2002"; several closely related Zhang/Lu Fourier-descriptor papers exist from the same
   group and year, so treat the venue as approximate if citing formally.*
2. **Lee, S., Collins, R. T., Liu, Y. (2008). "Rotation Symmetry Group Detection via Frequency
   Analysis of Frieze-Expansions." *IEEE CVPR 2008*, 1–8.**
   Free PDF: [vigir.missouri.edu/.../IEEE_CVPR_2008/data/papers/491.pdf](https://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/IEEE_CVPR_2008/data/papers/491.pdf)
   · landing page: [publications.ri.cmu.edu/rotation-symmetry-group-detection-via-frequency-analysis-of-frieze-expansions](https://publications.ri.cmu.edu/rotation-symmetry-group-detection-via-frequency-analysis-of-frieze-expansions)
   — converts rotational symmetry *order* (fold number) detection into frequency analysis of a
   periodic angular signal: precisely the "a hex head rings loudly at $m = 6$" interpretation
   CRS-A relies on.
3. **Ankerst, M., Kastenmüller, G., Kriegel, H.-P., Seidl, T. (1999). "3D Shape Histograms for
   Similarity Search and Classification in Spatial Databases." *SSD '99*, LNCS 1651, 207–226.**
   Free PDF: [cs.jhu.edu/~misha/Papers/Ankerst99.pdf](https://www.cs.jhu.edu/~misha/Papers/Ankerst99.pdf)
   — cited here (as in chapter 10) because its **sector histogram** — binning surface by
   azimuthal angle around an axis into angular wedges — is the direct geometric precursor of
   the raw angular histogram CRS-A feeds into the DFT. CRS-A can be read as "take Ankerst's
   sector histogram, Fourier-transform it, and keep only the magnitude", which adds exactly
   the rotation invariance the raw sector histogram lacks.

### How it works, part by part

**Stage 1 — build the principal frame and pick the turning axis.** Identical to CRS-R, via
the same `symmetry_axis()` helper on the same cached `mesh.axes`. The chosen axis is $e_s$;
the other two, $e_b$ and $e_c$, span the plane perpendicular to it.

**Stage 2 — draw a bigger sample pool.**
```
X = mesh.sample_pool(200000).points - center
```
CRS-A is the only descriptor that asks for a pool larger than the default 20,000. The reason
is arithmetic: 4 bands × 256 angular bins = **1024 cells to fill**. With 20,000 points that
is 20 points per cell on average, far too noisy for a clean spectrum. With 200,000 it is 200
per cell. The pool is cached separately and seeded by `(seed, 0x5A4D, n)`, so it is
deterministic and reused if another descriptor asks for the same size.

**Stage 3 — capture the raw geometry: azimuth and radius per point.**
```
phi = np.arctan2(X @ V[:, b_idx], X @ V[:, c_idx])
rho = axis_distance(X, V[:, s])
```
Project each point's offset from the centre onto the two cross-axes and take `atan2` of the
pair: that gives the point's **"clock position"** — where on a dial it sits when you look
straight down the spin axis — in $[-\pi, \pi]$. The radius $\rho$ reuses CRS-R's exact
cross-product point-to-line distance.

**Stage 4 — assign each point to one of four radial bands.**
```
band = np.minimum((rho / max(float(rho.max()), EPS) * nb).astype(np.int64), nb - 1)
```
The part's full radial extent $[0, \rho_{\max}]$ is split into four equal rings. Band 0 is the
innermost quarter (nearest the axis), band 3 the outermost. The `min(..., nb-1)` clamp catches
the single point that realises $\rho_{\max}$ exactly, which would otherwise index band 4.
Because $\rho_{\max}$ is the part's own observed maximum, band $q$ always means "the $q$-th
quarter of this part's radius", which is what makes bands comparable across parts of
different proportions. It also means **scale invariance comes from this division**, not from
$D_\varnothing$ — CRS-A never touches the diameter.

**Stage 5 — build a 256-bin angular histogram per band.**
```
a, _ = np.histogram(phi[band == q], bins=256, range=(-math.pi, math.pi))
```
This is the periodic signal: "how much surface area sits at each angle, within this ring". It
needs no explicit area weighting, because the points are already drawn area-uniformly — each
point already *represents* equal area, so a plain count is an area measurement. A part with 6
evenly spaced bolt holes in this ring produces 6 evenly spaced dips.

The bin count sets the **Nyquist ceiling** on which symmetry orders are even representable:
with 256 angular bins you can resolve up to $m = 128$-fold symmetry. Keeping only 32
harmonics stays comfortably clear of that ceiling, so the retained spectrum is not
contaminated by aliasing.

**Stage 6 — the real FFT, and keep magnitudes only.**
```
A = np.abs(np.fft.rfft(a))
out[q] = A[1:33] / A[0]
```
`rfft` is the real-input FFT: since the histogram is real, the negative frequencies carry no
new information, so only $m = 0 \ldots 128$ are returned. `np.abs` discards the phase,
keeping only each rhythm's *strength* — and that discard is precisely what buys rotation
invariance about the axis.

**Stage 7 — normalise by the DC term.**
$|\hat a_q(0)|$ is the $m = 0$ "DC" component, which is just the total count of points in
this band, regardless of angle. Dividing every magnitude by it removes "how much surface this
ring has" and leaves a pure **shape-of-rotational-pattern** signature. A ring with 6 bolt
holes scores the same at $m = 6$ whether it is a big flange or a small one, and whether it
happens to hold 10% or 40% of the part's surface. If a band is empty (`A[0] == 0`), its 32
dims are left as zeros.

**Stage 8 — invariances.**
- **T:** points are taken relative to $c$, which moves with the part.
- **R about the axis:** rotating about $e_s$ shifts every $\varphi$ by a constant, which
  circularly shifts the histogram, which changes only the Fourier *phases*. Magnitudes are
  untouched.
- **R in general:** the whole frame $(c, e_s, e_b, e_c)$ rotates with the part, so angles and
  radii are unchanged — **except** for the axis-degeneracy caveat below.
- **S:** angles are dimensionless; the band assignment divides by the part's own
  $\rho_{\max}$. Nothing carries units.
- **M:** mirroring reverses the direction angles are measured in, which conjugates every
  Fourier coefficient — flipping the sign of each phase but leaving every magnitude exactly
  unchanged. Also, an eigenvector sign flip has the same effect. So CRS-A is exactly
  mirror-invariant.

**Stage 9 — reduce to scalars: all 128.** `self.n_hist = 0`. Fourier magnitude ratios are not
probabilities, so all 128 are scalar dims, z-scored in fusion and compared by L2.

### What you could change

- **Number of harmonics retained.** $m = 1\ldots32$ per band now. Keeping fewer (say 1–8)
  captures only coarse symmetry orders (hex heads, small bolt circles) and is more robust to
  high-frequency sampling noise; keeping more resolves finer repeating detail (fine splines,
  knurling) but adds noise-sensitive dims and starts approaching the Nyquist ceiling.
- **Number of radial bands.** 4 now. More bands localise symmetry order more precisely in
  radius but divide the point budget further, raising noise per band. Fewer bands (or one)
  smear different radii's symmetries together.
- **Angular histogram resolution.** 256 bins now. This sets the Nyquist ceiling (you cannot
  resolve $m = 200$-fold symmetry with 64 bins). Coarser is cheaper and smoother but caps the
  highest detectable fold order; finer raises the ceiling at the cost of noisier
  high-frequency bins.
- **Band edges.** Equal-width over the observed $[0, \rho_{\max}]$ now. Alternatives:
  equal-area bands (each holding the same amount of surface, which equalises the noise across
  bands); bands fixed in $D_\varnothing$ units (comparable in absolute radius across parts,
  but then some bands may be empty for a slender part); or log-spaced bands.
- **Magnitude-only versus keeping phase.** CRS-A discards phase entirely, deliberately, to
  gain invariance to the arbitrary zero angle. A **phase-preserving** Fourier descriptor —
  keeping *relative* phase differences between coefficients, as explored in 2D contour
  retrieval — can add discriminative power (for instance distinguishing a pattern from a
  rotated rearrangement of the same features) but needs an explicit, consistent
  rotation-alignment step before comparison, which reintroduces exactly the ambiguity
  magnitude-only was designed to remove.
- **The normalisation term.** Dividing by $|\hat a_q(0)|$, the DC term (current), gives
  invariance to how much surface a band holds. Alternatives: normalise by the total L2 energy
  of the spectrum (Parseval-style), or normalise the histogram to unit area *before* the DFT
  and leave the magnitudes raw.
- **What signal gets transformed.** "Surface area per azimuthal bin" now. Alternatives: a
  boundary/silhouette radius-versus-angle signature (classic 2D Fourier-descriptor style, as
  in Zhang & Lu's shape signatures); a normal-direction histogram around the axis; or a
  curvature-weighted azimuthal histogram. Each changes which kind of repeating feature the
  descriptor is most sensitive to.
- **The axis.** Same menu as CRS-R — and the same reason to consider a fitted
  revolution/symmetry axis instead of the PCA-gap rule.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $p$, $c$ | sample point, sample centre | one of 200,000 surface dots, and the mean position of all of them | this descriptor uses a **ten times larger pool** than the default, because it has 1024 cells to fill |
| $e_s$ | the turning axis | the chosen spin direction, found by the same minimal-eigen-gap rule as CRS-R (chapter 10) | a different axis reorganises which features count as "around the axis" versus "along it", changing which repeating pattern (if any) the histogram picks up |
| $e_b$, $e_c$ | the two cross-axes | the other two principal directions, which together span the plane perpendicular to the spin axis — the "dial face" the clock position is read against | their individual signs do not matter: flipping one just reverses the direction angles are measured in, and the Fourier magnitude ignores that |
| $\varphi$ (phi) | azimuthal angle | a point's **"clock position"** (expressed in radians over $[-\pi, \pi]$, i.e. $-180°$ to $+180°$) when you look straight down the spin axis — like reading where on a dial a feature sits | the **starting point** — what counts as 0° — is arbitrary and differs between exports. That is exactly the ambiguity the Fourier-magnitude step removes |
| $\operatorname{atan2}$ | two-argument arctangent | the safe way to get a full $360°$ angle from a pair of coordinates, correctly handling every quadrant | using `arctan` of a ratio instead would collapse opposite sides of the dial onto each other |
| $\cdot$ | dot product | projects a point's offset onto one cross-axis, giving its coordinate on the dial face | — |
| $\rho$ (rho) | radial distance from the axis | the same perpendicular distance CRS-R histograms, computed by the same cross product | here it is used only to decide **which ring** the point belongs to |
| $\times$ | cross product | used to get the point-to-axis-line distance: its length equals the perpendicular distance because $e_s$ is a unit vector | see chapter 10 |
| $\rho_{\max}$ | the part's own largest axis distance | the outer edge of the fourth band | because the bands are defined relative to the part's own maximum, band $q$ always means "the $q$-th quarter of **this** part's radius" — which is where CRS-A's scale invariance comes from |
| $q$ | band index, $0\ldots3$ | which of four concentric rings (from the axis outward) a point falls in | more bands localise symmetry order more precisely in radius; fewer smear different radii together |
| $\lfloor \cdot \rfloor$ | floor, "round down" | converts a continuous radius fraction into an integer band index | — |
| angular histogram | the periodic signal | a 360°-wide tally of "how much surface sits at each angle" within one ring — the raw repeating signal before the Fourier step. No explicit area weighting is needed, because the points are already drawn area-uniformly | finer angular bins resolve finer repeating detail (more spokes, more spline teeth) but need more samples to stay smooth; **the bin count also sets the highest symmetry order that is representable at all** |
| 256 | angular bins per band | the resolution of that tally; it allows symmetry orders up to $m = 128$ to be represented | the Nyquist ceiling: you cannot detect 200-fold symmetry with 256 bins |
| DFT / `rfft` | Discrete Fourier Transform | **a method for breaking a repeating pattern into its component rhythms — like splitting a musical chord into the individual notes that make it up.** `rfft` is the version for a real-valued input, which halves the work | a fixed mathematical transform, not a tunable; what *is* tunable is which "notes" you keep afterwards |
| $m$ | frequency / fold number | **which repeating rhythm is being measured.** $m = 6$ asks "how strongly does this ring's pattern repeat 6 times per full turn" — a hex bolt head or 6-bolt flange rings loudly at $m = 6$ | low $m$ detects coarse symmetry (hex heads, bolt circles); high $m$ detects fine repeating texture (splines, knurling) but is noisier |
| $\hat{a}_q(m)$ | complex Fourier coefficient | the "how much of rhythm $m$ is present in ring $q$, and where around the circle it starts" number the DFT produces | its **size** (magnitude) is kept; its **angle** (phase) is thrown away |
| $\lvert \cdot \rvert$ | magnitude of a complex number | just the *strength* of fold-pattern $m$, with "where it starts" removed | **this is the step that makes CRS-A rotation-invariant about the axis**: rotating the part changes every phase and no magnitude |
| phase (discarded) | the Fourier phase angle | the "where around the circle this rhythm starts" information | throwing it away is a deliberate trade: it buys invariance to the arbitrary zero angle, at the cost of some discriminative power |
| $\lvert \hat{a}_q(0) \rvert$ | the DC / zero-frequency term | the plain total amount of surface in this ring, with no pattern at all | dividing by it removes "how much surface this ring holds", leaving a pure shape-of-pattern signature. Using a different normaliser (total spectral energy) would normalise differently |
| $4 \times 32 = 128$ | the output layout | four rings, each contributing the strengths of fold counts 1 through 32 | this is the structural fact the research notes got wrong: **bands × harmonics**, not 128 harmonics of one histogram |

**Also keep in mind**

- **The axis ambiguity applies in full.** CRS-A inherits it from the same
  `symmetry_axis()` call CRS-R uses: on a cube, a sphere, or any part whose point spread is
  isotropic, there is no eigenvector the covariance matrix prefers, the solver's
  floating-point tie-break picks an arbitrary one, and **every azimuthal angle — and therefore
  the whole spectrum — depends on which one it picked.** `CLAUDE.md` records this as an
  accepted known limitation: there is no principled way to choose when the geometry genuinely
  has no preferred axis, short of switching to a fundamentally different (non-PCA) axis rule.
- CRS-A is also sensitive to a second-order version of the problem: because the band edges are
  set by the observed $\rho_{\max}$, a single outlier point far from the axis (a thin stray
  pin, a stray vertex) stretches all four bands outward and can push the real features into
  fewer bands. A percentile-based $\rho_{\max}$ would be more robust.
- **An empty band contributes 32 zeros.** For a very slender part, the outer bands may catch
  almost no points. That is a legitimate signal (the part has nothing out there) but it does
  mean the block's effective dimensionality varies by part.
- CRS-A and CRS-R are complementary, not redundant: CRS-R says *how much* surface sits at each
  radius, CRS-A says *what angular pattern* that surface forms. A plain turned shaft and a
  splined shaft of the same profile have nearly identical CRS-R and very different CRS-A.
- **No single paper describes CRS-A verbatim.** The three sources substantiate its component
  ideas — azimuthal sector histograms, Fourier-magnitude rotation invariance, and
  Fourier-frequency fold-order detection. The combination (four radial bands, 256-bin
  azimuthal histograms, 32 DC-normalised harmonics per band, L2 metric) is **this project's
  own synthesis** of Ankerst-style axis-relative histograms with the Fourier-descriptor
  invariance trick from 2D contour retrieval, adapted to 3D CAD parts.

---

## 14. PAF — planar families and the normal structure tensor

**File:** `src/descriptors/paf_planar_families.py` · **version 2** · **dim 31** ·
**n_hist 0** · **metric l2** · **T R S M, except $H$ which is only approximately R**

The area-weighted structure tensor of face normals (project equation 28), with
$w_t = A_t / A$ so that $\operatorname{tr} T_2 = 1$:

$$T_2 = \sum_{t \in \text{faces}} w_t\,\hat{n}_t \hat{n}_t^{\mathsf T},
\qquad
L_1 \geq L_2 \geq L_3 \ \text{its eigenvalues},\ \ L_1 + L_2 + L_3 = 1$$

$$c_l = L_1 - L_2,\qquad c_p = 2\left(L_2 - L_3\right),\qquad c_s = 3 L_3,
\qquad c_l + c_p + c_s = 1$$

The fourth-order invariant, where $T_4 = \sum_t w_t\,\hat n_t^{\otimes 4}$:

$$I_4 = \lVert T_4 \rVert_F^2 = \sum_{i,j,k,l} (T_4)_{ijkl}^2
= \sum_{s}\sum_{t} w_s w_t \left(\hat{n}_s \cdot \hat{n}_t\right)^4$$

Direction-spread entropy on a fixed icosphere grid of $G = 2562$ directions:

$$H = \frac{-\sum_{g} q_g \log q_g}{\log G},
\qquad q_g = \!\!\sum_{t:\,\text{cell}(t) = g}\!\! w_t$$

$$\text{output} = \big[\,c_l,\;c_p,\;c_s,\;I_4,\;H,\;N_{\text{fam}}/16,\;\Pi\,\big]
\;\big|\;
\big[\,\alpha_k,\;N_{s,k}/10,\;\mathrm{CV}_k,\;\angle_k/90\,\big]_{k=1}^{6}$$

$= 7 + 4\times6 = 31$ dims. Computed exactly over every triangle; nothing is sampled.

> *Three corrections against the research notes, all confirmed in the code.*
> **(1) The eigenvalue ratios are the trace-normalised (Westin) form, not Demantké's.** The
> notes give $c_l = (\lambda_1-\lambda_2)/\lambda_1$, $c_p = (\lambda_2-\lambda_3)/\lambda_1$,
> $c_s = \lambda_3/\lambda_1$. **The code computes** `cl, cp, cs = L[0]-L[1],
> 2.0*(L[1]-L[2]), 3.0*L[2]` with $T_2$ already normalised so its eigenvalues sum to 1. Both
> families sum to 1, but the coefficients and the geometric meaning of "equal thirds" differ.
> **(2) $I_4$ is exactly mirror invariant.** The notes speculate that $I_4$, being a
> fourth-order statistic, might carry a handedness signal and that this is why PAF's
> invariance is flagged. **It does not.** The code computes $\lVert T_4 \rVert_F^2$, which
> expands exactly to $\sum_{s,t} w_s w_t (\hat n_s \cdot \hat n_t)^4$ — a sum of *dot products
> raised to an even power*. Reflections preserve dot products, so $I_4$ is unchanged by any
> reflection, exactly. The file's own docstring confirms the interpretation: "$I_4$
> (box-likeness) = average $(n_s \cdot n_t)^4$ over all triangle pairs: 1/3 for a cube, 1/5
> for a ball."
> **(3) The "(H ≈)" flag in `CLAUDE.md` refers to the entropy $H$, and the approximation is
> in ROTATION, not mirror.** `CLAUDE.md` states it directly: "Entropy $H$ on a fixed
> icosphere grid is only approximately rotation invariant (tests allow 0.02)." The code's own
> header says the same: "The grid is fixed, so $H$ changes very slightly when the part is
> turned; every other value does not change at all." So PAF is exactly T/R/S/M invariant in 30
> of its 31 dims, and approximately rotation-invariant in the one entropy dim.

### Why this formula

Mechanical and CAD parts differ from organic shapes in one very specific, very exploitable
way: **a large fraction of their surface area sits on a small number of flat patches, and
those patches face a small number of distinct directions.** A machined block, a sheet-metal
bracket, a bolt head — mostly large nearly-planar faces, oriented along just two or three
dominant directions, often close to orthogonal, because that is how milling, stamping and
bolting work. A scanned organic shape, a cylinder, or a sphere has no such property: its
normals sweep smoothly and densely over the whole unit sphere with no clusters.

PAF captures exactly this "faceted versus smooth" distinction, and it does so using a
mathematical object that appears independently in two unrelated fields.

**From computer vision — the structure tensor.** In Harris-corner and Förstner-operator
feature detection, you collect the image gradient directions in a local window and build the
outer-product sum of those gradients. The eigenvalues of that matrix tell you whether the
neighbourhood has no structure (both small), an edge (one large, one small — gradients agree
on one direction), or a corner (both large — gradients disagree). **PAF applies the identical
idea to face normals instead of image gradients**, and at whole-part rather than
pixel-window scale. The picture to hold: **imagine sticking an arrow out of every flat patch
of the part, with each arrow's influence scaled by that patch's area, then asking which
directions those arrows pile up in.** Do they agree on one direction (one dominant flat
region, or a cylinder/ridge)? Split between two? Point every which way (round, organic)?

**From point-cloud and lidar classification — "dimensionality" features.** A mathematically
identical construction is standard in terrain classification: build the 3×3 covariance of the
3D *positions* of neighbouring points and form eigenvalue ratios to decide whether the
neighbourhood is **linear** (a wire, a power line, a building edge), **planar** (a wall, a
roof, the ground), or **volumetric/scattered** (foliage, noise). That is Demantké et al.'s
linearity/planarity/scattering trio
([Demantké et al., ISPRS 2011](https://isprs-archives.copernicus.org/articles/XXXVIII-5-W12/97/2011/isprsarchives-XXXVIII-5-W12-97-2011.pdf)).
PAF reuses this eigenvalue-ratio machinery, but runs it on normal *directions* weighted by
face *area* instead of on point positions. So a high $c_p$ here means "this part is built from
two dominant families of flat faces", not "this neighbourhood of points lies in a plane".

**Why $I_4$ on top.** The three eigenvalue ratios describe only *how spread out* the normals
are (1D versus 2D versus 3D), not *how that spread is arranged*. A cube — three mutually
perpendicular face pairs — and some other three-cluster arrangement of flat faces can have
very similar eigenvalue ratios while looking completely different. A fourth-order moment is
sensitive to that finer angular arrangement in a way a second-order summary is not. The
file's own reference values make this concrete: $I_4 = 1/3$ for a cube, $1/5$ for a ball. The
closest literature analogue is the **fabric tensor** literature from materials science and
geology, which studies exactly these higher-order orientation-distribution tensors
([Leng & Yang, 2012](https://onlinelibrary.wiley.com/doi/epdf/10.1155/2012/516060)).

**Why the planar families.** The structure tensor and $I_4$ are global summaries. The second
half of PAF goes further and actually *finds* the groups of parallel flat faces — "the top,
bottom and step faces of a stepped block all face up" — and records, per group: what share of
the area it holds, how many distinct parallel *levels* (planes) it spans, how evenly those
levels are spaced, and its angle to the biggest group. That is a direct readout of machined
structure: a stepped shaft's step faces form one family at several evenly spaced levels; an
L-bracket forms two families 90° apart.

### Where it came from

1. **Demantké, J., Mallet, C., David, N., Vallet, B. (2011). "Dimensionality Based Scale
   Selection in 3D Lidar Point Clouds." *ISPRS Archives*, XXXVIII-5/W12, 97–102.** CC BY 3.0.
   Free PDF: [isprs-archives.copernicus.org/articles/XXXVIII-5-W12/97/2011/isprsarchives-XXXVIII-5-W12-97-2011.pdf](https://isprs-archives.copernicus.org/articles/XXXVIII-5-W12/97/2011/isprsarchives-XXXVIII-5-W12-97-2011.pdf)
   — defines the linearity/planarity/scattering ("dimensionality") features as combinations of
   the eigenvalues of a local 3×3 structure tensor, and uses them to decide whether a
   neighbourhood is locally 1D, 2D or 3D. PAF's $c_l, c_p, c_s$ are the same eigenvalue-ratio
   construction applied to face normals rather than point positions. *(Note: the researchers
   could not locate the "West & Webb" paper named in the original brief; Demantké et al. is
   the verifiable free-PDF source for this construction and is cited in its place — flagged
   rather than silently substituted.)*
2. **Le, T., Duan, Y. (2017). "A Primitive-Based 3D Segmentation Algorithm for Mechanical CAD
   Models." *Computer Aided Geometric Design*, 52–53, 231–245.**
   Free PDF (author-hosted): [duanye.org/wp-content/uploads/2023/03/CAGD-2017-compressed.pdf](https://duanye.org/wp-content/uploads/2023/03/CAGD-2017-compressed.pdf)
   — specifically about detecting and segmenting planar (and other primitive) regions on
   mechanical CAD meshes by first estimating the model's **small number of dominant
   orientations** and accumulating the distribution of face normals around them. This matches
   PAF's core premise exactly, and its normal-accumulation step is the same operation PAF
   performs when building its area-weighted normal structure tensor.
3. **Leng, K., Yang, Q. (2012). "Fabric Tensor Characterization of Tensor-Valued Directional
   Data: Solution, Accuracy, and Symmetrization." *Journal of Applied Mathematics*, 2012,
   Article 516060.** Open access, CC BY 3.0.
   Free PDF: [onlinelibrary.wiley.com/doi/epdf/10.1155/2012/516060](https://onlinelibrary.wiley.com/doi/epdf/10.1155/2012/516060)
   — on fabric tensors (the materials-science and geology term for exactly this kind of
   orientation-distribution tensor), including their **higher-order** (fourth-order and
   beyond) forms built from directional data, and how symmetric versus asymmetric construction
   affects behaviour under reflection-like operations. This is the closest literature analogue
   to PAF's $I_4$: a fourth-order statistic layered on a second-order orientation summary to
   capture finer angular arrangement. (The field originates with Kanatani, 1984, "Distribution
   of Directional Data and Fabric Tensors", cited inside this paper.)

### How it works, part by part

**Stage 1 — build the structure tensor (project equation 28).**
```
w  = mesh.face_areas / mesh.area              # weights summing to 1
T2 = np.einsum("t,ti,tj->ij", w, N, N)        # 3x3
```
Each face contributes the outer product $\hat n_t \hat n_t^{\mathsf T}$, a 3×3 matrix that is
"large" along the direction $\hat n_t$ and zero perpendicular to it, scaled by that face's
area share. Summing many of them produces a matrix whose shape encodes where, and how
strongly, the surface's normals cluster.

Critically, $\hat n$ and $-\hat n$ produce the **same** outer product, so **the construction is
completely insensitive to normal sign flips** — two opposite faces of a plate contribute to the
same eigen-direction.

Because the weights sum to 1 and the normals are unit length, $\operatorname{tr} T_2 = 1$, so
the three eigenvalues sum to 1 automatically. That is what makes the ratios below
scale-invariant with no extra division.

**Stage 2 — eigen-decompose and sort.**
```
L = np.sort(np.linalg.eigvalsh(T2))[::-1]
```
$T_2$ is symmetric positive-semidefinite, so it has three real non-negative eigenvalues with
three mutually perpendicular eigenvectors. Each eigenvalue says how much area-weighted
"normal mass" lies along its own eigen-direction.

**Stage 3 — the three dimensionality ratios.**
```
cl, cp, cs = L[0]-L[1], 2.0*(L[1]-L[2]), 3.0*L[2]
```
Read them as a simplex — they always sum to exactly 1, so they are "how 1D, 2D or 3D is the
normal-direction spread" as one normalised triple:

| Ratio | Reaches 1 when | Physical reading |
|---|---|---|
| $c_l$ (rod-like / linear) | $L_1 = 1$, $L_2 = L_3 = 0$ | all the surface area faces along **one** axis (either way along it). A thin plate, or one dominant huge flat face |
| $c_p$ (plate-like / planar) | $L_1 = L_2 = 1/2$, $L_3 = 0$ | normals spread over a **2D fan** of directions — e.g. a cylinder (normals sweep a circle in one plane), or an L-bracket with two main face groups |
| $c_s$ (ball-like / scattered) | $L_1 = L_2 = L_3 = 1/3$ | normals point **every which way**, no dominant flat regions: round, organic, freeform |

Note the coefficients: $2$ on $c_p$ and $3$ on $c_s$ are exactly what make each ratio reach 1
at its own idealised case while keeping the sum at 1.

**Stage 4 — the fourth-order invariant $I_4$.**
```
T4 = np.einsum("t,ti,tj,tk,tl->ijkl", w, N, N, N, N, optimize=True)
I4 = float((T4 ** 2).sum())
```
$T_4$ is the fourth-order orientation moment tensor; $I_4$ is its squared Frobenius norm —
the sum of the squares of all 81 components. The algebraic identity that makes this
meaningful:
$$\lVert T_4 \rVert_F^2 = \sum_{s}\sum_{t} w_s w_t \left(\hat n_s \cdot \hat n_t\right)^4$$
That is, $I_4$ is the **area-weighted average of the fourth power of the cosine between every
pair of face normals**. Because the fourth power is even, it treats $\hat n$ and $-\hat n$
alike, and because it involves only dot products, **it is exactly invariant under rotation
and reflection.** Reference values from the file: $1/3$ for a cube, $1/5$ for a ball.

**Stage 5 — the direction-spread entropy $H$.**
```
ico = trimesh.creation.icosphere(subdivisions=4)   # G = 2562 directions
_, cell = cKDTree(ico.vertices).query(N)           # nearest grid direction per face
q = np.bincount(cell, weights=w, minlength=len(ico.vertices))
q = q[q > 0]
H = float(-(q * np.log(q)).sum() / math.log(len(ico.vertices)))
```
An **icosphere** is a sphere tessellated from an icosahedron by repeated subdivision; at
4 subdivisions it has 2562 vertices, which serve as 2562 near-uniformly spread reference
directions. Each face's normal is assigned to its nearest reference direction, and $q_g$ is
the total area share landing in cell $g$. Shannon entropy of that distribution, divided by
$\log G$ to normalise it onto $[0, 1]$, gives $H$:
- $H \approx 0$: all the area faces a single direction (one giant flat face).
- $H \approx 1$: the area is spread evenly over every direction (a sphere).

**This is the one approximate dim in the whole block.** The icosphere grid is pinned to world
axes, not to the part. Turning the part shuffles its normals between neighbouring grid cells,
which perturbs $H$ slightly. The project's invariance tests allow 0.02 of drift on it, and
`CLAUDE.md` documents it as the "(H ≈)" caveat. (Mirror invariance is *not* the issue; the
grid is symmetric enough that reflection is handled no worse than rotation.)

**Stage 6 — classify planar faces.**
```
soft = (ang > radians(0.25)) & (ang < radians(20.0))
planar[fa[soft].ravel()] = False
```
A triangle is **not** planar if it meets any edge-adjacent neighbour at a fold angle in the
band $(0.25°, 20°)$. The reasoning is precise and worth spelling out: a fold of essentially
zero (below 0.25°) is a real flat continuation — one physical flat face split into triangles.
A fold above 20° is a genuine sharp crease — a real edge. **The ambiguous middle ground — a
small but definitely non-zero fold — is exactly what a curved surface looks like when
approximated by flat triangles.** So any triangle with such a neighbour is a piece of a curved
surface, not a flat face, and is excluded. A flat CAD face and a lone isolated triangle both
pass as planar.

The design PDF does not define "planar face" for STL triangles, so this rule is the project's
own.

**Stage 7 — group the planar faces into families, greedily.**
```
order = np.argsort(-mesh.face_areas)[planar[...]]      # biggest flat faces first
for t in order:
    if not free[t]: continue
    m = N[t]
    members = free & planar & (np.abs(N @ m) >= cos_tol)      # within 0.25 deg, either way
    free &= ~members
    families.append((float(w[members].sum()), m, np.nonzero(members)[0]))
```
Take the biggest ungrouped flat triangle; its normal $m$ becomes the family direction; every
ungrouped flat triangle facing the same way within 0.25° joins. **The `np.abs` matters:** a
face pointing at $-m$ joins the same family as one pointing at $+m$, so the top and bottom of
a plate are one family. Repeat up to `max_families = 64`. Families are then sorted by area
share.

**Stage 8 — per-family statistics, for the top 6.**
```
h = mesh.face_centers[members] @ m / mesh.diameter
Ns, cv = _plane_stats(h, 1e-4)
rows[k] = [alpha, Ns/10.0, cv, angle_between_lines_deg(m, families[0][1])/90.0]
```
Project each member face's centre onto the family direction to get its **height** (its level
along that direction), normalised by $D_\varnothing$. Sort the heights and merge any that are
within `plane_tol = 1e-4` into one level. Then:
- $\alpha_k$ — the family's share of total surface area;
- $N_{s,k}$ — how many distinct parallel levels it spans (divided by 10 to keep the dim in a
  sensible range);
- $\mathrm{CV}_k$ — the coefficient of variation of the gaps between consecutive levels
  (standard deviation over mean), i.e. **how unevenly spaced the levels are**: 0 for perfectly
  even steps, higher for irregular ones. Defined as 0 when there are fewer than 3 levels, since
  you need at least two gaps to speak of even spacing;
- $\angle_k$ — the angle between this family's direction and the biggest family's, as a *line*
  angle in $[0°, 90°]$ (via `angle_between_lines_deg`, which takes the absolute dot product so
  antiparallel counts as 0°), divided by 90 to normalise.

Unused family slots stay as rows of zeros.

**Stage 9 — assemble 31 dims.**
Head: $[c_l, c_p, c_s, I_4, H, N_{\text{fam}}/16, \Pi]$, where $N_{\text{fam}}$ is the number
of families found and $\Pi$ is the **total area share covered by all families** — effectively
"what fraction of this part's surface is flat at all". Then 6 families × 4 numbers.

**Stage 10 — reduce to scalars: all 31.** `self.n_hist = 0`. All are scalar dims, z-scored in
fusion and compared by L2.

### What you could change

- **Face weighting in the tensor.** Area-weighted (current). Uniform weighting (every triangle
  counts equally) would make the descriptor sensitive to tessellation density rather than
  physical surface area — generally much worse for CAD meshes with wildly uneven
  triangulation. Weighting by inverse local curvature would stop finely-tessellated curved
  regions from contributing many small triangles' worth of influence.
- **The planar-face band $(0.25°, 20°)$.** A single fixed threshold ("coplanar only if
  angle < 1°", with no excluded band) is simpler but far more sensitive to float32
  tessellation jitter. An adaptive threshold scaled to the mesh's own triangle-size statistics
  would handle mixed-resolution meshes better. A **continuous (soft) planarity weight** per
  adjacency instead of a hard in/out label would follow the same philosophy as DAD's soft
  dihedral binning — arguably the most natural improvement available here.
- **The eigenvalue-ratio family.** The trace-normalised Westin triple (current) versus
  Demantké's $/\lambda_1$ normalisation (different sensitivity to how dominant the top
  eigenvalue is) versus adding **omnivariance** or **curvature-change**
  ($\lambda_3/(\lambda_1+\lambda_2+\lambda_3)$, common in lidar feature sets) versus keeping
  only two of the three, since they sum to 1 and the third is strictly redundant (a real
  observation: $c_s = 1 - c_l - c_p$ exactly, so one of PAF's 31 dims carries no new
  information at all).
- **Other fourth-order statistics.** $I_4$ is one specific invariant. The **full symmetric
  fourth-order fabric tensor** of Kanatani / Leng & Yang carries far more information at the
  cost of more dims. A spherical-harmonic power spectrum of the *normal* distribution at higher
  degrees is another option — which is essentially what SHPS (chapter 5) already does, making
  that a redundancy worth noting rather than a gap. A simpler alternative: cluster the normals
  directly (mean-shift or k-means on the sphere) and keep the mode count, rather than a
  moment-based invariant.
- **Face normals versus vertex normals versus point-cloud covariance.** Exact per-face normals
  (current). Vertex normals (averaged from incident faces) would smooth tessellation noise but
  blur sharp edges. Treating the mesh as a sampled point cloud and building the Demantké-style
  *position*-covariance tensor would be a different descriptor altogether, measuring local
  positional spread rather than global normal clustering — closer to what Curvature (chapter 9)
  does.
- **The "planar face" definition itself.** Currently a purely local pairwise-adjacency rule.
  A true segmentation step — requiring planarity relative to a best-fit plane over a whole
  connected patch, as in [Le & Duan 2017](https://duanye.org/wp-content/uploads/2023/03/CAGD-2017-compressed.pdf)
  — would be more principled and more expensive.
- **Fixing $H$'s approximate rotation invariance.** The obvious route: replace the fixed
  icosphere grid with a rotation-invariant entropy estimate — for instance a kernel density
  estimate on the sphere, or an entropy computed from the eigenvalues of $T_2$ and $T_4$ rather
  than from a spatial binning. That would make PAF exactly T/R/S/M in all 31 dims.
- **`top_families` (6), `max_families` (64), `plane_tol` (1e-4), `family_tol_deg` (0.25),
  `ico_subdivisions` (4).** All tunable; all the project's own choices.

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| $\hat{n}_t$ | unit face normal of triangle $t$ | the direction a flat patch of surface "points" — imagine an arrow sticking straight out of the triangle, with length set to 1 so only direction matters | smoothed vertex normals instead of exact per-face ones would blur sharp edges and make small facets contribute less distinctly |
| $A_t$, $A$, $w_t$ | triangle area, total area, area weight | $w_t = A_t/A$: how big that patch is as a fraction of the whole surface. A large face gets proportionally more "votes" | uniform (unweighted) faces would make the descriptor measure triangulation density rather than real surface area |
| $\hat{n}\hat{n}^{\mathsf T}$ | outer product | a 3×3 matrix that is "large" along the direction $\hat n$ and zero perpendicular to it. **It is identical for $\hat n$ and $-\hat n$**, which is why the whole construction ignores normal sign flips | — |
| $^{\mathsf T}$ | transpose | turns a column of three numbers into a row, which is what makes the product a 3×3 matrix rather than a single number | notation, not a choice |
| $T_2$ | structure tensor (second moment of normals) | **a 3×3 summary table built by adding up, for every face, "this much area points this way".** Physically: collect an arrow from every flat patch, scaled by patch size, and ask which directions those arrows pile up in | built from point *positions* instead of normals it becomes the classic lidar "local shape" tensor used for terrain classification |
| $\operatorname{tr}$ | trace (sum of the diagonal) | here it equals 1 by construction, because the weights sum to 1 and the normals are unit length | this is what makes the eigenvalue ratios scale-free without any extra division |
| $L_1 \geq L_2 \geq L_3$ | eigenvalues of $T_2$, sorted | **how much "normal-direction mass" piles up along each of three mutually perpendicular directions.** They sum to exactly 1. Large $L_1$ with tiny $L_2, L_3$ = almost all area faces one way; three equal values = area faces every which way | more or different dominant flat faces shifts these three numbers and hence all three ratios below |
| $c_l$ | "rod-like" / linearity | **how dominant the single biggest normal direction is.** High = one direction clearly wins: most of the surface is one big flat face (or a thin plate), or the shape is ridge-like | a part with two equally large flat face groups has lower $c_l$ than one dominated by a single huge face |
| $c_p$ | "plate-like" / planarity | **how much the normals split between exactly *two* comparable directions.** High = a classic two-sided faceted part (an L-bracket, a wedge) or a cylinder, whose normals sweep a 2D fan | adding a third significant face direction (a third side of a box) pulls mass into $L_3$ and lowers $c_p$ |
| $c_s$ | "ball-like" / scattering | **how evenly the normals spread over all three directions, with no dominant one or two.** High = round, organic, non-faceted | rounding a machined part's corners pushes $c_s$ up and $c_l, c_p$ down, since normals spread more continuously. Note: $c_s = 1 - c_l - c_p$ exactly, so it is strictly redundant |
| $2$ and $3$ in $c_p$, $c_s$ | the normalising coefficients | chosen so each ratio reaches exactly 1 at its own idealised case while the three still sum to 1 | Demantké's $/\lambda_1$ family uses different coefficients and has slightly different sensitivity |
| $T_4$ | fourth-order orientation moment tensor | the same idea as $T_2$ but with four copies of each normal instead of two, giving an 81-component table that is sensitive to finer angular structure | the full symmetric version carries much more information than the single scalar $I_4$ distilled from it |
| $\otimes$ | tensor (outer) product | the operation that builds $\hat n \otimes \hat n \otimes \hat n \otimes \hat n$ from four copies of one arrow | notation |
| $\lVert \cdot \rVert_F^2$ | squared Frobenius norm | add up the squares of every component of a matrix or tensor. Here it collapses the 81-component $T_4$ into one number | the algebraic identity $\lVert T_4\rVert_F^2 = \sum_{s,t} w_s w_t (\hat n_s\cdot\hat n_t)^4$ is what gives $I_4$ its meaning |
| $I_4$ | fourth-order orientation invariant, "box-likeness" | **the area-weighted average of $(\cos\text{angle})^4$ between every pair of face normals.** It picks up *how* the dominant directions are angled relative to each other — distinguishing a cube's three mutually perpendicular face pairs from another three-cluster arrangement with the same $L_1{:}L_2{:}L_3$ | reference values: $1/3$ for a cube, $1/5$ for a ball. **Exactly rotation- and mirror-invariant**, because it involves only dot products raised to an even power |
| $\sum_s \sum_t$ | double sum over face pairs | add one term for every ordered pair of triangles. (The code never actually enumerates pairs — the $T_4$ formulation computes the same thing in linear time) | — |
| $H$ | direction-spread entropy | **how evenly the normals are spread over a fixed grid of 2562 directions, from 0 (all area faces one way) to 1 (area spread over every direction, like a sphere)** | **this is the one approximate dim in PAF.** The grid is pinned to world axes, so turning the part shuffles normals between neighbouring cells and $H$ drifts slightly (tests allow 0.02) |
| icosphere, $G = 2562$ | the reference direction grid | a sphere tessellated from an icosahedron by 4 rounds of subdivision; its 2562 vertices serve as near-uniformly spread reference directions | more subdivisions = finer direction resolution but more empty cells and a noisier entropy |
| $q_g$ | area share in grid cell $g$ | how much of the part's surface faces (nearest to) reference direction $g$ | — |
| $-\sum q\log q$ | Shannon entropy | the standard measure of "how spread out" a probability distribution is: 0 when all mass sits in one cell, maximal when it is spread evenly | dividing by $\log G$ normalises it onto $[0,1]$ so it is comparable across grid sizes |
| $\log G$ | log of the number of grid cells | the maximum possible entropy, used as the normaliser | — |
| planar face | the flatness label | a triangle counts as flat unless it meets a neighbour at a fold **between 0.25° and 20°** — because that ambiguous middle band is exactly what a curved surface looks like when approximated by flat triangles | a single hard threshold with no excluded band is far more sensitive to float32 tessellation jitter |
| family | a group of parallel flat faces | all the flat triangles facing the same way (within 0.25°, either direction) — e.g. the top, bottom and step faces of a stepped block | the `abs` in the test is what makes antiparallel faces (the two sides of a plate) one family rather than two |
| $\alpha_k$ | family $k$'s area share | what fraction of the whole surface this family of parallel flat faces holds | the dominant structural number per family |
| $N_{s,k}$ | number of distinct levels in family $k$ | how many separate parallel *planes* the family spans — a stepped shaft's step faces might form 4 levels | divided by 10 in the output to keep the dim in a sensible numeric range |
| $\mathrm{CV}_k$ | spacing unevenness | the standard deviation of the gaps between consecutive levels divided by their mean. 0 = perfectly even steps; higher = irregular | defined as 0 when fewer than 3 levels exist, since you need at least two gaps to talk about even spacing |
| $\angle_k$ | angle to the biggest family | the angle between this family's direction and the largest family's, measured as a **line** angle in $[0°,90°]$ so antiparallel reads 0° | divided by 90 to normalise; an L-bracket's second family reads 1.0 (90°) |
| $N_{\text{fam}}$ | number of families found | how many distinct parallel-face groups the greedy pass identified, capped at 64 | divided by 16 in the output |
| $\Pi$ (Pi) | total flat share | the combined area share of all families — effectively "what fraction of this part's surface is flat at all" | near 1 for a machined block, near 0 for a sphere |
| `plane_tol` | level-merge tolerance, $10^{-4}$ | two faces whose heights along the family direction differ by less than $10^{-4} D_\varnothing$ are treated as the same level | too loose merges genuinely distinct steps; too tight splits one plane into many because of float32 noise |

**Also keep in mind**

- **PAF's invariance, stated correctly.** Translation: normals do not change when you move the
  part. Rotation: rotating the mesh rotates every $\hat n_t$ by the same $R$, which rotates
  $T_2$'s *eigenvectors* but leaves its *eigenvalues* — and hence $c_l, c_p, c_s$ — exactly
  unchanged. Scale: unit normals do not change length under uniform scaling, and the
  trace-1 normalisation cancels any residual area factor. Mirror: a reflection is also
  orthogonal, so eigenvalues are again exactly unchanged, and $I_4$'s dot products are
  preserved. **Only $H$ is approximate, and only under rotation, because its grid is fixed to
  world axes.**
- $c_s$ is exactly redundant given $c_l$ and $c_p$ ($c_s = 1 - c_l - c_p$). One of PAF's 31
  dims therefore carries no information the other two do not. It costs nothing after L2
  normalisation but it is worth knowing.
- The planar-face rule and the family-grouping procedure are **entirely the project's own
  design** — the design PDF does not define "planar face" for STL triangles. The three cited
  papers establish the structure-tensor and fourth-order-fabric-tensor machinery; nothing in
  them prescribes the $(0.25°, 20°)$ band, the greedy grouping, the 6-family cutoff, or the
  per-family statistics.
- The family grouping is **greedy and order-dependent**: it starts from the largest flat
  triangle. On a part with two nearly equal-area dominant faces, which one seeds family 1 can
  flip, reshuffling the $\angle_k$ column (measured relative to family 1) across the block.
- The grouping loop is $O(\text{faces} \times \text{families})$, capped at 64 families, so it
  is bounded but not free on very large meshes. The optional CUDA path moves the tensor and
  grid lookup to GPU but keeps the grouping loop on the CPU.
- Note the overlap with SHPS (chapter 5): both summarise the area-weighted distribution of
  face normals. SHPS does it spectrally across 15 angular scales; PAF does it through
  second- and fourth-order moments plus explicit family extraction. They are genuinely
  different reductions of the same underlying function, and partially redundant.

---

## 15. MTS — wall thickness from ray casting

**File:** `src/descriptors/mts_wall_thickness.py` · **version 1** · **dim 40** ·
**n_hist 32** · **metric hellinger** · **T R S M**

For each of 20,000 sampled surface points $i$, cast a fixed 16-ray cone inward, record each
ray's hit distance $\tau_{ij}$, project onto the inward normal, take a trimmed median, and
normalise (project equation 29):

$$\hat{w}_i = \frac{\operatorname{median}^{\ast}_{j}
\left[\tau_{ij}\,\cos\angle\!\left(\hat{d}_{ij},\,-\hat{n}_i\right)\right]}{D_\varnothing}$$

where $\operatorname{median}^{\ast}$ is the median **after discarding values more than one
standard deviation from the row mean**, and the cone is 1 ray at $0°$ + 5 at $15°$ + 10 at
$30°$ about $-\hat n_i$.

$$\text{output} = \Big[\;
\underbrace{\sqrt{\text{hist}_{32}\!\left(\log_{10}\hat{w};\,[-3,\,0]\right)}}_{32\ \text{dims}}
\;\Big|\;
\mu_{\log},\;\sigma_{\log},\;\gamma_{1,\log},\;Q_{25},\;Q_{50},\;Q_{75},\;
f_{\text{thin}},\;f_{\text{miss}}\;\Big]$$

> *Two corrections against the research notes.*
> **(1) The cone is centred on the inward normal $-\hat n_i$, not on the centroid direction.**
> The notes say the 16-ray bundle is "aimed toward the shape's centroid". **The code aims it
> straight into the surface:** `dirs = pat[...,0]*t + pat[...,1]*b - pat[...,2]*Nn`, where the
> pattern's third component is the inward-normal coefficient. The centroid direction enters
> only as **$t$, the azimuthal reference direction** — it fixes *where around the cone* the
> rings start, which is what makes the whole pattern turn and mirror with the part rather than
> with the world frame. That is a much better design than the notes describe: the thickness
> measurement itself is a proper local perpendicular measurement, and the centroid only pins
> the pattern's phase.
> **(2) The aggregation is a trimmed median, not a plain median.** `_robust_median` first
> computes each row's mean and standard deviation, discards every value more than one standard
> deviation away, and *then* takes the median of what remains. Two outlier-rejection stages,
> not one.
> **(3) On mirror invariance.** The task brief describes MTS as only approximately
> mirror-invariant. **Per the code and `CLAUDE.md`'s own table, it is not flagged as
> approximate** — MTS's invariance row reads a clean "T R S M". The code comment explains why:
> "Each ring starts at angle 0, so the set is the same when mirrored across $t$." A ring of 5
> rays at azimuths $\{0°, 72°, 144°, 216°, 288°\}$ maps onto itself under
> $\varphi \mapsto -\varphi$, and so does the ring of 10. The cone pattern is therefore exactly
> mirror-symmetric about the $t$–$\hat n$ plane, and since $t$ and $\hat n$ both transform
> correctly under reflection, the whole measurement is exactly mirror-invariant. The only
> approximate-invariance flag anywhere in this pipeline belongs to PAF's entropy $H$
> (chapter 14).

### Why this formula

MTS repurposes a standard manufacturability check as a shape descriptor.

In 3D printing, moulding and casting, a routine quality check is to shoot rays from each
surface point into the material and measure how far each travels before exiting through the
opposite interior surface — flagging walls too thin to print or structurally too weak. The
technique is well established in the manufacturing-analysis literature: Inui et al. describe
"a novel method for visualizing the thickness and clearance of 3D objects in a polyhedral
representation… A modified ray casting method is developed for computing the thickness/
clearance using the distance field of the objects"
([Inui, Umezu, Wakasaki & Sato, JCDE 2015](https://academic.oup.com/jcde/article-pdf/2/3/183/33133176/j.jcde.2015.04.001.pdf)).

QRCAD's move is to **stop thresholding and keep the whole distribution.** Instead of asking
"is any wall thinner than my printer's minimum extrusion width, yes or no", MTS records the
*histogram* of local thickness across the part. The result is that parts with similar
wall-thickness **character** retrieve as similar: thin-shell electronics enclosures cluster
with other thin-shell enclosures, chunky solid brackets with other chunky brackets, even when
their outlines differ completely.

This is not a stretch of the technique — the nearly identical ray-cast construction was
introduced in computer graphics explicitly as a *per-point shape feature*, the **Shape
Diameter Function**: "we base our algorithms on a volume-based shape-function called the
shape-diameter-function (SDF), which remains relatively consistent… The SDF is a scalar
function defined on the mesh surface"
([Shapira, Shamir & Cohen-Or, 2008](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Shapira08.pdf)).
The same paper demonstrates that the SDF value, aggregated as a histogram, highlights and
matches similar parts across similar 3D shapes — so it was already being used as a
part-similarity signal, not only for skeleton extraction. An earlier construction, Gal &
Cohen-Or's **local-diameter function**, was used directly as the numerical feature driving
partial shape matching and similarity scoring between meshes
([Gal & Cohen-Or, TOG 2006](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Gal06.pdf)).

So MTS sits at the intersection of two established lines: manufacturing QC tools that
ray-cast for thickness, and graphics shape-analysis tools that use the same quantity as a
general-purpose per-point feature. QRCAD's contribution is simply committing to read it as a
32-bin histogram descriptor for whole-shape retrieval in a manufacturability-aware CAD
context. And it gives the retrieval system a dimension of similarity that no purely
geometric descriptor captures directly: **is this part thin-shell or solid?**

### Where it came from

1. **Inui, M., Umezu, N., Wakasaki, K., Sato, S. (2015). "Thickness and clearance
   visualization based on distance field of 3D objects." *Journal of Computational Design and
   Engineering*, 2(3), 183–191.** Open access (CC BY-NC-ND).
   Free PDF: [academic.oup.com/jcde/article-pdf/2/3/183/33133176/j.jcde.2015.04.001.pdf](https://academic.oup.com/jcde/article-pdf/2/3/183/33133176/j.jcde.2015.04.001.pdf)
   · ScienceDirect listing: [sciencedirect.com/science/article/pii/S228843001500038X](https://www.sciencedirect.com/science/article/pii/S228843001500038X)
   — a modified ray-casting method on a GPU-built distance field for computing and visualising
   the thickness and clearance of polyhedral 3D objects: the manufacturing-analysis
   (mould/casting-adjacent) lineage of the ray-cast-thickness idea, and the source of the
   "distance to the opposite material boundary along a cast direction" quantity MTS measures
   per ray.
2. **Shapira, L., Shamir, A., Cohen-Or, D. (2008). "Consistent Mesh Partitioning and
   Skeletonisation Using the Shape Diameter Function." *The Visual Computer*, 24(4), 249–259.**
   Free PDF: [cs.jhu.edu/~misha/ReadingSeminar/Papers/Shapira08.pdf](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Shapira08.pdf)
   · [ResearchGate](https://www.researchgate.net/publication/220068028_Consistent_mesh_partitioning_and_skeletonisation_using_the_shape_diameter_function)
   — defines the Shape Diameter Function: a **cone of rays** cast from each surface point
   toward the interior, weighted and combined with outlier rejection, producing a per-point
   "local diameter" shown to be pose-invariant and useful for segmenting and matching similar
   parts of similar shapes. **The direct conceptual ancestor of MTS's per-point cone-of-rays
   measurement**, including the design rationale for using a cone and an outlier-resistant
   combination rather than trusting any single ray.
3. **Gal, R., Cohen-Or, D. (2006). "Salient Geometric Features for Partial Shape Matching and
   Similarity." *ACM Transactions on Graphics*, 25(1), 130–150.**
   Free PDF: [cs.jhu.edu/~misha/ReadingSeminar/Papers/Gal06.pdf](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Gal06.pdf)
   · [ResearchGate](https://www.researchgate.net/publication/220184150_Salient_Geometric_Features_for_Partial_Shape_Matching_and_Similarity)
   — introduces the "local-diameter function", a ray-cast measure of local volume/thickness at
   a surface point, used as the numerical feature underlying partial shape matching and
   similarity scoring: direct support for using ray-cast thickness as a *retrieval* feature
   rather than purely a manufacturing check.

*Gap noted by the researchers:* no peer-reviewed free-PDF paper was found whose subject is
specifically "ray-cast wall-thickness **histograms** for shape retrieval". The closest matches
are SDF used for segmentation and part-matching, and the local-diameter function used for
partial matching. The technique's ubiquity in current 3D-printing tooling is easy to confirm
but not academically citable.

### How it works, part by part

**Stage 1 — build a local frame at each sample point.**
```
t = (mesh.centroid - P)                                    # toward the part's centre
t -= np.einsum("ij,ij->i", t, Nn)[:, None] * Nn            # project into the tangent plane
t = np.where((tn > 1e-9*D)[:, None], t, fallback)           # degenerate case: any tangent dir
t /= np.linalg.norm(t, axis=1, keepdims=True)
b = np.cross(Nn, t)
```
At each sampled point: $-\hat n_i$ is the **cone axis**, straight into the material. $t$ is
the **azimuthal reference**: the direction toward the part's centroid, projected into the
tangent plane and normalised. $b$ completes the frame. If the centroid direction happens to be
exactly along the normal (the point faces straight at the centre), a fallback tangent
direction is used.

**Why involve the centroid at all?** Because the 16 rays are arranged at *specific azimuths*
around the cone axis, and those azimuths have to be measured from *something*. If they were
measured from a world axis, the pattern would stay fixed while the part turned, and the
descriptor would not be rotation-invariant. Measuring them from the centroid direction — a
quantity that rotates and mirrors with the part — makes the whole 16-ray pattern transform
correctly with the part, which is exactly what rotation and mirror invariance require.

**Stage 2 — build the 16-ray cone.**
```
rings = [(0.0, 1), (cone_deg/2, inner), (cone_deg, rest - inner)]   # (0°,1), (15°,5), (30°,10)
az = 2.0*math.pi*k / count                                           # evenly spaced azimuths
dirs.append((sin(th)*cos(az), sin(th)*sin(az), cos(th)))
```
With `rays = 16` and `cone_deg = 30`: 1 ray straight down the axis, 5 tilted 15° off it at
azimuths $\{0°, 72°, 144°, 216°, 288°\}$, and 10 tilted 30° off at azimuths spaced 36° apart.
**Every ring starts at azimuth 0**, which is what makes the pattern exactly mirror-symmetric
about the $t$–$\hat n$ plane (see the correction above).

Physically: instead of one flashlight beam, which could get unlucky and graze past a feature,
you shine a cone-shaped flashlight and get 16 independent readings of "how far to the other
side" from slightly different angles.

**Stage 3 — cast all 320,000 rays.**
```
origins = np.repeat(P - eps*D*Nn, c, axis=0)       # eps = 1e-6, nudge just inside the surface
locs, ray_id, _ = mesh.mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
tau = np.full(n*c, np.nan); tau[ray_id] = np.linalg.norm(locs - origins[ray_id], axis=1)
```
The origin is offset $10^{-6} D_\varnothing$ *inward* along the normal, so a ray does not
immediately re-hit the very triangle it started on. `multiple_hits=False` keeps only the first
hit — the near face of the opposite wall. Rays that hit nothing get `NaN`.
$20{,}000 \times 16 = 320{,}000$ ray casts per part is why the file notes that `embreex` (an
accelerated ray-tracing backend) is effectively required for acceptable speed.

**Stage 4 — project each hit distance onto the inward normal.**
```
proj = tau.reshape(n, c) * pat[None, :, 2]      # pat[:,2] = cos(tilt)
```
A ray tilted $30°$ off the perpendicular travels a longer oblique chord through a slab than
the true perpendicular thickness — longer by exactly $1/\cos 30°$. Multiplying by
$\cos(\text{tilt})$ corrects for that, converting each ray's oblique reading into a
perpendicular-thickness estimate. Because the tilt is a fixed property of the pattern, the
cosine is just the pattern's third component, already computed.

**Stage 5 — aggregate with a trimmed median.**
```
mu = np.nanmean(t, axis=1); sd = np.nanstd(t, axis=1)
kept = np.where(np.abs(t - mu) <= sd + 1e-15, t, np.nan)
out[hit] = np.nanmedian(kept, axis=1)
```
First discard every reading more than one standard deviation from the row's mean (the
`+1e-15` guarantees the value closest to the mean is always kept, so a row never empties).
Then take the median of the survivors.

**Why two rejection stages rather than a plain mean or minimum?** A *mean* would let one
anomalous ray — one that slips through a tiny unintended hole, a seam, or a non-manifold gap
and travels unrealistically far before hitting anything — drag the whole point's estimate far
from the true wall thickness. A *minimum* is even more exposed, since it is driven entirely by
whichever single reading happens to be most degenerate. A *median* only moves if at least
half the 16 rays agree, so one or two freak rays are simply outvoted. The additional
$\pm 1\sigma$ trim removes the freak readings *before* the median, which helps when several
rays leak at once (a cracked region) rather than just one.

**Stage 6 — normalise for scale, then log-compress.**
```
w_hat = _robust_median(proj) / D
lw = np.log10(np.maximum(w_hat, EPS))
```
Divide by $D_\varnothing$ so a 2 mm wall on a tiny part and a 2 mm wall on a huge casting are
distinguished *relative to their own parts' sizes*, matching every other block's scale
normalisation.

Then take $\log_{10}$. Wall thickness in a real CAD part spans two or more orders of
magnitude — sub-millimetre ribs to thick solid sections. A **linear** histogram over that
range would waste almost all 32 bins on the thick end while collapsing every interesting
thin-wall detail into one or two bins. The log makes *proportional* differences get comparable
bin width: 0.5 mm versus 1 mm occupies the same histogram span as 5 mm versus 10 mm.

**Stage 7 — the 32-bin histogram on a fixed range $[-3, 0]$.**
```
h = hellinger_hist(lw, 32, -3.0, 0.0)
```
$\log_{10}\hat w \in [-3, 0]$ means normalised thickness from $0.001\,D_\varnothing$ (a very
thin shell) up to $1.0\,D_\varnothing$ (as thick as the part is wide). The range is **fixed**,
not per-part, so bin $k$ means the same physical proportion for every part in the database —
the same reasoning as CRS-R's fixed $[0, 0.75]$.

**Stage 8 — reduce to eight scalars (project equation 30).**
```
return np.concatenate([h, [lw.mean(), lw.std(), skewness(lw), q1, q2, q3, f_thin, f_miss]])
```
All six distributional scalars are computed on the **log** thickness, not the raw thickness:

| Dim | Quantity | Reads as |
|---|---|---|
| 33 | $\mu_{\log}$ | mean log thickness — "how thick is this part overall" |
| 34 | $\sigma_{\log}$ | spread of log thickness — "is the thickness uniform or mixed" |
| 35 | $\gamma_{1,\log}$ | skewness of log thickness — "is the distribution lopsided toward thin or thick" |
| 36–38 | $Q_{25}, Q_{50}, Q_{75}$ | the 25th, 50th and 75th percentiles — a robust shape summary that survives outliers the moments do not |
| 39 | $f_{\text{thin}}$ | fraction of points with $\hat w < 0.01$ — the direct manufacturability readout: "how much of this part is thin-walled" |
| 40 | $f_{\text{miss}}$ | fraction of all 320,000 rays that hit nothing — **0 for a watertight part; a high value is a mesh-health alarm** |

If every point's estimate fails, the block returns 39 zeros plus $f_{\text{miss}}$, so the
mesh-health signal survives even total failure.

### What you could change

- **The ray-cone pattern.** 1 + 5 @ 15° + 10 @ 30° now. A wider spread (SDF typically uses
  ±60–90° half-angle cones, to reach opposite walls at oblique angles), a different ray count
  (8, 24, 32), non-uniform angular spacing, or a stochastic/jittered cone redrawn per sample
  point — the last trading determinism and reproducibility for less directional bias.
- **Sample count.** 20,000 now. Fewer is faster but noisier; more resolves thin localised
  features (small ribs, bosses) better at proportional cost — and the cost here is high,
  16 rays per point.
- **The aggregation statistic.** $\pm 1\sigma$-trimmed median now. Alternatives: a plain mean
  (more sensitive to a single leak ray); the **minimum** (directly answers "what is the
  thinnest path out from here", a truer worst-case manufacturability check, but far noisier
  since it is a one-sided order statistic driven by the single most degenerate reading); a
  trimmed mean; or a different percentile (the 25th, biasing toward thinner estimates while
  still rejecting the single worst outlier).
- **The cosine weighting.** Multiplying by $\cos(\text{tilt})$ then taking the median
  (current). Alternatives: use the cosine as an **inclusion filter** instead (discard
  near-grazing rays below some cosine threshold, then take an unweighted median of the rest);
  squared-cosine weighting (more aggressively discounting oblique rays); or drop the weighting
  entirely and use only the straight-through ray with neighbour averaging.
- **A non-ray-casting estimator.** A **maximal-inscribed-ball / medial-axis** approach — fit
  the largest sphere tangent to the surface at each point and take twice its radius —
  eliminates the "stray ray through a small gap" failure mode entirely, at the cost of a
  medial-axis or distance-transform computation. Or a **voxel/grid distance field** (compute a
  3D distance transform; thickness is the local grid value), which is Inui et al.'s approach:
  it sidesteps ray-mesh intersection performance issues but loses exactness at the grid
  resolution.
- **Normalisation and histogram range.** $\log_{10}$ over a fixed $[-3, 0]$ now.
  Alternatives: bin in raw thickness units for absolute machine-tolerance interpretation; use
  $\log_2$ or natural log; adapt the range per dataset to the observed min/max; or use a
  different compressive transform (Box–Cox, square root) if the thickness distribution turns
  out not to suit log compression.
- **The cone's central direction.** The inward normal now, with the centroid only setting the
  azimuthal phase. A hybrid blending the normal and centroid directions would reach the true
  opposite wall more often on strongly curved or offset geometry, where the local perpendicular
  misses it; aiming the axis fully at the centroid (as the notes assumed) would be better at
  finding a far wall but a worse measurement of *local* thickness.
- **`thin` (0.01), `eps` (1e-6), `bins` (32), `log_lo/log_hi` (-3, 0).** All project choices.

*Honest note: none of the alternatives above are drawn from a specific paper proposing them
for this descriptor. They are reasoned engineering options consistent with the
ray-casting/distance-field/SDF literature reviewed, and the researchers flagged them as such.*

### Every symbol, in plain words

| Symbol | Name | What it means in plain words | What changes if you alter it |
|---|---|---|---|
| sample point $i$ | one of 20,000 measurement sites | a spot on the part's outer skin where you are about to measure "how thick is the wall right here" | more points = a finer-grained thickness map, proportionally slower (16 rays each) |
| ray | one cast line | **a straight line shot from the sample point into the solid, like a tiny flashlight beam aimed through the material.** It travels until it hits something — the far inside wall | — |
| cone of 16 rays | the ray bundle | instead of one beam (which could get unlucky and graze past a feature), 16 beams in a tight bundle: **1 straight down the middle, 5 tilted 15° around it, 10 tilted 30° around it.** Like shining a cone-shaped flashlight rather than a laser pointer, giving 16 independent readings from slightly different angles | more or wider rays average out noise better but cost more and risk "aiming too wide and hitting an unrelated far-away wall instead of the true opposite one" |
| $-\hat{n}_i$ | the inward normal, the **cone axis** | $\hat n_i$ points straight out of the surface; its opposite points straight in — the most direct way through the wall. **This is what the 16-ray bundle is centred on** | aiming the axis at the centroid instead would find a far wall more often but would stop being a *local* perpendicular thickness measurement |
| $t$ | the azimuthal reference direction | the direction toward the part's centroid, flattened into the tangent plane. **It does not aim the cone — it only fixes where around the cone the rings start** | this is what makes the pattern turn and mirror *with the part* instead of with the world frame, which is what rotation and mirror invariance require |
| $b$ | the third frame direction | $\hat n \times t$, completing a right-handed local frame | — |
| $\hat{d}_{ij}$ | unit direction of ray $j$ from point $i$ | which way that particular beam points, as a pure direction | used to judge how "straight through" versus "glancing" that beam's reading is |
| $\tau_{ij}$ (tau) | raw hit distance | **the actual distance that one beam travels before hitting the far surface** — the "flashlight reading". Longer means a thicker-looking wall along that direction | `NaN` when a beam hits nothing at all |
| $\cos\angle(\hat{d}_{ij}, -\hat{n}_i)$ | alignment cosine | a number saying how well-aligned a beam is with the most direct straight-through path. Near 1 = nearly straight through (trustworthy); near 0 = skimming almost parallel to the surface (untrustworthy, since a grazing path through a slab is always longer than the straight-through path). Here it is just $\cos(\text{tilt})$, a fixed property of the ray's ring | squaring it punishes oblique beams harder; removing it lets grazing beams inflate the estimate |
| $\tau_{ij}\cos(\cdot)$ | the trust-corrected reading | one beam's distance, corrected for the fact that it was not aimed perfectly straight through. Geometrically: the perpendicular component of an oblique chord | this correction is what makes a 30°-tilted ray comparable to the straight-down one |
| $\operatorname{median}^{\ast}$ | trimmed median | **out of the 16 corrected readings, first throw away any more than one standard deviation from their average, then take the middle value of what remains.** Like asking 16 people to estimate a wall's thickness, dismissing the obvious cranks, and taking the middle of the rest | a mean would be dragged by one ray that leaked through a crack; a minimum would be a true worst-case estimate but far noisier |
| $\sigma$, mean (inside the trim) | standard deviation and average of one row's 16 readings | used only to decide which readings are outliers | a tighter trim (half a standard deviation) rejects more; looser rejects less |
| $w_i$ | the point's wall thickness | the surviving aggregate: the local thickness of the material at that spot, in the part's own units | — |
| $D_\varnothing$ | part diameter | the overall size reference | dividing by it is what makes a 2 mm wall on a small part and on a big casting distinguishable *relative to their own parts* |
| $\hat{w}_i$ | normalised thickness | the local thickness as a fraction of the part's overall size, in $(0, 1]$ | this is the quantity the histogram and all eight scalars are built on |
| $\log_{10}$ | base-10 logarithm | **squashes a huge range of thicknesses (slivers to solid blocks) into an evenly spread range**, so the 32 bins are not nearly all wasted on one extreme. $\log_{10}$ of 0.001 is $-3$; of 1.0 is $0$ | changing the base, or skipping the log, changes how finely thin-versus-thick differences are resolved |
| $[-3, 0]$ | the fixed histogram range | normalised thickness from $0.001\,D_\varnothing$ to $1.0\,D_\varnothing$ | **fixed, not per-part**, so bin $k$ means the same physical proportion for every part in the database |
| 32-bin histogram | the main signature | a bar chart counting how many of the 20,000 points fell into each thickness bucket. **"Lots of very-thin-wall points and almost no thick ones" looks completely different from "mostly chunky solid material"** — and that difference is what retrieval compares | more bins = finer thickness resolution, noisier per bin |
| $\mu_{\log}, \sigma_{\log}, \gamma_{1,\log}$ | mean, standard deviation, skewness of log thickness | "how thick overall", "how varied", "lopsided toward thin or toward thick" | all three are computed on the **log** values, not the raw ones, so they describe the compressed distribution |
| $Q_{25}, Q_{50}, Q_{75}$ | quartiles of log thickness | the 25th, 50th (median) and 75th percentiles — a robust summary of the distribution's position and spread that survives outliers the moments do not | together with the moments, they over-describe the distribution slightly; dropping either set would lose little |
| $f_{\text{thin}}$ | thin share | **the fraction of sample points thinner than $0.01\,D_\varnothing$** — the direct manufacturability readout | raising the 0.01 threshold makes the dim describe "moderately thin" rather than "very thin" |
| $f_{\text{miss}}$ | miss share | **the fraction of all 320,000 rays that hit nothing at all. Zero for a properly closed part; a high value warns of a broken, leaky mesh** | this is a mesh-health alarm riding inside the descriptor, and it is the one dim that survives even when every thickness estimate fails |
| `eps` | ray origin offset, $10^{-6}$ | the rays start a hair *inside* the surface, so a beam does not immediately re-hit the very triangle it left | too small and self-hits creep in; too large and genuine very thin walls get measured short |
| `cone_deg` | cone half-spread, 30° | the outer ring's tilt off the axis | wider reaches oblique opposite walls better but risks hitting unrelated far geometry |

**Also keep in mind**

- **MTS only makes geometric sense on a valid, mostly-closed solid.** On a mesh with holes,
  cracks or inside-out faces, a ray can leak out into empty space and report a nonsensical
  huge thickness. The trimmed median is designed to survive exactly that — but only up to a
  point: if many rays at one spot leak, that point's estimate is simply unreliable. This is
  what $f_{\text{miss}}$ is there to tell you.
- **Cost.** $20{,}000 \times 16 = 320{,}000$ ray casts per part. The file's own note: without
  `embreex` installed, ray casting is "much slower". `CLAUDE.md` lists `embreex` as needed for
  speed. For comparison, Inui et al. needed a custom parallel GPU algorithm just to make
  distance-field thickness run in minutes rather than much longer.
- **Mirror invariance is exact, not approximate** (see the correction above). The ring azimuths
  are symmetric about the $t$ reference, and both $t$ and $\hat n$ transform correctly under
  reflection.
- The cone axis being the local normal means MTS measures **local perpendicular thickness**,
  which is the manufacturing-relevant quantity. On a strongly curved or offset wall the
  perpendicular may not point at the geometrically nearest opposite surface, which is a real
  (and deliberate) limitation: the alternative, aiming at the centroid, would find far walls
  better but would no longer be a local thickness measurement.
- Eight scalar dims out of 40 is the highest scalar share of any histogram-bearing block in
  this pipeline, and three of them (mean, median, Q50) partly duplicate each other.
  After z-scoring and block L2 normalisation this is harmless, but it does mean the scalar
  tail carries roughly as much weight inside the block as a fifth of the histogram.

---

## Cross-cutting themes: what overlaps, what is unique, what is only this project's own

Fifteen descriptors is a lot of descriptors. This section says which of them are measuring
the same thing twice, which carry information nothing else in the pipeline can see, and —
importantly for an honest reading of the design — which numeric choices came out of published
literature and which are this project's own engineering.

### The five information families

Sorting the fifteen by *what they actually sense* rather than by their chapter numbers:

| Family | Blocks | What the family senses | Total dims |
|---|---|---|---|
| **Point-position statistics** | D1, D2, Triangle, D4 | the multiset of distances, angles, areas and volumes among random surface points — gross proportions and "fullness" | 161 |
| **Surface-orientation statistics** | SHPS, NCF, PAF | where the surface normals point, how they cluster, and how their agreement decays with distance | 78 |
| **Local differential geometry** | DAD, Curvature, LBE | how the surface bends: discretely at creases (DAD), smoothly over patches (Curvature), intrinsically as a whole (LBE) | 165 |
| **Axis-relative structure** | CRS-R, CRS-A, PHD | what sits at each radius from the part's spin axis, and what angular pattern it forms | 333 |
| **Topology and material** | T1, MTS | hole and body counts (T1); thin-shell versus solid (MTS) | 44 |

Two things jump out of that table. **The axis-relative family is by far the largest at 333 of
781 dims — 43% of the whole vector — and it is also the only family carrying a documented
rotation-invariance caveat.** For a dataset dominated by turned and drilled parts that
allocation is well spent; for a dataset of organic or freeform shapes, 43% of the vector is
both unstable and uninformative, and the `[pipeline.weights]` knob exists precisely so you can
dial it down.

The second observation: after block L2 normalisation and $\sqrt{w}$ weighting, **dimension
count does not translate into influence**. Each of the fifteen blocks contributes equally
(at $w = 1$) regardless of whether it holds 4 numbers or 128. So T1's four integers have the
same voice in the fused score as CRS-R's 128 bins. That is a deliberate and strong design
choice, and it is worth re-reading equation 31 in the front matter with that in mind.

### Genuine overlaps worth knowing about

**SHPS and PAF both summarise the area-weighted distribution of face normals.** They are
different reductions of *exactly the same underlying function on the sphere*: SHPS takes its
spherical-harmonic power spectrum across 15 angular scales; PAF takes its second- and
fourth-order moments plus an explicit family extraction. The overlap is real and
acknowledged — PAF's own design-space menu lists "a spherical-harmonic power spectrum of the
normal distribution at higher degrees" as an alternative to $I_4$, which is to say, as a
substitute that SHPS already provides. If you ever need to cut the vector down, this is the
first pair to examine.

**D1 and D2 share a sample pool and much of their signal.** Both are distance histograms over
the same 20,000 points; D1 measures to the centroid, D2 between pairs. Their sampling noise is
correlated and their information substantially overlaps (D2 is strictly richer). D1 survives
because it costs one `norm` call.

**T1 and PHD overlap by construction, but not redundantly.** PHD's `Ext1` diagram captures the
same essential-handle structure that T1's genus dim counts, and PHD's `PD0` captures the same
component structure as T1's body count — but PHD attaches a continuous *prominence* value to
each, while T1 gives a bare integer. The right way to read the pair: **T1 is the exact,
cheap, axis-free answer; PHD is the prominence-aware, expensive, axis-dependent answer.** On a
clean watertight CAD part they agree and T1 is sufficient; on a messy or multi-scale part PHD
distinguishes a real through-hole from three noise dimples where T1 cannot.

**CRS-R and CRS-A share an axis but not a signal.** CRS-R says *how much* surface sits at each
radius; CRS-A says *what angular pattern* that surface forms. A plain turned shaft and a
splined shaft with the same outer profile have nearly identical CRS-R vectors and completely
different CRS-A vectors. They are complementary, and the main thing they share is the
weakness: both depend on the same `symmetry_axis()` call.

**DAD and Curvature are deliberately non-overlapping.** They share the constant
`tau_deg = 20°` precisely so that each piece of local second-order geometry goes to exactly
one of them: edge-like to DAD, smooth-like to Curvature. This is the cleanest piece of
architecture in the pipeline, and it is worth preserving if you ever change either threshold —
changing it in one place without the other would create either double-counting or a blind spot.

### What only one block can see

Four blocks carry information that **nothing else in the fused vector can recover**, and these
are the ones to protect when pruning:

- **LBE** is the only *intrinsic* descriptor. Every other block measures the part as embedded
  in 3D space; LBE measures only distances along the surface. It is therefore the only block
  robust to bending and re-posing — and conversely, the only one blind to a boss-versus-pocket
  swap. It is also the noisiest (sensitive at $\sim 4\times10^{-4}$ to float32 vertex jitter).
- **T1** is the only block that counts topology exactly. A solid block and a block with a
  through-hole are nearly identical to thirteen of the other fourteen blocks.
- **MTS** is the only block that looks *inside* the material. Every other descriptor reads the
  surface; MTS asks how much metal lies behind each point. Thin-shell versus solid is
  genuinely invisible to the rest of the vector — D4 hints at it statistically (four samples
  on a thin shell land nearly coplanar) but cannot measure it.
- **CRS-A** is the only block that reads rotational symmetry *order*. Nothing else in the
  vector distinguishes a 6-bolt flange from an 8-bolt flange of identical profile.

### Project-own choices versus literature-attested ones

This matters for anyone extending the system, because **a parameter taken from a paper has an
argument behind it; a parameter the project chose has an experiment behind it at best.** Here
is the honest split.

**Attested in the cited literature:**

- The entire shape-distribution construction — sample random $k$-tuples, measure a simple
  scalar, histogram it — plus the specific choices of D1/D2/A3/D3/D4 as the scalars, D3's
  square root, and D4's cube root (Osada et al.).
- The rotation-invariant spherical-harmonic power spectrum, including the $4\pi/(2\ell+1)$
  normalisation (Kazhdan et al.).
- The Laplace–Beltrami eigenvalue spectrum as a shape fingerprint, and the Weyl-law
  normalisation $\lambda_k A/(4\pi k)$ (Reuter et al.).
- The shape-index and curvedness definitions, including the $(2/\pi)\operatorname{atan2}$
  rescaling (Koenderink & van Doorn).
- The Euler characteristic / genus / boundary relation (classical topology).
- The persistence-image construction: Gaussian smoothing, persistence weighting onto a fixed
  grid, and the stability guarantee — plus the capped-linear weight function and extended
  persistence for essential classes (Adams et al.; Cohen-Steiner, Edelsbrunner & Harer).
- Fourier-magnitude rotation invariance, and reading symmetry order off a frequency spectrum
  (Zhang & Lu; Lee, Collins & Liu).
- The structure tensor and its eigenvalue-ratio dimensionality features, and higher-order
  fabric tensors (Demantké et al.; Leng & Yang).
- The ray-cast cone with outlier-resistant aggregation as a per-point shape feature
  (Shapira et al.; Gal & Cohen-Or; Inui et al.).
- Area-weighted rather than vertex-uniform surface sampling (Li Haisheng et al.).

**The project's own choices, stated as such:**

- **PHD's grid and kernel numbers** — birth range $[0, 0.5]$, persistence range $[0, 0.25]$,
  $\sigma = 0.05$, $p_{\max} = 0.1$, loop threshold 0.02, $5\times5$ grid. The published papers
  specify the *method* and deliberately leave these as free application parameters. `CLAUDE.md`
  says so and so does chapter 12.
- **PHD's filtration function** (distance from the turning axis). The literature uses height,
  geodesic distance, curvature and others; this radial-from-axis choice is the project's, and
  it is the source of PHD's axis caveat.
- **Curvature's bin range $[0.1, 100]$ and flat threshold $0.1$** — explicitly empirical,
  called out in the code's own header as "our choices (not in the PDF)".
- **Curvature's extra $\sqrt{A/4\pi}$ normalisation on CV**, which is not in the textbook
  formula and makes a sphere of any size read $\mathrm{CV}\approx 1$.
- **Curvature's thin-wall `BACKFACE_COS = -0.5`** and the version-2 decision to drop far-skin
  neighbours rather than treat them as a crease.
- **DAD's 36 bins, $\tau = 20°$, soft binning, and length weighting.** The literature attests
  that dihedral-angle histograms work; none of it prescribes this parameterisation. Soft
  binning in particular came out of a measurement the project made itself (11% vector change
  on a rotated box under hard binning).
- **DAD's $\Lambda$ as a crease-length density** rather than an angle-deviation sum.
- **CRS-R's entire combined formulation** — three-axis radial histograms, the minimal-eigen-gap
  axis rule, the fixed $[0, 0.75]$ range, the 64/32/32 bin split. No single paper describes it;
  the sources substantiate the component ideas only.
- **CRS-A's entire combined formulation** — four radial bands, 256-bin azimuthal histograms, 32
  DC-normalised harmonics per band. Same situation.
- **PAF's "planar face" definition** (the $(0.25°, 20°)$ excluded band), the greedy family
  grouping, the 6-family cutoff, the per-family statistics, and the icosphere-entropy term $H$.
  The design PDF does not define "planar face" for STL triangles at all.
- **MTS's 16-ray 1+5+10 cone pattern, the $\pm1\sigma$-trimmed median, the fixed $[-3, 0]$ log
  range, and the eight scalar summaries.** The SDF literature motivates a cone with outlier
  rejection; these specific numbers are the project's.
- **T1's open-component tolerance $10^{-9}A^{3/2}$**, the `log1p` compression of total genus,
  and the version-2 own-centroid cavity sign test.
- **Pairing A3 and D3 into one 64-dim block with one shared weight.** Osada et al. and most
  follow-up work keep them separate. No source was found discussing this combination.
- **Appending skewness specifically to D4** (as opposed to kurtosis or variance). Wei et al.
  support adding higher moments in general; nothing validates this particular choice.
- **SHPS keeping odd degrees.** This is the project's reading of an internal contradiction in
  its own design PDF (prose says even only, formula and stated length say all). A real fork,
  not a hypothetical.
- **The $n = 2\times10^4$ sample count, $S = 2\times10^5$ tuple counts, and 32-bin default**
  throughout. These are the design PDF's values, not any cited paper's.

### Discrepancies this report corrected against the code

For the record, and because the next person to read the research notes will hit the same
things. In every case below the **code** is what the report presents.

| Block | The notes said | The code does |
|---|---|---|
| **Triangle** | histograms the un-square-rooted area $\hat A$, a departure from Osada's D3 | `a = np.sqrt(0.5*cross/D**2)` — it **does** take the square root, following Osada's D3 exactly, over $[0, \sqrt{\sqrt3/4}]$ |
| **NCF** | $g(m)$ is the **mean** dot product over the pairs in bin $m$ | divides by the **total** pair count $S$, not the bin count — a density-weighted correlation, matching `CLAUDE.md`'s formula |
| **DAD** | $\Lambda$ is a sum of $\lvert\pi-\theta_e\rvert$ | $\Lambda$ is the **total crease length** $/\sqrt A$; and $H$ sums over **all** edges, length-weighted |
| **Curvature** | $\mathrm{CV} = \sqrt{(\kappa_1^2+\kappa_2^2)/2}$ | includes an extra whole-mesh $\sqrt{A/4\pi}$, so a sphere of any size reads $\mathrm{CV}\approx1$ |
| **CRS-R** | one 128-bin histogram of distance to one PCA axis (largest or smallest eigenvector) | **three** histograms, 64 + 32 + 32, one per principal axis; axis chosen by **minimal gap between the other two eigenvalues**; fixed range $[0, 0.75]$ |
| **T1** | open-component tolerance uses the **component's** area $A_c^{1.5}$ | uses the **whole mesh's** area; and $g_c$ is clamped at $\max(0,\cdot)$ |
| **PHD** | height/sublevel-set filtration; $p_{\max}$ clamps the plotted persistence | filtration is **distance from the turning axis / $D_\varnothing$** (a widening cylinder); $w(p)=\min(1,p/p_{\max})$ is a capped linear **weight**, persistence itself is not clamped; grid is $5\times5$; the two scalars are a 0.02-thresholded loop count and total persistence |
| **CRS-A** | 128 Fourier harmonics of one angular histogram | **4 radial bands × 32 harmonics**, 256 angular bins per band, band edges from the part's own $\rho_{\max}$ |
| **PAF** | $c_l=(\lambda_1-\lambda_2)/\lambda_1$ etc. (Demantké form); $I_4$ breaks mirror invariance | trace-normalised Westin form $c_l = L_1-L_2$, $c_p = 2(L_2-L_3)$, $c_s = 3L_3$; $I_4=\lVert T_4\rVert_F^2 = \sum_{s,t}w_sw_t(\hat n_s\!\cdot\!\hat n_t)^4$ is **exactly** mirror-invariant; the "(H ≈)" flag belongs to the **entropy $H$**, and the approximation is in **rotation**, not mirror |
| **MTS** | the 16-ray cone is aimed at the centroid; plain median | cone axis is the **inward normal**; the centroid direction only sets the rings' azimuthal phase; aggregation is a **$\pm1\sigma$-trimmed** median; mirror invariance is **exact**, since the ring azimuths are symmetric about $t$ |

The two flagged in the original brief (DAD's $\Lambda$ and Curvature's $\mathrm{CV}$) are
confirmed. The brief's own claims that **PAF and MTS are only approximately mirror-invariant**
are **not** supported by the code: PAF's approximation is in $H$ under rotation, and MTS is
exactly invariant. Those are the only two places where this report contradicts its own brief,
and it does so on the instruction to trust the code.

### What this means for anyone extending the pipeline

Three practical conclusions fall out of the above.

**First, the axis-selection rule is the highest-leverage single thing in the system.** It
decides 333 of 781 dimensions, and it is the only documented invariance failure. Replacing
`symmetry_axis()`'s PCA-gap heuristic with a fitted revolution axis — or, for PHD alone,
switching the filtration from axis distance to centroid distance — would remove the caveat
from a plurality of the vector. That is a bigger win than any amount of bin tuning.

**Second, the partition discipline between DAD and Curvature is worth imitating, not just
preserving.** It is the only place in the pipeline where two blocks explicitly agree on who
owns which geometry. SHPS and PAF, by contrast, happily measure the same normal distribution
twice with no coordination, and D1 and D2 share a sample pool with correlated noise. A second
pass at the pipeline could profitably ask, for each pair of blocks, "who owns this signal?"

**Third, the project-own parameters deserve an ablation, and the literature-attested ones do
not.** Twenty-odd numbers in this document were chosen by this project without a paper behind
them. Most are probably fine. But PHD's grid ranges, Curvature's log range, and CRS-A's band
count are all choices that could plausibly be wrong by a factor of two for a given dataset, and
every one of them is a single line in `config.toml`. Tuning them on **retrieval performance**
is legitimate; tuning them on **class labels** is not, and `CLAUDE.md` is explicit that labels
are for evaluation only.

---

## Consolidated bibliography

Grouped by descriptor, in chapter order. Entries that serve more than one descriptor are
listed under each, with a cross-reference. All links were verified as free-PDF, ScienceDirect
record, ResearchGate, or open-access by the researchers who assembled the notes; the two access
caveats found are noted inline.

### 1. D1 — radial distance

1. Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2001). "Matching 3D Models with Shape
   Distributions." *Proc. Shape Modeling International 2001*.
   [cs.princeton.edu/~funk/smi01.pdf](https://www.cs.princeton.edu/~funk/smi01.pdf)
2. Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2002). "Shape Distributions."
   *ACM Transactions on Graphics*, 21(4), 807–832.
   [cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf](https://www.cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf)
3. Li, B., Lu, Y., Godil, A., et al. (2013). "SHREC'13 Track: Large Scale Sketch-Based 3D Shape
   Retrieval." *Eurographics Workshop on 3D Object Retrieval 2013*.
   [tsapps.nist.gov/publication/get_pdf.cfm?pub_id=913607](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=913607)

### 2. D2 — pairwise distance

4. Osada et al. (2001) — see entry 1.
5. Cheng, H.-C., et al. (2011). "Shape similarity measurement for 3D mechanical part using D2
   shape distribution and negative feature decomposition." *Computer-Aided Design*, 43(3).
   [ResearchGate](https://www.researchgate.net/publication/220594182_Shape_similarity_measurement_for_3D_mechanical_part_using_D2_shape_distribution_and_negative_feature_decomposition)
   · [ScienceDirect record](https://www.sciencedirect.com/science/article/abs/pii/S0166361510001296)
6. Li, Haisheng, et al. (2014). "An Area Weighted Surface Sampling Method for 3D Model
   Retrieval."
   [ResearchGate](https://www.researchgate.net/publication/288772730_An_Area_Weighted_Surface_Sampling_Method_for_3D_Model_Retrieval)

### 3. Triangle — A3 / D3

7. Osada et al. (2001 / 2002) — see entries 1 and 2.
8. Tangelder, J.W.H., Veltkamp, R.C. (2004 / 2008). "A Survey of Content Based 3D Shape
   Retrieval Methods." *SMI 2004*; *Multimedia Tools and Applications* 39(3), 441–471.
   [cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf](https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf)
   *(also cited for CRS-R and T1)*
9. Zou, K.S., et al. (2011). "3D model retrieval approach by using fuzzy shape distributions."
   *Scientific Research and Essays* (open access).
   [academicjournals.org](https://academicjournals.org/journal/SRE/article-full-text-pdf/0AEE97839261)

### 4. D4 — tetrahedron volume

10. Osada et al. (2001 / 2002) — see entries 1 and 2.
11. Blomley, R., Weinmann, M., Leitloff, J., Jutzi, B. (2014). "Shape distribution features for
    point cloud analysis — a geometric histogram approach on multiple scales."
    *ISPRS Annals*, II-3, 9–16 (open access).
    [isprs-annals.copernicus.org/articles/II-3/9/2014/](https://isprs-annals.copernicus.org/articles/II-3/9/2014/)
12. Wei, L., et al. (2006). "3D Shape Similarity Comparison Using Multi-level Spherical
    Moments." *Computer-Aided Design & Applications*, 3(1–4), 307–314 (open access).
    [cad-journal.net](https://www.cad-journal.net/files/vol_3/CAD_3(1-4)_2006_307-314.pdf)

### 5. SHPS — spherical harmonic power spectrum

13. Kazhdan, M., Funkhouser, T., Rusinkiewicz, S. (2003). "Rotation Invariant Spherical
    Harmonic Representation of 3D Shape Descriptors." *Eurographics Symposium on Geometry
    Processing 2003*.
    [cs.jhu.edu/~misha/MyPapers/SGP03.pdf](https://www.cs.jhu.edu/~misha/MyPapers/SGP03.pdf)
    · [project page](https://gfx.cs.princeton.edu/pubs/kazhdan_2003_ris/index.php)
14. Saupe, D., Vranić, D. V. (2001). "3D Model Retrieval with Spherical Harmonics and
    Moments." *Pattern Recognition — Proc. DAGM 2001*, 392–397.
    [uni-leipzig.de](http://www.informatik.uni-leipzig.de/~vranic/my_papers/sv-dagm2001.pdf)
    · [Springer open PDF](https://link.springer.com/content/pdf/10.1007/3-540-45404-7_52.pdf)
15. Funkhouser, T., Min, P., Kazhdan, M., Chen, J., Halderman, A., Dobkin, D., Jacobs, D.
    (2003). "A Search Engine for 3D Models." *ACM TOG*, 22(1), 83–105.
    [cs.princeton.edu/~funk/tog03.pdf](https://www.cs.princeton.edu/~funk/tog03.pdf)

### 6. NCF — normal correlation function

16. Jiang, L. (2015). "3D Shape Retrieval Method based on Normal-Angle Histogram."
    *Applied Mathematics & Information Sciences*, 9(2), 1017–1025 (open access).
    [naturalspublishing.com](https://www.naturalspublishing.com/files/published/13pjk92zk2ri52.pdf)
17. Osada et al. (2002) — see entry 2.
18. Johnson, A. E., Hebert, M. (1999). "Using Spin Images for Efficient Object Recognition in
    Cluttered 3D Scenes." *IEEE TPAMI*, 21(5), 433–449.
    [cs.jhu.edu/~misha/Papers/Johnson99.pdf](https://www.cs.jhu.edu/~misha/Papers/Johnson99.pdf)

### 7. LBE — Laplace–Beltrami spectrum

19. Reuter, M., Wolter, F.-E., Peinecke, N. (2006). "Laplace–Beltrami spectra as 'Shape-DNA'
    of surfaces and solids." *Computer-Aided Design*, 38(4), 342–366.
    [ScienceDirect record](https://www.sciencedirect.com/science/article/abs/pii/S0010448505001867)
    · [free PDF, Stanford mirror](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf)
    · [USC mirror](https://dornsife.usc.edu/sergey-lototsky/wp-content/uploads/sites/211/2025/08/Laplace-Beltrami-1.pdf)
20. Reuter, M., Wolter, F.-E., Shenton, M., Niethammer, M. (2009). "Laplace–Beltrami
    eigenvalues and topological features of eigenfunctions for statistical shape analysis."
    *Computer-Aided Design*, 41(10), 739–755.
    [ResearchGate](https://www.researchgate.net/publication/223933853_Laplace-Beltrami_Eigenvalues_and_Topological_Features_of_Eigenfunctions_for_Statistical_Shape_Analysis)
    · [Harvard DASH](https://dash.harvard.edu/bitstreams/7312037d-ecbb-6bd4-e053-0100007fdf3b/download)
21. Reuter, M., Wolter, F.-E., Peinecke, N. (2005). "Laplace-spectra as fingerprints for shape
    matching." *Proc. ACM Symposium on Solid and Physical Modeling (SPM '05)*, 101–106.
    [JHU mirror](https://www.cs.jhu.edu/~misha/Fall07/Papers/Reuter05.pdf)
    · [Hannover Welfenlab](http://www.gdv.uni-hannover.de/fileadmin/forschung/publikationen/shapematching.pdf)

### 8. DAD — dihedral angle distribution

22. Li, H.S., Sun, L., Wu, X.Q., Cai, Q., Du, J.P. (2017). "Non-rigid 3D shape retrieval based
    on inner dihedral angle histogram." *Journal of Computer-Aided Design & Computer Graphics*.
    [jcad.cn article page](https://www.jcad.cn/en/article/id/59d1932e-c0dc-4870-b010-91947bd7650f)
    · reference verified via [a citing paper on ResearchGate](https://www.researchgate.net/publication/339093428_Research_on_3D_CAD_Model_Retrieval_Algorithm_Based_on_Global_and_Local_Similarity).
    **Access caveat:** the publisher page returned a bot/CAPTCHA wall to automated fetch, so the
    free-PDF status rests on the journal's open-access policy plus the secondary confirmation.
23. Zakani, F.R., Bouksim, M., Arhid, K., Gadi, T., et al. (2026). "A New Approach for 3D Shape
    Retrieval Based on an Explainable Boosting Classifier." *IJACSA* (open access),
    DOI 10.14569/IJACSA.2026.0170549.
    [free full-text PDF](https://www.researchgate.net/publication/406082577_A_New_Approach_for_3D_Shape_Retrieval_Based_on_an_Explainable_Boosting_Classifier/fulltext/6a22fd696824f455fa58538a/A-New-Approach-for-3D-Shape-Retrieval-Based-on-an-Explainable-Boosting-Classifier.pdf)
24. Fu, R., Zhang, Y., Yang, J., Sun, J., Zhang, F., Lai, Y.-K., Gao, L. (2024). "ROSA-Net:
    Rotation-Robust Structure-Aware Network for Fine-grained 3D Shape Retrieval."
    [Cardiff ORCA open-access PDF](https://orca.cardiff.ac.uk/id/eprint/169482/1/ROSA-Net.pdf)

### 9. Curvature — shape index and curvedness

25. Koenderink, J.J., van Doorn, A.J. (1992). "Surface shape and curvature scales."
    *Image and Vision Computing*, 10(8), 557–564.
    [ScienceDirect](https://www.sciencedirect.com/science/article/pii/026288569290076F)
    · [free full PDF](https://forums.fast.ai/uploads/default/original/2X/a/a4ef2b9b5d71c83ff887680800b0b58feae42d35.pdf)
    · [Semantic Scholar metadata](https://www.semanticscholar.org/paper/Surface-shape-and-curvature-scales-Koenderink-Doorn/a4ef2b9b5d71c83ff887680800b0b58feae42d35)
26. Tang, S., Godil, A. (2012). "An evaluation of local shape descriptors for 3D shape
    retrieval." *Proc. SPIE* 8290. [arXiv:1202.2368](https://arxiv.org/pdf/1202.2368)
27. Matsuyama, K., Shimizu, T., Kato, T. (2023). "Systematic Classification of Curvature and
    Feature Descriptor of 3D Shape and Its Application to 'Complexity' Quantification
    Methods." *Entropy*, 25(4), 624 (open access).
    [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10137503/)
    **Scope caveat:** surveys curvature *definitions*; it was not independently checked for
    whether it compares quadric-fit versus normal-cycle versus cubic-fit *estimators*.

### 10. CRS-R — ring / radial profile

28. Ankerst, M., Kastenmüller, G., Kriegel, H.-P., Seidl, T. (1999). "3D Shape Histograms for
    Similarity Search and Classification in Spatial Databases." *SSD '99*, LNCS 1651, 207–226.
    [cs.jhu.edu/~misha/Papers/Ankerst99.pdf](https://www.cs.jhu.edu/~misha/Papers/Ankerst99.pdf)
    · [Princeton mirror](https://www.cs.princeton.edu/courses/archive/fall09/cos429/papers/ankerst.pdf)
    *(also cited for CRS-A)*
29. Tangelder & Veltkamp (2008) — see entry 8. §2.8 is the source for the principal-axis
    degeneracy caveat.
30. Burić, M., Pernot, J.-P., et al. (2023). "A Framework for Detection of Exact Global and
    Partial Symmetry in 3D CAD Models." *Symmetry* (MDPI), 15(5), 1058 (open access).
    [mdpi.com/2073-8994/15/5/1058](https://www.mdpi.com/2073-8994/15/5/1058)

### 11. T1 — genus and topology

31. Tangelder & Veltkamp (2004 / 2008) — see entry 8. Source of the claim that hole count
    matters more than small geometric differences for CAD retrieval.
32. Symonova, O., Dao, M.-S., de Amicis, R., Ucelli, G. (2006). "Topological Descriptor for CAD
    Model with Inner Cavities." *Proc. Fourth Eurographics Italian Chapter Conference*.
    [ResearchGate](https://www.researchgate.net/publication/221210462_Topological_Descriptor_for_CAD_Model_with_Inner_Cavities)
33. Biasotti, S., Giorgi, D., Spagnuolo, M., Falcidieno, B. (2008). "Reeb Graphs for Shape
    Analysis and Applications." *Theoretical Computer Science*, 392(1–3), 5–22.
    [ResearchGate](https://www.researchgate.net/publication/220148370_Reeb_graphs_for_shape_analysis_and_applications)

### 12. PHD — persistent homology

34. Adams, H., Chepushtanova, S., Emerson, T., Hanson, E., Kirby, M., Motta, F., Neville, R.,
    Peterson, C., Shipman, P., Ziegelmeier, L. (2017). "Persistence Images: A Stable Vector
    Representation of Persistent Homology." *JMLR*, 18(8), 1–35.
    [jmlr.csail.mit.edu](https://jmlr.csail.mit.edu/papers/volume18/16-337/16-337.pdf)
    · [landing page](https://jmlr.org/papers/v18/16-337.html)
    · [arXiv:1507.06217](https://arxiv.org/abs/1507.06217)
35. Cohen-Steiner, D., Edelsbrunner, H., Harer, J. (2009). "Extending Persistence Using
    Poincaré and Lefschetz Duality." *Foundations of Computational Mathematics*, 9(1), 79–103.
    [free PDF](https://webhomes.maths.ed.ac.uk/~v1ranick/papers/edelcseh.pdf)
    · [ResearchGate](https://www.researchgate.net/publication/226382543_Extending_Persistence_Using_Poincare_and_Lefschetz_Duality)
36. Di Fabio, B., Landi, C. "Persistent Homology and Partial Similarity of Shapes."
    (Published version: "A Mayer–Vietoris Formula for Persistent Homology with an Application
    to Shape Recognition in the Presence of Occlusions," *FoCM* 11(5), 2011.)
    [AMS Acta, Univ. of Bologna](http://amsacta.unibo.it/2973/1/DiFabio_Landi_AMS_CTIC2010.pdf)

### 13. CRS-A — angular spectrum

37. Zhang, D., Lu, G. (2002). "A Comparative Study on Shape Retrieval Using Fourier Descriptors
    with Different Shape Signatures." Monash University conference paper.
    [free PDF](https://cis.temple.edu/~lakaemper/courses/cis595_2004/papers/fourierShape.pdf)
    · [mirror](https://www.academia.edu/29296988/A_Comparative_Study_on_Shape_Retrieval_Using_Fourier_Descriptors_with_Different_Shape_Signatures)
    **Venue caveat:** the exact proceedings could not be fully confirmed; several closely
    related Zhang/Lu papers exist from the same group and year.
38. Lee, S., Collins, R. T., Liu, Y. (2008). "Rotation Symmetry Group Detection via Frequency
    Analysis of Frieze-Expansions." *IEEE CVPR 2008*, 1–8.
    [free PDF](https://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/IEEE_CVPR_2008/data/papers/491.pdf)
    · [CMU landing page](https://publications.ri.cmu.edu/rotation-symmetry-group-detection-via-frequency-analysis-of-frieze-expansions)
39. Ankerst et al. (1999) — see entry 28. The sector histogram is CRS-A's direct geometric
    precursor.

### 14. PAF — planar families

40. Demantké, J., Mallet, C., David, N., Vallet, B. (2011). "Dimensionality Based Scale
    Selection in 3D Lidar Point Clouds." *ISPRS Archives*, XXXVIII-5/W12, 97–102 (CC BY 3.0).
    [free PDF](https://isprs-archives.copernicus.org/articles/XXXVIII-5-W12/97/2011/isprsarchives-XXXVIII-5-W12-97-2011.pdf)
    · [landing page](https://isprs-archives.copernicus.org/articles/XXXVIII-5-W12/97/)
    **Substitution noted:** cited in place of the "West & Webb" paper named in the original
    brief, which the researchers could not locate; flagged rather than silently swapped.
41. Le, T., Duan, Y. (2017). "A Primitive-Based 3D Segmentation Algorithm for Mechanical CAD
    Models." *Computer Aided Geometric Design*, 52–53, 231–245.
    [author-hosted free PDF](https://duanye.org/wp-content/uploads/2023/03/CAGD-2017-compressed.pdf)
42. Leng, K., Yang, Q. (2012). "Fabric Tensor Characterization of Tensor-Valued Directional
    Data: Solution, Accuracy, and Symmetrization." *Journal of Applied Mathematics*, 2012,
    Article 516060 (open access, CC BY 3.0).
    [free PDF](https://onlinelibrary.wiley.com/doi/epdf/10.1155/2012/516060)

### 15. MTS — wall thickness

43. Inui, M., Umezu, N., Wakasaki, K., Sato, S. (2015). "Thickness and clearance visualization
    based on distance field of 3D objects." *Journal of Computational Design and Engineering*,
    2(3), 183–191 (open access, CC BY-NC-ND).
    [free PDF](https://academic.oup.com/jcde/article-pdf/2/3/183/33133176/j.jcde.2015.04.001.pdf)
    · [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S228843001500038X)
44. Shapira, L., Shamir, A., Cohen-Or, D. (2008). "Consistent Mesh Partitioning and
    Skeletonisation Using the Shape Diameter Function." *The Visual Computer*, 24(4), 249–259.
    [free PDF](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Shapira08.pdf)
    · [ResearchGate](https://www.researchgate.net/publication/220068028_Consistent_mesh_partitioning_and_skeletonisation_using_the_shape_diameter_function)
45. Gal, R., Cohen-Or, D. (2006). "Salient Geometric Features for Partial Shape Matching and
    Similarity." *ACM Transactions on Graphics*, 25(1), 130–150.
    [free PDF](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Gal06.pdf)
    · [ResearchGate](https://www.researchgate.net/publication/220184150_Salient_Geometric_Features_for_Partial_Shape_Matching_and_Similarity)

### Classical background referenced in passing, not counted among the 45

- **Kac, M. (1966).** "Can One Hear the Shape of a Drum?" — the question LBE descends from,
  cited inside Reuter et al. (entry 19).
- **Weyl, H. (1911/1912).** Asymptotic eigenvalue growth — the source of LBE's $4\pi k/A$
  normalisation, derived in Reuter et al. (entry 19).
- **Horn, B. (1984).** Extended Gaussian Image — the spherical function SHPS expands, listed
  in Kazhdan et al.'s related work (entry 13).
- **Kanatani, K. (1984).** "Distribution of Directional Data and Fabric Tensors" — the origin
  of the fabric-tensor literature PAF's $I_4$ draws on, cited inside Leng & Yang (entry 42).
- **Pinkall & Polthier; Meyer et al.** — the cotangent-Laplacian discretisation listed as an
  alternative to LBE's intrinsic-Delaunay scheme.
- **Cohen-Steiner & Morvan** — the normal-cycle curvature estimator listed as an alternative
  to Curvature's quadric fit.
- **Sun, Ovsjanikov & Guibas (2009); Aubry et al. (2011)** — the Heat Kernel and Wave Kernel
  Signature families, mentioned as the per-point branch of LBE's spectral lineage.
  **Not independently verified by the researchers; treat as background context only.**
- **Ohbuchi et al.** — the Absolute Angle-Distance histogram, described via Tangelder &
  Veltkamp's survey (entry 8), not fetched directly.
- **Sfikas & Theoharis** — reflective-symmetry-refined pose normalisation, listed as an
  alternative axis rule for CRS-R/CRS-A.

---

*End of reference. 15 chapters, 781 dimensions, 45 primary sources. Every formula in this
document was verified against `src/descriptors/*.py` as it stood on 2026-11-24; the dimension
counts, bin counts, parameter defaults and normalisation factors come from the code and
`src/config.toml`, not from paraphrase.*
