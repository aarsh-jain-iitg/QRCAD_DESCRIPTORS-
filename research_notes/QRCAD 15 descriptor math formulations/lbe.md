# LBE — Laplace–Beltrami Spectrum ("Shape-DNA")

QRCAD computes this descriptor in `src/descriptors/lbe_laplace_beltrami.py`: dim 30,
no histogram dims, compared by plain L2/Euclidean distance. It solves the generalized
eigenvalue problem `L φ_k = λ_k M φ_k` on the mesh surface (M = barycentric lumped
mass matrix on an intrinsic-Delaunay triangulation, via the `robust_laplacian`
library), takes the first ~30 nonzero eigenvalues, and encodes each as
`log(λ_k · A / (4π·k))`, where `A` is total surface area. Meshes under 1000 vertices
are midpoint-subdivided first.

## 1. Why the formula was chosen

### Takeaway
The Laplace–Beltrami (LB) spectrum is literally the set of resonant frequencies at
which a shape would "ring" if it could vibrate like a drum membrane — a surface
generalization of Mark Kac's 1966 question "Can one hear the shape of a drum?". It is
chosen for retrieval because it is a provable **isometry invariant** (unaffected by
how the surface is bent, only by distances measured along it), so it solves the
retrieval problem of matching shapes that are the same object in different poses,
articulations, or parameterizations — including deformable/bent instances that
*extrinsic* (embedding-space) descriptors would score as dissimilar.

### Cited Findings
- The foundational question — whether a membrane's shape can be reconstructed purely
  from the set of frequencies at which it vibrates — was posed by Kac in "Can One
  Hear the Shape of a Drum?" (1966), itself built on the 1911/1912 asymptotic
  eigenvalue-growth results of Hermann Weyl; Reuter et al. cite this directly as the
  origin of the spectral approach — ["Everything started with the following result by
  Weyl [...] Theorem 1 (Weyl — Asymptotic growth of eigenvalues)"](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf) and explicitly frame
  their method around "'Can one hear the shape of a drum?'" in their related-work
  discussion (same source, line ~507).
- Reuter, Wolter & Peinecke define the method precisely as extracting "'Shape-DNA', a
  numerical fingerprint or signature, of any 2d or 3d manifold (surface or solid) by
  taking the eigenvalues ... of the Laplace–Beltrami operator," and state "since the
  spectrum is an isometry invariant, it is independent of the object's representation
  including size and spatial position" — [Reuter, Wolter & Peinecke, 2006, abstract](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf).
- They list the properties a good shape fingerprint should have: invariance under
  isometry (so congruent/isometric shapes get the same fingerprint), scale-invariance
  (optional), compactness, and fast comparability — directly motivating why the raw
  eigenvalue list, rather than a pointwise geometric embedding, is the retrieval key
  (same source, section on "desired properties" of a fingerprint).
- The "Shape-DNA" name is chosen deliberately to echo real DNA fingerprinting:
  "The fingerprint proposed here consists of a family of nonnegative numbers (the
  eigenvalues) that can be compared ... we call it 'Shape-DNA'" — but the paper notes
  an important caveat: unlike real DNA, two different (non-isometric) shapes can in
  rare, mathematically constructed cases share an identical spectrum ("isospectral
  but non-isometric" objects), analogous to non-identical twins sharing one DNA
  signature in the paper's own analogy — [same source, §2.2 Isospectrality](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf).
- The companion 2005 conference paper frames the same operator explicitly as a
  retrieval/matching tool: "Laplace-Spectra as Fingerprints for Shape Matching" —
  [Reuter, Wolter & Peinecke, SPM '05, 2005](https://www.cs.jhu.edu/~misha/Fall07/Papers/Reuter05.pdf).
- The follow-up 2009 CAD paper extends the idea for statistical shape analysis in
  medical imaging, explicitly motivated by needing a representation that is stable
  under the natural pose/bending variation of anatomical structures (e.g. brain
  substructures), i.e., an intrinsic rather than extrinsic signature —
  [Reuter, Wolter, Shenton & Niethammer, 2009, abstract](https://www.researchgate.net/publication/223933853_Laplace-Beltrami_Eigenvalues_and_Topological_Features_of_Eigenfunctions_for_Statistical_Shape_Analysis).

### Inferences
- The reason LBE is useful for retrieval *despite* being intrinsic (surface-only) is
  precisely that intrinsic-ness is the point: QRCAD's other 14 descriptors are mostly
  extrinsic point/geometry statistics in the embedding space (distances, angles,
  curvature, etc.), which change under non-rigid deformation; LBE instead stays fixed
  under any deformation that does not stretch or tear the surface (bending,
  re-posing, articulation), giving the fused vector a component that is robust to
  exactly the kind of variation the other descriptors are sensitive to.
- Because the spectrum is derived from an eigenvalue problem (not from sampled
  points), it requires no alignment, no canonical pose, and no choice of basis
  points — translation/rotation/reflection invariance falls out of the mathematics
  "for free" rather than needing explicit PCA-alignment preprocessing (see §4 below).

### Gaps
- None significant for this question; the drum/vibration framing, the retrieval
  motivation, and the "Shape-DNA" naming rationale are all explicitly stated in the
  primary sources.

## 2. Sources

### Takeaway
Three freely downloadable papers cover the method end to end: the primary CAD 2006
paper defining Shape-DNA, the 2009 CAD follow-up adding topological eigenfunction
features for statistical shape analysis, and the original 2005 conference paper that
introduced Laplace spectra as shape-matching fingerprints.

### Cited Findings
1. **Primary source** — Reuter, M., Wolter, F.-E., & Peinecke, N. (2006). "Laplace–
   Beltrami spectra as 'Shape-DNA' of surfaces and solids." *Computer-Aided Design*,
   38(4), 342–366.
   - ScienceDirect (publisher, abstract/paywalled): https://www.sciencedirect.com/science/article/abs/pii/S0010448505001867
   - Free PDF mirror (Stanford University course page): https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf
   - Additional free mirror (USC, Dornsife): https://dornsife.usc.edu/sergey-lototsky/wp-content/uploads/sites/211/2025/08/Laplace-Beltrami-1.pdf
   - Verified via [search results and direct fetch of the Stanford mirror](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf).

2. **Second source** — Reuter, M., Wolter, F.-E., Shenton, M., & Niethammer, M.
   (2009). "Laplace–Beltrami eigenvalues and topological features of eigenfunctions
   for statistical shape analysis." *Computer-Aided Design*, 41(10), 739–755.
   - Free PDF (ResearchGate): https://www.researchgate.net/publication/223933853_Laplace-Beltrami_Eigenvalues_and_Topological_Features_of_Eigenfunctions_for_Statistical_Shape_Analysis
   - Additional free mirror (Harvard DASH repository): https://dash.harvard.edu/bitstreams/7312037d-ecbb-6bd4-e053-0100007fdf3b/download

3. **Third source** — Reuter, M., Wolter, F.-E., & Peinecke, N. (2005). "Laplace-
   spectra as fingerprints for shape matching." In *Proceedings of the 2005 ACM
   Symposium on Solid and Physical Modeling* (SPM '05), 101–106.
   - Free PDF (Johns Hopkins University course mirror): https://www.cs.jhu.edu/~misha/Fall07/Papers/Reuter05.pdf
   - Additional free mirror (ResearchGate): https://www.researchgate.net/publication/221115563_Laplace-spectra_as_fingerprints_for_shape_matching
   - Also hosted on the authors' own institutional page (University of Hannover,
     Welfenlab): http://www.gdv.uni-hannover.de/fileadmin/forschung/publikationen/shapematching.pdf

### Inferences
- All three are by the same core author group (Reuter, with Wolter as a constant
  co-author), forming a coherent three-paper arc: method introduction (2005) →
  full journal treatment with proofs, FEM details, isospectrality discussion (2006,
  primary) → extension to eigenfunction topology for medical/statistical shape
  analysis (2009).

### Gaps
- None. All three requested sources were located with working free-PDF links from
  qualifying hosts (ResearchGate, university course/lab pages); none required a
  paywall.

## 3. What can be changed — design-space menu

### Takeaway
Nearly every stage of the LBE pipeline — Laplacian discretization, mass-matrix
scheme, eigenvalue count, scale-normalization formula, and whether to use eigenvalues
alone vs. eigenfunction-derived signatures — is a documented design choice in the
literature, not a fixed mathematical necessity.

### Cited Findings
- **Mass-matrix discretization.** QRCAD uses a *lumped* (diagonal) mass matrix on an
  *intrinsic Delaunay* triangulation via `robust_laplacian` (per CLAUDE.md). The
  primary paper's own numerical method instead builds a full FEM stiffness/mass pair
  from linear, quadratic, or cubic finite-element basis functions on the original
  (non-intrinsic) triangulation: "As form functions for the Finite Element Method, we
  used linear, quadratic and cubic polynomials defined on triangular elements...the
  first part creates a discrete generalized eigenvalue problem `Ax=λBx` with two large
  and sparse symmetric positive (semi-)definite matrices A and B" —
  [Reuter, Wolter & Peinecke, 2006, §3](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf). This is a genuinely different discretization family
  from the lumped/intrinsic-Delaunay scheme QRCAD uses.
- **Alternative classic discretization: cotangent weights + mixed Voronoi area.**
  The widely used "cotangent Laplacian" discretization (Pinkall & Polthier; Meyer et
  al.) builds the Laplacian from per-edge cotangent weights and a per-vertex mixed
  Voronoi-cell area as the (diagonal) mass matrix — a different, non-intrinsic
  alternative to both the FEM scheme above and to the intrinsic-Delaunay/lumped
  scheme QRCAD uses; QRCAD's own CLAUDE.md flags that this specific implementation
  choice (lumped mass on intrinsic Delaunay, via `robust_laplacian`) is itself a
  documented decision, not the only option.
- **Number of eigenvalues retained.** QRCAD keeps ~30 nonzero eigenvalues. The
  primary paper computes "pre-calculated results" for far larger quantities (its own
  text references wanting "100 or even 1000" eigenvalues in some contexts) —
  [Reuter, Wolter & Peinecke, 2006, §4](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf) — showing the eigenvalue count is a tunable
  trade-off between descriptor length/discriminative power and numerical reliability
  of the higher modes (higher eigenvalues need finer meshes/more FEM elements to
  converge accurately).
- **Scale-normalization scheme.** QRCAD's `log(λ_k·A/(4π·k))` uses Weyl's asymptotic
  law to flatten the expected growth trend before taking logs. The primary paper
  independently derives and uses the same Weyl-law-based normalization for comparing
  spectra of different sizes, noting "the slope of the fitting line is a rough
  approximation to `4π/A`" — [Reuter, Wolter & Peinecke, 2006, §6](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf) — but other
  normalizations are possible in principle: dividing every eigenvalue by the first
  nonzero eigenvalue λ_1 (relative spectrum, scale-invariant without needing the
  area), rescaling the mesh to unit area/volume before solving (so λ_k values are
  already comparable without a post-hoc division), or omitting the log transform and
  comparing raw normalized ratios.
- **Eigenvalues-only vs. eigenvalues-plus-eigenfunction-topology.** The 2009 follow-up
  paper explicitly extends the pure-eigenvalue Shape-DNA by also encoding topological
  features of the eigenfunctions themselves (e.g., nodal domain structure) for extra
  discriminative power in statistical shape analysis — title: "Laplace–Beltrami
  Eigenvalues **and Topological Features of Eigenfunctions** for Statistical Shape
  Analysis" — [Reuter, Wolter, Shenton & Niethammer, 2009](https://www.researchgate.net/publication/223933853_Laplace-Beltrami_Eigenvalues_and_Topological_Features_of_Eigenfunctions_for_Statistical_Shape_Analysis). This is a strictly
  richer alternative to QRCAD's eigenvalues-only vector.
- **Heat/Wave Kernel Signature variants.** The broader shape-retrieval literature
  built on the same LB eigendecomposition (eigenvalues *and* eigenfunctions) uses the
  full spectrum to construct per-point multiscale signatures instead of one global
  eigenvalue vector — the Heat Kernel Signature family and related constructions are
  referenced in this research area as descendants of the same spectral idea; QRCAD's
  LBE descriptor, by using only eigenvalues (not eigenfunctions) and only a single
  global vector (not per-vertex), sits at the simpler/more compact end of that
  broader design space.
- **Mesh refinement policy before solving.** QRCAD midpoint-subdivides meshes under
  1000 vertices to stabilize the spectrum (per CLAUDE.md); the primary paper instead
  documents an adaptive, non-uniform refinement scheme to keep FEM mesh growth
  manageable, noting plain uniform refinement would otherwise be too expensive:
  "the number of triangles ... raises exponentially with the steps of refinement
  ... it is therefore helpful to have a refinement method that provides more densely
  spaced refinement steps" — [Reuter, Wolter & Peinecke, 2006, §4](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf) — a different
  resolution-management strategy achieving a similar stabilization goal.
- **Boundary condition choice (surfaces with boundary).** The primary paper notes
  that, for objects with boundary, "generally the Dirichlet boundary condition" is
  used in their FEM computation — [Reuter, Wolter & Peinecke, 2006, §6](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf) — leaving
  Neumann boundary conditions as a documented alternative choice not taken.

### Inferences
- QRCAD's specific combination (lumped mass + intrinsic Delaunay + ~30 eigenvalues +
  Weyl-normalized log ratio + midpoint subdivision below 1000 vertices) is one
  self-consistent point in a design space whose other axes (FEM mass matrices,
  cotangent/Voronoi discretization, eigenfunction-topology features, HKS/WKS-style
  per-point signatures, λ_1-relative normalization, Neumann boundary conditions) are
  all independently documented in the cited literature as alternatives that trade
  numerical robustness, discriminative power, and computational cost differently.

### Gaps
- The exact HKS/WKS papers (Sun, Ovsjanikov & Guibas 2009; Aubry et al. 2011) were
  not independently fetched and verified in this pass — they are mentioned here only
  as a known adjacent branch of the same spectral-shape-descriptor literature, not as
  a sourced, quoted claim. Treat the HKS/WKS mention as background context rather
  than a cited finding.

## 4. How it works — pipeline breakdown

### Takeaway
The pipeline is: (a) treat the mesh as a discrete 2D Riemannian manifold; (b) solve a
generalized eigenvalue problem for the Laplace–Beltrami operator, whose eigenvalues
are resonant "frequencies" and eigenfunctions are "vibration modes"; (c) normalize
each eigenvalue by its expected Weyl-law growth and area to strip out scale and
index-dependence; (d) the result is translation/rotation/reflection invariant purely
because those transformations do not change intrinsic (along-the-surface) distances,
which is all the Laplace–Beltrami operator depends on.

### Cited Findings
- **Step 1 — the operator and what it represents physically.** The Laplace–Beltrami
  operator is the Laplacian generalized from flat space to a curved surface
  (manifold); mathematically it depends only on the *intrinsic* (geodesic) geometry
  of the surface, not on how the surface sits in 3D space: Reuter et al. state the
  spectrum is used "as an isometry invariant," explicitly because it is "independent
  of the object's representation including size and spatial position" once scaled
  — [Reuter, Wolter & Peinecke, 2006, abstract](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf).
- **Step 2 — the eigenvalue problem.** The paper's numerical formulation reduces to
  exactly the generalized eigenvalue problem QRCAD implements: "a discrete generalized
  eigenvalue problem `Ax=λBx` with two large and sparse symmetric positive
  (semi-)definite matrices A and B" — [Reuter, Wolter & Peinecke, 2006, §6](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf) — where A plays
  the role of the stiffness/Laplacian matrix L and B the role of the mass matrix M in
  QRCAD's `L φ_k = λ_k M φ_k`.
- **Step 3 — the drum analogy for what eigenvalues/eigenfunctions capture.** This
  generalized eigenvalue problem is the same mathematical structure as finding the
  resonant modes of a vibrating drum membrane; this connection is the historical
  origin of the whole method, traced in the paper back to Weyl's 1911/1912 results on
  the asymptotic growth of eigenvalues and Kac's 1966 "Can one hear the shape of a
  drum?" question — [Reuter, Wolter & Peinecke, 2006, §2, Theorem 1 and surrounding
  discussion](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf).
- **Step 4 — Weyl's law and the normalization.** Weyl's law states that for a
  2D manifold of area A, the eigenvalue index k and the eigenvalue λ_k grow together
  asymptotically such that λ_k ≈ 4πk/A for large k; the paper derives this explicitly:
  "the slope of the fitting line is a rough approximation to `4π/A`, where A is the
  area of the two-dimensional manifold (see 'Weyl's Law' equation (9))" —
  [Reuter, Wolter & Peinecke, 2006, §6](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf). QRCAD's normalization `log(λ_k·A/(4π·k))` divides
  each eigenvalue by exactly this expected-growth term (`4π·k/A`) before taking the
  log — making the sequence approximately flat/constant across k for a "typical"
  surface, so deviations between shapes (not deviations from the expected growth
  trend itself) dominate the signal, and comparable magnitudes appear at every index
  k rather than the raw values which grow roughly linearly in k.
- **Step 5 — scale invariance from the same normalization.** Because eigenvalues of
  the Laplace–Beltrami operator scale as the inverse of area under uniform scaling of
  the object (shrinking a shape raises its resonant frequencies, exactly as shrinking
  a drum raises its pitch), multiplying λ_k by A cancels that scale-dependence,
  yielding a dimensionless, scale-invariant quantity before the log is applied — this
  is the same area-based rescaling idea the paper uses to make spectra of differently
  sized objects comparable (same section as Step 4).
- **Step 6 — translation/rotation/reflection invariance "for free."** Both L and M are
  built entirely from intrinsic surface quantities (edge lengths, angles, triangle
  areas measured along the mesh) that do not change when the object is rigidly moved,
  rotated, or mirrored in 3D space — no step of the computation ever references
  absolute vertex coordinates relative to a fixed external frame, so these
  invariances require no explicit alignment or pose-normalization preprocessing. This
  follows directly from the operator's definition as an isometry invariant, as stated
  by the primary source (Step 1 citation above).

### Inferences
- The "approximately flattens" claim in step 4 is an asymptotic (large-k) statement;
  for the first few, smallest nonzero eigenvalues the actual λ_k will deviate more
  from the Weyl-law trend line than for higher k, so the normalized values at low k
  carry more "real shape" signal relative to their own expected baseline, while at
  moderate k the normalization is mainly correcting for the generic linear-in-k
  growth so that different shapes' deviations are comparable side by side.

### Gaps
- The exact rate/threshold at which Weyl's law "kicks in" for a typical QRCAD-sized
  mesh (how many eigenvalues until the asymptotic approximation is tight) is not
  quantified in the fetched excerpt of the primary paper beyond the qualitative
  "slope of the fitting line is a rough approximation."

## 5. Plain-language symbol glossary

### Takeaway
Every symbol in `log(λ_k · A / (4π·k))` and in `L φ_k = λ_k M φ_k` has a direct
physical "vibrating shape" interpretation; the main practical gotchas are mesh
quality (triangulation/noise sensitivity), needing enough vertices for a stable
spectrum, and ties/ordering ambiguity among eigenvalues on symmetric shapes.

### Cited Findings
- **L (Laplace–Beltrami operator / discrete stiffness matrix).** Full name: the
  Laplace–Beltrami operator, the curved-surface generalization of the ordinary
  Laplacian. Physically: it encodes how a quantity (like heat, or a vibration
  displacement) diffuses or oscillates *along* the surface at each point, using only
  distances measured along the surface. Changing it (e.g. to a different
  discretization like cotangent weights, per §3 above) changes exactly which
  discrete approximation of "how curved/connected the surface is locally" feeds the
  eigenvalue problem, which in turn can shift every λ_k slightly. Source for the
  underlying generalized-eigenvalue-problem structure: [Reuter, Wolter & Peinecke,
  2006, §6](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf).
- **M (mass matrix).** Full name: mass matrix (here, barycentric lumped mass matrix
  on an intrinsic-Delaunay triangulation). Physically: it encodes how much "material"
  (area/weight) is associated with each mesh vertex, analogous to how much physical
  mass each small patch of a real drum membrane has — heavier/larger patches vibrate
  more slowly. Changing the mass-matrix scheme (lumped vs. mixed Voronoi vs. full FEM,
  per §3) changes how that area-weighting is distributed across vertices, which can
  change both the numerical stability and the exact eigenvalues obtained.
- **φ_k (eigenfunctions / "vibration modes").** Full name: the k-th eigenfunction of
  the generalized eigenvalue problem. Physically: a specific pattern of how every
  point on the surface would move if the whole shape vibrated at its k-th resonant
  frequency — the direct surface analogue of the standing-wave patterns (nodes and
  antinodes) you'd see on a real vibrating drum membrane. QRCAD's LBE descriptor does
  not use φ_k values directly (only λ_k), but the 2009 follow-up paper shows that
  topological features of φ_k (e.g., how many separate regions it divides the surface
  into) carry additional, independent shape information — [Reuter, Wolter, Shenton &
  Niethammer, 2009](https://www.researchgate.net/publication/223933853_Laplace-Beltrami_Eigenvalues_and_Topological_Features_of_Eigenfunctions_for_Statistical_Shape_Analysis).
- **λ_k (eigenvalues / "resonant frequencies").** Full name: the k-th eigenvalue,
  ordered from smallest to largest (λ_0 = 0 trivially; QRCAD uses the first ~30
  *nonzero* ones). Physically: the resonant frequency (squared, up to constants) at
  which the shape would naturally vibrate in the pattern given by φ_k — low λ_k
  values correspond to slow, large-scale "whole shape" vibrations (like a drum's
  lowest, deepest tone), while high λ_k values correspond to fast, fine-grained
  vibrations sensitive to small local geometric detail. Changing how many λ_k are
  kept (fewer vs. more than ~30) trades coarse/robust shape summary for finer
  discriminative detail at the cost of needing a finer, noise-free mesh for the
  higher ones to be numerically trustworthy.
- **k (eigenvalue index).** Full name: the index/rank of the eigenvalue in increasing
  order. Physically: simply "which resonant mode, counted from the lowest tone up."
  It appears in the denominator of the normalization specifically to cancel the
  expected linear-in-k growth predicted by Weyl's law, so that index 1 and index 30
  are compared on a similar footing rather than index 30's naturally much larger raw
  value dominating a naive comparison.
- **A (surface area).** Full name: the total surface area of the mesh. Physically:
  "how big the drum is." It is multiplied into each λ_k specifically because
  eigenvalues shrink as 1/area under uniform scaling (a bigger drum has a deeper,
  lower pitch) — multiplying by A cancels that scale dependence so the normalized
  value no longer depends on whether the input mesh was measured in millimeters or
  meters. This is the same role A plays in the primary paper's own Weyl-law-based
  normalization — [Reuter, Wolter & Peinecke, 2006, §6](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf).
- **4π (constant from Weyl's law).** Full name: the constant appearing in the 2D
  Weyl asymptotic eigenvalue-growth law (λ_k ≈ 4πk/A for large k on a 2D surface).
  Physically: it is not a free/tunable parameter — it is a fixed geometric constant
  from the mathematics of how eigenvalues of 2D manifolds grow on average,
  independent of the particular shape's geometry. Source: [Reuter, Wolter & Peinecke,
  2006, §6, citing Weyl's original 1911/1912 theorems](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf).
- **log(...) (logarithm transform).** Physically: compresses the dynamic range of the
  normalized ratios and turns multiplicative deviations (e.g., "twice the expected
  frequency" vs. "half the expected frequency") into symmetric additive deviations,
  which is more convenient for the Euclidean/L2 distance QRCAD uses to compare LBE
  vectors between shapes.

### Gotchas / assumptions (plain language)
- **Mesh noise and triangulation sensitivity.** CLAUDE.md notes this descriptor is
  "sensitive at ~4e-4 to float32-level vertex noise (Delaunay ties)" — tiny numerical
  jitter in vertex positions can flip which edges the intrinsic-Delaunay
  triangulation picks, slightly perturbing the whole spectrum. This matches the
  general numerical-analysis caution in the primary paper that FEM/eigenvalue
  accuracy depends on mesh quality and refinement — [Reuter, Wolter & Peinecke, 2006,
  §4 "Convergence and accuracy"](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf).
- **Needing enough vertices.** QRCAD midpoint-subdivides any mesh with fewer than
  1000 vertices before solving, because too few vertices (too coarse a discretization)
  cannot resolve enough resonant modes accurately to fill a stable 30-eigenvalue
  vector — directly analogous to the primary paper's discussion of needing
  sufficiently refined meshes for FEM eigenvalue convergence (same section as above).
- **Numerical ties in eigenvalue ordering.** On shapes with exact or near-exact
  symmetry (e.g., a perfect sphere, cube, or other regular solid), multiple
  eigenfunctions can share the same (or nearly the same) eigenvalue; the eigensolver
  then has no principled way to order or orient these "tied" modes, meaning the
  specific numerical solver's internal tie-breaking can leak into the result — this
  is the same general phenomenon QRCAD's own CLAUDE.md documents for other
  axis-dependent descriptors (CRS-R, PHD, CRS-A) when the eigen-solver's choice leaks
  into isotropic cases.
- **A theoretical, not just practical, limitation: isospectral non-isometric shapes.**
  The primary paper explicitly demonstrates (citing prior isospectral-domain
  constructions) that in rare constructed cases, two genuinely *different* (non-
  isometric) shapes can have *exactly* the same Laplace spectrum — "we present two
  non-isometric but isospectral solids that cannot be distinguished by their
  spectra" — [Reuter, Wolter & Peinecke, 2006, abstract](https://graphics.stanford.edu/courses/cs468-08-fall/pdf/reuter.pdf). In practice such
  constructed counterexamples are extremely unlikely to occur among ordinary CAD
  parts, but it is a known theoretical ceiling on how uniquely identifying the
  spectrum can be.

### Inferences
- None beyond what is stated above; the glossary entries are direct restatements of
  the cited sources' own definitions and QRCAD's own documented formula.

### Gaps
- No additional gaps beyond those already noted in §3 and §4 (the HKS/WKS literature
  not independently verified, and the precise mesh-size threshold for Weyl's-law
  tightness not quantified in the fetched excerpt).
