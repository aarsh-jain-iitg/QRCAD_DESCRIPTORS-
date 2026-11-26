# PAF — Planar Families Descriptor (structure tensor of face normals)

Research notes for `src/descriptors/paf_planar_families.py` (config key `paf`, dim 31,
0 histogram dims, L2 metric, invariances "T R S M (H ≈)").

---

## 1. Why the formula was chosen

Mechanical / CAD parts are geometrically different from organic or freeform shapes in one
very specific way: **a large fraction of their surface area sits on a small number of flat
patches, and those patches face a small number of distinct directions.** A machined block,
a sheet-metal bracket, or a bolt head is mostly large, nearly-planar faces, oriented along
just 2–3 dominant directions (often close to orthogonal, because that is how milling,
stamping, and bolting work). A scanned organic shape, a cylinder, or a sphere does not have
this property — its surface normals sweep smoothly and densely over the whole unit sphere,
with no dominant clusters.

PAF is built to capture exactly this "faceted vs. smooth/curved" distinction, and it does so
with the same mathematical object used in two unrelated but structurally identical lines of
work:

- **Computer vision — the structure tensor / second-moment matrix.** In Harris-corner and
  Förstner-operator style feature detection, one collects the image gradient directions in a
  local window and builds the 2×2 (or, for surfaces, 3×3) outer-product sum of those
  gradients. The eigenvalues of that matrix tell you whether the local neighborhood has no
  structure (both eigenvalues small), an edge (one large, one small — gradients agree on one
  direction), or a corner (both large — gradients disagree). PAF applies the identical idea
  to *face normals instead of image gradients*: collect every triangle's unit normal,
  weighted by that triangle's area, into a 3×3 outer-product sum. The resulting tensor's
  eigenstructure answers the same kind of question at the level of the whole shape instead of
  a pixel window: do the normals agree on one direction (one dominant flat region, or a
  cylindrical/ridge-like surface), do they split between two directions (two main flat
  faces), or do they point every which way (round/organic)?
- **Point-cloud geomorphology / lidar classification — "dimensionality" features.** A
  separate but mathematically identical idea is standard in terrain and lidar point-cloud
  classification: build the 3×3 covariance (structure) matrix of the 3D *positions* of
  neighboring points, take its eigenvalues λ₁ ≥ λ₂ ≥ λ₃, and form the ratios
  c_l = (λ₁−λ₂)/λ₁, c_p = (λ₂−λ₃)/λ₁, c_s = λ₃/λ₁ to decide whether a local neighborhood of
  points is linear (a wire, a power line, a building edge), planar (a wall, a roof, the
  ground), or volumetric/scattered (foliage, noise). This is the "linearity / planarity /
  scattering" trio from Demantké et al. (2011) (and the closely related West & Webb line of
  work on point-cloud shape metrics). PAF reuses this exact eigenvalue-ratio machinery, but
  instead of running it on point *positions* it runs it on face *normal directions* weighted
  by face area — so a c_p close to 1 means "this shape is built from two dominant families of
  flat faces" rather than "this neighborhood of points lies in a plane."

So the "why" is a direct transplant: take a tool from image corner/edge detection and from
point-cloud terrain classification — the structure tensor plus its eigenvalue ratios — and
repoint it at the one quantity (area-weighted face-normal direction) that is most diagnostic
of "is this a faceted/mechanical shape or a smooth/organic one." The I4 fourth-order term is
added on top because the three eigenvalue ratios only describe *how spread out* the normals
are (1D vs 2D vs 3D), not *how that spread is arranged* — e.g., a cube (three mutually
perpendicular face pairs) and some other 3-cluster arrangement of flat faces can have very
similar eigenvalue ratios while looking completely different; a fourth-order moment is
sensitive to that finer angular arrangement in a way a second-order (eigenvalue) summary is
not.

## 2. Sources

All three are open access with a directly downloadable PDF (no paywall).

1. **Demantké, J., Mallet, C., David, N., Vallet, B. (2011).** "Dimensionality Based Scale
   Selection in 3D Lidar Point Clouds." *The International Archives of the Photogrammetry,
   Remote Sensing and Spatial Information Sciences*, Vol. XXXVIII-5/W12 (ISPRS Workshop Laser
   Scanning 2011), pp. 97–102. DOI: 10.5194/isprsarchives-XXXVIII-5-W12-97-2011. Published
   under Creative Commons Attribution 3.0.
   Free PDF: https://isprs-archives.copernicus.org/articles/XXXVIII-5-W12/97/2011/isprsarchives-XXXVIII-5-W12-97-2011.pdf
   Landing page: https://isprs-archives.copernicus.org/articles/XXXVIII-5-W12/97/
   — The paper that defines the linearity/planarity/scattering ("dimensionality") features as
   combinations of the eigenvalues of a local 3×3 structure tensor built from neighboring
   points, and uses them to decide whether a neighborhood is locally 1D, 2D, or 3D. PAF's
   c_l, c_p, c_s are the same eigenvalue-ratio construction, applied to face normals rather
   than point positions.

2. **Le, T., Duan, Y. (2017).** "A Primitive-Based 3D Segmentation Algorithm for Mechanical
   CAD Models." *Computer Aided Geometric Design*, Vol. 52–53, pp. 231–245. Available online
   24 February 2017, © Elsevier.
   Free PDF (author-hosted): https://duanye.org/wp-content/uploads/2023/03/CAGD-2017-compressed.pdf
   — Directly on point 1 of the "sources" request: a paper specifically about detecting and
   segmenting planar (and other primitive) regions on mechanical CAD meshes/point clouds, by
   first estimating the model's small number of *dominant orientations* and accumulating the
   distribution of face normals into bins/clusters around those orientations. This matches
   PAF's core premise — mechanical CAD parts have a limited number of dominant flat-face
   orientations — and the paper's normal-accumulation step is the same kind of operation PAF
   performs when it builds its area-weighted normal structure tensor.

3. **Leng, K., Yang, Q. (2012).** "Fabric Tensor Characterization of Tensor-Valued Directional
   Data: Solution, Accuracy, and Symmetrization." *Journal of Applied Mathematics*, Vol. 2012,
   Article ID 516060. DOI: 10.1155/2012/516060. Open Access (CC BY 3.0).
   Free PDF: https://onlinelibrary.wiley.com/doi/epdf/10.1155/2012/516060
   (also: https://onlinelibrary.wiley.com/doi/pdf/10.1155/2012/516060)
   — A paper on fabric tensors (the materials-science/geology term for exactly this kind of
   orientation-distribution tensor), including their *higher-order* (fourth-order and beyond)
   forms built from directional data, and on how symmetric vs. asymmetric construction affects
   their behavior under reflection-like operations. This is the closest literature analogue to
   PAF's I4: a fourth-order statistic built on top of a second-order (structure-tensor-level)
   orientation summary to capture finer angular arrangement, in a field (fabric tensors
   originate with Kanatani, 1984, "Distribution of Directional Data and Fabric Tensors," cited
   inside this paper and widely in this literature) that explicitly studies how such
   higher-order tensors interact with symmetry operations.

*Note on scope:* I did not find a paper specifically matching "West & Webb point cloud
characterization" by that exact name in the searches performed; Demantké et al. (2011) is the
paper most directly and verifiably matching the linearity/planarity/scattering formulation
used here, so it is the one cited. This is flagged as a gap rather than silently substituted.

## 3. What can be changed (design-space menu)

- **Face weighting in the tensor.** The codebase uses **area-weighted** normals
  (`w_t` = triangle area) in T2 = Σ w_t · n̂_t n̂_tᵀ. Alternatives: *uniform* weighting (every
  triangle counts equally, regardless of size — would make the descriptor sensitive to
  tessellation density rather than physical surface area, generally worse for CAD meshes with
  uneven triangulation); weighting by face area *and* some flatness/locality confidence; or
  weighting by the inverse of local curvature so highly tessellated curved regions don't
  dominate just because they have many small triangles.
- **Planar-face adjacency threshold (the 0.25°–20° "small but nonzero fold" band).** The
  codebase excludes dihedral angles in (0.25°, 20°) from counting as a crease boundary, so a
  planar region can span faces separated by up to 20° without being cut — this absorbs
  tessellation noise on an intended-flat face while still treating larger folds as real
  creases. Alternatives: a single fixed threshold (e.g., "coplanar" only if angle < 1°, with
  no excluded band) — simpler but far more sensitive to float32 tessellation jitter; an
  adaptive threshold scaled to the mesh's own triangle-size/mesh-density statistics rather
  than a fixed 20°; or a continuous (soft) planarity weight per adjacency instead of a hard
  in/out boundary (same philosophy as DAD's soft dihedral binning elsewhere in this project).
- **Number/choice of eigenvalue-ratio shape metrics.** The codebase computes the classic
  triple (c_l, c_p, c_s). Alternatives used elsewhere in the point-cloud literature: adding a
  fourth "omnivariance" or "curvature-change" eigenvalue combination (λ₃/(λ₁+λ₂+λ₃), common in
  lidar feature sets); using only two of the three ratios since c_l + c_p + c_s = 1 makes the
  third redundant; or normalizing by Σλ instead of λ₁ (changes sensitivity to how dominant the
  top eigenvalue is).
- **Alternative/extra 4th-order orientation statistics besides I4.** The codebase's I4 is one
  specific 4th-order invariant built from the normal-direction moments. Alternatives: the full
  symmetric fourth-order fabric tensor of Kanatani/Leng & Yang (which carries more information
  than a single scalar invariant, at the cost of more output dimensions); a spherical-harmonic
  power spectrum of the normal distribution at higher ℓ (same spirit as this project's `shps`
  descriptor, but applied to normals instead of radial distance); or a simpler "number of
  distinct normal clusters" / mode count from clustering normals directly (e.g., mean-shift or
  k-means on the normal sphere) rather than a moment-based invariant.
- **Vertex normals / point-cloud covariance instead of face-normal structure tensor.** The
  codebase works on *face* normals (exact, all faces). An alternative design would use *vertex*
  normals (averaged from incident faces, smoothing out tessellation noise but blurring sharp
  edges) or treat the mesh purely as a sampled point cloud and build the Demantké-style
  position-covariance structure tensor on sampled points instead of a normal-direction
  structure tensor on faces — a different descriptor altogether (closer to this project's own
  `curvature` block), measuring local positional spread rather than global normal-direction
  clustering.
- **"Planar face" definition itself.** Currently a face qualifies as planar if it has no
  neighbor in the excluded small-fold band. Alternatives: require planarity relative to a
  best-fit plane over a whole connected patch (a true segmentation step, as in Le & Duan 2017)
  rather than a purely local pairwise-adjacency rule; or weight "planarity" continuously by how
  close the face's neighborhood dihedral angles are to zero rather than a binary
  planar/non-planar label.

## 4. How it works — pipeline breakdown

1. **Classify planar faces.** For every triangle, look at its edge-adjacent neighbors' dihedral
   fold angles. A face is a "planar face" only if *none* of its neighbors falls in the
   (0.25°, 20°) band — i.e., every neighbor is either essentially coplanar (near 0°, a real
   flat continuation) or a genuine sharp crease (>20°, a real edge). This filters out the
   ambiguous middle ground: near-flat-but-not-quite-coplanar triangles that are really
   tessellation/digitization noise on what is physically one flat patch, so they don't
   artificially fragment a planar region or get miscounted as creases.
2. **Build the structure tensor T2.** For all faces (the exact PDF formula uses *all* mesh
   faces, not just the "planar" ones filtered in step 1 — the planar-face test is about
   identifying planar *regions*/boundaries for other purposes in the same descriptor, while T2
   itself is a global area-weighted summary of every triangle's orientation), take each face's
   unit normal n̂_t and its area w_t, and accumulate
   T2 = Σ_t w_t · n̂_t n̂_tᵀ — a running sum of outer products. Each outer product n̂ n̂ᵀ is a
   3×3 matrix that is "large" along the direction n̂ and zero perpendicular to it; summing many
   of these, weighted by area, produces a matrix whose shape encodes where (and how strongly)
   the surface's normals cluster.
3. **Eigen-decompose T2 and sort.** T2 is symmetric positive-semidefinite, so it has three
   real, non-negative eigenvalues λ₁ ≥ λ₂ ≥ λ�3 with three mutually perpendicular eigenvectors.
   Each eigenvalue says how much area-weighted "normal mass" lies along its own eigenvector
   direction. If almost all the mass is along one eigenvector, the shape's faces overwhelmingly
   point one way (or two opposite ways, since n̂ and −n̂ contribute the same outer product —
   this is why the construction is insensitive to normal sign/orientation flips). If the mass
   splits across two eigenvectors, the normals cluster into a planar *fan* of directions. If
   it's roughly equal across all three, normals are scattered in every direction.
4. **Derive the dimensionality ratios.**
   - c_l = (λ₁ − λ�2)/λ₁ — large when λ₁ dominates: normals are tightly bunched along one axis.
   - c_p = (λ₂ − λ3)/λ₁ — large when λ₁ and λ₂ are comparable but both dwarf λ₃: normals spread
     over a 2D fan of directions (e.g., a part with two main groups of flat faces facing two
     different ways, like an L-bracket).
   - c_s = λ3/λ1 — large when all three eigenvalues are comparable: normals point every which
     way, no dominant flat regions (round/organic/freeform shape).
   These three always sum to (λ1−λ2+λ2−λ3+λ3)/λ1 = 1, so they form a simplex — "how 1D, 2D, or
   3D is the normal-direction spread" as a single normalized triple.
5. **Compute I4, the fourth-order invariant.** Where T2 (built from n̂ n̂ᵀ, a second-order
   moment of direction) only captures *how much* spread there is along each of three
   orthogonal axes, I4 is built from a fourth-order moment of the same normal directions
   (conceptually: an area-weighted sum of terms like n̂⊗n̂⊗n̂⊗n̂, or equivalently a scalar
   contraction/invariant of such a fourth-order tensor). A fourth-order moment is sensitive to
   the *angular arrangement* of the normal clusters relative to each other — e.g., whether two
   dominant flat-face directions sit at 90° vs. 45° to each other, or whether three clusters
   are mutually orthogonal (a cube-like part) vs. arranged some other way — information the
   three eigenvalue ratios of the second-order tensor cannot distinguish, since those only see
   the *spread* along the tensor's own eigen-axes, not the specific angles between clusters of
   normals within that spread.
6. **Assembly and normalization (scale/translation/rotation/approximate-mirror invariance).**
   The surface's normals n̂_t are already translation-invariant (translating the mesh doesn't
   change any face's normal direction) and rotation-covariant in a way that cancels out:
   rotating the mesh rotates every n̂_t by the same rotation R, which rotates T2's eigenvectors
   by R but leaves its *eigenvalues* — and hence c_l, c_p, c_s — exactly unchanged, since
   eigenvalues are rotation invariants of a tensor. Scale invariance holds because unit normals
   n̂_t don't change magnitude under uniform scaling, and the eigenvalue *ratios* (dividing by
   λ1) cancel any residual area-scaling factor in T2's overall magnitude. The remaining 31
   output dimensions assemble c_l, c_p, c_s, I4, and (per the file's module name, "planar
   families") likely additional statistics characterizing the planar-face regions/clusters
   found in step 1 (e.g., counts, size distribution, or per-cluster orientation statistics),
   rounding out the fixed-length vector.
   On **reflection** (mirroring the mesh, flipping handedness): mirroring maps every normal
   n̂_t → M n̂_t for a reflection matrix M, and like rotation this leaves T2's eigenvalues
   unchanged exactly — so c_l, c_p, c_s are *exactly* mirror invariant. I4, however, is a
   fourth-order statistic, and depending on exactly how it is constructed (e.g., if it involves
   any signed/oriented combination of normal components, or any dependence on the *relative
   handedness* of the triple of eigenvectors rather than purely on magnitudes), it can pick up
   a sign or value change under reflection that a pure second-order eigenvalue ratio cannot.
   This is exactly why the project marks PAF's invariance as "T R S M (H ≈)" rather than the
   full "T R S M" most other descriptors in this codebase achieve: translation, rotation, and
   scale invariance are exact and provable from the construction above, but mirror invariance
   is only approximate because of how the higher-order (I4) term behaves under that specific
   symmetry operation.

## 5. Plain-language symbol glossary

| Symbol | Full name | What it physically represents | What changing it would do |
|---|---|---|---|
| `n̂_t` | unit face normal of triangle *t* | The direction a flat patch of surface "points" — imagine an arrow sticking straight out of that triangle, its length set to 1 so only direction matters. | If normals were computed differently (e.g., smoothed/averaged vertex normals instead of exact per-face normals), sharp edges would blur and small facets would contribute less distinctly. |
| `w_t` | area weight of triangle *t* | How big that flat patch is — a large face contributes more "votes" to the overall normal-direction tally than a tiny sliver. | Switching to uniform (unweighted) faces would make the descriptor sensitive to how finely a surface happens to be triangulated, rather than to real physical surface area. |
| `T2` | structure tensor (second-moment matrix of normals) | A 3×3 summary table built by adding up, for every face, "this much area points this way" — like collecting an arrow from every flat patch (scaled by patch size) and asking which directions those arrows pile up in. | Built from a different input (e.g., point positions instead of normals) it becomes the classic point-cloud "local shape" tensor used for terrain/lidar classification instead of a global facet-orientation summary. |
| `λ1, λ2, λ3` | eigenvalues of T2 (sorted largest to smallest) | How much "normal-direction mass" piles up along each of 3 mutually perpendicular directions. Large λ1 with tiny λ2, λ3 means almost all flat area faces one way; three similar values means the surface faces every which way. | If the mesh had more/different dominant flat faces, these three numbers (and their ratios below) would shift to reflect the new spread pattern. |
| `c_l` | linearity | How dominant the single biggest normal direction is, relative to the next one. High c_l = one direction clearly wins (e.g., most of the surface is one big flat face, or the shape is cylinder/ridge-like). | A shape with two equally large flat faces would have lower c_l than one dominated by a single huge flat face. |
| `c_p` | planarity | How much the normals split between exactly *two* comparably-sized directions (and little else). High c_p = a classic two-sided faceted part, like an L-bracket or a wedge. | Adding a third significant flat-face direction (e.g., a third face of a box) would pull mass into λ3 and lower c_p. |
| `c_s` | sphericity / scattering | How evenly the normals are spread across *all three* directions, with no dominant one or two. High c_s = round, organic, or otherwise non-faceted surface. | Smoothing a mechanical part's edges (rounding its corners) would push c_s up and c_l/c_p down, since normals would spread more continuously. |
| `I4` | 4th-order orientation/anisotropy invariant | A finer-grained "arrangement" check beyond the three ratios above — picking up on *how* the dominant directions are angled relative to each other (e.g., distinguishing a cube's three mutually-perpendicular face pairs from some other 3-cluster arrangement that happens to have the same λ1:λ2:λ3 ratios). | Two shapes with identical c_l, c_p, c_s but different angles between their dominant flat-face clusters would be told apart by I4 but not by the eigenvalue ratios alone. |
| "T R S M (H ≈)" | invariance tags | T=translation, R=rotation, S=scale, M=mirror/reflection invariance, each meaning "moving/rotating/resizing/mirroring the part shouldn't change the descriptor." The "H ≈" flag means mirror invariance here is only approximate, not exact. | None of these are something you'd "change" directly — they're a consequence of the formula's construction; the gotcha below explains why M is only approximate for this one descriptor. |

**Gotcha — why PAF is only approximately mirror-invariant.** Eigenvalues of a tensor like T2
depend only on the *magnitudes* of how spread-out the normals are along each axis — mirroring
the part flips the direction of each normal arrow, but it does not change how much area points
along any given axis, so λ1, λ2, λ3 (and therefore c_l, c_p, c_s) come out exactly the same
before and after mirroring. A fourth-order statistic like I4, however, can be built in a way
that is sensitive not just to *how much* mass is spread along each axis, but to a *signed or
handedness-dependent* combination of the normal components across the full triple of axes —
roughly, whether the pattern of flat-face directions looks the same as its own mirror image
when you also track which eigen-axis is which. A plain magnitude-based ratio (like c_l, c_p,
c_s) can't tell left from right because it only ever measures sizes; a 4th-order moment can
carry enough extra structure to weakly distinguish an arrangement from its mirror image, in
the same way that recognizing your left and right hand needs more than just measuring how long
your fingers are. This is why the project's documentation flags PAF's invariance set as
"T R S M (H ≈)" instead of the clean "T R S M" most other descriptors achieve.

## Gaps

- I could not locate a paper exactly titled/attributed to "West & Webb" on 3D structure-tensor
  point-cloud characterization in the searches performed; Demantké et al. (2011) was used as
  the primary, verifiably-free-PDF source for the linearity/planarity/scattering construction
  instead. If the user specifically needs the West & Webb paper, a follow-up search targeting
  that name directly (it was not surfaced by the general queries run here) would be needed.
- The exact internal construction of I4 (which specific contraction of the fourth-order normal
  moment tensor QRCAD's `paf_planar_families.py` computes) was not independently verified
  against the source code in this research pass — this note describes it at the level of
  concept and literature analogy (Kanatani/Leng & Yang-style fourth-order fabric-tensor
  invariants) rather than by reading the implementation. A direct code read of
  `src/descriptors/paf_planar_families.py` would be needed to confirm the precise formula and
  resolve exactly why/how its reflection behavior deviates from exact invariance.
