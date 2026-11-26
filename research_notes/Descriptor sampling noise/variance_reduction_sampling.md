# Variance reduction at the sampling stage for Osada-style shape descriptors

Research notes, 2026-11-26. Scope: how the 3D shape retrieval / computer graphics
literature deals with Monte Carlo sampling noise in random-sampling descriptors
(D1, D2, A3/D3, D4, NCF, curvature, MTS), and what actually reduces the
run-to-run / tessellation-to-tessellation variance of the resulting vector.

**Reading convention used throughout:** every claim is tagged

- `[CITED]` — stated in a paper named in the Sources section, with the number as published.
- `[DERIVED]` — a published formula applied to QRCAD's specific integrands by me. The formula is cited; the application is not.
- `[MINE]` — my own reasoning or engineering judgement. Not in any paper I found.

---

## 0. The headline, before the survey

Two things are being conflated in "reduce the run-to-run and tessellation-to-tessellation variance":

1. **Run-to-run variance** (same mesh, different seed). This is *not* a variance
   reduction problem at all — it is a determinism problem. `[MINE]` If the sample
   allocation per face is deterministic (proportional to area, deterministic
   rounding) and the within-face pattern is a fixed low-discrepancy pattern keyed
   off the face's own geometry rather than off an RNG stream, run-to-run variance
   is **exactly zero**. No amount of stratification, QMC or blue noise beats zero.
   This is the cheapest and largest available win and it is ~30 lines of numpy.
   Note that QRCAD's content-addressed cache already makes *repeat* runs identical
   (the key includes `seed`), so run-to-run noise only bites when the seed or
   `n_samples` changes — which is exactly when a param sweep or a `--rebuild`
   happens.

2. **Tessellation-to-tessellation variance** (same CAD part, different triangulation).
   This is a *consistency/bias* problem, not a variance problem. Making the sampler
   deterministic does not fix it; what fixes it is making the induced sampling
   measure converge to the same surface measure regardless of how the surface was
   cut up. Area-proportional allocation + a within-face pattern does that up to the
   geometric discretisation itself. `[MINE]` Osada et al. measured this empirically
   (bunny 70k→600 triangles, sphere 200→28 triangles) and reported the
   distributions "vary slightly ... but not significantly when compared to
   differences between the original models" `[CITED, Osada 2002 §5.1]` — i.e. the
   literature's position is that tessellation sensitivity is already small for D2
   with ~10^6 samples, and nobody has published a tighter number.

Everything below is about shrinking the residual.

### Where QRCAD's noise actually lives

QRCAD draws `n = 2e4` surface points, then `S = 2e5` tuples out of
`C(2e4, 2) ≈ 2e8` possible pairs. There are **three** independent noise sources,
not one:

| # | source | controlled by |
|---|---|---|
| A | which face each point lands on (multinomial allocation) | per-face allocation scheme |
| B | where in the face it lands (the `(r1, r2)` warp) | within-face sampling pattern |
| C | which `2e5` of the `2e8` tuples get drawn | tuple-selection scheme |

`[DERIVED]` Source C is usually ignored and is probably the biggest one here. For
a histogram bin with occupancy `p ≈ 1/32 ≈ 0.031` (D2 has 32 bins), the pure
tuple-subsampling contribution to the bin's standard deviation is
`sqrt(p(1-p)/S) = sqrt(0.031·0.969/2e5) ≈ 3.9e-4`, i.e. **~1.3 % relative error on
the bin height** — and that term does not shrink at all when you improve the
surface sampling. The point-set contribution (the U-statistic `4ζ₁/n` term) is of
the same order for `n = 2e4`. So: **a cheap fix at stage C can buy as much as any
fancy surface sampler.** This is back-of-envelope arithmetic from the standard
incomplete-U-statistic decomposition (Owen Ch.8 covers the machinery); it is not a
measurement and not a published number. Measure it before acting on it (§9).

---

## 1. How many samples do the published papers actually use?

### Osada, Funkhouser, Chazelle & Dobkin 2002 (the canonical reference) `[CITED]`

Direct quotes from §4.2 "Constructing Shape Distributions":

> "Analytic calculation of the distribution is feasible only for certain
> combinations of shape functions and models (e.g., the *D2* function for a sphere
> or line). So, in general, we employ stochastic methods."

> "One issue we must be concerned with is sampling density. The more samples we
> take, the more accurately and precisely we can reconstruct the shape
> distribution. On the other hand, the time to sample a shape distribution is
> linearly proportional to the number of samples, so there is an accuracy/time
> tradeoff in the choice of *N*. ... In our experiments, we have chosen to err on
> the side of robustness, taking a large number of samples for each histogram bin.
> Empirically, we have found that using **N = 1024² samples, B = 1024 bins, and
> V = 64 vertices** yields shape distributions with low enough variance and high
> enough resolution to be useful for our initial experiments. **Adaptive sampling
> methods could be used in future work** to make robust construction of shape
> distributions more efficient."

So:

- **N = 1024² = 1,048,576 tuples**, B = 1024 bins accumulated, then downsampled to
  a V = 64-vertex piecewise-linear curve. The 1024 → 64 reduction is itself a
  variance reduction step (16× binning).
- **There is no convergence analysis and no error-scaling law in the paper.** The
  word used is "empirically". The only quantitative claims about sampling noise are
  (a) the cost model "the complexity of taking *S* samples of the *D2* shape
  function from a 3D model with *N* triangles is *S* log(*N*)" and (b) the
  robustness plots of §5.1. **This is the single most important finding for the
  team: the field's foundational paper does not actually characterise the variance
  of its own descriptor.** Anybody asking "how does the error scale with n?" has to
  go to the Monte Carlo literature (§2, §3), not to the shape-retrieval literature.
- Sample times reported (Table I, 1-2 GHz era hardware): D1 8.6 s, D2 8.6 s,
  A3 12.6 s, D3 13.5 s, D4 15.8 s per model for N = 1024².
- Retrieval (133 models, leave-one-out, MEAN normalisation, pdf L1): D2 first tier
  49 %, A3 38 %, D3 42 %, D1 35 %, D4 32 %.
- Sampling method (eq. 1): triangulate → cumulative-area array → one uniform draw
  in `[0, A_total)` + **binary search** to pick a face (so, multinomial allocation,
  source A above is fully random) → `P = (1-√r1)A + √r1(1-r2)B + √r1·r2·C`.
- Rationale for area sampling over vertex sampling, explicitly about tessellation:
  "Although it would be simplest to sample vertices of the 3D model directly, the
  resulting shape distributions would be biased and sensitive to changes in
  tessellation."
- Conference version (SMI 2001) carries the identical N = 1024² / B = 1024 / V = 64
  sentence; no extra analysis.

### Ip, Lapadat, Sieger & Regli 2002 (CAD solid models) `[CITED]`

This is the closest published work to QRCAD's domain and it makes a very different
choice:

- **m = 1024 surface points**, then **all** `C(1024,2) = 523,776` pairs,
  exhaustively. Quoted: "we use the third approach, selecting to create a fixed
  number (m = 1024) of sample points. Once we locate the m random sample points
  within the triangles, we compute the O(m²) pairwise Euclidean distances needed to
  produce the D2 histogram".
- Bin width = 1/50 of the mean pair distance (so ~50-100 bins, and normalisation is
  folded into the binning).
- They explicitly considered and rejected per-face minimum sample counts because
  "to guarantee that every facet gets some number of points placed on its surface
  may require generating many more points than there are actual facets" — i.e. they
  hit the CAD-specific problem of thousands of tiny facets.
- They explicitly **reject importance sampling**, and for the wrong reason:
  "while intuitively one might like to increase the sample density in 'areas of
  interest' on the model, this would skew the results captured in the shape
  distribution histogram. Thus, the sampling distribution needs to be completely
  random." `[MINE]` This is a confusion: importance sampling *with the
  corresponding `1/pdf` reweighting* is unbiased. They are describing unweighted
  non-uniform sampling, which is indeed biased. Nobody in this literature appears
  to have tried properly reweighted importance sampling for shape distributions.

### Ohbuchi, Minamitani & Takei 2003/2005 (enhanced shape functions) `[CITED]`

The most variance-aware paper in the shape-retrieval literature. Three things
matter:

1. **Deterministic per-face proportional allocation with randomised rounding**
   (their eq. 2), instead of Osada's cumulative-area binary search:
   `h_i = N_p · S_i / Σ S_i`, then `n_i = ⌈h_i⌉ + (h_i - ⌈h_i⌉)·r3` with
   `r3 ~ U[0,1]`. (As printed the formula is garbled — the intent is clearly
   randomised rounding of `h_i` to an integer. `[MINE]`) This removes noise source A
   almost entirely: each face gets its area-proportional share ± 1 point.
2. **Sobol quasi-random sequence instead of `drand48()` for `(r1, r2)`:**
   > "Instead of a PRNS used by Osada, we used a *Quasi-Random Number Sequence*
   > (QRNS) by Sobol for the *r1, r2* above. The spatial uniformity of distribution
   > of points on polygons are better if a QRNS is used ... That is, **feature
   > vectors generated by using a QRNS tend to be more consistent, that is,
   > low-variance**, than those generated by using a PRNS. In the preliminary
   > experiment, we experimentally compared the retrieval performance of the D2
   > shape feature computed by using the Sobol's QRNS with that of the feature
   > generated by using the PRNS `drand48()` ... **The QRNS version performed better
   > than the PRNS version given a number of point N_p, especially if the N_p is
   > small.**"
   They report the direction, not a magnitude. **No variance numbers are given**,
   which is annoying but it is still the only published head-to-head
   PRNG-vs-Sobol comparison for a shape distribution.
3. **N_p = 1024 points, all pairs** ("the distance and the inner product for every
   pairs of the points"). Parameter sweep over `N_p ∈ {512, 1024, 2048}`:
   "N_p = 1024 performed better than N_p = 512. But the performances of N_p = 1024
   and N_p = 2048 are indistinguishable. We chose N_p = 1024 for its lower
   computational costs." Final: AD = (1024, 64 dist bins, 8 angle bins),
   AAD = (1024, 64, 4).

**Pattern across all three papers:** nobody uses 20,000 points. They use ~1,000
points and then *all* `≈5×10^5` pairs. QRCAD uses 20,000 points and a
*0.1 %-dense random subsample* of the pairs. `[MINE]` That is an unusual operating
point and it is where the easiest wins are.

---

## 2. Stratified / jittered sampling

### What it is

Split the domain into `N` equal-measure strata and put exactly one random sample in
each, instead of throwing `N` independent samples at the whole domain. On a mesh
this has two levels: **across faces** (allocate `n_i ∝ area_i` deterministically)
and **within a face** (jitter a grid in the triangle's barycentric square).

### The convergence rates — this is the one table to read

| sampler | Var(estimate), published | source |
|---|---|---|
| uniform random (white noise) | `O(N^-1)` | Mitchell 1996; Pilleboue 2015 `[CITED]` |
| jittered, Lipschitz-smooth integrand, d dims | `O(N^(-1-2/d))` | Mitchell 1996 `[CITED]` |
| jittered, k-dim discontinuity in d dims | `O(N^(k/d - 2))` | Mitchell 1996 `[CITED]` |
| jittered, general bound, d dims | `O(N^(-1-1/d))` worst / `O(N^(-1-2/d))` best | Pilleboue 2015 `[CITED]` |
| Poisson disk / blue noise (practical) | `O(N^-1)` — **same rate as random** | Pilleboue 2015 `[CITED]` |
| ideal step-spectrum sampler (CCVT etc.) | `O(N^(-1-1/d))` worst; **zero** if integrand band-limited | Pilleboue 2015 `[CITED]` |
| scrambled geometric nets, s-fold product of d-dim domains, smooth | `O(n^(-1-2/d) (log n)^(s-1))` | Basu & Owen 2017 `[CITED]` |

Mitchell 1996 is the clean, readable, 4-page source. He measured it: 50 trials,
N = 1, 4, 9, ..., 256, least-squares slope `p` in `Var ∝ N^-p` per pixel. Observed
`p` ranged 1.0-2.0, clustered 1.2-1.6. His own summary:

> "In the worst case, stratification is no better (but no worse) than uniform
> random sampling. If a finite number of edges pass through the pixel area, we
> expect the variance of the mean to be lower by a factor of N^(1/2). If the image
> is smooth within the pixel area, we expect the variance of the mean to be lower
> by a factor of N."

and the cold-shower caveat:

> "The absolute pixel error will actually be proportional to the square root of the
> variance (i.e., the standard deviation). The asymptotic reduction of error due to
> stratification is a little less impressive when we take the square root."

He also ran a 4D experiment (form factor between two unit squares, so d = 4):
predicted `O(N^-1.5)` for the smooth case, measured `p = 1.501`; with a
3-dimensional discontinuity (`d=4, k=3`) predicted `O(N^-1.25)`, measured
`p = 1.245`. The formula holds in 4D.

### Applying this to QRCAD's integrands `[DERIVED]`

A D2 histogram bin is `E[ 1{ |X-Y| ∈ bin } ]` over `(X,Y) ∈ surface²`. With
per-face allocation the within-face domain is `d = 4` (two barycentric pairs). The
integrand is an **indicator**, so it has a `k = d-1 = 3`-dimensional discontinuity
(the level set `|X-Y| = bin edge`). Mitchell's formula gives

```
Var = O(N^(k/d - 2)) = O(N^(3/4 - 2)) = O(N^-1.25)
```

against `O(N^-1)` for plain random. In standard deviation: `N^-0.625` vs
`N^-0.5`. **Modest.** Doubling `n` buys 1.54× less noise instead of 1.41×.

For the **smooth scalar dims** — the mean pair distance, D4's skewness `γ₁(V)`,
the NCF correlation values, the SHPS/CRS-A spectra — the integrand *is* smooth, so
Mitchell's smooth case applies: `d = 4` → `Var = O(N^-1.5)`, `d = 6` (A3/D3) →
`O(N^(-1-2/6)) = O(N^-1.33)`, `d = 8` (D4) → `O(N^-1.25)`. **So stratification helps
the scalar dims noticeably more than it helps the histogram bins.** QRCAD z-scores
the scalar dims and leaves the histograms as Hellinger, so the scalar dims are
exactly the ones whose noise gets amplified by the `1/std` division — this is where
to aim.

### Published mesh-specific stratified samplers

**Nehab & Shilane 2004, "Stratified Point Sampling of 3D Models"** `[CITED]` is the
only paper that stratifies a mesh *and* measures the effect on shape retrieval.

- Algorithm: voxelise the model (octree), emit **one sample per occupied voxel**,
  position chosen on the surface inside that voxel with probability
  `∝ λ e^(-λd)` in the distance `d` from the voxel centre (`λ` = 0 → jittered,
  `λ` large → regular voxel centres; they use `λ = 5`), then prune samples closer
  than `m` voxel-edges apart.
- Cost (1 GHz PowerBook G4, 2004): bunny 69k triangles, octree height 7 →
  **2.7 s octree + 5.2 s sampling for 8,401 samples**. Dragon 871k triangles →
  27.7 s + 4.8 s for 9,806 samples. Scales as `O(Â·r + t)`.
- Retrieval on the Princeton Shape Benchmark test set (907 models, 131 classes,
  leave-one-out DCG):

  | descriptor | uniform DCG | stratified DCG |
  |---|---|---|
  | **D2** | **.445** | **.457** |
  | Shells | .378 | .407 |
  | Sectors | .521 | .541 |
  | SecShells | .538 | .561 |
  | Ext | .556 | .563 |
  | RExt | .583 | .599 |
  | GEDT | .582 | .590 |
  | SHD | .588 | .595 |
  | Voxel | .538 | .549 |

  "Table 2 demonstrates that across all shape descriptors, stratified sampling has
  better performance than uniform sampling."

**Critical caveat, and it is mine `[MINE]`:** this is **+2.7 % relative DCG for D2,
and it is not a variance reduction result.** One-sample-per-voxel sampling is *not*
area-uniform — it deliberately down-weights high-detail regions (their motivating
example: a lion whose mane is 81 % of the surface area). It changes the *estimand*,
not the variance of an estimate of a fixed estimand. The gain they measured is a
bias/weighting gain, and adopting it would change what QRCAD's descriptors mean
(and break the T/R/S/M invariance bookkeeping, since a world-axis voxel grid is not
rotation invariant). **Do not adopt the voxel scheme. Do adopt the finding that the
shape-retrieval literature sees only single-digit-percent retrieval gains from any
sampling change.**

**Corsini, Cignoni & Scopigno 2012 (TVCG)** `[CITED]` is the practical
implementation reference (it is what ships inside MeshLab). Useful bits:

- Per-face allocation as `n_i ~ Poisson(n_s · A(t_i)/A_m)`, with a warning: Knuth's
  Poisson sampler is only valid for small means, and using it for large means
  produces a visibly **biased** distribution (their Fig. 2). `[MINE]` Note that
  Poisson allocation is *not* a variance reduction over multinomial — it just
  decouples the faces. Deterministic/randomised rounding (Ohbuchi eq. 2) is the
  variance-reducing version.
- Their "version 2" streaming sampler avoids the `log(F)` binary search entirely
  with rejection: pick a face index uniformly, accept with probability
  `A(t_index)/A_max`. Cheaper per sample, same distribution. Useful if QRCAD's
  face-CDF search ever shows up in a profile.
- Throughput: **unbiased Monte Carlo ≈ 1,000,000 points/sec** on any of FanDisk
  (12k faces) / Bunny (70k) / Dragon (1M), independent of mesh size. Poisson-disk
  variants: tens of milliseconds to tens of seconds for comparable counts — see §4.

### Verdict on stratification

| | |
|---|---|
| **What it is** | deterministic area-proportional allocation of points to faces; jittered grid inside each face. |
| **Measured/claimed gain** | rate `O(N^-1)` → `O(N^-1.25)` for histogram bins, `O(N^-1.5)` for smooth scalar dims (Mitchell, derived application). Published retrieval effect: +2.7 % DCG on D2 (Nehab & Shilane, but via a biased voxel scheme). |
| **Implementation cost** | **low.** `n_i = floor(h_i)` plus a deterministic distribution of the remainder, then `np.repeat` of face indices. ~15 lines, no new dependency, strictly *faster* than the current binary search. |
| **Applies to** | surface point sampling (stage A and B). Not the tuple stage. |
| **Guarantee** | proportional stratification provably never increases variance (Owen, *MC theory, methods and examples*, Ch. 8) `[CITED]`. |
| **Recommendation** | **Do it.** It is free, it is strictly better, and it also makes the sampler deterministic given the mesh, which is the real goal (§0). |

---

## 3. Quasi-Monte Carlo / low-discrepancy sequences

### The honest version of the convergence story

The folk claim is "QMC gives `O(1/n)` instead of `O(1/√n)`". For sampling a
**triangle** and for **products of triangles** — which is exactly QRCAD's geometry
— the real results are more specific and partly less flattering:

**Basu & Owen 2015, "Low discrepancy constructions in the triangle" (SIAM J. Numer.
Anal.)** `[CITED]`, abstract verbatim:

> "This paper presents two QMC constructions in the triangle with a vanishing
> discrepancy. The first is a version of the van der Corput sequence customized to
> the unit triangle. It is an extensible digital construction that **attains a
> discrepancy below 12/sqrt(N)**. The second construction rotates an integer
> lattice through an angle whose tangent is a quadratic irrational number. It
> **attains a discrepancy of O(log(N)/N) which is the best possible rate.**
> ... Scrambling the digits of the first construction improves its accuracy for
> integration of smooth functions."

Read that carefully: the *easy, extensible, drop-in* triangle construction (digital
van der Corput) gets `12/√N` — **the same rate as plain random sampling**, just with
a good constant. Only the rotated-lattice construction hits `O(log N / N)`, and
that one is not extensible (you commit to N up front) and is fiddly.

**Basu & Owen 2017, "Scrambled geometric net integration over general product
spaces" (Foundations of Computational Mathematics)** `[CITED]`, abstract verbatim:

> "we present a construction of point sets for numerical integration over Cartesian
> products of `s` spaces of dimension `d`, **with triangles (d=2) being of special
> interest.** The point sets are transformations of randomized (t,m,s)-nets using
> recursive geometric partitions. The resulting integral estimates are **unbiased**
> and their variance is `o(1/n)` for **any** integrand in `L²` of the product space.
> Under smoothness assumptions on the integrand, our randomized QMC algorithm has
> variance **`O(n^(-1-2/d) (log n)^(s-1))`**, for integration over `s`-fold Cartesian
> products of `d`-dimensional domains, compared to `O(n^-1)` for ordinary Monte
> Carlo."

**This is the single most on-point theoretical result for QRCAD.** `[DERIVED]`
QRCAD's D2 integral *is* an integral over a 2-fold Cartesian product of triangles
(`s=2, d=2`); A3/D3 is `s=3, d=2`; D4 is `s=4, d=2`. Plugging in `d=2`:

| descriptor | s | claimed Var (smooth integrand) | vs MC `O(n^-1)` |
|---|---|---|---|
| D2 | 2 | `O(n^-2 log n)` | ~`n` times better |
| A3 / D3 | 3 | `O(n^-2 (log n)²)` | ~`n` times better |
| D4 | 4 | `O(n^-2 (log n)³)` | ~`n` times better |

and — crucially — `o(1/n)` for **any** `L²` integrand, which covers the histogram
indicators too (just without the `n^-2` rate).

### What this does and does not buy in practice

`[MINE]` Three caveats that matter more than the rate:

1. **The `n^-2` rate requires smoothness.** Histogram-bin indicators are not smooth.
   For them you get the weak `o(1/n)` guarantee and in practice something closer to
   `O(n^-1.25)` (the discontinuity-limited stratification rate, §2). The `n^-2` rate
   *does* apply to the smooth scalar dims (mean distance, `γ₁(V)`, NCF values).
2. **The construction is not a drop-in.** "Transformations of randomized (t,m,s)-nets
   using recursive geometric partitions" means you recursively quad-split each
   triangle and map net points through the partition. There is no scipy function for
   this. Estimated effort: a day to implement the triangle recursive partition plus
   a scrambled Sobol net, plus a day to validate. **High cost for QRCAD.**
3. **The partition is per-triangle, and QRCAD's triangles are tiny.** With 2e4 points
   spread over a CAD part with 10^4 faces, each face gets ~2 points. A
   low-discrepancy net *within* a 2-point triangle does nothing. The low-discrepancy
   structure has to live across the whole surface, not inside each face — and QMC on
   a *mesh surface* (a non-product, non-cube domain) is a genuinely open problem.

### Published QMC-on-meshes work

- **Quinn, Langbein & Martin 2007, "Low-Discrepancy Point Sampling of Meshes for
  Rendering" (Eurographics Symp. on Point-Based Graphics, pp. 19-28).** The direct
  attempt. Approach: map a space-filling curve across the mesh and distribute points
  along it, so that the parametrisation is 1D and a 1D low-discrepancy sequence can
  be used. **Caveat on my sourcing: the Eurographics digital library blocked the PDF
  fetch and I only have the indexed snippet** — "we also demonstrate that our
  jittered sampling produces a better surface coverage than other techniques for
  common point-based rendering approaches". So: direction only, **no number I can
  stand behind.** The companion material is Quinn's Cardiff PhD thesis,
  *Low-discrepancy Point Sampling of 2D Manifolds for Visual Computing* (2009), free
  at the ORCA link in Sources, which I also did not read in full.
- **Ohbuchi et al. 2003/2005** — Sobol for `(r1, r2)`, see §1. Direction only, no
  magnitude. This is the only QMC-for-shape-descriptors result in the literature.
- **Liu, Wang et al., "A quasi-Monte Carlo method for computing areas of
  point-sampled surfaces" (Computer-Aided Design, 2006)** and the related
  "Using low-discrepancy sequences and the Crofton formula to compute surface areas
  of geometric models" — QMC applied to a *geometric* integral on a mesh. Relevant as
  prior art for "QMC works on mesh integrals"; I did not extract numbers.
- **Ling, Madan, Sharp & Jacobson 2025, "Uniform Sampling of Surfaces by Casting
  Rays" (arXiv:2506.05268)** `[CITED]` — current state of the art on *how* to get
  uniform surface samples when the surface is implicit; "we show extensions to blue
  noise sampling and stratified sampling ... and moment estimation". Not useful for
  STL meshes (where area sampling is already trivial), but the moment-estimation
  section is worth a look if the team ever wants error bars.

### Verdict on QMC

| | |
|---|---|
| **What it is** | replace `(r1, r2) ~ U[0,1]²` with a scrambled Sobol / Hammersley / golden-ratio lattice point; optionally the same for the tuple-index selection. |
| **Claimed gain** | triangle vdC: `12/√N` discrepancy, **no rate gain over random**. Rotated triangle lattice: `O(log N / N)`, best possible. Scrambled geometric nets on `s`-fold triangle products: `Var = O(n^-2 (log n)^(s-1))` for smooth integrands, `o(1/n)` otherwise. |
| **Implementation cost** | **The `(r1,r2)` substitution is nearly free**: `scipy.stats.qmc.Sobol(d=2, scramble=True)` is already in scipy, no new dependency, and generating 2e4 scrambled Sobol points costs microseconds. **The geometric-net version is expensive** (~2 days). |
| **Applies to** | both stages, but see caveat 3 — within-face QMC is near-useless when faces get ~2 points each. QMC on the *tuple indices* is the better target. |
| **Recommendation** | Do the cheap version (scrambled Sobol for `(r1,r2)`, and a Sobol/lattice scheme for the tuple indices). Skip scrambled geometric nets unless the goal is a publication. |

---

## 4. Blue noise / Poisson-disk / farthest-point sampling

### The result that settles it

**Pilleboue, Singh, Coeurjolly, Kazhdan & Ostromoukhov 2015, "Variance Analysis for
Monte Carlo Integration" (ACM TOG / SIGGRAPH)** `[CITED]` derived the variance
convergence rate of each sampler from its power spectrum. Verbatim, their §7:

> **"Poisson Disk** — For Poisson Disk distributions, Torquato and colleagues [2006]
> observed that for a sufficiently large N, the minima of the mean power spectrum
> can be asymptotically seen near the DC peak, with a value of **1/20**. A similar
> observation can be made in the spherical domain. Following our theoretical
> analysis, the power spectrum of the Poisson disk distribution is lower bounded by
> a constant profile with γ = 1/20 for both Euclidean and spherical domains.
> Consequently, **the variance convergence rate of the Poisson Disk sampling
> patterns is similar to the convergence rate of the white noise sampler, that is,
> of order O(N^-1).**"

and for comparison:

> **"Jittered Sampling** — ... the variance convergence rate of MC integration with
> jittered sampling is of order `O(N^(-1-1/d))` in the worst-case and
> `O(N^(-1-2/d))` in the best-case. These results agree with the convergence rates
> found by Mitchell [1996]."

**So: real Poisson-disk sampling does not improve the convergence *rate* at all over
plain random sampling.** All you get is the constant: the spectral floor sits at
`γ = 1/20` instead of `γ = 1`, which caps the win at **≈20× in variance (≈4.5× in
standard deviation)**, asymptotically independent of `N`. Jittered stratification,
which is 100× cheaper, gets you a better *rate*.

`[MINE]` A 20× variance ceiling is not nothing — it is worth ~4.5× fewer samples at
fixed error, in the best case. But it is a ceiling, not a typical gain, and it is
bought at the cost below.

### Cost

**Corsini, Cignoni & Scopigno 2012 (TVCG)** `[CITED]`:

- Unbiased plain Monte Carlo on a mesh: **≈1,000,000 points/sec**, independent of
  mesh complexity.
- Their own (fast, state-of-the-art-in-2012) cell-based and sample-based
  Poisson-disk samplers: orders of magnitude slower than that, though they
  outperform the prior mesh Poisson-disk work. For calibration, they note the
  competing algorithms: Cline et al. "is able to generate about 20,000 points/sec
  for models with about 500K faces"; "The algorithm by Li et al. takes more or less
  **30 seconds to generate 20,000 samples on the Bunny model**".

`[DERIVED]` QRCAD wants 20,000 points per part. Plain MC: ~20 ms. Li et al.-class
Poisson disk: ~30 s. Corsini et al.'s improved version: order 1 s. **That is a
50-1000× cost increase for a ≤20× variance ceiling with no rate improvement.**

### Farthest-point / relaxation samplers

Turk's particle repulsion (SIGGRAPH '92), Lloyd/CCVT relaxation, de Goes et al.
"Blue Noise through Optimal Transport" (SIGGRAPH 2012), Zhang et al.
"Capacity Constrained Blue-Noise Sampling on Surfaces" (C&G 2016) — all iterative,
all more expensive again. Pilleboue et al. do give these a better theoretical home:
a sampler with a true **step** power spectrum (zero power below `α·N^(1/d)`) gets
`O(N^(-1-1/d))` in the worst case and **exactly zero variance** for a band-limited
integrand. `[CITED]` CCVT approaches that step profile. `[MINE]` But D2's histogram
indicators are maximally non-band-limited (hard bin edges), so the zero-variance
case is unreachable, and the achievable `O(N^-1.5)` in `d=2` is the same as
jittering. Not worth it.

### Verdict on blue noise

| | |
|---|---|
| **What it is** | enforce a minimum distance `2r` between samples (dart throwing / hierarchical rejection), or relax an initial point set toward even spacing. |
| **Claimed gain** | **no rate improvement — `O(N^-1)`, same as random.** Constant-factor ceiling ≈20× in variance (Pilleboue 2015). |
| **Implementation cost** | **high.** Needs a spatial hash or octree + rejection loop; 50-1000× the sampling time; and the best implementations are in C++ (MeshLab/VCGlib), not numpy. |
| **Applies to** | surface point sampling only. |
| **Recommendation** | **Skip for variance purposes.** The one legitimate reason to want it is coverage guarantees on thin features (MTS wall thickness, curvature patches) where a minimum-distance guarantee changes what the descriptor can see — that is a different argument, not a variance argument. |

---

## 5. Analytic / closed-form alternatives

### What exists

**Nothing, for meshes.** I searched for exact/analytic computation of D2-style
distance distributions on polygonal models and found no shape-retrieval paper that
does it. The field's own statement of the situation is Osada et al.'s `[CITED]`:

> "Analytic calculation of the distribution is feasible only for certain
> combinations of shape functions and models (e.g., the D2 function for a sphere or
> line). So, in general, we employ stochastic methods."

Adjacent literature that does solve related problems exactly:

- **Kazhdan's PhD thesis** (*Shape Representations and Algorithms for 3D Model
  Retrieval*, Johns Hopkins) `[CITED, partially]` frames D2 as the constant-order
  spherical-harmonic component of a 3D histogram "obtained by iterating over all
  pairs of points on the surface ... giving the distribution of distances between
  pairs of surface points, as a function of spherical angle", and shows the
  rotation-varying 3D version is more discriminating. This is the right conceptual
  frame (D2 = radial marginal of the surface autocorrelation) but the thesis still
  computes it from samples; I could not extract an exact-computation algorithm from
  it, and I only read the sections firecrawl's query mode surfaced.
- **Small-angle scattering** has the same object under another name — the *pair
  distance distribution function* `p(r)`, the Debye formula, the Patterson function.
  Zuo et al. 2024 (*Coordinate-based simulation of pair distance distribution
  functions for small and large molecular assemblies*, PMC11460383) `[CITED, abstract
  level]` describe computing PDDFs directly from coordinates. The field's practice is
  the exhaustive `O(N²)` histogram over all pairs, not a subsample — which
  corroborates §1's finding that the pair stage is normally done exhaustively.
- **Hausdorff distance** between polygonal models *is* computed exactly (Tang et al.,
  SIGGRAPH 2009; Zhang et al. 2017). Not the same quantity, but it shows exact
  mesh-pair geometry is tractable.

### Two semi-analytic routes, both untried `[MINE]`

Flagging clearly: **neither of these is from a paper. They are my own extrapolation.**

**(a) Exact moments by per-face-pair Gauss quadrature.** The `k`-th moment of D2 is
`∫∫ |x-y|^k dμ(x) dμ(y)` = a sum over ordered face pairs `(i,j)` of
`A_i A_j · ∫∫ |x-y|^k`, and each inner double integral over two triangles is a
smooth 4D integral that a modest Gauss rule nails to machine precision (the
integrand is only non-smooth when the triangles touch). Fully deterministic, zero
sampling noise. Cost: `O(F²)` face pairs, which is `10^8` for a 10^4-face CAD part —
fatal as written, but if you first cluster the faces into `C ≈ 300` area-weighted
clusters and use cluster centroids with a correction term, it becomes `O(C²) = 10^5`
and tractable. This gives you the *moments* exactly, not the histogram. Since QRCAD
already carries scalar dims alongside the histograms (D4 has `γ₁(V)`; DAD has
`Λ, H`), **replacing just the scalar dims with exact quadrature kills their sampling
noise entirely** — and those are the dims that z-scoring amplifies. This is the most
promising analytic idea here and it is cheap to prototype.

**(b) Voxel autocorrelation by 3D FFT.** Rasterise the surface area density onto an
`M³` grid, take the 3D FFT, take `|·|²`, inverse FFT → the autocorrelation; radially
average it → the D2 distribution, deterministically, in `O(M³ log M)`. For `M = 128`
that is a ~2 M-cell FFT, i.e. tens of milliseconds in numpy. Zero sampling noise.
Costs: (i) voxel discretisation replaces sampling noise with aliasing noise, which
may well be worse for thin-walled CAD parts; (ii) a world-axis grid is not rotation
invariant, so this would break D2's `R` invariance unless the radial average is done
carefully; (iii) it only works for D2, not for A3/D3/D4/NCF. The Debye/Patterson
literature is the precedent that the identity is correct. Worth one afternoon of
prototyping purely to get a *ground truth* D2 to measure the sampled version's error
against (§9) — that use alone justifies it even if it never ships.

### Verdict

| | |
|---|---|
| **What it is** | compute the descriptor from the geometry without sampling. |
| **Published support** | **none for meshes.** Osada explicitly says analytic is only feasible in special cases. |
| **Cost** | moments-by-quadrature: medium (a day, numpy only). FFT autocorrelation: low for D2 only (an afternoon), but breaks rotation invariance as stated. |
| **Applies to** | removes *all* sampling noise, both stages, for the quantities it covers. |
| **Recommendation** | Prototype (a) for the scalar dims. Prototype (b) only as a ground-truth oracle for the error measurement in §9, not as a shipped descriptor. |

---

## 6. Antithetic variates, control variates, importance sampling

I found **no** application of any of these three to shape descriptors. The
reference for all three is Owen, *Monte Carlo theory, methods and examples*, Ch. 8
"Variance reduction" (free draft PDF, Sources) `[CITED]`.

### Antithetic variates

Owen's statement of when it works: with `x̃` the antithetic partner of `x`,

> `Var = (σ²/n)(1+ρ)` ... "**If f happens to be monotone in all d components of x,
> then it is known that ρ < 0.**"

`[DERIVED]` QRCAD's histogram-bin integrands are indicators of a shell — not
monotone in any coordinate. **Antithetic sampling carries no guarantee for them and
can increase the variance.** It *does* apply to monotone-ish scalar functionals:
within a triangle, the antithetic map `(r1, r2) → (1-r1, 1-r2)` reflects a point
through the triangle's interior, so for D1 (radial distance from the centroid, which
is roughly monotone in position within a face) and for the mean-distance / moment
dims, `ρ < 0` is plausible. Cost: trivial (generate `n/2` points, mirror them). Gain:
**unquantified; could be anything from 0 to ~2× variance.** `[MINE]`

**Verdict:** cheap enough to try on the scalar dims only, with a measurement. Do not
apply it to histogram dims.

### Control variates

`[MINE]` The natural control variate for D2 is the analytically-known pair-distance
distribution of a reference body (a sphere, or the part's bounding box) evaluated on
the *same* sample points. Needs a pilot run to estimate the optimal coefficient `β`
per bin per part, and the coefficient is part-dependent, so you pay a pilot pass per
part. Owen Ch. 8 covers the bias-from-estimated-`β` issue and the pilot-sample fix.
**No paper applies this to shape descriptors.** The win scales with the correlation
between the part's and the reference body's distributions, which for a machined
bracket vs. a sphere is low. **Verdict: not worth it.** Low correlation, pilot-pass
cost, part-specific tuning.

### Importance sampling

- Ip et al. 2002 rejected it `[CITED]` on the mistaken grounds that any non-uniform
  sampling "would skew the results" (they omitted the `1/pdf` reweighting).
- Osada et al. flagged it as future work `[CITED]`: "Adaptive sampling methods could
  be used in future work to make robust construction of shape distributions more
  efficient."
- Corsini et al. 2012 `[CITED]` show their Poisson-disk framework "is able to
  generate importance sampling with trivial modifications" — the machinery exists in
  MeshLab.

`[MINE]` For QRCAD specifically, importance sampling *with* reweighting is unbiased
and could help the descriptors whose integrands are concentrated: MTS (wall
thickness — the interesting mass is on thin walls, which may be a small area
fraction), curvature (the interesting mass is at creases), DAD (edges). For the
pair/triple histograms there is no obvious concentrated region, so the variance gain
would be near zero. **Verdict: possibly worth it for MTS and curvature; pointless
for D1-D4. And the reweighting interacts with the Hellinger-histogram transform in
`report.py`/the block transform, which would need thought.**

### Common random numbers

`[CITED]` Owen Ch. 8 covers CRN (Kahn & Marshall 1953 called it "correlation of
samples"). It reduces the variance of a *difference* between two estimates, which is
exactly what a retrieval cosine is.

`[MINE]` QRCAD currently does the *opposite*: `rng = default_rng([seed,
crc32(name)])` deliberately decorrelates every file's sampling. Switching to a
single shared stream per descriptor would make the sampling error common-mode. **But
I think the gain is small and I want to be honest about why:** two different meshes
have different face sets, so the same random numbers map to geometrically unrelated
points — the errors do not actually correlate. CRN only pays off when the two
objects are in near-correspondence (e.g. the *same* part at two tessellations, which
is exactly the stated pain point, but even there the face sets differ). **Verdict:
not worth changing. The determinism route in §0 dominates it.**

---

## 7. Deterministic alternatives to random sampling

This is where the practical answer lives.

### Per-face proportional allocation (deterministic stratification) `[CITED]`

Ohbuchi eq. 2 is the published form (§1). The fully deterministic version:

```python
# h: exact area-proportional real-valued allocation
h = n_samples * areas / areas.sum()
n_i = np.floor(h).astype(np.int64)
# distribute the remaining points to the largest fractional parts (largest-remainder /
# Hamilton apportionment) -- deterministic, exact total, no RNG
short = n_samples - n_i.sum()
if short:
    n_i[np.argsort(-(h - n_i))[:short]] += 1
face_idx = np.repeat(np.arange(len(areas)), n_i)
```

`[MINE]` Properties: noise source A is eliminated exactly. Total is exactly
`n_samples`. Deterministic given the mesh. Cheaper than the current
cumulative-area + `searchsorted` path. **One subtlety QRCAD will hit:** a CAD part
with 10^4 faces and `n_samples = 2e4` means most faces get 2 points and tiny faces
get 0 — the floor() truncation systematically starves small faces, and the
largest-remainder tie-break is then doing real work. A part with 10^5 faces and
`n_samples = 2e4` would give 80 % of faces zero points, which reintroduces a
tessellation dependence through *which* faces win the remainder. Mitigation: make
`n_samples ≥ ~4×` the face count, or cluster coplanar faces first (QRCAD already
welds). Worth checking the face-count distribution of the actual dataset before
committing.

### Within-face deterministic pattern `[MINE]`

Once a face knows it gets `n_i` points, place them deterministically. Options in
increasing quality:

- `n_i = 1`: barycentre. (Biased for non-linear integrands, but zero variance.)
- `n_i` small: the first `n_i` points of a fixed 2D low-discrepancy sequence
  (`scipy.stats.qmc.Sobol(d=2, scramble=True, seed=<hash of the face's sorted vertex
  coordinates>)`), pushed through the `√r1` warp. The per-face seed makes it
  deterministic *and* decorrelated between faces, which avoids the structured
  aliasing that a globally-aligned pattern would give on a regularly tessellated
  cylinder — Mitchell notes jittering's value is partly "the tendency of these
  sampling patterns to distribute the error in a high frequency pattern" `[CITED]`.
- `n_i` large: jitter a `⌈√n_i⌉ × ⌈√n_i⌉` grid in the barycentric square. This is
  textbook jittered sampling and gets Mitchell's `O(N^(-1-2/d))` rate on the smooth
  part of the integrand.

### The tuple stage — the most under-exploited lever `[MINE]`

QRCAD draws `S = 2e5` tuples i.i.d. from `C(2e4, k)` possibilities. This is an
*incomplete* U-statistic with a 0.1 % sampling fraction, and it has two avoidable
defects:

1. **Point multiplicity is random.** With `S = 2e5` pairs over `n = 2e4` points, each
   point appears `Poisson(20)`-ish times — some appear 8 times, some 35. That
   multiplicity variance is pure, free noise that the published papers do not have
   (they use all pairs, so every point appears exactly `n-1` times).
2. **No structure at all.** The tuple indices are the one place where a cheap
   combinatorial design helps enormously and costs nothing.

**The fix, in one line of numpy.** For D2, instead of `rng.integers(n, size=(S,2))`:

```python
K = S // n                                  # 10 for S=2e5, n=2e4
idx = np.arange(n)
pairs = np.concatenate([np.stack([idx, rng.permutation(n)], 1) for _ in range(K)])
```

Every point now appears **exactly `2K` times**. This is a balanced incomplete block
design; it removes the multiplicity-variance component entirely at identical cost.
The same trick generalises: for triples, pair `idx` with two independent
permutations; for `D4`, three. An even cheaper deterministic variant uses cyclic
offsets `(i, (i+k) mod n)` for `K` distinct offsets `k` — fully deterministic, but
beware that cyclic offsets on a *sorted-by-face* point array systematically pair
nearby faces, so permute the point array once first.

**No paper does this for shape distributions.** The principle (balanced /
proportional stratification never increases variance) is Owen Ch. 8 `[CITED]`; the
application is `[MINE]`. The expected gain is the removal of the `1.3 %`-ish
per-bin multiplicity term estimated in §0 — **measure it, do not take my word for
it.**

**The other fix: just use more tuples, or all of them.** `S = 2e5` is small.
`2e8` pairs of `2e4` points is `2e8` float distances — in `numpy` that is ~15 chunks
of `1.4e7` pairs each, a few seconds and bounded memory via `np.histogram` accumulation
per chunk. `[MINE]` Or follow the literature and drop to `n = 2000` points with all
`2e6` pairs: *fewer* total operations than today, 10× more tuples, and the pair stage
becomes exact. Given Ohbuchi's finding that `N_p = 1024` and `N_p = 2048` were
"indistinguishable" for retrieval `[CITED]`, QRCAD's `n = 2e4` may simply be far past
the point of diminishing returns — and trading points for exhaustive pairs could be a
strict improvement in both noise and runtime.

---

## 8. Summary table — what to actually do

Ranked by (expected variance reduction) / (implementation cost). `[MINE]` ranking.

| # | technique | stage | published gain | cost | verdict |
|---|---|---|---|---|---|
| 1 | **Deterministic per-face allocation** (largest-remainder apportionment) | A | rate `O(N^-1)`→`O(N^-1.25..-1.5)` [Mitchell, derived]; Ohbuchi uses it | ~15 lines, *faster* than now | **do it** |
| 2 | **Balanced tuple selection** (permutation pairing) | C | none published; removes a term I estimate at ~1.3 %/bin | 1 line | **do it** |
| 3 | **Deterministic within-face pattern** (per-face-seeded scrambled Sobol / jittered grid) | B | Ohbuchi: Sobol "low-variance", better retrieval, esp. at small n | ~20 lines, scipy already present | **do it** |
| 4 | **More tuples / all pairs** (or fewer points + all pairs) | C | Osada 1024², Ip & Ohbuchi all-pairs-of-1024 | chunked numpy loop | **do it** — likely free or cheaper |
| 5 | **Exact quadrature for the scalar dims only** | — | none published | ~1 day | **prototype** — kills the noise the z-score amplifies |
| 6 | Scrambled geometric nets on triangle products | B+C | `Var = O(n^-2 (log n)^(s-1))`, smooth integrands [Basu & Owen 2017] | ~2 days, from scratch | only if publishing |
| 7 | Antithetic `(r1,r2)→(1-r1,1-r2)` | B | guarantee only for monotone `f` [Owen Ch.8] | trivial | try on scalar dims, measure |
| 8 | Importance sampling, reweighted | A | Osada flags as future work; Corsini has the machinery | medium; interacts with block transform | maybe for MTS/curvature only |
| 9 | Poisson-disk / blue noise | A | **no rate gain**, ≤20× variance ceiling [Pilleboue 2015] | 50-1000× sampling time, C++ | **skip** |
| 10 | Voxel stratification (Nehab & Shilane) | A | +2.7 % DCG on D2 — but it is a *bias* change | medium; breaks R-invariance | **skip** |
| 11 | Control variates | both | none published; low correlation expected | pilot pass per part | **skip** |
| 12 | Common random numbers across parts | both | Owen Ch.8 | 1 line | **skip** — no correspondence between meshes |
| 13 | FFT voxel autocorrelation for D2 | — | none; identity is from scattering theory | an afternoon | **use as a ground-truth oracle only** |

---

## 9. The measurement QRCAD is missing, and should do first

`[MINE]` Nothing above should be implemented before this, because no paper in the
field gives the number and QRCAD cannot evaluate a fix without a baseline.

The literature gap is stark: Osada says "low enough variance" without measuring it;
Ohbuchi says "low-variance" without measuring it; Nehab & Shilane measure *retrieval*
not *variance*; Mitchell and Pilleboue measure variance but for rendering integrands,
not shape descriptors. **There is no published measurement of the run-to-run standard
deviation of a shape-distribution descriptor vector.** Producing one is cheap and is
itself a contribution.

Recipe, using QRCAD's existing machinery:

1. Pick ~10 parts spanning the dataset's face-count and aspect-ratio range.
2. For `K = 30` seeds, extract all 15 descriptors (vary only the `seed` in
   `[pipeline]`; the cache key already includes it, so this works without
   `--rebuild` hacks).
3. Report, per descriptor and per part:
   - per-dimension `std / mean` across the 30 runs,
   - the std of the **block-transformed, fused** vector (that is the thing the index
     actually sees — and the z-score step divides scalar dims by a database std, so
     a scalar dim with a small database spread gets its sampling noise amplified by
     `1/std`; this is the step most likely to be the real culprit),
   - the spread of the **cosine similarity** between runs: `1 - min_jk cos(v_j, v_k)`.
     This is the only number that matters for retrieval.
   - for comparison, the cosine to the *nearest wrong-class neighbour*. If
     run-to-run cosine spread is 10× smaller than the gap to the nearest wrong
     neighbour, **sampling noise is not the bottleneck and this whole line of work
     should be dropped.**
4. Repeat step 3 across re-tessellations of the same part (a remesh at 2×, 0.5×,
   0.25× face count) to separate the run-to-run term from the tessellation term.
   These are different problems with different fixes (§0) and conflating them will
   send the work in the wrong direction.
5. Then sweep `n_samples ∈ {5e3, 1e4, 2e4, 4e4, 8e4}` and `S ∈ {5e4, 2e5, 8e5}`
   independently and fit `log(var) ~ p·log(n)`. That gives QRCAD's actual `p` per
   descriptor, which is the number every rate claim above is a prediction of. If the
   measured `p` for `S` is steeper than for `n`, the tuple stage is the bottleneck
   and items 2/4 in §8 are the whole answer.

---

## Sources

All free-PDF URLs checked 2026-11-26. "Read" states what I actually extracted.

**Shape-distribution descriptors**

1. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2002). "Shape
   Distributions." *ACM Transactions on Graphics* 21(4), 807-832.**
   PDF: <https://www.cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf>
   Project page: <https://pixl.cs.princeton.edu/pubs/Osada_2002_SD/index.php>
   *Read: full text, §4.2 and §5.1 verbatim.*

2. **Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. (2001). "Matching 3D Models
   with Shape Distributions." *Shape Modeling International (SMI 2001)*, 154-166.**
   PDF: <https://graphics.stanford.edu/courses/cs468-01-fall/Papers/osada_funkhouser_chazelle_dobkin.pdf>
   *Read: targeted query on sampling/variance. Same N = 1024²/B = 1024/V = 64 text as
   the journal version; nothing extra.*

3. **Ip, C. Y., Lapadat, D., Sieger, L., Regli, W. C. (2002). "Using Shape
   Distributions to Compare Solid Models." *ACM Symposium on Solid Modeling and
   Applications (SM'02)*, 273-280.**
   PDF: <https://dl.acm.org/doi/pdf/10.1145/566282.566322>
   *Read: targeted query; got the m = 1024 / 523,776-pair passage and the
   importance-sampling rejection verbatim.*

4. **Ohbuchi, R., Minamitani, T., Takei, T. (2005). "Shape-similarity search of 3D
   models by using enhanced shape functions." *Int. J. Computer Applications in
   Technology* 23(2/3/4), 70-85.** (Conference version: *Theory and Practice of
   Computer Graphics (TPCG'03)*, 2003.)
   PDF: <http://www.kki.yamanashi.ac.jp/~ohbuchi/online_pubs/ijcat_2005_v23_nos2_3_4/ijcat_ohbuchi_web.pdf>
   *Read: full text; eq. 2 (per-face allocation), the Sobol/QRNS passage and the
   `N_p` sweep verbatim.*

5. **Kazhdan, M. *Shape Representations and Algorithms for 3D Model Retrieval*. PhD
   thesis, Princeton University.**
   PDF: <https://www.cs.jhu.edu/~misha/MyPapers/Thesis.pdf>
   *Read: only the sections firecrawl's query mode surfaced (§2.1.4, §4.2.6). Cited
   for framing D2 as the constant-order component of a 3D pair histogram, nothing more.*

**Monte Carlo variance theory**

6. **Mitchell, D. P. (1996). "Consequences of Stratified Sampling in Graphics."
   *SIGGRAPH '96*, 277-280.**
   PDF: <https://dl.acm.org/doi/pdf/10.1145/237170.237265>
   *Read: full text. The `O(N^(k/d-2))` and `O(N^(-1-2/d))` formulas and the 4D
   experiment (`p = 1.501`, `p = 1.245`) are from here.*

7. **Pilleboue, A., Singh, G., Coeurjolly, D., Kazhdan, M., Ostromoukhov, V. (2015).
   "Variance Analysis for Monte Carlo Integration." *ACM Transactions on Graphics*
   34(4) (SIGGRAPH 2015).**
   PDF: <https://hal.science/hal-01150268/file/variance_analysis_mc.pdf>
   Mirror: <https://perso.liris.cnrs.fr/david.coeurjolly/publication/pilleboue-15-variance/pilleboue-15-variance-lowres.pdf>
   *Read: full text; §7 (white noise / jittered / Poisson disk rates) and the step-profile
   analysis verbatim.*

8. **Owen, A. B. *Monte Carlo theory, methods and examples*, Ch. 8 "Variance
   reduction" (free draft).**
   PDF: <https://artowen.su.domains/mc/Ch-var-basic.pdf>
   *Read: targeted query. Antithetic `Var = (σ²/n)(1+ρ)` with `ρ<0` under
   all-coordinate monotonicity; proportional stratification; control variates;
   common random numbers.*

**Quasi-Monte Carlo on triangles and products of triangles**

9. **Basu, K., Owen, A. B. (2015). "Low Discrepancy Constructions in the Triangle."
   *SIAM Journal on Numerical Analysis* 53(2), 743-761.**
   PDF: <https://artowen.su.domains/reports/triangleqmc.pdf> · arXiv:1403.2649
   <https://arxiv.org/abs/1403.2649>
   *Read: abstract verbatim (`12/√N` for the extensible vdC construction;
   `O(log N / N)` for the rotated lattice). Did not read the body.*

10. **Basu, K., Owen, A. B. (2017). "Scrambled Geometric Net Integration Over General
    Product Spaces." *Foundations of Computational Mathematics* 17, 467-496.**
    PDF: <https://artowen.su.domains/reports/geonets.pdf> · arXiv:1503.02737
    <https://arxiv.org/abs/1503.02737>
    *Read: abstract verbatim (`Var = O(n^(-1-2/d)(log n)^(s-1))` for smooth
    integrands on `s`-fold products of `d`-dim domains, `o(1/n)` for any `L²`;
    "triangles (d=2) being of special interest"). Did not read the body.*

**Mesh sampling algorithms**

11. **Nehab, D., Shilane, P. (2004). "Stratified Point Sampling of 3D Models."
    *Eurographics Symposium on Point-Based Graphics*, 49-56.**
    PDF: <https://pixl.cs.princeton.edu/pubs/Nehab_2004_SPS/NehPhi04.pdf>
    *Read: full text, including Table 1 (timings) and Table 2 (PSB DCG per
    descriptor) verbatim.*

12. **Corsini, M., Cignoni, P., Scopigno, R. (2012). "Efficient and Flexible Sampling
    with Blue Noise Properties of Triangular Meshes." *IEEE TVCG* 18(6), 914-924.**
    PDF: <https://vcg.isti.cnr.it/Publications/2012/CCS12/TVCG-2011-07-0217.pdf>
    *Read: full text; §1, §3 (Monte Carlo pitfalls, Figs. 1-3) and §6.3 (timings)
    verbatim. Reference implementation is in MeshLab.*

13. **Quinn, J. A., Langbein, F. C., Martin, R. R. (2007). "Low-Discrepancy Point
    Sampling of Meshes for Rendering." *Eurographics Symposium on Point-Based
    Graphics*, 19-28.**
    PDF: <https://diglib.eg.org/bitstream/handle/10.2312/SPBG.SPBG07.019-028/019-028.pdf?sequence=1>
    *NOT READ — the Eurographics digital library served a cookie wall instead of the
    PDF. Everything I say about this paper is from the search-index snippet. Treat as
    a lead, not a source.*
    Related, free, not read: Quinn, J. A. (2009). *Low-discrepancy Point Sampling of
    2D Manifolds for Visual Computing*, PhD thesis, Cardiff University,
    <https://orca.cardiff.ac.uk/id/eprint/54868/1/U585257.pdf>; and
    Quinn, Langbein, Martin, Marshall, "Density-Controlled Sampling of Parametric
    Surfaces Using Adaptive Space-Filling Curves",
    <https://langbein.org/wp-content/uploads/2008/12/quinn2006.pdf>

14. **Ling, S., Madan, A., Sharp, N., Jacobson, A. (2025). "Uniform Sampling of
    Surfaces by Casting Rays." arXiv:2506.05268.**
    <https://arxiv.org/abs/2506.05268>
    *Read: abstract only. Includes blue-noise and stratified extensions and a
    moment-estimation application.*

15. Further blue-noise-on-surfaces leads, **abstracts only, not read**, listed for
    completeness since the team asked about dart throwing and farthest point:
    Cline, Jeschke, White, Razdan, Wonka, "Dart Throwing on Surfaces" (EGSR 2009);
    Wang et al., "Fast Generation of Poisson-Disk Samples on Mesh Surfaces by
    Progressive Sample Projection", PACM CGIT 2018, <https://dl.acm.org/doi/abs/10.1145/3233310>;
    Bowers, Wang, Wei, Maletz, "Parallel Poisson Disk Sampling with Spectrum Analysis
    on Surfaces", SIGGRAPH Asia 2010, <https://www.liyiwei.org/papers/sample-siga10/>;
    de Goes, Breeden, Ostromoukhov, Desbrun, "Blue Noise through Optimal Transport",
    SIGGRAPH Asia 2012, <https://www.geometry.caltech.edu/pubs/dGBOD12.pdf>;
    Zhang, Wonka et al., "Capacity Constrained Blue-Noise Sampling on Surfaces",
    C&G 2016, <http://peterwonka.net/Publications/pdfs/2016.C&G.Zhang.CapacityConstraint.pdf>;
    Ebeida et al., "A Simple Algorithm for Maximal Poisson-Disk Sampling in High
    Dimensions", EG 2012, <https://www.sandia.gov/files/samitch/files/eurographics_mps-final-with-appendix.pdf>;
    Guo et al., "A Simple Push-Pull Algorithm for Blue-Noise Sampling", TVCG 2017,
    <https://jianweiguo.net/publications/papers/2017_TVCG_pushpull.pdf>

**Cross-field (pair distance distributions computed exhaustively)**

16. **Zuo, X. et al. (2024). "Coordinate-based simulation of pair distance
    distribution functions for small and large molecular assemblies."**
    <https://pmc.ncbi.nlm.nih.gov/articles/PMC11460383/>
    *Read: abstract/snippet only. Cited solely as evidence that the scattering
    community computes `p(r)` exhaustively over all pairs rather than subsampling.*

**Surveys consulted for coverage (no numbers taken)**

17. Tangelder, J. W. H., Veltkamp, R. C. (2008). "A survey of content based 3D shape
    retrieval methods." *Multimedia Tools and Applications* 39, 441-471.
    <https://webspace.science.uu.nl/~veltk101/publications/art/mtap08.pdf>
18. Bustos, B., Keim, D., Saupe, D., Schreck, T., Vranić, D. (2005). "Feature-based
    similarity search in 3D object databases." *ACM Computing Surveys* 37(4).
    <https://bib.dbvis.de/uploadedFiles/105.pdf>

---

## What I could not find

Stated explicitly so nobody re-runs these searches:

- **No published measurement of the variance (run-to-run or tessellation-to-tessellation)
  of any Osada-style descriptor vector.** Osada, Ip and Ohbuchi all assert low
  variance without quantifying it.
- **No analytic or closed-form computation of D2 (or A3/D3/D4) for polygonal meshes.**
  Osada explicitly states analytic calculation is feasible only for special
  shape-function/model combinations.
- **No application of antithetic variates, control variates, or properly reweighted
  importance sampling to shape descriptors.** Ip et al. rejected importance sampling
  on an incorrect premise; Osada listed adaptive sampling as future work; nobody
  followed up that I can find.
- **No QMC-on-a-mesh-surface construction with a proven discrepancy bound.** Quinn et
  al. 2007 and Basu & Owen 2017 are the two closest, from opposite directions
  (heuristic on meshes vs. rigorous on products of triangles), and the gap between
  them is unclosed.
