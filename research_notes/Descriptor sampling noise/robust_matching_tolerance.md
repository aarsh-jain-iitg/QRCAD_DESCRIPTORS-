# Noise tolerance at the comparison / matching stage

Survey of how the 3D-shape / histogram-retrieval literature makes a **similarity
measure** robust to the fact that a descriptor is a *noisy estimate* — as opposed
to fixing the noise at the sampling stage.

Written for QRCAD: 15 descriptor blocks, 781 dims, histogram blocks compared by
Hellinger (√-transform → inner product = Bhattacharyya), scalar blocks z-scored
and compared by L2/cosine, histograms estimated from 2e4 Monte-Carlo surface
samples, everything stored as fixed-length vectors in FAISS and searched by
cosine / inner product.

Date: 2026-11-26. Search done with firecrawl (`firecrawl_search`,
`firecrawl_research_search_papers`, `firecrawl_scrape` on the PDFs).

Labelling used throughout:
**[CITED]** = stated or measured in a paper I actually read a chunk of.
**[MINE]** = my reasoning / elementary maths, not from a paper.
**[GAP]** = I looked and did not find the paper the question assumes exists.

---

## 0. The short version (the bottom line first)

1. **The system already has the main comparison-stage noise defence.** The
   √-transform + inner product *is* the variance-stabilising transform for
   count data, and it *is* RootSIFT. Measured benefit of exactly this move:
   mAP 0.515 → 0.581 on Oxford 105k **[CITED: Arandjelović & Zisserman 2012]**.
   Nothing else in this survey has a bigger measured effect per unit of work.

2. **The honest answer on the proposed "tolerance / dead-zone"** (threshold
   small per-dimension differences to zero before computing the distance):
   **no paper supports it, and it is the wrong sign.** Robust statistics
   truncates *large* residuals (outliers); a dead-zone truncates *small* ones.
   It destroys the triangle inequality, creates massive rank ties, and — the
   killer — in a 781-dim vector the signal that separates two similar parts is
   *also* small per-dimension. See §4. **[MINE, plus the absence of any hit in §4]**

3. **The honest answer on averaging 5–6 seeds:** statistically correct but
   strictly dominated. k independent runs cut σ by √k at k× the cost — the same
   as one run with k× the samples, which is cheaper (one `prepare_mesh`, one
   process spawn, one cache entry) **[CITED: Sutherland & Schneider 2015 for the
   Var ∝ 1/D result; MINE for the cost comparison]**. If you want variance
   reduction per sample, **stratified / low-discrepancy sampling** beats both
   and is free **[CITED: Owen 2003]**. See §5.

4. **The one genuinely promising untried idea, and it is nearly free:**
   cumulative-sum each 1-D histogram block before the √/L2 step. For 1-D
   histograms, L1-of-CDFs **is** the exact Earth Mover's Distance, and
   L2-of-CDFs (the Cramér distance) is an inner product on a transformed
   vector — so you get a true cross-bin metric *inside the existing FAISS
   cosine index*, at the cost of one `np.cumsum` per block. See §2.4.
   Caveat, and it is a real one: Osada et al. measured this and the CDF
   variants came out **slightly worse** than PDF L1 (46 % vs 49 % first tier)
   **[CITED: Osada et al. 2002, Table III]**. So: cheap to test, do not assume
   it wins.

5. **EMD proper is out of reach of the index** and the literature does not
   promise much anyway at this sample size. See §2.1 and §6.

---

## 1. Binning-stage smoothing (soft binning, KDE, Gaussian smoothing)

### 1.1 What it is

Three variants, in increasing cost:

- **Soft / linear binning**: a sample at value *x* lying a fraction *d* from a
  bin centre deposits weight (1−*d*) in that bin and *d* in the neighbour,
  instead of 1.0 in whichever bin it lands in.
- **Gaussian smoothing of the finished histogram**: convolve the bin vector with
  a small kernel. Equivalent to soft binning with a wider kernel, and is a
  **linear operator on the vector**.
- **KDE**: drop bins entirely, place a kernel on every sample, evaluate on a
  fixed grid. Equivalent to soft binning with a kernel of chosen bandwidth.
  (All three are the same operation at different widths.) **[MINE]**

### 1.2 What the literature actually says

**SHOT** (the most-cited 3D local descriptor built from histograms) uses
**quadrilinear interpolation** for exactly this reason: *"to avoid boundary
effects … and boundary effects that might arise from perturbations of the local
RF"*, with each count multiplied by (1−*d*) per dimension. SHOT then compares
descriptors with **plain Euclidean distance** and is the top performer across
three Gaussian-noise levels (σ = 10 %, 20 %, 30 % of mean mesh resolution).
**Crucially: the paper does not report an ablation of interpolation vs hard
binning** — no numbers, no curves. So SHOT establishes the technique as
standard practice, not its measured size.
**[CITED: Tombari, Salti & Di Stefano 2010 — read §"quadrilinear interpolation"
and the noise experiments; the absence of an ablation is also from reading it]**

Same pattern in SIFT (trilinear interpolation of gradient votes into
orientation/position bins) and in 3D-SIFT variants, where *"trilinear
interpolation is used to spread increments over neighboring bins, and the
histogram is smoothed via a standard 3D Gaussian kernel in order to reduce"*
sensitivity. Again: standard practice, no isolated measurement.
**[CITED: Toews & Wells 2012 (PMC3606671), snippet level only]**

**Rubner et al.'s controlled study is the closest thing to a measurement**, and
it says the binning details stop mattering once you have enough samples:
*"For marginal histograms, binning details often play a negligible role, but for
small sample sizes, too many bins may result in a severe degradation of
classification performance."* And on the regime split: for sample sizes ≥ 32²
(= 1024) *"the classical χ² test statistic and divergence measures (JD, KL)
perform best"*; the measures that win at small sample size are the ones with
built-in smoothing / cumulation.
**[CITED: Rubner, Puzicha, Tomasi & Buhmann 2001, read via targeted extraction]**

### 1.3 How much does it actually reduce sampling sensitivity — the arithmetic

**[MINE — this is the part no paper gives you, so here is the back-of-envelope.]**

With n = 2e4 samples in B = 32 bins, a bin holding probability p has count
sd = √(n p (1−p)); as a probability, sd(p̂) = √(p(1−p)/n). For p = 1/32,
sd(p̂) ≈ 0.00124 against p = 0.03125 → **~4 % relative noise per bin**.

Hard binning adds a *second*, different error: a sample within ε of a bin edge
is assigned entirely to one side. Under a rigid transform re-quantisation this
flips roughly (edge-adjacent fraction) of samples between neighbours. Soft
binning removes that term, and only that term. It does **not** reduce the
multinomial term above — a soft-binned histogram is still a sum of n random
weights. Linear binning turns bin-edge sensitivity from a step function into a
continuous one; it cannot beat 1/√n.

Which means: **soft binning fixes discontinuity, not variance.** That matches
what the project already learned empirically in DAD v2 (CLAUDE.md: hard bins
"flipped under rounding (11 % vector change on a rotated box)", fixed by soft
linear binning). That 11 % → small is the bin-edge term; the 4 %/bin multinomial
term is untouched by it. **[MINE, cross-checked against the repo's own note]**

**Gaussian smoothing *does* reduce variance**, by averaging neighbouring bins —
a width-w kernel cuts per-bin sd by roughly √w, at the cost of blurring real
structure by w bins. This is the standard bias/variance trade of density
estimation. Textbook rates: histogram MISE ~ O(n^(−2/3)), KDE ~ O(n^(−4/5)), so
KDE is asymptotically better at the same n. **[MINE / standard statistics]**
**[GAP: I found no 3D-shape-retrieval paper that swaps a hard histogram for KDE
and reports the retrieval delta. The KDE search returned only generic density-
estimation material.]**

### 1.4 Verdict for QRCAD

- Soft binning: **already done where it mattered** (DAD v2). Worth checking the
  other hard-binned blocks (d1, d2, triangle, d4, curvature, crs_r, phd, mts)
  use the same treatment — it is free and removes a discontinuity.
- Gaussian smoothing: **this is a linear map on the vector**, so it is 100 %
  compatible with a transform-once-then-inner-product index: fold the smoothing
  matrix into the existing block transform. Cost: one (B×B) matmul per block at
  build time, zero at query time. Benefit: unmeasured in this literature; test
  it, do not assume it. Risk: it is a low-pass filter, so it also removes
  discriminative detail — in Osada's test the *smoothest* shape functions (D3,
  D4) were the *worst* classifiers precisely because *"the inter-class diversity
  is also smaller"* **[CITED: Osada et al. 2002 §5.3]**. Over-smoothing is a
  real failure mode, not a hypothetical one.

---

## 2. Cross-bin distances

The family: a value that moved into the next bin should cost a little, not
count as a total mismatch. Hellinger / χ² / L1 / L2 are all bin-by-bin and
charge full price for a one-bin shift.

### 2.1 Earth Mover's Distance / Wasserstein

**What it is.** Minimum cost of transporting one histogram's mass into the
other's, given a ground distance between bins. Equals the optimal-transport /
Wasserstein distance. **[CITED: Rubner, Tomasi & Guibas 2000]**

**Cost — and this is the number that decides it for QRCAD.**
Pele & Werman timed every distance on the same descriptors:

| distance | SIFT desc (ms) | IDSC hist (µs) | 32×48 L*a*b* img (ms) |
|---|---|---|---|
| L2 | 0.011 | 0.14 | — |
| χ² | 0.013 | 0.34 | — |
| L1 | 0.011 | 0.32 | 3.2 |
| Bhattacharyya | 0.015 | 17.17 | — |
| Diffusion | 0.27 | 3.15 | — |
| QCN (quadratic-chi) | 0.15 | 6.41 | 20 |
| **EMD-L1** | **40** | **20.57** | — |
| **EMD (thresholded)** | **40** | **133.75** | **6000** |

**EMD is ~3600× slower than L2 on SIFT-sized vectors.**
**[CITED: Pele & Werman 2010, Table 2]**

Independently: exact EMD is O(N³ log N) in the bin count; a 1000-image
nearest-neighbour query took **63.92 s** under EMD vs **2.46 s** under a
linear-time approximation. **[CITED: Shirdhonkar & Jacobs 2008]**
Rubner et al. rank EMD's complexity as the highest of the nine measures they
evaluate, since *"it is necessary to solve a combinatorial optimization problem
… for each dissimilarity score"*. **[CITED: Rubner et al. 2001]**

**What it buys you, measured.** Much less than the folklore suggests, and
least of all in QRCAD's regime:

- **Rubner et al. 2001**: *"EMD performs exceptionally well with full
  distributions even for small histograms due to local binning"* — but for
  sample sizes ≥ 1024 the plain **χ² statistic and KL/JD win**. EMD's edge is a
  *small-sample, coarse-bin* edge. QRCAD runs 2e4 samples into 32–128 bins,
  i.e. firmly in the large-sample regime where that edge has already evaporated.
  **[CITED]**
- **Pele & Werman 2010**, shape classification with IDSC, AUC %:
  QCN 0.950 > KL 0.938 > **EMD-L1 0.917** > χ² 0.902 = EMD(thresh) 0.902 >
  Bhattacharyya 0.895 > L1 0.890 > Diffusion 0.880 > L2 0.873.
  The two cross-bin EMDs land *in the middle*, beaten by KL and by the
  (cheap, bin-by-bin-ish) quadratic-chi. **[CITED, Table 1]**
- **Osada et al. 2002**, 3D shape retrieval, 133 models, first tier:
  PDF L1 49 % > χ² 48 % > PDF L2 47 % > **CDF L1 46 %** > Bhattacharyya 45 % >
  CDF L2 44 % > CDF L∞ 43 % > PDF L∞ 42 %.
  **Note what CDF L1 is: for a 1-D histogram it is exactly the 1-D EMD.**
  So the one 3D-shape-retrieval paper that measured a cross-bin measure against
  bin-by-bin ones found the **cross-bin measure lost**, by 3 points.
  **[CITED, Table III — this is the single most directly relevant measurement
  I found for QRCAD and it is a negative result]**

**Index compatibility.** Exact EMD is not an inner product on any fixed
transform of the vector — it is the value of an LP that depends on both inputs
jointly. It therefore **cannot replace the FAISS metric**; it can only re-rank a
shortlist. **[MINE, standard]** Concretely for QRCAD: retrieve top-k' (say 200)
by cosine, then EMD the 200 and reorder. At 40 ms per pair per block that is
~8 s per query per histogram block — ~80 s across the 10 histogram blocks.
Not viable for the web app. **[MINE, arithmetic on Pele & Werman's timings]**

### 2.2 EMD-L1 and fast / thresholded EMD

**Ling & Okada 2007 (EMD-L1)**: exact EMD for an L1 ground distance, computed
on a tree formulation; *"formally, without any approximation, we prove that the
EMD-L1 formulation is equivalent to the original EMD with a L1 ground
distance"*, restricted to the taxicab metric. **[CITED: abstract + the
Gottschlich & Schuhmacher description of it]** Still 20–40 ms/pair in Pele &
Werman's timings. **[CITED]**

**Pele & Werman 2009 (fast and robust EMD)**: the key idea is a **thresholded
ground distance** — cap the ground distance at *T*, so moving mass beyond T
costs a flat T instead of growing. Note the direction: this is a **ceiling on
large discrepancies** (classic robustification against outliers / occlusion),
**not a floor that ignores small ones**. Remember this when reading §4.
**[CITED: title/abstract and the Pele & Werman 2010 references to it; the HUJI
PDF itself 502'd, so I have not read the body]**

### 2.3 Quadratic-form distance — and why this one *is* index-compatible

**What it is.** d(p,q)² = (p−q)ᵀ A (p−q), with A a bin-similarity matrix
(A_ij large when bins i and j are near each other). A one-bin shift costs
(1−A_adjacent) instead of full price. Original: Hafner, Sawhney, Equitz,
Flickner & Niblack, *Efficient color histogram indexing for quadratic form
distance functions*, IEEE TPAMI 17:729–736, 1995. **[CITED: reference confirmed
via citing works; I did not obtain the 1995 PDF itself]**

**Cost.** Rubner et al. rate QF "high" but below EMD; Pele & Werman time
QF^A2 at 0.05 ms vs L2's 0.011 ms — ~5×, not 3600×. **[CITED]**

**The important bit for QRCAD. [MINE, elementary linear algebra]**
A is symmetric PSD, so A = LᵀL (Cholesky). Then
(p−q)ᵀA(p−q) = ‖L(p−q)‖² = ‖Lp − Lq‖².
So **QF distance = ordinary Euclidean distance after the fixed linear map L.**
Transform each block's vector once by L at build time, L2-normalise, and the
existing FAISS cosine index computes a cross-bin distance with **zero query-time
overhead**. If A is a Gaussian bin-similarity matrix, L is a Gaussian-ish
smoothing operator — i.e. **§1's Gaussian smoothing and §2.3's quadratic-form
cross-bin distance are the same thing seen from two sides.** That is the single
cleanest way to get cross-bin tolerance into this architecture.

Caveat: there is a paper titled *"On (not) indexing quadratic form distance by
metric access methods"* (Skopal, 2011) whose premise is that QFD is awkward for
*metric* access methods. I could not retrieve it (CiteSeerX dead). My reading
is that it concerns metric-space indexes (M-tree etc.) where the metric is a
black box, which is a different problem from FAISS-over-a-transformed-vector —
but flag this as unverified. **[GAP]**

### 2.4 The 1-D special case: cumulative sums (the cheap win to test)

For a **1-D** histogram with a linear ground distance:
- EMD(p,q) = Σ_i |P_i − Q_i| where P, Q are the CDFs (L1 of cumulative sums).
- Σ_i (P_i − Q_i)² is the **Cramér / energy distance**, and it is an L2 distance
  on the transformed vector → **expressible as an inner product**, so it drops
  straight into FAISS. **[MINE, standard identity]**

QRCAD has ten histogram blocks and most are 1-D (d1, d2, d4's hist part, dad,
crs_r, mts; triangle and phd are 2-D, where it needs a 2-D variant). So:
`np.cumsum` per block → normalise → done. One line in the block transform.

The reason this is *not* a slam dunk: Osada et al. **tried it on 3D shape
distributions and it lost** (CDF L1 46 % / CDF L2 44 % vs PDF L1 49 %, nearest
neighbour 59 % vs 66 %) **[CITED, Table III]**. Their explanation is not given,
but note that cumulating makes every bin's error correlated with every earlier
bin's — the CDF's errors are a random walk, so the *tail* bins carry the
accumulated noise of all bins before them. **[MINE]** Mixed evidence → it is a
15-minute experiment with an existing `--eval` harness, so measure it.

### 2.5 Diffusion distance

**What it is.** Build a Gaussian pyramid of the **difference** histogram
(p−q) and sum the L1 norms across levels. A one-bin shift survives only at the
fine levels and is cheap at coarse ones. Linear time in bins. **[CITED: Ling &
Okada 2006, as described in Shirdhonkar & Jacobs 2008]**

**Important correction to a common belief:** Shirdhonkar & Jacobs state
diffusion distance *"is not an approximation to the EMD and may behave
differently"*, despite the similarity. **[CITED]**

**Measured:** Diffusion 0.880 AUC in Pele & Werman's shape test — **below
plain χ² (0.902) and only just above L2 (0.873)**. Cost 0.27 ms vs L2's 0.011
ms. **[CITED, Tables 1 and 2]** Adam, Kimmel & Rivlin (TPAMI 2009) advocate
cross-bin metrics *"instead of standard bin-wise metrics as the Bhattacharyya
or Kullback-Leibler metrics"* for segmentation — advocacy, in a different task
(curve evolution), not retrieval. **[CITED: abstract only]**

**Index compatibility:** the pyramid is linear in (p−q), but the **L1 norm at
each level is not** — so it is not an inner product. It would need re-ranking.
**[MINE]** Given it under-performs χ² in the one measurement I have, not worth
the re-ranking machinery.

### 2.6 Wavelet EMD — the cross-bin distance that *is* index-compatible

**This is the most useful single paper I found for the FAISS constraint.**

Shirdhonkar & Jacobs embed EMD into a **weighted L1 space via wavelet
coefficients**: wemd(p) = Σ_λ 2^(−j(1+n/2)) |p_λ|, i.e. wavelet-transform the
difference histogram, scale coefficients by level, keep the largest coefficients
making up 95 % of the L1 norm, and **the EMD becomes the plain L1 distance
between these fixed-length coefficient vectors.** Reported:

- **O(N)** in bin count, vs O(N³ log N) exact.
- Comparison *"about as fast as normal Euclidean distance or χ² statistic"*:
  0.11 ms vs EMD's 63 ms on 16³ histograms.
- Normalised RMS error vs exact EMD: **18 %** (Indyk–Thaper's randomised L1
  embedding: 43 %).
- *"Wavelet EMD and EMD have almost the same performance"* on leave-one-out
  retrieval ROC, *"outperforming EMD-L1 and Indyk & Thaper's method"*.
- Less likely than Indyk–Thaper to **reverse the order** of two distances —
  which is the property that matters for ranking.
- NN query on 1000 images: EMD 63.92 s → Indyk–Thaper 22.51 s → **WEMD 2.46 s**.

**[CITED: Shirdhonkar & Jacobs, CVPR 2008, read via targeted extraction]**

**For QRCAD [MINE]:** this is a transform-once-then-compare scheme, so it fits
the architecture — with one wrinkle: the comparison is **weighted L1, not inner
product**. FAISS `IndexFlat` supports `METRIC_L1`, but HNSW/IVF do not support
it well, so you would be on brute-force flat search or on a shortlist re-rank.
Also the coefficient vector is sparse-but-variable-length per shape; you would
need to fix the support set (keep all coefficients, not the top 95 %) to get a
fixed-length dense vector. Both are solvable. Rank this as "the right answer if
a cross-bin metric turns out to matter", i.e. only after §2.4 shows cumulation
helps at all.

### 2.7 Quadratic-Chi — cross-bin *and* variance-aware

Pele & Werman's QC family is the bridge between §2 (cross-bin) and §3
(statistical). Definition:

QC^A_m(P,Q) = √( Σ_ij  ((P_i−Q_i)/(Σ_c (P_c+Q_c)A_ci)^m) · ((P_j−Q_j)/(Σ_c (P_c+Q_c)A_cj)^m) · A_ij )

In words: a quadratic-form distance (cross-bin, via A) with a **cross-bin
χ²-like denominator**. Their motivation is exactly the noise argument:
*"in many natural histograms, the difference between large bins is less
important than the difference between small bins and should be reduced.
Bin-to-bin and standard cross-bin distances (like L1, L2, QF, and EMD) do not
reduce the effect of large bins."* **[CITED]**

**Measured: best in their table (AUC 0.950) and 0.15 ms — 270× faster than
EMD's 40 ms.** **[CITED, Tables 1–2]**

**Index compatibility [MINE]:** the denominator depends on P+Q, so QC is **not**
an inner product on a fixed transform. Shortlist re-ranking only. But at
0.15 ms/pair, re-ranking 200 candidates × 10 blocks ≈ 0.3 s — unlike EMD, this
is actually affordable if you ever want a re-ranking stage. Note the project
already has a re-ranking stage planned (DOCS/BLR_PLAN.md).

---

## 3. The statistical view: treating a histogram as a multinomial estimate

### 3.1 This question has a clean and slightly deflating answer

**The √-transform QRCAD already uses *is* the variance-normalisation.**

A histogram of n samples is Multinomial(n, p). Var(p̂_i) = p_i(1−p_i)/n, which
depends on p_i — so raw bins have unequal noise and L2 over-weights big bins.
The **variance-stabilising transform** for this family is the square root:
Var(√p̂_i) ≈ 1/(4n), **independent of p_i**. (Bartlett 1936, Anscombe 1948;
this is the textbook result behind √-counts in Poisson/multinomial work.)
**[MINE for the application, standard statistics for the result; the
variance-stabilising-transform searches returned only generic VST material, so
treat the Bartlett/Anscombe attribution as textbook rather than verified-here]**

Consequences, and they are the main point of this section:
- **Euclidean distance on √-transformed bins already weights every bin by the
  inverse of its sampling sd.** There is nothing left to gain from a
  hand-rolled "divide each bin by its estimated variance" step — it is the same
  estimator. **[MINE]**
- This is precisely why Hellinger and χ² behave almost identically in practice.
  Arandjelović & Zisserman built the explicit χ² feature map and report they
  *"find little difference in performance from that of the Hellinger kernel"*.
  **[CITED]**
- And why RootSIFT works: *"the Euclidean distance between the original SIFT
  vectors can be dominated by these large values. After the mapping the distance
  is more sensitive to the smaller bin values."* Measured: Oxford 105k tf-idf
  mAP **0.515 → 0.581**, and with spatial re-ranking **0.581 → 0.642**, *"at
  virtually no additional cost, and no additional storage"*. Also 0.707 → 0.720
  on Paris 6k against a strong published baseline. **[CITED: Arandjelović &
  Zisserman, CVPR 2012]**

So on this question: **QRCAD is already at the state of the art, and the
state of the art is one line of code it already has.**

### 3.2 χ² as a test statistic, and likelihood-ratio tests

Rubner et al. classify their nine measures into *heuristic* (L_p, histogram
intersection, weighted-mean-variance), *nonparametric test statistics*
(Kolmogorov–Smirnov, Cramér/von Mises, **χ²**), *information-theoretic*
(KL, Jeffrey divergence), and *ground-distance* (QF, EMD). The χ² statistic
here is literally the hypothesis-test statistic repurposed as a distance, and
it is one of the two winners in the large-sample regime. **[CITED]**

A fully worked bin-resolved multinomial framework does exist, outside vision:
a bin-wise **standardised Z-score** per bin using pooled multinomial variance,
Pearson χ² for the global difference, and a **bootstrap-calibrated simultaneous
threshold** on max_i |Z_i| so that *"a bin is classified as significantly
different only when its observed probability-mass difference is too large to be
plausibly explained by random sampling variability"* (B = 10k–40k bootstrap
replicates). **[CITED: Schmidt group, "A bin-resolved statistical framework for
comparing particle size distributions", Univ. Ulm]**

**For QRCAD [MINE]:** this is the rigorous version of what the user is reaching
for, and note what it does *not* do — it does not zero out small differences in
a distance. It produces a **hypothesis test** ("are these two histograms the
same distribution?"), which is a *binary* answer. A retrieval system needs a
*total order* over the database, and a test statistic that saturates (everything
below threshold reads "indistinguishable") produces ties, not a ranking. The
usable part is the Z-score standardisation — which, per §3.1, the √-transform
already approximates. Also note: at n = 2e4, χ²/LRT tests have enormous power
and will declare *almost every* pair of distinct CAD parts significantly
different, so the test's verdict carries no ranking information.
**[GAP: I found no paper using a likelihood-ratio test between two sampled
histograms as a retrieval distance. I believe the reason is the above: it is
the wrong shape of output for ranking.]**

---

## 4. Does a "tolerance" / dead-zone actually help? — the straight answer

### The proposal

Before computing the distance, set |p_i − q_i| to 0 whenever it is below some
ε (e.g. "within sampling noise"), then compute the distance on what's left.

### Answer: no. This is not a technique in this literature, and the direction
### is backwards.

**The literature evidence is an absence, and I looked for it.** I searched for
ε-insensitive distances, dead-zone thresholding of descriptor differences,
truncation of small residuals before distance computation, and the effect on
triangle inequality and ranking. **Nothing in retrieval or shape matching does
this.** The hits were ε-insensitive *loss* in SVM regression (a training
objective, not a retrieval distance) and generic triangle-inequality-violation
literature. **[GAP, deliberately reported as a negative result — this is the
honest answer the question asked for]**

**What the literature *does* truncate is the other end.** Pele & Werman's
"robust" EMD caps the ground distance at T, so *large* discrepancies stop
growing. That is classic robust statistics: bound the influence of outliers.
**[CITED]** SIFT's own normalisation clips large components for the same reason.
**[CITED, Wikipedia/SIFT summary]** Note both clip the **top**. A dead-zone
clips the **bottom** — which has no precedent and no theory behind it.

### Why it fails, specifically

**[MINE, and I'd defend each of these.]**

1. **It breaks the triangle inequality, hence the index.** With d_ε(x,y) =
   Σ_i [|x_i−y_i| > ε]·|x_i−y_i|, take ε = 0.1 and three scalars
   x=0, y=0.09, z=0.18: d(x,y)=0, d(y,z)=0, d(x,z)=0.18 > 0+0. You lose
   identity-of-indiscernibles too (distinct vectors at distance 0), so you get
   a **non-metric with intransitive "equality"**. FAISS's HNSW graph
   construction and PCA both assume a proper inner-product/metric geometry; a
   dead-zone cannot be expressed as a transform of the stored vector at all
   (it depends on the *pair*), so **it cannot live in the index** — it would be
   re-ranking only, like EMD, with none of EMD's justification.

2. **The signal is the same size as the noise you'd be deleting.** This is the
   fatal one. QRCAD's vector is L2-normalised to 1 across 781 dims, so a typical
   component is ~0.036. At 4 %/bin sampling noise (§1.3), per-dimension noise is
   ~0.0014. Two *different but similar* CAD parts — a M6 bolt vs a M8 bolt, say
   — also differ by small amounts in most dimensions; the discrimination lives
   in the **accumulation of many small consistent differences**, which is
   exactly what the L2/cosine sum is for. An ε large enough to suppress noise
   suppresses that too. You would be throwing away the signal that distinguishes
   near-duplicates, i.e. degrading precisely the queries that matter most in CAD
   retrieval (find the part most like this one).

3. **It cannot create information.** Thresholding is a deterministic function of
   the already-noisy difference. It adds no data; it can only discard. A
   per-dimension difference of 0.0009 is *mostly noise plus a little signal*;
   zeroing it deletes the little signal and keeps zero. Averaging over 781 dims
   already suppresses independent noise by ~√781 ≈ 28× relative to a single
   dimension — the aggregate distance is far less noisy than any one term, which
   is the whole reason bin-by-bin distances work at all despite noisy bins.

4. **It creates ties, and ties are worse than small errors.** Mass-zeroing
   differences makes many database items land at identical distances; the
   ranking among them then falls to whatever `argsort` does. A noisy but
   continuous score gives a *mostly* correct order; a saturated score gives an
   arbitrary one.

5. **If the goal is "do not report differences below noise", that is a
   reporting/UI decision, not a metric change.** The right place for it is
   §7: compute the self-distance baseline, and in the report show a band
   ("hits within noise of each other"). This gives the user the honest
   uncertainty without corrupting the ranking.

**The nearest legitimate relative** of the idea, and the thing to build if the
intuition must be honoured: **shrinkage, not thresholding.** Soft-threshold /
James–Stein style shrinkage (scale down small components rather than zeroing
them) is continuous and keeps ordering information. But soft-thresholding each
*vector* is a fixed per-vector transform, so it *is* index-compatible — and note
that **the √-transform is already a shrinkage that compresses large bins and
expands small ones**, in the direction the variance argument says is correct
(§3.1). You already have the principled version. **[MINE]**

---

## 5. Ensemble / averaging over multiple random seeds

### The maths, stated plainly

k independent descriptor estimates, each from n samples, averaged:
- bias: unchanged (both are unbiased).
- sd: σ/√k.
- cost: k × (sampling + descriptor compute).

One run with k·n samples:
- bias: unchanged.
- sd: σ/√k — **identical**.
- cost: k × (sampling + descriptor compute) **minus** (k−1) × fixed overhead
  (mesh load, weld, repair, `prepare_mesh`, process spawn, cache write, and for
  several blocks a per-run setup like the neighbour search in curvature or the
  BVH build in mts).

**So k seeds is the same accuracy at strictly higher cost.** For QRCAD the fixed
overhead is not small — `prepare_mesh` runs once per file and is shared across
all 15 descriptors today; a 6-seed scheme pays it 6 times, or needs restructuring
to avoid that. Plus 6× the cache entries and a cache-key scheme change
(`seed` is in the pipeline hash, so 6 seeds = 6 distinct keys per
(file, descriptor)). **[MINE, with reference to the repo's own data flow]**

The exception where ensembling *is* right: when the per-run cost is dominated by
something that does **not** scale with n (e.g. you can only draw n samples per
run for a hard architectural reason), or when you want the **spread** across
seeds as an output. The second is genuinely useful here — see §7.

### Literature support

The relevant general result is in the randomised-features literature:
for a Monte-Carlo feature approximation with D draws,
Var(s̃(Δ)) = (1/D)[1 + k(2Δ) − 2k(Δ)²] — **variance exactly ∝ 1/D**, with
exponential (Bernstein) concentration about the mean, and a "wimpy variance"
σ²_f̃/2 = σ²_w/D. **[CITED: Sutherland & Schneider, "On the Error of Random
Fourier Features", UAI 2015, read the variance section]** Original framing:
Rahimi & Recht, NIPS 2007. **[CITED, reference]** This is the formal statement
that more draws (whether you call them "one run with more samples" or "averaged
runs") buy you 1/√D and nothing better. **[MINE for the equivalence; the paper
states the 1/D variance]**

**[GAP: I found no shape-descriptor paper that runs the multi-seed-averaging
experiment and reports the retrieval delta. Osada et al. come closest — they
chose n = 1024² = ~1.05e6 samples per histogram explicitly to "err on the side
of robustness", i.e. they solved the problem by raising n, not by averaging
runs. **[CITED]** Note that is **50× more samples than QRCAD's 2e4**, which is
itself the most actionable number in this whole document.]**

### The better answer: variance reduction per sample

If you want lower variance at the same sample count, **stratify**. Stratified
sampling *"cannot have higher variance than"* uniform MC and is strictly lower
whenever the strata means differ; low-discrepancy (QMC) sequences converge close
to O(1/N) rather than O(1/√N). **[CITED: Owen, "Quasi-Monte Carlo Sampling",
SIGGRAPH 2003 course notes §1.2–1.4; QMC rate from standard references]**
For surface sampling specifically: *"Fast Low-discrepancy Sampling of Parametric
Surfaces and Meshes"* exists and cites Osada et al. **[CITED: reference only,
PDF not read]**

**For QRCAD [MINE]:** the current sampler picks a triangle with probability ∝
area via binary search on the cumulative-area array, then a uniform point in it.
Making this a **stratified draw** — walk the cumulative-area array in n equal
steps with one jittered offset, instead of n independent uniform draws — is a
few-line change, costs nothing, and reduces the variance of every area-weighted
block at once (d1, d2, triangle, d4, ncf, curvature, crs_r, crs_a, mts). This is
a sampling-stage fix, so strictly out of this document's scope, but it is the
answer to the question that motivated the multi-seed proposal.

---

## 6. What noise level actually matters, and the self-distance baseline

### What's measured in the literature

- **Osada et al. 2002's robustness experiment is the closest thing to a
  self-distance study.** 10 models × 9 variants (original + scale ×10,
  anisotropic scale, rotate 45°×3, mirror ×3, shear, 1 % vertex noise, delete
  5 % of polygons, insert 5 % of polygons) = 90 models. Result: the D2
  distributions of the 9 variants of a model plot as **one visually single
  "thick" curve** — *"only ten distinct curves are apparent"* — and the 90×90
  dissimilarity matrix shows clean 9×9 blocks, so *"all 9 variants of every
  shape match each other better than they match any other shape"* and a NN
  classifier is **100 % correct** on that set. **[CITED]** That is the
  statement you want: **intra-identity (noise) distance ≪ inter-shape
  distance** at their sample count. They did not publish the numeric ratio.
- Mesh simplification 70,000 → 600 triangles: *"the shape distributions vary
  slightly … but not significantly when compared to differences between the
  original models."* **[CITED]**
- Then on the *hard* 133-model, 25-class database the same method gets only
  49 % first tier **[CITED]** — i.e. **the limiting factor was never sampling
  noise; it was descriptor discriminability.** This is the most important
  framing fact in the whole document for QRCAD: Osada's noise floor was
  demonstrably far below the error floor.
- **Rubner et al.** supply the one quantitative noise-regime statement I found:
  the ranking of distance measures *changes* with sample size, with ≥ 32²
  samples being the regime where χ²/KL/JD win and where binning details stop
  mattering. **[CITED]**
- **SHOT** measures performance vs noise σ ∈ {10 %, 20 %, 30 %} of mesh
  resolution — but that is *geometric* noise, not *estimation* noise, and the
  question here is the latter. **[CITED]**

**[GAP: I found no paper that reports "self-distance" (the distance between two
independent stochastic estimates of the *same* shape) as a published baseline
number for a shape descriptor, nor a curve of retrieval accuracy vs descriptor
estimation noise. SHREC tracks and the Guo et al. IJCV 2016 descriptor
evaluation measure robustness to geometric nuisances, not to the descriptor's
own sampling variance. Both the Guo IJCV paper and the Ling & Okada CVPR'06
PDF were paywalled/404 and I could not read them.]**

### So: do it yourself. This is the measurement that should precede every other
### change in this document.

**[MINE — the protocol, sized for QRCAD's existing harness]**

1. For ~30 representative parts, extract every descriptor with 6 seeds.
2. Per block, compute the **self-distance distribution**: cosine distance
   between pairs of independent estimates of the same part, in the *fused,
   post-transform* space the index actually uses.
3. Compute the **inter-shape distance distribution**: same-class pairs, and
   nearest-different-class pairs.
4. The number that decides everything: **noise-to-gap ratio** =
   median(self-distance) ÷ median(distance to the 1st and 10th true neighbour).
   - If ≲ 0.1 (very likely, given Osada's result at 50× the samples): **sampling
     noise cannot be changing your rankings, and every technique in this
     document is irrelevant to your accuracy.** Stop, and go work on
     discriminability (which is what BLR_PLAN.md is for).
   - If ≈ 0.5 or worse for a *specific* block, that block is under-sampled.
     Fix is §5's stratification or simply raising `n_samples` for that block
     — not a metric change.
5. **Rank stability** is the directly relevant quantity and is cheap: run the
   same query with 6 seeds, measure Kendall-τ / top-10 set overlap across the 6
   result lists. If top-10 is identical across seeds, the "tolerance" question
   is answered empirically: there is no ranking instability to fix.

The repo already has `--eval` and a seeded RNG per (seed, descriptor name), so
this is a small script over the existing cache, not new infrastructure.

---

## 7. Index-compatibility summary (the FAISS constraint)

| Technique | Fits "transform once → inner product"? | Query cost vs now | Measured benefit in the literature |
|---|---|---|---|
| √ / Hellinger transform | **Yes — already in place** | 0 | mAP 0.515→0.581 **[CITED]** |
| Soft / linear binning | Yes (build-time only) | 0 | Universal practice, no isolated ablation found **[CITED/GAP]** |
| Gaussian smoothing of bins | **Yes** (fold into block transform) | 0 | Not measured for shape retrieval **[GAP]** |
| Quadratic-form distance | **Yes**, via A = LᵀL then L2 | 0 | ~0.897 AUC vs L2 0.873 **[CITED]** |
| Cumsum (CDF) then L2 = Cramér | **Yes** | 0 | Osada: CDF L2 44 % vs PDF L1 49 % — **lost** **[CITED]** |
| Cumsum then L1 = exact 1-D EMD | L1 only (FlatL1, no HNSW) | ~same flat | Osada: CDF L1 46 % vs PDF L1 49 % — **lost** **[CITED]** |
| Wavelet EMD (WEMD) | Yes-ish — weighted **L1**, needs fixed support | ~same as L2 if flat | ≈ EMD accuracy, 18 % RMS error, 26× faster NN **[CITED]** |
| χ² distance | No (denominator depends on pair) | re-rank; 0.013 ms/pair | ties/beats Hellinger **[CITED]** |
| Quadratic-Chi (QC) | No | re-rank; 0.15 ms/pair | **best in table, AUC 0.950** **[CITED]** |
| Diffusion distance | No | re-rank; 0.27 ms/pair | 0.880 — **below χ²** **[CITED]** |
| EMD / EMD-L1 | **No** | re-rank; 20–40 ms/pair ⇒ ~80 s/query across 10 blocks | mid-table (0.902–0.917) **[CITED]** |
| Per-dimension dead-zone | **No** (pairwise, non-metric) | re-rank | **no supporting literature found** **[GAP]** |
| Averaging k seeds | Yes (it's just the vector) | 0 at query, k× at build | no shape-descriptor study found; σ/√k is the ceiling **[CITED/GAP]** |

---

## 8. Recommendation for QRCAD, in priority order

1. **Measure the self-distance and the rank stability first** (§6). Everything
   else is unjustified until you know whether sampling noise moves your
   rankings at all. Strong prior, from Osada's 100 %-correct variant
   experiment at 50× the sample count, that it does not. **[MINE, grounded in
   CITED]**
2. **Keep the Hellinger transform.** It is the variance-normalised comparison
   the "statistical view" question asks for, and it is the best-measured
   cheap win in the literature. **[CITED]**
3. **Reject the dead-zone.** §4. If the motivation is honest reporting of
   uncertainty, add a "within noise" band to `report.py` using the §6
   self-distance number.
4. **Reject the 6-seed averaging** as an accuracy measure; it is σ/√k at k×
   cost, identical to raising `n_samples`. **But do** run 6 seeds *once*, as a
   diagnostic, to produce the §6 numbers. If any block is genuinely
   under-sampled, raise its `n_samples` (Osada used ~1e6) or stratify the
   sampler. **[MINE / CITED]**
5. **If and only if step 1 shows real instability**, the cheap experiments in
   order of cost: (a) Gaussian smoothing folded into the block transform —
   free, index-compatible, zero query cost; (b) `cumsum` per 1-D block before
   √/L2 — free, index-compatible, but Osada measured it losing; (c) χ² or
   Quadratic-Chi as a **re-ranker** over the cosine shortlist, at 0.013–0.15 ms
   per pair, reusing the re-ranking slot BLR_PLAN.md already plans. **Not EMD**
   — 40 ms/pair is ~80 s per query across the histogram blocks.
6. **Variance reduction belongs at the sampler, not the metric**: stratified /
   jittered walk of the cumulative-area array instead of n independent uniform
   draws. Few lines, helps nine blocks, strictly lower variance.
   **[CITED: Owen 2003 for the guarantee]**

---

## 9. Full citations

Free-PDF URLs verified at time of writing unless noted.

**Core — histogram distances and their measured comparison**

1. Osada, R., Funkhouser, T., Chazelle, B., Dobkin, D. **"Shape Distributions."**
   *ACM Transactions on Graphics* 21(4):807–832, 2002.
   https://www.cs.princeton.edu/~chazelle/pubs/ShapeDistributions.pdf
   *(The single most relevant paper. §4.2 sampling density, §4.3 the eight
   dissimilarity measures, §5.1 the 90-model robustness experiment, Table III
   the measured comparison of χ²/Bhattacharyya/PDF-L_N/CDF-L_N. CDF L1 = 1-D
   EMD and it lost. Read in full via extraction.)*

2. Rubner, Y., Puzicha, J., Tomasi, C., Buhmann, J. M. **"Empirical Evaluation
   of Dissimilarity Measures for Color and Texture."** *Computer Vision and
   Image Understanding* 84(1):25–43, 2001 (ICCV 1999 version:
   *"Empirical evaluation of dissimilarity measures for color and texture"*).
   http://ai.stanford.edu/~rubner/papers/rubnerCviu01.pdf
   also https://www.math.ucdavis.edu/~saito/data/emd/puzicha-buhmann-rubner-tomasi.pdf
   *(Nine measures across sample sizes and bin counts. The large-sample-regime
   finding — χ²/KL/JD win at ≥ 1024 samples, EMD's edge is at small samples —
   is the key result for QRCAD. Read via targeted extraction.)*

3. Rubner, Y., Tomasi, C., Guibas, L. J. **"The Earth Mover's Distance as a
   Metric for Image Retrieval."** *International Journal of Computer Vision*
   40(2):99–121, 2000. (Origin of EMD in retrieval; cited throughout the
   above. PDF not independently retrieved in this session.)

4. Pele, O., Werman, M. **"The Quadratic-Chi Histogram Distance Family."**
   *ECCV 2010*, LNCS 6312:749–762.
   https://www.researchgate.net/profile/Ofir-Pele/publication/221304451_The_Quadratic-Chi_Histogram_Distance_Family/links/592d5d5c0f7e9beee7254732/The-Quadratic-Chi-Histogram-Distance-Family.pdf
   *(QC definition; the AUC table ranking 15 distances; Table 2's timings —
   the 40 ms EMD vs 0.011 ms L2 number. Read via targeted extraction.)*

5. Pele, O., Werman, M. **"Fast and Robust Earth Mover's Distances."**
   *ICCV 2009*, 460–467. https://www.cs.huji.ac.il/~werman/Papers/ICCV2009.pdf
   *(Thresholded ground distance. NOTE: this URL 502'd for me; the content
   attributed to it here comes from the ECCV 2010 paper's references and from
   search snippets, not from reading the body. Mirror:
   https://www.researchgate.net/publication/224135940_Fast_and_Robust_Earth_Mover's_Distances )*

6. Ling, H., Okada, K. **"An Efficient Earth Mover's Distance Algorithm for
   Robust Histogram Comparison"** (EMD-L1). *IEEE TPAMI* 29(5):840–853, 2007.
   doi:10.1109/TPAMI.2007.1058, PMID 17356203.
   *(Abstract read; full text not available to me. Exact EMD for L1 ground
   distance, restricted to the taxicab metric.)*

7. Ling, H., Okada, K. **"Diffusion Distance for Histogram Comparison."**
   *CVPR 2006*, 1:246–253.
   *(**[GAP]** No free PDF located — author page 404s, ACM paywalled. What this
   document says about diffusion distance comes from Shirdhonkar & Jacobs's
   description of it and from Pele & Werman's measurements of it.)*

8. Shirdhonkar, S., Jacobs, D. W. **"Approximate Earth Mover's Distance in
   Linear Time."** *CVPR 2008*.
   https://home.ttic.edu/~ssameer/Research/Papers/WEMD_CVPR08.pdf
   *(Wavelet EMD: the index-compatible cross-bin distance. O(N), 18 % RMS error
   vs exact EMD, 0.11 ms vs 63 ms, 2.46 s vs 63.92 s NN query, and the explicit
   statement that diffusion distance is not an EMD approximation. Read via
   targeted extraction. Most valuable paper for the FAISS constraint.)*

9. Hafner, J., Sawhney, H. S., Equitz, W., Flickner, M., Niblack, W.
   **"Efficient Color Histogram Indexing for Quadratic Form Distance
   Functions."** *IEEE TPAMI* 17(7):729–736, 1995.
   *(Origin of the quadratic-form histogram distance. Reference confirmed via
   citing works; PDF not retrieved.)*

10. Skopal, T. **"On (not) Indexing Quadratic Form Distance by Metric Access
    Methods."** 2011. *(**[GAP]** CiteSeerX link dead. Title suggests caveats
    about indexing QFD in metric access methods; I could not verify whether
    they apply to the transform-then-L2 approach in §2.3.)*

11. Cha, S.-H., Srihari, S. N. **"On Measuring the Distance Between
    Histograms."** *Pattern Recognition* 35(6):1355–1370, 2002.
    http://www.cedar.buffalo.edu/~srihari/papers/PRJ02-DM.pdf
    *(Taxonomy of nominal / ordinal / modulo histogram distances including
    match distance. Found via search; not read in this session.)*

12. Adam, A., Kimmel, R., Rivlin, E. **"On Scene Segmentation and
    Histograms-Based Curve Evolution."** *IEEE TPAMI* 31(9):1708–1714, 2009.
    doi:10.1109/TPAMI.2009.21
    *(Advocates cross-bin metrics such as EMD over Bhattacharyya/KL — but for
    curve evolution, not retrieval. Abstract only.)*

13. Gottschlich, C., Schuhmacher, D. **"The Shortlist Method for Fast
    Computation of the Earth Mover's Distance…"** *PLoS ONE* 9(10):e110214,
    2014. https://pmc.ncbi.nlm.nih.gov/articles/PMC4195716/
    *(Open access. Faster exact EMD solver; useful if EMD re-ranking is ever
    actually built. Abstract + relevant passages read.)*

14. Cuturi, M. **"Sinkhorn Distances: Lightspeed Computation of Optimal
    Transportation Distances."** *NIPS 2013*. arXiv:1306.0895.
    https://arxiv.org/abs/1306.0895
    *(Entropic-regularised OT via matrix scaling, orders of magnitude faster
    than LP solvers; still pairwise, so still re-ranking-only. Abstract read.)*

**The variance-normalisation / Hellinger thread**

15. Arandjelović, R., Zisserman, A. **"Three Things Everyone Should Know to
    Improve Object Retrieval"** (RootSIFT). *CVPR 2012*, 2911–2918.
    https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/arandjelovic12.pdf
    *(The measured value of the exact transform QRCAD already uses: L1-normalise
    then √ each element, so Euclidean distance = Hellinger kernel. mAP
    0.515→0.581 (Oxford 105k), 0.581→0.642 with re-ranking, 0.707→0.720 (Paris
    6k). Also: the χ² feature map gives "little difference in performance".
    §3 read in full via extraction.)*

16. **Variance-stabilising transform for multinomial / Poisson counts**:
    Bartlett, M. S. (1936); Anscombe, F. J. (1948). Standard result:
    Var(√p̂) ≈ 1/(4n), independent of p. **[Textbook attribution — I did not
    retrieve these originals; my VST searches returned only modern
    applications. Treat as standard statistics, not as verified here.]**

17. Schmidt group (Univ. Ulm). **"A Bin-Resolved Statistical Framework for
    Comparing Particle Size Distributions."**
    https://www.mathematik.uni-ulm.de/stochastik/personal/schmidt/publications/statistical_framework.pdf
    *(The rigorous multinomial treatment: per-bin standardised Z-scores with
    pooled multinomial variance, Pearson χ² globally, bootstrap-calibrated
    simultaneous threshold on max|Z_i|. Outside vision, but it is the
    "noise-aware comparison of two sampled histograms" the question asks for —
    and it yields a hypothesis test, not a ranking. Read via extraction.)*

**Soft binning in 3D descriptors**

18. Tombari, F., Salti, S., Di Stefano, L. **"Unique Signatures of Histograms
    for Local Surface Description"** (SHOT). *ECCV 2010*.
    https://scispace.com/pdf/unique-signatures-of-histograms-for-local-surface-dbxl9xe6lq.pdf
    *(Quadrilinear interpolation explicitly "to avoid boundary effects";
    (1−d) weights per dimension; L1-normalise the whole descriptor for density
    robustness; compared with plain Euclidean distance; noise experiments at
    σ = 10/20/30 % of mesh resolution. No interpolation-vs-hard-binning
    ablation. Read via extraction.)*

19. Toews, M., Wells, W. M. III. **"Efficient and Robust Model-to-Image
    Alignment Using 3D Scale-Invariant Features."** *Medical Image Analysis*,
    2012. https://pmc.ncbi.nlm.nih.gov/articles/PMC3606671/
    *(Trilinear interpolation plus 3D Gaussian smoothing of the histogram to
    reduce binning sensitivity. Snippet only.)*

20. Aldoma, A. et al. **"Point Cloud Library: Three-Dimensional Object
    Recognition and 6 DoF Pose Estimation."** *IEEE RAM*, 2012.
    https://www.cs.utexas.edu/~jsinapov/teaching/cs378/readings/W10/06299166.pdf
    *(Confirms quadrilinear interpolation as the shipped PCL practice.
    Snippet only.)*

**Variance of randomised estimates / sampling**

21. Sutherland, D. J., Schneider, J. **"On the Error of Random Fourier
    Features."** *UAI 2015*.
    https://auai.org/~w-auai/uai2015/proceedings/papers/168.pdf
    *(Explicit Var ∝ 1/D for a D-draw Monte-Carlo feature estimate, plus
    Bernstein concentration. The formal basis for "k draws buys σ/√k and
    nothing more". Variance section read.)*

22. Rahimi, A., Recht, B. **"Random Features for Large-Scale Kernel
    Machines."** *NIPS 2007*.
    https://people.eecs.berkeley.edu/~brecht/papers/07.rah.rec.nips.pdf

23. Owen, A. B. **"Quasi-Monte Carlo Sampling."** SIGGRAPH 2003 course notes.
    https://artowen.su.domains/reports/siggraph03.pdf
    *(§1.2: stratified sampling "cannot have higher variance than" uniform MC
    and is strictly lower when strata means differ. §1.3 Latin hypercube,
    §1.4 discrepancy. The right answer to the multi-seed proposal.)*

**Context / surveys**

24. Tangelder, J. W. H., Veltkamp, R. C. **"A Survey of Content Based 3D Shape
    Retrieval Methods."** *Multimedia Tools and Applications* 39:441–471, 2008
    (SMI 2004 version).
    https://webspace.science.uu.nl/~veltk101/publications/art/mtap08.pdf
    also https://www.cs.princeton.edu/courses/archive/fall06/cos526/tangelder04.pdf

25. Ip, C. Y., Lapadat, D., Sieger, L., Regli, W. C. **"Using Shape
    Distributions to Compare Solid Models."** *ACM Symposium on Solid Modeling
    and Applications*, 2002. https://dl.acm.org/doi/pdf/10.1145/566282.566322
    *(The CAD-specific adaptation of Osada's shape distributions — closest
    prior art to QRCAD's domain. Found, not read in this session.)*

26. Guo, Y., Bennamoun, M., Sohel, F., Lu, M., Wan, J., Kwok, N. M.
    **"A Comprehensive Performance Evaluation of 3D Local Feature
    Descriptors."** *IJCV* 116(1):66–89, 2016.
    *(**[GAP]** No free PDF found. Would be the place to look for noise-vs-
    performance curves, but note it measures geometric noise, not estimation
    noise.)*

27. Liu, Y.-S., Li, Q., Zheng, G.-Q., Ramani, K., Benjamin, W. **"Using
    Diffusion Distances for Flexible Molecular Shape Comparison."**
    *BMC Bioinformatics* 11:480, 2010.
    https://pmc.ncbi.nlm.nih.gov/articles/PMC2949899/
    *(Open access. Shape-distribution histograms of a diffusion-based measure;
    note this is diffusion *on the shape*, not Ling & Okada's diffusion
    *distance between histograms* — easy to confuse. Abstract + passage read.)*
