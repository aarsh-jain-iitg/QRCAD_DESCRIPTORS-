# QRCAD Project Report

2026-12-06 · Aarsh Jain

## Summary

QRCAD finds geometrically similar CAD parts in a folder of STL files with no model, no
training and no labels: every mesh is measured in 15 independent ways (781 numbers), the
blocks are fused into one vector, and FAISS returns the nearest parts with a per-descriptor
account of why they matched.

The retrieval pipeline is complete and has shipped twice — as a CLI plus Flask web app in
this repository, and as a signed-pending Windows installer (65 MB, Nuitka-compiled) under
`00_exe_app/`. On the synthetic 7-class smoke set the fused vector scores P@1 1.000 and mAP
1.000 leave-one-out; on 713 real parts the full 15-descriptor cache builds in about
6.5 minutes on 13 workers, and a warm query costs 0.5–2 s of extraction plus roughly 1 ms
of search.

The open work is the BLR re-ranker (`src/blr/`, plan in `DOCS/BLR_PLAN.md`). It stands at the
Phase 5 decision gate: the re-ranked ladder reaches MRR 0.869 against 0.843 for the plain
weighted baseline, but the primary hypothesis is borderline (Wilcoxon p = 0.030, Holm-corrected
p = 0.059), and four of the 15 blocks — DAD, PAF, curvature, T1 — are too unreliable under
same-design perturbation to carry weight. Phase 6 has not started.

## What the system is, and what it refuses to be

The design commitment is that retrieval quality comes from the geometry of the descriptors,
not from fitted parameters. Nothing in the pipeline is trained on the dataset it searches,
and class labels are used only to score results, never to tune them.

Four properties follow from that commitment and shape every module:

1. **Space invariance.** Every descriptor returns the same vector after translation, rotation,
   uniform scaling and reflection, so only shape counts. Scalars are normalised by the part's
   own size (`rms_radius` by default), histograms by the mesh diameter D∅.
2. **Determinism.** Sampling is seeded per (file, descriptor) with
   `default_rng([seed, crc32(name)])`, so one file and one config always give one vector.
   Eleven of the 15 blocks are exact; the measured run-to-run variance of the other four is
   bounded and recorded.
3. **Explainability.** A hit is never a bare score. Each result carries a per-descriptor
   cosine, a per-descriptor rank and the top three descriptors by w·z-score, which is what the
   web app's details drawer and the planned BLR difference report both read.
4. **Incrementality.** Vectors are content-addressed by file hash, descriptor name, descriptor
   version and a hash of the parameters, so a rename reuses the cache, an edit or a version
   bump invalidates exactly the affected entries, and adding a descriptor computes only that one.

Deliberately out of scope: learned embeddings, any form of fine-tuning, product quantisation,
and GPU execution — the one GPU path written (D4 in torch) measured no faster than CPU and
cost about 5 s of CUDA start-up per worker, so `device = "auto"` resolves to CPU.

## Architecture and data flow

![QRCAD build and query paths: 3 build stages, 5 query stages, 2 stored artefacts](assets/qrcad_architecture.png)

The query takes the same extraction path as the database but is never inserted into it, and
the statistics it is transformed by were fitted on the database alone. The block transform is
where the descriptors are made comparable: the leading `n_hist` dims of each block are
Hellinger histograms and are left alone, because their inner product is already a
Bhattacharyya coefficient; the remaining scalar dims are z-scored against database statistics;
then each block is L2-normalised, multiplied by √w, concatenated and L2-normalised again
(eq. 31). Without that step the 128-dim blocks would dominate the 4-dim ones by sheer length.

## The 15 descriptors

The 781 dimensions are not evenly useful, and cost varies by three orders of magnitude: DAD
measures a part in 4 ms, MTS takes 1.7 s. Reliability ε_b is the fraction of same-design pairs
a block cannot recognise as the same design (measured on 299 real parts against 0.001·D
perturbation); above 0.2 the block is treated as untrustworthy in the re-ranker.

| # | Descriptor | Measures | Dims | Metric | ms/mesh | P@1 | ε_b |
|---|---|---|---|---|---|---|---|
| 1 | d1 | Radial distance of surface points from the centroid | 32 | Hellinger | 36 | 0.952 | 0.003 |
| 2 | d2 | Pairwise distances over 2e5 point pairs | 32 | Hellinger | 129 | 0.976 | 0.004 |
| 3 | triangle | Angle and area of random point triples (A3 + D3) | 64 | Hellinger | 239 | 0.952 | 0.002 |
| 4 | d4 | Tetrahedron volume over random quadruples | 33 | Hellinger | 698 | 0.667 | 0.002 |
| 5 | shps | Orientation power spectrum of the face normals, ℓ = 2..16 | 15 | L2 | 347 | 0.905 | 0.074 |
| 6 | ncf | Normal correlation against separation distance | 32 | L2 | 195 | 0.976 | 0.016 |
| 7 | lbe | Laplace–Beltrami eigenvalue spectrum | 30 | L2 | 471 | 0.929 | 0.022 |
| 8 | dad | Dihedral (crease) angles, signed, plus mean curvature | 38 | Hellinger | 4 | 0.881 | 0.968 |
| 9 | curvature | Shape index and curvedness per surface patch | 97 | Hellinger | 1401 | 0.929 | 0.578 |
| 10 | crs_r | Ring profile: radial distance about each principal axis | 128 | Hellinger | 35 | 0.905 | 0.002 |
| 11 | t1 | Topology: bodies, genus, cavities, boundary loops | 4 | L2 | 9 | 0.429 | 0.267 |
| 12 | phd | Persistent homology of the radial filtration | 77 | Hellinger | 52 | 0.810 | 0.033 |
| 13 | crs_a | Angular spectrum: repetition count about each axis | 128 | L2 | 443 | 0.786 | 0.062 |
| 14 | paf | Planar face families: levels and their spacing | 31 | L2 | 36 | 1.000 | 0.674 |
| 15 | mts | Wall thickness by 16-ray cone casting | 40 | Hellinger | 1717 | 0.952 | 0.045 |

ms/mesh and P@1 are from the 2026-09-23 leave-one-out run on the synthetic 7-class set
(CPU, 8 workers, n = 2e4), before the 2026-11-26 sample increase that added about 0.95 s/part
to NCF and curvature. ε_b is from the 2026-10-01 Gate 5 run. Per-descriptor P@1 is a weak
signal on seven easy synthetic classes — PAF scoring 1.000 there while failing ε_b at 0.674 is
the clearest illustration.

Four blocks carry the same structural weakness: CRS-R, PHD and CRS-A all need a principal axis,
and equation 22 picks none when the sample covariance is isotropic. For a cube, a sphere or a
regular solid the eigen-solver's arbitrary choice leaks into the vector, so those three blocks
are not rotation invariant for such parts.

## Configuration, caching and reproducibility

Every user-facing setting lives in one file, `src/config.toml`, and is validated strictly
before anything runs: an unknown key, a wrong type or a missing dataset path raises a
`ValueError` naming the key, and each `[descriptors.<name>]` table must match that class's
`defaults` exactly in key set and type. The loader returns a frozen `Config`, so no module can
mutate settings mid-run.

| Section | Controls |
|---|---|
| `[paths]` | dataset root, which datasets, cache and output directories |
| `[database]` | backend (`faiss_flat`, `faiss_hnsw`, `numpy`), metric, top_k |
| `[compression]` | `none` or `pca`, target_dim (clamped to the data rank) |
| `[pipeline]` | seed, device, n_samples, timeout, workers, scale rule, enabled descriptors, fusion mode |
| `[pipeline.weights]` | one fusion weight per descriptor |
| `[descriptors.*]` | every parameter of all 15 descriptors |

The cache key is `sha256(file bytes):descriptor.name:descriptor.version:h`, where `h` hashes
the descriptor's parameters together with the seed, sample count and scale rule. The
consequences are the useful part: renaming a file reuses its vectors, editing a file or bumping
a descriptor's version invalidates exactly the affected (file, descriptor) entries, and entries
of deleted files are pruned when the cache is saved atomically. Per-descriptor failures are
cached under the same key and retried only with `--rebuild`; preprocessing failures are cached
separately; timeouts are never cached, since they say more about the machine than the mesh.

Two guards keep results honest. A file enters the index only if every enabled descriptor
succeeded for it, so no row is silently padded. And `cache/_index/meta.json` stores a signature
of the config that produced the index, which `query()` refuses to mismatch — a changed weight
or sample count cannot be compared against vectors built under the old one.

The test suite (89 tests in the desktop build, 10 modules here) is generated from the registry:
every descriptor is automatically checked for invariance under translation, rotation, scaling
and reflection, for contract conformance (declared dims, histogram dims first) and for
determinism, with reference values pinned per descriptor. The invariance tolerance is
3 × max(seed noise, float32 jitter) with a 1e-4 floor, and test translations are capped at
10 part sizes because STL stores float32 coordinates.

## Retrieval quality, and the limits of what has been measured

Two datasets exist, and neither is a benchmark. `dataset/_sample` is 42 synthetic parts in
7 classes at random pose and scale; `dataset/small_set` is 713 real parts with **no class
labels at all**, which is why no class-level precision figure for real CAD exists anywhere in
this project.

On the synthetic set, leave-one-out with the class taken from the folder name
(2026-09-23, `python main.py --rebuild --eval`):

| Method | P@1 | P@5 | P@10 | mAP |
|---|---|---|---|---|
| Fused, weighted_zscore, no compression | 1.000 | 1.000 | 0.500 | 1.000 |
| Fused + PCA to 41 dims (the data rank) | 1.000 | 1.000 | 0.500 | 1.000 |
| Reciprocal rank fusion | 1.000 | 0.986 | 0.500 | 0.996 |
| Best single descriptor (paf) | 1.000 | 1.000 | 0.500 | 1.000 |
| Worst single descriptor (t1) | 0.429 | 0.429 | 0.329 | 0.566 |

P@10 is capped at 0.5 because each class has only five other members. Fusion saturating at
1.000 means the set is too easy to discriminate between fusion strategies — it is a smoke test
that catches regressions, not evidence of retrieval quality. PCA to the data rank loses
nothing, but with 42 models `target_dim = 128` clamps to 41, so compression is only meaningful
on larger databases.

On real parts the only measurable question without labels is self-retrieval: perturb a part and
ask whether the original comes back. Over 299 parts × 2 augmentations (598 queries, gallery =
the 299 originals), the plain fused baseline reaches **MRR 0.774, R@1 0.654, R@5 0.918** — the
honest figure for real CAD, and well below what the synthetic numbers suggest. Stage-1
candidate generation recalls the original at R@K = 1.000 for every K ≥ 25, so nothing is lost
before re-ranking.

Cost, measured on 713 real parts with 13 workers: 19.5 s for the 5 cheapest descriptors,
6.5 minutes for all 15, with curvature alone at 3.25 s/part. A warm query costs 0.5–2 s of
extraction and about 1 ms of search; the BLR re-ranking stages add 2.3 ms at K = 299 and
1.3 ms at K = 100.

## Delivery: three front ends on one core

The same orchestrator is reached three ways.

**CLI** (`main.py`): builds or refreshes the cache, queries one STL, writes
`outputs/<query>_<timestamp>/` with an interactive `report.html` (three.js viewers plus a
per-descriptor heatmap), `results.png` and `results.json`; `--eval` adds the leave-one-out table.

**Web app** (`app.py` + `static/`): any folder on the machine can be registered as a database
with its own cache under `cache/db/<id>/`. It offers live build progress, a cache check that
reports whether the folder or the settings changed, single search with statistics and
side-by-side 3D viewers, batch search over a folder with retry and CSV/PDF export, and
persistent history in `cache/app/`.

**Windows desktop app** (`00_exe_app/`): the shipping artefact. Nuitka compiles the Python to C
so the recipient never receives source, and the output is a 65 MB installer,
`QRCAD_Setup_1.0.0.exe`, that installs per-user without admin rights alongside a 10-page
branded install guide PDF. Caches, history and logs live in `%LOCALAPPDATA%\QRCAD\` and survive
uninstall; only the program folder is removed. 89 tests cover descriptor invariance, the cache,
the levels and end-to-end search.

The desktop build adds one idea the library does not have: **cache levels**, so a user is not
forced to pay for curvature to get a usable database. Each level contains the one below it, and
because the cache is keyed per (file, descriptor), moving up a level computes only the new
descriptors while moving back down deletes nothing.

| Level | Descriptors | Build time, 713 real parts, 13 workers |
|---|---|---|
| Fast | dad, t1, d1, crs_r, paf (5) | 19.5 s |
| Balanced | + phd, d2, triangle, shps (9) | +44.7 s |
| High | + lbe, mts, d4 (12) | +56.8 s |
| Maximum | + ncf, curvature, crs_a (15) | +4.1 min |

One known rough edge ships with it: the first launch after installation takes about 53 s
because Windows scans a 135 MB binary it has never seen, inside the OS loader before any app
code runs. Every later launch takes 1.3 s. Pre-warming the scan from the installer was tried,
measured and removed — Windows scans on execute, not on read. Code signing (`03_exe/sign.ps1`)
is the only real fix.

## Active work: the BLR re-ranker

BLR (Block-aware Likelihood Re-ranker, `src/blr/`, plan in `DOCS/BLR_PLAN.md`) replaces one
fused cosine with a per-block likelihood. For each candidate it computes six pair features per
block, scores them against a Grenander density of same-design percentiles, weights each block
by its own measured reliability, adds a conformal NO_MATCH gate, and emits per-block evidence
in nats that sums exactly to the score. The last stage is the point of the whole thing: a
**difference report** that names every block too far apart for one design and says what changed
in numbers — "DAD: crease angle 90° → 135°".

Phases 0 through 5 are done; Phase 5 is a decision gate and Phase 6 has not started. The
ladder, on 299 parts × 2 augmentations with a cluster bootstrap by part:

| Level | What it adds | MRR | 95% CI | R@1 | R@10 |
|---|---|---|---|---|---|
| L0 | Plain fused cosine | 0.774 | [0.742, 0.805] | 0.654 | 0.957 |
| L1 | Per-block weighted distance | 0.843 | [0.816, 0.869] | 0.722 | 0.997 |
| L1r | Reciprocal rank fusion of the 15 block rankings | 0.874 | [0.850, 0.896] | 0.764 | 1.000 |
| L2 | Exponent-tuned (p* = 1, so L2 = L1) | 0.843 | [0.817, 0.869] | 0.722 | 0.997 |
| L3 | Full likelihood score | 0.869 | [0.845, 0.892] | 0.753 | 1.000 |

**The gate verdict is borderline and the project is paused on it.** H1 (L3 beats L1) has raw
Wilcoxon p = 0.030, which Holm correction over the five listed comparisons pushes to 0.059;
because L2 collapsed onto L1 the family contains a duplicate, and over the four distinct
comparisons Holm gives 0.030. L1r — plain reciprocal rank fusion over the 15 block
rankings, with none of the likelihood machinery — scores *higher* than L3 at 0.874, and L1r against L3 was never tested.
That comparison is the one that decides whether Phase 6 is worth building.

The reliability measurement is the other substantive result. Four blocks fail the ε_b < 0.2
bar: **DAD 0.968, PAF 0.674, curvature 0.578, T1 0.267**. A DAD at 0.97 means the block almost
never recognises two near-identical parts as the same design — it is noise at this perturbation
scale, despite being the cheapest descriptor in the set and scoring P@1 0.881 on synthetic
classes.

One change is queued for the Phase 6 boundary and must not land mid-plan: CRS-A currently
stores a magnitude spectrum that the block transform L2-normalises, which turns near-zero
angular signal on an axisymmetric part into confident noise (a washer's raw block norm is 0.048
against a bracket's 1.12). The chosen fix records each band's dominant order as an explicit
integer — 4 extra dims instead of 384 — because a repetition count belongs in the vector as a
count. It widens the descriptor contract, so it invalidates every Gate 5 number above and
forces Phases 2–5 to be re-run.

## Known limitations and open faults

| Area | Limitation | Consequence |
|---|---|---|
| Axis-based blocks | CRS-R, PHD and CRS-A need a principal axis; eq. 22 picks none when the covariance is isotropic | Not rotation invariant for cubes, spheres and regular solids |
| CRS-A | Near-zero raw signal on axisymmetric parts is L2-normalised to full weight | Noise enters the fused vector with full confidence; fix queued for Phase 6 |
| Block reliability | DAD, PAF, curvature and T1 have ε_b > 0.2 | Four of 15 blocks cannot be trusted to recognise the same design |
| Curvature | Radius r = 0.02·D capped at 30 neighbours; facets wider than r read as flat | Coarse meshes lose their curvature signal entirely |
| Sampling noise | NCF, curvature, CRS-A and MTS retain residual variance (MTS worst case 0.29) | Re-tessellation shifts the vector slightly; the other 11 blocks are exact |
| LBE | No vertex budget; cost grows about V^1.3; sensitive at ~4e-4 to float32 vertex noise | Very fine meshes are slow; Delaunay ties make it jittery |
| Fusion | PCA is global on the fused vector, not per block; PQ is not implemented | Compression cannot respect block structure |
| Evaluation | Z-score statistics and PCA are fitted on the full database | The reported figures are transductive |
| Labels | `small_set` has no class labels; the R01–R15 acceptance STLs are absent from the repo | No class-level benchmark on real CAD; half of Gate 0 and the ladder acceptance test cannot run |
| Robustness | A file is indexed only if all enabled descriptors succeed | One failing descriptor silently drops the part from the database |
| Timeout | The hard per-file timeout kills the pool through the private `ProcessPoolExecutor._processes` | Depends on a CPython implementation detail |

Several choices in the pipeline are decisions rather than specifications, because the source
PDF left them open: SHPS uses ℓ = 2..16 including odd orders (the formula's length, against the
prose); PHD's grid, σ = 0.05 and p_max = 0.1 are unspecified upstream; curvature's flat
threshold and log bins are chosen here; PAF defines a "planar face" as a triangle with no
neighbour folded between 0.25° and 20°, and its entropy on a fixed icosphere grid is only
approximately rotation invariant, so the tests allow 0.02. D4 was settled as unsigned volume in
v2, which makes it mirror invariant and removed handedness from the project entirely.

## Status and next steps

The retrieval pipeline, the web app and the Windows installer are complete and in use.
Everything open sits behind one unresolved question, so the order below matters.

- [ ] Test L1r against L3 on the Gate 5 queries — the comparison that was never run, and the
      one that says whether the likelihood machinery earns its complexity over plain
      reliability weighting
- [ ] Decide the Phase 6 CRS-A change (explicit dominant order, 4 dims) and land it at the
      phase boundary, accepting that Phases 2–5 must be re-run afterwards
- [ ] Build L4, the monotone GA2M residual, only if the L1r comparison justifies it
- [ ] Phase 7: wire the engine in behind an `engine="blr"` switch with the classical engine
      still the default, and surface the difference report in the UI
- [ ] Obtain a labelled real dataset (MCB-A or an internal one) — without labels there is no
      class-level benchmark and Phase 8 cannot start
- [ ] Sign the desktop binary to remove the 53 s first launch

The project stands on two facts. The honest retrieval figure
on real parts is MRR 0.774 for the shipped baseline, not the 1.000 the synthetic smoke test
reports. And four of the 15 descriptors do not currently pull their weight under same-design
perturbation — fixing or down-weighting them is likely to matter more than any further
re-ranking.

---

Sources: `README.md`, `results/ladder_L0_L3.md`, `results/phase2_aug_sanity.md`,
`results/phase4_recall.md`, `DOCS/BLR_PLAN.md`, `00_exe_app/README.md`, `CLAUDE.md`.
Figures are quoted as recorded there, with the date of each measurement.
