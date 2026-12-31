# QRCAD version history

Newest first. Every entry says **why** the version was made, **what** changed, and **what effect**
it has on someone using the app. Older entries are never rewritten or removed.

---

## 1.5.1 — installer not built yet

### Why this version was made

Switching tabs swapped the whole screen at once, which felt static.

### What changed

- **Switching tabs is animated**: the new screen slides in from the side its tab is on, its cards follow
  one by one, and the orange line moves to the new tab.

*Files: `02_ui/redesign/app.js`, `02_ui/redesign/index.html`, `03_exe/build.ps1`.*

### What it means in use

- Nothing waits for the animation: it lasts under a second and buttons work while it runs.
- With Windows animation effects turned off, screens change at once as before.
- Libraries, scores and history are the same as 1.5.0.

---

## 1.5.0 — 2026-12-31

### Why this version was made

The app ranked parts well but made people work to see why two parts were alike, and what differed.
The screens were redesigned around that question.

### What changed

- **New screens** for libraries, search, results, batch, history and help, in light and dark.
- **Drawing view**: your part and the match, turned to the same pose, from the top, front and side
  at one scale, with dimensions. A size table lists what is the same and what is not.
- **Libraries**: Fast is built first and can be searched while the higher levels are measured. Builds
  can wait in line. New, missing and unreadable files are reported, and a folder that moved can be
  pointed to again without measuring it from scratch.
- **Clear messages** for a missing folder, a full disk, a broken file, or a search with nothing close.
- **Show in folder** works for file names that contain a comma.
- **Light or Dark** is remembered after a restart.

*Files: `02_ui/redesign/`, `02_ui/pose.py`, `02_ui/server.py`, `03_exe/build.ps1`.*

### What it means in use

- **Rankings and scores are the same as 1.4.0.** The search engine did not change, and libraries built
  with 1.4.0 open as they are.
- **Not carried over**: the welcome tour, "Recompute everything" and "Save STL".
- The batch CSV uses the plain measure names.

### Verified

- 147 tests pass: 43 app, 12 page, 92 engine.
- The built exe: opens a library built by the earlier code, searches it, draws the comparison, builds a new
  12-part library to Balanced, remembers Dark after a restart, and closes leaving nothing running.
- First launch of the new exe took about 100 s on a busy machine while Windows scanned it; the next took 4 s.

---

## 1.4.0 — 2026-12-18

### Why this version was made

Retrieval quality had never been measured against a benchmark with a real answer key. The only
figure the project had was P@1 1.000 on a synthetic 7-class set we built ourselves, which proves
nothing because the test is too easy. Two settings had therefore never been checked: the
descriptor weights, taken unmeasured from the Keep/Weight PDF, and whether all 15 descriptors
earn the time they cost.

Both turned out to be wrong, and both were costing accuracy on every search the app has ever run.

### What changed

**Descriptor weights are uniform.** The PDF's prior was close to inverted: `t1` carried the
second-highest weight (0.67) while retrieving at top-1 0.149 on its own, and `crs_r` and
`triangle`, the two strongest single blocks, sat near the bottom. Equal weights beat the prior in
13 of 16 level-by-fusion comparisons across two benchmarks; the three exceptions lost by 0.003,
inside the bootstrap confidence interval. Equal weighting is a fixed prior, not a fit, so nothing
was tuned on class labels.

**`t1` and `curvature` are retired from the four levels.** A drop-one ablation over all 15 blocks,
scored on both benchmarks:

- **`curvature`** cost 1465 ms a mesh - 56 % of Maximum's entire extraction time - and removing it
  moved same-part top-1 by exactly 0.000 while raising PSB category NN by 0.019 [+0.003, +0.035].
- **`t1`** is four integers (bodies, genus, cavities, boundary loops), which cannot separate 1771
  parts: top-1 0.149 alone, median rank 28. Removing it raised PSB mAP by 0.023 [+0.018, +0.028].
- **Together**: PSB NN +0.036, mAP +0.029, same-part top-1 -0.003 [-0.008, +0.000], i.e. unchanged.

The two descriptor classes, their config sections and their tests are **kept**: they stay in
`REGISTRY` and are excluded by a single `RETIRED` tuple, so either can be restored by deleting a
name from it. This independently matches the BLR Phase 5 finding that DAD, PAF, curvature and T1
are too unreliable under same-design perturbation to carry weight.

**Rank fusion was deliberately not adopted.** It wins clearly on PSB categories (NN 0.624) but
loses to weighted z-score on the same-part task once weights are uniform (0.982 against 0.992): it
was largely compensating for the bad weights, and near-duplicate retrieval needs the similarity
magnitudes it discards. It would also render as a ~2 % match in the UI.

*Files: `01_code/src/levels.py` (weights, `RETIRED`, level tuples);
`01_code/tests/test_infrastructure.py` (`test_levels_are_additive` now counts descriptors instead
of hardcoding 5/4/9); new harnesses `scripts/eval_psb.py`, `scripts/eval_void.py`,
`scripts/eval_ablate.py`; report `DOCS/PRECISION_CALIBRATION.md` and its rendered PDF.*

### What it means in use

- **Searches get better at every level.** Finding the part an edited part came from, out of 1771
  candidates:

| Level | 1.3.0 | 1.4.0 |
|---|---|---|
| Fast | 0.799 | 0.907 |
| Balanced | 0.920 | 0.961 |
| High | 0.964 | 0.969 |
| Maximum | 0.974 | 0.990 |

- **Maximum is 2.28x faster**: 5798 ms a part to 2541 ms, a 56 % cut. On a 16 627-file folder a
  full Maximum build drops from roughly 27 hours to 12. Fast, Balanced and High gain accuracy but
  almost no speed, because `curvature` was only ever in Maximum and `t1` cost 5 ms.
- **Existing databases ask to be rebuilt once.** They report "Built with older settings: build
  again" on the Database page. The rebuild is an index re-fit of a few seconds: **nothing is
  re-measured**, because weights and level membership are not part of the cache key. Cached `t1`
  and `curvature` vectors are pruned on the next save.
- **The match percentage is unchanged** - still a cosine, so a close hit still reads around 96 %.
- **The fused vector is smaller**: 781 numbers to 680.

### Verified

- 108 tests pass (92 engine tests, plus the 17-test infrastructure file re-run after its fix).
- The shipped query path reproduces the benchmark exactly: void-set top-1 0.990, recall@5 1.000,
  median rank 1, on a 7.1 s index re-fit with 0 vectors recomputed.
- Against published results on the Princeton base test split, CADFinder now scores NN 0.556 and
  DCG 0.576 at Maximum, against spherical harmonics at 0.556 / 0.584 and the view-based Light
  Field Descriptor at 0.657 / 0.643 - established-method territory, from 0.478 before.
- Measurement limits are stated in `DOCS/PRECISION_CALIBRATION.md`: the Princeton set is everyday
  objects rather than CAD, hidden voids leave Maximum near a 0.99 ceiling on the CAD set, z-score
  statistics are fitted transductively as the app fits them, and drop-one ablation cannot detect a
  jointly redundant group - cutting four blocks instead of two erases the gain entirely.

### Corrections (2026-12-29)

The text above is kept as written. Two of its figures are wrong:

- **Curvature's cost is 3252 ms a mesh, not 1465.** 3252 ms is the figure that gives 56 % of Maximum's
  5798 ms. 1465 ms came from a different part set, the same-part benchmark.
- **The same-part gain at Maximum is 0.985 to 0.990, not 0.974 to 0.990.** Two candidate parts are
  practically identical and rounding decided which ranked first. With such ties counted as correct:

| Level | 1.3.0 | 1.4.0 |
|---|---|---|
| Fast | 0.799 | 0.918 |
| Balanced | 0.931 | 0.972 |
| High | 0.974 | 0.979 |
| Maximum | 0.985 | 0.990 |

  High and Maximum are therefore unchanged within noise; the Fast and Balanced gains hold.

---

## 1.3.0 — 2026-12-16

### Why this version was made

The app had one look: light paper, fixed colours. No way to switch, and the only colours used
were the ones already in `index.html`'s `:root` block.

### What changed

**A Paper / Navy theme switch, built from the Parikalp logo's own two colour schemes.**
Paper (the existing look: navy ink on cream) and Navy (the logo's own dark variant: cream ink on
navy) are the same brand palette, just which colour is page and which is ink. A toggle in the
sidebar switches between them, remembers the choice (`localStorage`), and defaults to the system's
light/dark preference on first run. The toggle, and the switch itself, carries no personal data.

- **The logo switches with it.** The sidebar and Contact-page logo swap between `logo.png` and
  `logo_light.png` - the two files the Parikalp mark already ships in - not a filter or recolour.
- **The 3-D viewer's edge lines track the theme.** They read the page's ink colour at load and
  on switch, instead of a fixed navy that would vanish against a dark background.
- **Every colour in the page is now a token.** The handful of colours that were hardcoded inline
  (button hover states, the selected level card, the input background, table row tints, the
  floating Reset/Edges buttons over the 3-D viewer) are now CSS variables with a light and a dark
  value, so nothing was left stuck in the old palette when the page went dark.
- **The dark theme's accent is a muted blue, not the logo's cream inverted outright.** A first pass
  used pure cream for buttons and the selected-database badge, which read as a glaring white patch
  on a dark page; it is `#3D6FB6`, a brand-blue in the same family as the light theme's focus ring,
  instead.
*Files: `02_ui/static/index.html`, `02_ui/static/app.js`; `logo_light.png` copied into
`02_ui/static/` alongside `logo.png` so the compiled exe ships both.*

### What it means in use

- **Switch is in the sidebar**, bottom-left, above the install/support links. One click, no restart.
- **Nothing to configure.** The app opens in whichever theme you left it in; a fresh install
  follows Windows' own light/dark setting.
- **No functional change.** Same engine, same descriptors, same results - this version only changes
  how the page looks.

### Verified

- 92 tests pass (no source under `01_code/` touched).
- Toggled through Home, Databases, Search (3-D viewer, drop zone), Batch search, History, the
  descriptor guide and Contact & support in both themes; logo, selected-level highlight, and the
  3-D viewer's floating buttons all confirmed to repaint correctly.

---

## 1.2.0 — 2026-12-14

### Why this version was made

Two things that were fine for a build sent to one acquaintance and wrong for software handed to
customers. **The app had the wrong name**: QRCAD comes from the research repository it grew out of
and says nothing about what it does, and it collided with an unrelated Electron app of the same
name. It is **CADFinder** from this version on. And the Contact & support page carried one person's private contact details: a photograph, a mobile
number and three personal email addresses, two of them Gmail accounts. That is fine for a build
sent to one acquaintance and wrong for software handed to customers - a support request should
reach the company, not an individual's phone, and the details outlive whoever happens to answer
them today. The same block was printed on the last page of the install guide PDF.

### What changed

**1. QRCAD is now CADFinder.**
The window title, the sidebar, the Start-menu entry, the executable, the installer, the log files,
the `CADFINDER_HOME` environment variable and the data folder all carry the new name - 126
occurrences across the app, the installer and the docs. Three kinds of "QRCAD" were deliberately
left alone: the research PDFs in `DOCS/`, the released `QRCAD_Setup_1.1.0.exe` and
`QRCAD_v1.0.0.zip`, and the historical notes in this file and the README, which describe versions
that really were called QRCAD.

The installer's **AppId is unchanged**, so this installs over a QRCAD 1.0.0 or 1.1.0 install
rather than sitting beside it, and the Add/Remove entry simply becomes CADFinder.

**2. Existing caches and history survive the rename.**
On first run the app renames `%LOCALAPPDATA%\QRCAD` to `%LOCALAPPDATA%\CADFinder`, so every
database already built stays built - no rebuild, nothing recomputed. It only does this when the
new folder does not exist, so it never overwrites data that is already there.
*File: `02_ui/server.py`.*

**3. The support details are the company's.**
The contact card now reads *Parikalp Solutions Pvt Ltd*, with **support@parikalp.com** and
parikalp.com. The photograph, the name and title, the phone number and all three personal email
addresses are gone; the Parikalp mark stands where the photograph was.
*Files: `02_ui/static/index.html`, `03_exe/make_guide.py`.*

**4. The photographs no longer ship.**
`02_ui/static/aarsh.jpg` and `03_exe/guide_assets/aarsh.png` were deleted from the repository, so
they are not inside the exe or the installer. Nuitka bundles `static/` wholesale, so leaving the
file in place would have shipped it whatever the page showed.

**5. The version is written in one place.**
`build.ps1` takes an `-AppVersion` parameter (default 1.2.0), passes it to Nuitka's version
resource and on to `make_installer.ps1`. Before this, the installer script kept its own default
and silently ignored a version bump made in `build.ps1`.
*Files: `03_exe/build.ps1`, `03_exe/make_installer.ps1`, `03_exe/installer.iss`.*

**6. `tests/test_corrupt_files.py` is a real test.**
It shipped in 1.1.0 as a standalone script with hardcoded absolute paths; pytest collected zero
tests from it while the file name claimed otherwise. Rewritten on the shared fixtures as three
tests that run in the suite.

### What it means in use

- **The app you launch is called CADFinder.** Same engine, same descriptors, same results.
- **Nothing you have built is lost.** The ABC database of 22,322 parts carried over on this machine
  without recomputing a single vector.
- **Support goes to support@parikalp.com.** One address, owned by the company, that can be
  forwarded or reassigned without shipping a new build.
- **No personal data leaves with the app.** Nothing in the installer identifies an individual.
- **Caches built with 1.0.0 or 1.1.0 are still valid.** No descriptor changed.
- **Existing installs are not upgraded in place by this build** - it installs over 1.1.0 under the
  same AppId, so the Start-menu entry and uninstaller simply become 1.2.0.

### Verified

- 92 tests pass, 3 of them the rewritten corrupt-file tests that 1.1.0 was not actually running.
- Contact page checked in the running app: company name, support@parikalp.com, parikalp.com, and
  nothing else.
- `grep` over `02_ui/` and `03_exe/make_guide.py` finds no phone number, personal address or
  photograph reference.
- Renamed app run from source: title, sidebar and copy all read CADFinder, and the migrated ABC
  database (22,322 of 22,340 parts, Fast level) is listed and active with no rebuild.

---

## 1.1.0 — 2026-12-06

### Why this version was made

Building a database of 22,340 ABC parts failed outright with `Build failed: MemoryError`. The
failure was not obvious: the log showed the app unable to allocate **469 KiB** on a machine with
**8 GB of RAM free**, while QRCAD itself was holding only 232 MB.

Three explanations were measured and ruled out before the real one was found:

| Suspected cause | Measurement | Verdict |
| --- | --- | --- |
| Too many files for the vector cache | 22,340 parts × 781 values × 4 bytes = **70 MB** | not it |
| Meshes too dense | ABC parts are **304 faces** at the median, 6,666 at the largest | not it |
| Corrupt files in the dataset | all **22,340 scanned, 0 corrupt** | not it |

The real cause was the **worker pool**. A single worker peaks at **858 MB** at the Maximum level
*regardless of mesh size* — a 2 KB part costs as much as a 13 MB one, because the descriptors
allocate from `n_samples` (20,000 surface samples, 200,000 point tuples, NCF's 3.2 million pairs)
rather than from the triangle count. Version 1.0.0 sized the pool from **total** RAM and chose 13
workers: 11.2 GB of pool against 8.1 GB free, on a machine already holding 20.4 GB of its 33.7 GB
commit limit. Windows refuses even tiny allocations once committed memory is exhausted, however
free the physical RAM looks, which is why a 469 KiB request failed.

### What changed

**1. The worker pool is sized from memory that is actually free.**
`Config.n_workers()` now reads both the available physical RAM and the remaining commit headroom,
and takes 60 % of the smaller at 900 MB per worker. On the machine above that is **5 workers
instead of 13**, a 4.2 GB pool instead of 11.2 GB.
*Files: `01_code/src/config.py` (`_memory_mb()`, `MEMORY_FRACTION`).*

**2. Broken files are rejected before they reach a worker.**
A new `stl_problem()` check runs during discovery and refuses a file that is empty, shorter than
an STL header, or a binary STL whose declared triangle count does not match its size. The reason
appears in the build's failure list.
*File: `01_code/src/orchestrator.py`.*

**3. The build progress line says how much work is new.**
It read "Processing 0 of 89 files" on a 90-file folder, where 89 was the count still needing work
and 1 was already cached from a lower level. That looked like a cap on what the app would store.
It now reads "Processing 12 of 89 files at Maximum · 1 already measured".
*Files: `02_ui/server.py`, `02_ui/static/app.js`.*

**4. The build script no longer exhausts the build machine.**
Nuitka's C stage forks one compiler per core; on a 16 GB machine with a browser open the OS killed
it silently twice, leaving no C files and no error. `--low-memory --jobs=6` caps it. The compile
takes about 80 minutes instead of 40, which is the same trade as item 1.
*File: `03_exe/build.ps1`.*

### What it means in use

- **Large databases build instead of failing.** The pool adapts to whatever memory is free at the
  moment the build starts, so other open applications no longer push it over the edge.
- **Builds may use fewer workers than before, and so run slower on a busy machine.** This is the
  trade: a slower build that finishes beats a faster one that dies. To force a number, set
  `workers` in `config.toml`. To cut memory per worker instead, lower `n_samples` — halving it to
  10,000 roughly halves the peak and lets more workers run.
- **A corrupt file no longer costs a worker slot or a 60-second timeout.** Without the check,
  trimesh allocates for whatever triangle count the header claims; a test file claiming 90 million
  triangles would have demanded 4.5 GB.
- **No cap on database size ever existed.** Verified on 150 parts across 18 nested subfolders and
  on 713 parts, every file indexed.
- **Caches built with 1.0.0 are still valid.** Nothing about how a descriptor is computed changed,
  so existing databases do not need rebuilding.

### Verified

- **92 tests pass** (89 from 1.0.0 plus 3 new in `tests/test_corrupt_files.py`): sound files index
  while four kinds of broken STL - empty, shorter than a header, truncated, and a declared
  triangle count of 90 million - are rejected with a reason, both serially and through the pool.
- Worker count on the failing machine: 13 → 5.
- Built on 2026-12-07: `QRCAD.exe` 229 MB, program folder 460 MB,
  `QRCAD_Setup_1.1.0.exe` **84 MB**. Version resource reads 1.1.0.0, publisher
  "Parikalp Solutions Pvt Ltd". No `.py` or `.pyc` anywhere in the shipped folder.

---

## 1.0.0 — 2026-11-27

### Why this version was made

The 15-descriptor retrieval pipeline existed only as a research repository: a CLI, a Flask app and
a great deal of scaffolding that was not part of any product. It needed to become something that
could be handed to someone with no Python, no CUDA and no access to the source.

### What changed

**The app.** A self-contained Windows application in `00_exe_app/`: register a folder of STL files
as a database, build its cache, then search it with one part or a whole folder, with every result
explained.

**Four cache levels.** Fast (5 descriptors), Balanced (9), High (12) and Maximum (15), chosen by
discriminative power per millisecond. Each level contains the one below it, so moving up only
computes what is new and moving down discards nothing. Measured on 713 real parts: 19.5 s, then
+44.7 s, +56.8 s, +4.1 min.

**Explanations.** Every hit names the geometric properties that match and that differ, in plain
language, from the per-descriptor z-scores the engine already computed.

**A guide to the descriptors.** Fifteen cards showing the real pair of parts each descriptor tells
apart, why it exists, and what it cannot see — built from the measured `Descriptor_Alignment` deck.

**Throughput for large folders.** The cache is saved every 200 files, a build can be stopped and
resumed, and lower levels are derived from a higher one in about a second.

**Packaging.** Compiled with Nuitka, so no `.py` or `.pyc` ships. An Inno Setup installer puts it
in the Start menu with an uninstaller, installing per-user without an administrator password.

**The interface.** A light theme built from the Parikalp mark, with orthographic 3D views so
parallel edges stay parallel, a skippable first-run guide, and a contact page.

### What it means in use

- One file to send: `QRCAD_Setup_1.0.0.exe`, 65 MB.
- Needs no Python, no CUDA, no licence key and no internet connection.
- Databases, history and logs live in `%LOCALAPPDATA%\QRCAD` and survive uninstalling.
- The first launch takes about 53 seconds while Windows checks a program it has never seen;
  every launch after that takes about 1.3 seconds.
- Unsigned, so SmartScreen warns once: *More info* then *Run anyway*.

### Known limitations at this version

- Large databases could fail with `MemoryError` on a machine with other applications open.
  **Fixed in 1.1.0.**
- No GPU. TensorFlow has no GPU support on native Windows past 2.10, and the repository's PyTorch
  paths measured no faster than the CPU.
- LBE has no vertex budget, so very dense meshes cost about V^1.3.
