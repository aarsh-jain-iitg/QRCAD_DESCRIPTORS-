# QRCAD version history

Newest first. Every entry says **why** the version was made, **what** changed, and **what effect**
it has on someone using the app. Older entries are never rewritten or removed.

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
