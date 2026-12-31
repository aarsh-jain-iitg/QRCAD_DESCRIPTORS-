# CADFinder desktop app

## What This Does
A Windows desktop app that finds CAD parts that look alike. Point it at a folder of STL files
(a *database*), build its cache once at one of four levels, then search it with one part or a
whole folder of parts. Every match comes with the reasons: which of the 15 shape descriptors
make it similar and which make it different, with the similarity and rank on each. It is
training-free (no model, no labels) and runs on the CPU. It ships as a compiled exe
(Nuitka, Python compiled to C), so the recipient never gets the source.

## Setup
Developers only. The exe needs nothing installed besides the WebView2 runtime, which Windows 11 includes.
```
pip install -r requirements.txt
```

## Usage
Run from source:
```
python 02_ui/desktop.py              # the app window
python 02_ui/server.py 5055          # or the same UI in a browser at http://127.0.0.1:5055
python -m pytest 01_code/tests -q    # 92 tests: descriptor invariance, cache, levels, corrupt files, end to end
```
Build the exe (about 80 min, needs MSVC Build Tools):
```
powershell -ExecutionPolicy Bypass -File 03_exe/build.ps1
```
That also builds the installer. **Send `03_exe/CADFinder_Setup_1.5.0.exe`.** The recipient
runs it, picks "just me" (no admin) or "all users", and gets CADFinder in the Start menu with an
uninstaller. To rebuild only the installer after a UI change, run `03_exe/make_installer.ps1`
(about 2 min, no recompile). Zipping `03_exe/CADFinder/` and sending that still works if someone
would rather not install anything.

Send `03_exe/CADFinder_Install_Guide_1.5.0.pdf` with it: a 10-page branded guide that walks a new user from
the setup file to their first search, with annotated screenshots of the real installer and app.
Rebuild it with `python 03_exe/make_guide.py` after a UI change, re-shooting the screenshots in
`03_exe/guide_assets/` first if a screen moved.

Caches, history and logs are stored in `%LOCALAPPDATA%\CADFinder\` and are **kept on uninstall**;
only the program folder is removed.

The app installs as **CADFinder** into `Programs\CADFinder`, with a Start-menu and desktop shortcut.
It was called **QRCAD** up to 1.1.0; the installer keeps the same AppId, so it replaces a QRCAD
install in place rather than sitting beside it, and `%LOCALAPPDATA%\QRCAD` is renamed to
`%LOCALAPPDATA%\CADFinder` on first run so existing caches and history survive the rename.

## Launch time

Measured 2026-11-27 on the installed build: **the first launch takes about 53 s, every launch after
it takes 1.3 s.** Windows scans a 229 MB binary it has never seen before, and that happens in the
OS loader before any of this app's code runs, so nothing in the app can mask it. An earlier attempt
to pre-warm the scan from the installer (reading the exe behind the progress bar) was measured and
made no difference, because Windows scans on execute rather than on read; it was removed. The only
real fix is signing the binary (`03_exe/sign.ps1`).

For reference, once running: Flask and the whole scientific stack import in 4.5 s cold in plain
Python, and the UI page is served 0.4 s after the process starts in the frozen build.

## Levels
Each level contains the one below it. The cache is stored per (file, descriptor), so building a
higher level only computes the new descriptors. Going back down a level deletes nothing.

| Level | Descriptors | Measured on 713 real parts, 13 workers |
|---|---|---|
| Fast | dad, t1, d1, crs_r, paf (5) | 19.5 s |
| Balanced | + phd, d2, triangle, shps (9) | +44.7 s |
| High | + lbe, mts, d4 (12) | +56.8 s |
| Maximum | + ncf, curvature, crs_a (15) | +4.1 min (curvature alone costs 3.25 s/part) |

Workers = as many as **free** memory allows, 900 MB each, capped at 60 % of whatever is still
available and never more than the core count. A worker peaks near 860 MB at Maximum whatever the
mesh size, because the descriptors allocate from `n_samples` rather than from the triangle count:
a 2 KB part costs the same as a 13 MB one. Sizing from *total* RAM instead put 13 workers on a
16 GB machine, 11.2 GB of pool against 8 GB free, and the build died with `MemoryError` on
allocations of a few hundred KB — Windows refuses those once committed memory hits its limit,
however free the RAM looks. Set `workers` in config.toml to force a number.

Files are checked before a worker sees them: empty, too short, or a binary STL whose declared
triangle count does not match its size are rejected during discovery with a reason, so a corrupt
file never costs a worker slot or a timeout.

The cache is saved every 200 files, and a stopped build resumes where it left off.

## File Map
| File | Purpose |
|---|---|
| `01_code/src/levels.py` | The 4 levels, descriptor weights, measured cost per descriptor |
| `01_code/src/reasons.py` | Per-descriptor sentences, plus the plain-English card text (CARDS) |
| `01_code/src/orchestrator.py` | build (pool, checkpoints, cancel), query, rank, evaluate |
| `01_code/src/config.py`, `config.toml` | Settings, validation, RAM-aware worker count |
| `01_code/src/preprocessing.py` | STL → normalised mesh, samples, diameter, axes |
| `01_code/src/descriptors/` | The 15 descriptors (unchanged from NEW_QCAD) |
| `01_code/src/cache.py` | Content-addressed vector cache |
| `01_code/src/database/`, `compression/` | FAISS / numpy index; PCA / identity |
| `01_code/src/sample_dataset.py` | Synthetic parts used by the tests |
| `01_code/tests/` | pytest suite |
| `02_ui/desktop.py` | Entry point: local server + pywebview window |
| `02_ui/server.py` | Flask API: databases, builds, search, batch, history, tour state |
| `02_ui/redesign/` | UI since 1.5.0 (index.html and its scripts), with its design notes and tests |
| `02_ui/pose.py` | Lines two parts up in the same pose and measures their sizes |
| `02_ui/static/` | Logo, icon, vendored three.js; also the UI up to 1.4.0, no longer shipped |
| `02_ui/static/parts/` | The 30 part renders on the guide page, from the Descriptor_Alignment deck |
| `03_exe/build.ps1` | Nuitka build script; ends by building the installer |
| `03_exe/installer.iss` | Inno Setup script: Start menu, shortcuts, uninstaller |
| `03_exe/make_installer.ps1` | Builds the installer on its own, without recompiling |
| `VERSIONS.md` | Why each version exists, what changed, what it affects |
| `03_exe/make_guide.py` | Builds the install guide PDF from `guide_assets/` |
| `03_exe/guide_assets/` | Screenshots and logos the guide is made from |
| `03_exe/sign.ps1` | Optional code signing (self-signed, OV or EV certificate) |

## Physics / Domain Assumptions
- All 15 descriptors are invariant to translation, rotation, scale and reflection (see `DOCS/` in NEW_QCAD).
- Weights are the Keep/Weight PDF §6 prior, to be replaced when the BLR re-ranker ships.
- A file is indexed at a level only if every descriptor of that level succeeded. On `small_set`,
  10 of 713 files fail LBE ("Factor is exactly singular"), so they are absent from High and Maximum.
- No GPU: TensorFlow has no native Windows GPU after 2.10, and the repo's torch paths were
  measured no faster than the CPU.

## Changelog
| Date | Change |
|---|---|
| 2026-12-31 | **1.5.1**: screens slide in when you switch tabs (installer not built yet) |
| 2026-12-31 | **1.5.0**: the redesigned UI is the app; the build keeps the previous version's folder and no longer closes an installed CADFinder |
| 2026-12-18 | Descriptor weights are **uniform**: the PDF prior measured worse on both benchmarks (void same-part top-1 0.985 -> 0.992 at Maximum, 0.799 -> 0.902 at Fast, corrected 2026-12-29 for a tied pair of parts; PSB category NN 0.486 -> 0.520). Existing databases report "Built with older settings" and need one index re-fit per level, with no re-extraction (weights are not in the cache key) |
| 2026-12-14 | **1.2.0**: renamed QRCAD -> **CADFinder** everywhere (same AppId, and `%LOCALAPPDATA%\QRCAD` is migrated on first run so built caches survive); support is the company's - `support@parikalp.com` on the contact page and in the guide, personal photo/number/emails removed and the image files deleted so they no longer ship; one `-AppVersion` for build and installer; corrupt-file tests actually run |
| 2026-12-07 | **1.1.0**: worker pool sized from free memory (fixes `MemoryError` on an 18k-file build); corrupt STLs rejected during discovery; honest progress label; `VERSIONS.md`; `--low-memory --jobs=6` so the build survives a 16 GB machine |
| 2026-11-27 | Install guide PDF; app icon is the full logo; publisher is Parikalp Solutions Pvt Ltd; PIL and lxml dropped from the build |
| 2026-11-27 | Inno Setup installer: Start menu, desktop shortcut, uninstaller, per-user or all-users. Installs as plain "QRCAD" (the old 2.0.0 was uninstalled to free the name) |
| 2026-11-27 | Orthographic 3D views; "What the descriptors mean" card page using the real A/B part pairs from the Descriptor_Alignment deck, linked from results |
| 2026-11-27 | WebView2 fallback to the default browser, optional code signing |
| 2026-11-27 | Initial app: 4 levels, cancel and checkpoints, RAM-aware workers, reasons on every hit, Parikalp UI with guide and contact page, Nuitka build |
