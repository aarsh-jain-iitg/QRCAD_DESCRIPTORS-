# QRCAD desktop app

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
python -m pytest 01_code/tests -q    # 89 tests: descriptor invariance, cache, levels, end to end
```
Build the exe (20-40 min, needs MSVC Build Tools):
```
powershell -ExecutionPolicy Bypass -File 03_exe/build.ps1
```
That also builds the installer. **Send `03_exe/QRCAD_Setup_1.0.0.exe` (72 MB).** The recipient
runs it, picks "just me" (no admin) or "all users", and gets QRCAD in the Start menu with an
uninstaller. To rebuild only the installer after a UI change, run `03_exe/make_installer.ps1`
(about 2 min, no recompile). Zipping `03_exe/QRCAD/` and sending that still works if someone
would rather not install anything.

Caches, history and logs are stored in `%LOCALAPPDATA%\QRCAD\` and are **kept on uninstall**;
only the program folder is removed.

The app installs as **QRCAD Parikalp** into `Parikalp\QRCAD`, with its own Start-menu folder and
desktop shortcut. That is deliberate: the older Electron "QRCAD 3D Retrieval System" 2.0.0 owns
`%LOCALAPPDATA%\Programs\QRCAD` and the desktop shortcut `QRCAD.lnk`, so a plain "QRCAD" install
would land inside that app's folder and replace its shortcut. Both can be installed at once. If
you remove the old one, the names here can be shortened to plain "QRCAD" in `03_exe/installer.iss`.

## Shipping to other PCs

**The app window.** QRCAD draws its window with Microsoft WebView2, which every Windows 11 and
most Windows 10 machines already have. `desktop.py` checks for it at start-up and picks, in order:

1. a fixed-version runtime in a `webview2` folder beside `QRCAD.exe`, if you put one there
   (download "Fixed Version" from Microsoft's WebView2 page, unzip it into `QRCAD/webview2/`:
   ~180 MB, needs no install and no admin rights, works fully offline);
2. the runtime installed on the PC;
3. **nothing installed: the app opens in the default browser instead.** Same UI, same features.

So it always runs. Bundle the fixed version only if you need the window itself everywhere.

**Code signing.** An unsigned exe shows "Unknown publisher" and a SmartScreen warning on first run
(click *More info* then *Run anyway*). `03_exe/sign.ps1` signs the build and `build.ps1` calls it:

| How | Command | Result |
|---|---|---|
| Unsigned | (default) | SmartScreen warns on every PC |
| Self-signed | `.\sign.ps1 -Path QRCAD\QRCAD.exe -SelfSigned` | Shows "Parikalp" **only** on PCs where you install the exported `Parikalp-code-signing.cer` under Trusted Root. Good for your own machines, not for outside customers |
| OV certificate | `$env:QRCAD_SIGN_PFX="cert.pfx"; $env:QRCAD_SIGN_PASS="..."` then build | Name shows everywhere; SmartScreen still warns until the app earns reputation |
| EV certificate | same, or `$env:QRCAD_SIGN_THUMBPRINT` for a hardware token | Name shows everywhere and SmartScreen trusts it immediately |

Only a bought OV/EV certificate removes the SmartScreen warning for strangers; everything else is a
workaround. Sending the zip over USB or an internal share instead of a download also avoids the
warning, because Windows only marks files that came from the internet.

## Levels
Each level contains the one below it. The cache is stored per (file, descriptor), so building a
higher level only computes the new descriptors. Going back down a level deletes nothing.

| Level | Descriptors | Measured on 713 real parts, 13 workers |
|---|---|---|
| Fast | dad, t1, d1, crs_r, paf (5) | 19.5 s |
| Balanced | + phd, d2, triangle, shps (9) | +44.7 s |
| High | + lbe, mts, d4 (12) | +56.8 s |
| Maximum | + ncf, curvature, crs_a (15) | +4.1 min (curvature alone costs 3.25 s/part) |

Workers = every core that fits in 75 % of RAM, at 900 MB each. One Maximum worker peaked at
816 MB on the largest part. The cache is saved every 200 files, and a stopped build resumes
where it left off.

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
| `02_ui/static/` | UI (index.html, app.js), logo, photo, vendored three.js |
| `02_ui/static/parts/` | The 30 part renders on the guide page, from the Descriptor_Alignment deck |
| `03_exe/build.ps1` | Nuitka build script; ends by building the installer |
| `03_exe/installer.iss` | Inno Setup script: Start menu, shortcuts, uninstaller |
| `03_exe/make_installer.ps1` | Builds the installer on its own, without recompiling |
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
| 2026-11-27 | Inno Setup installer: Start menu, desktop shortcut, uninstaller, per-user or all-users |
| 2026-11-27 | Orthographic 3D views; "What the descriptors mean" card page using the real A/B part pairs from the Descriptor_Alignment deck, linked from results |
| 2026-11-27 | WebView2 fallback to the default browser, optional code signing |
| 2026-11-27 | Initial app: 4 levels, cancel and checkpoints, RAM-aware workers, reasons on every hit, Parikalp UI with guide and contact page, Nuitka build |
