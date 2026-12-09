"""
================================================================================
FILE: fetch_abc.py
================================================================================
PURPOSE:
    Build a QRCAD database out of the ABC CAD dataset (1M Onshape models,
    deep-geometry.github.io/abc-dataset). Downloads one chunk, extracts only as
    many models as asked for, splits each merged model back into its separate
    solid bodies, and writes them as one flat folder of STL files.

    Why the splitting: ABC publishes per-part STLs only as individual per-model
    downloads with no index. The only bulk format is "stl2", where the parts of
    a model are merged into one mesh. QRCAD makes one descriptor vector per
    file, and a merged assembly would be indexed as a single shape: T1 would
    count its bodies instead of describing a part, MTS would measure the gaps
    between parts as walls, and each part's proportions would be lost to the
    whole-model normalisation. Splitting by connected component undoes that.

INPUTS:
    - CLI: --chunk, --max-parts, --out, --cache, --min-speed, --wait-interval,
      --max-wait, --keep-archive, --no-split, --register
    - Network: deep-geometry.github.io (chunk list, md5) and archive.nyu.edu.
    - 7-Zip (7z.exe) on PATH or in Program Files.

OUTPUTS:
    - <out>/<abc-id>_<n>.stl, one solid body per file.
    - The downloaded .7z under <out>/../_abc_cache/ unless --keep-archive=no.

DEPENDENCIES:
    stdlib      : argparse, hashlib, logging, pathlib, re, shutil, subprocess,
                  sys, tempfile, time, urllib
    third-party : trimesh (splitting and re-export)
    internal    : (none; the app is reached over its own HTTP API)

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-11-30
================================================================================
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
CACHE_DIR = DATASET_DIR / "_abc_cache"
SCRIPTS_DIR = ROOT_DIR / "scripts"
STEP_WORKER = SCRIPTS_DIR / "abc_step_to_stl.py"

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
BASE_URL = "https://deep-geometry.github.io/abc-dataset/data/"
MD5_LIST = "md5.yml"
# (chunk list, member extension) per source format. stl2 is ABC's own mesh, but that
# chunk is 9.15 GB and the mirror honours no Range request, so a cut connection
# restarts it; step is 1.56 GB and arrives in one go, at the cost of meshing it here.
FORMATS = {"stl2": ("stl2_v00.txt", ".stl"), "step": ("step_v00.txt", ".step")}
MESH_LINEAR = 0.005                # [-] linear deflection, relative to shape size
MESH_ANGULAR = 0.5                 # [rad] angular deflection
PROGRESS_EVERY = 5.0               # [s] between progress lines while meshing
MIN_FACES = 12                     # [-] below this a "body" is debris, not a part
BLOCK = 1 << 20                    # [bytes] download block
SEVENZIP = ("7z", r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe")

FREECAD = ("freecadcmd", r"C:\Program Files\FreeCAD 1.1\bin\freecadcmd.exe",
           r"C:\Program Files\FreeCAD 1.0\bin\freecadcmd.exe")

logger = logging.getLogger("fetch_abc")


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def find_7z() -> str:
    """Path to a usable 7z executable."""
    for cand in SEVENZIP:
        found = shutil.which(cand) if "\\" not in cand else (cand if Path(cand).is_file() else None)
        if found:
            return found
    raise FileNotFoundError("7-Zip not found: install it (winget install 7zip.7zip) or add 7z to PATH")


def find_freecad() -> str:
    """Path to freecadcmd, which meshes the STEP models (--format step only)."""
    for cand in FREECAD:
        found = shutil.which(cand) if "\\" not in cand else (cand if Path(cand).is_file() else None)
        if found:
            return found
    raise FileNotFoundError("FreeCAD not found: install it (winget install FreeCAD.FreeCAD) "
                            "or add freecadcmd to PATH")


def fetch_text(name: str) -> str:
    with urllib.request.urlopen(BASE_URL + name, timeout=120) as r:
        return r.read().decode(errors="replace")


def chunk_url(chunk: int, list_name: str) -> tuple[str, str]:
    """(url, filename) of one chunk, from the chunk list of the chosen format."""
    lines = [l.split() for l in fetch_text(list_name).splitlines() if l.strip()]
    if not 0 <= chunk < len(lines):
        raise ValueError(f"--chunk must be 0..{len(lines) - 1}")
    url, name = lines[chunk][0], lines[chunk][1]
    return url, name


def md5_of(path: Path) -> str:
    """md5 of a file, read in blocks."""
    digest = hashlib.md5()
    with path.open("rb") as fh:
        while block := fh.read(BLOCK):
            digest.update(block)
    return digest.hexdigest()


def expected_md5(name: str) -> str | None:
    m = re.search(rf"^{re.escape(name)}:\s*([0-9a-f]{{32}})", fetch_text(MD5_LIST), re.M)
    return m.group(1) if m else None


def download(url: str, dest: Path, want_md5: str | None, attempts: int = 12) -> Path:
    """
    Download with resume, retrying when the connection drops.

    An 8.7 GB transfer from the ABC mirror is routinely cut short part-way
    (http.client.IncompleteRead), so each attempt re-opens the request with a
    Range header starting from whatever is already on disk.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    # The mirror sends no Content-Length on the REST endpoint and answers 200 to a
    # Range request, so size alone cannot tell a finished archive from a partial
    # one: without this check a kept archive would be deleted and pulled again.
    if dest.exists() and want_md5 and md5_of(dest) == want_md5:
        logger.info("archive already present and verified (%.2f GB)", dest.stat().st_size / 2**30)
        return dest
    for attempt in range(1, attempts + 1):
        have = dest.stat().st_size if dest.exists() else 0
        try:
            req = urllib.request.Request(url)
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=120) as r:
                total = int(r.headers.get("Content-Length", 0)) + (have if r.status == 206 else 0)
                if have and r.status != 206:          # server ignored the range: start over
                    logger.warning("server will not resume; restarting the download")
                    dest.unlink(missing_ok=True)
                    have, total = 0, int(r.headers.get("Content-Length", 0))
                if total and have >= total:
                    logger.info("archive already complete (%.2f GB)", have / 2**30)
                    break
                logger.info("downloading %.2f GB%s (attempt %d)",
                            (total - have) / 2**30, " (resuming)" if have else "", attempt)
                with dest.open("ab" if have else "wb") as fh:
                    done = have
                    while chunk := r.read(BLOCK):
                        fh.write(chunk)
                        done += len(chunk)
                        if total:
                            print(f"\r  {done / 2**30:6.2f} / {total / 2**30:.2f} GB"
                                  f"  {100 * done / total:5.1f}%", end="", flush=True)
                print()
            break
        except Exception as exc:                      # dropped connection, reset, timeout
            got = dest.stat().st_size if dest.exists() else 0
            print()
            if attempt == attempts:
                raise
            if got <= have:                           # no forward progress: back off harder
                time.sleep(min(60, 5 * attempt))
            logger.warning("%s after %.2f GB; resuming (%d/%d)",
                           type(exc).__name__, got / 2**30, attempt, attempts)

    if want_md5:
        logger.info("verifying checksum")
        if md5_of(dest) != want_md5:
            raise RuntimeError(f"md5 mismatch for {dest.name}: delete it and retry")
        logger.info("checksum ok")
    return dest


def list_members(sevenzip: str, archive: Path, ext: str = ".stl") -> list[str]:
    """Paths of the archive's members with this extension, without extracting it."""
    out = subprocess.run([sevenzip, "l", "-ba", "-slt", str(archive)],
                         capture_output=True, text=True, check=True).stdout
    pattern = r"^Path = (.+%s)\s*$" % re.escape(ext)
    return [m.group(1).strip() for m in re.finditer(pattern, out, re.M | re.I)]


def extract(sevenzip: str, archive: Path, members: list[str], into: Path) -> None:
    """Extract only the named members (7z takes the list from a file, not argv)."""
    into.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
        fh.write("\n".join(members))
        listfile = fh.name
    try:
        subprocess.run([sevenzip, "x", str(archive), f"-o{into}", f"-i@{listfile}", "-y", "-bso0", "-bsp0"],
                       check=True)
    finally:
        Path(listfile).unlink(missing_ok=True)


def split_to_parts(stl: Path, out_dir: Path, split: bool) -> int:
    """
    Write each solid body of one ABC model as its own STL. Returns how many.

    ABC's bulk format merges a model's parts into one mesh, so a model with
    three bolts arrives as one file; QRCAD wants one file per part.
    """
    import trimesh
    try:
        # process=True merges the duplicated vertices an STL stores: without it every
        # triangle is its own connected component and split() returns only debris
        mesh = trimesh.load(stl, force="mesh", process=True)
    except Exception as exc:                                  # a broken model is skipped, not fatal
        logger.debug("unreadable %s: %s", stl.name, exc)
        return 0
    if mesh is None or len(getattr(mesh, "faces", ())) < MIN_FACES:
        return 0

    stem = safe_stem(stl)

    bodies = [mesh]
    if split:
        try:
            parts = mesh.split(only_watertight=False)
            kept = [p for p in parts if len(p.faces) >= MIN_FACES]
            if len(kept) > 1:
                bodies = kept
        except Exception as exc:
            logger.debug("split failed for %s: %s", stl.name, exc)

    written = 0
    for i, body in enumerate(bodies):
        dest = out_dir / (f"{stem}.stl" if len(bodies) == 1 else f"{stem}_{i:02d}.stl")
        try:
            body.export(dest)
            written += 1
        except Exception as exc:
            logger.debug("export failed for %s: %s", dest.name, exc)
    return written


def probe_speed(url: str, seconds: float = 12.0) -> float:
    """
    Throughput of the first few seconds of a download [MB/s].

    archive.nyu.edu runs Apache mod_qos and rate-limits an IP that has just pulled
    several GB, dropping it from megabytes to tens of kilobytes per second. Since the
    mirror sends chunked responses with no Accept-Ranges, a slow attempt cannot be
    resumed and is pure waste, so measure before committing to 8.7 GB.
    """
    got, t0 = 0, time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            while time.perf_counter() - t0 < seconds:
                block = r.read(1 << 16)
                if not block:
                    break
                got += len(block)
    except Exception:
        pass
    elapsed = max(time.perf_counter() - t0, 1e-3)
    return got / elapsed / 2**20


def register(folder: Path) -> bool:
    """Add the folder to a running QRCAD and select it. False if the app is not up."""
    try:
        import psutil
    except ImportError:
        return False
    for proc in psutil.process_iter(["name", "pid"]):
        if proc.info["name"] != "QRCAD.exe":
            continue
        try:
            ports = {c.laddr.port for c in proc.net_connections(kind="inet") if c.status == "LISTEN"}
        except Exception:
            continue
        for port in ports:
            try:
                body = json.dumps({"path": str(folder)}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{port}/api/databases", data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    db = json.load(r)["db"]
                urllib.request.urlopen(urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/databases/{db['id']}/select", data=b"{}",
                    headers={"Content-Type": "application/json"}), timeout=30).read()
                logger.info("registered with the running app and selected it")
                return True
            except Exception:
                continue
    return False


def safe_stem(stl: Path) -> str:
    """
    A filename-safe stem for one ABC model.

    ABC names a model's own STLs things like "Part Studio 1 - Part 2.stl", whose stem
    ends in a space; Windows will not create such a file. Prefer the numeric ABC id from
    the file or its folder, and fall back to a scrubbed stem.
    """
    for candidate in (stl.name, stl.parent.name):
        m = re.match(r"(\d{4,})", candidate)
        if m:
            return m.group(1)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stl.stem).strip("_. ")
    return cleaned or "part"


# ── CORE CLASSES / MAIN FUNCTIONS ─────────────────────────────────────────────
def convert_step(freecad: str, staging: Path, out: Path, workers: int, split: bool) -> int:
    """
    Mesh every extracted STEP model into STL parts. Returns how many were written.

    Work is spread over `workers` FreeCAD processes, because Part/MeshPart live in
    FreeCAD's own interpreter and cannot be imported here. freecadcmd takes no
    script arguments (it treats argv as documents to open), so each worker reads
    its slice of the file list out of the environment; each writes to a log file
    rather than a pipe, since FreeCAD streams tessellation progress to stdout and
    would fill a pipe that the parent is not yet reading.
    """
    paths = sorted(str(path) for path in staging.rglob("*.step"))
    if not paths:
        return 0
    out.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(workers, len(paths)))
    logger.info("meshing %d models in %d FreeCAD workers", len(paths), workers)

    procs, logs, handles = [], [], []
    try:
        for i in range(workers):
            listfile = staging / f"_worker_{i}.txt"
            # round-robin, so the few very large models do not all land on one worker
            listfile.write_text("\n".join(paths[i::workers]), encoding="utf-8")
            log = staging / f"_worker_{i}.log"
            logs.append(log)
            handle = log.open("w", encoding="utf-8")
            handles.append(handle)
            env = {**os.environ,
                   "ABC_STEP_LIST": str(listfile),
                   "ABC_OUT": str(out),
                   "ABC_SPLIT": "1" if split else "0",
                   "ABC_LINEAR": str(MESH_LINEAR),
                   "ABC_ANGULAR": str(MESH_ANGULAR)}
            procs.append(subprocess.Popen([freecad, STEP_WORKER.name], cwd=str(SCRIPTS_DIR),
                                          env=env, stdout=handle, stderr=subprocess.STDOUT))

        while any(proc.poll() is None for proc in procs):
            time.sleep(PROGRESS_EVERY)
            print(f"\r  {len(list(out.glob('*.stl')))} parts written", end="", flush=True)
        print()
    finally:
        for handle in handles:
            handle.close()

    written, failures = 0, []
    for log in logs:
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("OK "):
                written += int(line.split(" ", 2)[1])
            elif line.startswith("FAIL "):
                failures.append(line[5:])
    if failures:
        logger.warning("%d of %d models failed to mesh, e.g. %s",
                       len(failures), len(paths), "; ".join(failures[:3]))
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Make a QRCAD database from one ABC dataset chunk.")
    p.add_argument("--chunk", type=int, default=0, help="which chunk, 0..99 (default 0)")
    p.add_argument("--format", choices=sorted(FORMATS), default="stl2",
                   help="source format: stl2 = ABC's own merged meshes, 9.15 GB per chunk and "
                        "the mirror cannot resume it; step = the CAD models, 1.56 GB per chunk, "
                        "meshed here by FreeCAD (default stl2)")
    p.add_argument("--workers", type=int, default=0,
                   help="FreeCAD meshing processes for --format step (0 = min(cpu, 12))")
    p.add_argument("--max-parts", type=int, default=2000,
                   help="stop after this many STL files, or with --format step cap the models "
                        "extracted, since bodies per model are unknown until they are meshed "
                        "(default 2000; 0 = the whole chunk)")
    p.add_argument("--out", type=Path, default=None, help="output folder (default dataset/abc_<chunk>)")
    p.add_argument("--no-split", action="store_true",
                   help="keep merged models as one file instead of splitting into bodies")
    p.add_argument("--min-speed", type=float, default=1.0,
                   help="MB/s the mirror must give before starting; 0 disables the check "
                        "(default 1.0; it rate-limits an IP that just pulled several GB)")
    p.add_argument("--wait-interval", type=int, default=10,
                   help="minutes between speed probes while rate-limited (default 10)")
    p.add_argument("--max-wait", type=float, default=12.0,
                   help="hours to keep waiting for the limit to lift (default 12)")
    p.add_argument("--cache", type=Path, default=None,
                   help="where to put the .7z and the staging folder (default: beside --out)")
    p.add_argument("--keep-archive", action="store_true", help="keep the downloaded .7z for reuse")
    p.add_argument("--register", action="store_true", help="add the folder to a running QRCAD")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sevenzip = find_7z()
    chunk_list, member_ext = FORMATS[args.format]
    freecad = find_freecad() if args.format == "step" else ""
    out = args.out or DATASET_DIR / f"abc_{args.chunk:04d}"
    out.mkdir(parents=True, exist_ok=True)
    # the archive is ~8.7 GB: keep it next to the dataset, not inside the repo
    cache = args.cache or (out.parent / "_abc_cache")
    cache.mkdir(parents=True, exist_ok=True)

    url, name = chunk_url(args.chunk, chunk_list)
    archive = cache / name
    logger.info("chunk %d: %s", args.chunk, name)

    if args.min_speed > 0 and not archive.exists():
        deadline = time.time() + args.max_wait * 3600
        while True:
            mbps = probe_speed(url)
            if mbps >= args.min_speed:
                logger.info("mirror is giving %.2f MB/s; starting", mbps)
                break
            if time.time() >= deadline:
                raise SystemExit(f"mirror still rate-limited at {mbps:.2f} MB/s after "
                                 f"{args.max_wait} h; try again later or from another network")
            logger.info("mirror rate-limited at %.2f MB/s (want %.1f); waiting %d min",
                        mbps, args.min_speed, args.wait_interval)
            time.sleep(args.wait_interval * 60)

    download(url, archive, expected_md5(name))

    members = list_members(sevenzip, archive, member_ext)
    logger.info("%d models in the archive", len(members))
    # take an even spread rather than the first N: ABC ids cluster by upload batch
    if args.max_parts and len(members) > args.max_parts:
        step = len(members) / args.max_parts
        members = [members[int(i * step)] for i in range(args.max_parts)]

    staging = Path(tempfile.mkdtemp(prefix="abc_", dir=cache))
    try:
        logger.info("extracting %d models", len(members))
        extract(sevenzip, archive, members, staging)

        if args.format == "step":
            written = convert_step(freecad, staging, out,
                                   args.workers or min(os.cpu_count() or 1, 12),
                                   split=not args.no_split)
        else:
            written = 0
            for i, stl in enumerate(sorted(staging.rglob("*.stl")), start=1):
                written += split_to_parts(stl, out, split=not args.no_split)
                if i % 200 == 0:
                    print(f"\r  {i} models -> {written} parts", end="", flush=True)
                if args.max_parts and written >= args.max_parts:
                    break
            print()
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if not args.keep_archive:
            archive.unlink(missing_ok=True)

    total = len(list(out.glob("*.stl")))
    logger.info("%d STL parts in %s", total, out)
    if args.register and not register(out):
        logger.warning("QRCAD is not running; add the folder yourself on the Databases page")
    if not args.register:
        print(f"\nAdd this folder in QRCAD -> Databases:\n  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# ==============================================================================
# END OF FILE: fetch_abc.py
# ==============================================================================
# SUMMARY:
#   Downloads one ABC dataset chunk and turns it into a flat folder of STL
#   parts that QRCAD can index, splitting merged models into solid bodies.
#
# USAGE EXAMPLE:
#   $ python scripts/fetch_abc.py --chunk 0 --max-parts 2000 --register
#   $ python scripts/fetch_abc.py --chunk 3 --max-parts 0 --keep-archive
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] One chunk is ~8.7 GB; the whole stl2 set is ~600 GB.
#   - [ ] Splitting by connected component treats a legitimately multi-body
#         part as several parts, which is what T1 would otherwise have counted.
#
# CHANGELOG:
#   2026-11-30  Initial implementation
#   2026-11-30  --cache, so the archive need not live inside the repo
#   2026-11-30  download() retries and resumes: the mirror cuts long transfers short
#   2026-11-30  wait out mod_qos rate-limiting instead of crawling through it
# ==============================================================================
