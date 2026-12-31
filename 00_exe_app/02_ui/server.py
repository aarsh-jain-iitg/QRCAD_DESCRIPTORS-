"""
================================================================================
FILE: server.py
================================================================================
PURPOSE:
    Local Flask server behind the CADFinder desktop window. A "database" is any
    folder of STL files with its own cache. Builds run at one of four levels
    (src/levels.py); search and batch search use the chosen level's index and
    return every hit with per-descriptor scores and plain-language reasons.

INPUTS:
    - HTTP requests from the UI (/ opens redesign/ at /new/; static/ holds shared files), bound to 127.0.0.1 only.
    - CADFINDER_HOME environment variable (optional): where caches and state live;
      default %LOCALAPPDATA%\\CADFinder (or ~/.cadfinder).

OUTPUTS:
    - <home>/db/<db_id>/{<folder>/vectors.npz, _index_<level>/...}
    - <home>/app/{state.json, history.json, queries/, batch/}

DEPENDENCIES:
    stdlib      : collections, dataclasses, errno, hashlib, json, logging, math,
                  os, re, shutil, subprocess, sys, threading, time, uuid
    third-party : flask, numpy, trimesh
    internal    : pose, src.cache, src.config, src.descriptors, src.levels,
                  src.orchestrator, src.reasons

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-31
================================================================================
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import trimesh
from flask import Flask, abort, jsonify, redirect, request, send_file, send_from_directory

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
UI_DIR = Path(__file__).resolve().parent
CODE_DIR = UI_DIR.parent / "01_code"                     # dev layout; in the exe src/ is compiled in
if CODE_DIR.is_dir() and str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
STATIC_DIR = UI_DIR / "static"
REDESIGN_DIR = UI_DIR / "redesign"                       # the screens, served at /new/
HOME_DIR = Path(os.environ.get("CADFINDER_HOME") or
                (Path(os.environ["LOCALAPPDATA"]) / "CADFinder" if "LOCALAPPDATA" in os.environ
                 else Path.home() / ".cadfinder"))
# The app was QRCAD up to 1.1.0. Carry its databases, history and built caches over rather than
# making the user rebuild them; only when the new folder does not exist yet, so this runs once.
_OLD_HOME = (Path(os.environ["LOCALAPPDATA"]) / "QRCAD" if "LOCALAPPDATA" in os.environ
             else Path.home() / ".qrcad")
if not HOME_DIR.exists() and _OLD_HOME.is_dir():
    try:
        _OLD_HOME.rename(HOME_DIR)
    except OSError:
        pass                                  # in use or across volumes: start fresh, lose nothing
DB_CACHE_DIR = HOME_DIR / "db"
APP_DIR = HOME_DIR / "app"
STATE_FILE = APP_DIR / "state.json"
HISTORY_FILE = APP_DIR / "history.json"
QUERY_DIR = APP_DIR / "queries"
BATCH_DIR = APP_DIR / "batch"

import pose  # noqa: E402
from src.cache import MANIFEST, atomic_write_bytes  # noqa: E402
from src.config import DEFAULT_CONFIG, load_config  # noqa: E402
from src.descriptors import DescriptorError, make_descriptors  # noqa: E402
from src.levels import LEVELS, PREPROCESS_MS, descriptors_for, ms_per_part, weights_for  # noqa: E402
from src.orchestrator import (BuildCancelled, _run_jobs, build, load_state,  # noqa: E402
                              query, rank_vectors, resolve_device, stl_problem)
from src.reasons import CARDS, INFO, explain  # noqa: E402

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
MAX_UPLOAD_MB = 4096
MAX_HISTORY = 50
MAX_RECENT = 10
# how the engine reports a file it could not open, in its saved failures
READ_FAULT = re.compile(r"(FileNotFound|Permission|OS)Error|ValueError: string is not a file")
MIN_FREE_BYTES = 1 << 20           # [bytes] less free space than this counts as a full disk
BATCH_TOP_K = 5
SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]")
DEFAULT_LEVEL = "balanced"
# How often the right part comes first [-]: same-part test, 1.4.0
HIT_RATE = {"fast": 0.918, "balanced": 0.972, "high": 0.979, "maximum": 0.990}
# Score limits per level [-], measured 2026-12-30 with 389 edited parts against 1,771.
# At most 1 in 100 true matches scores below CLOSE. The best unrelated part reached SAME in
# 2 to 6 searches of 100, so a hit marked "same" is likely the same part, not certain.
CLOSE = {"fast": 0.79, "balanced": 0.88, "high": 0.86, "maximum": 0.87}
SAME = {"fast": 0.95, "balanced": 0.95, "high": 0.90, "maximum": 0.90}

logger = logging.getLogger("cadfinder")
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["MAX_FORM_PARTS"] = None              # a batch can hold more than Flask's 1,000 files
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0      # UI files always fresh after an update
app.json.sort_keys = False                       # keep level order fast -> maximum
LOCK = threading.Lock()
CANCEL = threading.Event()
# One background job at a time (build or batch); builds can wait in QUEUE. LOCK guards both.
# pass = level being measured, ready = levels finished in this job, queue = ids of the libraries waiting,
# code = why it failed when the screens have a card for it ("disk_full", "folder_gone"),
# rebuild = everything is measured again, so stopping keeps only what was measured since it began
JOB: dict = {"state": "idle", "kind": None, "db": None, "level": None, "done": 0, "total": 0,
             "files": 0, "message": "",   # total = files needing work; files = all STLs in the folder
             "pass": None, "ready": [], "queue": [], "code": None, "rebuild": False}
QUEUE: list[dict] = []             # {"db": id, "level": str, "rebuild": bool}, first in line first
STATE: dict = {"databases": [], "active": None, "recent": [], "last_batch": None, "tour_done": False,
               "theme": None}                      # None = follow Windows
HISTORY: list[dict] = []
WINDOW = None                      # set by desktop.py: the pywebview window (native folder dialog)


class FolderGone(RuntimeError):
    """The library's folder disappeared (or lost every STL) before or during a build."""


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def add_recent(db: dict) -> None:
    STATE["recent"] = [{"id": db["id"], "name": db["name"], "path": db["path"], "t": time.time()}] + \
        [r for r in STATE["recent"] if r["id"] != db["id"]][:MAX_RECENT - 1]


def active_db() -> dict | None:
    return find_db(STATE["active"])


def allowed_stl(path_str: str) -> Path:
    """Resolve a hit path and make sure it lies in a registered database folder."""
    p = Path(path_str).resolve()
    roots = [Path(d["path"]) for d in STATE["databases"]]
    if p.suffix.lower() != ".stl" or not p.is_file() or not any(p.is_relative_to(r) for r in roots):
        abort(404)
    return p


def base_cfg():
    return load_config(DEFAULT_CONFIG, HOME_DIR)


def begin_job(kind: str, db: dict | None, level: str | None, target, *args) -> None:
    """Mark a job as running and start its thread. Caller holds LOCK."""
    CANCEL.clear()
    JOB.update({"state": "running", "kind": kind, "db": db["id"] if db else None, "level": level, "done": 0,
                "total": 0, "files": 0, "message": "", "pass": None, "ready": [], "code": None,
                "rebuild": kind == "build" and args[-1]})       # run_build(db, level, rebuild)
    threading.Thread(target=target, args=args, daemon=True).start()


def built_levels(db: dict) -> list[str]:
    return [lv for lv in LEVELS if (DB_CACHE_DIR / db["id"] / f"_index_{lv}" / "meta.json").is_file()]


def building(db: dict) -> list[str] | None:
    """Levels already finished if this library is being built right now, else None."""
    with LOCK:
        return list(JOB["ready"]) if _building(db) else None


def _building(db: dict) -> bool:
    """Caller holds LOCK."""
    return JOB["state"] == "running" and JOB["kind"] == "build" and JOB["db"] == db["id"]


def clean(part: str) -> str:
    return SAFE_NAME.sub("_", part).strip(" .") or "_"


def db_cfg(db: dict, level: str):
    """Pipeline config for one database at one level: own folder, own cache, own index."""
    p = Path(db["path"])
    return replace(base_cfg(), dataset_root=p.parent, datasets=(p.name,), cache_dir=DB_CACHE_DIR / db["id"],
                   enabled=descriptors_for(level), weights=weights_for(level), index_dir=f"_index_{level}")


def cover(db: dict) -> str | None:
    """The part drawn on a library's card: its first sound STL (stops looking at the first one)."""
    return next((str(p) for p in iter_stl(Path(db["path"])) if stl_problem(p) is None), None)


def db_at(folder: Path) -> dict | None:
    """The library that already uses this (resolved) folder."""
    return next((d for d in STATE["databases"] if Path(d["path"]) == folder), None)


def disk_full(exc: Exception) -> bool:
    """faiss reports a failed write as a plain RuntimeError, so the free space is checked too."""
    return getattr(exc, "errno", None) == errno.ENOSPC or shutil.disk_usage(HOME_DIR).free < MIN_FREE_BYTES


def file_info(path_str: str) -> dict:
    try:
        st = Path(path_str).stat()
        return {"size": st.st_size, "modified": st.st_mtime}
    except OSError:
        return {"size": None, "modified": None}


def find_db(db_id: str | None) -> dict | None:
    return next((d for d in STATE["databases"] if d["id"] == db_id), None)


def finish_job(state: str, message: str, code: str | None = None) -> None:
    """End the running job and, in the same step, start the next waiting build."""
    with LOCK:
        JOB.update(state=state, message=message, code=code)
        while QUEUE:
            nxt = QUEUE.pop(0)
            JOB["queue"] = queued_ids()
            db = find_db(nxt["db"])
            if db is not None:                    # removed while it waited: skip it
                begin_job("build", db, nxt["level"], run_build, db, nxt["level"], nxt["rebuild"])
                break


def folder_report(db: dict, level: str) -> dict:
    """
    What changed in a library's folder since this level was built.

    Compares the folder with the saved file list (manifest.json) and with the
    files the level's index holds: a stopped build, or one at a lower level,
    lists files and versions this index does not have.

    Returns
    -------
    dict
        n_files : int, STL files in the folder now
        new     : list[str], files the next build would add or measure again
        gone    : list[str], files that were measured and are no longer there
        failed  : list[[file, reason]], files this level cannot measure
    """
    folder, cache = Path(db["path"]), DB_CACHE_DIR / db["id"]
    now = {p.relative_to(folder).as_posix(): p for p in stl_files(folder)}
    out = {"n_files": len(now), "new": [], "gone": [], "failed": []}
    with LOCK:                       # Windows cannot replace an open file: never read while a build may save
        if _building(db):
            return out
        manifest = read_json(cache / folder.name / MANIFEST)
        index = read_json(cache / f"_index_{level}" / "meta.json")
    known = manifest.get("files", {})
    held = {i.split("/", 1)[1]: sha for i, sha in zip(index.get("ids", []), index.get("shas", []))}
    if held and HOME_DIR / index["paths"][0] != folder / next(iter(held)):
        held = {}                    # relinked, but not refitted yet: its hits point to the old folder
    slow = db.get("timed_out", {}).get(level) or {}
    used = {"preprocess", *descriptors_for(level)}
    bad: dict[str, str] = {}         # file hash -> first measure that failed
    for key, why in manifest.get("failures", {}).items():
        sha, measure = key.split(":")[:2]
        if measure in used and not READ_FAULT.match(why):
            bad.setdefault(sha, measure)
    for rel, p in sorted(now.items()):
        rec = known.get(rel)
        try:
            st = p.stat()
        except OSError:
            continue                 # deleted while we were looking
        same = rec is not None and (rec["size"], rec["mtime_ns"]) == (st.st_size, st.st_mtime_ns)
        if rel in held:
            if not same or held[rel] != rec["sha256"]:
                out["new"].append(rel)            # the index still holds an older version of this file
        elif not same:
            if stl_problem(p):
                out["failed"].append([rel, "The file is empty or damaged."])
            else:
                out["new"].append(rel)
        elif rec["sha256"] in bad:
            m = bad[rec["sha256"]]
            out["failed"].append([rel, "There is no shape in this file." if m == "preprocess" else
                                  f"The {INFO[m][0]} measure could not be worked out for this part."])
        elif slow.get(rel) == rec["sha256"]:
            out["failed"].append([rel, "Measuring this part took too long."])
        else:
            out["new"].append(rel)
    out["gone"] = sorted((known.keys() | held.keys()) - now.keys())
    return out


def finite(x: float | None) -> float | None:
    """NaN and infinity are not JSON: send null."""
    return float(x) if x is not None and math.isfinite(x) else None


def forget_read_faults(db: dict) -> None:
    """
    Drop saved failures of files that could not be opened, so the next build measures them.

    The engine saves "file not found" like a fault of the part itself, and then never tries
    that part again. Only the build thread writes the manifest, so call it from there.
    """
    path = DB_CACHE_DIR / db["id"] / Path(db["path"]).name / MANIFEST
    with LOCK:                       # folder_report() reads this file
        manifest = read_json(path)
        failures = manifest.get("failures", {})
        kept = {k: why for k, why in failures.items() if not READ_FAULT.match(why)}
        if len(kept) < len(failures):
            save_json(path, {**manifest, "failures": kept})


def iter_stl(folder: Path) -> Iterator[Path]:
    return (p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".stl")


def load_mesh(path: Path) -> trimesh.Trimesh:
    """Read an STL with its corners joined (volume needs that); ValueError if it holds no surface."""
    mesh = trimesh.load(path, force="mesh")
    if len(mesh.faces) == 0 or not mesh.area > 0:
        raise ValueError(f"no surface in {path.name}")
    return mesh


def pick_level(db: dict, asked: str | None) -> str:
    """Asked level if built, else the highest built level, else DEFAULT_LEVEL.

    While the library is building, only the levels finished in that build count:
    the files of the others may be half written.
    """
    ready = building(db)
    built = [lv for lv in built_levels(db) if ready is None or lv in ready]
    if asked in LEVELS and asked in built:
        return asked
    return built[-1] if built else (asked if asked in LEVELS else DEFAULT_LEVEL)


def progress(done: int, total: int) -> None:
    set_job(done=done, total=total)


def queue_build(db: dict, level: str, rebuild: bool) -> bool:
    """Build now, or wait in line if a job is running. Returns True if it waits."""
    with LOCK:
        if JOB["state"] != "running":
            begin_job("build", db, level, run_build, db, level, rebuild)
            return False
        waiting = next((q for q in QUEUE if q["db"] == db["id"]), None)
        if waiting:                               # one place in line per library, at the higher level asked
            waiting["level"] = max(waiting["level"], level, key=list(LEVELS).index)
            waiting["rebuild"] |= rebuild
        else:
            QUEUE.append({"db": db["id"], "level": level, "rebuild": rebuild})
        JOB["queue"] = queued_ids()
        return True


def queued_ids() -> list[str]:
    return [q["db"] for q in QUEUE if find_db(q["db"])]


def read_json(path: Path) -> dict:
    """A JSON object from disk; empty when missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def register(path: Path, name: str | None = None) -> dict:
    """Add a folder as a database (same folder -> same id, so its cache is reused)."""
    p = resolve_folder(path)
    db = db_at(p)
    if db is None:
        db_id = hashlib.sha1(str(p).lower().encode()).hexdigest()[:10]
        while find_db(db_id):        # taken by a library that has since been relinked to another folder
            db_id = hashlib.sha1(db_id.encode()).hexdigest()[:10]
        db = {"id": db_id, "name": name or p.name, "path": str(p), "last_build": None,
              "n_indexed": 0, "n_files": 0, "failures": []}
        STATE["databases"].append(db)
    elif name:
        db["name"] = name
    return db


def requested_folder(body: dict) -> Path:
    """The folder named in a request (a path pasted with quotes is fine); ValueError if unusable."""
    path = (body.get("path") or "").strip().strip('"')
    if not path:
        raise ValueError("Enter the folder that holds your STL files")
    return resolve_folder(Path(path))


def resolve_folder(path: Path) -> Path:
    p = path.expanduser().resolve()
    if not p.is_dir() or not p.name:
        raise ValueError(f"not a folder: {path}")
    return p


def save_history() -> None:
    save_json(HISTORY_FILE, HISTORY)


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, json.dumps(obj, indent=1).encode())


def save_state() -> None:
    save_json(STATE_FILE, STATE)


def search_fault(exc: DescriptorError) -> str:
    """Which code a failed query gets; query() puts the reason after "query <path>: "."""
    why = str(exc)
    if "unusable mesh" in why:
        return "no_shape"
    return "not_measured" if why.endswith("}") else "broken_file"      # {measure: message}


def set_job(**fields) -> None:
    with LOCK:
        JOB.update(fields)


def start_job(kind: str, db: dict | None, level: str | None, target, *args) -> bool:
    with LOCK:
        if JOB["state"] == "running":
            return False
        begin_job(kind, db, level, target, *args)
    return True


def stl_files(folder: Path) -> list[Path]:
    return list(iter_stl(folder))


def with_reasons(hit: dict, weights: dict[str, float], n_models: int) -> dict:
    hit.update(name=Path(hit["id"]).name,
               reasons=explain(hit["per_descriptor"], weights, n_models, hit["exact_match"]))
    return hit


# ── BACKGROUND JOBS ───────────────────────────────────────────────────────────
def run_batch(db: dict, level: str, bid: str, items: list[dict], top_k: int) -> None:
    """Extract all queries in parallel (one index load), then rank and explain each."""
    out_file = BATCH_DIR / bid / "results.json"
    end = {"state": "error", "message": "Batch failed"}
    try:
        batch = json.loads(out_file.read_text(encoding="utf-8"))
        cfg = db_cfg(db, level)
        state, comp, store = load_state(cfg)
        w = dict(zip(state.names, state.weights))
        jobs = [{"path": it["file"], "names": list(state.names), "i": it["i"]} for it in items]
        set_job(total=len(jobs))
        t0 = time.perf_counter()
        for n, (job, res) in enumerate(_run_jobs(jobs, cfg, resolve_device(cfg.device)), start=1):
            row = batch["rows"][job["i"]]
            if res["file_error"] or res["err"]:
                row.update(status="failed", error=res["file_error"] or "; ".join(f"{k}: {v}" for k, v in res["err"].items()))
            else:
                r = rank_vectors({k: v for k, (v, _) in res["ok"].items()}, Path(job["path"]), cfg,
                                 state, comp, store, top_k, extract_ms=sum(ms for _, ms in res["ok"].values()))
                row.update(status="success", error=None,
                           hits=[with_reasons(asdict(h), w, len(state.ids)) for h in r.hits])
            save_json(out_file, batch)              # rows appear in the UI as they finish
            set_job(done=n)
            if CANCEL.is_set():
                break
        batch.update(finished=time.time(), seconds=time.perf_counter() - t0)
        save_json(out_file, batch)
        ok = sum(r["status"] == "success" for r in batch["rows"])
        end = {"state": "idle", "message": f"Batch {'stopped' if CANCEL.is_set() else 'finished'}: "
                                           f"{ok} of {len(batch['rows'])} searched"}
    except Exception as e:                       # every finished row is on disk already
        logger.exception("batch failed")
        end["message"] = f"Batch failed: {e}"
    finally:
        finish_job(**end)


def run_build(db: dict, level: str, rebuild: bool) -> None:
    """
    Fast first, so the library can be searched early; then the chosen level; then the
    levels between, whose vectors are cached by then (each level holds the ones below).

    build() prunes the measurements of every file it does not find, and saves a file it
    cannot open as failed. It saves nothing before progress(0, n) and nothing of a part
    before the progress call that follows it, so raising there keeps the cache as it was.
    """
    folder, probe = Path(db["path"]), None
    end = {"state": "error", "message": "Build failed"}

    def look() -> None:
        """Raise unless the folder still holds an STL. One known file is asked for, to stay cheap."""
        nonlocal probe
        if probe is None or not probe.is_file():
            probe = next(iter_stl(folder), None)
            if probe is None:
                raise FolderGone(f"folder not found, or no STL files in it: {folder}")

    def measuring(done: int, total: int) -> None:
        progress(done, total)
        look()

    try:
        look()
        forget_read_faults(db)
        # so the UI can say "12 of 89 new, 1234 already done" instead of a bare 89
        set_job(files=len(stl_files(folder)))
        measured = list(dict.fromkeys(("fast", level)))
        between = [lv for lv in list(LEVELS)[:list(LEVELS).index(level)] if lv != "fast"]
        ready, failures, n_new, seconds = [], {}, 0, 0.0
        for lv in measured + between:
            look()
            set_job(**{"pass": lv})
            if lv in measured:
                set_job(done=0, total=0)
            else:
                set_job(message=f"Preparing the {lv.capitalize()} level from cached results...")
            r = build(db_cfg(db, lv), rebuild=rebuild and lv == "fast",
                      progress=measuring if lv in measured else lambda *_: look(), cancel=CANCEL)
            ready.append(lv)
            failures.update(dict.fromkeys(tuple(f) for f in r.failures))
            with LOCK:
                # timeouts are not in the cache's failure list, so folder_report() needs them from here
                late = [f.split("/", 1)[1] for f, why in r.failures if "timeout after" in why]
                files = read_json(DB_CACHE_DIR / db["id"] / folder.name / MANIFEST).get("files", {}) if late else {}
                db.setdefault("timed_out", {})[lv] = {f: files[f]["sha256"] for f in late if f in files}
                if lv in measured:
                    report, n_new, seconds = r, max(n_new, r.n_files_extracted), seconds + r.seconds
                    db.update(last_build=time.time(), n_indexed=r.n_indexed, n_files=r.n_files)
                db.update(failures=[list(f) for f in failures][:50], last_error=None)
                JOB["ready"] = list(ready)
                save_state()
        end = {"state": "idle", "message": f"{level.capitalize()} cache built: {report.n_indexed} of "
                                           f"{report.n_files} models indexed ({n_new} "
                                           f"newly processed, {seconds:.0f} s)"}
    except BuildCancelled as e:
        end = {"state": "idle", "message": f"Stopped. {e}. Build again to continue."}
        if rebuild:
            end["message"] = "Stopped. Only the parts measured since the rebuild began are kept. " \
                             "Build again to continue."
    except Exception as e:                       # surfaced in the UI, not swallowed
        logger.exception("build failed")
        end["message"] = f"Build failed: {e}"
        end["code"] = ("folder_gone" if isinstance(e, FolderGone) or not folder.is_dir() else
                       "disk_full" if disk_full(e) else None)
        # kept on the library: the next waiting build takes over JOB at once
        with LOCK:
            db["last_error"] = {"code": end["code"], "message": end["message"]}
    finally:
        finish_job(**end)


# ── ROUTES: status and databases ──────────────────────────────────────────────
@app.get("/")
def index():
    return redirect("/new/")


@app.get("/new/")
@app.get("/new/<path:name>")
def new_ui(name: str = "index.html"):
    return send_from_directory(REDESIGN_DIR, name)


@app.get("/<path:name>")
def static_file(name: str):
    return send_from_directory(STATIC_DIR, name)


@app.get("/api/info")
def info():
    """Descriptor glossary and level definitions (dims, descriptors) for the UI."""
    c = base_cfg()
    descs = {d.name: d.dim for d in make_descriptors(list(LEVELS["maximum"]), c.descriptor_params)}
    return jsonify(descriptors={n: {"label": INFO[n][0], "meaning": INFO[n][1], "dim": descs[n],
                                    "a": CARDS[n][0], "b": CARDS[n][1], "apart": CARDS[n][2],
                                    "blind": CARDS[n][3], "why": CARDS[n][4],
                                    "levels": [lv for lv in LEVELS if n in descriptors_for(lv)]} for n in descs},
                   levels={lv: {"descriptors": list(descriptors_for(lv)), "ms_per_part": ms_per_part(lv),
                                "hit_rate": HIT_RATE[lv], "dim": sum(descs[n] for n in descriptors_for(lv))} for lv in LEVELS},
                   workers=c.n_workers(), pass_ms=PREPROCESS_MS)


@app.get("/api/status")
def status():
    db = active_db()
    with LOCK:
        job = dict(JOB)
    return jsonify(job=job, active=db and {**db, "levels": built_levels(db)},
                   n_databases=len(STATE["databases"]), tour_done=STATE.get("tour_done", False))


@app.get("/api/theme.js")
def theme_script():
    """The saved theme as a script, so the page can apply it before its first paint."""
    # kept here, not in the browser: the desktop window gets a new port, so an empty localStorage, every launch
    reply = app.response_class(f"window.SAVED_THEME = {json.dumps(STATE.get('theme'))};", mimetype="text/javascript")
    reply.headers["Cache-Control"] = "no-store"
    return reply


@app.post("/api/theme")
def set_theme():
    theme = (request.get_json(silent=True) or {}).get("theme")
    if theme not in ("dark", "paper"):
        return jsonify(error=f"Unknown theme {theme!r}"), 400
    with LOCK:
        STATE["theme"] = theme
        save_state()
    return jsonify(ok=True)


@app.post("/api/tour_done")
def tour_done():
    """Remember that the first-run guide was finished or skipped."""
    with LOCK:
        STATE["tour_done"] = True
        save_state()
    return jsonify(ok=True)


@app.get("/api/databases")
def databases():
    return jsonify(databases=[{**d, "levels": built_levels(d), "exists": Path(d["path"]).is_dir(),
                               "cover": cover(d)} for d in STATE["databases"]],
                   active=STATE["active"], recent=STATE["recent"])


@app.post("/api/databases")
def add_database():
    body = request.get_json(silent=True) or {}
    try:
        folder = requested_folder(body)
        n = len(stl_files(folder))
        if n == 0:                                # counted first: an empty folder is never added
            return jsonify(error=f"No .stl files found in {folder}"), 400
        with LOCK:
            db = register(folder, (body.get("name") or "").strip() or None)
            save_state()
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(db=db, n_stl=n)


@app.post("/api/databases/count")
def count_folder():
    """How many STL files a folder holds, and whether it is a library already. Adds nothing."""
    try:
        folder = requested_folder(request.get_json(silent=True) or {})
    except ValueError as e:
        return jsonify(error=str(e)), 400
    known = db_at(folder)
    return jsonify(path=str(folder), name=folder.name, n_stl=len(stl_files(folder)), known=known and known["id"])


@app.post("/api/pick_folder")
def pick_folder():
    """Native folder dialog of the desktop window; the path can always be typed instead."""
    if WINDOW is None:
        return jsonify(error="Folder dialog unavailable here; type the path instead"), 501
    import webview
    picked = WINDOW.create_file_dialog(webview.FOLDER_DIALOG)
    return jsonify(path=str(Path(picked[0])) if picked else "")


@app.post("/api/databases/<db_id>/build")
def build_database(db_id: str):
    db = find_db(db_id) or abort(404)
    if not Path(db["path"]).is_dir():
        return jsonify(error=f"Folder not found: {db['path']}", code="folder_gone"), 400
    body = request.get_json(silent=True) or {}
    level = body.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        return jsonify(error=f"Unknown level {level!r}"), 400
    rebuild, queued = bool(body.get("rebuild", False)), False
    if body.get("queue"):
        queued = queue_build(db, level, rebuild)
    elif not start_job("build", db, level, run_build, db, level, rebuild):
        return jsonify(error="Another job is running; wait for it or stop it"), 409
    return jsonify(ok=True, queued=queued)


@app.post("/api/databases/<db_id>/check")
def check_database(db_id: str):
    """Does this level's cache exist and cover every STL in the folder?"""
    db = find_db(db_id) or abort(404)
    asked = (request.get_json(silent=True) or {}).get("level")
    level = pick_level(db, asked)
    if not Path(db["path"]).is_dir():
        return jsonify(state="missing", level=level, n_files=0, n_indexed=0, new=0, gone=0, failed=[],
                       message=f"Folder not found: {db['path']}")
    rep = folder_report(db, level)
    out = {"state": "none", "level": level, "n_files": rep["n_files"], "n_indexed": 0, "message": "Not built yet",
           "new": len(rep["new"]), "gone": len(rep["gone"]), "failed": rep["failed"]}
    ready = building(db)
    if ready is not None and level not in ready:      # its index files may be half written
        return jsonify({**out, "message": "Still being built"})
    try:
        n = len(load_state(db_cfg(db, level))[0].ids)
    except FileNotFoundError:
        return jsonify(out)
    except RuntimeError:
        return jsonify({**out, "state": "stale", "message": "Built with older settings: build again"})
    out["n_indexed"] = n
    if rep["new"] or rep["gone"]:
        return jsonify({**out, "state": "outdated",
                        "message": f"Folder changed: {rep['n_files']} files, {n} indexed. Build to update"})
    return jsonify({**out, "state": "ready", "message": f"Ready: {n} models"})


@app.post("/api/databases/<db_id>/relink")
def relink_database(db_id: str):
    """The folder moved: keep the library and its measurements, and refit the indexes on the new paths."""
    db = find_db(db_id) or abort(404)
    body = request.get_json(silent=True) or {}
    try:
        folder = requested_folder(body)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    here = {p.relative_to(folder).as_posix(): file_info(str(p))["size"] for p in stl_files(folder)}
    if not here:
        return jsonify(error=f"No .stl files found in {folder}"), 400
    cache = DB_CACHE_DIR / db_id
    with LOCK:
        if _building(db):
            return jsonify(error="This database is being processed"), 409
        other = db_at(folder)
        if other is not None and other is not db:
            return jsonify(error=f"{folder} is already the library {other['name']}"), 409
        old, new = cache / Path(db["path"]).name, cache / folder.name
        known = read_json(old / MANIFEST).get("files", {})
        found = sum(here.get(rel) == rec["size"] for rel, rec in known.items())
        if 2 * found < len(known) and body.get("confirm") is not True:
            # the build below prunes the measurements of every file it does not find
            return jsonify(error=f"Only {found} of the {len(known)} parts in {db['name']} are in {folder}",
                           code="few_match", found=found, total=len(known)), 409
        try:
            if old.is_dir() and old != new:       # the cache subfolder carries the folder's name
                old.rename(new)
        except OSError as e:
            return jsonify(error=f"The saved measurements could not be moved: {e}"), 409
        db["path"] = str(folder)
        for r in STATE["recent"]:
            if r["id"] == db_id:
                r["path"] = db["path"]
        save_state()
    built = built_levels(db)
    if built:
        queue_build(db, built[-1], False)
    return jsonify(ok=True, db=db)


@app.post("/api/databases/<db_id>/select")
def select_database(db_id: str):
    db = find_db(db_id) or abort(404)
    with LOCK:
        STATE["active"] = db_id
        add_recent(db)
        save_state()
    return jsonify(ok=True, levels=built_levels(db))


@app.delete("/api/databases/<db_id>")
def remove_database(db_id: str):
    """Unregister a database and delete its cache. The STL folder itself is never touched."""
    db = find_db(db_id) or abort(404)
    with LOCK:
        if JOB["state"] == "running" and JOB["db"] == db_id:
            return jsonify(error="This database is being processed"), 409
        STATE["databases"].remove(db)
        QUEUE[:] = [q for q in QUEUE if q["db"] != db_id]
        JOB["queue"] = queued_ids()
        STATE["recent"] = [r for r in STATE["recent"] if r["id"] != db_id]
        if STATE["active"] == db_id:
            STATE["active"] = None
        save_state()
    shutil.rmtree(DB_CACHE_DIR / db_id, ignore_errors=True)
    return jsonify(ok=True)


@app.post("/api/job/cancel")
def cancel_job():
    """
    Stop the running build or batch after the file in progress. Finished work is kept, except
    in a full rebuild: that starts from an empty cache, so only its own work is (JOB["rebuild"]).
    """
    with LOCK:                                    # begin_job() clears CANCEL: a waiting build is not stopped
        if JOB["state"] != "running":
            return jsonify(error="Nothing is running"), 409
        CANCEL.set()
        JOB.update(message="Stopping. Only the parts measured since the rebuild began are kept..."
                   if JOB["rebuild"] else "Stopping after the files in progress...")
    return jsonify(ok=True)


# ── ROUTES: search ────────────────────────────────────────────────────────────
@app.post("/api/search")
def search():
    db = active_db()
    if db is None:
        return jsonify(error="Select a database first", code="no_library"), 409
    if building(db) == []:                        # not one level finished yet
        return jsonify(error="This database is still building", code="building"), 409
    f = request.files.get("file")
    if f is None or not f.filename.lower().endswith(".stl"):
        return jsonify(error="Choose one .stl file", code="not_stl"), 400
    asked = request.form.get("level")
    level = pick_level(db, asked)
    hid = uuid.uuid4().hex[:12]
    QUERY_DIR.mkdir(parents=True, exist_ok=True)
    qpath = QUERY_DIR / f"{hid}.stl"
    t0 = time.perf_counter()
    try:
        f.save(qpath)
        problem = stl_problem(qpath)
        if problem:
            raise DescriptorError(problem)
        res = query(qpath, db_cfg(db, level), int(request.form.get("top_k", 10)))
    except FileNotFoundError:
        qpath.unlink(missing_ok=True)
        return jsonify(error="This database has no cache yet: build it on the Database page", code="not_built"), 409
    except RuntimeError as e:
        qpath.unlink(missing_ok=True)
        return jsonify(error=f"{e}. Build the cache again on the Database page", code="stale"), 409
    except DescriptorError as e:
        qpath.unlink(missing_ok=True)
        return jsonify(error=f"Could not search this file: {e}", code=search_fault(e)), 400
    except Exception as e:
        qpath.unlink(missing_ok=True)
        logger.exception("search failed")
        return jsonify(error="The disk is full. Free some space, then search again." if disk_full(e)
                       else f"Could not search this file: {e}"), 500
    w = weights_for(level)
    n = db["n_indexed"] or len(res.hits)
    out = asdict(res)
    for h in out["hits"]:
        with_reasons(h, w, n).update(file_info(h["path"]), same=h["score"] >= SAME[level])
    out.update(id=hid, query_name=Path(f.filename).name, db={"id": db["id"], "name": db["name"]},
               level=level, asked=asked if asked in LEVELS else level,
               close=bool(out["hits"]) and out["hits"][0]["score"] >= CLOSE[level],
               t=time.time(), stats={"total_ms": (time.perf_counter() - t0) * 1e3,
                                                  "models_compared": n})
    with LOCK:
        HISTORY.insert(0, out)
        for old in HISTORY[MAX_HISTORY:]:
            (QUERY_DIR / f"{old['id']}.stl").unlink(missing_ok=True)
        del HISTORY[MAX_HISTORY:]
        try:
            save_history()
        except OSError:                           # a full disk must not cost a finished search
            logger.exception("search history not saved")
    return jsonify(out)


@app.get("/api/query_stl/<hid>")
def query_stl(hid: str):
    p = QUERY_DIR / f"{clean(hid)}.stl"
    if not p.is_file():
        abort(404)
    return send_file(p, mimetype="model/stl")


@app.get("/api/stl")
def stl():
    """Serve a database STL (must lie in a registered folder); ?download=1 saves it."""
    p = allowed_stl(request.args.get("path", ""))
    return send_file(p, mimetype="model/stl", as_attachment=bool(request.args.get("download")),
                     download_name=p.name)


@app.get("/api/pair")
def pair():
    """One match beside the part searched with: the turn that lines them up, and both parts' sizes."""
    q = QUERY_DIR / f"{clean(request.args.get('qid', ''))}.stl"
    m = allowed_stl(request.args.get("path", ""))
    if not q.is_file():
        abort(404)
    try:
        yours, match = load_mesh(q), load_mesh(m)
    except Exception as e:                       # damaged since the build; trimesh raises many types
        logger.warning("pair: %s", e, exc_info=True)
        return jsonify(error=f"This part could not be read: {e}",
                       code="broken_file" if stl_problem(m) else "no_shape"), 400
    turn, fit = pose.line_up(yours, match)
    aligned = bool(fit <= pose.FIT_LIMIT)         # False for NaN too
    if not aligned:
        turn = np.eye(3)
    sizes = [{k: finite(v) for k, v in pose.measure(*a).items()} for a in ((yours, np.eye(3)), (match, turn))]
    return jsonify(aligned=aligned, fit=finite(fit), turn=turn.tolist(), yours=sizes[0], match=sizes[1],
                   ratio=finite(match.scale / yours.scale))


@app.post("/api/reveal")
def reveal():
    """Show a library's file in Windows Explorer."""
    p = allowed_stl((request.get_json(silent=True) or {}).get("path") or "")
    subprocess.Popen(f'explorer /select,"{p}"')      # quoted by hand: explorer splits a bare path at a comma
    return jsonify(ok=True)


# ── ROUTES: batch ─────────────────────────────────────────────────────────────
@app.post("/api/batch")
def batch():
    db = active_db()
    if db is None:
        return jsonify(error="Select a database first"), 409
    if not built_levels(db):
        return jsonify(error="This database has no cache yet: build it on the Database page"), 409
    files = [f for f in request.files.getlist("files") if f.filename.lower().endswith(".stl")]
    if not files:
        return jsonify(error="No .stl files in the selection"), 400
    level = pick_level(db, request.form.get("level"))
    bid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = BATCH_DIR / bid
    d.mkdir(parents=True)
    rows, items = [], []
    for i, f in enumerate(files):
        dst = d / f"{i:05d}_{clean(Path(f.filename).name)}"
        f.save(dst)
        rows.append({"name": f.filename.replace("\\", "/"), "file": str(dst), "status": "pending",
                     "error": None, "hits": []})
        items.append({"i": i, "file": str(dst)})
    top_k = int(request.form.get("top_k", BATCH_TOP_K))
    save_json(d / "results.json", {"id": bid, "db": {"id": db["id"], "name": db["name"]}, "level": level,
                                   "started": time.time(), "finished": None, "top_k": top_k, "rows": rows})
    if not start_job("batch", db, level, run_batch, db, level, bid, items, top_k):
        shutil.rmtree(d, ignore_errors=True)
        return jsonify(error="Another job is running; wait for it or stop it"), 409
    with LOCK:
        if STATE.get("last_batch") and STATE["last_batch"] != bid:
            shutil.rmtree(BATCH_DIR / clean(STATE["last_batch"]), ignore_errors=True)
        STATE["last_batch"] = bid
        save_state()
    return jsonify(id=bid, n=len(rows))


@app.get("/api/batch/<bid>")
def batch_result(bid: str):
    p = BATCH_DIR / clean(bid) / "results.json"
    if not p.is_file():
        abort(404)
    return jsonify(json.loads(p.read_text(encoding="utf-8")))


@app.get("/api/batch")
def last_batch():
    bid = STATE.get("last_batch")
    return batch_result(bid) if bid and (BATCH_DIR / clean(bid) / "results.json").is_file() else jsonify(None)


@app.post("/api/batch/<bid>/retry")
def batch_retry(bid: str):
    p = BATCH_DIR / clean(bid) / "results.json"
    if not p.is_file():
        abort(404)
    data = json.loads(p.read_text(encoding="utf-8"))
    db = find_db(data["db"]["id"])
    if db is None:
        return jsonify(error="The database of this batch was removed"), 409
    items = [{"i": i, "file": r["file"]} for i, r in enumerate(data["rows"]) if r["status"] != "success"]
    if not items:
        return jsonify(error="Nothing to retry"), 400
    for it in items:
        data["rows"][it["i"]].update(status="pending", error=None)
    save_json(p, data)
    level = pick_level(db, data.get("level"))
    if not start_job("batch", db, level, run_batch, db, level, data["id"], items, data["top_k"]):
        return jsonify(error="Another job is running; wait for it or stop it"), 409
    return jsonify(id=data["id"], n=len(items))


# ── ROUTES: history ───────────────────────────────────────────────────────────
@app.get("/api/history")
def history():
    return jsonify([{"id": h["id"], "t": h["t"], "query_name": h["query_name"], "db": h["db"],
                     "level": h.get("level"), "top": h["hits"][0]["name"] if h["hits"] else None,
                     "score": h["hits"][0]["score"] if h["hits"] else None} for h in HISTORY])


@app.get("/api/history/<hid>")
def history_item(hid: str):
    h = next((h for h in HISTORY if h["id"] == hid), None) or abort(404)
    return jsonify(h)


@app.delete("/api/history/<hid>")
def history_delete(hid: str):
    with LOCK:
        HISTORY[:] = [h for h in HISTORY if h["id"] != hid]
        save_history()
    (QUERY_DIR / f"{clean(hid)}.stl").unlink(missing_ok=True)
    return jsonify(ok=True)


@app.delete("/api/history")
def history_clear():
    with LOCK:
        HISTORY.clear()
        save_history()
    shutil.rmtree(QUERY_DIR, ignore_errors=True)
    return jsonify(ok=True)


# ── ENTRYPOINT ────────────────────────────────────────────────────────────────
def load_app_state() -> None:
    """Read saved databases and history from HOME_DIR."""
    HOME_DIR.mkdir(parents=True, exist_ok=True)
    if STATE_FILE.is_file():
        STATE.update(json.loads(STATE_FILE.read_text(encoding="utf-8")))
    if HISTORY_FILE.is_file():
        HISTORY[:] = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))


def serve(port: int) -> None:
    """Run the server on 127.0.0.1:port (blocking)."""
    load_app_state()
    app.run("127.0.0.1", port, threaded=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 5000)

# ==============================================================================
# END OF FILE: server.py
# ==============================================================================
# SUMMARY:
#   Local Flask API for CADFinder: folder databases, 4-level cache builds with
#   cancel and a queue, single / batch search with per-descriptor reasons, pair
#   comparison, history.
#
# USAGE EXAMPLE:
#   $ python server.py 5000        (dev: open http://127.0.0.1:5000)
#   $ python desktop.py            (the app window)
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Single user, one background job (build or batch) at a time. Builds can
#         wait in line; the line is forgotten when the app closes.
#   - [ ] Batch uploads copy files through the window; for thousands of query
#         parts add them as a database instead.
#
# CHANGELOG:
#   2026-11-27  Initial implementation, from NEW_QCAD/app.py (2026-10-29):
#               levels, cancel, reasons on every hit (batch too), app data in
#               %LOCALAPPDATA%\CADFinder, pywebview folder dialog
#   2026-12-30  Redesign: folder report (new, gone, failed), empty folders refused,
#               Fast built first and searchable while the rest builds, build queue,
#               error codes and close / same / asked on searches, relink, reveal,
#               /api/pair, /new/
#   2026-12-30  Review fixes: a build whose folder is gone before or during it stops without
#               saving (a drive that drops and returns while the folder is being listed can
#               still cost measurements), unreadable files are tried again, relink asks when
#               under half the parts are there, old index versions and old paths are reported,
#               rebuild flag on the job, batches over 1,000 files, file names with a comma in reveal,
#               Light / Dark kept in state.json
#   2026-12-31  1.5.0: / opens the redesigned screens
# ==============================================================================
