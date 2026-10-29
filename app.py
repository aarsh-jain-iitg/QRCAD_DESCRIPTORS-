"""
================================================================================
FILE: app.py
================================================================================
PURPOSE:
    Local QRCAD web app (the CAD retrieval platform shown in the 0703 demo
    video), built on the 15-descriptor pipeline. A "database" is any folder of
    STL files on this computer; each one gets its own descriptor cache and
    index. The app builds / checks / rebuilds those caches in the background
    with progress, searches one STL against the active database (3-D
    comparison + per-descriptor explanation), searches a whole folder at once
    (batch, parallel extraction, CSV / PDF export in the browser) and keeps a
    search history that can be reopened.

INPUTS:
    - src/config.toml (descriptor and index settings, shared by all databases).
    - Database folders chosen by the user (any path; class label = parent folder).
    - Uploaded query STL files (single search and batch).

OUTPUTS:
    - Web UI on http://127.0.0.1:5000 (static/index.html), JSON API under /api.
    - cache/db/<id>/            per-database vectors + fitted index
    - cache/app/state.json      registered databases, active one, recent log
    - cache/app/history.json    past searches (results kept for reopening)
    - cache/app/queries/, cache/app/batch/   uploaded query STLs

DEPENDENCIES:
    stdlib      : dataclasses, functools, hashlib, json, logging, pathlib, re, shutil, sys,
                  threading, time, uuid, webbrowser, tkinter (optional folder dialog)
    third-party : flask
    internal    : src.cache, src.config, src.descriptors, src.orchestrator

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-10-29
================================================================================
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import sys
import threading
import time
import uuid
import webbrowser
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

from src.cache import atomic_write_bytes
from src.config import DEFAULT_CONFIG, load_config
from src.descriptors import make_descriptors
from src.orchestrator import STATE_DIR, _run_jobs, build, load_state, query, rank_vectors, resolve_device

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
STATIC_DIR = ROOT_DIR / "static"
DB_CACHE_DIR = ROOT_DIR / "cache" / "db"
APP_DIR = ROOT_DIR / "cache" / "app"
STATE_FILE = APP_DIR / "state.json"
HISTORY_FILE = APP_DIR / "history.json"
QUERY_DIR = APP_DIR / "queries"
BATCH_DIR = APP_DIR / "batch"

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
HOST, PORT = "127.0.0.1", 5000
MAX_UPLOAD_MB = 4096
MAX_HISTORY = 50
MAX_RECENT = 10
BATCH_TOP_K = 5
SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]")

logger = logging.getLogger("app")
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
LOCK = threading.Lock()
# ponytail: one background job at a time (build or batch); add a queue if several users share the app
JOB: dict = {"state": "idle", "kind": None, "db": None, "done": 0, "total": 0, "message": ""}
STATE: dict = {"databases": [], "active": None, "recent": [], "last_batch": None}
HISTORY: list[dict] = []


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def base_cfg():
    return load_config(DEFAULT_CONFIG, ROOT_DIR)


def db_cfg(db: dict):
    """Pipeline config for one database: its folder is the only dataset, its own cache dir."""
    p = Path(db["path"])
    return replace(base_cfg(), dataset_root=p.parent, datasets=(p.name,), cache_dir=DB_CACHE_DIR / db["id"])


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, json.dumps(obj, indent=1).encode())


def save_state() -> None:
    save_json(STATE_FILE, STATE)


def save_history() -> None:
    save_json(HISTORY_FILE, HISTORY)


def clean(part: str) -> str:
    return SAFE_NAME.sub("_", part).strip(" .") or "_"


def find_db(db_id: str | None) -> dict | None:
    return next((d for d in STATE["databases"] if d["id"] == db_id), None)


def active_db() -> dict | None:
    return find_db(STATE["active"])


def stl_files(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".stl"]


def has_index(db: dict) -> bool:
    return (DB_CACHE_DIR / db["id"] / STATE_DIR / "meta.json").is_file()


@cache
def feature_dim() -> int:
    c = base_cfg()
    return sum(d.dim for d in make_descriptors(list(c.enabled), c.descriptor_params))


def add_recent(db: dict) -> None:
    STATE["recent"] = [{"id": db["id"], "name": db["name"], "path": db["path"], "t": time.time()}] + \
        [r for r in STATE["recent"] if r["id"] != db["id"]][:MAX_RECENT - 1]


def register(path: Path, name: str | None = None) -> dict:
    """Add a folder as a database (same folder -> same id, so its cache is reused)."""
    p = path.expanduser().resolve()
    if not p.is_dir() or not p.name:
        raise ValueError(f"not a folder: {path}")
    db_id = hashlib.sha1(str(p).lower().encode()).hexdigest()[:10]
    db = find_db(db_id)
    if db is None:
        db = {"id": db_id, "name": name or p.name, "path": str(p), "last_build": None,
              "n_indexed": 0, "n_files": 0, "failures": []}
        STATE["databases"].append(db)
    elif name:
        db["name"] = name
    return db


def allowed_stl(path_str: str) -> Path:
    """Resolve a hit / file path and make sure it lies in a registered database folder."""
    p = Path(path_str)
    p = (p if p.is_absolute() else ROOT_DIR / p).resolve()
    roots = [Path(d["path"]) for d in STATE["databases"]] + [DATASET_DIR.resolve()]
    if p.suffix.lower() != ".stl" or not p.is_file() or not any(p.is_relative_to(r) for r in roots):
        abort(404)
    return p


def file_info(path_str: str) -> dict:
    p = Path(path_str)
    p = p if p.is_absolute() else ROOT_DIR / p
    try:
        st = p.stat()
        return {"size": st.st_size, "modified": st.st_mtime}
    except OSError:
        return {"size": None, "modified": None}


def start_job(kind: str, db: dict | None, target, *args) -> bool:
    with LOCK:
        if JOB["state"] == "running":
            return False
        JOB.update(state="running", kind=kind, db=db["id"] if db else None, done=0, total=0, message="")
    threading.Thread(target=target, args=args, daemon=True).start()
    return True


def progress(done: int, total: int) -> None:
    JOB.update(done=done, total=total)


# ── BACKGROUND JOBS ───────────────────────────────────────────────────────────
def run_build(db: dict, rebuild: bool) -> None:
    try:
        report = build(db_cfg(db), rebuild=rebuild, progress=progress)
        with LOCK:
            db.update(last_build=time.time(), n_indexed=report.n_indexed, n_files=report.n_files,
                      failures=[list(f) for f in report.failures[:50]])
            save_state()
        JOB.update(state="idle", message=f"Cache built: {report.n_indexed} of {report.n_files} models indexed "
                                         f"({report.n_files_extracted} new, {report.seconds:.0f} s)")
    except Exception as e:                       # surfaced in the UI, not swallowed
        logger.exception("build failed")
        JOB.update(state="error", message=f"Build failed: {e}")


def run_batch(db: dict, bid: str, items: list[dict], top_k: int) -> None:
    """Extract all queries in parallel (one index load), then rank each."""
    out_file = BATCH_DIR / bid / "results.json"
    batch = json.loads(out_file.read_text(encoding="utf-8"))
    try:
        cfg = db_cfg(db)
        state, comp, store = load_state(cfg)
        jobs = [{"path": it["file"], "names": list(state.names), "i": it["i"]} for it in items]
        JOB.update(total=len(jobs))
        t0 = time.perf_counter()
        for n, (job, res) in enumerate(_run_jobs(jobs, cfg, resolve_device(cfg.device)), start=1):
            row = batch["rows"][job["i"]]
            if res["file_error"] or res["err"]:
                row.update(status="failed", error=res["file_error"] or "; ".join(f"{k}: {v}" for k, v in res["err"].items()))
            else:
                r = rank_vectors({k: v for k, (v, _) in res["ok"].items()}, Path(job["path"]), cfg,
                                 state, comp, store, top_k, extract_ms=sum(ms for _, ms in res["ok"].values()))
                row.update(status="success", error=None, hits=[
                    {"rank": h.rank, "name": Path(h.id).name, "label": h.label, "path": h.path,
                     "score": h.score, "exact_match": h.exact_match} for h in r.hits])
            save_json(out_file, batch)              # rows appear in the UI as they finish
            JOB.update(done=n)
        batch.update(finished=time.time(), seconds=time.perf_counter() - t0)
        save_json(out_file, batch)
        ok = sum(r["status"] == "success" for r in batch["rows"])
        JOB.update(state="idle", message=f"Batch finished: {ok} of {len(batch['rows'])} succeeded")
    except Exception as e:
        logger.exception("batch failed")
        save_json(out_file, batch)
        JOB.update(state="error", message=f"Batch failed: {e}")


# ── ROUTES: status and databases ──────────────────────────────────────────────
@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/api/status")
def status():
    db = active_db()
    c = base_cfg()
    return jsonify(job=JOB, active=db and {**db, "indexed": has_index(db)},
                   n_databases=len(STATE["databases"]),
                   pipeline={"descriptors": len(c.enabled), "feature_dim": feature_dim(),
                             "backend": c.backend, "fusion": c.fusion, "workers": c.n_workers(),
                             "top_k": c.top_k})


@app.get("/api/databases")
def databases():
    return jsonify(databases=[{**d, "indexed": has_index(d), "exists": Path(d["path"]).is_dir()}
                              for d in STATE["databases"]],
                   active=STATE["active"], recent=STATE["recent"])


@app.post("/api/databases")
def add_database():
    body = request.get_json(silent=True) or {}
    path = (body.get("path") or "").strip().strip('"')
    if not path:
        return jsonify(error="enter the folder path of the database"), 400
    try:
        with LOCK:
            db = register(Path(path), (body.get("name") or "").strip() or None)
            save_state()
    except ValueError as e:
        return jsonify(error=str(e)), 400
    n = len(stl_files(Path(db["path"])))
    if n == 0:
        return jsonify(error=f"no .stl files found in {db['path']}", db=db), 400
    return jsonify(db=db, n_stl=n)


@app.post("/api/pick_folder")
def pick_folder():
    """Native folder dialog on this computer (the server is local); falls back to typing a path."""
    try:
        import tkinter
        from tkinter import filedialog
        root = tkinter.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askdirectory(title="Select a folder of STL models")
        root.destroy()
    except Exception as e:                       # no display / no tkinter
        return jsonify(error=f"folder dialog unavailable ({e}); type the path instead"), 501
    return jsonify(path=str(Path(path)) if path else "")


@app.post("/api/databases/<db_id>/build")
def build_database(db_id: str):
    db = find_db(db_id) or abort(404)
    if not Path(db["path"]).is_dir():
        return jsonify(error=f"folder not found: {db['path']}"), 400
    rebuild = bool((request.get_json(silent=True) or {}).get("rebuild", False))
    if not start_job("build", db, run_build, db, rebuild):
        return jsonify(error="another job is running; wait for it to finish"), 409
    return jsonify(ok=True)


@app.post("/api/databases/<db_id>/check")
def check_database(db_id: str):
    """Is the cache present, built with the current config, and covering every STL in the folder?"""
    db = find_db(db_id) or abort(404)
    folder = Path(db["path"])
    if not folder.is_dir():
        return jsonify(state="missing", message=f"Folder not found: {db['path']}")
    n_now = len(stl_files(folder))
    try:
        st, _, _ = load_state(db_cfg(db))
    except FileNotFoundError:
        return jsonify(state="none", n_files=n_now, message="No cache")
    except RuntimeError:
        return jsonify(state="stale", n_files=n_now, message="Cache built with older settings: rebuild needed")
    n_failed = len({f[0] for f in db.get("failures", [])})
    if n_now != len(st.ids) + n_failed:
        return jsonify(state="outdated", n_files=n_now, n_indexed=len(st.ids),
                       message=f"Folder changed: {n_now} STL files, {len(st.ids)} indexed. Build to update")
    return jsonify(state="ready", n_files=n_now, n_indexed=len(st.ids), message=f"Cache Found ({len(st.ids)} models)")


@app.post("/api/databases/<db_id>/select")
def select_database(db_id: str):
    db = find_db(db_id) or abort(404)
    with LOCK:
        STATE["active"] = db_id
        add_recent(db)
        save_state()
    return jsonify(ok=True, indexed=has_index(db))


@app.delete("/api/databases/<db_id>")
def remove_database(db_id: str):
    """Unregister a database and delete its cache. The STL folder itself is never touched."""
    db = find_db(db_id) or abort(404)
    if JOB["state"] == "running" and JOB["db"] == db_id:
        return jsonify(error="this database is being processed"), 409
    with LOCK:
        STATE["databases"].remove(db)
        if STATE["active"] == db_id:
            STATE["active"] = None
        save_state()
    shutil.rmtree(DB_CACHE_DIR / db_id, ignore_errors=True)
    return jsonify(ok=True)


@app.post("/api/clear_cache")
def clear_cache():
    """Delete the descriptor caches of every database (folders untouched)."""
    if JOB["state"] == "running":
        return jsonify(error="a job is running"), 409
    shutil.rmtree(DB_CACHE_DIR, ignore_errors=True)
    with LOCK:
        for d in STATE["databases"]:
            d.update(last_build=None, n_indexed=0, failures=[])
        save_state()
    return jsonify(ok=True)


@app.delete("/api/recent")
def clear_recent():
    with LOCK:
        STATE["recent"] = []
        save_state()
    return jsonify(ok=True)


@app.delete("/api/recent/<db_id>")
def drop_recent(db_id: str):
    with LOCK:
        STATE["recent"] = [r for r in STATE["recent"] if r["id"] != db_id]
        save_state()
    return jsonify(ok=True)


# ── ROUTES: search ────────────────────────────────────────────────────────────
@app.post("/api/search")
def search():
    db = active_db()
    if db is None:
        return jsonify(error="select a database first"), 409
    if JOB["state"] == "running" and JOB["kind"] == "build" and JOB["db"] == db["id"]:
        return jsonify(error="the cache of this database is still building"), 409
    f = request.files.get("file")
    if f is None or not f.filename.lower().endswith(".stl"):
        return jsonify(error="upload one .stl file"), 400
    hid = uuid.uuid4().hex[:12]
    QUERY_DIR.mkdir(parents=True, exist_ok=True)
    qpath = QUERY_DIR / f"{hid}.stl"
    f.save(qpath)
    t0 = time.perf_counter()
    try:
        res = query(qpath, db_cfg(db), int(request.form.get("top_k", 10)))
    except FileNotFoundError:
        qpath.unlink(missing_ok=True)
        return jsonify(error="this database has no cache yet: build it on the Database page"), 409
    except RuntimeError as e:
        qpath.unlink(missing_ok=True)
        return jsonify(error=f"{e}. Rebuild the cache on the Database page"), 409
    except Exception as e:
        qpath.unlink(missing_ok=True)
        logger.exception("search failed")
        return jsonify(error=f"could not search this file: {e}"), 500
    out = asdict(res)
    for h in out["hits"]:
        h.update(name=Path(h["id"]).name, **file_info(h["path"]))
    out.update(id=hid, query_name=Path(f.filename).name, db={"id": db["id"], "name": db["name"]},
               t=time.time(), stats={"total_ms": (time.perf_counter() - t0) * 1e3,
                                     "models_compared": db["n_indexed"], "feature_dim": feature_dim(),
                                     "db_size": db["n_indexed"]})
    with LOCK:
        HISTORY.insert(0, out)
        for old in HISTORY[MAX_HISTORY:]:
            (QUERY_DIR / f"{old['id']}.stl").unlink(missing_ok=True)
        del HISTORY[MAX_HISTORY:]
        save_history()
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


# ── ROUTES: batch ─────────────────────────────────────────────────────────────
@app.post("/api/batch")
def batch():
    db = active_db()
    if db is None:
        return jsonify(error="select a database first"), 409
    if not has_index(db):
        return jsonify(error="this database has no cache yet: build it on the Database page"), 409
    files = [f for f in request.files.getlist("files") if f.filename.lower().endswith(".stl")]
    if not files:
        return jsonify(error="no .stl files in the selection"), 400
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
    save_json(d / "results.json", {"id": bid, "db": {"id": db["id"], "name": db["name"]},
                                   "started": time.time(), "finished": None, "top_k": top_k, "rows": rows})
    if not start_job("batch", db, run_batch, db, bid, items, top_k):
        shutil.rmtree(d, ignore_errors=True)
        return jsonify(error="another job is running; wait for it to finish"), 409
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
        return jsonify(error="the database of this batch was removed"), 409
    items = [{"i": i, "file": r["file"]} for i, r in enumerate(data["rows"]) if r["status"] != "success"]
    if not items:
        return jsonify(error="nothing to retry"), 400
    if JOB["state"] == "running":
        return jsonify(error="another job is running; wait for it to finish"), 409
    for it in items:
        data["rows"][it["i"]].update(status="pending", error=None)
    save_json(p, data)
    if not start_job("batch", db, run_batch, db, data["id"], items, data["top_k"]):
        return jsonify(error="another job is running; wait for it to finish"), 409
    return jsonify(id=data["id"], n=len(items))


# ── ROUTES: history ───────────────────────────────────────────────────────────
@app.get("/api/history")
def history():
    return jsonify([{"id": h["id"], "t": h["t"], "query_name": h["query_name"], "db": h["db"],
                     "top": h["hits"][0]["name"] if h["hits"] else None,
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
    """Read saved state; on first start, offer every folder in dataset/ as a database."""
    if STATE_FILE.is_file():
        STATE.update(json.loads(STATE_FILE.read_text(encoding="utf-8")))
    if HISTORY_FILE.is_file():
        HISTORY[:] = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    if not STATE["databases"] and DATASET_DIR.is_dir():
        for d in sorted(p for p in DATASET_DIR.iterdir() if p.is_dir() and stl_files(p)):
            register(d)
        save_state()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_app_state()
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://{HOST}:{PORT}")).start()
    app.run(HOST, PORT, threaded=True)


if __name__ == "__main__":
    main()

# ==============================================================================
# END OF FILE: app.py
# ==============================================================================
# SUMMARY:
#   Flask server for the QRCAD retrieval platform: folder databases with their
#   own caches (build / check / select / remove, live progress), single search
#   with 3-D comparison and per-descriptor explanation, batch search, history.
#
# USAGE EXAMPLE:
#   $ python app.py            (opens http://127.0.0.1:5000)
#   $ python app.py --no-browser
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Single user, one background job (build or batch) at a time.
#   - [ ] Batch uploads go through the browser; very large folders are better
#         added as a database and searched one part at a time.
#   - [ ] The folder dialog needs tkinter and a desktop session; otherwise
#         the path is typed in.
#
# CHANGELOG:
#   2026-09-30  Initial implementation (dataset upload, build, single search)
#   2026-10-29  Rebuilt as the full retrieval platform of the 0703 demo:
#               folder databases with per-database caches and build progress,
#               cache check, active database, batch search with retry,
#               persistent history, file details and downloads
# ==============================================================================
