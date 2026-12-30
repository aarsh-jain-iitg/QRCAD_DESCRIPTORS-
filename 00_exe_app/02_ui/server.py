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
    - HTTP requests from the UI (static/), bound to 127.0.0.1 only.
    - CADFINDER_HOME environment variable (optional): where caches and state live;
      default %LOCALAPPDATA%\\CADFinder (or ~/.cadfinder).

OUTPUTS:
    - <home>/db/<db_id>/{<folder>/vectors.npz, _index_<level>/...}
    - <home>/app/{state.json, history.json, queries/, batch/}

DEPENDENCIES:
    stdlib      : dataclasses, hashlib, json, logging, os, re, shutil, sys,
                  threading, time, uuid
    third-party : flask
    internal    : src.cache, src.config, src.descriptors, src.levels,
                  src.orchestrator, src.reasons

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-11-27
================================================================================
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
UI_DIR = Path(__file__).resolve().parent
CODE_DIR = UI_DIR.parent / "01_code"                     # dev layout; in the exe src/ is compiled in
if CODE_DIR.is_dir() and str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
STATIC_DIR = UI_DIR / "static"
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

from src.cache import atomic_write_bytes  # noqa: E402
from src.config import DEFAULT_CONFIG, load_config  # noqa: E402
from src.descriptors import make_descriptors  # noqa: E402
from src.levels import LEVELS, descriptors_for, ms_per_part, weights_for  # noqa: E402
from src.orchestrator import (BuildCancelled, _run_jobs, build, load_state,  # noqa: E402
                              query, rank_vectors, resolve_device)
from src.reasons import CARDS, INFO, explain  # noqa: E402

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
MAX_UPLOAD_MB = 4096
MAX_HISTORY = 50
MAX_RECENT = 10
BATCH_TOP_K = 5
SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]")
DEFAULT_LEVEL = "balanced"

logger = logging.getLogger("cadfinder")
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0      # UI files always fresh after an update
app.json.sort_keys = False                       # keep level order fast -> maximum
LOCK = threading.Lock()
CANCEL = threading.Event()
# ponytail: one background job at a time (build or batch); add a queue if several users share the app
JOB: dict = {"state": "idle", "kind": None, "db": None, "level": None, "done": 0, "total": 0,
             "files": 0, "message": ""}   # total = files needing work; files = all STLs in the folder
STATE: dict = {"databases": [], "active": None, "recent": [], "last_batch": None, "tour_done": False}
HISTORY: list[dict] = []
WINDOW = None                      # set by desktop.py: the pywebview window (native folder dialog)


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


def built_levels(db: dict) -> list[str]:
    return [lv for lv in LEVELS if (DB_CACHE_DIR / db["id"] / f"_index_{lv}" / "meta.json").is_file()]


def clean(part: str) -> str:
    return SAFE_NAME.sub("_", part).strip(" .") or "_"


def db_cfg(db: dict, level: str):
    """Pipeline config for one database at one level: own folder, own cache, own index."""
    p = Path(db["path"])
    return replace(base_cfg(), dataset_root=p.parent, datasets=(p.name,), cache_dir=DB_CACHE_DIR / db["id"],
                   enabled=descriptors_for(level), weights=weights_for(level), index_dir=f"_index_{level}")


def file_info(path_str: str) -> dict:
    try:
        st = Path(path_str).stat()
        return {"size": st.st_size, "modified": st.st_mtime}
    except OSError:
        return {"size": None, "modified": None}


def find_db(db_id: str | None) -> dict | None:
    return next((d for d in STATE["databases"] if d["id"] == db_id), None)


def pick_level(db: dict, asked: str | None) -> str:
    """Asked level if built, else the highest built level, else DEFAULT_LEVEL."""
    built = built_levels(db)
    if asked in LEVELS and asked in built:
        return asked
    return built[-1] if built else (asked if asked in LEVELS else DEFAULT_LEVEL)


def progress(done: int, total: int) -> None:
    JOB.update(done=done, total=total)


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


def save_history() -> None:
    save_json(HISTORY_FILE, HISTORY)


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, json.dumps(obj, indent=1).encode())


def save_state() -> None:
    save_json(STATE_FILE, STATE)


def start_job(kind: str, db: dict | None, level: str | None, target, *args) -> bool:
    with LOCK:
        if JOB["state"] == "running":
            return False
        CANCEL.clear()
        JOB.update(state="running", kind=kind, db=db["id"] if db else None, level=level,
                   done=0, total=0, message="")
    threading.Thread(target=target, args=args, daemon=True).start()
    return True


def stl_files(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".stl"]


def with_reasons(hit: dict, weights: dict[str, float], n_models: int) -> dict:
    hit.update(name=Path(hit["id"]).name,
               reasons=explain(hit["per_descriptor"], weights, n_models, hit["exact_match"]))
    return hit


# ── BACKGROUND JOBS ───────────────────────────────────────────────────────────
def run_batch(db: dict, level: str, bid: str, items: list[dict], top_k: int) -> None:
    """Extract all queries in parallel (one index load), then rank and explain each."""
    out_file = BATCH_DIR / bid / "results.json"
    batch = json.loads(out_file.read_text(encoding="utf-8"))
    try:
        cfg = db_cfg(db, level)
        state, comp, store = load_state(cfg)
        w = dict(zip(state.names, state.weights))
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
                row.update(status="success", error=None,
                           hits=[with_reasons(asdict(h), w, len(state.ids)) for h in r.hits])
            save_json(out_file, batch)              # rows appear in the UI as they finish
            JOB.update(done=n)
            if CANCEL.is_set():
                break
        batch.update(finished=time.time(), seconds=time.perf_counter() - t0)
        save_json(out_file, batch)
        ok = sum(r["status"] == "success" for r in batch["rows"])
        JOB.update(state="idle", message=f"Batch {'stopped' if CANCEL.is_set() else 'finished'}: "
                                         f"{ok} of {len(batch['rows'])} searched")
    except Exception as e:
        logger.exception("batch failed")
        save_json(out_file, batch)
        JOB.update(state="error", message=f"Batch failed: {e}")


def run_build(db: dict, level: str, rebuild: bool) -> None:
    try:
        # so the UI can say "12 of 89 new, 1234 already done" instead of a bare 89
        JOB["files"] = len(stl_files(Path(db["path"])))
        report = build(db_cfg(db, level), rebuild=rebuild, progress=progress, cancel=CANCEL)
        # every lower level is a subset of this one: its vectors are cached, only its index is fitted
        for lower in list(LEVELS)[:list(LEVELS).index(level)]:
            JOB.update(message=f"Preparing the {lower.capitalize()} level from cached results...")
            build(db_cfg(db, lower))
        with LOCK:
            db.update(last_build=time.time(), n_indexed=report.n_indexed, n_files=report.n_files,
                      failures=[list(f) for f in report.failures[:50]])
            save_state()
        JOB.update(state="idle", message=f"{level.capitalize()} cache built: {report.n_indexed} of "
                                         f"{report.n_files} models indexed ({report.n_files_extracted} "
                                         f"newly processed, {report.seconds:.0f} s)")
    except BuildCancelled as e:
        JOB.update(state="idle", message=f"Stopped. {e}. Build again to continue.")
    except Exception as e:                       # surfaced in the UI, not swallowed
        logger.exception("build failed")
        JOB.update(state="error", message=f"Build failed: {e}")


# ── ROUTES: status and databases ──────────────────────────────────────────────
@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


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
                                "dim": sum(descs[n] for n in descriptors_for(lv))} for lv in LEVELS},
                   workers=c.n_workers())


@app.get("/api/status")
def status():
    db = active_db()
    return jsonify(job=JOB, active=db and {**db, "levels": built_levels(db)},
                   n_databases=len(STATE["databases"]), tour_done=STATE.get("tour_done", False))


@app.post("/api/tour_done")
def tour_done():
    """Remember that the first-run guide was finished or skipped."""
    with LOCK:
        STATE["tour_done"] = True
        save_state()
    return jsonify(ok=True)


@app.get("/api/databases")
def databases():
    return jsonify(databases=[{**d, "levels": built_levels(d), "exists": Path(d["path"]).is_dir()}
                              for d in STATE["databases"]],
                   active=STATE["active"], recent=STATE["recent"])


@app.post("/api/databases")
def add_database():
    body = request.get_json(silent=True) or {}
    path = (body.get("path") or "").strip().strip('"')
    if not path:
        return jsonify(error="Enter the folder that holds your STL files"), 400
    try:
        with LOCK:
            db = register(Path(path), (body.get("name") or "").strip() or None)
            save_state()
    except ValueError as e:
        return jsonify(error=str(e)), 400
    n = len(stl_files(Path(db["path"])))
    if n == 0:
        return jsonify(error=f"No .stl files found in {db['path']}", db=db), 400
    return jsonify(db=db, n_stl=n)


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
        return jsonify(error=f"Folder not found: {db['path']}"), 400
    body = request.get_json(silent=True) or {}
    level = body.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        return jsonify(error=f"Unknown level {level!r}"), 400
    if not start_job("build", db, level, run_build, db, level, bool(body.get("rebuild", False))):
        return jsonify(error="Another job is running; wait for it or stop it"), 409
    return jsonify(ok=True)


@app.post("/api/databases/<db_id>/check")
def check_database(db_id: str):
    """Does this level's cache exist and cover every STL in the folder?"""
    db = find_db(db_id) or abort(404)
    folder = Path(db["path"])
    if not folder.is_dir():
        return jsonify(state="missing", message=f"Folder not found: {db['path']}")
    level = pick_level(db, (request.get_json(silent=True) or {}).get("level"))
    n_now = len(stl_files(folder))
    try:
        st, _, _ = load_state(db_cfg(db, level))
    except FileNotFoundError:
        return jsonify(state="none", level=level, n_files=n_now, message="Not built yet")
    except RuntimeError:
        return jsonify(state="stale", level=level, n_files=n_now, message="Built with older settings: build again")
    n_failed = len({f[0] for f in db.get("failures", [])})
    if n_now != len(st.ids) + n_failed:
        return jsonify(state="outdated", level=level, n_files=n_now, n_indexed=len(st.ids),
                       message=f"Folder changed: {n_now} files, {len(st.ids)} indexed. Build to update")
    return jsonify(state="ready", level=level, n_files=n_now, n_indexed=len(st.ids),
                   message=f"Ready: {len(st.ids)} models")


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
    if JOB["state"] == "running" and JOB["db"] == db_id:
        return jsonify(error="This database is being processed"), 409
    with LOCK:
        STATE["databases"].remove(db)
        STATE["recent"] = [r for r in STATE["recent"] if r["id"] != db_id]
        if STATE["active"] == db_id:
            STATE["active"] = None
        save_state()
    shutil.rmtree(DB_CACHE_DIR / db_id, ignore_errors=True)
    return jsonify(ok=True)


@app.post("/api/job/cancel")
def cancel_job():
    """Stop the running build or batch after the file in progress; finished work is kept."""
    if JOB["state"] != "running":
        return jsonify(error="Nothing is running"), 409
    CANCEL.set()
    JOB.update(message="Stopping after the files in progress...")
    return jsonify(ok=True)


# ── ROUTES: search ────────────────────────────────────────────────────────────
@app.post("/api/search")
def search():
    db = active_db()
    if db is None:
        return jsonify(error="Select a database first"), 409
    if JOB["state"] == "running" and JOB["kind"] == "build" and JOB["db"] == db["id"]:
        return jsonify(error="This database is still building"), 409
    f = request.files.get("file")
    if f is None or not f.filename.lower().endswith(".stl"):
        return jsonify(error="Choose one .stl file"), 400
    level = pick_level(db, request.form.get("level"))
    hid = uuid.uuid4().hex[:12]
    QUERY_DIR.mkdir(parents=True, exist_ok=True)
    qpath = QUERY_DIR / f"{hid}.stl"
    f.save(qpath)
    t0 = time.perf_counter()
    try:
        res = query(qpath, db_cfg(db, level), int(request.form.get("top_k", 10)))
    except FileNotFoundError:
        qpath.unlink(missing_ok=True)
        return jsonify(error="This database has no cache yet: build it on the Database page"), 409
    except RuntimeError as e:
        qpath.unlink(missing_ok=True)
        return jsonify(error=f"{e}. Build the cache again on the Database page"), 409
    except Exception as e:
        qpath.unlink(missing_ok=True)
        logger.exception("search failed")
        return jsonify(error=f"Could not search this file: {e}"), 500
    w = weights_for(level)
    n = db["n_indexed"] or len(res.hits)
    out = asdict(res)
    for h in out["hits"]:
        with_reasons(h, w, n).update(file_info(h["path"]))
    out.update(id=hid, query_name=Path(f.filename).name, db={"id": db["id"], "name": db["name"]},
               level=level, t=time.time(), stats={"total_ms": (time.perf_counter() - t0) * 1e3,
                                                  "models_compared": n})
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
#   cancel, single / batch search with per-descriptor reasons, history.
#
# USAGE EXAMPLE:
#   $ python server.py 5000        (dev: open http://127.0.0.1:5000)
#   $ python desktop.py            (the app window)
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Single user, one background job (build or batch) at a time.
#   - [ ] Batch uploads copy files through the window; for thousands of query
#         parts add them as a database instead.
#
# CHANGELOG:
#   2026-11-27  Initial implementation, from NEW_QCAD/app.py (2026-10-29):
#               levels, cancel, reasons on every hit (batch too), app data in
#               %LOCALAPPDATA%\CADFinder, pywebview folder dialog
# ==============================================================================
