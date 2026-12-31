"""
================================================================================
FILE: test_server.py
================================================================================
PURPOSE:
    Tests of what the redesigned screens need from server.py: honest folder
    checks, Fast-first builds with a queue, search replies the screens can act
    on, and the pair comparison.

INPUTS:
    - Fixtures srv and lib (conftest.py); a few real parts of dataset/small_set
      when that folder is present.

OUTPUTS:
    - pytest results.

DEPENDENCIES:
    stdlib      : io, json, pathlib, shutil, struct, threading, time
    third-party : pytest
    internal    : server (through the srv fixture)

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-30
================================================================================
"""

from __future__ import annotations

import io
import json
import shutil
import struct
import threading
import time
from pathlib import Path

import pytest

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
PARTS_DIR = Path(__file__).resolve().parents[4] / "dataset" / "small_set" / "unlabeled"

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
WAIT_S = 20.0                      # [s] longest wait for background jobs


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def check(srv, db: dict, level: str) -> dict:
    return srv.app.test_client().post(f"/api/databases/{db['id']}/check", json={"level": level}).json


def keep_two(lib: Path) -> None:
    """High and Maximum are slow to measure: two parts show the same thing as four."""
    for name in ("ring", "rod"):
        (lib / f"{name}.stl").unlink()


def n_vectors(srv, db: dict) -> int:
    from src.cache import DatasetCache
    return len(DatasetCache.load(srv.DB_CACHE_DIR / db["id"] / Path(db["path"]).name).vectors)


def raise_(exc: Exception):
    def f(*a, **k):
        raise exc
    return f


def search(srv, lib: Path, level: str, name: str | None = None):
    f = lib / name if name else sorted(lib.glob("*.stl"))[0]
    return srv.app.test_client().post("/api/search", data={"file": (io.BytesIO(f.read_bytes()), f.name),
                                                           "level": level})


def second_lib(lib: Path, name: str) -> Path:
    return Path(shutil.copytree(lib, lib.parent / name))


def wait_idle(srv) -> dict:
    """Poll the status route, like the screens do, until nothing is running."""
    c, end = srv.app.test_client(), time.monotonic() + WAIT_S
    while time.monotonic() < end:
        job = c.get("/api/status").json["job"]
        if job["state"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError("still running")


def write_flat_stl(path: Path) -> None:
    """A sound binary STL whose two triangles have no area."""
    tri = struct.pack("<12fH", *[0.0] * 12, 0)
    path.write_bytes(b"\0" * 80 + struct.pack("<I", 2) + tri * 2)


# ── TESTS: folder checks ──────────────────────────────────────────────────────
def test_empty_folder_is_not_added(srv, tmp_path):
    (tmp_path / "empty").mkdir()
    r = srv.app.test_client().post("/api/databases", json={"path": str(tmp_path / "empty")})
    assert r.status_code == 400 and r.json["error"] and srv.STATE["databases"] == []


def test_count_registers_nothing_and_knows_existing(srv, lib):
    c = srv.app.test_client()
    r = c.post("/api/databases/count", json={"path": f'"{lib}"'}).json      # pasted with quotes
    assert r["n_stl"] == 4 and r["known"] is None and srv.STATE["databases"] == []
    db = c.post("/api/databases", json={"path": str(lib)}).json["db"]
    assert c.post("/api/databases/count", json={"path": str(lib)}).json["known"] == db["id"]
    c.post("/api/databases", json={"path": str(lib)})
    assert len(srv.STATE["databases"]) == 1


def test_failed_part_does_not_look_like_a_changed_folder(srv, lib):
    write_flat_stl(lib / "flat.stl")        # zero-area triangles: fails at every level
    db = srv.register(lib)
    srv.run_build(db, "fast", False)
    srv.run_build(db, "fast", False)
    r = check(srv, db, "fast")
    assert r["state"] == "ready" and r["failed"] == [["flat.stl", "There is no shape in this file."]]


def test_new_and_gone_files_are_counted(srv, lib):
    db = srv.register(lib)
    srv.run_build(db, "fast", False)
    first = sorted(lib.glob("*.stl"))[0]
    shutil.copy2(first, lib / "added.stl")
    first.unlink()
    r = check(srv, db, "fast")
    assert (r["state"], r["new"], r["gone"]) == ("outdated", 1, 1)


def test_stopped_update_is_not_called_ready(srv, lib):
    """A stopped build has already listed the new files in the manifest, but no index holds them."""
    db = srv.register(lib)
    srv.run_build(db, "fast", False)
    for i, f in enumerate(sorted(lib.glob("*.stl"))[:3]):
        (lib / f"new{i}.stl").write_bytes(b"x" + f.read_bytes()[1:])        # new content: header byte
    srv.CANCEL.set()
    srv.run_build(db, "fast", False)
    assert "Stopped" in srv.JOB["message"]
    r = check(srv, db, "fast")
    assert (r["state"], r["new"], r["gone"]) == ("outdated", 3, 0)


def test_part_that_takes_too_long_is_listed_not_new(srv, lib, monkeypatch):
    real = srv.build
    db = srv.register(lib)

    def slow(cfg, **k):
        rep = real(cfg, **k)
        rep.failures.append(("lib/box.stl", "timeout after 60 s"))
        path = cfg.cache_dir / cfg.index_dir / "meta.json"
        meta = json.loads(path.read_text())
        i = meta["ids"].index("lib/box.stl")
        for k in ("ids", "shas", "paths", "labels"):
            del meta[k][i]                                           # box never got in
        path.write_text(json.dumps(meta))
        return rep
    monkeypatch.setattr(srv, "build", slow)
    srv.run_build(db, "fast", False)
    r = check(srv, db, "fast")
    assert (r["state"], r["new"], [f for f, _ in r["failed"]]) == ("ready", 0, ["box.stl"])
    shutil.copy2(lib / "rod.stl", lib / "box.stl")                   # a new version has not been tried yet
    monkeypatch.setattr(srv, "build", raise_(RuntimeError("not reached")))
    r = check(srv, db, "fast")
    assert (r["state"], r["new"], r["failed"]) == ("outdated", 1, [])


@pytest.mark.skipif(not PARTS_DIR.is_dir(), reason="dataset/small_set not present")
def test_real_part_fails_only_where_its_measure_is_used(srv, tmp_path):
    d = tmp_path / "real"
    d.mkdir()
    for n in ("5758968_7_1_void.stl", "5758968_1_2_void.stl"):
        shutil.copy2(PARTS_DIR / n, d / n)
    db = srv.register(d)
    srv.run_build(db, "maximum", False)
    failed = {lv: [f for f, _ in check(srv, db, lv)["failed"]] for lv in srv.LEVELS}
    bad = ["5758968_7_1_void.stl"]                                  # its vibration measure fails
    assert failed == {"fast": [], "balanced": [], "high": bad, "maximum": bad}
    assert all(check(srv, db, lv)["state"] == "ready" for lv in srv.LEVELS)


# ── TESTS: builds and the queue ───────────────────────────────────────────────
@pytest.fixture
def gate(srv, monkeypatch) -> threading.Event:
    """Holds the first build() call until set, so a test can act while a job runs."""
    ev, real, first = threading.Event(), srv.build, []

    def held(cfg, **k):
        if not first:
            first.append(1)
            assert ev.wait(WAIT_S)
        return real(cfg, **k)
    monkeypatch.setattr(srv, "build", held)
    return ev


def post_build(srv, db: dict, **body):
    return srv.app.test_client().post(f"/api/databases/{db['id']}/build", json={"level": "fast", **body})


def test_fast_is_built_first(srv, lib, monkeypatch):
    keep_two(lib)
    seen, real = [], srv.build
    monkeypatch.setattr(srv, "build", lambda cfg, **k: (seen.append((cfg.index_dir, k["rebuild"])),
                                                        real(cfg, **k))[1])
    srv.run_build(srv.register(lib), "high", True)
    # a rebuild throws the saved measurements away once, not once per level
    assert seen == [("_index_fast", True), ("_index_high", False), ("_index_balanced", False)]
    assert set(srv.JOB["ready"]) == {"fast", "balanced", "high"} and srv.JOB["state"] == "idle"
    assert "2 newly processed" in srv.JOB["message"]


def test_search_allowed_on_a_ready_level_only(srv, lib):
    db = srv.register(lib)
    srv.run_build(db, "fast", False)
    srv.STATE["active"] = db["id"]
    srv.JOB.update(state="running", kind="build", db=db["id"], ready=[])
    assert search(srv, lib, "fast").status_code == 409
    assert check(srv, db, "fast")["state"] == "none"
    srv.JOB["ready"] = ["fast"]
    assert search(srv, lib, "high").json["level"] == "fast"


def test_full_disk_does_not_cost_a_finished_search(srv, lib, monkeypatch):
    db = srv.register(lib)
    srv.run_build(db, "fast", False)
    srv.STATE["active"] = db["id"]

    def full(*_):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(srv, "save_history", full)
    assert search(srv, lib, "fast").json["hits"]
    monkeypatch.setattr("werkzeug.datastructures.FileStorage.save", full)
    r = search(srv, lib, "fast")
    assert r.status_code == 500 and r.json["error"].startswith("The disk is full")


def test_second_build_waits_then_runs(srv, lib, gate):
    a, b = srv.register(lib), srv.register(second_lib(lib, "lib2"))
    assert post_build(srv, a).json == {"ok": True, "queued": False}
    assert post_build(srv, b).status_code == 409                      # as the current page expects
    assert post_build(srv, b, queue=True).json == {"ok": True, "queued": True}
    post_build(srv, b, queue=True)                                    # asked twice: still one place in line
    assert srv.app.test_client().get("/api/status").json["job"]["queue"] == [b["id"]]
    gate.set()
    job = wait_idle(srv)
    assert (job["db"], job["queue"], job["state"]) == (b["id"], [], "idle")
    assert srv.built_levels(a) == srv.built_levels(b) == ["fast"]


def test_waiting_build_keeps_the_higher_level(srv, lib, gate):
    a, b = srv.register(lib), srv.register(second_lib(lib, "lib2"))
    post_build(srv, a)
    post_build(srv, b, queue=True, level="balanced")
    post_build(srv, b, queue=True, level="fast")
    gate.set()
    wait_idle(srv)
    assert srv.built_levels(b) == ["fast", "balanced"]


def test_failed_build_starts_the_next_and_is_remembered(srv, lib, monkeypatch):
    a, b = srv.register(lib), srv.register(second_lib(lib, "lib2"))
    ev, real = threading.Event(), srv.build

    def fail_a(cfg, **k):
        if cfg.datasets == ("lib",):
            ev.wait(WAIT_S)
            raise RuntimeError("boom")
        return real(cfg, **k)
    monkeypatch.setattr(srv, "build", fail_a)
    post_build(srv, a)
    post_build(srv, b, queue=True)
    ev.set()
    job = wait_idle(srv)
    assert (job["db"], job["state"], srv.built_levels(b)) == (b["id"], "idle", ["fast"])
    entry = srv.app.test_client().get("/api/databases").json["databases"][0]
    assert entry["last_error"] == {"code": None, "message": "Build failed: boom"}


def test_cancel_stops_only_the_running_job(srv, lib, gate):
    a, b = srv.register(lib), srv.register(second_lib(lib, "lib2"))
    post_build(srv, a)
    post_build(srv, b, queue=True)
    assert srv.app.test_client().post("/api/job/cancel", json={}).status_code == 200
    gate.set()
    wait_idle(srv)
    assert (srv.built_levels(a), srv.built_levels(b)) == ([], ["fast"])


def test_library_removed_while_waiting_is_skipped(srv, lib, gate):
    a, b, c = srv.register(lib), srv.register(second_lib(lib, "lib2")), srv.register(second_lib(lib, "lib3"))
    post_build(srv, a)
    post_build(srv, b, queue=True)
    post_build(srv, c, queue=True)
    api = srv.app.test_client()
    assert api.delete(f"/api/databases/{a['id']}").status_code == 409  # it is being built
    assert api.delete(f"/api/databases/{b['id']}").status_code == 200
    assert api.get("/api/status").json["job"]["queue"] == [c["id"]]
    gate.set()
    wait_idle(srv)
    assert srv.built_levels(c) == ["fast"] and not (srv.DB_CACHE_DIR / b["id"]).exists()


def test_vanished_folder_keeps_its_measurements(srv, lib):
    """build() on a missing folder would prune every saved vector."""
    db = srv.register(lib)
    srv.run_build(db, "fast", False)
    lib.rename(lib.parent / "elsewhere")
    srv.run_build(db, "fast", False)
    assert srv.JOB["state"] == "error"
    (lib.parent / "elsewhere").rename(lib)
    srv.run_build(db, "fast", False)
    assert "0 newly processed" in srv.JOB["message"]


@pytest.mark.parametrize("level, passes", [("balanced", 1), ("high", 2)])   # before a measured, an in-between pass
def test_folder_lost_between_passes_keeps_measurements(srv, lib, monkeypatch, level, passes):
    keep_two(lib)
    db = srv.register(lib)
    srv.run_build(db, level, False)
    before, real, seen = n_vectors(srv, db), srv.build, []

    def build(cfg, **k):
        r = real(cfg, **k)
        seen.append(cfg.index_dir)
        if len(seen) == passes:
            lib.rename(lib.parent / "gone")
        return r
    monkeypatch.setattr(srv, "build", build)
    srv.run_build(db, level, False)
    assert (srv.JOB["state"], srv.JOB["code"], db["last_error"]["code"]) == ("error", "folder_gone", "folder_gone")
    assert n_vectors(srv, db) == before > 0


def test_folder_lost_while_it_is_being_listed(srv, lib, monkeypatch):
    """The check before the pass saw the folder; build() then finds nothing and must not save that."""
    db = srv.register(lib)
    srv.run_build(db, "fast", False)
    before, real = n_vectors(srv, db), srv.build
    monkeypatch.setattr(srv, "build", lambda cfg, **k: (lib.rename(lib.parent / "gone"), real(cfg, **k))[1])
    srv.run_build(db, "fast", False)
    assert srv.JOB["code"] == "folder_gone" and n_vectors(srv, db) == before > 0


def test_parts_behind_a_lost_drive_are_measured_later(srv, lib, monkeypatch):
    db, real = srv.register(lib), srv.progress

    def progress(done, total):
        real(done, total)
        if done == 1 and lib.exists():
            lib.rename(lib.parent / "gone")
    monkeypatch.setattr(srv, "progress", progress)
    srv.run_build(db, "fast", False)
    assert srv.JOB["code"] == "folder_gone"
    monkeypatch.setattr(srv, "progress", real)
    (lib.parent / "gone").rename(lib)
    srv.run_build(db, "fast", False)
    r = check(srv, db, "fast")
    assert (r["state"], r["n_indexed"], r["failed"]) == ("ready", 4, [])


def test_file_that_could_not_be_read_for_a_moment_is_measured_later(srv, lib, monkeypatch):
    """The drive is back before the folder is looked at again: the engine saves the read error."""
    import src.orchestrator as engine
    db, real = srv.register(lib), engine.extract_file

    def extract(path, *a):
        return real(path + (".away" if path.endswith("cone.stl") else ""), *a)
    monkeypatch.setattr(engine, "extract_file", extract)
    srv.run_build(db, "fast", False)
    r = check(srv, db, "fast")
    assert (r["state"], r["new"], r["failed"]) == ("outdated", 1, [])
    monkeypatch.setattr(engine, "extract_file", real)
    srv.run_build(db, "fast", False)
    r = check(srv, db, "fast")
    assert (r["state"], r["n_indexed"], r["failed"]) == ("ready", 4, [])


@pytest.mark.parametrize("how", ["lower level built", "stopped"])
def test_index_with_an_old_version_of_a_part_is_not_ready(srv, lib, how):
    db = srv.register(lib)
    srv.run_build(db, "balanced", False)
    shutil.copy2(lib / "rod.stl", lib / "box.stl")                   # box.stl is another part now
    with (lib / "box.stl").open("r+b") as f:
        f.write(b"changed")                                          # and no copy of rod.stl
    if how == "stopped":
        srv.CANCEL.set()
        srv.run_build(db, "balanced", False)
        srv.CANCEL.clear()
    else:
        srv.run_build(db, "fast", False)
        assert check(srv, db, "fast")["state"] == "ready"
    r = check(srv, db, "balanced")
    assert (r["state"], r["new"], r["gone"]) == ("outdated", 1, 0)
    srv.run_build(db, "balanced", False)
    assert check(srv, db, "balanced")["state"] == "ready"


def test_stopping_a_rebuild_says_what_is_kept(srv, lib, monkeypatch):
    db, c, real = srv.register(lib), srv.app.test_client(), srv.progress
    srv.run_build(db, "balanced", False)
    before, seen = n_vectors(srv, db), []

    def progress(done, total):
        real(done, total)
        if done == 1 and not seen:
            seen.append(c.get("/api/status").json["job"]["rebuild"])
            c.post("/api/job/cancel", json={})
            seen.append(srv.JOB["message"])
    monkeypatch.setattr(srv, "progress", progress)
    assert post_build(srv, db, level="balanced", rebuild=True).status_code == 200
    job = wait_idle(srv)
    assert seen[0] is True and "since the rebuild began" in seen[1]
    assert job["message"].startswith("Stopped") and "since the rebuild began" in job["message"]
    assert "progress saved" not in job["message"] and n_vectors(srv, db) < before
    post_build(srv, db, level="balanced")
    job = wait_idle(srv)
    assert job["rebuild"] is False and n_vectors(srv, db) == before


def test_batch_takes_more_than_a_thousand_files(srv, lib, built, monkeypatch):
    monkeypatch.setattr(srv, "start_job", lambda *a: True)
    files = [(io.BytesIO(b"x"), f"p{i}.stl") for i in range(1100)]
    r = srv.app.test_client().post("/api/batch", data={"files": files})
    assert r.status_code == 200 and r.json["n"] == 1100


def test_full_disk_is_named_and_old_index_survives(srv, lib, monkeypatch):
    db = srv.register(lib)
    srv.run_build(db, "fast", False)
    shutil.copy2(sorted(lib.glob("*.stl"))[0], lib / "late.stl")
    monkeypatch.setattr(srv, "build", raise_(OSError(28, "No space left on device")))
    srv.run_build(db, "fast", False)
    assert srv.JOB["code"] == "disk_full" and srv.JOB["state"] == "error"
    assert len(srv.load_state(srv.db_cfg(db, "fast"))[0].ids) == 4


def test_batch_that_cannot_save_still_ends(srv, lib, monkeypatch):
    db = srv.register(lib)
    srv.run_build(db, "fast", False)
    srv.STATE["active"] = db["id"]
    monkeypatch.setattr(srv, "load_state", raise_(RuntimeError("boom")))
    real = srv.save_json
    monkeypatch.setattr(srv, "save_json", lambda p, o: real(p, o) if threading.current_thread() is
                        threading.main_thread() else raise_(OSError(28, "No space left on device"))())
    f = lib / "box.stl"
    r = srv.app.test_client().post("/api/batch", data={"files": [(io.BytesIO(f.read_bytes()), "box.stl")]})
    assert r.status_code == 200 and wait_idle(srv)["state"] == "error"


# ── TESTS: search replies, relink, reveal, new screens ────────────────────────
@pytest.fixture
def built(srv, lib) -> dict:
    """The library, active and built at Fast."""
    db = srv.register(lib)
    srv.run_build(db, "fast", False)
    srv.STATE["active"] = db["id"]
    return db


def test_level_swap_is_named(srv, lib, built):
    r = search(srv, lib, "maximum").json
    assert (r["asked"], r["level"]) == ("maximum", "fast")
    assert srv.HISTORY[0]["asked"] == "maximum"


def test_same_and_close(srv, lib, built, monkeypatch):
    r = search(srv, lib, "fast").json
    assert r["close"] is True and r["hits"][0]["same"] is True and r["hits"][-1]["same"] is False
    monkeypatch.setitem(srv.CLOSE, "fast", 1.01)
    r = search(srv, lib, "fast").json
    assert r["close"] is False and len(r["hits"]) == 4


def test_error_codes(srv, lib, built, tmp_path):
    (tmp_path / "part.step").write_text("ISO-10303-21;")
    (tmp_path / "empty.stl").write_bytes(b"")
    write_flat_stl(tmp_path / "flat.stl")
    for name, code in {"part.step": "not_stl", "empty.stl": "broken_file", "flat.stl": "no_shape"}.items():
        r = search(srv, tmp_path, "fast", name)
        assert (r.status_code, r.json["code"]) == (400, code) and r.json["error"]
    assert list(srv.QUERY_DIR.glob("*")) == []                       # refused uploads are not kept

    srv.JOB.update(state="running", kind="build", db=built["id"], ready=[])
    assert search(srv, lib, "fast").json["code"] == "building"
    srv.JOB.update(state="idle")
    meta = srv.DB_CACHE_DIR / built["id"] / "_index_fast" / "meta.json"
    meta.write_text(meta.read_text().replace('"signature": "', '"signature": "0'))
    r = search(srv, lib, "fast")
    assert (r.status_code, r.json["code"]) == (409, "stale")
    meta.unlink()
    r = search(srv, lib, "fast")
    assert (r.status_code, r.json["code"]) == (409, "not_built")
    srv.STATE["active"] = None
    r = search(srv, lib, "fast")
    assert (r.status_code, r.json["code"]) == (409, "no_library")


def test_part_that_cannot_be_measured_is_named(srv, lib, built, monkeypatch):
    monkeypatch.setattr(srv, "query", raise_(srv.DescriptorError("query q.stl: {'dad': 'singular'}")))
    r = search(srv, lib, "fast")
    assert (r.status_code, r.json["code"]) == (400, "not_measured")


def test_relink_keeps_measurements(srv, lib, built):
    c = srv.app.test_client()
    moved = lib.rename(lib.parent / "moved")
    assert check(srv, built, "fast")["state"] == "missing"
    r = c.post(f"/api/databases/{built['id']}/relink", json={"path": str(moved)})
    assert r.json["ok"] and r.json["db"]["id"] == built["id"] and r.json["db"]["path"] == str(moved)
    assert "(0 newly processed" in wait_idle(srv)["message"]
    assert check(srv, built, "fast")["state"] == "ready"
    hit = search(srv, moved, "fast").json["hits"][0]
    assert Path(hit["path"]).is_file()
    # a new folder where the library used to be is another library, not this one
    again = srv.register(second_lib(moved, "lib"))
    assert again["id"] != built["id"]
    r = c.post(f"/api/databases/{built['id']}/relink", json={"path": again["path"]})
    assert r.status_code == 409 and built["path"] == str(moved)


def test_relink_asks_before_dropping_most_parts(srv, lib, built, tmp_path):
    """The build that follows a relink prunes every file it does not find."""
    c, url = srv.app.test_client(), f"/api/databases/{built['id']}/relink"
    for name in ("empty", "one", "half"):
        (tmp_path / name).mkdir()
    shutil.copy2(lib / "box.stl", tmp_path / "one")
    shutil.copy2(lib / "ring.stl", tmp_path / "one" / "rod.stl")      # a known name on another part
    shutil.copy2(lib / "box.stl", tmp_path / "half")
    shutil.copy2(lib / "rod.stl", tmp_path / "half")
    before = n_vectors(srv, built)
    assert c.post(url, json={"path": str(tmp_path / "empty")}).status_code == 400
    r = c.post(url, json={"path": str(tmp_path / "one")})
    assert r.status_code == 409 and r.json["error"]
    assert (r.json["code"], r.json["found"], r.json["total"]) == ("few_match", 1, 4)
    assert built["path"] == str(lib) and n_vectors(srv, built) == before and srv.JOB["state"] == "idle"
    assert check(srv, built, "fast")["state"] == "ready"
    assert c.post(url, json={"path": str(tmp_path / "half")}).status_code == 200
    wait_idle(srv)
    (tmp_path / "half" / "rod.stl").rename(tmp_path / "spare.stl")
    (tmp_path / "half" / "box.stl").rename(tmp_path / "half" / "renamed.stl")
    (tmp_path / "half").rename(tmp_path / "moved")
    assert c.post(url, json={"path": str(tmp_path / "moved")}).json["found"] == 0
    assert c.post(url, json={"path": str(tmp_path / "moved"), "confirm": True}).status_code == 200
    wait_idle(srv)
    assert check(srv, built, "fast")["n_indexed"] == 1


def test_results_that_point_to_the_old_folder_are_not_called_ready(srv, lib, built):
    """The refit after a relink can wait in line, and the line is forgotten when the app closes."""
    moved = lib.rename(lib.parent / "moved")
    srv.JOB.update(state="running", kind="batch", db=None)
    r = srv.app.test_client().post(f"/api/databases/{built['id']}/relink", json={"path": str(moved)})
    assert r.status_code == 200 and len(srv.QUEUE) == 1
    srv.QUEUE.clear()
    srv.JOB.update(state="idle", kind=None)
    assert (check(srv, built, "fast")["state"], check(srv, built, "fast")["new"]) == ("outdated", 4)
    srv.run_build(built, "fast", False)
    assert "(0 newly processed" in srv.JOB["message"] and check(srv, built, "fast")["state"] == "ready"


def test_theme_survives_a_restart(srv):
    c = srv.app.test_client()
    assert c.post("/api/theme", json={"theme": "pink"}).status_code == 400
    assert c.post("/api/theme", json={"theme": "dark"}).json == {"ok": True}
    srv.STATE["theme"] = None                    # a new launch starts from the defaults, then reads state.json
    srv.load_app_state()
    assert c.get("/api/theme.js").text == 'window.SAVED_THEME = "dark";'


def test_reveal_only_inside_a_library(srv, lib, built, monkeypatch):
    calls = []
    monkeypatch.setattr(srv.subprocess, "Popen", lambda args, **k: calls.append(args))
    c = srv.app.test_client()
    assert c.post("/api/reveal", json={"path": str(lib / "box.stl")}).json == {"ok": True}
    assert len(calls) == 1 and calls[0] == f'explorer /select,"{lib / "box.stl"}"'      # quoted: a comma in the name is safe
    assert c.post("/api/reveal", json={"path": srv.__file__}).status_code == 404 and len(calls) == 1


def test_new_ui_is_served(srv):
    c = srv.app.test_client()
    assert c.get("/new/DESIGN.md").status_code == 200
    assert c.get("/new/../server.py").status_code == 404
    assert c.get("/new/..%5Cserver.py").status_code == 404
    first = c.get("/", follow_redirects=True)                # what the desktop window opens
    assert first.status_code == 200 and first.request.path == "/new/" and b"/api/theme.js" in first.data
    for shared in ("/vendor/three.module.js", "/logo.png", "/logo_light.png", "/icon.ico"):
        assert c.get(shared).status_code == 200


def test_info_and_cover(srv, lib, built):
    c = srv.app.test_client()
    info = c.get("/api/info").json
    assert info["pass_ms"] == 300 and info["levels"]["fast"]["hit_rate"] == 0.918
    (lib / "a_broken.stl").write_bytes(b"")
    assert c.get("/api/databases").json["databases"][0]["cover"] == str(lib / "box.stl")
    lib.rename(lib.parent / "moved")
    assert c.get("/api/databases").json["databases"][0]["cover"] is None


# ── TESTS: the pair ───────────────────────────────────────────────────────────
def test_pair_endpoint(srv, lib, built, tmp_path):
    c = srv.app.test_client()
    r = search(srv, lib, "fast").json                                # box.stl
    pair = c.get("/api/pair", query_string={"qid": r["id"], "path": r["hits"][0]["path"]}).json
    assert pair["aligned"] is True and pair["ratio"] == pytest.approx(1)
    assert pair["match"]["volume"] == pytest.approx(4000) and pair["match"]["wall"] == pytest.approx(5, rel=.01)
    assert [len(row) for row in pair["turn"]] == [3, 3, 3]
    far = c.get("/api/pair", query_string={"qid": r["id"], "path": str(lib / "rod.stl")}).json
    assert far["aligned"] is False and far["turn"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert far["match"]["height"] == pytest.approx(60)

    outside = shutil.copy2(lib / "box.stl", tmp_path / "outside.stl")
    assert c.get("/api/pair", query_string={"qid": r["id"], "path": str(outside)}).status_code == 404
    assert c.get("/api/pair", query_string={"qid": "nope", "path": r["hits"][0]["path"]}).status_code == 404
    write_flat_stl(lib / "box.stl")                                  # damaged since the build
    bad = c.get("/api/pair", query_string={"qid": r["id"], "path": str(lib / "box.stl")})
    assert bad.status_code == 400 and bad.json["code"] == "no_shape"

# ==============================================================================
# END OF FILE: test_server.py
# ==============================================================================
# SUMMARY:
#   Folder checks, builds and queue, search replies, pair comparison.
#
# USAGE EXAMPLE:
#   $ python -m pytest 00_exe_app/02_ui/redesign/tests/test_server.py -q
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Explorer itself is never opened: test_reveal patches subprocess.Popen.
#
# CHANGELOG:
#   2026-12-30  Initial implementation
# ==============================================================================
