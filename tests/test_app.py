"""
================================================================================
FILE: test_app.py
================================================================================
PURPOSE:
    End-to-end check of the web app API (app.py) on a tiny generated dataset:
    add a folder database, build its cache, check / select it, search one STL,
    run a batch, read and clear history, remove the database. Background jobs
    run synchronously here so the test needs no polling.

INPUTS:
    - Fixtures sample_dir, make_cfg (tests/conftest.py).

OUTPUTS:
    - Assertions only; all files go to pytest's tmp_path.

DEPENDENCIES:
    stdlib      : io, pathlib
    third-party : pytest, flask (test client)
    internal    : app

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-10-29
================================================================================
"""

from __future__ import annotations

import io
from pathlib import Path

import app as app_mod


def test_app_flow(tmp_path, sample_dir, make_cfg, monkeypatch):
    for name, sub in (("DB_CACHE_DIR", "db"), ("APP_DIR", "app"), ("QUERY_DIR", "app/queries"),
                      ("BATCH_DIR", "app/batch")):
        monkeypatch.setattr(app_mod, name, tmp_path / sub)
    monkeypatch.setattr(app_mod, "STATE_FILE", tmp_path / "app/state.json")
    monkeypatch.setattr(app_mod, "HISTORY_FILE", tmp_path / "app/history.json")
    monkeypatch.setattr(app_mod, "STATE", {"databases": [], "active": None, "recent": [], "last_batch": None})
    monkeypatch.setattr(app_mod, "HISTORY", [])
    cfg = make_cfg(sample_dir.parent)
    monkeypatch.setattr(app_mod, "base_cfg", lambda: cfg)
    monkeypatch.setattr(app_mod, "start_job", lambda kind, db, target, *a: (target(*a), True)[1])
    c = app_mod.app.test_client()

    r = c.post("/api/databases", json={"path": str(sample_dir)})
    assert r.status_code == 200, r.json
    db_id = r.json["db"]["id"]
    assert c.post(f"/api/databases/{db_id}/check").json["state"] == "none"
    assert c.post(f"/api/databases/{db_id}/build", json={}).status_code == 200
    assert app_mod.JOB["state"] == "idle", app_mod.JOB["message"]
    n_stl = len(list(sample_dir.rglob("*.stl")))
    assert c.post(f"/api/databases/{db_id}/check").json == {
        "state": "ready", "n_files": n_stl, "n_indexed": n_stl, "message": f"Cache Found ({n_stl} models)"}

    assert c.post("/api/search", data={"file": (io.BytesIO(b"x"), "q.stl")}).status_code == 409  # none active
    c.post(f"/api/databases/{db_id}/select")
    q = sorted(sample_dir.rglob("*.stl"))[0]
    r = c.post("/api/search", data={"file": (io.BytesIO(q.read_bytes()), q.name), "top_k": "3"})
    assert r.status_code == 200, r.json
    top = r.json["hits"][0]
    assert top["exact_match"] and top["name"] == q.name and r.json["stats"]["models_compared"] == n_stl
    assert c.get("/api/stl", query_string={"path": top["path"]}).status_code == 200
    assert c.get("/api/stl", query_string={"path": str(Path(app_mod.__file__))}).status_code == 404

    files = [(io.BytesIO(p.read_bytes()), p.name) for p in sorted(sample_dir.rglob("*.stl"))[:3]]
    files.append((io.BytesIO(b"not an stl"), "broken.stl"))
    r = c.post("/api/batch", data={"files": files, "top_k": "2"})
    assert r.status_code == 200, r.json
    rows = c.get("/api/batch").json["rows"]
    assert [x["status"] for x in rows] == ["success"] * 3 + ["failed"]
    assert all(x["hits"][0]["exact_match"] for x in rows[:3])

    hist = c.get("/api/history").json
    assert len(hist) == 1 and hist[0]["top"] == q.name
    assert c.get(f"/api/history/{hist[0]['id']}").json["hits"][0]["name"] == q.name
    c.delete("/api/history")
    assert c.get("/api/history").json == []

    assert c.delete(f"/api/databases/{db_id}").status_code == 200
    assert c.get("/api/databases").json["databases"] == [] and q.is_file()   # folder untouched

# ==============================================================================
# END OF FILE: test_app.py
# ==============================================================================
# SUMMARY:
#   One end-to-end test of the web app API on a 14-part generated dataset.
#
# USAGE EXAMPLE:
#   $ python -m pytest tests/test_app.py -q
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] The folder dialog (/api/pick_folder) and the browser UI are not tested here.
#
# CHANGELOG:
#   2026-10-29  Initial implementation
# ==============================================================================
