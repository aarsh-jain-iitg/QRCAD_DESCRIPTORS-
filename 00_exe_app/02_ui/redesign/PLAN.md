# CADFinder Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the six approved CADFinder screens beside the current app, working on real libraries.

**Architecture:** `server.py` gets additive endpoints and reply fields. A new `pose.py` lines up two parts and measures them. The new front end is plain HTML and ES modules in `02_ui/redesign/`, served at `/new/`, reusing the vendored three.js.

**Tech Stack:** Python 3.12, Flask, numpy, scipy, trimesh + embreex, three.js (vendored), pytest, `node --test` (Node 26 is installed).

**Spec:** `00_exe_app/02_ui/redesign/DESIGN.md`. Screens: Figma file `9Dy9KwehqEd4IF4VPC1Xoo`, frames 1 to 6.

## Global Constraints

- Change files only under `00_exe_app/02_ui`. Never edit `01_code` or `03_exe`. No new dependencies.
- The current app at `/` must keep working: add reply fields and routes, never remove or rename.
- **Importing `server.py` can rename the user's real app-data folder.** Set `CADFINDER_HOME` to a scratch folder before every import or dev run. Never test against the real one.
- Python files follow `SKILLS/SKILL.md`: header, footer with changelog, PATH VARIABLES above CONSTANTS, logging not print.
- `server.py` and `static/` already hold the user's uncommitted 1.4.0 edits. Commit those first, on their own, only with the user's yes. Then commit by path, one commit per task.
- Colours: the Figma variables (Ivory, Midnight) as CSS variables. Orange marks only the user's part and the current selection. Fonts: headings `Bahnschrift`, body `Segoe UI`.
- Motion: `cubic-bezier(.65,0,.2,1)` for drawings (1100 ms), `cubic-bezier(.2,.8,.2,1)` for the rest. None under `prefers-reduced-motion`.
- Copy: exactly as in Figma, plain sentences. No part wall, no overlay, no silent level change.
- Scores show as in Figma (`0.768`), not as percentages.

## Review Focus

1. Clicking quickly through matches: a slow reply for an earlier match must never replace the current one (Task 7).
2. Two matches with the same file name in different folders: each row also shows its folder (Task 7).
3. A very detailed mesh (over 300,000 triangles): shaded view, no edges, and a line saying so; the window stays responsive (Task 7).
4. A mesh that is not closed: volume and its difference show a dash, never a wrong number (Task 4).
5. Adding a folder that is already a library, or a path pasted with quotes: open the existing library, no duplicate (Task 1).

## Files

| File | Responsibility |
|---|---|
| Modify `02_ui/server.py` | Folder checks, build passes and queue, reply fields, `/new/` |
| Create `02_ui/pose.py` | Line up two meshes, measure one mesh |
| Create `redesign/index.html` | Shell, styles, screen containers |
| Create `redesign/geometry.js` | Pure functions, no DOM: groups, estimates, outlines, stale-reply guard |
| Create `redesign/viewer.js` | 3D panes, small drawings, drawing views |
| Create `redesign/app.js` | Screens, server calls, messages |
| Create `redesign/tests/` | `conftest.py`, `test_server.py`, `test_pose.py`, `geometry.test.mjs` |

Python tests: `python -m pytest 00_exe_app/02_ui/redesign/tests -q`. JS tests: `node --test 00_exe_app/02_ui/redesign/tests/geometry.test.mjs`.

---

### Task 1: Folder checks that tell the truth

**Files:** Modify `server.py`. Create `tests/conftest.py`, `tests/test_server.py`.

**Interfaces — produces:**
- `POST /api/databases/count {path}` → `{path, name, n_stl, known: <db id or null>}`; registers nothing
- `folder_report(db: dict, level: str) -> dict` with `new`, `gone`: `list[str]`, and `failed`: `list[[file, reason]]`
- `/api/databases/<id>/check` reply gains `new`, `gone` (counts) and `failed` (the list)
- Test fixtures `srv` (the server module with every path, `STATE`, `JOB` and `HISTORY` reset to `tmp_path`) and `lib` (a folder with 4 different trimesh solids)

- [ ] **Step 1: Write `conftest.py`.** It sets `os.environ["CADFINDER_HOME"]` to a `tempfile.mkdtemp()` folder before importing `server`. The path constants to reset are `HOME_DIR`, `DB_CACHE_DIR`, `APP_DIR`, `STATE_FILE`, `HISTORY_FILE`, `QUERY_DIR`, `BATCH_DIR`; `HOME_DIR` must exist.

- [ ] **Step 2: Write the failing tests**

```python
def test_empty_folder_is_not_added(srv, tmp_path):
    (tmp_path / "empty").mkdir()
    r = srv.app.test_client().post("/api/databases", json={"path": str(tmp_path / "empty")})
    assert r.status_code == 400 and srv.STATE["databases"] == []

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
    srv.run_build(db, "fast", False); srv.run_build(db, "fast", False)
    r = srv.app.test_client().post(f"/api/databases/{db['id']}/check", json={"level": "fast"}).json
    assert r["state"] == "ready" and [f for f, _ in r["failed"]] == ["flat.stl"]

def test_new_and_gone_files_are_counted(srv, lib):
    db = srv.register(lib); srv.run_build(db, "fast", False)
    first = sorted(lib.glob("*.stl"))[0]
    shutil.copy2(first, lib / "added.stl"); first.unlink()
    r = srv.app.test_client().post(f"/api/databases/{db['id']}/check", json={"level": "fast"}).json
    assert (r["state"], r["new"], r["gone"]) == ("outdated", 1, 1)
```

- [ ] **Step 3: Run them.** Expected: 4 failures, the third with `'outdated' == 'ready'`.

- [ ] **Step 4: Implement.** `add_database` counts before `register`. `folder_report` reads only `DB_CACHE_DIR/<id>/<folder name>/manifest.json`:
  - a file is new when it is missing from `files` or its `size`/`mtime_ns` differ, unless `stl_problem()` names a fault, which makes it failed;
  - `failures` keys are `<sha>:<measure or "preprocess">:…`; a part fails at a level when the key's measure is in `descriptors_for(level)` or is `preprocess`.
  - Reasons: preprocess → "There is no shape in this file."; measure → "The {INFO label} measure could not be worked out for this part."; `stl_problem` → "The file is empty or damaged."

- [ ] **Step 5: Run the tests.** Expected: 4 passed.
- [ ] **Step 6: Commit** `server.py` and `redesign/tests`: "02_ui: an honest folder check, and empty folders are not added".

---

### Task 2: Fast first, search while building, and a queue

**Files:** Modify `server.py`. Test `tests/test_server.py`.

**Interfaces — produces:**
- `JOB` gains `pass` (level being measured), `ready` (levels finished in this job), `queue` (library names waiting), `code` (`null` or `"disk_full"`)
- `POST /api/databases/<id>/build` accepts `queue: true` → `{ok: true, queued: bool}`. Without it, a busy app still answers 409, as now.

- [ ] **Step 1: Write the failing tests**

```python
def test_fast_is_built_first(srv, lib, monkeypatch):
    seen, real = [], srv.build
    monkeypatch.setattr(srv, "build", lambda cfg, **k: (seen.append(cfg.index_dir), real(cfg, **k))[1])
    srv.run_build(srv.register(lib), "high", False)
    assert seen == ["_index_fast", "_index_high", "_index_balanced"]
    assert set(srv.JOB["ready"]) == {"fast", "balanced", "high"}

def test_search_allowed_on_a_ready_level_only(srv, lib):
    db = srv.register(lib); srv.run_build(db, "fast", False); srv.STATE["active"] = db["id"]
    srv.JOB.update(state="running", kind="build", db=db["id"], ready=[])
    assert search(srv, lib, "fast").status_code == 409
    srv.JOB["ready"] = ["fast"]
    assert search(srv, lib, "high").json["level"] == "fast"

def test_second_build_waits_then_runs(srv, lib, tmp_path): ...
    # two libraries, real threads: second POST with queue=true → queued True;
    # poll /api/status up to 60 s until idle; both libraries have a built fast level

def test_full_disk_is_named_and_old_index_survives(srv, lib, monkeypatch):
    db = srv.register(lib); srv.run_build(db, "fast", False)
    shutil.copy2(sorted(lib.glob("*.stl"))[0], lib / "late.stl")
    monkeypatch.setattr(srv, "build", raise_(OSError(28, "No space left on device")))
    srv.run_build(db, "fast", False)
    assert srv.JOB["code"] == "disk_full" and len(srv.load_state(srv.db_cfg(db, "fast"))[0].ids) == 4
```

  `search(srv, lib, level)` is a helper that posts the first STL. Write the third test's body from its comment.

- [ ] **Step 2: Run them.** Expected: 4 failures.
- [ ] **Step 3: Implement in `run_build`.** Order: `fast`, then the chosen level, then the levels between from cache; choosing `fast` is one pass. `rebuild=True` applies to the first pass only, so nothing is measured twice. Append to `ready` after each. While a library builds, `pick_level` chooses only from `ready`. A finished, stopped or failed job starts the next queued build.
- [ ] **Step 4: Run the whole file.** Expected: 8 passed.
- [ ] **Step 5: Commit**: "02_ui: Fast is searchable first, builds can queue".

---

### Task 3: Search replies the screens can act on

**Files:** Modify `server.py`. Test `tests/test_server.py`.

**Interfaces — produces:**
- `/api/search` success gains `asked` (level asked for), `close: bool`, and `same: bool` on each hit
- `/api/search` errors gain `code`: `no_library`, `building`, `not_stl`, `broken_file`, `no_shape`, `not_measured`, `not_built`, `stale`
- `/api/info` levels gain `hit_rate`; the reply gains `pass_ms: 300`
- `/api/databases` entries gain `cover`: path of the library's first STL, or null
- `POST /api/databases/<id>/relink {path}` → `{ok, db}`; `POST /api/reveal {path}` → `{ok}`
- `GET /new/` and `GET /new/<path>` serve `02_ui/redesign/`

```python
HIT_RATE = {"fast": 0.918, "balanced": 0.972, "high": 0.979, "maximum": 0.990}   # same-part test, 1.4.0
CLOSE = {"fast": 0.79, "balanced": 0.88, "high": 0.86, "maximum": 0.87}
SAME = {"fast": 0.95, "balanced": 0.95, "high": 0.90, "maximum": 0.90}
```

`CLOSE` and `SAME` were measured on 2026-12-30: 389 edited parts against 1,771. At most 1 in 100 true matches scores below `CLOSE`. The best unrelated part reached `SAME` in 2 to 6 searches of 100, so a hit marked `same` is likely, not certain. Record this in a comment.

- [ ] **Step 1: Write the failing tests**, one per line:
  - `test_level_swap_is_named`: only `fast` built, ask `maximum` → `asked == "maximum"`, `level == "fast"`
  - `test_same_and_close`: search with a library part → `close is True`, `hits[0]["same"] is True`; with `CLOSE["fast"]` patched to 1.01 → `close is False` and `hits` is still full
  - `test_error_codes`: `part.step` → 400 `not_stl`; an empty `.stl` → 400 `broken_file`; the flat STL → 400 `no_shape`
  - `test_relink_keeps_measurements`: build, rename the folder, relink → same id, `JOB` reports 0 newly processed, search works; relinking to a folder that is already a library → 409
  - `test_reveal_only_inside_a_library`: `subprocess.Popen` patched; a library file → called once; `server.py` → 404, not called
  - `test_new_ui_is_served`: `/new/DESIGN.md` → 200; `/new/../server.py` → 404
- [ ] **Step 2: Run them.** Expected: 6 failures.
- [ ] **Step 3: Implement.** `relink` keeps the id, renames the cache subfolder to the new folder's name, updates `path`, then queues a build at the highest built level. Check uploads with `stl_problem` before searching. `reveal` goes through `allowed_stl`, then runs `explorer /select,<path>` with an argument list, no shell.
- [ ] **Step 4: Run the whole file**, then open `/` and do one search in the current app. Expected: 14 passed; the current app is unchanged.
- [ ] **Step 5: Commit**: "02_ui: search replies name the level, the fault and how close".

---

### Task 4: Line up and measure

**Files:** Create `02_ui/pose.py`, `tests/test_pose.py`. Modify `server.py`.

**Interfaces — produces:**
- `line_up(query: trimesh.Trimesh, match: trimesh.Trimesh) -> tuple[np.ndarray, float]`: a 3x3 turn for the match, and the fit (lower is better)
- `measure(mesh: trimesh.Trimesh, turn: np.ndarray) -> dict`: `length`, `width`, `height` (x, y, z after the turn), `wall`, `area`, `volume` (`None` if not watertight)
- `FIT_LIMIT = 0.08`
- `GET /api/pair?qid=<search id>&path=<hit path>` → `{aligned, fit, turn, yours, match, ratio}`; `ratio` is match over query box diagonal; `turn` is the identity when `aligned` is false

- [ ] **Step 1: Write the failing tests**

```python
def test_line_up_undoes_a_right_angle_turn():
    a = l_bracket(); b = a.copy(); b.apply_transform(quarter_turn("x")); b.apply_scale(1.6)
    turn, fit = line_up(a, b)
    m = measure(b, turn)
    assert fit < 0.04 and np.allclose([m["length"], m["width"], m["height"]], a.extents * 1.6, rtol=1e-3)
    assert np.isclose(np.linalg.det(turn), 1)                       # never a mirror image

def test_unrelated_parts_are_not_lined_up():
    assert line_up(l_bracket(), trimesh.creation.icosphere())[1] > FIT_LIMIT

def test_measure_box():
    m = measure(trimesh.creation.box((40, 20, 2)), np.eye(3))
    assert m["wall"] == pytest.approx(2, rel=.01) and m["volume"] == pytest.approx(1600) and m["area"] == pytest.approx(1840)

def test_open_mesh_has_no_volume():
    m = trimesh.creation.box((40, 20, 2)); m.update_faces(np.arange(len(m.faces)) > 0)
    assert measure(m, np.eye(3))["volume"] is None

def test_pair_endpoint(srv, lib): ...
    # build fast, search with a library part, GET /api/pair for hit 1:
    # aligned True, ratio ≈ 1.0; a path outside every library → 404
```

  `l_bracket()` joins two boxes into an asymmetric L. Write the last body from its comment.

- [ ] **Step 2: Run them.** Expected: import error for `pose`.
- [ ] **Step 3: Implement.** `line_up`: centre both on their boxes, divide by the box diagonal, sample 1,500 surface points each (seed 0). For each of the 24 right-angle turns with determinant +1, refine the offset with 8 nearest-point averaging steps, and score by the mean nearest distance in both directions. `wall`: 6,000 surface points (seed 0), one inward ray along each normal, median distance to the first hit, `None` if no ray hits.
- [ ] **Step 4: Check the limit on real parts.** Run `line_up` on 40 pairs from `dataset/small_set`: 20 pairs whose names share the first number, and 20 that do not. Report both ranges. If they overlap at 0.08, stop and tell the user; do not tune silently.
- [ ] **Step 5: Run all Python tests.** Expected: 19 passed.
- [ ] **Step 6: Commit**: "02_ui: line up two parts and measure them".

---

### Task 5: Shell, libraries, add a library (screens 1 and 2)

**Files:** Create `redesign/index.html`, `geometry.js`, `viewer.js`, `app.js`, `tests/geometry.test.mjs`.

**Interfaces**
- Consumes: Tasks 1 to 3
- Produces, `geometry.js`: `buildSeconds(nParts, msPerPart, passMs, workers, isFast) -> number`; `roughTime(seconds) -> string`
- Produces, `viewer.js`: `drawSmall(url, theme) -> Promise<dataURL | null>`, one drawing at a time, kept in memory per part and theme
- Produces, `app.js`: `go(screen)`, `api(url, options)` whose errors carry `code`, `notice(title, text, actions)` for every message card

- [ ] **Step 1: Write the failing JS tests**

```js
test('build time counts the extra Fast pass', () => {
  assert.equal(Math.round(buildSeconds(713, 342, 300, 8, true)), 30);
  assert.equal(Math.round(buildSeconds(713, 2541, 300, 8, false)), 253);
});
test('times read like speech', () => {
  assert.deepEqual([30, 98, 253, 9000].map(roughTime), ['30 seconds', '1½ minutes', '4 minutes', '2½ hours']);
});
```

- [ ] **Step 2: Run, see them fail, implement the two functions, run again.** Expected: 2 passed.
- [ ] **Step 3: Build the shell from Figma frame 1.** Top bar: Search, Libraries, History, Help, library box, Light/Dark. Set the theme before first paint, as the current `index.html` does. Load three.js from `/vendor/`.
- [ ] **Step 4: Build screen 1.** Cards show the cover drawing, name, count and four level bars. Dropping a part on a card selects the library and searches. With no libraries, only "Add a library" shows. Problem cards: folder moved (Find the folder, Remove), new files (Update, Search anyway), older settings (Rebuild).
- [ ] **Step 5: Build screen 2.** Choosing a folder calls `/count`. An empty folder shows its message and adds nothing; a known folder opens that library. The four rows are a radio group with measures, hit rate and time. Balanced is preselected, as in the current app.
- [ ] **Step 6: Check in the browser** with a scratch `CADFINDER_HOME`, light and dark, at 1440x900 and 1024x700, by keyboard only, against Figma frames 1 and 2. Expected: no console errors.
- [ ] **Step 7: Commit**: "redesign: shell, libraries and adding a library".

---

### Task 6: Building (screen 3)

**Files:** Modify `app.js`, `index.html`, `geometry.js`, `tests/geometry.test.mjs`.

**Interfaces — produces:** `levelBars(job, order) -> [{level, fraction, state: "ready" | "running" | "waiting"}]`

- [ ] **Step 1: Write the failing test**

```js
test('Fast fills first, then the rest together', () => {
  const order = ['fast', 'balanced', 'high', 'maximum'];
  const s = j => levelBars(j, order).map(b => [b.state, b.fraction]);
  assert.deepEqual(s({level: 'high', pass: 'fast', ready: [], done: 5, total: 10}),
    [['running', .5], ['waiting', 0], ['waiting', 0]]);
  assert.deepEqual(s({level: 'high', pass: 'high', ready: ['fast'], done: 5, total: 10}),
    [['ready', 1], ['running', .5], ['running', .5]]);
});
```

- [ ] **Step 2: Run, implement, run.** Expected: 3 passed.
- [ ] **Step 3: Build the screen.** Heading "Building Fast" until `ready` has a level, then "You can search already" with a "Search with Fast" button. Stop keeps finished work and offers "Carry on". A waiting library says which one it waits for. `disk_full` shows the corrected Figma message. Failed parts: "N parts could not be measured at <level>" with "See the N parts".
- [ ] **Step 4: Check in the browser** on `small_set` at Maximum: search during the second pass, stop, carry on. Expected: 10 failed parts at High, 0 at Fast and Balanced.
- [ ] **Step 5: Commit**: "redesign: building screen".

---

### Task 7: Results in 3D (screen 4)

**Files:** Modify `viewer.js`, `app.js`, `index.html`, `geometry.js`, `tests/geometry.test.mjs`.

**Interfaces**
- Consumes: `/api/search`, `/api/pair`, `drawSmall`
- Produces, `geometry.js`: `groupHits(hits) -> {same, similar}`; `rowLabel(hit, hits) -> {name, folder | null}`; `sizeNote(ratio) -> string`; `newest() -> (promise) => Promise<{stale, value}>`
- Produces, `viewer.js`: `class Pane { load(url, turn); setView("all" | "front" | "side" | "top") }` and `linkPanes(a, b)`, so turning one turns both. Z is up.

- [ ] **Step 1: Write the failing tests**

```js
test('rows with the same name show their folder', () => {
  const hits = [{name: 'a.stl', id: 'lib/x/a.stl'}, {name: 'a.stl', id: 'lib/y/a.stl'}, {name: 'b.stl', id: 'lib/x/b.stl'}];
  assert.deepEqual(hits.map(h => rowLabel(h, hits).folder), ['x', 'y', null]);
});
test('size in words', () => {
  assert.deepEqual([1, 1.004, 1.59, .71].map(sizeNote), ['Same size', 'Same size', '1.6× bigger', '0.7× the size']);
});
test('a late reply is marked stale', async () => {
  const latest = newest(); let slow;
  const first = latest(new Promise(r => { slow = r; })), second = latest(Promise.resolve('new'));
  slow('old');
  assert.equal((await first).stale, true); assert.deepEqual(await second, {stale: false, value: 'new'});
});
test('groups follow the same flag', () => {
  const g = groupHits([{same: true}, {same: false}]); assert.deepEqual([g.same.length, g.similar.length], [1, 1]);
});
```

- [ ] **Step 2: Run, implement, run.** Expected: 7 passed.
- [ ] **Step 3: Build the screen from frame 4.** Left: your part, "Already in your library", "Similar"; an empty group hides its heading. Middle: two linked panes, your part's edges in orange. Right: verdict, size note, What is alike (3 highest similarities), What is different (3 lowest), "Show all 13 measures" (as many as the level has), Compare sizes, Show in folder. Over 300,000 triangles: no edges, and "Too detailed to outline". Not aligned: the Figma message, and the panes turn separately.
- [ ] **Step 4: Search messages.** One `notice` for each `code` in Task 3, one for a changed level, one for `close: false` with "Show it anyway", one for a match file that is gone. "Search <library> too" appears only when another built library exists.
- [ ] **Step 5: Check in the browser.** Search `small_set` with `5758968_1_2_void.stl` at Maximum. Expected: 3 hits under "Already in your library", 5842650 first under Similar at 0.768 and "1.6× bigger". Hold the down arrow through all hits: the last one selected is the one shown.
- [ ] **Step 6: Commit**: "redesign: results in 3D".

---

### Task 8: The drawing (screen 5)

**Files:** Modify `viewer.js`, `app.js`, `index.html`, `geometry.js`, `tests/geometry.test.mjs`.

**Interfaces — produces:** `outline(positions: Float32Array, dir: [x, y, z]) -> Float32Array` (line segments where a curved surface turns away from the viewer); `sheetLayout(yours, match, width, height) -> {scale, views}`, one scale for both parts; `drawSheet(el, query, match, pair)`

- [ ] **Step 1: Write the failing tests**

```js
test('a cylinder seen from the side has two outline edges', () => {
  // 32-sided cylinder along z, built inline without caps, seen along [0, 1, 0]
  assert.equal(outline(cylinder(32), [0, 1, 0]).length / 6, 2);
});
test('both parts share one scale and stay inside the sheet', () => {
  const s = sheetLayout({length: 52.3, width: 37.5, height: 35}, {length: 86, width: 56, height: 55}, 760, 836);
  assert.equal(Object.keys(s.views).length, 6);
  for (const v of Object.values(s.views)) assert.ok(v.x >= 0 && v.y >= 0 && v.x + v.w <= 760 && v.y + v.h <= 836);
  assert.ok(Math.abs(s.views.match_front.w / s.views.your_front.w - 86 / 52.3) < 1e-6);
});
```

- [ ] **Step 2: Run, implement, run.** Expected: 9 passed. `outline` joins triangles by vertex position rounded to 1e-5 of the part size, and keeps an edge when its two triangles face opposite ways along `dir` and meet at under 30°; sharper edges already come from `EdgesGeometry(g, 30)`.
- [ ] **Step 3: Build the sheet from frame 5.** One renderer, six flat views plus two small 3D views. Draw the mesh into depth only, then visible lines solid (normal depth test) and hidden lines dashed (`GreaterDepth`). Dimensions and labels are SVG on top. Table: Length, Width, Height, Wall, Surface, Volume; a missing value shows "–". Lengths to 0.1; "Same" when the difference is under 0.05. Animate as in Figma, once per match.
- [ ] **Step 4: Check in the browser** with the Task 7 search. Expected: yours 52.3 / 37.5 / 35.0, match 86.0 / 56.0 / 55.0, wall 5.0 and 5.0. Repeat with a gear, a long shaft and an open mesh.
- [ ] **Step 5: Commit**: "redesign: dimensioned drawing view".

---

### Task 9: Batch, History and Help

**Files:** Modify `app.js`, `index.html`.

- [ ] **Step 1: Batch.** Dropping two or more STL files, or a folder, on Search opens the batch table. Carry over progress, Retry, CSV and Print from `static/app.js` with the same endpoints and columns.
- [ ] **Step 2: History.** Same rows and actions as now. Saved searches from before this work lack `close`, `same` and `asked`: treat them as `true`, `exact_match` and `level`.
- [ ] **Step 3: Help.** Guide and Contact behind one link, content unchanged except the measure count: 13, not 15. The measure cards still open from a result.
- [ ] **Step 4: Check in the browser.** Batch 5 parts plus one broken file; export the CSV; reopen an old history entry; read Help. Expected: 5 done, 1 failed with a plain reason.
- [ ] **Step 5: Commit**: "redesign: batch, history and help".

---

### Task 10: Check the whole thing

- [ ] **Step 1: Run every test**: both commands above, plus `python -m pytest 00_exe_app/01_code/tests -q`. Expected: all pass, and `git status` shows no change outside `02_ui`.
- [ ] **Step 2: Walk all 15 problem cards** in frame 6 on `small_set`. Cause each one for real where possible; list any that were only simulated.
- [ ] **Step 3: Try ABC** (22,322 parts) at Fast. Measure and report the time to open Libraries, to search, and to select a match. Anything over 2 s gets reported with its cause.
- [ ] **Step 4: Compare with Figma**: all six screens, light and dark, reduced motion on, keyboard only.
- [ ] **Step 5: Report** what passed, what did not, and how to open it. Stop here: replacing `static/` and releasing need the user's own go-ahead.
