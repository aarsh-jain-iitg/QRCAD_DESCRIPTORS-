# CADFinder redesign: design

2026-12-30. Status: waiting for approval. No app code written yet.
Screens: [Figma file](https://www.figma.com/design/9Dy9KwehqEd4IF4VPC1Xoo), numbered 1 to 6.

**Why.** Someone with a part in hand should see quickly whether the library already has it, and trust
the answer. The app should look like the Parikalp website and the Memory Layer app.

**Goals.** The six screens, working on real libraries. Every failure says what happened and what to do next.
**Not in this work.** The search engine and its scores, hole diameters, STEP files, a new release.
**Must not happen.** A part wall, parts laid over each other, a level swapped without saying so.

## Limits

- Changes stay inside `00_exe_app/02_ui`. The engine (`01_code`) and packaging (`03_exe`) are not edited.
- The new screens live in `02_ui/redesign/` (`index.html`, `app.js`), served at `/new/`. The current app
  keeps working at `/`. At release, the new files replace the ones in `static/`, so packaging is unchanged.
- `server.py` is shared: add to its replies, never remove, so the current screens keep working.
- No new dependencies. Colours are the Figma variables, light and dark. Fonts: Bahnschrift and Segoe UI.
- Works by keyboard, and respects the Windows reduced-motion setting.

## Screens

| Screen | What it does | New work |
|---|---|---|
| 1 Libraries | Open a library, or drop a part on its card to search it | A drawn part per card |
| 2 Add a library | Folder, file count, four levels with what each adds, hit rate and time | Count files before adding the folder. Time = the app's cost per part x files / workers |
| 3 Building | Progress per level, Stop, search while it runs | Build order (below). Allow a search on any level already finished |
| 4 Results in 3D | Matches on the left, both parts in one pose, alike and different on the right | Line-up. Size ratio from the overall boxes |
| 5 Drawing | Top, front, side and 3D at one scale, hidden edges dashed, three overall sizes, comparison table | Views from the existing 3D viewer with a flat camera. Outline edges for curved faces |
| 6 Problems | The messages below | See the list |

Batch opens from Search when several files are dropped. Guide and Contact move behind a Help link. All
three keep their content and get the new look. (My call: the six screens do not show them.)

**Line-up.** Centre both parts, scale them to the same size, try the 24 right-angle turns and keep the
closest fit. Measured at 0.5 to 1.0 s a pair, so it runs when a match is opened, not for the whole list.
The fit was 0.03 to 0.04 for parts that belong together and 0.11 to 0.15 for parts that do not. Start with
a limit of 0.08 and check it on more pairs. Above the limit, each part is drawn as its file is saved.

**Small drawings** in the match list and on the cards come from the same 3D viewer, one at a time, and are
kept so each part is drawn once. A plain outline stands in until the drawing is ready.

**Table.** Length, width, height, wall (median of rays through the part), surface, volume. Volume shows
a dash when the mesh is not closed. STL has no units, so the screen says sizes are read as millimetres.

## Build order: one change from the Figma screen

The figure shows the levels finishing one by one. Each separate pass reloads every part (about 300 ms).

| Order | Extra time, 713 parts on 8 workers | You can search after |
|---|---|---|
| Today: chosen level first | none | everything is done |
| **Fast, then the chosen level (picked)** | about 27 s | the Fast pass, about 30 s |
| All four, one by one (as drawn) | up to 80 s | each level |

The 27 s is the same for any level: 12% more on Maximum, 37% more on Balanced, about 14 minutes on ABC.
Fast turns Ready early, and the levels above it fill together.

## Problems (screen 6)

All 15 messages are in Figma. These need more than new wording:

1. **Empty folder.** Today it is added anyway (reproduced). Count first, add only if there are STL files.
2. **"Folder changed" that never clears.** After a second build, a library with a failed part always
   reports a change (reproduced). Compare the folder with the saved file list instead of counting failures.
3. **Failed parts.** Keep the list per level, with the reason in plain words. Lower levels still find them.
4. **Level not built.** The reply names the level asked for and the level used.
5. **Nothing close.** One cut-off per level, set from the same-part test so that at most 1 in 100 true
   matches falls below it. It changes the message only; "Show it anyway" always lists the results.
6. **Full disk.** Tested: earlier work survives and the library stays searchable, but parts measured since
   the last save (up to 200) are lost. The message must say that, not "nothing is lost".
7. **Folder moved.** "Find the folder" keeps the library and its measurements, and only refits the index.
8. **Second build.** It waits in line instead of being refused.

## Approaches

- **Restyle the current files in place.** Fewest files, but the app is half-changed until the end.
- **New folder beside them (picked).** You asked for this. Old and new can be compared side by side.
- **New front-end framework.** Adds a build step and gains nothing for six screens.

## Order of work

1. Server fixes and additions, each with a test in `02_ui/redesign/test_server.py`.
2. Screens 1 to 3, then 4, then 5. Screen 6's messages go in with the screen they belong to.
3. Check on `small_set` (it has 10 parts that fail) and on ABC (22,322 parts), light and dark.

**Left to the builder:** file layout inside `redesign/`, animation details, exact spacing.
**Still open, blocks nothing:** the name, "CAD Finder" (website) or "CADFinder" (app). This uses CADFinder.
