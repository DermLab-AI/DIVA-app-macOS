# DIVA's check suites

Each suite runs the real app or one of its modules and prints a `PASS` or `FAIL` line per check (`SKIP` when a check can't be
made on this computer).

```powershell
.venv\Scripts\python tests\run.py undo undo_app      # chosen suites
.venv\Scripts\python tests\run.py annotations        # a group
.venv\Scripts\python tests\run.py all                # everything, about 35 minutes
```

On macOS, run `tools/setup_macos.sh --samples` once, then `.venv/bin/python tests/run.py all`. The Mac runner establishes focus within Qt for background tests. It scales the two large-window layout suites to fit smaller screens.

While you work on a feature, run the suites for the parts it touches.

- **Your data is safe.** Every suite uses a temporary data folder, never `Documents\DIVA`.
- **Most suites need sample slides** in `data\sample-slides`. [`SOURCES.md`](../data/sample-slides/SOURCES.md) says where to get
  them.
- **Leave the computer alone while they run.** Many suites open windows and use real mouse and key events. `run.py` keeps the
  screen on, because frame timings are wrong while it is off.
- **Timing checks can fail on a busy computer.** Run the suite again before you treat it as a bug.
- **Training suites** (`phenotype_ui`, parts of `livepreview`) use Apple Metal on macOS or an NVIDIA card and the training tools on Windows.

## The suites

| Suite | Group | What it checks |
| --- | --- | --- |
| `store` | annotations | Saving annotations: versions, undo data, recovery after a failed write, GeoJSON, masks |
| `undo`, `undo_app` | annotations, panels | Undo and redo, for slide edits and everything else |
| `anno` | annotations | Drawing and cutting shapes with the mouse |
| `select`, `lasso`, `merge` | annotations | Selecting, moving, resizing, copying and merging shapes |
| `wand` | annotations | The wand: what it selects, its outline, growing, cutting and choosiness |
| `ruler` | annotations | Measuring distances |
| `shapes` | annotations | Shape numbers (area, circularity and so on) against known answers |
| `gpu`, `annogpu` | viewer | Slides and annotations drawn by the graphics card |
| `smooth`, `flicker`, `gap`, `fps`, `motion` | viewer | Smooth panning and zooming, no gaps or flicker, animations |
| `real` | viewer | Opens every sample slide |
| `display` | viewer | Display levels and the histogram panel |
| `link` | viewer | Aligned slides side by side |
| `screenshot`, `mouse`, `round3`, `round4`, `round6` | viewer | Screenshots, zoom box, overview, tabs and toolbars |
| `gcthread` | viewer | Python's memory cleanup stays on the interface thread |
| `ome`, `direct`, `half`, `ndpi` | readers | DIVA's slide readers give the same pixels as the reference readers |
| `mag` | readers | Magnification and pixel size of each sample slide |
| `demo` | panels | The guided demo on the public CMU region, including jobs, overlays and reuse of saved runs |
| `splash` | panels | The loading screen |
| `db`, `search`, `sort`, `library`, `trash`, `slideid` | panels | The slide database: folders, search, sorting, Trash, slide IDs |
| `empty`, `round5`, `annoman`, `hud`, `panel` | panels | The Label tab, the annotations window, toolbars and side panels |
| `train`, `livepreview`, `minpiece` | panels | Area models: training, running and the Live Preview |
| `joblog` | panels | What the session log says about AI jobs, with failures made on purpose |
| `phenotype`, `phenotype_ui` | panels | Cell phenotyping |
| `training_tools` | panels | Installing the training tools, against a stand-in download server |
| `nuclei`, `detector` | panels | Finding nuclei, and training the detector (a feature that is switched off) |
| `review` | panels | Analysis runs and the Review tab |
| `align` | panels | Aligning slides and exporting aligned images |
| `jobs`, `restart` | panels | The job queue, also across restarts |
| `quantify`, `spatial` | panels | Quantify, distance bands and neighbors, against numbers worked out by hand |
| `exports`, `deadends`, `sessionlog` | panels | The export history, moved files, imports, the user guide, the session log |
| `pan`, `ui`, `theme` | panels | Panning and right-click menus, menus and pickers, light and dark theme |
| `assistant` | panels | The assistant, against stand-in providers (nothing is sent) |
| `rename` | panels | Files and settings from before DIVA had its name still open |
| `cells` | cells | Cell dots: drawing, selecting, classes, editing |
| `pca`, `explore` | explore | Embeddings, color maps, clustering, similar tissue and the MIL classifier |

A suite that has to stop without Qt's normal shutdown calls `leave(code)` from `leave.py`, not `os._exit`, which can crash on
Windows after every check has passed.
