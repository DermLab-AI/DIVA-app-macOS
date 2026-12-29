"""The minimum piece size of area models (Train tab Settings: Remove pieces up to … µm²): the step itself on
made-up maps (a speck and a small hole go, bigger pieces stay, the size counts, off and "no class" leave the map
alone); then in the running app on CMU-1-Small-Region.svs labeled Glass and Tissue: Off by default, its label in
full, a one-line note on the map's squares; the training's and the run's lines one line each (details in tooltips);
changing the size leaves the result already made as it was (no retraining); the next run applies it (no piece at or
under it left, the size saved with the result); the Live Preview asks with the size; export and import keep it.
argv: project root."""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_minpiece_")))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from workbench import annotations as anno, features, theme, tissue_model as tm  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


def wait_for(cond, limit=120):
    t0 = time.time()
    while not cond() and time.time() - t0 < limit:
        wait(50)
    return cond()


def smallest_piece(cells):
    out = []
    for k in np.unique(cells):
        if k == 255:
            continue
        n, _l, st, _c = cv2.connectedComponentsWithStats((cells == k).astype(np.uint8), connectivity=8)
        if n > 1:
            out.append(int(st[1:, cv2.CC_STAT_AREA].min()))
    return min(out) if out else None


# ---- the step itself
m = np.zeros((60, 60), np.uint8)
m[10:40, 10:40] = 1
m[20:23, 20:23] = 0                      # a hole of 9 cells
m[50:52, 50:52] = 1                      # a speck of 4
m[5, 5] = 2                              # a speck of 1
m[55:58, 2:5] = 255                      # "no class"
r = tm.remove_small(m, 9)
check("a speck and a small hole take the class around them; the big pieces stay",
      (r[20:23, 20:23] == 1).all() and (r[50:52, 50:52] == 0).all() and r[5, 5] == 0 and
      (r[10:20, 10:40] == 1).all() and r[0, 0] == 0)
r = tm.remove_small(m, 3)
check("... only pieces at or under the size (4 and 9 cells stay at 3)", (r[20:23, 20:23] == 0).all() and
      (r[50:52, 50:52] == 1).all() and r[5, 5] == 0)
check("... off (0) leaves the map as it is; 'no class' is never changed", tm.remove_small(m, 0) is m and
      (tm.remove_small(m, 9)[55:58, 2:5] == 255).all())
check("the size in µm² as map cells (200 µm² at 2 µm cells = 50); none without a pixel size",
      tm.piece_cells(200, 4, 0.5) == 50 and tm.piece_cells(200, 4, None) == 0 and tm.piece_cells(0, 4, 0.5) == 0)

# ---- in the app
app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1500, 950); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
tab, v = win.tools.ai, win.viewer
v.animate = False
sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(sl); wait(800)
mask = features.tissue_mask(sl, mpp=8.0)
px = sl.width / mask.shape[1]
tissue = tm.mask_geometry(mask, px)
doc = win.annotation_doc(sl)
glass_l, tissue_l = anno.Layer("Glass", "#5aa0e6"), anno.Layer("Tissue", "#e0524f")
glass_l.annos.append(anno.Annotation(anno.polygonal(shapely.box(0, 0, sl.width, sl.height).difference(
    tissue.buffer(30 * px))), "polygon"))
tissue_l.annos.append(anno.Annotation(anno.polygonal(tissue.buffer(-20 * px)), "polygon"))
doc.layers = [glass_l, tissue_l]
doc.changed(); wait(100)
win.tools.tabs.setCurrentWidget(tab); wait(100)
tab.new_model("quick"); wait(50)
tab._finish_rename()
tab.add_class("Glass", "#5aa0e6"); tab.add_class("Tissue", "#e0524f"); wait(50)
tab._rebuild(); wait(50)
mdl = tab.model
check("a new model: Min. size Off, the label in full, and a one-line note on the map's squares",
      tab.min_area.value() == 0 and tab.min_area.text() == "Off" and "Map squares" in tab.min_area_note.text()
      and not tab.min_area_note.wordWrap(), tab.min_area_note.text())
tab._train_clicked(); wait(100)
# training refines until Stop: press it once every tile is read (or after 60 s), as a user would
read_all = []
win.tissue_job.progress.connect(lambda text, _f: read_all.append(1) if text.startswith("All tiles read") else None)
wait_for(lambda: read_all or win.tissue_job is None, 60)
if win.tissue_job is not None:
    win.tissue_job.finish_now()
wait_for(lambda: win.tissue_job is None, 240)
tab.run_step.set_open(True); wait(100)            # (Min. size is under Run)
lab = next((w for w in tab.run_step.findChildren(QLabel) if w.text() == "Min. size"), None)
check("Run, once it is trained: the Min. size label isn't cut off", lab is not None and lab.fontMetrics().horizontalAdvance(lab.text()) <= lab.width(),
      lab and (lab.fontMetrics().horizontalAdvance(lab.text()), lab.width()))
check("trained", mdl.get("trained"))
one = [tab.run_status, tab.metrics]
check("the training's lines are one line each (the details in their tooltips)",
      all(not w.wordWrap() and w.isVisible() for w in one) and "Glass" in tab.metrics.text() and "correct" in tab.metrics.toolTip() and
      "Trained" in tab.run_status.text(), [w.text() for w in one])
tab.run_btn.click(); wait(100)
wait_for(lambda: win.tissue_job is None, 120)
fm = win.feature_map(sl)
first = fm["labels"].copy() if fm else None
check("a run with it off: the classes' shares on one line, the details in its tooltip",
      fm is not None and not tab.use_status.wordWrap() and "Glass" in tab.use_status.text() and
      sl.name in tab.use_status.toolTip(), (tab.use_status.text(), tab.use_status.toolTip()))

# ---- changing the size: results already made stay; the next run applies it
cell_um2 = (fm["px"] * sl.mpp) ** 2
area = float(max(2000, round(cell_um2 * 40)))
small0 = smallest_piece(first)
n_cells = tm.piece_cells(area, fm["px"], sl.mpp)
tab.min_area.setValue(int(area)); wait(800)
check("... the note says how many map squares that is", f"Up to {n_cells:,} map squares" in tab.min_area_note.text(),
      tab.min_area_note.text())
fm1 = win.feature_map(sl)
check("changing the size leaves the result already made as it was (no redo), the model not marked for retraining",
      fm1 is fm and np.array_equal(fm1["labels"], first) and not mdl.get("stale") and mdl.get("min_area") == area)
tab.run_btn.click(); wait(100)
wait_for(lambda: win.tissue_job is None, 120)
fm2 = win.feature_map(sl)
check("the next run applies it: no piece at or under the size is left, the size recorded with the result",
      fm2 is not fm and (smallest_piece(fm2["labels"]) or 10 ** 9) > n_cells and
      fm2["params"].get("min_area") == area, (smallest_piece(fm2["labels"]), n_cells, small0))
print(f"note: smallest piece before {small0} cells, limit {n_cells}, cells changed "
      f"{int((fm2['labels'] != first).sum()):,} of {first.size:,}")
wait_for(lambda: (win.feature_store.latest_map(win._cell_key(sl)) or {}).get("params", {}).get("min_area") == area,
         10)
saved = win.feature_store.latest_map(win._cell_key(sl))
check("... saved with the size", saved["params"].get("min_area") == area and
      np.array_equal(saved["labels"], fm2["labels"]))
check("... the run's line says so in its tooltip", "removed" in tab.use_status.toolTip(), tab.use_status.toolTip())

# ---- the Live Preview
win.live_preview.setChecked(True); wait(300)
eng = win.tools.ai.host.engine
ok = wait_for(lambda: eng is not None and eng._want is not None or win.tools.ai.host.engine is not None, 10)
eng = win.tools.ai.host.engine
wait_for(lambda: v.lp_image is not None, 60)
check("the Live Preview asks with the size (it removes small pieces as a run does)",
      eng is not None and eng._want["model"].get("min_area") == area, eng and eng._want and eng._want["model"])
win.live_preview.setChecked(False); wait(100)

# ---- export / import
path = Path(os.environ["DIVA_DATA"]) / "minpiece.npz"
tm.write_model(mdl, path)
check("the helper program gets the size", tm.read_model(path).get("min_area") == area)

win.close()
ok = sum(r[1] for r in res)
for name, good, info in res:
    print(("PASS " if good else "FAIL ") + name + (f"  [{info}]" if info != "" and not good else ""))
print(f"{ok}/{len(res)} passed")
