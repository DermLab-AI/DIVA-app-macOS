"""Exercise the editable-dot workflow with real InstanSeg runs and Qt mouse/key input."""
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PySide6.QtCore import QEventLoop, QPointF, QSettings, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_nuclei_")

from workbench import annotations as anno  # noqa: E402
from workbench import cells, dialogs, live_preview, nuclei, phenotype, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402


# Keep the suite's preferences in its own temporary data directory.
settings_file = Path(os.environ["DIVA_DATA"]) / "test-preferences.ini"
dialogs.settings = lambda: QSettings(str(settings_file), QSettings.IniFormat)


def wait_for(condition, seconds=10):
    until = time.monotonic() + seconds
    while not condition() and time.monotonic() < until:
        loop = QEventLoop()
        QTimer.singleShot(50, loop.quit)
        loop.exec()
    return bool(condition())


def check(description, success):
    if not success:
        raise AssertionError(description)
    print(f"PASS {description}", flush=True)


def tool(prefix):
    button = next(button for button in win.tool_buttons if button.toolTip().startswith(prefix))
    QTest.mouseClick(button, Qt.LeftButton)


def click_class(k, column=0):
    item = next(label.cells.topLevelItem(i) for i in range(label.cells.topLevelItemCount())
                if label.cells.topLevelItem(i).data(0, Qt.UserRole) == k)
    point = label.cells.visualItemRect(item).center()
    header = label.cells.header()
    point.setX(header.sectionPosition(column) + header.sectionSize(column) // 2)
    QTest.mouseClick(label.cells.viewport(), Qt.LeftButton, pos=point)


def new_class(name):
    QTest.mouseClick(label.cells_head.button, Qt.LeftButton)
    editor = next(editor for editor in label.cells.viewport().findChildren(QLineEdit) if editor.isVisible())
    editor.selectAll()
    QTest.keyClicks(editor, name)
    QTest.keyClick(editor, Qt.Key_Return)
    QTest.qWait(175)


def click_slide(x, y):
    point = view.mapFromScene(QPointF(x, y))
    check("dot location is inside the canvas", view.viewport().rect().contains(point))
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=point)


def run_detector(start=None):
    (start or train.host.run)(train.builtin)
    check("the detector finishes", wait_for(lambda: win.tissue_job is None and not win.jobs.busy(), 180))
    return win.shown_run(slide)


app = QApplication.instance() or QApplication([])
theme.apply(app)
win = MainWindow()
win.resize(1500, 950)
win.show()
QTest.qWaitForWindowExposed(win)
view, label, train = win.viewer, win.tools.annotate, win.tools.ai
view.animate = False
slide = next(s for folder in DATABASE for s in folder_slides(folder) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(slide)
QTest.qWait(400)
cx, cy = slide.width / 2, slide.height / 2
view._set_view(2.0, QPointF(cx, cy))

# Start on an empty slide and place a dot before defining any classes.
tool("Cell point")
check("the point tool opens Label with nothing in the cell list",
      win.tools.tabs.currentWidget() is label and label.cells.topLevelItemCount() == 0)
click_slide(cx - 36, cy)
cs = win.cell_set(slide)
check("with no class, a click places nothing", cs is None or not len(cs))
win.add_detected_cells(slide, np.array([cx - 36]), np.array([cy]), np.array([1.0])); QTest.qWait(300)
cs = win.cell_set(slide)
check("a detected dot gets a class of its run, listed like any other",
      len(cs) == 1 and len(cs.classes) == 1 and cs.data["cls"][0] == 0 and label.cells.topLevelItemCount() == 1)
win.remove_cells(); QTest.qWait(100)          # (start again with a dot that has no class)
cs = win._empty_cell_set(slide)
win.annotation_doc(slide).push_step("add unassigned dot", cs.add_cell(cx - 36, cy)); QTest.qWait(300)
check("unassigned dots participate in hit-testing and the zoomed-out view",
      cs.pick(cs.data["x"][0], cs.data["y"][0], 2) == 0 and cs.count_image()[:, :, 3].any())
if view.gpu_active():
    check("a new unassigned dot uses the dedicated GPU palette slot",
          np.allclose(view.gpu.cell_colors[cells.UNASSIGNED][:3], cells.rgb(cells.UNASSIGNED_COLOR), atol=.001))

# Pick a real class, then go back to Unassigned with real classes present.
new_class("Tumor")
new_class("Stroma")
check("creating a class makes its row active", label.current_class() == 1)
click_class(0)
click_class(1, 3)
check("toggling visibility keeps the selected painting class", label.current_class() == 0 and not cs.classes[1][2])
click_class(1, 3)
click_slide(cx, cy)
check("the active class is applied at placement", cs.data["cls"][1] == 0 and cs.data["flags"][1] & cells.EDITED)
click_class(cells.UNASSIGNED)
click_slide(cx + 36, cy)
check("Unassigned remains an explicit choice with real classes present",
      len(cs) == 3 and cs.data["cls"][2] == cells.UNASSIGNED and label.current_class() is None)
click_class(1)
win.tools.tabs.setCurrentWidget(train)
check("with no model open, there is no Run section", train.model is None and not train.run_btn.isVisible()
      and not train.detail_box.isVisible() and not train.det_dist.isVisible())
check("the bundled detector is ready", nuclei.available(nuclei.DEFAULT) is not None)

# Train-tab results appear immediately in Label even with a real class active.
run = run_detector()
found = run["summary"]["classes"][0]["count"]
detected_rows = np.arange(3, len(cs))
check("whole-slide detection saves its run and adds editable dots immediately",
      run["kind"] == "nuclei" and found > 300 and len(detected_rows) > 300 and view.cells is cs)
check("detection ignores the active class and preserves earlier labels",
      (cs.data["cls"][detected_rows] == cs.class_of_run(run["id"])).all() and cs.data["cls"][1] == 0
      and label.current_class() == 1)
check("only the editable dots are visible by default", view.cells_shown and not view.result_shown)
check("the Train tab tells the user where the new dots went", "new class" in train.use_status.toolTip())

# The brush assigns both kinds of dots using the same selection. Real Qt undo restores Unassigned.
tool("Brush labeler")
QTest.qWait(100)
check("the brush keeps the active class when it opens Label", label.current_class() == 1)
click_slide(cx - 36, cy)
check("the brush labels a manually placed dot", cs.data["cls"][0] == 1)
targets = cs.data[detected_rows]
distance = (targets["x"] - cx)**2 + (targets["y"] - (cy + 90))**2
target = int(detected_rows[np.argmin(distance)])
click_slide(float(cs.data["x"][target]), float(cs.data["y"][target]))
check("the same brush labels a detected dot", cs.data["cls"][target] == 1)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier)
check("undo returns the painted detector dot to its run's class", cs.data["cls"][target] == cs.class_of_run(run["id"]))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
check("redo restores its class", cs.data["cls"][target] == 1)
# One stroke of overlapping segments: dots under the joins sit in two segment edits; one undo restores all.
before = cs.data.copy()
sx, sy = float(cs.data["x"][target]), float(cs.data["y"][target])
win._start_cell_brush()
for ax, bx in ((sx - 120, sx), (sx - 20, sx + 120)):
    win._paint_cells(ax, sy, bx, sy, 40.0)
win._finish_cell_brush()
painted = np.flatnonzero((cs.data["cls"] != before["cls"]) | (cs.data["flags"] != before["flags"]))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier)
check("undoing a stroke of overlapping segments restores every dot it painted",
      len(painted) > 1 and np.array_equal(cs.data, before))
points, names = phenotype.human_labels(cs)
check("phenotype training sees both sources after labeling and skips unassigned dots",
      set(names) == {"Tumor", "Stroma"} and len(points) < len(cs) and
      all((points == [cs.data["x"][i], cs.data["y"][i]]).all(axis=1).any() for i in (0, 1, target)))

# Raw results remain available for inspection. The raw overlay and editable dots stay separate.
win.tools.tabs.setCurrentWidget(win.tools.results)
win.review.select_run(run["id"])
check("Review can still show the original detection overlay", view.result_shown and not view.cells_shown)
QTest.mouseClick(win.tools.results.convert_btn, Qt.LeftButton)
check("adding the same Review result twice preserves the cells and their labels",
      len(cs) == 3 + len(detected_rows) and cs.data["cls"][target] == 1 and view.cells_shown and not view.result_shown)

# The same detector can be run again or applied to a view without relabeling earlier dots.
win.tools.tabs.setCurrentWidget(train)
n, before = len(cs), cs.data.copy()
rerun = run_detector()
check("running again adds a run of its own and leaves previous labels and rows intact",
      rerun["id"] != run["id"] and len(cs) > n and np.array_equal(cs.data[:n], before)
      and cs.class_of_run(rerun["id"]) is not None and cs.data["cls"][target] == 1)
n = len(cs)
field = run_detector(train.host.run_field_of_view)
detail = (field["id"] != rerun["id"], bool(field["record"].get("region")), bool(field["record"].get("editable_nuclei")),
          int(cs.data["cls"][target]), len(cs) - n, cs.class_of_run(field["id"]), np.unique(cs.data["cls"][n:]).tolist())
check(f"field-of-view runs add a class of their own too {detail}",
      field["record"].get("region") and field["record"].get("editable_nuclei") and cs.data["cls"][target] == 1
      and (cs.data["cls"][n:] == cs.class_of_run(field["id"])).all())


# Inside an annotation layer's shapes only (a triangle: its box holds more than it does).
doc = win.annotation_doc(slide)
layer = doc.new_layer()
doc.layers.append(layer)
corners = [(cx - 500, cy - 500), (cx + 500, cy - 500), (cx - 500, cy + 500)]
layer.annos.append(anno.Annotation(anno.polygon(corners), "polygon"))
layer.changed(); doc.changed(layer); QTest.qWait(150)
check("a layer with shapes is offered", layer.name in train.host.run_layers())
inside = run_detector(lambda m: train.host.run_layer(m, layer.name))
kept = win.run_store.objects(inside["id"])
check("a layer run keeps only the nuclei inside its shapes",
      inside["record"]["layer"] == layer.name and len(kept["cx"])
      and ((kept["cx"] - (cx - 500)) + (kept["cy"] - (cy - 500)) <= 1001).all())

train.host.run(train.builtin)
check("a new run can be stopped", wait_for(lambda: win.tissue_job is not None))
before_stop = len(cs)
win.jobs.cancel(win.jobs.jobs[-1])
check("stopping a run leaves existing dots alone",
      wait_for(lambda: win.tissue_job is None, 180) and len(cs) == before_stop
      and win.run_store.all()[0]["status"] == "cancelled")

# Analyze… > Find tissue: an area run with one class, that can become a layer.
next(e for e in win.analyses([slide]) if e["key"] == "tissue")["go"]()
check("Find tissue runs as a job", wait_for(lambda: win.jobs.jobs[-1].ended and win.tissue_job is None, 120))
tissue_run = win.shown_run(slide)
check("... its result is an area run called Tissue, shown on the slide", tissue_run["title"] == "Tissue"
      and tissue_run["kind"] == "area" and tissue_run["status"] == "done" and tissue_run["summary"]["total"] > 0
      and win.overlay_buttons["tissue"].isChecked())
box = win.annotation_doc(slide)
layers_before = len(box.layers)
win.review.make_layers(tissue_run, [0])
check("... and can be made a layer", len(box.layers) == layers_before + 1 and bool(box.layers[-1].annos))
win.undo(); QTest.qWait(100)

# Analyze… > Find nuclei: finer, inside the view, from the dialog; the choice is kept.
from workbench import pickers  # noqa: E402
find = next(e for e in win.analyses([slide]) if e["key"] == "nuclei")
check("Analyze… offers Find nuclei, which asks for its settings", find["asks"] and find["why"] is None)
view._set_view(2.0, QPointF(cx, cy)); QTest.qWait(250)
seen = []


def answer(dlg):
    seen.append([dlg.scope.itemData(i) for i in range(dlg.scope.count())])
    dlg.scope.setCurrentIndex(dlg.scope.findData("view"))
    dlg.detail.setCurrentIndex(dlg.detail.findData(nuclei.USER_MPP))
    return True


pickers.FindNucleiDialog.exec = answer
jobs_before = len(win.jobs.jobs)
find["go"]()
check("the dialog offers the slide, the view and the layer", seen == [["slide", "view", f"layer:{layer.name}"]])
check("it queues one job, which finishes", len(win.jobs.jobs) == jobs_before + 1
      and wait_for(lambda: win.jobs.jobs[-1].ended and win.tissue_job is None, 180))
fine = win.shown_run(slide)
check("Fine is what the run used, and what comes next time", fine["record"]["mpp"] == 0.35 and fine["record"].get("region")
      and train.host.detector_model()["mpp"] == 0.35)
area = fine["record"]["region"]
source = lambda um: (train.host._nucleus_source(slide, area, {"nucleus_mpp": um}) or {}).get("id")
check("phenotyping reuses only a detection of its own detail", source(0.35) == fine["id"]
      and source(0.5) not in (None, fine["id"]))
m = train.builtin; m.update(mpp=0.5); train.host.keep_detector_settings(m)

# The least distance between detections.
rng = np.random.default_rng(3)
px, py, ps = rng.uniform(0, 300, 1500), rng.uniform(0, 300, 1500), rng.uniform(.7, 1, 1500)
kept, slow = nuclei.spread(px, py, ps, 8.0), np.zeros(1500, bool)
for i in np.argsort(-ps):                               # the plain way: the likeliest first
    slow[i] = not (slow & (np.hypot(px - px[i], py - py[i]) < 8.0)).any()
check("thinning keeps the likelier of two close nuclei, as going through them one by one does",
      np.array_equal(kept, slow) and 100 < kept.sum() < 1500 and nuclei.spread(px, py, ps, 0).all())
m = train.builtin; m.update(min_dist=15.0); train.host.keep_detector_settings(m)
check("Min. distance is kept for next time", train.host.detector_model()["min_dist"] == 15)
thinned = run_detector()
objs = win.run_store.objects(thinned["id"])
um = np.column_stack((objs["cx"], objs["cy"])).astype(float) * slide.mpp
from scipy.spatial import cKDTree  # noqa: E402
check("a run keeps nuclei that far apart and records the distance",
      thinned["record"]["detector"]["min_dist"] == 15 and 0 < len(um) < found
      and cKDTree(um).query(um, k=2)[0][:, 1].min() >= 14.99)
m = train.builtin; m.update(min_dist=0.0); train.host.keep_detector_settings(m)
check("0 is kept as Off", train.host.detector_model()["min_dist"] == 0)

# Verify stored rows and migration of a legacy detector bucket.
win.save_annotations()
win._store.flush()
saved = win.cell_store.latest(win._cell_key(slide), slide.mpp)
check("saving preserves the unassigned count and both user classes",
      saved.classes == cs.classes and np.array_equal(saved.class_counts(include_unassigned=True),
                                                      cs.class_counts(include_unassigned=True)))
legacy = cells.CellSet.from_points("legacy-workflow-test", 128, 128, [12, 22, 34], [12, 22, 34], [0, 1, 2], [1]*3,
                                   classes=[["Before", "#ffffff"], ["Nucleus (run 99)", "#4fc3c8"], ["After", "#000000"]])
win.cell_store.save(legacy)
win._store.flush()
legacy = win.cell_store.latest("legacy-workflow-test")
check("legacy detector buckets become Unassigned while real class assignments are kept",
      [c[0] for c in legacy.classes] == ["Before", "After"] and list(legacy.data["cls"]) == [0, cells.UNASSIGNED, 1])
win.cell_store.save(legacy)
win._store.flush()
check("a converted legacy set round-trips", not win.cell_store.latest("legacy-workflow-test").classes_dirty)

win.tools.tabs.setCurrentWidget(label)
view._set_view(1.1, QPointF(cx, cy))
QTest.qWait(350)
if len(sys.argv) > 2:
    output = Path(sys.argv[2]).resolve()
    if output.is_dir():
        output = output / "nuclei_workflow.png"
    win.grab().save(str(output))
win.close()
print("Nucleus-dot workflow passed", flush=True)
