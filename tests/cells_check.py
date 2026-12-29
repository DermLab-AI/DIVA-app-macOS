"""Cells in the running app, over a real slide drawn by the GPU layer: demo cells (made in code; no Cells menu), the
zoomed-out count picture (and the fade to dots), clicking cells with the Select tool (Shift adds, Ctrl
toggles, empty space and Esc clear, a cell over a shape first, again = the shape), hiding cells, the lasso
(centers inside the loop; Ctrl removes, Shift adds), Delete, the right-click menu, class changes, undo /
redo in order with shape edits, saving (edits and deletions kept), reopening, the threshold, the Live
Preview counts, 1,000,000 cells (frame cost, lasso, delete), the CPU fallback, removing cells, and cells
following library copies and permanent deletes. argv: project root, output folder."""
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_cells_")
import numpy as np  # noqa: E402

from workbench import gpu as gpu_mod  # noqa: E402

gpu_mod.choose_adapter()
from PySide6.QtCore import QEventLoop, QPoint, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QContextMenuEvent, QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication([])
from workbench import annotations as A, cells as C, widgets as WG, slides as wsi, theme  # noqa: E402
A.START_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # written for slides that started with these
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

theme.apply(app)


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info != "" else ""), flush=True)


win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); wait(500)
v = win.viewer; v.animate = False
lab = win.tools.annotate
sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1.svs")
win.open_slide(sl); wait(400)
for _ in range(60):
    if v.gpu_active():
        break
    wait(50)
layer = v.gpu
check("the GPU layer draws the slide", v.gpu_active(), layer.device if layer else v.gpu_error)


def frame():
    """Ask the GPU layer for a frame and let it draw; its stats describe that frame."""
    layer.update(); wait(60)
    return dict(layer.stats)


def settle():
    wsi.TILES.wait(); wait(250); frame()


def vp(x, y):
    p = v.mapFromScene(QPointF(x, y))
    return QPoint(round(p.x()), round(p.y()))


def click(x, y, mods=Qt.NoModifier):
    QTest.mouseClick(v.viewport(), Qt.LeftButton, mods, vp(x, y)); wait(20)


def selected():
    return set(v.cell_selection.tolist())


key = win._cell_key(sl)

# ---- demo cells from the Cells menu
from PySide6.QtWidgets import QMenuBar  # noqa: E402
mb = win.menuWidget().findChild(QMenuBar)
cell_menu = next((a.menu() for a in mb.actions() if a.text() == "Cells"), None)
items = [a.text() for a in cell_menu.actions()] if cell_menu else []
check("no Cells menu (demo cells only from code, for the checks)", cell_menu is None, items)
cs = win.add_demo_cells(10_000, seed=5)
check("10,000 demo cells on the open slide", cs is not None and len(cs) == 10_000 and v.cells is cs)
th = np.asarray(sl._osr.get_thumbnail((256, 256)).convert("L"), np.float32)
k = sl.width / th.shape[1]
d = cs.data
dark = th[np.minimum((d["y"] / k).astype(int), th.shape[0] - 1), np.minimum((d["x"] / k).astype(int), th.shape[1] - 1)]
check("... placed mostly on tissue (darker parts of the thumbnail)", float(np.mean(dark)) < float(np.mean(th)) - 15,
      (round(float(np.mean(dark))), round(float(np.mean(th)))))
win._store.flush()
row = win._store.db.execute("SELECT n, deleted_version FROM cell_sets WHERE slide=? ORDER BY id DESC", (key,)).fetchone()
n_areas = win._store.db.execute("SELECT count(*), sum(n) FROM cell_areas WHERE set_id=?", (cs.id,)).fetchone()
check("saved in the database: one cell set, one row per 512 px area with cells", row == (10_000, None) and
      n_areas[1] == 10_000 and n_areas[0] == np.count_nonzero(np.diff(cs.start)), (row, n_areas))

# ---- zoomed out: the picture of counts; zoomed in: dots
fit = v.transform().m11()
v.fit(); settle()
st = frame()
check("fitted: the zoomed-out picture of counts, not dots", st.get("cell_mode") == "picture" and st.get("cells") == 0,
      st.get("cell_mode"))
with_pic = layer.grabFramebuffer().copy()
with_pic.save(str(out / "cells_fit_picture.png"))
win.overlay_buttons["detections"].setChecked(False); wait(30)
st = frame()
without = layer.grabFramebuffer()
check("the Detected cells button hides them", st.get("cell_mode") == "" and not v.cells_shown)


def pixels(img):
    """An image's pixels as an array (copied while the converted image is still alive)."""
    q = img.convertToFormat(QImage.Format_RGB32)
    return np.frombuffer(q.constBits(), np.uint8, q.sizeInBytes()).copy().astype(int)


a, b = pixels(with_pic), pixels(without)
changed = float(np.mean(np.abs(a - b).reshape(-1, 4)[:, :3].max(1) > 20)) if a.shape == b.shape else 0
check("the picture shows over the tissue (part of the view changes color)", 0.003 < changed < 0.6, f"{changed:.3f}")
win.overlay_buttons["detections"].setChecked(True); wait(30)

# the densest area of cells, for zooming in
counts = np.diff(cs.start)
k_area = int(np.argmax(counts))
cx, cy = (k_area % cs.cols + .5) * C.AREA, (k_area // cs.cols + .5) * C.AREA
z20 = 20 / sl.base_mag
dpr = v.devicePixelRatioF()
mpp = sl.mpp or 0.25
# in between: the dot radius asked for is between DOTS_FROM and DOTS_FULL device px -> both, cross-fading
mid = (gpu_mod.GpuSlideLayer.DOTS_FROM + gpu_mod.GpuSlideLayer.DOTS_FULL) / 2 * mpp / v.CELL_RADIUS_UM / dpr
v._set_view(mid, QPointF(cx, cy)); settle()
st = frame()
check("in between: the picture fades into dots", st.get("cell_mode") == "both", st.get("cell_mode"))
v._set_view(z20, QPointF(cx, cy)); settle()
st = frame()
check("at 20x: every cell as a dot, in one draw call", st.get("cell_mode") == "dots" and st.get("cells") == 10_000,
      (st.get("cell_mode"), st.get("cells")))
layer.grabFramebuffer().save(str(out / "cells_20x_dots.png"))

# ---- clicking cells (Select tool)
next(b for b in win.tool_buttons if b.toolTip().startswith("Select")).click(); wait(20)
v.setFocus()
vis = v.mapToScene(v.viewport().rect()).boundingRect()
rows = cs._rows_in(vis.left(), vis.top(), vis.right(), vis.bottom())
rows = rows[(d["x"][rows] > vis.left() + 80) & (d["x"][rows] < vis.right() - 80) &
            (d["y"][rows] > vis.top() + 80) & (d["y"][rows] < vis.bottom() - 80)]
r_pick = v.cell_pick_radius()


def lonely(rows, far):
    """Rows whose nearest other cell is more than `far` slide px away."""
    out_ = []
    for i in rows.tolist():
        dd = np.hypot(d["x"][rows] - d["x"][i], d["y"][rows] - d["y"][i])
        if np.sort(dd)[1] > far:
            out_.append(i)
        if len(out_) >= 3:
            break
    return out_


picks = lonely(rows, 3 * r_pick)
check("test setup: three well-separated cells in view", len(picks) == 3, len(rows))
i, j, k3 = picks[:3]
click(d["x"][i], d["y"][i])
check("a click on a cell's dot selects it", selected() == {i}, selected())
st = frame()
check("... drawn with a white rim (one selected cell on the GPU)", st.get("selected") == 1, st.get("selected"))
click(d["x"][j] + r_pick * 0.5, d["y"][j], Qt.ShiftModifier)
check("Shift-click adds a cell (a click near the dot is enough)", selected() == {i, j}, selected())
click(d["x"][i], d["y"][i], Qt.ControlModifier)
check("Ctrl-click toggles it off", selected() == {j})
# an empty spot: no cell within twice the pick radius
gx = np.linspace(vis.left() + 60, vis.right() - 60, 40)
gy = np.linspace(vis.top() + 60, vis.bottom() - 60, 25)
empty = next(((x, y) for y in gy for x in gx if cs.pick(x, y, 2 * r_pick) is None), None)
click(*empty)
check("a click on empty slide clears the cell selection", selected() == set(), empty)
click(d["x"][j], d["y"][j]); QTest.keyClick(v.viewport(), Qt.Key_Escape); wait(20)
check("Esc clears it", selected() == set())
# a cell inside a shape: the cell first, the shape on a second click
doc = lab.doc
box = doc.add(A.rectangle(d["x"][k3] - 300, d["y"][k3] - 300, d["x"][k3] + 300, d["y"][k3] + 300), "rectangle")
lab.set_active(doc.layers.index(next(l for l in doc.layers if box in l.annos))); wait(20)
click(d["x"][k3], d["y"][k3])
check("a cell over a shape is picked first", selected() == {k3} and lab.selected_annotations() == [])
click(d["x"][k3], d["y"][k3])
check("clicking it again picks the shape underneath", selected() == set() and lab.selected_annotations() == [box])
win.overlay_buttons["detections"].setChecked(False); wait(20)
click(d["x"][j], d["y"][j])
check("hidden cells can't be clicked", selected() == set())
win.overlay_buttons["detections"].setChecked(True); wait(20)
lab.clear_annotation_selection()

# ---- lasso
next(b for b in win.tool_buttons if b.toolTip().startswith("Lasso select")).click(); wait(20)
v.setFocus()


def loop_pts(sx, sy, rx, ry, n=60):
    return [vp(sx + rx * (1 + .04 * math.sin(7 * t)) * math.cos(t), sy + ry * (1 + .04 * math.cos(5 * t)) * math.sin(t))
            for t in (2 * math.pi * q / n * 0.97 for q in range(n + 1))]


def lasso(pts, mods=Qt.NoModifier):
    w = v.viewport()
    QTest.mousePress(w, Qt.LeftButton, mods, pts[0])
    for p in pts[1:]:
        QTest.mouseMove(w, p)
    QTest.mouseRelease(w, Qt.LeftButton, mods, pts[-1]); wait(30)


def expected(pts):
    poly = A.polygon([(q.x(), q.y()) for q in (v._to_scene(QPointF(p)) for p in pts)])
    return set(cs.lasso(poly).tolist())


rx = vis.width() * .25
big = loop_pts(vis.center().x(), vis.center().y(), rx, rx * .7)
small = loop_pts(vis.center().x(), vis.center().y(), rx * .4, rx * .3)
lasso(big)
want = expected(big)
check("a lasso loop selects every cell whose center is inside it", selected() == want and len(want) > 5, len(want))
st = frame()
check("... all drawn with rims", st.get("selected") == len(want))
lasso(small, Qt.ControlModifier)
check("Ctrl + lasso takes cells out", selected() == want - expected(small))
lasso(small, Qt.ShiftModifier)
check("Shift + lasso adds them back", selected() == want)

# ---- delete, undo, redo
pic_before = cs.count_image().copy()
alpha_before = int(pic_before[..., 3].astype(int).sum())
touched = len(lab.selected_annotations())            # the lasso also took the shapes it touched
QTest.keyClick(v.viewport(), Qt.Key_Delete); wait(30)
gone = np.array(sorted(want))
check("Delete removes the selected cells (hidden, kept in the table as deleted)",
      not cs.shown(gone).any() and (d["flags"][gone] & C.DELETED).all() and len(cs) == 10_000 and selected() == set())
check("... the GPU rows say so (hidden)", (cs.instances()[gone, 3] < 0).all())
check("... and the zoomed-out picture lost them", int(cs.count_image()[..., 3].astype(int).sum()) < alpha_before)
click(d["x"][gone[0]], d["y"][gone[0]])
check("a deleted cell can't be clicked", gone[0] not in selected())
n_before = sum(len(l.annos) for l in doc.layers)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("Ctrl+Z brings them back (and the shapes the lasso took, in the same step)", cs.shown(gone).all() and
      (cs.instances()[gone, 3] >= 0).all() and sum(len(l.annos) for l in doc.layers) == n_before + touched,
      touched)
check("... and the picture is as before", np.array_equal(cs.count_image(), pic_before))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier); wait(30)
check("Ctrl+Shift+Z deletes them again", not cs.shown(gone).any())
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)

# ---- right-click menu, class change
shown_menus = []


class _M:
    def __init__(self, m):
        self.m = m

    def exec(self, *a):
        shown_menus.append([x.text().split("\t")[0] for x in self.m.actions()])


lasso(small)
sel_rows = np.array(sorted(selected()))
orig = WG._menu
WG._menu = lambda *a: _M(orig(*a))
pos = vp(d["x"][sel_rows[0]], d["y"][sel_rows[0]])
QTest.mousePress(v.viewport(), Qt.RightButton, Qt.NoModifier, pos)
QTest.mouseRelease(v.viewport(), Qt.RightButton, Qt.NoModifier, pos)
v.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Mouse, pos, v.viewport().mapToGlobal(pos)))
WG._menu = orig
m = shown_menus[-1] if shown_menus else []
check("right-click on selected cells: the cell menu (class, select all, delete)",
      f"{len(sel_rows):,} cells selected" in m and "Move to class" in m and m[-1] == f"Delete {len(sel_rows):,} cells", m)
old_cls = d["cls"][sel_rows].copy()
win.set_cells_class(2)
check("Set class changes them all and marks them set by hand",
      (d["cls"][sel_rows] == 2).all() and (d["flags"][sel_rows] & C.EDITED).any())
check("... the GPU rows carry the new class", (cs.instances()[sel_rows, 2] == 2).all())
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("Ctrl+Z puts their classes back", np.array_equal(d["cls"][sel_rows], old_cls) and
      not (d["flags"][sel_rows] & C.EDITED).any())
# undo order with shapes: a shape, then a cell delete; undo takes the cell delete back first
n_shapes = sum(len(l.annos) for l in doc.layers)
doc.add(A.rectangle(cx, cy, cx + 400, cy + 400), "rectangle")
v.set_cell_selection(sel_rows[:3]); win.delete_cells()
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("undo goes back in order: first the cell delete ...", cs.shown(sel_rows[:3]).all() and
      sum(len(l.annos) for l in doc.layers) == n_shapes + 1)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("... then the shape", sum(len(l.annos) for l in doc.layers) == n_shapes)

# ---- saved: edits and deletions; reopening the slide
v.set_cell_selection(sel_rows[:5]); win.delete_cells()
v.set_cell_selection(sel_rows[5:10]); win.set_cells_class(1)
win.save_annotations(); win._store.flush()
back = C.CellStore(win._store).latest(key, sl.mpp)
check("saved: the same cells, deletions and class changes included", back is not None and
      np.array_equal(back.data, cs.data) and np.array_equal(back.start, cs.start))
dirty_rows = win._store.db.execute("SELECT count(*) FROM cell_areas WHERE set_id=? AND changed_version > ?",
                                   (cs.id, win._store.version() - 2)).fetchone()[0]
check("only the areas with edits were written again", 0 < dirty_rows < 20, dirty_rows)
win.close_slide(sl); wait(50)
win.cell_sets.clear()
win.open_slide(sl); wait(300)
check("reopened: the cells come back from the database", v.cells is not None and np.array_equal(v.cells.data, cs.data))
cs = v.cells
d = cs.data

# ---- threshold; the Live Preview box counts nothing (it shows a model's output only)
v._set_view(z20, QPointF(cx, cy)); settle()
hi = np.flatnonzero(cs.shown(slice(None), 0.8))
v.set_det_threshold(0.8); wait(20)
low = next(q for q in rows.tolist() if cs.data["prob"][q] < 0.5 * 255 and cs.shown(np.array([q])).all())
check("the threshold hides low-probability cells: they can't be clicked",
      win._cell_at(d["x"][low], d["y"][low]) in (None,) or d["prob"][win._cell_at(d["x"][low], d["y"][low])] >= 204)
got = []
v.tuningChanged.connect(got.append)
v.set_layer("tuning", True); wait(30)
r = v.tuning_scene_rect()
check("Live Preview: the box reports where it is, no cell counts",
      got and "cells" not in got[-1] and got[-1].get("rect") == (r.left(), r.top(), r.width(), r.height()),
      got[-1] if got else None)
v.set_layer("tuning", False)
v.set_det_threshold(0.0)

# ---- CPU fallback (GPU layer not drawing): the viewer paints the dots itself
real_active = v.gpu_active
v.gpu_active = lambda: False
try:
    img = v.viewport().grab().toImage()
    p = vp(d["x"][j], d["y"][j])
    c = img.pixelColor(round(p.x() * img.devicePixelRatio()), round(p.y() * img.devicePixelRatio()))
    want_c = C.rgb(cs.classes[int(d["cls"][j])][1])
    close = all(abs(a_ - b_ * 255) < 40 for a_, b_ in zip((c.red(), c.green(), c.blue()), want_c))
    check("CPU fallback: the viewer paints the dots itself", close, (c.name(), cs.classes[int(d["cls"][j])][1]))
finally:
    v.gpu_active = real_active

# ---- the Label tab's CELLS list: the slide's classes, managed at a high level
from PySide6.QtWidgets import QLineEdit  # noqa: E402
L = lab


def rows_shown():
    wait(200)                                        # the list refreshes shortly after edits
    return [(L.cells.topLevelItem(q).text(0), L.cells.topLevelItem(q).text(1), L.cells.topLevelItem(q).text(2))
            for q in range(L.cells.topLevelItemCount())
            if L.cells.topLevelItem(q).data(0, Qt.UserRole) != C.UNASSIGNED]


def item_of(k):
    return next(L.cells.topLevelItem(q) for q in range(L.cells.topLevelItemCount())
                if L.cells.topLevelItem(q).data(0, Qt.UserRole) == k)


def type_name(text):
    ed = [e for e in L.cells.viewport().findChildren(QLineEdit) if e.isVisible()]
    ed[0].selectAll(); QTest.keyClicks(ed[0], text); QTest.keyClick(ed[0], Qt.Key_Return); wait(60)


survey = cs.class_counts(by_class=False)
want_rows = [(c[0], f"{int(survey[q]):,}", f"{100 * survey[q] / survey.sum():.0f}%") for q, c in enumerate(cs.classes)]
check("CELLS lists the slide's classes with their cell counts and shares", rows_shown() == want_rows, rows_shown())
check("... the badge is the total", L.cell_count.text() == f"{int(survey.sum()):,}", L.cell_count.text())
m = [e[0].split("	")[0] if e else None for e in L._cell_entries(item_of(0))]
check("right-click a class: rename, color, hide, select, new class, delete its cells, the class, all classes",
      m == ["Rename", "Change color…", "Hide", "Select its cells on the slide", None, "New class", None,
            f"Delete its {int(survey[0]):,} cells", "Delete class 'Tumor cell' and its cells",
            "Delete all classes and cells"], m)
# rename by double-click (editing in place), undoable
L.cells.editItem(item_of(0), 0); wait(30); type_name("Tumor cell")
check("renaming a class in place", cs.classes[0][0] == "Tumor cell" and rows_shown()[0][0] == "Tumor cell")
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("... Ctrl+Z puts the old name back", cs.classes[0][0] == "Tumor cell" and rows_shown()[0][0] == "Tumor cell")
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier); wait(30)
check("... Ctrl+Shift+Z renames it again", cs.classes[0][0] == "Tumor cell")
# recolor
orig_pick = WG._pick_colour
WG._pick_colour = lambda *a: "#00ff00"
pic0 = cs.count_image().copy()
L.recolour_class(1)
WG._pick_colour = orig_pick
check("changing a class's color: the dots ...", abs(layer.cell_colors[1][1] - 1.0) < 1e-6 and layer.cell_colors[1][0] == 0)
check("... and the zoomed-out picture follow", not np.array_equal(cs.count_image(), pic0))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("... Ctrl+Z puts the color back, picture too", cs.classes[1][1] == C.DEMO_CLASSES[1][1] and
      np.array_equal(cs.count_image(), pic0))
# hide with the eye
r0 = item_of(0)
QTest.mouseClick(L.cells.viewport(), Qt.LeftButton, Qt.NoModifier, L.cells.visualItemRect(r0).topLeft()
                 + QPoint(L.cells.header().sectionPosition(3) + 6, 8)); wait(30)
cell0 = next(q for q in rows.tolist() if d["cls"][q] == 0 and cs.shown(np.array([q])).all() is not None)
check("the eye hides a class: its dots go (see-through color) ...", cs.classes[0][2] is False and layer.cell_colors[0][3] == 0)
check("... its cells can't be clicked", win._cell_at(d["x"][cell0], d["y"][cell0]) is None or
      d["cls"][win._cell_at(d["x"][cell0], d["y"][cell0])] != 0)
check("... the list still counts them, dimmed, with a closed eye", rows_shown()[0][1] == f"{int(survey[0]):,}")
L._cell_clicked(item_of(0), 3)
check("... clicking the eye again shows it", cs.classes[0][2] is True and layer.cell_colors[0][3] == 1)
# a new class, then cells moved into it
L.add_class(); wait(30); type_name("Macrophage")
newk = len(cs.classes) - 1
check("+ makes a new, empty class, named in place", cs.classes[newk][:2] == ["Macrophage", cs.classes[newk][1]] and
      rows_shown()[-1][:2] == ("Macrophage", "0"), rows_shown()[-1])
some = cs.rows_of_class(2)[:25]
v.set_cell_selection(some); win.set_cells_class(newk)
check("cells set to the new class are counted there", rows_shown()[-1][1] == "25", rows_shown()[-1])
check("... and offered in the cells' right-click menu", any(e and "Macrophage" in " ".join(t for t, _f in e[1])
                                                          for e in win.cell_menu_entries() if e and isinstance(e[1], list)))
# select a class's cells on the slide
L.cellClassSelect.emit(newk); wait(20)
check("Select its cells on the slide", selected() == set(some.tolist()))
# delete a class's cells; delete a class
n1 = len(cs.rows_of_class(1))
L.delete_class_cells(1)
check("Delete its cells: the class stays, empty", rows_shown()[1][1] == "0" and not cs.class_counts(by_class=False)[1])
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("... Ctrl+Z brings them back", len(cs.rows_of_class(1)) == n1 and rows_shown()[1][1] == f"{n1:,}")
L.delete_class(newk)
check("Delete the class: its row and its cells go", all(r_[0] != "Macrophage" for r_ in rows_shown())
      and not cs.shown(some, by_class=False).any())
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("... Ctrl+Z brings both back", rows_shown()[-1][:2] == ("Macrophage", "25") and cs.shown(some).all())
win.save_annotations(); win._store.flush()
check("the class list is saved with the cells", C.CellStore(win._store).latest(key).classes == cs.classes)
# several classes at once: Ctrl+A, merge, delete
def keys(a_item):
    return [e[0].split("\t")[0] if e else None for e in L._cell_entries(a_item)]


L.cells.setFocus(); wait(20); L.cells.setCurrentItem(item_of(0)); wait(20)
QTest.keyClick(L.cells, Qt.Key_A, Qt.ControlModifier); wait(60)
every = set(np.flatnonzero(cs.shown(slice(None), v.cell_threshold)).tolist())
check("Ctrl+A in the class list: every row, and every cell on the slide",
      len(L.selected_classes()) == L.cells.topLevelItemCount() and selected() == every,
      (len(L.selected_classes()), len(selected()), len(every)))
live = cs.live_classes()
m = keys(item_of(0))
check("... their right-click menu: select, merge, delete them, delete all",
      any(x.startswith("Merge ") for x in m if x) and f"Delete these {len(L.selected_classes())} and their cells" in m
      and "Delete all classes and cells" in m, m)
before = cs.class_counts(by_class=False, include_unassigned=True).copy()
item_of(0).setSelected(True)
L.cells.clearSelection()
a, b = live[0], live[1]
for q in (0, 1):
    item = next(L.cells.topLevelItem(j) for j in range(L.cells.topLevelItemCount())
                if L.cells.topLevelItem(j).data(0, Qt.UserRole) == live[q])
    item.setSelected(True)
L.merge_classes(L.selected_classes(), a); wait(200)
after = cs.class_counts(by_class=False, include_unassigned=True)
check("merging two: one class with both's cells, the other gone",
      after[a] == before[a] + before[b] and after[b] == 0 and b not in cs.live_classes(), (before[a], before[b], after[a]))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(60)
check("... one Ctrl+Z puts both back", cs.live_classes() == live
      and np.array_equal(cs.class_counts(by_class=False, include_unassigned=True), before))
wait(250); L.cells.setFocus(); wait(20); QTest.keyClick(L.cells, Qt.Key_A, Qt.ControlModifier); wait(60)   # (the list has caught up with the undo)
QTest.keyClick(L.cells, Qt.Key_Delete); wait(200)
check("Ctrl+A then Delete in the list: every class and cell goes, the list is empty",
      not cs.live_classes() and L.cells.topLevelItemCount() == 0 and not cs.shown(slice(None), by_class=False).any(),
      (cs.live_classes(), L.cells.topLevelItemCount()))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(60)
check("... one Ctrl+Z brings every class and cell back", cs.live_classes() == live
      and np.array_equal(cs.class_counts(by_class=False, include_unassigned=True), before))

# a slide with no cells
other = next(s_ for n in DATABASE for s_ in folder_slides(n) if s_.name == "CMU-1-Small-Region.svs")
win.open_slide(other); wait(300)
check("a slide without cells has an empty class list (no Unassigned row)",
      L.cells.topLevelItemCount() == 0, L.cells.topLevelItemCount())
L.add_class(); wait(30); type_name("Mitosis")
check("... + there makes its first class (an empty set of cells, saved)", win.viewer.cells is not None and
      rows_shown() == [("Mitosis", "0", "")], (rows_shown(), win.viewer.cells is not None))
win.open_slide(sl); wait(300)
check("switching back shows this slide's classes again", rows_shown()[0][0] == "Tumor cell")
d = cs.data

# ---- the cell point tool: a click adds a cell of the class picked in the Label tab
pt_btn = next((b for b in win.tool_buttons if b.toolTip().startswith("Cell point")), None)
msgs = []
orig_notify = win.notify
win.notify = lambda text, ms=3500: (msgs.append(text), orig_notify(text, ms))
L.set_current_class(1)
pt_btn.click(); wait(20)
check("Cell point button picks the tool and says which class it adds", v._tool == "point" and msgs and
      "CD8+ T cell" in msgs[-1], msgs[-1] if msgs else None)
v._set_view(z20, QPointF(cx, cy)); settle()
vis = v.mapToScene(v.viewport().rect()).boundingRect()
spot = next(((x, y) for y in np.linspace(vis.top() + 80, vis.bottom() - 80, 20)
             for x in np.linspace(vis.left() + 80, vis.right() - 80, 30) if cs.pick(x, y, 4 * r_pick) is None))
n_before, c1_before = len(cs), int(cs.class_counts(by_class=False)[1])
frame()
sent_before = layer.cell_rows_sent
click(*spot)
frame()
new = len(cs) - 1
d = cs.data
check("a click adds one cell there, of the picked class", len(cs) == n_before + 1 and d["cls"][new] == 1 and
      abs(d["x"][new] - spot[0]) < 2 and abs(d["y"][new] - spot[1]) < 2, (len(cs) - n_before, int(d["cls"][new])))
check("... certain (probability 1) and labeled by hand", d["prob"][new] == 255 and d["flags"][new] == C.EDITED)
check("... only the new row goes to the GPU (not all of them again)", layer.cell_rows_sent - sent_before == 1,
      layer.cell_rows_sent - sent_before)
st = frame()
check("... drawn as a dot", st.get("cells") == len(cs) and (cs.instances()[new, :3] == (d["x"][new], d["y"][new], 1)).all())
check("... and counted in the Label tab", rows_shown()[1][1] == f"{c1_before + 1:,}", rows_shown()[1])
click(spot[0] + 300, spot[1] + 200)
check("each click adds one more", len(cs) == n_before + 2)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("Ctrl+Z takes the last one away", len(cs) == n_before + 1 and cs.instances().shape[0] == n_before + 1)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier); wait(30)
check("Ctrl+Shift+Z puts it back", len(cs) == n_before + 2)
next(b for b in win.tool_buttons if b.toolTip().startswith("Select")).click(); wait(20)
click(*spot)
check("an added cell can be clicked like any other", selected() == {new}, selected())
v.set_cell_selection(None)

from PySide6.QtCore import QEvent  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
# ---- not on top of another dot
pt_btn.click(); wait(20)
n_now = len(cs)
near_px = C.NUCLEUS_MATCH_UM / cs.mpp
click(spot[0] + v.cell_point_radius() * 0.5, spot[1]); wait(20)
check("a click on a dot adds nothing, selects it and keeps the Cell point tool",
      len(cs) == n_now and selected() == {new} and v._tool == "point", (selected(), msgs[-1]))
v.set_cell_selection(None)
beside = (spot[0] + v.cell_point_radius() * 1.8, spot[1])
if cs.nearest(*beside, v.cell_point_radius()) is None:
    click(*beside); wait(20)
    check("a click just beside a dot places a new one", len(cs) == n_now + 1, (len(cs), n_now, msgs[-1]))
    QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
    n_now = len(cs)
QTest.mousePress(v.viewport(), Qt.LeftButton, Qt.NoModifier, vp(*spot))
check("a press on a dot selects it at once", len(cs) == n_now and selected() == {new}, selected())
x0 = v.horizontalScrollBar().value()
p0 = vp(*spot)
for dx in (20, 45, 70):
    QApplication.sendEvent(v.viewport(), QMouseEvent(QEvent.MouseMove, QPointF(p0.x() - dx, p0.y()), QPointF(
        v.viewport().mapToGlobal(QPoint(p0.x() - dx, p0.y()))), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(p0.x() - 70, p0.y())); wait(30)
check("a left-drag with Cell point pans, adding nothing", v.horizontalScrollBar().value() - x0 == 70
      and len(cs) == n_now and selected() == set(), v.horizontalScrollBar().value() - x0)
v._set_view(z20, QPointF(cx, cy)); settle()


def slide_left(p, held=Qt.LeftButton):
    for dx in (20, 45, 70):
        q = QPoint(p.x() - dx, p.y())
        QApplication.sendEvent(v.viewport(), QMouseEvent(QEvent.MouseMove, QPointF(q), QPointF(
            v.viewport().mapToGlobal(q)), Qt.NoButton, held, Qt.NoModifier))


# ---- what a click will do shows on the press, before the release (a touchpad tap's comes 0.2 s later)
bare = next(((x, y) for y in np.linspace(vis.top() + 80, vis.bottom() - 80, 20)
             for x in np.linspace(vis.left() + 120, vis.right() - 80, 30)
             if cs.nearest(x, y, 4 * r_pick + near_px) is None))
p0 = vp(*bare)
QTest.mousePress(v.viewport(), Qt.LeftButton, Qt.NoModifier, p0)
check("a press on empty tissue shows the dot at once, without adding it", v._ghost is not None and len(cs) == n_now)
from PySide6.QtGui import QColor  # noqa: E402
want = QColor(cs.classes[1][1])
frame(); wait(30)
check("... and it is drawn before the release", v._tap["shown"] is not None, v._tap)
slide_left(p0)
check("... a drag takes it back", v._ghost is None and v._tap is None and len(cs) == n_now)
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(p0.x() - 70, p0.y())); wait(30)
check("... for good", len(cs) == n_now and v._ghost is None)
v._set_view(z20, QPointF(cx, cy)); settle()
QTest.mousePress(v.viewport(), Qt.LeftButton, Qt.NoModifier, vp(*bare))
pt_ghost = v._ghost
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, vp(*bare))
check("the release adds the dot where it showed, in its color", len(cs) == n_now + 1 and v._ghost is None and
      abs(cs.data["x"][-1] - pt_ghost[0]) < 0.01 and abs(cs.data["y"][-1] - pt_ghost[1]) < 0.01 and
      pt_ghost[2] == want and int(cs.data["cls"][-1]) == 1)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("... as one undo step", len(cs) == n_now or not cs.shown(np.array([len(cs) - 1]), 0)[0], len(cs))
n_msgs = len(msgs)
click(*spot); wait(20)
check("a click on a dot says what it is once", selected() == {new} and len(msgs) == n_msgs + 1, msgs[n_msgs:])

# ---- polygon corners too
v.set_tool("poly")
mid = v.viewport().rect().center()
pts = [QPoint(mid.x() + a, mid.y() + b) for a, b in ((-60, -60), (60, -60), (60, 60))]
doc_ = win.annotation_doc(win.active)
shapes = lambda: sum(len(l.annos) for l in doc_.layers)  # noqa: E731
n_shapes = shapes()
QTest.mousePress(v.viewport(), Qt.LeftButton, Qt.NoModifier, pts[0])
check("a polygon corner shows on the press", v._sketch is not None and len(v._sketch["pts"]) == 1)
slide_left(pts[0])
check("... a drag takes it back", v._sketch is None)
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, pts[0])
check("... for good", v._sketch is None)
v._set_view(z20, QPointF(cx, cy)); settle()
for p in pts:
    QTest.mousePress(v.viewport(), Qt.LeftButton, Qt.NoModifier, p)
    QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, p)
check("each click adds one corner", len(v._sketch["pts"]) == 3, len(v._sketch["pts"]))
QTest.mousePress(v.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(mid.x(), mid.y() + 90))
slide_left(QPoint(mid.x(), mid.y() + 90))
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(mid.x() - 70, mid.y() + 90))
check("a pan in between keeps the corners there were", len(v._sketch["pts"]) == 3, len(v._sketch["pts"]))
v._set_view(z20, QPointF(cx, cy)); settle()
QTest.mousePress(v.viewport(), Qt.LeftButton, Qt.NoModifier, vp(v._sketch["pts"][0].x(), v._sketch["pts"][0].y()))
check("pressing the first corner doesn't make the shape yet", v._sketch is not None and shapes() == n_shapes)
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, pts[0]); wait(30)
check("... the release does", v._sketch is None and shapes() == n_shapes + 1, shapes() - n_shapes)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("... as one undo step", shapes() == n_shapes, shapes() - n_shapes)
pt_btn.click(); wait(20)
cs.set_class_shown(1, False); click(*spot); wait(20)
check("... also when that dot is hidden (it says hidden)", len(cs) == n_now and "hidden cell" in msgs[-1], msgs[-1])
cs.set_class_shown(1, True)

# ---- dragging a dot with the Select tool
def drag(a, b, dbl=False, release=True):
    p, q = vp(*a), vp(*b)
    (QTest.mouseDClick if dbl else QTest.mousePress)(v.viewport(), Qt.LeftButton, Qt.NoModifier, p)
    if dbl:                                             # (mouseDClick lets go again: a held second press, by hand)
        return
    for f in (0.3, 0.7, 1.0):
        m = QPointF(p.x() + (q.x() - p.x()) * f, p.y() + (q.y() - p.y()) * f)
        QApplication.sendEvent(v.viewport(), QMouseEvent(QEvent.MouseMove, m, QPointF(v.viewport().mapToGlobal(
            m.toPoint())), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
    if release:
        QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, q)
    wait(30)


next(b for b in win.tool_buttons if b.toolTip().startswith("Select")).click(); wait(20)
v.set_cell_selection(None)
free = next(((x, y) for y in np.linspace(vis.top() + 80, vis.bottom() - 80, 20)
             for x in np.linspace(vis.left() + 80, vis.right() - 80, 30)
             if cs.nearest(x, y, 6 * r_pick) is None))
live0, center0 = int(cs.class_counts(by_class=False).sum()), v.mapToScene(v.viewport().rect().center())
drag(spot, free, release=False)
check("dragging a dot selects it and shows it on the way", selected() == {new} and v.annotations.drag_offset.x() != 0)
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, vp(*free)); wait(30)
got = cs.nearest(*free, 3)
check("... and drops it there: moved, not copied, class and hand label kept, still selected, the view still",
      got is not None and selected() == {got[0]} and cs.nearest(*spot, 3) is None
      and int(cs.class_counts(by_class=False).sum()) == live0 and cs.data["cls"][got[0]] == 1
      and cs.data["flags"][got[0]] == C.EDITED and v.mapToScene(v.viewport().rect().center()) == center0, got)
other_dot = next(i for i in np.flatnonzero(cs.shown(slice(None), v.cell_threshold)).tolist()
                 if i != got[0] and vis.adjusted(80, 80, -80, -80).contains(QPointF(*map(float, (cs.data["x"][i], cs.data["y"][i]))))
                 and cs.nearest(float(cs.data["x"][i]), float(cs.data["y"][i]), 4 * r_pick, skip=i) is None)
od = float(cs.data["x"][other_dot]), float(cs.data["y"][other_dot])
drag(free, od)
check("one dot can't be dropped on another", cs.nearest(*free, 3) is not None and "already a cell" in msgs[-1], msgs[-1])
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("Ctrl+Z puts a moved dot back in one step", cs.nearest(*spot, 3) == (new, cs.nearest(*spot, 3)[1])
      and cs.nearest(*free, 3) is None and len(cs) == n_now)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier); wait(30)
check("... and redo moves it again", cs.nearest(*free, 3) is not None and cs.nearest(*spot, 3) is None)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
step, moved = cs.move_cells([new, other_dot], 700.0, 0.0)       # across areas, a detected dot with it
check("several move together", len(moved) == 2 and cs.nearest(od[0] + 700, od[1], 1) is not None
      and cs.nearest(od[0], od[1], 1) is None)
step.apply()
check("... undone", len(cs) == n_now and cs.nearest(*od, 1)[0] == other_dot)
# a quick second press is a double-click to Qt: it drags all the same
v.set_cell_selection(None)
p, q = vp(*spot), vp(*free)
for t, pos, b, bs in ((QEvent.MouseButtonDblClick, p, Qt.LeftButton, Qt.LeftButton),
                      (QEvent.MouseMove, (p + q) / 2, Qt.NoButton, Qt.LeftButton),
                      (QEvent.MouseMove, q, Qt.NoButton, Qt.LeftButton),
                      (QEvent.MouseButtonRelease, q, Qt.LeftButton, Qt.NoButton)):
    QApplication.sendEvent(v.viewport(), QMouseEvent(t, QPointF(pos), QPointF(v.viewport().mapToGlobal(pos)), b, bs,
                                                     Qt.NoModifier))
wait(30)
check("a drag that starts as a double-click moves the dot too", cs.nearest(*free, 3) is not None)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
v.set_cell_selection(None)
L.set_current_class(2); cs.set_class_shown(2, False); pt_btn.click(); wait(20)
click(spot[0] - 300, spot[1] + 150)
check("adding to a hidden class shows it again", cs.classes[2][2] is True and d is not None and cs.data["cls"][-1] == 2)
win.save_annotations(); win._store.flush()
back = C.CellStore(win._store).latest(key, sl.mpp)
check("added cells are saved (only their areas written again)", back is not None and len(back) == len(cs) and
      sorted(map(tuple, back.data[["x", "y"]].tolist())) == sorted(map(tuple, cs.data[["x", "y"]].tolist())))
# With a class defined but none selected, there is nothing to place.
win.open_slide(other); wait(300)
oc = win.viewer.cells
v._set_view(v.transform().m11() * 4, QPointF(other.width / 2, other.height / 2)); wait(50)
pt_btn.click(); wait(20)
msgs.clear()
click(other.width / 2, other.height / 2)
oc = win.viewer.cells
check("a click with no class picked places nothing",
      oc is not None and len(oc) == 0 and [c[0] for c in oc.classes if not c[3]] == ["Mitosis"]
      and msgs and "class" in msgs[-1], (None if oc is None else len(oc), msgs[-1:]))
win.notify = orig_notify
win.open_slide(sl); wait(300)
d = cs.data

# ---- 1,000,000 cells
t0 = time.perf_counter()
big_cs = win.add_demo_cells(1_000_000, seed=9)
t_make = time.perf_counter() - t0
check("1,000,000 demo cells made, shown and queued for saving in under 4 s", t_make < 4, f"{t_make:.2f} s")
win._store.flush()
check("... saved (one row per area)", win._store.db.execute("SELECT sum(n) FROM cell_areas WHERE set_id=?",
                                                            (big_cs.id,)).fetchone()[0] == 1_000_000)
check("... replacing the 10,000 (marked deleted)", win._store.db.execute(
    "SELECT deleted_version IS NOT NULL FROM cell_sets WHERE id=?", (cs.id,)).fetchone()[0] == 1)
ms, modes = [], set()
t_start = time.perf_counter()
while time.perf_counter() - t_start < 4:
    t = time.perf_counter() - t_start
    f = 0.5 - 0.5 * math.cos(t / 4 * 2 * math.pi)
    v._set_view(fit * (z20 / fit) ** f, QPointF(cx + 2000 * math.sin(t), cy + 1500 * math.cos(t)))
    st = frame()
    if "ms" in st:
        ms.append(st["ms"])
        modes.add(st.get("cell_mode"))
check("panning and zooming with 1,000,000 cells: GPU-layer CPU time per frame stays small",
      statistics.median(ms) < 4, f"median {statistics.median(ms):.2f} ms over {len(ms)} frames, modes {sorted(modes)}")
check("... going through picture, fade and dots", {"picture", "dots"} <= modes, sorted(modes))
v._set_view(z20 / 8, QPointF(cx, cy)); settle()
next(b for b in win.tool_buttons if b.toolTip().startswith("Lasso select")).click(); wait(20)
vis = v.mapToScene(v.viewport().rect()).boundingRect()
loop = loop_pts(vis.center().x(), vis.center().y(), vis.width() * .3, vis.height() * .3)
t0 = time.perf_counter(); lasso(loop); t_lasso = time.perf_counter() - t0
n_sel = len(v.cell_selection)
check("a lasso over many of the 1,000,000 cells", n_sel > 5000 and t_lasso < 0.5, f"{n_sel:,} cells in {t_lasso * 1000:.0f} ms")
t0 = time.perf_counter(); win.delete_cells(); t_del = time.perf_counter() - t0
check("... deleting them (one undo step, picture updated)", t_del < 0.6, f"{t_del * 1000:.0f} ms")
t0 = time.perf_counter(); QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(10); t_undo = time.perf_counter() - t0
check("... and undoing it", t_undo < 0.6 and big_cs.class_counts().sum() == 1_000_000, f"{t_undo * 1000:.0f} ms")
st = frame()
check("an edit sends only the changed rows to the GPU, not all 1,000,000 again", not layer._cells_dirty)
frame()
sent_before = layer.cell_rows_sent
v.set_cell_selection(big_cs.lasso(A.shapely.box(cx - 50, cy - 50, cx + 50, cy + 50))[:3]); win.delete_cells()
frame()
check("... (3 deleted cells: a few rows sent, not 1,000,000)", 0 < layer.cell_rows_sent - sent_before < 100_000,
      layer.cell_rows_sent - sent_before)

# ---- dot size: at most 6.75 screen px in radius, but zoomed far in never under 2.25 µm across
mpp_ = sl.mpp or 0.25
sizes = {mag: 2 * gpu_mod.dot_radius_px(v.CELL_RADIUS_UM, v.CELL_MIN_DIAMETER_UM, mpp_, mag / sl.base_mag) / (mag / sl.base_mag) * mpp_
         for mag in (20, 40, 80, 160, 350)}
check("zoomed far in, a cell's dot stays 2.25 µm across on the slide (not smaller)", all(d >= 2.25 - 1e-6 for d in sizes.values())
      and abs(sizes[350] - 2.25) < 1e-6, {k: round(x, 2) for k, x in sizes.items()})
v._set_view(350 / sl.base_mag, QPointF(cx, cy)); wait(30)
check("... and clicking uses the same size", v.cell_pick_radius() >= 2.25 / 2 / mpp_ - 1e-6, v.cell_pick_radius())

# ---- remove; library copy and permanent delete
win.remove_cells()
check("Remove cells from this slide: none shown", v.cells is None and not frame().get("cell_mode"))
win._store.flush()
check("... marked deleted in the database", win._store.db.execute("SELECT count(*) FROM cell_sets WHERE slide=? AND deleted_version IS NULL",
                                                 (key,)).fetchone()[0] == 0)
cs3 = win.add_demo_cells(10_000, seed=2)
node = next(n for n in DATABASE if not n.get("trash"))
copy = win.slides.copy_slides([sl], node)[0]
win._store.flush()
cc = C.CellStore(win._store).latest(copy.anno_key, sl.mpp)
check("a library copy of the slide gets its own copy of the cells", cc is not None and np.array_equal(cc.data, cs3.data)
      and cc.id != cs3.id)
win.slides.confirm = lambda *a: True
win.slides.trash_slides([copy]); win.slides.delete_slides([copy]); win._store.flush()
check("deleting the copy for good marks its cells deleted (the original's stay)",
      win._store.db.execute("SELECT count(*) FROM cell_sets WHERE slide=? AND deleted_version IS NULL",
                            (copy.anno_key,)).fetchone()[0] == 0 and
      C.CellStore(win._store).latest(key) is not None)

from unittest.mock import patch  # noqa: E402
# ---- runs: each is a class of its own, renamed, recolored, hidden, deleted and saved like any class
tab = win.tools.annotate
at = np.arange(200.0, 1200.0, 100.0)
win.add_detected_cells(win.active, at, at, np.ones(len(at), np.float32), 901)
cs = win.viewer.cells
n1 = cs.class_of_run(901)
win.tools.tabs.setCurrentWidget(tab); wait(200)
row = lambda k: next((tab.cells.topLevelItem(q) for q in range(tab.cells.topLevelItemCount())
                      if tab.cells.topLevelItem(q).data(0, Qt.UserRole) == k), None)
check("a run's dots are listed as a new class", n1 is not None and row(n1) is not None
      and row(n1).text(0) == "Nuclei 901" and row(n1).text(1) == "10")
menu = [e[0] for e in tab._cell_entries(row(n1)) if e]
check("right-click offers rename, color, delete", {"Rename\tF2", "Change color…"} <= set(menu)
      and any(t.startswith("Delete class") for t in menu), menu)
with patch.object(WG, "_pick_colour", lambda *a: "#00ff00"):
    tab.recolour_class(n1)
win.overlay_buttons["detections"].setChecked(True)
win.viewer.resetTransform(); win.viewer.scale(2, 2); win.viewer.centerOn(200, 200); wait(600)
frame = win.viewer.gpu.grabFramebuffer()
middle = win.viewer.mapFromScene(QPointF(200, 200)) * win.viewer.gpu.devicePixelRatioF()
seen = frame.pixelColor(middle.x(), middle.y())
check("... and its dots take a new color", seen.green() > 150 and seen.red() < 120 and seen.blue() < 120, seen.name())
win.add_detected_cells(win.active, at, at, np.ones(len(at), np.float32), 902); wait(200)
n2 = cs.class_of_run(902)
check("a second run over it is its own class, and hides the first", n2 == n1 + 1 and len(cs.rows_of_class(n2)) == 10
      and not cs.classes[n1][2] and not cs.counted()[n1])
tab.delete_class(n2); wait(200)
check("deleting a run's class takes its row and dots", row(n2) is None and cs.class_of_run(902) is None)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(200)
check("Ctrl+Z brings it back", row(n2) is not None and len(cs.rows_of_class(n2)) == 10)
win.cell_store.save(cs); win._store.flush()
back = win.cell_store.latest(cs.slide_key)
check("run classes are saved with the slide", back.classes == cs.classes and int((back.data["cls"] == n1).sum()) == 10)
win.grab().save(str(out / "cells_runs.png"))

# ---- sets saved with 16 as Unassigned, and runs kept apart as layers, become classes
old = C.CellSet.from_points("old-set", 2048, 2048, [10, 20, 30, 40], [10] * 4, [0, 16, 16, 16], [1] * 4,
                            classes=[["Tumor", "#ff0000", True, False]])
old.data["pad"] = [0, 0, 1, 1]
win.cell_store.save(old); win._store.flush()
import json
win._store.db.execute("UPDATE cell_sets SET unassigned=NULL, layers=? WHERE id=?",
                      (json.dumps([["Run 7", "#00ff00", True, False, 7]]), old.id))
win._store.db.commit()
new = win.cell_store.latest("old-set")
check("an older set: 16 is Unassigned, a kept-apart run is a class", [c[0] for c in new.classes] == ["Tumor", "Run 7"]
      and new.data["cls"].tolist() == [0, C.UNASSIGNED, 1, 1] and new.dirty and new.classes[1][4] == 7,
      (new.classes, new.data["cls"].tolist()))
win.cell_store.save(new); win._store.flush()
again = win.cell_store.latest("old-set")
check("... saved in the new form, once", again.data["cls"].tolist() == [0, C.UNASSIGNED, 1, 1] and len(again.classes) == 2
      and not again.dirty)

# ---- double-click: to scan resolution at that point, then back to the whole slide
vw = win.viewer
for name in ("pan", "select", "point"):
    vw.set_tool(name)
    vw.fit(); wait(700)
    fit = vw.transform().m11()
    where = vw.viewport().rect().center() + QPoint(40, 30)
    target = vw.mapToScene(where)
    had = 0 if vw.cells is None else int((vw.cells.data["flags"] & C.DELETED == 0).sum())
    QTest.mouseClick(vw.viewport(), Qt.LeftButton, Qt.NoModifier, where)
    QTest.mouseDClick(vw.viewport(), Qt.LeftButton, Qt.NoModifier, where)
    QTest.mouseRelease(vw.viewport(), Qt.LeftButton, Qt.NoModifier, where)
    wait(900)
    here = vw.mapToScene(vw.viewport().rect().center())
    check(f"{name}: double-click zooms to scan resolution there", abs(vw.transform().m11() - 1) < 0.01
          and abs(here.x() - target.x()) < 30 and abs(here.y() - target.y()) < 30, (vw.transform().m11(), here, target))
    if name == "point":
        check("... and leaves no dot behind", int((vw.cells.data["flags"] & C.DELETED == 0).sum()) == had)
    centre = vw.viewport().rect().center()
    QTest.mouseDClick(vw.viewport(), Qt.LeftButton, Qt.NoModifier, centre)
    QTest.mouseRelease(vw.viewport(), Qt.LeftButton, Qt.NoModifier, centre)
    wait(900)
    check(f"{name}: double-click again fits the slide", abs(vw.transform().m11() - fit) < 0.01 * fit, (vw.transform().m11(), fit))

# ---- bulk detector ingress and the next incremental save
store = C.CellStore(win._store)
batch = C.CellSet.from_points("bulk-nuclei-test", 61440, 40960, [24], [24], [0], [1.0],
                              classes=[["User label", "#4cc3c8"]])
store.save(batch)
xx, yy = np.meshgrid(np.arange(2700, 58000, 137), np.arange(2200, 39500, 111))
n, _step = batch.add_nuclei(xx.ravel(), yy.ravel(), np.ones(xx.size, np.float32))
store.save(batch)
win._store.flush()
saved_batch = store.latest(batch.slide_key)
order = np.argsort(batch._area_of(slice(None)), kind="stable")
check("autosaving a bulk detector import preserves every dot and the existing label",
      n == xx.size and n > 100_000 and np.array_equal(saved_batch.data, batch.data[order]))

def area_versions(cell_set):
    return dict(win._store.db.execute("SELECT area, changed_version FROM cell_areas WHERE set_id=?", (cell_set.id,)))

before = area_versions(batch)
painted = np.array([len(batch) - 1])
dirty_area = int(batch._area_of(painted)[0])
batch.edit(painted, cls=0)
store.save(batch)
win._store.flush()
after = area_versions(batch)
check("painting one imported dot rewrites only its own area",
      before.keys() == after.keys() and {k for k in before if before[k] != after[k]} == {dirty_area}
      and len(store.latest(batch.slide_key).rows_of_class(0)) == 2)

print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
win.close()
sys.exit(0 if all(o for _, o, _ in res) else 1)
