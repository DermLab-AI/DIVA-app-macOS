"""Select tool (right toolbar) in the running app: click to select (smallest shape first, clicking again
goes to the one underneath), Shift adds, Ctrl toggles, empty space and Esc clear, a shape in another
layer switches layer; a drag off the selection pans; drag a selected shape to move; Delete; Ctrl+= / Ctrl+- expand / contract (number pad too), presses in a row
undo in one step; copy, cut, paste at the pointer, duplicate; the right-click menu (and not after a
left + right pan); undo for every edit; edits saved to the database. argv: project root, output folder."""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_select_")
from PySide6.QtCore import QEventLoop, QPoint, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QContextMenuEvent, QCursor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as A, widgets as WG, slides as wsi, theme  # noqa: E402
A.START_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # written for slides that started with these
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
v = win.viewer; v.animate = False
lab = win.tools.annotate
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(sl); wait(400)
v.fit(); wait(100)
doc = lab.doc
W, H = sl.width, sl.height
# shapes: a big rectangle with a small circle inside it, a separate square; and one in a second layer
big = doc.add(A.rectangle(W * .10, H * .10, W * .45, H * .45), "rectangle", layer=0)
small = doc.add(A.ellipse(W * .27, H * .27, W * .04, W * .04), "ellipse", layer=0)
sq = doc.add(A.rectangle(W * .60, H * .60, W * .75, H * .70), "rectangle", layer=0)
other = doc.add(A.rectangle(W * .60, H * .15, W * .80, H * .30), "rectangle", layer=1)
lab.set_active(0); wait(50)


def vp(x, y):
    p = v.mapFromScene(QPointF(x, y))
    return QPoint(p.x(), p.y())


def click(x, y, mods=Qt.NoModifier):
    QTest.mouseClick(v.viewport(), Qt.LeftButton, mods, vp(x, y)); wait(20)


def sel():
    return lab.selected_annotations()


def key(k, mods=Qt.ControlModifier):
    QTest.keyClick(v.viewport(), k, mods); wait(30)


def geom_of(a_like):
    """The current Annotation in the active layer at the same row as `a_like` (edits make new objects)."""
    return a_like


# ---- the button
btn = next((b for b in win.tool_buttons if b.toolTip().startswith("Select")), None)
tips = [b.toolTip().split("\n")[0] for b in win.tool_buttons]
check("Select button on the right toolbar, before Lasso", btn is not None and tips.index("Select") ==
      tips.index("Lasso select") - 1, tips)
btn.click(); wait(20)
check("clicking it picks the Select tool (arrow pointer)", v._tool == "select" and btn.isChecked()
      and v._tool_cursor.shape() == Qt.ArrowCursor)
v.setFocus()

# ---- picking
click(W * .15, H * .15)
check("click inside a shape selects it", sel() == [big], [a.kind for a in sel()])
check("the selection is outlined in the viewer", len(v.annotations.highlight) == 1)
click(W * .27, H * .27)
check("a smaller shape inside another is picked first", sel() == [small])
click(W * .27, H * .27)
check("clicking the same spot again picks the shape underneath", sel() == [big])
click(W * .27, H * .27)
check("... and again goes back round", sel() == [small])
click(W * .67, H * .65, Qt.ShiftModifier)
check("Shift-click adds", set(map(id, sel())) == {id(small), id(sq)})
click(W * .27, H * .27, Qt.ControlModifier)
check("Ctrl-click toggles off", sel() == [sq])
click(W * .95, H * .95)
check("click on empty slide clears", sel() == [])
click(W * .67, H * .65)
key(Qt.Key_Escape, Qt.NoModifier)
check("Esc clears", sel() == [])
x0, y0, x1, y1 = sq.geom.bounds
tol = v._pick_tol()
click(x1 + tol * 0.6, (y0 + y1) / 2)
check("a click just outside the outline (within 5 screen px) still picks it", sel() == [sq])
click(W * .70, H * .22)
check("a click on a shape of another layer picks it, and that layer becomes the active one",
      doc.active == 1 and sel() == [other], (doc.active, [x.kind for x in sel()]))
lab.set_active(0); wait(20)

# ---- dragging with the Select tool off a selected shape pans the view (the hand while it does)
click(W * .95, H * .95)
w = v.viewport()
h0, v0 = v.horizontalScrollBar().value(), v.verticalScrollBar().value()
a, b = vp(W * .67, H * .65), vp(W * .67, H * .65) + QPoint(-120, -80)       # starting on an unselected shape
QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, a)
cursors = []
for i in range(1, 9):
    QTest.mouseMove(w, QPoint(round(a.x() + (b.x() - a.x()) * i / 8), round(a.y() + (b.y() - a.y()) * i / 8)))
    cursors.append(w.cursor().shape())
QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, b); wait(30)
hb, vb = v.horizontalScrollBar(), v.verticalScrollBar()
want = (min(h0 + 120, hb.maximum()) - h0, min(v0 + 80, vb.maximum()) - v0)          # as far as the view can go
check("dragging off the selection pans like the Pan tool (the view follows the drag), selecting nothing",
      abs((hb.value() - h0) - want[0]) <= 2 and abs((vb.value() - v0) - want[1]) <= 2 and any(want)
      and sel() == [], (hb.value() - h0, vb.value() - v0, want, len(sel())))
check("... with the closed hand while it pans, the arrow again after", Qt.ClosedHandCursor in cursors and
      w.cursor().shape() == Qt.ArrowCursor, (cursors[-1], w.cursor().shape()))

# ---- the wheel with the Select tool: zoom only, no jumping
from PySide6.QtGui import QWheelEvent  # noqa: E402
from workbench import sessionlog  # noqa: E402
anim0 = v.animate
v.animate = True                                         # the gliding wheel zoom, as in use


def wheel_at(pos, dy=120):
    g = w.mapToGlobal(pos)
    QApplication.sendEvent(w, QWheelEvent(QPointF(pos), QPointF(g), QPoint(), QPoint(0, dy), Qt.NoButton,
                                          Qt.NoModifier, Qt.NoScrollPhase, False))


click(W * .95, H * .95)
view0 = v.view_state()
v.animate = False
v.animate_to(v.transform().m11() * 4, QPointF(W * .5, H * .5))     # zoomed in: room to scroll every way
v.animate = True
wait(100)
pos = QPoint(w.width() // 2 + 100, w.height() // 2 + 40)
QTest.mouseMove(w, pos); wait(30)
under0 = v.mapToScene(pos)
wheel_at(pos); wait(400)
under1 = v.mapToScene(pos)
check("a wheel notch with Select zooms around the pointer (the slide point under it stays put)",
      abs(under1.x() - under0.x()) * v.transform().m11() < 3 and abs(under1.y() - under0.y()) * v.transform().m11() < 3,
      (under0, under1))
# a pan while a wheel glide is still running: the pan wins, the view doesn't snap back
wheel_at(pos); wait(20)
QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, pos)
for i in range(1, 9):
    QTest.mouseMove(w, pos + QPoint(-15 * i, -8 * i)); wait(16)
QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, pos + QPoint(-120, -64)); wait(20)
after_pan = v.mapToScene(pos + QPoint(-120, -64))
wait(400)
later = v.mapToScene(pos + QPoint(-120, -64))
check("panning during a wheel glide: the view stays where the pan left it (no snapping back, no bouncing)",
      abs(later.x() - after_pan.x()) * v.transform().m11() < 3 and abs(later.y() - after_pan.y()) * v.transform().m11() < 3,
      (after_pan, later))
# a Select drag, then touchpad zoom steps without moving the mouse (the 2026-11-24 bug: Qt's own anchor
# still had the slide point from before the pan, so each step jumped the view back by the pan)
end = pos + QPoint(-150, -90)
QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, pos)
for i in range(1, 11):
    QTest.mouseMove(w, pos + QPoint(-15 * i, -9 * i)); wait(10)
QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, end); wait(30)
u0 = v.mapToScene(end)
for _ in range(6):
    wheel_at(end, 15); wait(20)                          # small steps, as a touchpad sends
u1 = v.mapToScene(end)
s = v.transform().m11()
check("touchpad zoom right after a Select drag zooms around the pointer (no jump back by the pan)",
      abs(u1.x() - u0.x()) * s < 3 and abs(u1.y() - u0.y()) * s < 3, (u0, u1, s))
# a press whose release never arrives: moving with no button held doesn't pan
h0, v0 = v.horizontalScrollBar().value(), v.verticalScrollBar().value()
QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, pos)
v.mouseMoveEvent(__import__("PySide6.QtGui", fromlist=["QMouseEvent"]).QMouseEvent(
    __import__("PySide6.QtCore", fromlist=["QEvent"]).QEvent.MouseMove, QPointF(pos + QPoint(80, 40)),
    QPointF(w.mapToGlobal(pos + QPoint(80, 40))), Qt.NoButton, Qt.NoButton, Qt.NoModifier)); wait(20)
check("a move with no button held never pans (a missed release)", v.horizontalScrollBar().value() == h0 and
      v.verticalScrollBar().value() == v0 and v._drag is None, v._drag)
log = Path(sessionlog.path()).read_text(encoding="utf-8") if sessionlog.path() else ""
check("wheel zooms and Select pans are in the session log", "[zoom] wheel:" in log and "[pan] Select drag" in log)
v.animate = anim0
v.restore_view(view0); wait(100)

# ---- drag to move (one undo step)
click(W * .67, H * .65)
before = sq.geom.bounds
a, b = vp(W * .67, H * .65), vp(W * .67 + 600, H * .65 + 300)
w = v.viewport()
QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, a)
for i in range(1, 11):
    QTest.mouseMove(w, QPoint(round(a.x() + (b.x() - a.x()) * i / 10), round(a.y() + (b.y() - a.y()) * i / 10)))
QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, b); wait(30)
moved = sel()[0] if sel() else None
dx = (b.x() - a.x()) / v.transform().m11()
dy = (b.y() - a.y()) / v.transform().m11()
ok = moved is not None and abs(moved.geom.bounds[0] - before[0] - dx) < 2 and abs(moved.geom.bounds[1] - before[1] - dy) < 2
check("drag a selected shape: it moves by the drag, stays selected", ok,
      (moved.geom.bounds[:2] if moved else None, before[:2], dx, dy))
check("moved shape keeps its database row and kind", moved is not None and moved.kind == "rectangle"
      and moved is not sq and moved.id == sq.id)
check("one undo step for the move", doc.undo_label() == "move 1 annotation", doc.undo_label())
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
back = [a for a in doc.layers[0].annos if a.kind == "rectangle" and a.geom.bounds == before]
check("Ctrl+Z puts it back", len(back) == 1)
sq = back[0]
click(W * .67, H * .65)

# ---- expand / contract with Ctrl+= / Ctrl+-: the outline moves the same distance everywhere
x0, y0, x1, y1 = sq.geom.bounds
c0 = sq.geom.centroid
step = win.OFFSET_PX / v.transform().m11()          # slide px per press at this zoom
n_undo = len(doc._undo)
for _ in range(5):
    key(Qt.Key_Equal)
g = sel()[0].geom
gx0, gy0, gx1, gy1 = g.bounds
check("Ctrl+= five times: every side out by 5 steps", max(abs(x0 - gx0 - 5 * step), abs(gx1 - x1 - 5 * step),
      abs(y0 - gy0 - 5 * step), abs(gy1 - y1 - 5 * step)) < 0.01, (g.bounds, step))
check("... about its own center", g.centroid.distance(c0) < 1)
check("... still selected, still a rectangle with square corners", len(sel()) == 1
      and sel()[0].kind == "rectangle" and len(g.exterior.coords) == 5, len(g.exterior.coords))
check("presses in a row are one undo step", len(doc._undo) == n_undo + 1, len(doc._undo) - n_undo)
key(Qt.Key_Minus)
key(Qt.Key_Minus, Qt.ControlModifier | Qt.KeypadModifier)
g = sel()[0].geom
check("Ctrl+- (and number-pad -) moves it back in", abs((x0 - g.bounds[0]) - 3 * step) < 0.01, g.bounds)
for _ in range(3):
    key(Qt.Key_Minus)
check("... as many in as out gives the original exactly", sel()[0].geom.equals(sq.geom), sel()[0].geom.bounds)
# a thin curved strip (like a wand edge) stays on its edge: same distance everywhere, no drift
import math as _m
arc = A.shapely.LineString([(W * .2 + 300 * _m.cos(t / 40), H * .5 + 300 * _m.sin(t / 40)) for t in range(0, 120)])
strip = A.polygonal(arc.buffer(6))
doc.add(strip, "freehand", layer=0)
st = doc.layers[0].annos[-1]
lab.select_annotations([st], 0); wait(30)
for _ in range(3):
    key(Qt.Key_Equal)
gs = sel()[0].geom
check("a thin curved strip: its outline 3 steps out all along (dilation, not a zoom)",
      abs(gs.exterior.hausdorff_distance(strip.exterior) - 3 * step) < 0.1 * step + 0.5
      and gs.centroid.distance(strip.centroid) < 3 * step, (gs.exterior.hausdorff_distance(strip.exterior), step))
for _ in range(60):
    key(Qt.Key_Minus)
check("contracting a shape away is refused (it stays)", len(sel()) == 1 and not sel()[0].geom.is_empty
      and sel()[0].geom.area > 0)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("... one Ctrl+Z undoes the strip's run", any(a.geom.equals(strip) for a in doc.layers[0].annos))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)     # the strip itself
sq = [a for a in doc.layers[0].annos if a.geom.bounds == (x0, y0, x1, y1)][0]   # after the run: equal, new object
lab.select_annotations([sq], 0); wait(30)
for _ in range(2):
    key(Qt.Key_Equal)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
# the shape itself comes back (undo restores the same object); ids may not be given yet (autosave is 0.6 s)
cur = [a for a in doc.layers[0].annos if a is sq or (a.id is not None and a.id == sq.id)]
check("one Ctrl+Z undoes the whole run", cur and cur[0].geom.bounds == (x0, y0, x1, y1),
      cur[0].geom.bounds if cur else None)
sq = cur[0]
# a shape at the slide's edge stays inside the slide
lab.select_annotations([big], 0)
big_bounds = big.geom.bounds
for _ in range(25):
    key(Qt.Key_Equal)
gb = sel()[0].geom.bounds
check("growing stops at the slide's edges (kept inside the slide)", gb[0] >= 0 and gb[1] >= 0 and gb[2] <= W
      and gb[3] <= H, gb)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
back = [a for a in doc.layers[0].annos if a.geom.bounds == big_bounds]
check("... and one Ctrl+Z shrinks it back", len(back) == 1, doc.undo_label())
big = back[0] if back else big

# ---- copy / paste / duplicate / cut
lab.select_annotations([sq], 0)
n0 = len(doc.layers[0].annos)
key(Qt.Key_C)
clip = QApplication.clipboard().text()
try:
    gj = json.loads(clip)
    gj_ok = gj["type"] == "FeatureCollection" and gj["features"][0]["geometry"]["type"] == "Polygon"
except Exception:
    gj_ok = False
check("Ctrl+C also puts GeoJSON on the clipboard", gj_ok, clip[:80])
target = (W * .55, H * .85)
QCursor.setPos(v.viewport().mapToGlobal(vp(*target))); wait(30)
key(Qt.Key_V)
pasted = sel()
ok = len(doc.layers[0].annos) == n0 + 1 and len(pasted) == 1 and pasted[0] is not sq
cx = (pasted[0].geom.bounds[0] + pasted[0].geom.bounds[2]) / 2 if pasted else 0
cy = (pasted[0].geom.bounds[1] + pasted[0].geom.bounds[3]) / 2 if pasted else 0
tol_px = 3 / v.transform().m11()
check("Ctrl+V pastes a copy centered on the pointer, selected", ok and abs(cx - target[0]) < tol_px + 2
      and abs(cy - target[1]) < tol_px + 2, (cx, cy, target))
check("pasted shape keeps its kind", ok and pasted[0].kind == sq.kind)
key(Qt.Key_D)
dup = sel()
d = 24 / v.transform().m11()
check("Ctrl+D duplicates, a little down and right, selected", len(doc.layers[0].annos) == n0 + 2 and len(dup) == 1
      and abs(dup[0].geom.bounds[0] - pasted[0].geom.bounds[0] - d) < 1)
key(Qt.Key_X)
check("Ctrl+X cuts", len(doc.layers[0].annos) == n0 + 1 and sel() == [])
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("undo takes back cut, duplicate and paste", len(doc.layers[0].annos) == n0, len(doc.layers[0].annos))

# ---- Delete
lab.select_annotations([sq], 0)
v.setFocus()
QTest.keyClick(v.viewport(), Qt.Key_Delete); wait(30)
check("Delete removes the selected shape", sq not in doc.layers[0].annos and len(doc.layers[0].annos) == n0 - 1)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("Ctrl+Z brings it back", sq in doc.layers[0].annos)

# ---- right-click menu
shown = []


class _M:
    def __init__(self, m):
        self.m = m

    def exec(self, *a):
        shown.append([x.text().split("\t")[0] for x in self.m.actions()])


orig = WG._menu
WG._menu = lambda *a: _M(orig(*a))
lab.clear_annotation_selection()
pos = vp(W * .67, H * .65)
v.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Mouse, pos, v.viewport().mapToGlobal(pos)))
want = ["Cut", "Copy", "Paste here", "Duplicate", "Expand", "Contract",
        "Move to layer", "Merge into one annotation", "Zoom to annotation", "Copy to aligned slides", "Delete"]
check("right-click on a shape selects it", sel() == [sq])
check("its menu: cut, copy, paste, duplicate, expand, contract, move to layer, merge, zoom, delete",
      shown and [t for t in shown[-1] if t] == want, shown[-1] if shown else None)
lab.clear_annotation_selection()
pos = vp(W * .95, H * .95)
v.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Mouse, pos, v.viewport().mapToGlobal(pos)))
check("right-click on empty slide: paste here / select all", shown and shown[-1][0] == "Paste here"
      and shown[-1][1].startswith("Select all"), shown[-1] if shown else None)
n_menus = len(shown)
w = v.viewport()
QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, pos)
QTest.mousePress(w, Qt.RightButton, Qt.NoModifier, pos)
QTest.mouseMove(w, pos + QPoint(40, 20))
QTest.mouseRelease(w, Qt.RightButton, Qt.NoModifier, pos + QPoint(40, 20))
v.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Mouse, pos, v.viewport().mapToGlobal(pos)))
QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, pos + QPoint(40, 20)); wait(30)
check("no menu after a left + right pan", len(shown) == n_menus)
WG._menu = orig

# ---- other tools don't select
win._select_tool("pan", win.tool_buttons[[b.toolTip().split("\n")[0] for b in win.tool_buttons].index("Pan")])
lab.clear_annotation_selection()
click(W * .67, H * .65)
check("with the Pan tool a click doesn't select", sel() == [])
btn.click(); wait(10)

# ---- edits reach the database
click(W * .67, H * .65)
a, b = vp(W * .67, H * .65), vp(W * .67 + 200, H * .65)
QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, a)
for i in range(1, 6):
    QTest.mouseMove(w, QPoint(round(a.x() + (b.x() - a.x()) * i / 5), a.y()))
QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, b); wait(30)
final = sel()[0]
win.save_annotations()
win._store.flush()
ro = A.AnnotationStore(A.database_path(), readonly=True)
d2 = ro.load(sl.path, sl.mpp, sl.name, (sl.width, sl.height), key=sl.anno_key)
match = [x for l in d2.layers for x in l.annos if x.id == final.id]
check("the moved shape is saved (same row, new place)", match and abs(match[0].geom.bounds[0] - final.geom.bounds[0]) < 1e-6,
      (match[0].geom.bounds if match else None, final.geom.bounds))
ro.close()

# ---- drawing with no layer makes one; drawing into a hidden layer shows it
rect_btn = next(b for b in win.tool_buttons if b.toolTip().startswith("Rectangle"))
rect_btn.click(); wait(10)


def draw_rect(fx0, fy0, fx1, fy1):
    a, b = vp(W * fx0, H * fy0), vp(W * fx1, H * fy1)
    QTest.mousePress(v.viewport(), Qt.LeftButton, Qt.NoModifier, a)
    for i in range(1, 6):
        QTest.mouseMove(v.viewport(), QPoint(round(a.x() + (b.x() - a.x()) * i / 5), round(a.y() + (b.y() - a.y()) * i / 5)))
    QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, b); wait(30)


doc.layers[doc.active].shown = False
doc.changed(rebuild=False)
n_before = len(doc.layers[doc.active].annos)
draw_rect(.05, .80, .12, .88)
check("drawing into a hidden active layer adds the shape and shows the layer again",
      doc.layers[doc.active].shown and len(doc.layers[doc.active].annos) == n_before + 1)
saved_layers = list(doc.layers)
doc.record("test: remove layers", [])
doc.layers.clear(); doc.active = 0; doc.changed(rebuild=False); wait(20)
draw_rect(.05, .80, .12, .88)
check("drawing with no layer makes a new layer holding the shape",
      len(doc.layers) == 1 and doc.layers[0].name == "New layer" and len(doc.layers[0].annos) == 1
      and lab.layer_combo.currentText() == "New layer", [l.name for l in doc.layers])
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("one Ctrl+Z takes back both the shape and the layer it made", doc.layers == [], len(doc.layers))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("(the layers come back)", len(doc.layers) == len(saved_layers))

v.viewport().grab().save(str(out / "select_tool.png"))

# Ctrl+A in the viewer with the Select tool: the active layer's shapes, or the cells, whichever was selected last
from workbench import viewer as VW  # noqa: E402
v.set_tool("select"); v.setFocus(); wait(20)
lay = doc.layers[doc.active]
click(*lay.annos[0].geom.representative_point().coords[0]); wait(30)
key(Qt.Key_A)
check("Ctrl+A in the viewer (Select tool, a shape picked last): every shape of the active layer, none of another's",
      len(sel()) == len(lay.annos) and len(lay.annos) >= 1, (len(sel()), len(lay.annos)))
cs = win.add_demo_cells(2000, seed=3); wait(50)
win.select_cells([0, 1]); wait(20)
key(Qt.Key_A)
shown = int(cs.shown(slice(None), v.cell_threshold).sum())
check("... a cell picked last: every cell shown", len(v.cell_selection) == shown and shown > 2,
      (len(v.cell_selection), shown))
v.set_tool("pan"); win.select_cells([], "replace"); lab.clear_annotation_selection(); wait(20)
key(Qt.Key_A)
check("... with another tool, nothing", not sel() and not len(v.cell_selection))

# zoom range: 0.2x (or the whole slide fitted) to 500x
v.zoom_by(1e6); wait(30)
hi = v.transform().m11() * sl.base_mag
v.zoom_by(1e-9); wait(30)
lo = v.transform().m11() * sl.base_mag
fit_mag = v._fit_scale(v._content()) * sl.base_mag
check("zoom goes from 0.2x (or less, if that's what fits the whole slide) up to 500x",
      abs(hi - VW.MAX_MAG) < 1e-6 and VW.MAX_MAG == 500 and abs(lo - min(0.2, fit_mag)) < 1e-6, (hi, lo, fit_mag))
for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
win.close()
sys.exit(0 if all(o for _, o, _ in res) else 1)
