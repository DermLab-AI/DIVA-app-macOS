"""Annotations stage 1: draw rectangle / oval / polygon / freehand with the mouse, Alt to cut (a ring is one
shape with a hole; a shape cut away completely goes), Label tab rows, masks, save + reload, frame cost. argv: project root, output folder."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]); out.mkdir(exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_anno_")
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from workbench import annotations as A, slides as wsi, theme
A.START_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # written for slides that started with these
from workbench.app import MainWindow
from workbench.viewer import DATABASE, folder_slides


def evwait(ms):
    from PySide6.QtCore import QEventLoop, QTimer
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); evwait(300)
v = win.viewer; v.animate = False
lab = win.tools.annotate
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def tool(key):
    order = ["poly", "freehand", "rect", "oval"]
    win._select_tool(key, win.tool_buttons[order.index(key)])
    assert v._tool == key


def vp(scene_pt):
    return v.mapFromScene(scene_pt)


def drag(a, b, steps=12, mods=Qt.NoModifier):
    w = v.viewport()
    QTest.mousePress(w, Qt.LeftButton, mods, a)
    for i in range(1, steps + 1):
        p = QPoint(round(a.x() + (b.x() - a.x()) * i / steps), round(a.y() + (b.y() - a.y()) * i / steps))
        QTest.mouseMove(w, p)
    QTest.mouseRelease(w, Qt.LeftButton, mods, b)
    evwait(30)


def click(p):
    QTest.mouseClick(v.viewport(), Qt.LeftButton, Qt.NoModifier, p)
    evwait(10)


# ---- a real slide (CMU-1-Small-Region: small, fast)
node = next(n for n in DATABASE if n["name"].startswith("Sample slides"))
real = next(s for s in folder_slides(node) if s.name.startswith("CMU-1-Small-Region"))
win.open_slide(real); evwait(200); wsi.TILES.wait(); evwait(100)
doc = lab.doc
check("real slide gets its own document in the database", doc is win.anno_docs[id(real)] and doc.store is not None
      and doc.store.path == A.database_path(), doc.slide_key)
check("starts with default layers, no annotations", [l.name for l in doc.layers] == ["Tumor", "Stroma", "Necrosis"] and doc.count() == 0)
check("viewer draws the same document", v.annotations.doc is doc)

vw, vh = v.viewport().width(), v.viewport().height()
from PySide6.QtCore import QRectF
sr = v.mapFromScene(QRectF(0, 0, real.width, real.height)).boundingRect()
c = sr.center()
L, T, R, B = sr.left(), sr.top(), sr.right(), sr.bottom()
# big oval (circle with Shift)
tool("oval")
drag(c - QPoint(200, 200), c + QPoint(200, 200), mods=Qt.ShiftModifier)
check("oval drag adds one ellipse", doc.count() == 1 and doc.layers[0].annos[0].kind == "ellipse", doc.count())
# Alt + a small circle inside: cut out of it
n_undo = len(doc._undo)
drag(c - QPoint(80, 80), c + QPoint(80, 80), mods=Qt.ShiftModifier | Qt.AltModifier)
r = doc.layers[0].region()
check("Alt + oval cuts a hole: still one shape, now a ring (one hole), one undo step",
      doc.count() == 1 and len(doc.layers[0].annos[0].geom.interiors) == 1 and r.geom_type == "Polygon"
      and len(r.interiors) == 1 and len(doc._undo) == n_undo + 1, f"{doc.count()} {r.geom_type}")
centre_scene = v.mapToScene(c)
from shapely.geometry import Point
check("center is outside the ring, the band is inside",
      not r.contains(Point(centre_scene.x(), centre_scene.y())) and
      r.contains(Point(v.mapToScene(c + QPoint(140, 0)).x(), v.mapToScene(c + QPoint(140, 0)).y())))
check("table lists 1 row (the ring), with no sign column (number, area, perimeter)", lab.table.rowCount() == 1 and
      lab.anno_model.columnCount() == 3)       # (the number, area, perimeter)
check("areas shown in µm²", "µm²" in lab.table.horizontalHeaderItem(1).text())
# ring mask: rasterize around it
x0, y0, x1, y1 = r.bounds
m = A.rasterize(r, x0, y0, x1 - x0, y1 - y0, downsample=4)
cy, cx = m.shape[0] // 2, m.shape[1] // 2
check("mask: hole is 0, band is 1, corner is 0", m[cy, cx] == 0 and m[cy, int(m.shape[1] * 0.1)] == 1 and m[0, 0] == 0,
      f"{m[cy, cx]} {m[cy, int(m.shape[1] * 0.1)]} {m[0, 0]} shape={m.shape}")
lm = doc.label_map(x0, y0, x1 - x0, y1 - y0, 4)
check("label map: layer index + 1, unannotated = 255 (ignore)", set(lm.ravel().tolist()) == {A.IGNORE, 1})

# rectangle in Stroma
lab.set_active(1)
tool("rect")
drag(QPoint(L + 30, T + 30), QPoint(L + 190, T + 130))
s1 = doc.layers[1]
check("rectangle goes into the active layer", len(s1.annos) == 1 and s1.annos[0].kind == "rectangle")
bx = s1.annos[0].geom.bounds
k = v.transform().m11()
check("rectangle size matches the drag", abs((bx[2] - bx[0]) * k - 160) < 3 and abs((bx[3] - bx[1]) * k - 100) < 3,
      f"{(bx[2]-bx[0])*k:.1f} x {(bx[3]-bx[1])*k:.1f}")

# polygon: click corners, close on first corner
tool("poly")
pts = [QPoint(R - 170, T + 30), QPoint(R - 30, T + 40), QPoint(R - 50, T + 170), QPoint(R - 180, T + 150)]
for p in pts:
    click(p)
check("polygon in progress shows a sketch", v._sketch is not None and len(v._sketch["pts"]) == 4)
QTest.mouseMove(v.viewport(), pts[0])
click(pts[0] + QPoint(2, 1))
check("clicking near the first corner closes the polygon", v._sketch is None and len(s1.annos) == 2 and s1.annos[1].kind == "polygon")
# polygon closed with Enter, and Esc cancels
for p in pts[:3]:
    click(p + QPoint(0, 300))
QTest.keyClick(v.viewport(), Qt.Key_Return); evwait(10)
check("Enter finishes a polygon", len(s1.annos) == 3)
for p in pts[:2]:
    click(p + QPoint(0, 450))
QTest.keyClick(v.viewport(), Qt.Key_Escape); evwait(10)
check("Esc cancels a polygon", v._sketch is None and len(s1.annos) == 3)
# double-click finishes
for p in pts[:2]:
    click(p + QPoint(-200, 400))
QTest.mouseDClick(v.viewport(), Qt.LeftButton, Qt.NoModifier, pts[2] + QPoint(-200, 400)); evwait(10)
check("double-click finishes a polygon", len(s1.annos) == 4, len(s1.annos))

# freehand: a wiggly loop
tool("freehand")
import math
w = v.viewport()
ctr = QPoint(L + 120, B - 130)
QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, ctr + QPoint(90, 0))
for i in range(1, 121):
    a = 2 * math.pi * i / 120
    rr = 90 + 12 * math.sin(7 * a)
    QTest.mouseMove(w, ctr + QPoint(round(rr * math.cos(a)), round(rr * math.sin(a))))
QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, ctr + QPoint(90, 0)); evwait(20)
fh = s1.annos[-1]
check("freehand adds a traced shape", fh.kind == "freehand" and fh.geom.geom_type == "Polygon", fh.kind)
check("freehand outline is simplified", len(fh.geom.exterior.coords) < 120, len(fh.geom.exterior.coords))
# a stray click with rect adds nothing
tool("rect"); n0 = doc.count(); click(c + QPoint(0, 300))
check("a click without dragging adds nothing", doc.count() == n0)
# self-crossing freehand (figure eight) is repaired
tool("freehand")
QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, ctr + QPoint(250, 0))
for i in range(1, 81):
    a = 2 * math.pi * i / 80
    QTest.mouseMove(w, ctr + QPoint(250 + round(100 * math.sin(a)), round(60 * math.sin(2 * a))))
QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, ctr + QPoint(250, 0)); evwait(20)
g8 = s1.annos[-1].geom
check("a figure-eight outline becomes valid shapes", g8.is_valid and g8.area > 0, g8.geom_type)

# table selection outlines in the viewer; delete
lab.table.selectRow(0); evwait(20)
check("selecting a row outlines it in the viewer", len(v.annotations.highlight) == 1)
n0 = len(s1.annos)
lab.delete_selected_annotations(); evwait(20)
check("Delete removes the selected annotation", len(s1.annos) == n0 - 1)
# Alt + a shape covering a whole annotation takes it away; Ctrl+Z brings it back; one over nothing does nothing
lab.set_active(0)
tool("oval")
drag(c + QPoint(240, -40), c + QPoint(300, 20))
n1 = doc.count()
tool("rect")
drag(c + QPoint(225, -55), c + QPoint(315, 35), mods=Qt.AltModifier)
check("Alt + rectangle over a whole shape takes it away (and leaves the ring)", doc.count() == n1 - 1
      and len(doc.layers[0].annos[0].geom.interiors) == 1, (n1, doc.count()))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); evwait(30)
check("... Ctrl+Z brings it back", doc.count() == n1)
n_undo = len(doc._undo)
drag(QPoint(L + 5, B - 40), QPoint(L + 30, B - 10), mods=Qt.AltModifier)
check("Alt + a shape over nothing changes nothing (no undo step), and says so",
      doc.count() == n1 and len(doc._undo) == n_undo and "Nothing to cut" in win.st_msg.text(), win.st_msg.text())
v.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Alt, Qt.AltModifier)); evwait(10)
check("holding Alt with a drawing tool: the pointer shows a minus", v._cut_alt)
v.keyReleaseEvent(QKeyEvent(QEvent.KeyRelease, Qt.Key_Alt, Qt.NoModifier)); evwait(10)
check("... letting go ends it", not v._cut_alt)

# freehand from a shape's outline back to it: that stretch of outline is redrawn (the ring: outer radius 200 px)
def stroke(points, mods=Qt.NoModifier):
    w = v.viewport()
    QTest.mousePress(w, Qt.LeftButton, mods, points[0])
    for a, b in zip(points, points[1:]):
        for i in range(1, 9):
            QTest.mouseMove(w, QPoint(round(a.x() + (b.x() - a.x()) * i / 8), round(a.y() + (b.y() - a.y()) * i / 8)))
    QTest.mouseRelease(w, Qt.LeftButton, mods, points[-1])
    evwait(30)


lab.set_active(0)
tool("freehand")
ring = doc.layers[0].annos[0]
ring_id, area0, n0 = ring.id, ring.geom.area, doc.count()


def hover(p):
    vp = v.viewport()
    if sys.platform == "darwin":
        # QTest.mouseMove without a pressed button relies on moving the
        # desktop cursor, which doesn't reach a background macOS window.
        QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(p), QPointF(vp.mapToGlobal(p)),
                                               Qt.NoButton, Qt.NoButton, Qt.NoModifier))
    else:
        QTest.mouseMove(vp, p)
    evwait(20)


hover(c + QPoint(199, 0))
check("freehand over a shape's outline: that outline is highlighted (what a stroke from here would reshape)",
      v._edge_hover is not None and v._edge_hover[1] is ring)
hover(c + QPoint(-300, 0))
check("... and not away from it", v._edge_hover is None)
n_undo = len(doc._undo)
stroke([c + QPoint(196, -40), c + QPoint(260, -40), c + QPoint(260, 40), c + QPoint(196, 40)])
new = doc.layers[0].annos[0]
check("a stroke out from the outline and back reshapes the shape: bigger, same shape (row, count), one undo step",
      doc.count() == n0 and new.geom.area > area0 * 1.03 and new.id == ring_id and len(new.geom.interiors) == 1
      and len(doc._undo) == n_undo + 1 and doc.undo_label() == "reshape", (doc.count(), new.geom.area / area0))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); evwait(30)
check("... Ctrl+Z undoes it", abs(doc.layers[0].annos[0].geom.area - area0) < 1e-6 * area0)
stroke([c + QPoint(196, -40), c + QPoint(150, -40), c + QPoint(150, 40), c + QPoint(196, 40)])
check("a stroke in from the outline and back takes a bite out of it",
      doc.count() == n0 and doc.layers[0].annos[0].geom.area < area0 * 0.97, doc.layers[0].annos[0].geom.area / area0)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); evwait(30)
stroke([c + QPoint(196, -40), c + QPoint(320, -40), c + QPoint(320, 60), c + QPoint(290, 80)])
check("a stroke from the outline that ends elsewhere is an ordinary new shape", doc.count() == n0 + 1)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); evwait(30)

# the icons: the wand faces left (unlike the pencil), the cells toggle shares the cell point tool's dots
from workbench import icons as Ic
check("the wand icon is the mirrored one; the cells toggle and the cell point tool share their dots",
      Ic.NAMES["wand"] == "wand-sparkles-left" and Ic.NAMES["cells"] == "cell-dots" and Ic.NAMES["point"] == "cell-points"
      and not Ic.pixmap("wand", "#ffffff").isNull() and not Ic.pixmap("cells", "#ffffff").isNull())

# hide / show
win.overlay_buttons["annotations"].setChecked(False)
check("annotations toggle hides them", not v.annotations.isVisible())
win.overlay_buttons["annotations"].setChecked(True)

# grab for review
v.viewport().update(); evwait(80)
v.viewport().grab().save(str(out / "anno_real.png"))

# ---- save, reload
evwait(800)
check("autosave wrote the database", A.database_path().exists() and not doc.dirty and doc.store.version() > 0,
      doc.store.version())
check("no GeoJSON files are written", not (A.data_dir() / "annotations").exists())
reader = A.AnnotationStore(A.database_path(), readonly=True)
check("database rows match the document", len(reader.live(doc.slide_key)) == doc.count(), len(reader.live(doc.slide_key)))
reader.close()
exp = out / "export_all.geojson"
lab.export_geojson(None, str(exp))
data = json.loads(exp.read_text(encoding="utf-8"))
f0 = data["features"][0]["properties"]
check("Export all layers: GeoJSON with QuPath-style properties", data["type"] == "FeatureCollection" and
      len(data["features"]) == doc.count() and f0["objectType"] == "annotation" and "classification" in f0)
exp1 = out / "export_layer.geojson"
lab.export_geojson(doc.layers[1], str(exp1))
check("Export layer: only that layer", len(json.loads(exp1.read_text(encoding="utf-8"))["features"]) == len(doc.layers[1].annos))
# a failing disk write is noticed, reported and retried
st = doc.store
st._fail_next = True
lab.set_active(0)
tool("rect")
drag(c + QPoint(-30, 250), c + QPoint(30, 300))
n_doc = doc.count()
evwait(2600)                                  # autosave 0.6 s, then the check 1.5 s later, then autosave again
evwait(1000); st.flush()
rd = A.AnnotationStore(A.database_path(), readonly=True)
check("failed write: reported, then saved on the retry", "Couldn't save annotations" in win.st_msg.text() or
      len(rd.live(doc.slide_key)) == n_doc, win.st_msg.text())
check("after the retry the database matches the document", len(rd.live(doc.slide_key)) == n_doc and st.failed() is None,
      (len(rd.live(doc.slide_key)), n_doc))
rd.close()
again = A.AnnotationStore(A.database_path()).load(real.path, real.mpp, real.name, (real.width, real.height), key=getattr(real, "anno_key", None))
check("reload: same layers, counts and areas",
      [(l.name, len(l.annos), round(l.area())) for l in again.layers] == [(l.name, len(l.annos), round(l.area())) for l in doc.layers])
# close and reopen in the app (a new window simulates a restart)
for s_ in list(win.open_slides):
    win.close_slide(s_)
evwait(50)
check("closing the last slide clears the Label tab", lab.doc is win._blank_doc and v.annotations.doc is None)
win2 = MainWindow(); win2.resize(1200, 800); win2.show(); evwait(200)
win2.open_slide(real); evwait(200)
d2 = win2.tools.annotate.doc
check("a fresh window loads the saved annotations", d2.count() == doc.count() and d2.slide_key == doc.slide_key, d2.count())
win2.close()

# ---- frame cost with many shapes (CMU-1, zoomed out and at 10x)
big = next(s for s in folder_slides(node) if s.name == "CMU-1.svs")
win.open_slide(big); evwait(200); wsi.TILES.wait(); evwait(200)
bd = lab.doc
import random
random.seed(3)
t0 = time.perf_counter()
for i in range(300):
    cx, cy = random.uniform(0, big.width), random.uniform(0, big.height)
    bd.add(A.ellipse(cx, cy, random.uniform(200, 900), random.uniform(200, 900)), "ellipse", layer=i % 3)
    bd.layers[i % 3].region()
t_add = (time.perf_counter() - t0) * 1000 / 300
check("adding a shape (incl. region update) is fast", t_add < 60, f"{t_add:.1f} ms per shape")


def frame():
    """Let one frame happen. (repaint() doesn't paint synchronously once the GPU layer composes the
    window, so frames are requested with update() and the event loop runs them, as in use.)"""
    v.viewport().update()
    evwait(35)


def frame_ms(n=10):
    ts = []
    for _ in range(n):
        frame()
        ts.append(v.annotations.stats.get("ms", 0))
    ts.sort()
    return ts[len(ts) // 2]


def pan_ms(steps=30, dx=40):
    """Pan in small steps (as while dragging): median and worst annotation time per frame."""
    ts = []
    for _ in range(steps):
        v.tile_item.note_motion()
        v.horizontalScrollBar().setValue(v.horizontalScrollBar().value() + dx)
        frame()
        ts.append(v.annotations.stats.get("ms", 0))
    ts.sort()
    return ts[len(ts) // 2], ts[-1]


v.fit(); evwait(100); frame_ms(2)
m_fit = frame_ms()
v.zoom_to_mag(10); evwait(200); frame_ms(2)
m_10 = frame_ms()
check("annotation drawing per frame (300 shapes, fit) under 8 ms", m_fit < 8, f"{m_fit:.2f} ms")
check("annotation drawing per frame (300 shapes, 10x) under 8 ms", m_10 < 8, f"{m_10:.2f} ms")
pm, pw = pan_ms()
check("panning at 10x: annotation time per frame, median under 4 ms", pm < 4, f"median {pm:.2f}, worst {pw:.2f} ms")
evwait(400); frame(); first = v.annotations.stats.get("ms", 0)
frame(); again = v.annotations.stats.get("ms", 0)
check("still view, tiles cached: under 3 ms", again < 3, f"first {first:.1f}, cached {again:.2f} ms")
v.viewport().grab().save(str(out / "anno_many.png"))
bd.dirty = False                               # don't leave 300 test shapes in a file

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info != "" else ""))
print(f"{sum(ok for _, ok, _ in res)} pass, {sum(not ok for _, ok, _ in res)} fail")
