"""Undo/redo in the running app: real keys (Ctrl+Z, Ctrl+Shift+Z, Ctrl+Y), mouse drawing, Delete key,
per-slide history, mid-polygon corner undo, text boxes keep their own Ctrl+Z, saved result on disk.
argv: project root, output folder."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]); out.mkdir(exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_undoapp_")
from PySide6.QtCore import QPoint, QRectF, Qt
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
notes = []
_notify = win.notify
win.notify = lambda text, ms=3500: (notes.append(text), _notify(text, ms))


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def tool(key):
    order = ["poly", "freehand", "rect", "oval"]
    win._select_tool(key, win.tool_buttons[order.index(key)])


def drag(a, b, steps=10, mods=Qt.NoModifier):
    w = v.viewport()
    QTest.mousePress(w, Qt.LeftButton, mods, a)
    for i in range(1, steps + 1):
        QTest.mouseMove(w, QPoint(round(a.x() + (b.x() - a.x()) * i / steps), round(a.y() + (b.y() - a.y()) * i / steps)))
    QTest.mouseRelease(w, Qt.LeftButton, mods, b)
    evwait(30)


def click(p):
    QTest.mouseClick(v.viewport(), Qt.LeftButton, Qt.NoModifier, p)
    evwait(10)


def key(seq_key, mods=Qt.ControlModifier, target=None):
    QTest.keyClick(target or v.viewport(), seq_key, mods)
    evwait(20)


def undo():
    key(Qt.Key_Z)


def redo_shift():
    key(Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)


def redo_y():
    key(Qt.Key_Y)


node = next(n for n in DATABASE if n["name"].startswith("Sample slides"))
real = next(s for s in folder_slides(node) if s.name.startswith("CMU-1-Small-Region"))
win.open_slide(real); evwait(200); wsi.TILES.wait(); evwait(100)
doc = lab.doc
v.setFocus(); evwait(20)
sr = v.mapFromScene(QRectF(0, 0, real.width, real.height)).boundingRect()
c = sr.center()

# ---- draw 4 shapes with the mouse
tool("rect")
for k in range(4):
    a = c + QPoint(-260 + k * 130, -60)
    drag(a, a + QPoint(100, 100))
check("4 rectangles drawn", len(doc.layers[0].annos) == 4, len(doc.layers[0].annos))
check("table lists 4", lab.table.rowCount() == 4)
area4 = doc.layers[0].area()

undo()
check("Ctrl+Z removes the last shape", len(doc.layers[0].annos) == 3 and lab.table.rowCount() == 3)
check("says what was undone", notes and notes[-1] == "Undid: draw rectangle", notes[-1:])
undo(); undo()
check("two more Ctrl+Z -> one shape left", len(doc.layers[0].annos) == 1 and lab.table.rowCount() == 1)
redo_shift()
check("Ctrl+Shift+Z redoes one", len(doc.layers[0].annos) == 2)
redo_y()
redo_y()
check("Ctrl+Y redoes the rest", len(doc.layers[0].annos) == 4 and abs(doc.layers[0].area() - area4) < 1e-6)
redo_y()
check("extra redo does nothing", len(doc.layers[0].annos) == 4)

# ---- delete several with the Delete key, undo
lab.table.selectAll(); evwait(10)
lab.table.clearSelection()
for r in (0, 2):
    lab.table.selectRow(r) if r == 0 else None
from PySide6.QtCore import QItemSelectionModel
sm = lab.table.selectionModel()
sm.clearSelection()
for r in (0, 1, 2):
    sm.select(lab.table.model().index(r, 0), QItemSelectionModel.Select | QItemSelectionModel.Rows)
evwait(10)
v.setFocus()
QTest.keyClick(v.viewport(), Qt.Key_Delete); evwait(20)
check("Delete removes the 3 selected", len(doc.layers[0].annos) == 1, len(doc.layers[0].annos))
undo()
check("one Ctrl+Z brings all 3 back", len(doc.layers[0].annos) == 4 and abs(doc.layers[0].area() - area4) < 1e-6)

# ---- an Alt cut and a move via the Label tab
a0 = c + QPoint(-260, -60)
drag(a0 + QPoint(20, 20), a0 + QPoint(60, 60), mods=Qt.AltModifier)
check("Alt + rectangle cut a hole: smaller area, same 4 shapes", doc.layers[0].area() < area4
      and len(doc.layers[0].annos) == 4, doc.layers[0].area() / area4)
undo()
check("undo the cut", abs(doc.layers[0].area() - area4) < 1e-6 and len(doc.layers[0].annos) == 4)
sm.clearSelection()
sm.select(lab.table.model().index(0, 0), QItemSelectionModel.Select | QItemSelectionModel.Rows)
lab.move_selected(1)
check("moved one to Stroma", len(doc.layers[0].annos) == 3 and len(doc.layers[1].annos) == 1)
undo()
check("undo move", len(doc.layers[0].annos) == 4 and len(doc.layers[1].annos) == 0 and doc.active == 0)

# ---- delete layer, undo
lab.delete_layer()
check("layer deleted", [l.name for l in doc.layers] == ["Stroma", "Necrosis"])
undo()
check("undo layer delete: layer and its shapes back, selected again",
      [l.name for l in doc.layers] == ["Tumor", "Stroma", "Necrosis"] and len(doc.layers[0].annos) == 4
      and lab.layer_combo.currentText() == "Tumor" and doc.active == 0)

# ---- polygon in progress: Ctrl+Z takes back a corner, not a shape
tool("poly")
pts = [c + QPoint(-100, 150), c + QPoint(0, 150), c + QPoint(50, 220), c + QPoint(-80, 240)]
for p in pts:
    click(p)
n_corners = len(v._sketch["pts"]) if v._sketch else 0
undo()
check("mid-polygon Ctrl+Z removes the last corner", v._sketch is not None and len(v._sketch["pts"]) == n_corners - 1
      and len(doc.layers[0].annos) == 4, (n_corners, v._sketch and len(v._sketch["pts"])))
redo_y()
check("redo is ignored while drawing", len(doc.layers[0].annos) == 4 and v._sketch is not None)
QTest.keyClick(v.viewport(), Qt.Key_Return); evwait(20)
check("finish polygon", len(doc.layers[0].annos) == 5 and doc.layers[0].annos[-1].kind == "polygon")
undo()
check("then Ctrl+Z removes the whole polygon", len(doc.layers[0].annos) == 4)

# ---- text box keeps its own undo
lab.rename_layer(); evwait(20)
le = lab.layer_combo.lineEdit()
QTest.keyClicks(le, "Abc"); evwait(10)
QTest.keyClick(le, Qt.Key_Z, Qt.ControlModifier); evwait(20)
check("Ctrl+Z inside the rename box edits the text, not the annotations", len(doc.layers[0].annos) == 4)
le.setText("Carcinoma"); QTest.keyClick(le, Qt.Key_Return); evwait(50)   # a real rename (the same name records nothing)
check("renamed", doc.layers[0].name == "Carcinoma")
v.setFocus(); evwait(10)
undo()
check("Ctrl+Z undoes the rename", doc.layers[0].name == "Tumor" and lab.layer_combo.currentText() == "Tumor")
redo_y(); undo()

# ---- per-slide history
other = next(s for s in folder_slides(node) if s.is_real and s is not real)
win.open_slide(other); evwait(200); wsi.TILES.wait(); evwait(50)
doc2 = lab.doc
check("other slide open", doc2 is not doc)
undo()
check("says nothing to undo", notes[-1] == "Nothing to undo", notes[-1:])
check("Ctrl+Z on a slide with no edits does nothing (first slide untouched)",
      doc2.count() == 0 and len(doc.layers[0].annos) == 4)
tool("rect")
sr2 = v.mapFromScene(QRectF(0, 0, other.width, other.height)).boundingRect()
drag(sr2.center(), sr2.center() + QPoint(80, 80))
check("drew on the second slide", doc2.count() == 1)
win.open_slide(real); evwait(150)
undo()
check("back on slide 1, Ctrl+Z undoes slide 1's edit only", len(doc.layers[0].annos) == 3 and doc2.count() == 1)

# ---- saved state on disk
win.save_annotations(); doc.store.flush()
evwait(50)
st = A.AnnotationStore(A.database_path(), readonly=True)
d_disk = st.load(real.path, real.mpp, real.name, (real.width, real.height), key=getattr(real, "anno_key", None))
check("database matches the screen after all that", [(l.name, [(a.id, a.geom.wkb) for a in l.annos]) for l in d_disk.layers]
      == [(l.name, [(a.id, a.geom.wkb) for a in l.annos]) for l in doc.layers])
rows = st.db.execute("SELECT count(*), count(DISTINCT id) FROM annotations WHERE slide=?", (doc.slide_key,)).fetchone()
check("no duplicate rows from undo/redo", rows[0] == rows[1])
st.db.close()

v.viewport().grab().save(str(out / "undo_app.png"))
for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
win.close()
