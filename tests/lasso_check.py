"""Lasso select in the running app: drawing a loop selects every shape it touches (inside it or only
partly; not the ones it misses), Shift adds, Ctrl removes, a click picks one shape, Esc drops a loop being
drawn, a left + right pan drops it too, shapes in other layers are left (one layer at a time), and
the selection then works with Delete, Ctrl+= and the right-click menu. argv: project root, output folder."""
import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_lasso_")
from PySide6.QtCore import QEventLoop, QPoint, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QContextMenuEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as A, widgets as WG, theme  # noqa: E402
A.START_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # written for slides that started with these
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
v = win.viewer; v.animate = False
lab = win.tools.annotate
notes = []
_notify = win.notify
win.notify = lambda text, ms=3500: (notes.append(text), _notify(text, ms))
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(sl); wait(400)
v.fit(); wait(100)
doc = lab.doc
W, H = sl.width, sl.height
# a cluster of rectangles like the screenshot, inside the area x 0.2-0.8, y 0.2-0.8 ...
inside = []
for fx, fy, fw, fh in ((.25, .25, .08, .05), (.38, .22, .12, .08), (.30, .40, .07, .06), (.45, .45, .15, .10),
                       (.62, .32, .14, .09), (.33, .58, .06, .07), (.66, .62, .06, .05)):
    inside.append(doc.add(A.rectangle(W * fx, H * fy, W * (fx + fw), H * (fy + fh)), "rectangle", layer=0))
# ... one far outside, one crossing the loop's line, one inside but in another layer
outside = doc.add(A.rectangle(W * .02, H * .02, W * .08, H * .06), "rectangle", layer=0)
crossing = doc.add(A.rectangle(W * .80, H * .45, W * .95, H * .55), "rectangle", layer=0)
other = doc.add(A.rectangle(W * .50, H * .65, W * .55, H * .70), "rectangle", layer=1)
lab.set_active(0); wait(30)

btn = next(b for b in win.tool_buttons if b.toolTip().startswith("Lasso select"))
btn.click(); wait(20)
check("Lasso button picks the lasso tool", v._tool == "lasso" and btn.isChecked())
v.setFocus()


def vp(x, y):
    p = v.mapFromScene(QPointF(x, y))
    return QPoint(p.x(), p.y())


def loop_pts(cx, cy, rx, ry, n=60):
    """A hand-drawn-looking loop: an ellipse with a wobble, not quite closed."""
    return [vp(cx + rx * (1 + .04 * math.sin(7 * t)) * math.cos(t), cy + ry * (1 + .04 * math.cos(5 * t)) * math.sin(t))
            for t in (2 * math.pi * i / n * 0.97 for i in range(n + 1))]


def lasso(pts, mods=Qt.NoModifier, shot=None):
    w = v.viewport()
    QTest.mousePress(w, Qt.LeftButton, mods, pts[0])
    for p in pts[1:]:
        QTest.mouseMove(w, p)
    if shot:
        v.viewport().grab().save(str(out / shot))
    QTest.mouseRelease(w, Qt.LeftButton, mods, pts[-1]); wait(30)


def sel():
    return set(map(id, lab.selected_annotations()))


ids = lambda xs: set(map(id, xs))  # noqa: E731
big_loop = loop_pts(W * .50, H * .48, W * .33, H * .34)
lasso(big_loop, shot="lasso_drawing.png")
caught = inside + [crossing]
check("drawing a loop selects every shape it touches: those inside it and the one it only partly covers",
      sel() == ids(caught), (len(sel()), len(caught)))
check("not the one it doesn't reach", id(outside) not in sel())
check("not the one in another layer (the lasso works in the active layer only)", id(other) not in sel())
check("the loop is gone after drawing", v._lasso is None)

# with the other layer active, the same loop picks only its shape
lab.set_active(1); wait(20)
lasso(big_loop)
check("with the other layer active, the same loop selects only that layer's shape", sel() == {id(other)})
lab.set_active(0); wait(20)
lasso(big_loop)

# Ctrl removes, Shift adds
small_loop = loop_pts(W * .29, H * .275, W * .07, H * .06)
lasso(small_loop, Qt.ControlModifier)
check("Ctrl + lasso takes shapes out of the selection", sel() == ids(caught[1:]), len(sel()))
lasso(small_loop, Qt.ShiftModifier)
check("Shift + lasso adds them back", sel() == ids(caught), len(sel()))
lasso(loop_pts(W * .05, H * .04, W * .02, H * .015), Qt.ShiftModifier)
check("Shift + a small loop over just part of another shape adds it", sel() == ids(caught + [outside]))
lasso(loop_pts(W * .5, H * .9, W * .03, H * .03))
check("a loop around nothing clears the selection", sel() == set())

# a click with the lasso picks one shape
QTest.mouseClick(v.viewport(), Qt.LeftButton, Qt.NoModifier, vp(W * .52, H * .50)); wait(20)
check("a click with the lasso picks the shape there", sel() == {id(inside[3])})

# Esc drops a loop being drawn; a left + right pan drops it too
w = v.viewport()
QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, big_loop[0])
for p in big_loop[1:30]:
    QTest.mouseMove(w, p)
QTest.keyClick(w, Qt.Key_Escape); wait(10)
QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, big_loop[30]); wait(20)
check("Esc while drawing drops the loop (selection unchanged)", v._lasso is None and sel() == {id(inside[3])})
QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, big_loop[0])
for p in big_loop[1:20]:
    QTest.mouseMove(w, p)
QTest.mousePress(w, Qt.RightButton, Qt.NoModifier, big_loop[20])
QTest.mouseRelease(w, Qt.RightButton, Qt.NoModifier, big_loop[20])
QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, big_loop[20]); wait(20)
check("a left + right pan drops the loop", v._lasso is None and sel() == {id(inside[3])})

# what you can do with a lasso selection
lasso(big_loop)
n0 = len(doc.layers[0].annos)
areas = [a.geom.area for a in lab.selected_annotations()]
QTest.keyClick(v.viewport(), Qt.Key_Equal, Qt.ControlModifier); wait(20)
grown = [a.geom.area for a in lab.selected_annotations()]
check("Ctrl+= expands every selected shape", len(grown) == len(areas) and
      all(g > a for g, a in zip(sorted(grown), sorted(areas))), (areas, grown))
shown = []


class _M:
    def __init__(self, m):
        self.m = m

    def exec(self, *a):
        shown.append([x.text().split("\t")[0] for x in self.m.actions()])


orig = WG._menu
WG._menu = lambda *a: _M(orig(*a))
pos = vp(W * .52, H * .50)
QTest.mousePress(v.viewport(), Qt.RightButton, Qt.NoModifier, pos)     # a real right-click: press, release,
QTest.mouseRelease(v.viewport(), Qt.RightButton, Qt.NoModifier, pos)   # then Windows' context-menu event
v.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Mouse, pos, v.viewport().mapToGlobal(pos)))
WG._menu = orig
check("right-click with the lasso: the menu for the whole selection",
      shown and shown[-1][-1].startswith(f"Delete {len(caught)} annotations"), shown[-1][-3:] if shown else None)
v.setFocus()
QTest.keyClick(v.viewport(), Qt.Key_Delete); wait(30)
check("Delete removes them all", len(doc.layers[0].annos) == n0 - len(caught), len(doc.layers[0].annos))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("one Ctrl+Z brings them all back", len(doc.layers[0].annos) == n0)

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
win.close()
sys.exit(0 if all(o for _, o, _ in res) else 1)
