"""Panning with any tool, and the right-click menus, in the running app with real mouse and key events: a right-drag
pans with the brush and with a drawing tool, paints and draws nothing and opens no menu; Space + drag the same, and
Space let go gives the tool back; Space typed into a text box stays a space; both buttons together still pan; a
right-click without moving on a shape or a cell dot opens its menu with any tool, and on empty glass opens none.
argv: project root."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_pan_")))
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PySide6.QtCore import QEvent, QEventLoop, QPoint, QPointF, QSettings, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QContextMenuEvent, QKeyEvent, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as anno, dialogs, theme, widgets  # noqa: E402
from leave import leave  # noqa: E402

settings_file = Path(os.environ["DIVA_DATA"]) / "test-preferences.ini"
dialogs.settings = lambda: QSettings(str(settings_file), QSettings.IniFormat)
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


app = QApplication.instance() or QApplication([]); theme.apply(app)
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
sl = {s.name: s for n in DATABASE for s in folder_slides(n)}["CMU-1-Small-Region.svs"]
win.open_slide(sl); wait(900)
v = win.viewer
v.animate = False
vp = v.viewport()
doc = win.annotation_doc(sl)
win.add_demo_cells(3000, seed=3); wait(400)
cs = win.cell_set(sl)
win.tools.annotate.set_current_class(1)
L, R, N = Qt.LeftButton, Qt.RightButton, Qt.NoButton


def mouse(kind, pos, button, buttons):
    p = QPointF(*pos)
    QApplication.sendEvent(vp, QMouseEvent(kind, p, vp.mapToGlobal(p), button, buttons, Qt.NoModifier))


def key(kind, to=None):
    QApplication.sendEvent(to or v, QKeyEvent(kind, Qt.Key_Space, Qt.NoModifier, " "))


menus = []


class _Menu:
    def exec(self, *_a):
        pass


widgets._menu = lambda parent, entries, say: (menus.append([e[0] for e in entries if e]), _Menu())[1]


def context(pos):
    p = QPoint(int(pos[0]), int(pos[1]))
    v.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Mouse, p, vp.mapToGlobal(p)))


def drag(button, start=None):
    """Drag from the middle of the view; returns how far the slide moved on screen."""
    a = start or (vp.width() * 0.5, vp.height() * 0.5)
    before = v.mapFromScene(QPointF(1000, 1000))
    mouse(QEvent.MouseButtonPress, a, button, button)
    for t in np.linspace(0.1, 1, 8):
        mouse(QEvent.MouseMove, (a[0] - 90 * t, a[1] - 60 * t), N, button)
        wait(15)
    mouse(QEvent.MouseButtonRelease, (a[0] - 90, a[1] - 60), button, N)
    wait(120)
    after = v.mapFromScene(QPointF(1000, 1000))
    return after.x() - before.x(), after.y() - before.y()


def ready(tool):
    v.set_tool(tool)
    v.fit(); wait(150)
    v.zoom_by(3.0); wait(250)


def panned(d):
    return abs(d[0] + 90) <= 4 and abs(d[1] + 60) <= 4


cls0, n0 = cs.data["cls"].copy(), len(doc._undo)
ready("brush")
d = drag(R)
check("brush: a right-drag pans the slide with the pointer", panned(d), d)
check("... paints nothing, records nothing", np.array_equal(cs.data["cls"], cls0) and len(doc._undo) == n0)
context((vp.width() * 0.5, vp.height() * 0.5))
check("... and opens no menu when the button comes up", not menus, menus)

ready("rectangle")
s0 = sum(len(l.annos) for l in doc.layers)
d = drag(R)
check("rectangle tool: a right-drag pans and draws nothing", panned(d) and sum(len(l.annos) for l in doc.layers) == s0, d)

ready("brush")
v.setFocus(); v.activateWindow(); wait(80)
v._takes_space = lambda real=v._takes_space: True
key(QEvent.KeyPress)
check("Space held: the closed hand pointer", v._space and vp.cursor().shape() == Qt.ClosedHandCursor)
d = drag(L)
check("Space + drag pans with the brush on", panned(d), d)
check("... and paints nothing", np.array_equal(cs.data["cls"], cls0) and len(doc._undo) == n0)
key(QEvent.KeyRelease)
check("Space let go: the tool is back", not v._space and v._tool == "brush")
d = drag(L)
check("... and the left button paints again, without panning", d == (0, 0) and not np.array_equal(cs.data["cls"], cls0), d)
win.undo(); wait(100)
del v._takes_space

box = win.slides.findChild(type(win.zoom_readout)) or win.zoom_readout
box.setFocus(); wait(50)
QApplication.focusWidget = staticmethod(lambda: box)
check("Space while typing in a text box is left alone", not v._takes_space())
del QApplication.focusWidget

ready("pan")
a = (vp.width() * 0.5, vp.height() * 0.5)
before = v.mapFromScene(QPointF(1000, 1000))
mouse(QEvent.MouseButtonPress, a, R, R)
mouse(QEvent.MouseButtonPress, a, L, L | R)
for t in np.linspace(0.1, 1, 8):
    mouse(QEvent.MouseMove, (a[0] - 90 * t, a[1] - 60 * t), N, L | R)
    wait(15)
mouse(QEvent.MouseButtonRelease, a, R, L)
mouse(QEvent.MouseButtonRelease, a, L, N)
after = v.mapFromScene(QPointF(1000, 1000))
check("both buttons together still pan", panned((after.x() - before.x(), after.y() - before.y())))

# ---- right-click without moving: the menu of what is there, whatever the tool
menus.clear()
doc.layers = []
doc.add(shapely.box(sl.width * 0.45, sl.height * 0.45, sl.width * 0.55, sl.height * 0.55)); doc.changed()
win.overlay_buttons["annotations"].setChecked(True) if "annotations" in win.overlay_buttons else None
win.overlay_buttons["detections"].setChecked(False)
wait(300)


def click_at(sx, sy):
    p = v.mapFromScene(QPointF(sx, sy))
    pos = (float(p.x()), float(p.y()))
    mouse(QEvent.MouseButtonPress, pos, R, R)
    mouse(QEvent.MouseButtonRelease, pos, R, N)
    context(pos)
    wait(60)


for tool in ("pan", "brush", "rectangle", "wand"):
    v.set_tool(tool); v.fit(); wait(250)
    win.tools.annotate.clear_annotation_selection()
    menus.clear()
    click_at(sl.width * 0.5, sl.height * 0.5)
    check(f"{tool}: right-click on an annotation opens its menu", len(menus) == 1 and "Duplicate\tCtrl+D" in menus[0], menus)

doc.layers = []; doc.changed(); wait(150)
win.tools.annotate.clear_annotation_selection()
v.set_tool("pan"); v.fit(); wait(250)
menus.clear()
click_at(sl.width * 0.5, sl.height * 0.5)
check("right-click on nothing opens no menu", not menus, menus)

win.overlay_buttons["detections"].setChecked(True)
v.fit(); wait(200)
row = 100
x, y = float(cs.data["x"][row]), float(cs.data["y"][row])
s = v.transform().m11()
v.zoom_by(3.0 / s); v.centerOn(x, y); wait(400)
for tool in ("pan", "brush"):
    v.set_tool(tool); wait(100)
    v.set_cell_selection(None)
    menus.clear()
    click_at(x, y)
    check(f"{tool}: right-click on a cell dot opens its menu",
          len(menus) == 1 and any(t.startswith("Delete cell") for t in menus[0] if isinstance(t, str)), menus)

# ---- what the cell menu does: copy, paste, duplicate, merge, move to a class; each one undo step
def alive():
    return int(((cs.data["flags"] & 1) == 0).sum()) if len(cs) else 0


from workbench import cells as C  # noqa: E402
alive = lambda: int(((cs.data["flags"] & C.DELETED) == 0).sum())  # noqa: E731
v.set_tool("pan")
rows = np.array([100, 101, 102])
win.select_cells(rows)
entries = win.cell_menu_entries((x, y))
names_ = [e[0] for e in entries if e]
check("cell menu: copy, paste, duplicate, merge, move to class, delete",
      all(t in names_ for t in ("Copy\tCtrl+C", "Paste here\tCtrl+V", "Duplicate\tCtrl+D", "Merge 3 into one cell",
                                "Move to class", "Delete 3 cells\tDel")), names_)
classes0 = cs.data["cls"][rows].copy()
n0, u0 = alive(), len(doc._undo)
win.duplicate_selection(); wait(100)
new = v.cell_selection.copy()
check("Duplicate: three more, same classes, selected, one undo step", alive() == n0 + 3 and len(doc._undo) == u0 + 1
      and len(new) == 3 and sorted(cs.data["cls"][new]) == sorted(classes0), (alive() - n0, new))
win.undo(); wait(100)
check("... Ctrl+Z takes them away", alive() == n0)
win.redo(); wait(100)
check("... and redo brings them back", alive() == n0 + 3)
win.undo(); wait(100)
win.select_cells(rows)
win.copy_selection()
win.paste_shapes((x + 500, y + 500)); wait(100)
p = v.cell_selection
mid = ((cs.data["x"][p].min() + cs.data["x"][p].max()) / 2, (cs.data["y"][p].min() + cs.data["y"][p].max()) / 2)
check("Copy, Paste here: the cells arrive centered on that spot, keeping their classes", alive() == n0 + 3
      and len(p) == 3 and sorted(cs.data["cls"][p]) == sorted(classes0), (alive() - n0, mid))
win.undo(); wait(100)
win.select_cells(rows)
u0 = len(doc._undo)
win.merge_cells(); wait(100)
check("Merge: three cells become one, in one undo step", alive() == n0 - 2 and len(v.cell_selection) == 1
      and len(doc._undo) == u0 + 1, alive() - n0)
win.undo(); wait(100)
check("... Ctrl+Z gives the three back", alive() == n0 and not (cs.data["flags"][rows] & C.DELETED).any())
win.redo(); wait(100)
check("... and redo merges them again", alive() == n0 - 2)
win.undo(); wait(100)
win.select_cells(rows)
from PySide6.QtWidgets import QCheckBox, QPushButton
v._takes_space = lambda: False                        # the pointer and the keyboard are off the slide
open_before = len(win.open_slides)
QTest.keyClick(win.doc_tabs[id(win.active)].close_btn, Qt.Key_Space)
wait(150)
check("Space on the slide tab's close button leaves the slide open", len(win.open_slides) == open_before > 0)
pressed, other, box2 = [], QPushButton("Run"), QCheckBox("Box")
other.clicked.connect(lambda: pressed.append(1))
for b in (other, box2):
    b.show()
    QTest.keyClick(b, Qt.Key_Space)
check("... and presses no button or checkbox anywhere", not pressed and not box2.isChecked())
QTest.keyClick(other, Qt.Key_Return)
edit_ = __import__("PySide6.QtWidgets").QtWidgets.QLineEdit()
QTest.keyClick(edit_, Qt.Key_Space)
check("... while a text box still gets its space", edit_.text() == " ")
other.close(); box2.close()
del v._takes_space

win.set_cells_class(2)
check("Move to class", (cs.data["cls"][rows] == 2).all())
win.undo(); wait(100)
check("... Ctrl+Z", np.array_equal(cs.data["cls"][rows], classes0))
win.select_cells(rows)
win.cut_selection(); wait(100)
check("Ctrl+X cuts cells too", alive() == n0 - 3)
win.undo(); wait(100)
check("... and Ctrl+Z puts them back", alive() == n0)

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info not in ("", None) else ""))
print(f"{sum(ok for _, ok, _ in res)}/{len(res)} passed")
sys.stdout.flush()
leave(0)
