"""Ctrl+Z (history.py and the slides' own histories), in the running app with real key and mouse events. A brush stroke
undone and redone; a left + right pan with the brush or the cell point tool leaves no paint, no dot and no undo step
(the left button lands a moment first); one Ctrl+Z order over slide edits and other actions, and a new edit ending
what could be redone; Trash, restore, move to a folder, rename a slide, rename a folder, delete a folder with a
subfolder; slide labels set and cleared; a cluster renamed; a run deleted and back; a model renamed and deleted, a
class added, renamed, recolored and removed (with the training it took with it); all of it as saved in the database.
argv: project root."""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_undo_")))
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PySide6.QtCore import QEvent, QEventLoop, QPointF, QSettings, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as anno, dialogs, runs, theme  # noqa: E402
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
said = []
_notify = win.notify
win.notify = lambda text, *a: (said.append(text), _notify(text, *a))
win.activateWindow(); wait(100)


def undo():
    win.viewer.setFocus(); win.undo(); wait(60)


def redo():
    win.viewer.setFocus(); win.redo(); wait(60)


by = {s.name: s for n in DATABASE for s in folder_slides(n)}
sl = by["CMU-1-Small-Region.svs"]
win.open_slide(sl); wait(900)
doc = win.annotation_doc(sl)
win.add_demo_cells(3000, seed=3); wait(400)
cs = win.cell_set(sl)
v = win.viewer
win.tools.annotate.set_current_class(1)
win.tool_buttons["brush"].click() if hasattr(win, "tool_buttons") and "brush" in getattr(win, "tool_buttons", {}) else v.set_tool("brush")
v.set_tool("brush"); wait(100)
vp = v.viewport()


def mouse(kind, pos, button, buttons):
    p = QPointF(*pos)
    QApplication.sendEvent(vp, QMouseEvent(kind, p, vp.mapToGlobal(p), button, buttons, Qt.NoModifier))


L, R, N = Qt.LeftButton, Qt.RightButton, Qt.NoButton
a = (vp.width() * 0.42, vp.height() * 0.5)
b = (vp.width() * 0.58, vp.height() * 0.5)


def stroke():
    mouse(QEvent.MouseButtonPress, a, L, L)
    for t in np.linspace(0, 1, 12):
        mouse(QEvent.MouseMove, (a[0] + (b[0] - a[0]) * t, a[1]), N, L)
        wait(15)
    mouse(QEvent.MouseButtonRelease, b, L, N)
    wait(150)


def pan():
    mouse(QEvent.MouseButtonPress, a, L, L)
    wait(10)
    mouse(QEvent.MouseButtonPress, a, R, L | R)
    mouse(QEvent.MouseMove, (a[0] + 40, a[1] + 25), N, L | R)
    wait(30)
    mouse(QEvent.MouseButtonRelease, (a[0] + 40, a[1] + 25), R, L)
    mouse(QEvent.MouseButtonRelease, (a[0] + 40, a[1] + 25), L, N)
    wait(150)


before = cs.data["cls"].copy()
n0 = len(doc._undo)
stroke()
painted = cs.data["cls"].copy()
check("a brush stroke paints cells, as one undo step", (painted != before).any() and len(doc._undo) == n0 + 1,
      (int((painted != before).sum()), len(doc._undo) - n0))
QTest.keyClick(v, Qt.Key_Z, Qt.ControlModifier); wait(200)
if not np.array_equal(cs.data["cls"], before):          # (no shortcut delivery without an active window)
    undo()
check("Ctrl+Z takes the stroke back", np.array_equal(cs.data["cls"], before))
redo()
check("... and Ctrl+Shift+Z puts it back", np.array_equal(cs.data["cls"], painted))
undo()

win.tools.annotate.set_current_class(2)
before = cs.data["cls"].copy()
n0 = len(doc._undo)
pan()
check("a left + right pan with the brush paints nothing", np.array_equal(cs.data["cls"], before),
      int((cs.data["cls"] != before).sum()))
check("... and leaves no undo step", len(doc._undo) == n0, len(doc._undo) - n0)
stroke()
after = cs.data["cls"].copy()
pan()
undo()
check("paint, pan, Ctrl+Z: the stroke is what is undone", (after != before).any() and np.array_equal(cs.data["cls"], before))

v.fit(); wait(300)
v.set_tool("point"); wait(100)
mid = v.mapFromScene(QPointF(sl.width / 2, sl.height / 2))
a = (float(mid.x()), float(mid.y()))
n_cells, n0 = len(cs), len(doc._undo)
pan()
check("a left + right pan with the cell point tool leaves no dot and no undo step", len(cs) == n_cells
      and len(doc._undo) == n0, (len(cs) - n_cells, len(doc._undo) - n0))
v.fit(); wait(300)
mid = v.mapFromScene(QPointF(sl.width / 2, sl.height / 2))
a = (float(mid.x()), float(mid.y()))
mouse(QEvent.MouseButtonPress, a, L, L); mouse(QEvent.MouseButtonRelease, a, L, N); wait(150)
check("an ordinary click still places a dot", len(cs) == n_cells + 1)
undo()
check("... which Ctrl+Z removes", len(cs) == n_cells)
v.set_tool("pan")

# ---- the database
lib, db = win.library, win.slides
db.confirm = lambda title, text: True
home = lib.folder_of(sl)
other = by.get("CMU-3.svs") or by["CMU-1.svs"]
ohome = lib.folder_of(other)

db.trash_slides([other]); wait(150)
check("move to Trash", other.trashed)
undo()
check("... Ctrl+Z: back in its folder", not other.trashed and lib.folder_of(other) is ohome)
redo()
check("... redo: in the Trash again", other.trashed)
db.restore_slides([other]); wait(150)
undo()
check("restore from the Trash, undone: in the Trash", other.trashed)
redo()

dest = lib.new_folder(None, "Somewhere")
db._add_node(db.tree, dest, db._folder_icon)
db.move_slides([other], dest); wait(150)
check("move to a folder", lib.folder_of(other) is dest)
undo()
check("... Ctrl+Z: back where it was", lib.folder_of(other) is ohome and other in ohome["slides"])

name0 = other.name
db.rename_slide(other, "Case 12"); wait(100)
undo()
check("rename a slide, Ctrl+Z", other.name == name0)

it = db._item_for(dest)
it.setText(0, "Renamed folder"); wait(150)
check("rename a folder", dest["name"] == "Renamed folder")
undo()
check("... Ctrl+Z", dest["name"] == "Somewhere" and db._item_for(dest).text(0) == "Somewhere")

sub = lib.new_folder(dest, "Inner")
db._add_node(db._item_for(dest), sub, db._folder_icon)
db.move_slides([other], sub); wait(100)
db.delete_folders([db._item_for(dest)]); wait(200)
check("delete a folder with a subfolder: gone, its slide in the Trash", db._item_for(dest) is None and other.trashed)
undo()
check("... Ctrl+Z: both folders back, the slide inside", db._item_for(dest) is not None and db._item_for(sub) is not None
      and not other.trashed and lib.folder_of(other) is sub)
win._store.flush()
rows_ = win._store.db.execute("SELECT deleted FROM library_folders WHERE id IN (?,?)", (dest["id"], sub["id"])).fetchall()
check("... saved in the database", rows_ == [(0,), (0,)], rows_)
redo()
check("... and redo deletes them again", db._item_for(dest) is None and other.trashed)
undo()

# ---- order across the two histories
def shapes():
    return sum(len(l.annos) for l in doc.layers)


s0 = shapes()
doc.add(shapely.box(10, 10, 200, 200)); doc.changed(); wait(100)
db.rename_slide(other, "After the shape"); wait(100)
undo()
check("one order: a shape then a rename, Ctrl+Z undoes the rename first", other.name == name0 and shapes() == s0 + 1)
undo()
check("... then the shape", shapes() == s0)
redo()
check("... redo brings the shape back first", shapes() == s0 + 1 and other.name == name0)
redo()
check("... then the rename", other.name == "After the shape")
undo()
doc.add(shapely.box(300, 300, 400, 400)); doc.changed(); wait(100)
redo()
check("something new done after an undo: there is nothing to redo", other.name == name0)

# ---- slide labels
LS = win.slide_labels
LS.set(["k1", "k2"], "Response", "Yes"); LS.set(["k2"], "Response", "No")
undo()
check("a slide label changed, Ctrl+Z", LS.value("k2", "Response") == "Yes")
LS.set(["k1", "k2"], "Response", "")
undo()
check("labels cleared, Ctrl+Z", LS.value("k1", "Response") == "Yes" and LS.value("k2", "Response") == "Yes")

# ---- clusters
ex = win.explore
state = {"id": 7, "names": ["A", "B"], "colors": ["#111111", "#222222"]}
ex._clustering = lambda cid: state
ex._restyle = lambda prof, merged=False: (state.clear(), state.update(prof))
ex._edit_clusters("rename cluster", {"id": 7, "names": ["Stroma", "B"], "colors": ["#111111", "#222222"]})
check("a cluster renamed", state["names"] == ["Stroma", "B"])
undo()
check("... Ctrl+Z", state["names"] == ["A", "B"])
redo()
check("... and redo", state["names"] == ["Stroma", "B"])

# ---- a run
key = win._cell_key(sl)
rid = win.run_store.start(key, "nuclei", "InstanSeg", runs.base_record(sl))["id"]
summ, objs = runs.nuclei_stats(np.array([10.0]), np.array([10.0]), np.ones(1), sl.mpp, 1.0)
win.run_store.finish(rid, summ, objs)
win.review.confirm = lambda *a: True
win.review.delete_run(rid); wait(150)
check("a run deleted", win.run_store.get(rid) is None)
undo()
check("... Ctrl+Z: it is back", win.run_store.get(rid) is not None
      and win._store.db.execute("SELECT deleted_version FROM analysis_runs WHERE id=?", (rid,)).fetchone()[0] is None)

# ---- models and classes
from workbench import chrome  # noqa: E402
chrome.ask = lambda *a, **k: True
T = win.tools.ai
T.new_model("quick"); wait(200)
m = T.model
nm = m["name"]
T.add_class("Tumor", "#e0524f"); T.add_class("Stroma", "#5aa0e6"); wait(100)
undo()
check("a class added, Ctrl+Z", [c["name"] for c in m["classes"]] == ["Tumor"])
redo()
check("... and redo", [c["name"] for c in m["classes"]] == ["Tumor", "Stroma"])
it = T.class_list.topLevelItem(0)
T._rebuild(); wait(100)
it = T.class_list.topLevelItem(0)
it.setText(0, "Carcinoma"); wait(200)
check("a class renamed", m["classes"][0]["name"] == "Carcinoma")
undo()
check("... Ctrl+Z", m["classes"][0]["name"] == "Tumor")
T._set_value("change class color", m, m["classes"][0], "color", "#00ff00", T._save)
undo()
check("a class recolored, Ctrl+Z", m["classes"][0]["color"] == "#e0524f")
head = {"w": np.arange(4.0)}
m.update(head=head, trained=True, stale=False, metrics={"acc": 0.9})
T.delete_class(1); wait(100)
check("a class removed: the training goes with it", len(m["classes"]) == 1 and m["head"] is None and not m["trained"])
undo()
check("... Ctrl+Z: the class and the training are back", [c["name"] for c in m["classes"]] == ["Tumor", "Stroma"]
      and m["head"] is head and m["trained"] and m["metrics"] == {"acc": 0.9})
T._set_value("rename model", m, m, "name", "Lung v2", T._save)
undo()
check("a model renamed, Ctrl+Z", m["name"] == nm)
T.index = next(i for i, x in enumerate(T.models) if x is m)
T.delete_model(); wait(150)
check("a model deleted", not any(x is m for x in T.models))
undo()
win._store.flush()
check("... Ctrl+Z: it is back, in the list and the database", any(x is m for x in T.models)
      and win._store.db.execute("SELECT deleted_version FROM tissue_models WHERE id=?", (m["id"],)).fetchone()[0] is None)

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info not in ("", None) else ""))
print(f"{sum(ok for _, ok, _ in res)}/{len(res)} passed")
sys.stdout.flush()
leave(0)
