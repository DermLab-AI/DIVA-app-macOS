"""The ruler tool, in the running app with real mouse events: a drag measures (one undo step), a click measures
nothing, Shift snaps the angle, an end can be dragged to adjust and the middle to move, Delete removes the selected
one, Escape drops one being dragged, Ctrl+Z / redo, the length shown (µm, mm), saved in the database and read back,
and in the GeoJSON export (and back). Saves a picture of the slide with a measurement to the output folder.
argv: project root, output folder."""
import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp(prefix="diva_ruler_out_"))
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_ruler_")))
from PySide6.QtCore import QEvent, QEventLoop, QPointF, QSettings, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as anno, dialogs, theme  # noqa: E402
from workbench.ruler_tool import format_length  # noqa: E402
from leave import leave  # noqa: E402

settings_file = Path(os.environ["DIVA_DATA"]) / "test-preferences.ini"
dialogs.settings = lambda: QSettings(str(settings_file), QSettings.IniFormat)
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


check("lengths read well", [format_length(u, 0) for u in (None, 12.34, 456.7, 1234, 12345, 123456)]
      == ["0 px", "12.3 µm", "457 µm", "1.23 mm", "12.3 mm", "123 mm"],
      [format_length(u, 0) for u in (None, 12.34, 456.7, 1234, 12345, 123456)])

app = QApplication.instance() or QApplication([]); theme.apply(app)
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
win.activateWindow(); wait(100)
said = []
_notify = win.notify
win.notify = lambda text, *a: (said.append(text), _notify(text, *a))
by = {s.name: s for n in DATABASE for s in folder_slides(n)}
sl = by["CMU-1-Small-Region.svs"]
win.open_slide(sl); wait(900)
doc = win.annotation_doc(sl)
v = win.viewer
vp = v.viewport()
v.fit(); wait(300)
check("the ruler tool is on the toolbar", "ruler" in {b.property("key") or "" for b in win.tool_buttons} or
      any(b.toolTip().startswith("Ruler") for b in win.tool_buttons))
next(b for b in win.tool_buttons if b.toolTip().startswith("Ruler")).click(); wait(100)
check("clicking it picks the ruler", v._tool == "ruler")

L, N = Qt.LeftButton, Qt.NoButton


def mouse(kind, pos, button, buttons, mods=Qt.NoModifier):
    p = QPointF(*pos)
    QApplication.sendEvent(vp, QMouseEvent(kind, p, vp.mapToGlobal(p), button, buttons, mods))


def drag(a, b, mods=Qt.NoModifier, steps=8):
    mouse(QEvent.MouseButtonPress, a, L, L, mods)
    for i in range(1, steps + 1):
        t = i / steps
        mouse(QEvent.MouseMove, (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t), N, L, mods)
        wait(10)
    mouse(QEvent.MouseButtonRelease, b, L, N, mods)
    wait(80)


def screen(r):
    vt = v.viewportTransform()
    return (vt.map(QPointF(r.x0, r.y0)), vt.map(QPointF(r.x1, r.y1)))


cx, cy = vp.width() * 0.5, vp.height() * 0.5
k = v.transform().m11()
mpp = doc.mpp
n0 = len(doc._undo)
drag((cx - 100, cy), (cx + 100, cy))
check("a drag makes one measurement, as one undo step", len(doc.rulers) == 1 and len(doc._undo) == n0 + 1,
      (len(doc.rulers), len(doc._undo) - n0))
r = doc.rulers[0]
expect = 200 / k
check("its length is the dragged distance in slide pixels", abs(r.length - expect) < 3, (r.length, expect))
if mpp:
    check("... and in µm", abs(doc.length_um(r) - expect * mpp) < 3 * mpp, (doc.length_um(r), mpp))
check("it is selected", v.selected_rulers() == [r])

n = len(doc._undo)
mouse(QEvent.MouseButtonPress, (cx, cy + 150), L, L); mouse(QEvent.MouseButtonRelease, (cx, cy + 150), L, N); wait(60)
check("a click on empty slide measures nothing and adds no step", len(doc.rulers) == 1 and len(doc._undo) == n)
check("... and lets go of the selection", not v.selected_rulers())

n = len(doc._undo)
drag((cx - 100, cy + 100), (cx + 60, cy + 175), Qt.ShiftModifier)
r2 = doc.rulers[-1]
ang = math.degrees(math.atan2(r2.y1 - r2.y0, r2.x1 - r2.x0))
check("Shift snaps the angle to 15° steps", len(doc.rulers) == 2 and abs(ang / 15 - round(ang / 15)) < 1e-6, ang)
check("... of the same length as dragged", abs(r2.length * k - math.hypot(160, 75)) < 4, r2.length * k)

# adjust an end: drag the right end of the first measurement
n = len(doc._undo)
before = doc.rulers[0]
drag((cx + 100, cy), (cx + 100, cy - 60))
adj = doc.rulers[0]
check("dragging an end adjusts it, one step", len(doc.rulers) == 2 and len(doc._undo) == n + 1
      and (adj.x0, adj.y0) == (before.x0, before.y0) and abs(adj.y1 - (before.y1 - 60 / k)) < 2, (adj.x1, adj.y1))
# move: drag the middle of the first
n = len(doc._undo)
a, b = screen(doc.rulers[0])
mid = ((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
before = doc.rulers[0]
drag(mid, (mid[0] + 30, mid[1] + 40))
mv = doc.rulers[0]
check("dragging the middle moves it, same length, one step", len(doc._undo) == n + 1
      and abs(mv.length - before.length) < 1e-6 and abs((mv.x0 - before.x0) - 30 / k) < 2, (mv.x0, before.x0))

# Escape drops one being dragged
n = len(doc._undo)
mouse(QEvent.MouseButtonPress, (cx - 200, cy - 150), L, L)
mouse(QEvent.MouseMove, (cx - 100, cy - 120), N, L); wait(30)
check("a measurement being dragged is not stored yet", v._ruler is not None and len(doc.rulers) == 2)
v.setFocus(); QTest.keyClick(v, Qt.Key_Escape); wait(30)
mouse(QEvent.MouseButtonRelease, (cx - 100, cy - 120), L, N); wait(30)
check("Escape drops it", v._ruler is None and len(doc.rulers) == 2 and len(doc._undo) == n, (v._ruler, len(doc.rulers)))

# picture
shot = v.grab()
out.mkdir(parents=True, exist_ok=True)
shot.save(str(out / "ruler.png"))

# undo / redo
win.undo(); wait(60)
check("Ctrl+Z puts the move back", abs(doc.rulers[0].x0 - before.x0) < 1e-6)
win.undo(); wait(60)
win.undo(); wait(60)
check("Ctrl+Z takes back the second measurement", len(doc.rulers) == 1)
win.redo(); wait(60)
check("redo brings it back", len(doc.rulers) == 2)

# delete
v.select_rulers(doc.rulers[:1])
check("Del removes the selected measurement", v.delete_ruler() == 1 and len(doc.rulers) == 1)
win.undo(); wait(60)
check("... and Ctrl+Z restores it", len(doc.rulers) == 2)

# saved and read back
win._store.flush()
rows = win._store.db.execute("SELECT x0, y0, x1, y1 FROM rulers WHERE slide=? ORDER BY position", (doc.slide_key,)).fetchall()
check("saved in the database", len(rows) == 2 and abs(rows[0][2] - doc.rulers[0].x1) < 1e-6, rows)
again = win._store.load(doc.slide_path, doc.mpp, doc.slide_name, doc.size, key=doc.slide_key)
check("read back with the slide", len(again.rulers) == 2 and abs(again.rulers[1].y1 - doc.rulers[1].y1) < 1e-6)

# GeoJSON
gj = doc.to_geojson()
lines = [f for f in gj["features"] if f["geometry"]["type"] == "LineString"]
check("the export has them as lines", len(lines) == 2 and lines[0]["properties"]["length_um"] is not None, len(lines))
check("... but a single layer's export does not", not [f for f in doc.to_geojson(doc.layers[:1])["features"]
                                                     if f["geometry"]["type"] == "LineString"])
fresh = anno.AnnotationDoc()
fresh.from_geojson(gj)
check("... and they read back", len(fresh.rulers) == 2 and abs(fresh.rulers[0].x1 - doc.rulers[0].x1) < 1e-6)

# other tools leave them alone, and other slides don't show them
v.set_tool("pan")
check("changing tool keeps the measurements", len(doc.rulers) == 2 and not v._ruler_sel)

# ---- the Select and Lasso tools
def button(name):
    next(b for b in win.tool_buttons if b.toolTip().startswith(name)).click(); wait(80)


def click(pos, mods=Qt.NoModifier):
    mouse(QEvent.MouseButtonPress, pos, L, L, mods); mouse(QEvent.MouseButtonRelease, pos, L, N, mods); wait(80)


def label_pos(r):
    box = v._ruler_label_box(*screen(r), v._ruler_text(r))
    return (box.center().x(), box.center().y())


def line_pos(r, t=0.3):
    a, b = screen(r)
    return (a.x() + (b.x() - a.x()) * t, a.y() + (b.y() - a.y()) * t)


def key(k, mods=Qt.NoModifier):
    v.setFocus(); wait(20); QTest.keyClick(v, k, mods); wait(80)


doc.set_rulers([anno.Ruler(*(c for p in (v._to_scene(QPointF(cx + a, cy + b)), v._to_scene(QPointF(cx + c_, cy + d)))
                             for c in (p.x(), p.y())))
                for a, b, c_, d in ((-200, -100, 0, -100), (-200, 100, 0, 100))], "set up")
wait(60)
first, second = doc.rulers
check("the freehand tool is first on the drawing toolbar", win.tool_buttons[0].toolTip().startswith("Freehand"),
      win.tool_buttons[0].toolTip())
button("Select")
click(label_pos(first))
check("Select: a click on a label picks that measurement", v.selected_rulers() == [first])
click(line_pos(second))
check("... and a click on a line, instead", v.selected_rulers() == [second])
click(label_pos(first), Qt.ShiftModifier)
check("... Shift adds", v.selected_rulers() == [first, second])
click(label_pos(first), Qt.ControlModifier)
check("... Ctrl takes out", v.selected_rulers() == [second])
click((cx + 200, cy + 200))
check("... a click on empty slide lets go", not v.selected_rulers())
click(label_pos(first))
key(Qt.Key_A, Qt.ControlModifier)
check("Ctrl+A selects all of them", v.selected_rulers() == [first, second])
n = len(doc._undo)
a0 = screen(first)[0]
drag(line_pos(first), (line_pos(first)[0] + 40, line_pos(first)[1] + 20))
check("dragging a selected one moves all selected, one step", len(doc._undo) == n + 1
      and abs(screen(doc.rulers[0])[0].x() - a0.x() - 40) < 2 and abs(doc.rulers[1].x0 - second.x0 - 40 / k) < 2
      and len(v.selected_rulers()) == 2, (len(doc._undo) - n, len(v.selected_rulers())))
win.undo(); wait(80)
n = len(doc._undo)
key(Qt.Key_Escape)
check("Escape lets go", not v.selected_rulers())
button("Lasso")
loop = [(cx - 230, cy - 160), (cx + 30, cy - 160), (cx + 30, cy + 130), (cx - 230, cy + 130), (cx - 230, cy - 80)]
mouse(QEvent.MouseButtonPress, loop[0], L, L)
for p in loop[1:]:
    mouse(QEvent.MouseMove, p, N, L); wait(10)
mouse(QEvent.MouseButtonRelease, loop[-1], L, N); wait(100)
check("Lasso: a loop selects the measurements in it", len(v.selected_rulers()) == 2, len(v.selected_rulers()))
key(Qt.Key_Delete)
check("Delete removes all selected, one step", not doc.rulers and len(doc._undo) == n + 1,
      (len(doc.rulers), len(doc._undo) - n))
win.undo(); wait(80)
check("... and Ctrl+Z brings them back", len(doc.rulers) == 2)

# with a shape too: moved and deleted together, as one step each
button("Rectangle")
drag((cx + 60, cy - 40), (cx + 140, cy + 40))
layer = doc.layers[doc.active]
button("Select")
click((cx + 100, cy))
click(label_pos(doc.rulers[0]), Qt.ShiftModifier)
check("a shape and a measurement selected together",
      len(win.tools.annotate.selected_annotations()) == 1 and len(v.selected_rulers()) == 1,
      (len(win.tools.annotate.selected_annotations()), len(v.selected_rulers())))
n = len(doc._undo)
x0, gx = doc.rulers[0].x0, layer.annos[-1].geom.bounds[0]
drag((cx + 100, cy), (cx + 130, cy))
check("... they move together, one step", len(doc._undo) == n + 1 and abs(doc.rulers[0].x0 - x0 - 30 / k) < 2
      and abs(layer.annos[-1].geom.bounds[0] - gx - 30 / k) < 2, len(doc._undo) - n)
check("... and both stay selected", len(win.tools.annotate.selected_annotations()) == 1
      and len(v.selected_rulers()) == 1,
      (len(win.tools.annotate.selected_annotations()), len(v.selected_rulers())))
count = len(layer.annos)
n = len(doc._undo)
key(Qt.Key_Delete)
check("... and are deleted together, one step", len(doc.rulers) == 1 and len(layer.annos) == count - 1
      and len(doc._undo) == n + 1, (len(doc.rulers), len(layer.annos), len(doc._undo) - n))
win.undo(); wait(80)
check("... one Ctrl+Z restores both", len(doc.rulers) == 2 and len(doc.layers[doc.active].annos) == count)
v.grab().save(str(out / "ruler_select.png"))

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info not in ("", None) else ""))
print(f"{sum(ok for _, ok, _ in res)}/{len(res)} passed")
sys.stdout.flush()
leave(0)
