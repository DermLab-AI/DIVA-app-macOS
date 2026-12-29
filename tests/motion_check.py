"""Live checks for animations, cursors and auto-hiding scrollbars (animation ON)."""
import sys

sys.path.insert(0, sys.argv[1])
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_motion_")
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QEnterEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from workbench import theme
from workbench.app import MainWindow

app = QApplication([])
theme.apply(app)
win = MainWindow()
win.resize(1600, 960)
win.show()
QTest.qWaitForWindowExposed(win)
from _start import open_samples; open_samples(win)   # DIVA starts empty; open real slides
QTest.qWait(300)
v = win.viewer
res = []

# smooth zoom: mid-animation scale is between start and end, final is exact
s0 = v.transform().m11()
v.zoom_to_mag(20)
seen = []
for _ in range(30):                                   # sample through the animation (slides may be loading)
    QTest.qWait(15); seen.append(v.transform().m11())
QTest.qWait(150)
end = v.transform().m11()
mid = next((x for x in seen if s0 < x < end), None)
res.append(("zoom animates (mid value in between)", mid is not None, f"{s0*20:.1f}x -> {(mid or 0)*20:.1f}x -> {end*20:.1f}x"))
res.append(("zoom lands exactly on 20x", abs(end * 20 - 20) < 0.01, ""))

# the tab outline slides
tb = win.tools.tabs.tabBar()
x0 = tb._rect.x()
win.tools.tabs.setCurrentIndex(2)
seen = []
for _ in range(30):
    QTest.qWait(15); seen.append(tb._rect.x())
QTest.qWait(150)
x1 = tb._rect.x()
xm = next((x for x in seen if x0 < x < x1), None)
res.append(("tab outline slides", xm is not None, f"x {x0:.0f} -> {xm} -> {x1:.0f}"))

# toolbars fade in after reopening a slide
for s in list(win.open_slides):
    win.close_slide(s)
from workbench.viewer import DATABASE, folder_slides
win.open_slide(folder_slides(DATABASE[0])[0])
mid = None
for _ in range(40):                                   # sample through the fade (opening a slide takes a moment)
    QTest.qWait(10)
    eff = win.huds[1].graphicsEffect()
    if eff is not None and 0 < eff.opacity() < 1:
        mid = eff.opacity()
        break
res.append(("toolbars fade in", mid is not None, f"opacity {mid}"))
QTest.qWait(400)
res.append(("fade effect removed afterwards", win.huds[1].graphicsEffect() is None, ""))

# tool cursors
v.set_tool("brush")
c1 = v.viewport().cursor().pixmap().width()
v.zoom_by(2)
c2 = v.viewport().cursor().pixmap().width()
res.append(("brush cursor stays the same size", c2 == c1, f"{c1} -> {c2} px"))
v.set_tool("point")
res.append(("point tool has custom crosshair", not v.viewport().cursor().pixmap().isNull(), ""))

# auto-hiding scrollbars
sb = win.tools.results.verticalScrollBar()
res.append(("scrollbar hidden at rest", sb.property("active") is False, ""))
app.sendEvent(win.tools.results, QEvent(QEvent.Enter))
res.append(("scrollbar shows on hover", sb.property("active") is True, ""))
app.sendEvent(win.tools.results, QEvent(QEvent.Leave))
QTest.qWait(700)
res.append(("scrollbar hides after leaving", sb.property("active") is False, ""))

for n, ok, note in res:
    print("PASS" if ok else "FAIL", n, note)
sys.exit(0 if all(r[1] for r in res) else 1)
