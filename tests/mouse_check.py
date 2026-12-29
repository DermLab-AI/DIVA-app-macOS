"""Simulated mouse checks for the viewer: zoom box, tuning-window close, overview resize, typed magnification."""
import sys

sys.path.insert(0, sys.argv[1])
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_mouse_")

from PySide6.QtCore import QPoint, Qt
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
from _start import open_model; open_model(win)      # the Live Preview needs a model open
QTest.qWait(300)
v = win.viewer
v.animate = False
vp = v.viewport()
results = []

# 1. zoom box: select tool, drag a rectangle
win.tool_buttons[[b.toolTip().startswith("Zoom to region") for b in win.tool_buttons].index(True)].click()
before = v.transform().m11()
QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, QPoint(120, 560))
for x, y in ((160, 590), (220, 630), (260, 660)):
    QTest.mouseMove(vp, QPoint(x, y))
QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, QPoint(260, 660))
QTest.qWait(50)
after = v.transform().m11()
results.append(("zoom box zooms in", after > before * 2, f"{before * 20:.1f}x -> {after * 20:.1f}x"))

# 2. tuning window close button
v.fit()
QTest.qWait(50)
win.live_preview.trigger()
close = v._tuning_close_rect()
QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, close.center().toPoint())
QTest.qWait(50)
results.append(("× hides tuning window", not v.tuning_visible, ""))
results.append(("right-bar toggle unchecks", not win.live_preview.isChecked(), ""))
win.live_preview.trigger()
results.append(("toggle shows it again", v.tuning_visible, ""))
QTest.qWait(300)
results.append(("while it is open the zoom is locked (the typed magnification grayed out)",
                v.zoom_lock is not None and not win.zoom_readout.isEnabled(), ""))
win.live_preview.trigger()                           # closed again: the zoom is free for the checks below
QTest.qWait(300)

# 3. overview resize by dragging its corner grip
w0 = v.minimap_w
g = v._overview_grip().center().toPoint()
QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, g)
QTest.mouseMove(vp, g - QPoint(60, 0))
QTest.mouseMove(vp, g - QPoint(120, 0))
QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, g - QPoint(120, 0))
results.append(("overview corner drag resizes", v.minimap_w > w0 + 100, f"{w0} -> {v.minimap_w:.0f} px"))
ov = v.overview_rect()
results.append(("tool bar (right edge) stays below overview", win.huds[0].y() > ov.bottom() and win.huds[0].x() > v.width() / 2, ""))
from workbench.viewer import MINIMAP_MIN  # noqa: E402
w1 = v.minimap_w
g = v._overview_grip().center().toPoint()
QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, g)
QTest.mouseMove(vp, g + QPoint(300, 0))
QTest.mouseMove(vp, g + QPoint(600, 0))
QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, g + QPoint(600, 0))
QTest.qWait(50)
results.append(("overview shrinks down to its minimum, 84 px (70 % of the old 120)",
                MINIMAP_MIN == 84 and v.minimap_w == MINIMAP_MIN and v.overview_rect() is not None
                and v._overview_grip() is not None, f"{v.minimap_w:.0f} px"))
v.minimap_w = w1                                     # back as it was for the checks below
v.overviewChanged.emit(); v.viewport().update(); QTest.qWait(50)

# 4. click in the overview navigates
v.zoom_to_mag(20)
c0 = v.mapToScene(vp.rect().center())
ov = v.overview_rect()
QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, QPoint(int(ov.left() + ov.width() * 0.8), int(ov.top() + ov.height() * 0.5)))
c1 = v.mapToScene(vp.rect().center())
results.append(("overview click moves view", abs(c1.x() - c0.x()) > 300, f"x {c0.x():.0f} -> {c1.x():.0f}"))

# 5. typed magnification
QTest.mouseClick(win.zoom_readout, Qt.LeftButton)
win.zoom_readout.selectAll()
QTest.keyClicks(win.zoom_readout, "7.5")
QTest.keyClick(win.zoom_readout, Qt.Key_Return)
results.append(("typing 7.5 sets 7.5x", abs(v.transform().m11() * 20 - 7.5) < 0.01, win.zoom_readout.text()))
win.zoom_readout.setFocus()
win.zoom_readout.setText("abc")
QTest.keyClick(win.zoom_readout, Qt.Key_Return)
results.append(("bad input is ignored", abs(v.transform().m11() * 20 - 7.5) < 0.01, win.zoom_readout.text()))

# 6. toolbars centered along their edges
h, w = v.height(), v.width()
L, B, R = win.huds
results.append(("bottom bar centered", abs((B.x() + B.width() / 2) - w / 2) <= 1, ""))
results.append(("overlay bar on the left, centered vertically", R.x() < w / 2 and abs((R.y() + R.height() / 2) - h / 2) <= 1, ""))

for name, ok, note in results:
    print(("PASS" if ok else "FAIL"), name, note)
sys.exit(0 if all(r[1] for r in results) else 1)
