"""Checks: Live Preview fixed in viewer / off by default / recenters; size popup; label resize + toggle; x/y stable; menus."""
import sys
sys.path.insert(0, sys.argv[1])
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_round4_")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from workbench import theme
from workbench.app import MainWindow, SizePopup
from workbench.viewer import LABEL_SIZE, TUNE_PX, TUNE_TAG_H
app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
from _start import open_samples; open_samples(win)   # DIVA starts empty; open real slides
from _start import open_model; open_model(win)      # the Live Preview needs a model open
v = win.viewer; v.animate = False; vp = v.viewport(); res = []
res.append(("Live Preview off at start", not v.tuning_visible and not win.live_preview.isChecked(), ""))
win.live_preview.trigger()
r = v.tuning_screen_rect(); cx = r.center().x(); cy = (r.top() - TUNE_TAG_H + r.bottom()) / 2
res.append(("appears centered", abs(cx - vp.width() / 2) < 1.5 and abs(cy - vp.height() / 2) < 1.5, f"{cx:.0f},{cy:.0f} vs {vp.width()/2:.0f},{vp.height()/2:.0f}"))
p0 = QPointF(v.lp_pos)
v.zoom_to_mag(15); v.centerOn(QPointF(500, 500)); QTest.qWait(20)
res.append(("stays put on zoom and pan", v.lp_pos == p0, ""))
# drag by tab
t = v._lp_tab_rect().center().toPoint()
QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, t)
QTest.mouseMove(vp, t + QPoint(-60, 40)); QTest.mouseMove(vp, t + QPoint(-120, 80))
QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, t + QPoint(-120, 80))
res.append(("drag the tab moves it", abs(v.lp_pos.x() - (p0.x() - 120)) < 1 and abs(v.lp_pos.y() - (p0.y() + 80)) < 1, ""))
v.centerOn(QPointF(3000, 2000)); QTest.qWait(20)
moved = QPointF(v.lp_pos)
res.append(("still put after moving + panning", moved == QPointF(p0.x() - 120, p0.y() + 80), ""))
win.live_preview.trigger(); win.live_preview.trigger()
res.append(("off then on recenters", abs(v.tuning_screen_rect().center().x() - vp.width() / 2) < 1.5, ""))
# × closes
c = v._tuning_close_rect().center().toPoint()
QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, c)
res.append(("× hides it and unchecks toggle", not v.tuning_visible and not win.live_preview.isChecked(), ""))
# size popup
b = win.tool_buttons[6]
b.customContextMenuRequested.emit(QPoint(4, 4)); QTest.qWait(50)
pop = win.size_popup
bar = win.huds[0]
res.append(("popup is slim", pop.height() <= 34, f"h={pop.height()}"))
res.append(("popup touches the toolbar", pop.x() + pop.width() == bar.mapToGlobal(QPoint(0, 0)).x(), f"{pop.x() + pop.width()} vs {bar.mapToGlobal(QPoint(0, 0)).x()}"))
res.append(("range 1-100, no unit", pop.slider.minimum() == 1 and pop.slider.maximum() == 100 and pop.value.text().isdigit(), pop.value.text()))
pop.slider.setSliderDown(True); pop.slider.setValue(60)
oc = QApplication.overrideCursor()
w60 = oc.pixmap().width() if oc else 0
pop.slider.setValue(90); w90 = QApplication.overrideCursor().pixmap().width()
pop.slider.setSliderDown(False); pop._hide_size()
res.append(("pointer shows brush size while sliding", oc is not None and w90 > w60, f"{w60} -> {w90}"))
res.append(("override cursor removed on release", QApplication.overrideCursor() is None, ""))
pop.close()
# label resize + toggle
g = v._label_grip().center().toPoint()
QTest.mouseMove(vp, g); QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, g)
QTest.mouseMove(vp, g + QPoint(30, 30)); QTest.mouseMove(vp, g + QPoint(60, 60))
QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, g + QPoint(60, 60))
res.append(("label corner drag resizes", abs(v.label_size - (LABEL_SIZE + 60)) < 1, f"{v.label_size}"))
L = win.huds[2]
res.append(("left (overlay) bar stays below the label", L.x() < v.width() / 2 and L.y() >= v.label_rect().bottom(), ""))
win.overlay_buttons["label"].click()
res.append(("label toggle hides it", v.label_rect() is None, ""))
win.overlay_buttons["label"].click()
# x/y stable
win.viewer.cursorMoved.emit(5, 7); xw1, yx1 = win.st_x.width(), win.st_y.x()
win.viewer.cursorMoved.emit(1148.0, 1243.0); yx2 = win.st_y.x()
win.viewer.cursorMoved.emit(9.0, 111111.0); yx3 = win.st_y.x()
res.append(("y readout doesn't move as x changes", yx1 == yx2 == yx3, f"{yx1},{yx2},{yx3}"))
menus = [a.text() for a in win.menuWidget().findChild(type(win.menuBar())).actions()] if False else None
from PySide6.QtWidgets import QMenuBar
mb = win.menuWidget().findChild(QMenuBar)
names = [a.text() for a in mb.actions()]
res.append(("no Models menu", "Models" not in names, names))
for n, ok, note in res:
    print("PASS" if ok else "FAIL", n, note)
sys.exit(0 if all(r[1] for r in res) else 1)
