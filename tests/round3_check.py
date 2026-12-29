"""Checks: overview zoom-to-region, Live Preview square/fixed/confined, constant brush, size popups, removed sections."""
import sys
sys.path.insert(0, sys.argv[1])
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_round3_")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QSlider
from workbench import theme
from workbench.app import MainWindow, SizePopup
from workbench.widgets import Section
app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
from _start import open_samples; open_samples(win)   # DIVA starts empty; open real slides
v = win.viewer; v.animate = False; vp = v.viewport(); res = []
tips = [b.toolTip().split("\n")[0] for b in win.tool_buttons][:9]
res.append(("tools incl. wand", tips == ["Freehand", "Polygon", "Rectangle", "Oval", "Wand", "Cell point", "Brush labeler", "Select", "Lasso select"], tips))
# Live Preview: square and fixed screen size across zooms
sizes = []
for mag in (3, 10, 40):
    v.zoom_to_mag(mag); QTest.qWait(30)
    r = v.tuning_screen_rect(); sizes.append((round(r.width()), round(r.height())))
res.append(("Live Preview square, same size at 3x/10x/40x", len(set(sizes)) == 1 and sizes[0][0] == sizes[0][1], sizes))
def inside():
    r = v.tuning_screen_rect(); return r.left() >= 0 and r.top() >= 0 and r.right() <= vp.width() and r.bottom() <= vp.height()
res.append(("box inside view after zoom", inside(), ""))
v.centerOn(QPointF(100, 100)); QTest.qWait(30)
res.append(("box follows when panning far", inside(), ""))
# drag the box outside: stays inside
r = v.tuning_screen_rect(); c = r.center().toPoint()
QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, c)
for d in (50, 400, 3000):
    QTest.mouseMove(vp, c + QPoint(d, d))
QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, c + QPoint(3000, 3000))
res.append(("dragging can't leave the view", inside(), str(v.tuning_screen_rect())))
# brush cursor constant
win.tool_buttons[6].click()
w1 = vp.cursor().pixmap().width(); v.zoom_by(2); w2 = vp.cursor().pixmap().width()
res.append(("brush cursor constant across zoom", w1 == w2, f"{w1} / {w2}"))
# right-click popup
b = win.tool_buttons[6]
b.customContextMenuRequested.emit(QPoint(5, 5)); QTest.qWait(50)
pop = win.size_popup
res.append(("right-click opens size popup beside the bar", pop.isVisible() and pop.x() + pop.width() <= win.huds[0].mapToGlobal(QPoint(0, 0)).x(), ""))
pop.slider.setValue(90)
res.append(("slider changes brush size", v.tool_sizes["brush"] == 90 and vp.cursor().pixmap().width() > w1, ""))
pop.close()
wb = win.tool_buttons[4]
wb.customContextMenuRequested.emit(QPoint(5, 5)); QTest.qWait(50)
res.append(("wand right-click picks wand and shows popup", v._tool == "wand" and win.size_popup.isVisible(), ""))
win.size_popup.close()
# overview zoom-to-region
v.fit(); QTest.qWait(30)
win.tool_buttons[[t.toolTip().startswith("Zoom to region") for t in win.tool_buttons].index(True)].click()
ov = v.overview_rect(); s0 = v.transform().m11()
a = QPoint(int(ov.left() + ov.width() * 0.4), int(ov.top() + ov.height() * 0.4))
bpt = QPoint(int(ov.left() + ov.width() * 0.55), int(ov.top() + ov.height() * 0.55))
QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, a); QTest.mouseMove(vp, a + QPoint(5, 5)); QTest.mouseMove(vp, bpt)
QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, bpt)
c = v.mapToScene(vp.rect().center())
res.append(("zoom to region inside overview", v.transform().m11() > s0 * 3 and abs(c.x() - v.slide.width * 0.475) < v.slide.width * 0.05, f"{s0*20:.1f}x -> {v.transform().m11()*20:.1f}x at ({c.x():.0f},{c.y():.0f})"))
res.append(("overview border is thin", abs(v._overview_frame().width() - ov.width() - 4) < 0.01, ""))
# removed sections
titles = [s.findChild(type(win.tools)).__class__ if False else s for s in win.tools.findChildren(Section)]
names = set()
for s in win.tools.findChildren(Section):
    for lab in s.findChildren(type(win.st_slide)):
        names.add(lab.text().upper())
gone = {"TOOLS", "TRAINING BOXES", "ANALYSIS REGIONS", "GPUS", "BATCH", "COHORT COMPARISON", "ANALYSIS RECORD"}
res.append(("snapped sections removed", not (gone & names), sorted(gone & names)))
for n, ok, note in res:
    print("PASS" if ok else "FAIL", n, note)
sys.exit(0 if all(r[1] for r in res) else 1)
