"""Checks: slide-tab right-click menu, reopen, reveal; Live Preview border over tab; empty-state slide icon."""
import sys
sys.path.insert(0, sys.argv[1])
from _start import ome_sample
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_round6_")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from workbench import theme
from workbench.app import MainWindow
from workbench.viewer import DATABASE, folder_slides
app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
from _start import open_samples; open_samples(win)   # DIVA starts empty; open real slides
from _start import open_model; open_model(win)      # the Live Preview needs a model open
res = []
names = lambda: [s.name for s in win.open_slides]
start = names()
mid = win.open_slides[1]
e = win.tab_menu_entries(mid)
labels = [x[0] for x in e if x]
res.append(("menu items", labels[:4] == ["Close", "Close others", "Close tabs to the right", "Close all"] and "Show in database" in labels, labels))
act = {x[0]: x[1] for x in e if x}
act["Close tabs to the right"]()
res.append(("close tabs to the right", names() == start[:2], names()))
win.reopen_closed()
res.append(("reopen closed slide", len(names()) == 3 and names()[-1] == start[2], names()))
act = {x[0]: x[1] for x in win.tab_menu_entries(mid) if x}
act["Close others"]()
res.append(("close others", names() == [mid.name], names()))
QTest.keyClick(win, Qt.Key_T, Qt.ControlModifier | Qt.ShiftModifier)
res.append(("Ctrl+Shift+T reopens", len(names()) == 2, names()))
# reveal in database: pick a slide from another folder
other = next(s for s in folder_slides(DATABASE[0]) if s.name == ome_sample(1))   # in the OME-TIFF folder
win.open_slide(other)
win.slides.select_folder(["Sample slides", "SVS"])                                      # a different folder
win.reveal_in_database(other)
res.append(("show in database selects folder and slide", other in win.slides.selected_slides(), win.slides.count.text()))
act = {x[0]: x[1] for x in win.tab_menu_entries(other) if x}
act["Copy slide name"]()
res.append(("copy slide name", QApplication.clipboard().text() == other.name, ""))
# tab menu is wired to right-click
tab = win.doc_tabs[id(other)]
res.append(("tab has a right-click menu", tab.contextMenuPolicy() == Qt.CustomContextMenu, ""))
act["Close all"]()
res.append(("close all", names() == [], ""))
QTest.keyClick(win, Qt.Key_T, Qt.ControlModifier | Qt.ShiftModifier)
QTest.keyClick(win, Qt.Key_W, Qt.ControlModifier)
res.append(("Ctrl+W closes the active slide", names() == [], names()))
# empty state: slide icon at 3:1 with a frosted end (pixel check)
img = win.viewer.viewport().grab().toImage(); d = img.devicePixelRatio()
vw, vh = win.viewer.viewport().width(), win.viewer.viewport().height()
cx, cy = vw // 2, vh // 2
frost = QColor(img.pixel(int((cx - 60 + 12) * d), int((cy - 42) * d)))
clear = QColor(img.pixel(int((cx + 20) * d), int((cy - 42) * d)))
res.append(("frosted end lighter than clear glass", frost.lightness() > clear.lightness() + 5, f"{frost.lightness()} vs {clear.lightness()}"))
# live preview: border drawn across the tab's bottom edge
win.open_slide(folder_slides(DATABASE[0])[0]); win.live_preview.setChecked(True); QTest.qWait(50)
v = win.viewer
img = v.viewport().grab().toImage(); d = img.devicePixelRatio()
r = v.tuning_screen_rect()
row = int(r.top())
cols = [QColor(img.pixel(int((r.left() + 20 + k) * d), int(row * d))).lightness() for k in range(0, 40)]
res.append(("dashed border runs over the tab (black and white pixels on its edge)", min(cols) < 40 and max(cols) > 215, f"{min(cols)}..{max(cols)}"))
for n, ok, note in res:
    print("PASS" if ok else "FAIL", n, note)
sys.exit(0 if all(r[1] for r in res) else 1)
