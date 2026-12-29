"""Checks for this round: toolbars, bottom row alignment, database multi-select, new folder, menus."""
import sys
sys.path.insert(0, sys.argv[1])
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_db_")
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu
from workbench import theme
from workbench.app import MainWindow
from workbench.viewer import MARGIN
app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
db, res = win.slides, []
tips = [b.toolTip().split("\n")[0] for b in win.tool_buttons]
res.append(("annotation tools in order", tips[:9] == ["Freehand", "Polygon", "Rectangle", "Oval", "Wand", "Cell point", "Brush labeler", "Select", "Lasso select"], tips))
R = win.huds[2].layout()
ov_tips = [R.itemAt(i).widget().toolTip().split("\n")[0] for i in range(R.count()) if R.itemAt(i).widget() and R.itemAt(i).widget().toolTip()]
res.append(("overlay bar in order", ov_tips == ["Annotations", "Cells", "Analysis results", "Slide label", "Overview", "Color profile (ICC)",
                                         "Display histograms", "Live Preview (Ctrl+L)"], ov_tips))
L = win.huds[0].layout()
seps = [i for i in range(L.count()) if L.itemAt(i).widget() and L.itemAt(i).widget().objectName() == "hudSep"]
res.append(("tool bar has three dividers (draw | cells | select | ruler), overlay bar two (layers | display | Live Preview)", len(seps) == 3 and sum(1 for i in range(R.count()) if R.itemAt(i).widget() and R.itemAt(i).widget().objectName() == "hudSep") == 2, seps))
res.append(("Live Preview is in the View menu, off", not win.live_preview.isChecked() and "tuning" not in win.overlay_buttons, ""))
B = win.huds[1].layout()
order = [B.itemAt(i).widget().toolTip().split("\n")[0] for i in range(4) if B.itemAt(i).widget()]
res.append(("fit next to zoom to region", order[:3] == ["Pan", "Zoom to region", "Fit slide"], order))
vx = win.viewer.mapTo(win.centralWidget(), win.viewer.rect().topLeft()).x()
sx = win.st_slide.mapTo(win.centralWidget(), win.st_slide.rect().topLeft()).x()
res.append(("slide info starts at viewer edge + margin", sx == vx + MARGIN, f"viewer {vx}, info {sx}"))
res.append(("no GPU/backbone text", "GPU" not in win.st_slide.text() + win.st_x.text() + win.st_y.text() + win.st_msg.text(), ""))
# multi-select folders
t = db.tree
# the database has one top-level folder (Sample slides) with a subfolder per format: use those
t.topLevelItem(0).setExpanded(True); QTest.qWait(30)
top = [t.topLevelItem(0).child(i) for i in range(t.topLevelItem(0).childCount())]
t.clearSelection(); top[0].setSelected(True); top[1].setSelected(True)
res.append(("two folders -> slides from both", db.list.count() == len(db._folder_slides(db.node(top[0]))) + len(db._folder_slides(db.node(top[1]))), db.count.text()))
# ctrl-click in tree
t.clearSelection()
r0 = t.visualItemRect(top[0]).center(); r2 = t.visualItemRect(top[2]).center()
QTest.mouseClick(t.viewport(), Qt.LeftButton, Qt.NoModifier, r0)
QTest.mouseClick(t.viewport(), Qt.LeftButton, Qt.ControlModifier, r2)
res.append(("ctrl-click selects 2 folders", len(t.selectedItems()) == 2, ""))
# new folder via plus
n0 = t.topLevelItemCount(); t.clearSelection()
from PySide6.QtWidgets import QLineEdit
db.new_folder(); QTest.qWait(50)
ed = [e for e in t.viewport().findChildren(QLineEdit) if e.isVisible()]
print("editors", len(ed))
ed[0].selectAll(); QTest.keyClicks(ed[0], "Validation set"); QTest.keyClick(ed[0], Qt.Key_Return); QTest.qWait(50)
QTest.qWait(30)
tops = [t.topLevelItem(i).text(0) for i in range(t.topLevelItemCount())]
res.append(("plus adds a folder and renames it (the Trash stays last)", t.topLevelItemCount() == n0 + 1 and "Validation set" in tops and tops[-1] == "Trash", tops))
# slides: single click doesn't open; double-click opens; ctrl selects many
db.select_folder(["Sample slides", "SVS"])
before = len(win.open_slides); L = db.list
it = L.item(L.count() - 1); rc = L.visualItemRect(it).center()
QTest.mouseClick(L.viewport(), Qt.LeftButton, Qt.NoModifier, rc)
res.append(("single click does not open", len(win.open_slides) == before, ""))
QTest.mouseDClick(L.viewport(), Qt.LeftButton, Qt.NoModifier, rc)
for _ in range(200):                                   # (its file is read in the background)
    if win.active is it.data(Qt.UserRole):
        break
    QTest.qWait(50)
res.append(("double-click opens", len(win.open_slides) == before + 1 and win.active is it.data(Qt.UserRole), ""))
L.clearSelection()
QTest.mouseClick(L.viewport(), Qt.LeftButton, Qt.NoModifier, L.visualItemRect(L.item(0)).center())
QTest.mouseClick(L.viewport(), Qt.LeftButton, Qt.ShiftModifier, L.visualItemRect(L.item(3)).center())
res.append(("shift-click selects a range", len(db.selected_slides()) == 4, ""))
# context menus: capture them instead of showing
shown = []
from workbench import slide_database as SD, widgets as WG
class _M:
    def __init__(s, m): s.m = m
    def exec(s, *a): shown.append([x.text() for x in s.m.actions()])
orig = WG._menu
WG._menu = lambda *a: _M(orig(*a))
db._slide_menu(L.visualItemRect(L.item(1)).center())
db._folder_menu(t.visualItemRect(top[0]).center())
WG._menu = orig
res.append(("slide menu", shown and shown[0][0] == "Open 4 slides", shown[0][:3] if shown else ""))
res.append(("folder menu", len(shown) > 1 and "New subfolder" in shown[1], shown[1][:3] if len(shown) > 1 else ""))
win.notify("hello"); res.append(("messages show at the right", win.st_msg.text() == "hello", ""))
# resting on a slide's thumbnail: a bigger preview in the slide's own proportions; it goes when the pointer moves off
import os
from PySide6.QtCore import QEvent, QPoint, QPointF
from PySide6.QtGui import QHelpEvent, QMouseEvent
from workbench import slides as _wsi
_wsi.THUMBS.wait(); QTest.qWait(100)
from workbench.annotations import data_dir as _dd
_jpgs = list((_dd() / "thumbs").glob("*.jpg"))
res.append(("list thumbnails are kept in DIVA's thumbnail cache", len(_jpgs) >= L.count() >= 3, (len(_jpgs), L.count())))
it0 = L.item(0); sl0 = it0.data(Qt.UserRole)
dg = L.itemDelegate()
tc = dg.thumb_rect(L.visualItemRect(it0)).center().toPoint()
QApplication.sendEvent(L.viewport(), QHelpEvent(QEvent.ToolTip, tc, L.viewport().mapToGlobal(tc))); QTest.qWait(100)
pk = SD.SlideDelegate._peek
iw, ih = (pk._img_size.width(), pk._img_size.height()) if pk is not None else (0, 0)
ratio_ok = pk is not None and abs(iw / ih - sl0.width / sl0.height) < 0.03 and max(iw, ih) == SD.ThumbPeek.SIDE
res.append(("thumbnail hover: bigger preview, the slide's own proportions", pk is not None and pk.isVisible() and ratio_ok,
            (iw, ih, round(sl0.width / sl0.height, 3))))
if pk is not None and pk.isVisible():
    pk.grab().save(os.path.join(sys.argv[2], "thumb_peek.png"))
far = QPointF(L.viewport().width() / 2, tc.y())
QApplication.sendEvent(L.viewport(), QMouseEvent(QEvent.MouseMove, far, L.viewport().mapToGlobal(far.toPoint()).toPointF(),
                                                 Qt.NoButton, Qt.NoButton, Qt.NoModifier)); QTest.qWait(50)
res.append(("preview goes when the pointer moves off the thumbnail", pk is not None and not pk.isVisible(), ""))
name_pt = QPoint(int(L.viewport().width() / 2), tc.y())
QApplication.sendEvent(L.viewport(), QHelpEvent(QEvent.ToolTip, name_pt, L.viewport().mapToGlobal(name_pt))); QTest.qWait(50)
res.append(("on the name: the usual tooltip, no preview", pk is not None and not pk.isVisible(), ""))
for n, ok, note in res:
    print("PASS" if ok else "FAIL", n, note)
sys.exit(0 if all(r[1] for r in res) else 1)
