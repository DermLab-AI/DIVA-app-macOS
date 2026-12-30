"""Slides start empty, basics only: a newly opened slide has no annotation layers (drawing makes one); the Label tab
with no slide open says so (no layer dropdown, no cell text); Delete all layers (one undo step); slide tabs as wide as
their names need; an older database's empty default layers removed once. argv: project root."""
# Modified for the macOS port to check its app icon at multiple sizes.
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_empty_")))
import shapely  # noqa: E402
from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
L = win.tools.annotate
check("no slide open: the Label tab says to open one (no layer dropdown, no cell text, + off)",
      L.layer_row.isHidden() and "Open a slide" in L.empty.text() and not L.empty.isHidden()
      and L.paint_target.isHidden() and not L.anno_head.button.isEnabled(), L.empty.text())

check("... and the viewer to choose one from the database", "Choose a slide" in win.viewer.empty_text())
kept = DATABASE[:]
DATABASE.clear()
check("with an empty database it says how to add the first slides", "add your first slides" in win.viewer.empty_text())
DATABASE.extend(kept)

by = {s.name: s for n in DATABASE for s in folder_slides(n)}
sl = by["CMU-1-Small-Region.svs"]
win.open_slide(sl); wait(600)
doc = win.annotation_doc(sl)
check("a slide opened for the first time has no layers; the Label tab says how to make one",
      doc.layers == [] and "No layers" in L.empty.text() and L.anno_head.button.isEnabled(), L.empty.text())
win._shape_drawn(shapely.box(100, 100, 300, 300), "rectangle"); wait(50)
check("drawing makes a layer for the shape", len(doc.layers) == 1 and len(doc.layers[0].annos) == 1
      and not L.layer_row.isHidden())
L.add_layer(); L._finish_rename(); wait(50)
entries = [e[0] for e in L.layer_menu_entries() if e]
check("the layer menu offers Delete all layers", any(t.startswith("Delete all layers") for t in entries), entries)
L.delete_all_layers(ask=False); wait(50)
check("Delete all layers: none left", doc.layers == [] and L.layer_row.isHidden())
doc.undo(); wait(50)
check("... one undo brings them all back", len(doc.layers) == 2 and len(doc.layers[0].annos) == 1)

check("the window title names the open slide, then DIVA", win.windowTitle() == f"{sl.name} – DIVA", win.windowTitle())
from PySide6.QtWidgets import QLabel, QMenuBar  # noqa: E402
row = win.menuWidget()
mb = row.findChild(QMenuBar)
check("the top bar is just the menus, from the left edge (no emblem or name)",
      not [w for w in row.findChildren(QLabel) if w.text() == "DIVA" or w.pixmap() and not w.pixmap().isNull()]
      and mb is not None and mb.geometry().x() <= 1, mb.geometry().x() if mb else None)
from PySide6.QtCore import QSize  # noqa: E402
from PySide6.QtGui import QPixmap  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from workbench import icons  # noqa: E402
ic = icons.app_icon()
def same(size, name):
    want = QPixmap(str(icons.BRAND_DIR / name)).scaled(QSize(size, size), Qt.KeepAspectRatio,
                                                           Qt.SmoothTransformation).toImage()
    return ic.pixmap(QSize(size, size), 1.0).toImage().convertToFormat(want.format()) == want   # exact pixels, any screen scale
if sys.platform == "darwin":
    check("macOS uses the two-line DermLab icon in the Dock and window",
          all(same(size, "macos/emblem.png") for size in (16, 32, 64, 256)))
else:
    check("the window icon uses the small mark at 16-36 px and the full emblem at large sizes",
          same(16, "mark-small.png") and same(32, "mark-small.png") and same(36, "mark-small.png")
          and same(256, "emblem.png"))

tab = win.doc_tabs[id(sl)]
check("the slide's tab shows its whole name (wider than before, not cut)",
      tab.text.text() == sl.name and tab.width() > 184, (tab.text.text(), tab.width()))
long_name = "A very long slide name that goes on and on and on, far past the widest tab.svs"
tab.name = long_name; tab._refresh()
check("... a very long name is cut in the middle at the widest tab", tab.width() == tab.MAX_W
      and "…" in tab.text.text(), (tab.width(), tab.text.text()))
win.close_slide(sl); wait(100)

# many open slides: the tab row scrolls sideways, the window never widens
strip = win.tab_strip
width_before = win.width()  # macOS can constrain the initial size to the desktop
min_before = win.minimumSizeHint().width()
check("a few tabs: no scroll arrows", strip.left_btn.isHidden() and strip.right_btn.isHidden())
many = [s for n in DATABASE for s in folder_slides(n)][:12]
for s in many:
    win.open_slide(s); wait(30)
wait(300)
bar = strip.area.horizontalScrollBar()
check("many tabs: the window keeps its width and minimum width (the tab row scrolls instead)",
      win.width() == width_before and win.minimumSizeHint().width() <= max(min_before, 1000) and bar.maximum() > 0,
      (win.width(), min_before, win.minimumSizeHint().width(), bar.maximum()))
last = win.doc_tabs[id(many[-1])]
vp = strip.area.viewport()
check("... the arrows show; the newly opened (active) tab is scrolled fully into view",
      not strip.right_btn.isHidden() and last.mapTo(vp, last.rect().topRight()).x() <= vp.width()
      and last.mapTo(vp, last.rect().topLeft()).x() >= 0, (last.mapTo(vp, last.rect().topLeft()).x(), vp.width()))
strip.scroll_by(-10_000); wait(50)
check("... scrolling to the start: left arrow grayed, right arrow live", bar.value() == 0 and
      not strip.left_btn.isEnabled() and strip.right_btn.isEnabled())
for s in list(win.open_slides):
    win.close_slide(s)
wait(200)
check("... all closed: no arrows again", strip.left_btn.isHidden() and bar.maximum() == 0)
check("closing the slide: the Label tab says to open one again", "Open a slide" in L.empty.text()
      and L.layer_row.isHidden())
check("... and the window title is just DIVA again", win.windowTitle() == "DIVA", win.windowTitle())

# an older database: the empty default layers go once; one with shapes, or recolored, stays
from workbench import annotations as A  # noqa: E402
db_path = Path(tempfile.mkdtemp(prefix="diva_olddefaults_")) / "annotations.sqlite"
st = A.AnnotationStore(db_path)
st.db.execute("DELETE FROM meta WHERE key='empty_defaults_removed'")
st.db.executemany("INSERT INTO layers (id, slide, name, color, shown, position) VALUES (?, '1', ?, ?, 1, ?)",
                  [(1, "Tumor", "#e0524f", 0), (2, "Stroma", "#66bb6a", 1), (3, "Necrosis", "#123456", 2),
                   (4, "Tumor", "#e0524f", 3)])
st.db.execute("INSERT INTO annotations (id, slide, layer_id, positive, kind, geom) VALUES (1, '1', 4, 1, 'polygon', ?)",
              (shapely.to_wkb(shapely.box(0, 0, 10, 10)),))
st.close()
st = A.AnnotationStore(db_path)
live = [r[0] for r in st.db.execute("SELECT id FROM layers WHERE deleted_version IS NULL ORDER BY id")]
st.close()
check("an older database: empty default layers removed once; one with shapes and a recolored one kept",
      live == [3, 4], live)

win._store.flush() if win._store else None
ok = sum(r[1] for r in res)
for name, good, info in res:
    print(("PASS " if good else "FAIL ") + name + (f"  [{info}]" if info != "" and not good else ""))
print(f"{ok}/{len(res)} passed")
win.close()
