"""The annotations manager, basics only, on two small sample slides: the database list's right-click entry; layers
in one table by layer ID, sorted by slide, any header re-sorts; the Shown box; select layers named …; change color;
merge two layers of a slide into one; rename (nothing combined); delete (asks; one undo step per slide); copy to
another slide as a new layer; GeoJSON export. argv: project root."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_annoman_")))
import shapely  # noqa: E402
from PySide6.QtCore import QEventLoop, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import anno_manager as AM, annotations as anno, chrome, widgets as WG, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
by_name = {s.name: s for n in DATABASE for s in folder_slides(n)}
A, B = by_name["CMU-1-Small-Region.svs"], by_name["JP2K-33003-1.svs"]
for s in (A, B):
    s.open()


def layer(name, color, n):
    l = anno.Layer(name, color)
    for k in range(n):
        l.annos.append(anno.Annotation(shapely.box(100 + 300 * k, 100, 300 + 300 * k, 300), "rectangle"))
    return l


da, db = win.annotation_doc(A), win.annotation_doc(B)
da.layers = [layer("Tumor", "#e0524f", 2), layer("Tumor 2", "#e0524f", 1), layer("Glass", "#5aa0e6", 1)]
db.layers = [layer("Tumor", "#66bb6a", 1), layer("Stroma", "#f0a030", 1)]
for d in (da, db):
    d.changed()

# the right-click entry in the database list
shown = []
orig = WG._menu


class _NoMenu:
    def exec(self, *a, **k):
        return None


WG._menu = lambda parent, entries, say: (shown.append([e[0] for e in entries if e]), _NoMenu())[1]
lst = win.slides.list
win.slides.list.clearSelection()
it = next((lst.item(i) for i in range(lst.count())), None)
if it is not None:
    it.setSelected(True)
    win.slides._slide_menu(lst.visualItemRect(it).center())
check("the slide list's right-click menu offers Manage annotations…", shown and "Manage annotations…" in shown[-1],
      shown[-1] if shown else None)
WG._menu = orig

dlg = AM.AnnotationManager([A, B], win, win)
dlg.show(); wait(100)


def layer_rows():
    lt = dlg.layer_table
    return [lt.topLevelItem(i) for i in range(lt.topLevelItemCount())]


lr = layer_rows()
slides_col = [it.data(0, 0x0100)[0].name for it in lr]
ids = [it.data(0, 0x0100)[2].id for it in lr]
check("one table, a row per layer: sorted by slide (each slide's layers in their order), each with its layer ID",
      len(lr) == 5 and slides_col == sorted(slides_col, key=str.casefold) and len(set(ids)) == 5
      and all(it.text(AM.C_ID) == str(it.data(0, 0x0100)[2].id) for it in lr)
      and [it.text(AM.C_NAME) for it in lr if it.data(0, 0x0100)[0] is A] == ["Tumor", "Tumor 2", "Glass"],
      [(it.text(0), it.text(1), it.text(2)) for it in lr])
dlg.layer_table.sortByColumn(AM.C_SHAPES, AM.Qt.DescendingOrder)
shapes = [int(it.text(AM.C_SHAPES)) for it in layer_rows()]
check("... any header re-sorts it (shapes, most first)", shapes == sorted(shapes, reverse=True), shapes)
dlg.layer_table.sortByColumn(AM.C_SLIDE, AM.Qt.AscendingOrder)
glass_row = next(it for it in layer_rows() if it.data(0, 0x0100)[2].name == "Glass")
glass_row.setCheckState(AM.C_SHOWN, AM.Qt.Unchecked); wait(50)
g = next(l for l in da.layers if l.name == "Glass")
check("the Shown box hides a layer (and shows it again)", not g.shown)
next(it for it in layer_rows() if it.data(0, 0x0100)[2] is g).setCheckState(AM.C_SHOWN, AM.Qt.Checked); wait(50)
check("... shown again", g.shown)


def select(*names):
    dlg.layer_table.clearSelection()
    for it in layer_rows():
        if it.data(0, 0x0100)[2].name.casefold() in names:
            it.setSelected(True)


dlg.select_named("Tumor")
check("select layers named 'Tumor': the Tumor layer of each slide (not 'Tumor 2')",
      sorted(x[0].name for x in dlg.targets()) == sorted([A.name, B.name])
      and all(x[2].name == "Tumor" for x in dlg.targets()))
AM._pick_colour = lambda *a: "#123456"
dlg.recolour()
check("change color: both slides' Tumor layers", all(l.color == "#123456" for d in (da, db) for l in d.layers
                                                       if l.name == "Tumor"))

tid = next(l.id for l in da.layers if l.name == "Tumor")
select("tumor", "tumor 2")
chrome.get_item = lambda *a, **k: ("Tumor", True)
dlg.merge()
ta = [l for l in da.layers if l.name.casefold() in ("tumor", "tumor 2")]
check("merge 'Tumor' + 'Tumor 2' (first slide): one layer with 3 shapes, keeping the first one's ID; the second "
      "slide's Tumor untouched", len(ta) == 1 and ta[0].name == "Tumor" and len(ta[0].annos) == 3 and ta[0].id == tid
      and [len(l.annos) for l in db.layers if l.name == "Tumor"] == [1], [(l.name, len(l.annos)) for l in ta])

select("stroma")
chrome.get_text = lambda *a, **k: ("Glass", True)
dlg.rename()
check("rename 'Stroma' to 'Glass' on the second slide: same layer ID, nothing combined",
      any(l.name == "Glass" for l in db.layers) and not any(l.name == "Stroma" for l in db.layers)
      and len(db.layers) == 2)

n_a, n_b = len(da.layers), len(db.layers)
select("glass")
chrome.ask = lambda *a, **k: True
dlg.delete()
check("delete 'Glass' / 'glass' on both slides (after asking)", not any(l.name.casefold() == "glass"
                                                                        for d in (da, db) for l in d.layers))
da.undo()
check("... one undo on a slide brings its layer back", any(l.name == "Glass" for l in da.layers) and
      len(da.layers) == n_a, [l.name for l in da.layers])
dlg.refresh()

# copy the first slide's Tumor layer to the second
dlg.layer_table.clearSelection()
src = next(it for it in layer_rows() if it.data(0, 0x0100)[0] is A and it.data(0, 0x0100)[2].name == "Tumor")
src.setSelected(True)
before = sum(len(l.annos) for l in db.layers if l.name == "Tumor")
dlg.copy_to_slides([B])
after = sum(len(l.annos) for l in db.layers if l.name == "Tumor")
nb = len(db.layers)
check("copy a slide's Tumor layer to another slide: a new layer there with its shapes (the old one untouched)",
      after == before + 3 and nb == 2 and [len(l.annos) for l in db.layers if l.name == "Tumor"] == [1, 3],
      (before, after, [(l.name, len(l.annos)) for l in db.layers]))

out = Path(tempfile.mkdtemp(prefix="diva_annoman_out_"))
select("tumor")
dlg.export(str(out))
files = sorted(p.name for p in out.glob("*.geojson"))
check("export GeoJSON: one file per slide", len(files) == 2, files)

dlg.close()

# a slide's annotations loaded before the slide is opened (this window lists slides that aren't open): an unopened
# slide says 1 x 1 px and no pixel size, which they must not keep (edits were cut to 1 x 1 px, so Ctrl+= / Ctrl+- did
# nothing); once it opens they get its real size and pixel size
C = next((s for s in by_name.values() if s.name.endswith(".svs") and s not in (A, B) and s._osr is None), None)
if C is None:
    # A fast thumbnail loader may have opened all the SVS handles. Use a fresh
    # reader for the same library image, with no metadata loaded yet.
    from workbench.slides import RealSlide
    source = next((s for s in by_name.values() if s.name.endswith(".svs") and s not in (A, B)), None)
    if source is not None:
        C = RealSlide(source.path)
if C is None:
    check("an unopened slide to try (another .svs in the library)", False, sorted(by_name))
else:
    dc = win.annotation_doc(C)
    check("annotations of an unopened slide: no size or pixel size taken from it yet (not 1 x 1 px)",
          tuple(dc.size) == (0, 0) and dc.mpp is None, (dc.size, dc.mpp))
    if not dc.layers:
        dc.layers = [anno.Layer("Tumor", "#e0524f")]
    dc.active = 0
    box = dc.add(shapely.box(1000, 1000, 3000, 3000), "rectangle", layer=0)
    win.open_slide(C); wait(500)
    check("... the slide opened: its real size and pixel size", tuple(dc.size) == (C.width, C.height) and C.width > 1
          and dc.mpp == C.mpp and win.tools.annotate.doc is dc, (dc.size, dc.mpp, C.width, C.mpp))
    lab_ = win.tools.annotate
    lab_.set_active(0); wait(30)
    lab_.select_annotations([box], 0); wait(30)
    a0 = box.geom.area
    win.viewer.setFocus(); wait(20)                  # (as clicking the slide does)
    QTest.keyClick(win.viewer.viewport(), Qt.Key_Equal, Qt.ControlModifier); wait(50)
    got_ = lab_.selected_annotations()
    check("... and Ctrl+= expands its shape", got_ and got_[0].geom.area > a0 * 1.0001,
          (a0, got_[0].geom.area if got_ else None))
    dc.size = (1, 1)                                 # as before the fix: an edit cut to 1 x 1 px is refused
    msgs = []
    real_notify = win.notify
    win.notify = lambda text, *a: msgs.append(text)
    win.resize_selection(1); wait(30)
    win.notify = real_notify
    dc.size = (C.width, C.height)
    check("(and with the old 1 x 1 px size it was refused: the bug this fixes)", msgs and "Can't" in msgs[0], msgs)
win._store.flush() if win._store else None
ok = sum(r[1] for r in res)
for name, good, info in res:
    print(("PASS " if good else "FAIL ") + name + (f"  [{info}]" if info != "" and not good else ""))
print(f"{ok}/{len(res)} passed")
win.close()
