"""Merging annotations in the running app: with several shapes of the active layer selected, the right-click
menu (in the viewer with the Select tool, and in the Label tab's table) offers "Merge N into one annotation";
it makes one annotation of their union (touching shapes become one outline, separate ones one annotation in
several pieces), keeping the first one's database row, sign and kind, selected; one undo step; saved to the
database. Not offered for one shape. argv: project root, output folder."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_merge_")
from PySide6.QtCore import QEventLoop, QTimer, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as A, theme  # noqa: E402
A.START_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # written for slides that started with these
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
v = win.viewer; v.animate = False
lab = win.tools.annotate
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def entry(entries, start):
    return next((e for e in entries if e and e[0].startswith(start)), None)


sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(sl); wait(400)
v.fit(); wait(100)
doc = lab.doc
W, H = sl.width, sl.height
r1 = doc.add(A.rectangle(W * .10, H * .10, W * .30, H * .30), "wand", layer=0)
r2 = doc.add(A.rectangle(W * .25, H * .25, W * .45, H * .45), "wand", layer=0)      # overlaps r1
r3 = doc.add(A.rectangle(W * .60, H * .60, W * .70, H * .70), "rectangle", layer=0)  # apart
other = doc.add(A.rectangle(W * .60, H * .10, W * .70, H * .20), "rectangle", layer=0)   # not selected
keep = doc.add(A.rectangle(W * .80, H * .80, W * .90, H * .90), "rectangle", layer=0)  # not selected
lab.set_active(0); wait(50)
win.save_annotations(); win._store.flush(); wait(50)
ids = [r1.id, r2.id, r3.id]
union = A.shapely.union_all([r1.geom, r2.geom, r3.geom])

lab.select_annotations([r1], 0); wait(10)
e = entry(win.shape_menu_entries(0, 0), "Merge")
check("one shape selected: Merge is in the viewer's menu but not available", e is not None and e[2] is False, e)

lab.select_annotations([r1, r2, r3], 0); wait(10)
e = entry(win.shape_menu_entries(0, 0), "Merge")
check("three shapes selected: \"Merge 3 into one annotation\" in the viewer's right-click menu",
      e is not None and e[0] == "Merge 3 into one annotation" and e[2] is not False, e)
e2 = entry(lab.anno_menu_entries(), "Merge")
check("... and in the Label tab's right-click menu", e2 is not None and e2[0] == e[0] and e2[2] is not False, e2)

n_undo = len(doc._undo)
e[1](); wait(50)
annos = doc.layers[0].annos
m = next((a for a in annos if a.id == ids[0]), None)
check("merging leaves one annotation in their place (3 + 2 others -> 1 + 2)", len(annos) == 3 and m is not None,
      len(annos))
check("... their union: the overlapping two as one outline, the separate one as a second piece",
      m is not None and m.geom.geom_type == "MultiPolygon" and len(m.geom.geoms) == 2
      and abs(m.geom.area - union.area) < 1e-6 * union.area, (m.geom.geom_type if m else None))
check("... keeping the first one's row; a mix of kinds (wand, rectangle) becomes a polygon",
      m is not None and m.kind == "polygon", m.kind if m else None)
check("... the others untouched", other in annos and keep in annos)
check("... selected", lab.selected_annotations() == [m])
check("... one undo step", len(doc._undo) == n_undo + 1 and doc.undo_label() == "merge 3 annotations", doc.undo_label())

win.save_annotations(); win._store.flush(); wait(50)
ro = A.AnnotationStore(A.database_path(), readonly=True)
d2 = ro.load(sl.path, sl.mpp, sl.name, (sl.width, sl.height), key=sl.anno_key)
rows = {a.id: a for l in d2.layers for a in l.annos}
ro.close()
check("saved: one row with the merged shape, the other two rows gone",
      ids[0] in rows and abs(rows[ids[0]].geom.area - union.area) < 1e-6 * union.area
      and ids[1] not in rows and ids[2] not in rows and len(rows) == 3, sorted(rows))

QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(50)
annos = doc.layers[0].annos
check("Ctrl+Z brings back the three shapes as they were",
      len(annos) == 5 and sorted(a.geom.area for a in annos if a.id in ids) == sorted(g.area for g in (r1.geom, r2.geom, r3.geom)),
      len(annos))

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
win.close()
sys.exit(0 if all(o for _, o, _ in res) else 1)
