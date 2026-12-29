"""Sorting the slide library (left panel): folders by name (A to Z, Z to A) or date (newest, oldest),
at every level, keeping selection and expansion; slides by name, with annotations first (counts from
open documents and from the annotation database) or with analysis results first; the sort menus
show the current choice; search still filters a sorted list; annotation counts on the rows.
argv: project root, output folder."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_sort_")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMenu  # noqa: E402

from workbench import annotations as A, slide_database as SD, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402

app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
db, res = win.slides, []
T = db.tree


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def kids(item):
    return [item.child(i).text(0) for i in range(item.childCount())]


def names():
    return [s.name for s in db.visible_slides()]


root = T.topLevelItem(0)
nat = lambda xs: sorted(xs, key=SD._natural)  # noqa: E731

# ---- folders
check("sort buttons in both headers", db.folder_sort_btn.isVisible() and db.slide_sort_btn.isVisible())
check("folders start A to Z", kids(root) == nat(kids(root)), kids(root))
db.select_folder(["Sample slides", "SVS"])
root.setExpanded(True)
db.set_folder_sort("name_desc")
check("Z to A reverses them", kids(root) == nat(kids(root))[::-1], kids(root))
check("the selected folder stays selected, the tree stays open", [i.text(0) for i in T.selectedItems()] == ["SVS"]
      and root.isExpanded())
check("its slides are still listed", db.list.count() == 4, db.list.count())
# dates: give the sample folders known dates
dated = {"SVS": 400.0, "DICOM WSI": 300.0, "OME-TIFF": 200.0, "Other formats": 100.0}
for i in range(root.childCount()):
    db.node(root.child(i))["added"] = dated[root.child(i).text(0)]
db.set_folder_sort("newest")
check("newest first", kids(root) == ["SVS", "DICOM WSI", "OME-TIFF", "Other formats"], kids(root))
db.set_folder_sort("oldest")
check("oldest first", kids(root) == ["Other formats", "OME-TIFF", "DICOM WSI", "SVS"], kids(root))
T.clearSelection()
db.select_folder(["Sample slides"])
db.new_folder(root); QTest.qWait(30)
QTest.keyClick(T.focusWidget() or T, Qt.Key_Return); QTest.qWait(50)
db.set_folder_sort("newest")
check("a new subfolder is dated now: newest puts it first", kids(root)[0] == "New folder", kids(root))
check("the new subfolder is in the real folder list (not a copy of it)",
      "New folder" in [c["name"] for c in db.node(root)["children"]] and db.node(root) is win.slides._database[0],
      [c["name"] for c in db.node(root)["children"]])
nf = next(root.child(i) for i in range(root.childCount()) if root.child(i).text(0) == "New folder")
nf.setText(0, "Cohort A"); QTest.qWait(20)
check("renaming a folder renames it in the folder list", "Cohort A" in [c["name"] for c in db.node(root)["children"]])
db.set_folder_sort("name")
check("back to A to Z (subfolders sorted too)", kids(root) == nat(kids(root)), kids(root))

# the menu shows the choice
shown = [[(x.text(), x.isChecked()) for x in btn.make_menu().actions() if x.text()]
         for btn in (db.folder_sort_btn, db.slide_sort_btn)]
check("folder sort menu: the four orders, current one ticked",
      shown and [t for t, _ in shown[0]][1:] == [t for _, t in SD.FOLDER_SORTS] and ("Name (A to Z)", True) in shown[0],
      shown[0] if shown else None)
check("slide sort menu: name, annotations, analysis results",
      len(shown) > 1 and [t for t, _ in shown[1]][1:] == [t for _, t in SD.SLIDE_SORTS], shown[1] if len(shown) > 1 else None)
check("tooltips say the current order", db.folder_sort_btn.toolTip() == "Sort folders: Name (A to Z)"
      and db.slide_sort_btn.toolTip() == "Sort slides: Name (A to Z)", db.folder_sort_btn.toolTip())

# ---- slides
db.select_folder(["Sample slides"])
all_names = names()
check("slides start by name, A to Z (numbers by value)", all_names == nat(all_names), all_names)
db.set_slide_sort("name_desc")
check("Z to A", names() == nat(all_names)[::-1], names()[:4])

# annotations: one slide annotated through an open document, one only in the database
by = {s.name: s for s in db.visible_slides()}
a_open, a_saved = by["CMU-3.svs"], by["Leica-4"]
win.open_slide(a_saved); QTest.qWait(300)
doc = win.annotation_doc(a_saved)
w, h = a_saved.width, a_saved.height
doc.add(A.rectangle(w * .1, h * .1, w * .2, h * .2), "rectangle", layer=0)
doc.add(A.rectangle(w * .3, h * .3, w * .4, h * .4), "rectangle", layer=0)
win.save_annotations(); win._store.flush()
win.close_slide(a_saved); QTest.qWait(50)
win.anno_docs.pop(id(a_saved), None)            # as if DIVA had been restarted: only the database knows
win._anno_counts = None
win.open_slide(a_open); QTest.qWait(300)
d2 = win.annotation_doc(a_open)
d2.add(A.rectangle(a_open.width * .1, a_open.height * .1, a_open.width * .2, a_open.height * .2), "rectangle", layer=0)
check("annotation counts: open document and database", win.annotation_count(a_open) == 1
      and win.annotation_count(a_saved) == 2, (win.annotation_count(a_open), win.annotation_count(a_saved)))
db.set_slide_sort("annotated")
check("with annotations first (then by name)", names()[:2] == ["CMU-3.svs", "Leica-4"]
      and names()[2:] == nat(names()[2:]), names()[:4])

# search keeps the order
db.set_slide_sort("annotated")
db.search.setText("cmu"); QTest.qWait(30)
check("search filters the sorted list, order kept", names()[0] == "CMU-3.svs" and all("cmu" in n.lower() for n in names()),
      names())
db.search.clear()

# a look at the panel
db.grab().save(str(out / "library_sorted.png"))
for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
win.close()
sys.exit(0 if all(o for _, o, _ in res) else 1)
