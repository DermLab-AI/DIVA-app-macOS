"""The saved slide library (library.py) in the running app: first run seeds the sample slides; folders
made, renamed and nested; slides moved and copied between folders (copies named "(copy)", "(copy 2)",
each with its own annotations, starting from the original's); adding a file already in the library
makes a copy, adding it to the same folder is skipped; drag and drop onto folders (Ctrl copies, the
Trash deletes); renaming a slide; the Trash (Delete key, restore, restore when the folder is gone,
delete permanently with annotations, asking first, empty Trash); deleting a folder sends its slides to
the Trash; and everything still there after a restart. The image files are never touched.
argv: project root, output folder."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_library_")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as A, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
db = win.slides
res = []
asked = []
db.confirm = lambda title, text: (asked.append(title), True)[1]


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def tops():
    return [db.tree.topLevelItem(i).text(0) for i in range(db.tree.topLevelItemCount())]


def folder(*path):
    nodes, node = DATABASE, None
    for name in path:
        node = next(n for n in nodes if n["name"] == name)
        nodes = node["children"]
    return node


def item(node):
    return db._item_for(node)


def slide(name, node=None):
    pool = folder_slides(node) if node else [s for n in DATABASE for s in folder_slides(n)]
    return next(s for s in pool if s.name == name)


files_before = {p: p.stat().st_size for p in Path(sys.argv[1], "data", "sample-slides").rglob("*") if p.is_file()}

# ---- first run
check("first run: the sample slides, a subfolder per format, and the Trash last",
      tops()[0] == "Sample slides" and tops()[-1] == "Trash" and len(folder("Sample slides")["children"]) == 4, tops())
check("every slide entry has an id and its annotation key", all(s.lib_id and s.anno_key for n in DATABASE
                                                                for s in folder_slides(n)))

# ---- folders
it = db.new_folder(); QTest.qWait(20)
it.setText(0, "Cohort"); QTest.qWait(30)
cohort = folder("Cohort")
sub = db.new_folder(item(cohort)); QTest.qWait(20)
sub.setText(0, "Responders"); QTest.qWait(30)
resp = folder("Cohort", "Responders")
check("new folder and subfolder, renamed", cohort and resp and tops()[-1] == "Trash", tops())

# ---- move
svs = folder("Sample slides", "SVS")
cmu1 = slide("CMU-1.svs", svs)
win.open_slide(cmu1); QTest.qWait(300)
db.move_slides([cmu1], cohort)
check("move: the slide is now in Cohort, not in SVS", cmu1 in cohort["slides"] and cmu1 not in svs["slides"]
      and item(svs).text(1) == "3" and item(cohort).text(1) == "1", (item(svs).text(1), item(cohort).text(1)))
check("moving changes only the entry: same slide, its tab stays open", cmu1 in win.open_slides
      and cmu1.lib_folder == cohort["id"])

# ---- copy (own annotations, starting from the original's)
cmu3 = slide("CMU-3.svs", svs)
win.open_slide(cmu3); QTest.qWait(300)
doc3 = win.annotation_doc(cmu3)
w, h = cmu3.width, cmu3.height
doc3.add(A.rectangle(w * .1, h * .1, w * .2, h * .2), "rectangle", layer=0)
doc3.add(A.rectangle(w * .3, h * .3, w * .4, h * .4), "rectangle", layer=0)
c1 = db.copy_slides([cmu3], resp)[0]
check("copy: named '(copy)', in the target folder, the original stays", c1.name == "CMU-3.svs (copy)"
      and c1 in resp["slides"] and cmu3 in svs["slides"], c1.name)
check("the copy has its own annotation key", c1.anno_key != cmu3.anno_key)
check("the copy starts with the original's annotations", win.annotation_count(c1) == 2, win.annotation_count(c1))
win.open_slide(c1); QTest.qWait(300)
win.annotation_doc(c1).add(A.rectangle(w * .5, h * .5, w * .6, h * .6), "rectangle", layer=0)
check("then they are separate: an annotation on the copy isn't on the original",
      win.annotation_count(c1) == 3 and win.annotation_count(cmu3) == 2)
c2 = db.copy_slides([cmu3], resp)[0]
check("a second copy: '(copy 2)'", c2.name == "CMU-3.svs (copy 2)", c2.name)
added = db.add_slides(item(cohort), [str(cmu3.path)])
check("adding a file already in the library to another folder makes a copy",
      len(added) == 1 and added[0].name == "CMU-3.svs (copy 3)" and added[0] in cohort["slides"],
      [s.name for s in added])
n_svs = len(svs["slides"])
added = db.add_slides(item(svs), [str(cmu3.path)])
check("adding it to a folder it is already in does nothing", added == [] and len(svs["slides"]) == n_svs)

# ---- drag and drop (the drop handler; a real drag needs the mouse held across windows)
db.select_folder(["Sample slides", "OME-TIFF"])
db.list.selectAll()
ome = folder("Sample slides", "OME-TIFF")
leica = list(ome["slides"])
db._slides_dropped(item(resp), copy=False)
check("dropping slides on a folder moves them", all(s in resp["slides"] for s in leica) and not ome["slides"])
db.select_folder(["Cohort", "Responders"])
for i in range(db.list.count()):
    db.list.item(i).setSelected(db.list.item(i).data(Qt.UserRole) in leica)
db._slides_dropped(item(ome), copy=True)
check("Ctrl + drop copies them", len(ome["slides"]) == len(leica) and all(s.name.endswith("(copy)") for s in ome["slides"]),
      [s.name for s in ome["slides"]])

# ---- rename
db.rename_slide(cmu1, "Case 12 - CMU-1")
check("rename a slide: the library name and its open tab change, the file doesn't",
      cmu1.name == "Case 12 - CMU-1" and win.doc_tabs[id(cmu1)].text.text() == "Case 12 - CMU-1"
      and Path(cmu1.path).name == "CMU-1.svs")

# ---- Trash
db.select_folder(["Cohort"])
db.list.clearSelection()
for i in range(db.list.count()):
    db.list.item(i).setSelected(db.list.item(i).data(Qt.UserRole) is cmu1)
db.list.setFocus()
QTest.keyClick(db.list, Qt.Key_Delete); QTest.qWait(30)
trash = win.library.trash
check("Delete key: to the Trash (its tab closes)", cmu1 in trash["slides"] and cmu1 not in cohort["slides"]
      and cmu1 not in win.open_slides and db._trash_item.text(1) == "1", db._trash_item.text(1))
db.select_folder(["Trash"])
check("the Trash lists it", [s.name for s in db.visible_slides()] == ["Case 12 - CMU-1"])
db.restore_slides([cmu1])
check("restore: back in its folder", cmu1 in cohort["slides"] and not trash["slides"])

# ---- delete a folder: its slides (subfolders' too) go to the Trash
n_in = len(folder_slides(cohort))
asked.clear()
db.delete_folders([item(cohort)])
check("deleting a folder asks, removes it and its subfolders", asked == ["Delete folder"] and "Cohort" not in tops(),
      tops())
check("... its slides go to the Trash", len(trash["slides"]) == n_in and c1 in trash["slides"], len(trash["slides"]))
db.select_folder(["Trash"])
db.restore_slides([c1])
check("restoring a slide whose folder is gone: into 'Restored slides'", c1 in folder("Restored slides")["slides"]
      and "Restored slides" in tops() and tops()[-1] == "Trash", tops())

# ---- delete permanently
key2 = c2.anno_key
win.open_slide(c2); QTest.qWait(200)
win.annotation_doc(c2)
win.save_annotations(); win._store.flush()
check("(the second copy has annotations in the database)", len(win._store.live(key2)) == 2, len(win._store.live(key2)))
db.select_folder(["Trash"])
db.confirm = lambda title, text: (asked.append(title), False)[1]       # say no
for i in range(db.list.count()):
    db.list.item(i).setSelected(db.list.item(i).data(Qt.UserRole) is c2)
db.list.setFocus()
QTest.keyClick(db.list, Qt.Key_Delete); QTest.qWait(20)
check("Delete in the Trash asks first; Cancel keeps it", c2 in trash["slides"])
db.confirm = lambda title, text: (asked.append(title), True)[1]
QTest.keyClick(db.list, Qt.Key_Delete); QTest.qWait(30)
win._store.flush()
check("deleted permanently: gone from the Trash", c2 not in trash["slides"] and c2.lib_deleted)
check("... and its annotations are gone from the database", win._store.live(key2) == [])
check("... the original keeps its own", win.annotation_count(cmu3) == 2)
left = len(trash["slides"])
db.empty_trash()
win._store.flush()
check("Empty Trash", trash["slides"] == [] and left > 0 and db._trash_item.text(1) == "0")
check("the image files are untouched", {p: p.stat().st_size for p in files_before if p.exists()} == files_before)

# ---- restart: everything is still there
win.save_annotations(); win._store.flush()
layout = {n["name"]: sorted(s.name for s in folder_slides(n)) for n in DATABASE}
counts = {s.name: win.annotation_count(s) for n in DATABASE for s in folder_slides(n)}
db.grab().save(str(out / "library.png"))
win._store.close()
win2 = MainWindow(); win2.resize(1600, 960); win2.show(); QTest.qWait(300)
layout2 = {n["name"]: sorted(s.name for s in folder_slides(n)) for n in DATABASE}
check("after a restart: the same folders and slides (moves, copies, renames)", layout2 == layout,
      (layout, layout2))
counts2 = {s.name: win2.annotation_count(s) for n in DATABASE for s in folder_slides(n)}
check("... and the same annotation counts (each copy its own)", counts2 == counts, (counts, counts2))
check("... the Trash is empty, as left", win2.library.trash["slides"] == [])
existing = win2.library.all_slides()
copied = [slide for slide in existing if "(copy" in slide.name]
check("library copies preserve their source entry after reopening", bool(copied) and all(s.copy_of for s in copied))
original = next(s for s in existing if not s.copy_of and any(s.path == x.path for x in copied))
from unittest.mock import patch
with patch("workbench.slide_database.chrome.get_item", return_value=("Open existing", True)):
    paths, opened, create_copy = win2.slides._choose_duplicate_imports([str(original.path)])
check("duplicate import opens the original even when another folder contains a copy",
      not paths and opened == [original] and not create_copy)

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
win2.close()
sys.exit(0 if all(o for _, o, _ in res) else 1)
