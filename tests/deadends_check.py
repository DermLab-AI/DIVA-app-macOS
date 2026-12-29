"""Three things that used to be dead ends, in the running app (its own data folder, a copy of a small sample slide):
a slide whose file was moved or renamed is found again with Locate file (same entry, its annotations with it, copies
and slides that moved with it too, asked first when opened, offered in the slide list); annotations are imported from
GeoJSON (DIVA's export and QuPath's, into layers by name, no doubles, one undo step, a bad file refused); Help > User
guide opens the guide formatted in DIVA's own window, and every link inside it leads to a heading.
argv: project root, output folder."""
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_deadends_")
from PySide6.QtCore import QUrl  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as A, chrome, guide, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from leave import leave  # noqa: E402

app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


sample = next((root / "data" / "sample-slides").rglob("CMU-1-Small-Region.svs"))
files = Path(tempfile.mkdtemp(prefix="diva_deadends_files_"))
(files / "old").mkdir()
a_file, b_file = files / "old" / "first.svs", files / "old" / "second.svs"
shutil.copy(sample, a_file); shutil.copy(sample, b_file)

lib = win.library
folder = lib.roots[0]
(a, b), _copies, _skipped = lib.add_files(folder, [a_file, b_file])
copy = lib.copy_slides([a], folder)[0]
win._store.flush()

win.open_slide(a); QTest.qWait(500)
doc = win.annotation_doc(a)
doc.add(A.rectangle(100, 100, 400, 300), "rectangle")
win.save_annotations(); win._store.flush()

# ---- import annotations (on the open slide)
L = win.tools.annotate
first_layer = doc.layers[0].name
export = out / "deadends.geojson"
doc.export_geojson(export)
n0, k0 = doc.count(), len(doc.layers)
L.import_geojson(str(export)); QTest.qWait(50)
check("importing what the slide already has adds nothing twice", doc.count() == n0 and len(doc.layers) == k0)


def square(x, y, s=80):
    return [[[x, y], [x + s, y], [x + s, y + s], [x, y + s], [x, y]]]


qupath = [
    {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": square(600, 600)},
     "properties": {"objectType": "annotation", "classification": {"name": "Stroma", "color": [10, 200, 30]}}},
    {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": square(800, 600)},
     "properties": {"objectType": "annotation", "classification": {"name": first_layer.upper()}}},
    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [5, 5]}, "properties": {}},
]
q = out / "qupath.geojson"
q.write_text(json.dumps(qupath), encoding="utf-8")
L.import_geojson(str(q)); QTest.qWait(50)
names = {l.name: l for l in doc.layers}
check("a QuPath file: a new layer for a new class, in its color", "Stroma" in names and names["Stroma"].color == "#0ac81e",
      [(l.name, l.color) for l in doc.layers])
check("... a class with a layer's name goes into that layer", len(names[first_layer].annos) == 2 and len(doc.layers) == k0 + 1)
cs = win.cell_set(a)
check("... a point becomes a cell dot, and it says so", "Imported 2 annotations and 1 cell" in win.st_msg.text()
      and cs is not None and len(cs) == 1, win.st_msg.text())
win.undo(); QTest.qWait(50)
check("... one undo takes the whole import back", doc.count() == n0 and len(doc.layers) == k0 and len(win.cell_set(a)) == 0)

# a file QuPath 0.4.3 itself wrote: a polygon, rectangle, ellipse, a shape with a hole, one in two parts, no class, the
# class "Tumor: Positive", a line, a point, a detection and a cell with a nucleus
real = root / "tests" / "samples" / "qupath-0.4.3.geojson"
spots = []
found, left = A.read_geojson(json.loads(real.read_text(encoding="utf-8")), (0, 0), 0.5, spots)
by = {l.name: l for l in found}
check("QuPath's own file: classes, a class under another too, and colors", sorted(by) == ["Annotation", "Stroma", "Tumor",
      "Tumor: Positive"] and by["Tumor: Positive"].color == "#c83232" and by["Tumor"].color == "#c80000", sorted(by))
check("... areas as QuPath measures them, holes and parts kept",
      [round(x.geom.area) for x in by["Tumor"].annos] == [1780337, 15000000, 160000]
      and len(by["Tumor"].annos[1].geom.interiors) == 1 and by["Tumor"].annos[2].geom.geom_type == "MultiPolygon")
check("... the point, detection and cell are cells, not shapes; the line is left out",
      [(round(s[0]), round(s[1]), s[2], s[4]) for s in spots] == [(5, 5, "Tumor", True), (32005, 1005, "Tumor", False),
                                                                  (33010, 1010, "Tumor", False)] and left == 1, spots)
L.import_geojson(str(real)); QTest.qWait(50)
check("... in the app: cells that aren't on this slide are left out", "2 cells outside the slide" in win.st_msg.text(),
      win.st_msg.text())
n1, c1 = doc.count(), len(win.cell_set(a))
L.import_geojson(str(real)); QTest.qWait(50)
check("... importing it again adds nothing", doc.count() == n1 and len(win.cell_set(a)) == c1, win.st_msg.text())
win.undo(); win.undo(); QTest.qWait(50)
check("... and it can all be undone", doc.count() == n0 and len(win.cell_set(a)) == 0, (doc.count(), n0))

# slides whose scanned area starts away from the corner (MRXS, SCN): QuPath counts from the scanned area
shifted = A.AnnotationDoc(); shifted.origin = (4960, 44710)
shifted.layers = [A.Layer("Tumor: Positive", "#c80000")]
shifted.layers[0].annos = [A.Annotation(A.rectangle(20330, 66078, 20842, 66590), "rectangle")]
shifted.rulers = [A.Ruler(20330, 66078, 20430, 66078)]
gj = json.loads(json.dumps(shifted.to_geojson()))
check("export: positions count from the scanned area", min(gj["features"][0]["geometry"]["coordinates"][0]) == [15370, 21368]
      and gj["features"][1]["geometry"]["coordinates"][0] == [15370, 21368], gj["features"][1]["geometry"])
check("... every class has a color (QuPath refuses the file otherwise)",
      all(len(f["properties"]["classification"]["color"]) == 3 for f in gj["features"]))
same = A.same_shape_keys([shifted.layers[0].annos[0].geom])
check("... DIVA reads its own file back in place", A.same_shape_keys([A.read_geojson(gj)[0][0].annos[0].geom]) == same)
theirs = {"type": "FeatureCollection", "features": [{**f, "properties": {k: v for k, v in f["properties"].items() if k != "diva"}}
                                                    for f in gj["features"]]}
lay = A.read_geojson(theirs, (4960, 44710))[0][0]
check("... and QuPath's, with the class's full name", A.same_shape_keys([lay.annos[0].geom]) == same
      and lay.name == "Tumor: Positive", lay.name)
old = {k: v for k, v in gj["diva"].items() if k != "origin"}
check("... an older DIVA export stays where it was", A.read_geojson({**gj, "diva": old}, (4960, 44710))[0][0].annos[0].geom.bounds[0]
      == 15370)
check("a class as QuPath wrote it before 0.4", A.class_of({"classification": {"name": "Tumor", "colorRGB": -3670016}})
      == ("Tumor", "#c80000"), A.class_of({"classification": {"name": "Tumor", "colorRGB": -3670016}}))
bad = out / "not.geojson"
bad.write_text('{"hello": 1}', encoding="utf-8")
L.import_geojson(str(bad)); QTest.qWait(50)
check("a file that isn't annotations is refused", "Can't import not.geojson" in win.st_msg.text() and doc.count() == n0,
      win.st_msg.text())
check("File > Import annotations… is there",
      any(x.text() == "Import annotations…" for m in win.findChildren(type(win.view_menu)) for x in m.actions()))
check("... and in the layer menu, with layers and without", "Import annotations…" in
      [e[0] for e in L.layer_menu_entries() if e])
win.save_annotations(); win._store.flush()

# ---- a moved slide (Windows won't move a file DIVA has read, so the entries are pointed at a folder that isn't there:
#      what DIVA sees after a move)
win.close_slide(a); QTest.qWait(100)
win.anno_docs.pop(id(a), None)
(files / "new").mkdir()
moved = files / "new" / "renamed.svs"
shutil.copy(a_file, moved); shutil.copy(b_file, files / "new" / "second.svs")


def lose(slide, name):
    slide.relink(files / "gone" / name, name if slide.copy_of is None else slide.name)
    lib.store.submit([("UPDATE library_slides SET path=? WHERE id=?", (str(slide.path), slide.lib_id))], versioned=False)


lose(a, "first.svs"); lose(b, "second.svs"); lose(copy, "first.svs")
win._store.flush()
check("the files are gone from where DIVA had them", not Path(a.path).exists() and not Path(b.path).exists())

asked = []
chrome.ask = lambda parent, title, text, ok="OK", cancel="Cancel": (asked.append(title), False)[1]
win.open_slide(a); QTest.qWait(100)
check("opening it asks where the file is; Cancel leaves it closed", asked == ["Slide file not found"] and a not in win.open_slides,
      asked)

ident = (a.lib_id, a.anno_key)
check("Locate file finds it", win.locate_slide(a, str(moved)) is True)
check("... the same entry, at the new file, named after it", (a.lib_id, a.anno_key) == ident and Path(a.path) == moved
      and a.name == "renamed.svs", (a.path, a.name))
check("... its copy follows", Path(copy.path) == moved, copy.path)
check("... and the slide that moved with it under its own name", Path(b.path) == files / "new" / "second.svs", b.path)
win._store.flush()
rows = dict(lib.store.db.execute("SELECT id, path FROM library_slides").fetchall())
check("... saved in the database", rows[a.lib_id] == str(moved) and rows[b.lib_id] == str(files / "new" / "second.svs"))
asked.clear()
win.open_slide(a)
for _ in range(50):                                  # (a busy computer takes longer)
    QTest.qWait(100)
    if a in win.open_slides:
        break
check("it opens, without asking", a in win.open_slides and not asked)
check("... with its annotations", win.annotation_doc(a).count() == n0, win.annotation_doc(a).count())

entries = []
from workbench import widgets  # noqa: E402
real_menu = widgets._menu


class _NoMenu:
    def exec(self, *_):
        pass


def spy(parent, items, notify):
    entries.append([e[0] for e in items if e])
    return _NoMenu()


from PySide6.QtCore import QPoint  # noqa: E402
db = win.slides
widgets._menu = spy
db.select_folder([folder["name"]]); QTest.qWait(150)
db.list.clearSelection()


def menu_for(slide):
    for i in range(db.list.count()):
        it = db.list.item(i)
        if it.data(0x0100) is slide:
            db.list.clearSelection(); it.setSelected(True); db.list.scrollToItem(it); QTest.qWait(30)
            entries.clear()
            db._slide_menu(db.list.visualItemRect(it).center())
            return entries[-1] if entries else []
    return []


check("the slide list doesn't offer Locate file for a slide that is there", "Locate file…" not in menu_for(b))
win.close_slide(b)
lose(b, "second.svs")
check("... and does for one that isn't", "Locate file…" in menu_for(b))
widgets._menu = real_menu

# ---- the preference that only applies without the graphics card
from workbench import dialogs  # noqa: E402
for gpu in (True, False):
    dlg = dialogs.PreferencesDialog(dialogs.viewer_prefs(), 512, win, gpu=gpu)
    check(f"Reduce detail while moving is {'hidden with' if gpu else 'shown without'} GPU drawing",
          dlg.reduce.isVisibleTo(dlg) is not gpu)
    dlg.deleteLater()

# ---- the user guide
win.open_guide(); QTest.qWait(300)
g = win.guide_window
check("Help > User guide opens DIVA's own window", g.isVisible() and isinstance(g, guide.GuideWindow))
plain = g.text.toPlainText()
check("... formatted: no Markdown left in the text", "**" not in plain and "| ---" not in plain and "](#" not in plain
      and "```" not in plain)
check("... its sections are listed", g.sections.count() >= 21, g.sections.count())
md = guide.PATH.read_text(encoding="utf-8")
html, headings = guide.to_html(md)
anchors = {guide.slug(t) for _l, t in headings}
links = re.findall(r'href="#([^"]+)"', html)
check("... every link inside it leads to a heading", links and not [x for x in links if x not in anchors],
      [x for x in links if x not in anchors])
bar = g.text.verticalScrollBar()
g.go(guide.slug("18. If something goes wrong")); QTest.qWait(100)
check("... a section in the list scrolls to it", bar.value() > 0, bar.value())
g.text.grab().save(str(out / "deadends_guide_text.png"))
g.go(guide.slug("5. Draw annotations")); QTest.qWait(150)
g.grab().save(str(out / "deadends_guide.png"))
win.open_shortcuts(); QTest.qWait(150)
check("Help > Keyboard shortcuts opens it at the shortcuts", win.guide_window is g and bar.value() > bar.maximum() * 0.7,
      (bar.value(), bar.maximum()))

# ---- DIVA's other documents, and the links of all of them
for name, path in (("How DIVA works", guide.METHODS), ("Third-party notices", guide.NOTICES)):
    w = win.open_doc(path); QTest.qWait(200)
    text = w.text.toPlainText()
    check(f"Help > {name} opens in a window of its own", w.isVisible() and w is not g and w.windowTitle() == name
          and "**" not in text and "| ---" not in text and w.sections.count() >= 6, (w.windowTitle(), w.sections.count()))
    w.grab().save(str(out / f"deadends_{path.stem}.png"))
g._link(QUrl("how-it-works.md#finding-nuclei")); QTest.qWait(150)
m = win.open_doc(guide.METHODS)
check("a link to another document opens it, at its place", m.isVisible() and m.text.verticalScrollBar().value() > 0)
bad = []
for rel in ("README.md", "THIRD_PARTY_NOTICES.md", "docs/user-guide.md", "docs/how-it-works.md", "tests/README.md", "tools/valis/README.md",
            "workbench/assets/models/README.md"):
    p = guide.ROOT / rel
    found = re.findall(r"\]\(([^)\s]+)\)", p.read_text(encoding="utf-8"))
    for link in found:
        f, _, a = link.partition("#")
        if link.startswith("http"):
            continue
        q = (p.parent / f).resolve() if f else p
        if not q.is_file() or a and a not in {guide.slug(t) for _l, t in guide.to_html(q.read_text(encoding="utf-8"))[1]}:
            bad.append(f"{rel}: {link}")
check("every link between the documents leads somewhere", not bad, bad)

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or info == "" else f"  [{info}]"))
sys.stdout.flush()
win.close()
leave(0 if all(ok for _n, ok, _i in res) else 1)
