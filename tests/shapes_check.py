"""Shape numbers (shapestats): area, perimeter, circularity, solidity, aspect ratio, length, width, max Feret diameter,
equivalent diameter, holes and centroid, on shapes with known answers; the Label tab's table showing area and perimeter to
start with, the columns chosen from its button or by right-clicking a heading (also taking area away), the choice kept
between slides and sessions, sorting by a new column, the table scrolling sideways with more than two; the same numbers in
an area run's objects (outline traced from the class map), the Review table with all of them, the CSV, and the GeoJSON
export. Never touches the real settings. argv: project root, output folder."""
import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
os.environ.setdefault("DIVA_DATA", tempfile.mkdtemp(prefix="diva_shapes_"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtGui import QAction  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMenu  # noqa: E402
from shapely.geometry import MultiPolygon, Point, Polygon, box  # noqa: E402

from workbench import annotations as A, dialogs, runs, shapestats as S, theme  # noqa: E402
from leave import leave  # noqa: E402

settings_file = Path(os.environ["DIVA_DATA"]) / "test-preferences.ini"
dialogs.settings = lambda: QSettings(str(settings_file), QSettings.IniFormat)
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), str(info)))


def near(a, b, tol=0.02):
    return abs(a - b) <= tol * max(1.0, abs(b))


# ---- the numbers on shapes with known answers
rect = box(0, 0, 80, 60)
holed = Polygon([(0, 0), (80, 0), (80, 60), (0, 60)], [[(20, 20), (50, 20), (50, 40), (20, 40)]])
disc = Point(0, 0).buffer(20, 128)
ell = shapely.affinity.rotate(shapely.affinity.scale(Point(0, 0).buffer(10, 128), 3, 1), 30)       # 60 x 20, tilted
notch = Polygon([(0, 0), (10, 0), (10, 10), (5, 4), (0, 10)])
r = S.compute([rect, holed, disc, ell, notch])
check("area, perimeter, equivalent diameter", near(r["area"][1], 4200) and near(r["perim"][1], 380)
      and near(r["eqdiam"][2], 40, 0.01), (r["area"][1], r["perim"][1], r["eqdiam"][2]))
check("circularity: a disc is 1, a rectangle less", near(r["circ"][2], 1, 0.01) and r["circ"][0] < 0.8, r["circ"][:3])
check("solidity: a rectangle 1, a notched shape less, a holed one counts its hole", near(r["solidity"][0], 1)
      and near(r["solidity"][4], 0.7) and near(r["solidity"][1], 0.875), r["solidity"])
check("length, width and aspect ratio of a tilted ellipse (60 x 20)", near(r["length"][3], 60, 0.01)
      and near(r["width"][3], 20, 0.01) and near(r["aspect"][3], 3, 0.01), (r["length"][3], r["width"][3], r["aspect"][3]))
check("max Feret diameter: a rectangle's diagonal, a disc's width", near(r["feret"][0], 100) and near(r["feret"][2], 40, 0.01),
      (r["feret"][0], r["feret"][2]))
check("holes and centroid", list(r["holes"][:2]) == [0, 1] and near(r["cx"][0], 40) and near(r["cy"][0], 30))
check("no shapes: nothing to compute", all(len(v) == 0 for v in S.compute([]).values()))

# ---- the Label tab
app = QApplication.instance() or QApplication([]); theme.apply(app)
from workbench.app import MainWindow  # noqa: E402

win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
L = win.tools.annotate
doc = A.AnnotationDoc(mpp=0.5, slide_name="shapes")
doc.add(A.rectangle(0, 0, 100, 50), "rectangle", layer=0)          # 50 x 25 µm
doc.add(A.ellipse(300, 300, 40, 40), "ellipse", layer=0)           # a disc, radius 20 µm
doc.add(A.rectangle(500, 0, 560, 100).difference(A.rectangle(520, 20, 540, 80)), "polygon", layer=0)   # with a hole
doc.active = 0
L.set_document(doc, slide_open=True); QTest.qWait(100)


def heads():
    return [L.anno_model.headerData(c, Qt.Horizontal) for c in range(L.anno_model.columnCount())]


def cell(row, col):
    return L.table.item(row, col).text()


check("to start with: area and perimeter", heads() == ["#", "AREA µm²", "PERIM µm"], heads())
check("... the table fits its panel (no sideways scrolling)", L.table.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff)
check("a columns button beside the count, and a heading right-click, both offer the choice", L.columns_btn.isVisibleTo(L)
      and L.table.horizontalHeader().contextMenuPolicy() == Qt.CustomContextMenu)

# the menu: take what it offers and tick things
m = L._build_columns_menu()
names = [a.text() for a in m.actions() if a.text()]
check("the menu lists every number, ticked for those shown, and a reset", names[:2] == ["Area", "Perimeter"]
      and len(names) == len(S.STATS) + 1 and names[-1].startswith("Reset")
      and [a.isChecked() for a in m.actions() if a.isCheckable()][:3] == [True, True, False], names)
act = next(a for a in m.actions() if a.text() == "Aspect ratio"); act.setChecked(True)
check("ticking Aspect ratio adds its column, in the fixed order", heads() == ["#", "AREA µm²", "PERIM µm", "ASPECT"], heads())
L.set_columns(["area", "perim", "circ", "aspect", "feret", "holes", "cx"])
check("several more: all there", heads() == ["#", "AREA µm²", "PERIM µm", "CIRC", "ASPECT", "FERET µm", "HOLES", "X µm"], heads())
check("... and the table scrolls sideways", L.table.horizontalScrollBarPolicy() == Qt.ScrollBarAsNeeded
      and L.table.columnWidth(3) > 60)
check("the rectangle's numbers: area 1,250 µm², perimeter 150, aspect 2.00, Feret 55.9 (a diagonal), no holes",
      [cell(0, c) for c in (1, 2, 4, 5, 6)] == ["1,250.0", "150.0", "2.00", "55.9", "0"], [cell(0, c) for c in range(1, 8)])
check("the disc is round (circularity close to 1), the third shape has 1 hole",
      float(cell(1, 3)) > 0.97 and cell(2, 6) == "1", (cell(1, 3), cell(2, 6)))
L.table.horizontalHeader().setSortIndicator(3, Qt.DescendingOrder)       # circularity, most round first
if len(sys.argv) > 2:
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    win.tools.grab().save(str(Path(sys.argv[2]) / "label_columns.png"))
check("sorting by a new column works", cell(0, 3) == max((cell(r, 3) for r in range(3)), key=float), [cell(r, 3) for r in range(3)])
# take area away
L.set_columns([k for k in L.anno_model.cols if k != "area"])
check("area can be taken away", heads()[1] == "PERIM µm" and "AREA µm²" not in heads(), heads())
check("... the sort followed its column (circularity stays the sorted one)", L.anno_model.sort_col == 2
      and L.table.horizontalHeader().sortIndicatorSection() == 2, (L.anno_model.sort_col,))
# the choice is kept: between slides, and between sessions
doc2 = A.AnnotationDoc(mpp=0.25, slide_name="other")
doc2.add(A.rectangle(0, 0, 40, 40), "rectangle", layer=0)
L.set_document(doc2, slide_open=True); QTest.qWait(50)
check("another slide keeps the choice (and its own pixel size)", L.anno_model.cols == ["perim", "circ", "aspect", "feret", "holes", "cx"]
      and cell(0, 1) == "40.0", (L.anno_model.cols, cell(0, 1)))
from workbench.label_tab import saved_columns  # noqa: E402
check("... and so does the next session", saved_columns() == ["perim", "circ", "aspect", "feret", "holes", "cx"], saved_columns())
L.set_columns([])
check("with none chosen, only the number column (kept as none, not the default)", heads() == ["#"] and saved_columns() == [])
next(a for a in L._build_columns_menu().actions() if a.text().startswith("Reset")).trigger()
check("Reset: area and perimeter again", heads() == ["#", "AREA µm²", "PERIM µm"] and saved_columns() == ["area", "perim"], heads())

# ---- an area run's objects
cells = np.full((200, 300), 255, np.uint8)
cells[10:20, 10:20] = 0
cv2.circle(cells, (80, 60), 20, 0, -1)
cells[100:160, 10:90] = 1
cells[120:140, 30:60] = 255                                       # a hole
cells[150:152, 200:260] = 0                                       # a thin line, 60 x 2
classes = [{"name": "A", "color": "#e0524f"}, {"name": "B", "color": "#5aa0e6"}]
summ, objs = runs.area_stats(cells, 1.0, 0.5, classes)
cls = objs["cls"]
sq, dc, ln = (int(np.flatnonzero((cls == 0) & (np.abs(objs["area"] - a) < 1e-6))[0]) for a in (25.0, 314.25, 30.0))
bx = int(np.flatnonzero(cls == 1)[0])
check("a run's objects carry every shape number", all(k in objs for k in runs.SHAPE_KEYS), sorted(objs))
check("... a 10 x 10 cell square (0.5 µm cells): perimeter 20 µm, aspect 1, circularity 0.79",
      near(objs["perim"][sq], 20, 0.01) and near(objs["aspect"][sq], 1, 0.01) and near(objs["circ"][sq], 0.785, 0.02),
      (objs["perim"][sq], objs["aspect"][sq], objs["circ"][sq]))
check("... a disc: circularity near 1, equivalent diameter 20 µm", objs["circ"][dc] > 0.95 and near(objs["eqdiam"][dc], 20.2, 0.02),
      (objs["circ"][dc], objs["eqdiam"][dc]))
check("... a thin line: very elongated (aspect 30), the rectangle with a hole: 1 hole",
      near(objs["aspect"][ln], 30, 0.05) and objs["holes"][bx] == 1 and near(objs["perim"][bx], 189.5, 0.02),
      (objs["aspect"][ln], objs["holes"][bx], objs["perim"][bx]))

from workbench.review_tab import ObjectModel  # noqa: E402
om = ObjectModel()
om.set_run(objs, ["A", "B"], ["#e0524f", "#5aa0e6"], False, "µm²", 0.5)
hs = [om.headerData(c, Qt.Horizontal) for c in range(om.columnCount())]
check("the Review table: number, class, area, then every shape number and the centroid",
      hs[:4] == ["#", "CLASS", "AREA µm²", "PERIM µm"] and "CIRC" in hs and "FERET µm" in hs and hs[-2:] == ["X µm", "Y µm"]
      and om.columnCount() == 3 + 11, hs)
om.sort(hs.index("CIRC"), Qt.DescendingOrder)
top = int(om.order[0])
check("... sorted by circularity, the roundest first", top == int(np.argmax(objs["circ"])), top)
check("... a position in µm (slide pixels times the pixel size)", near(float(om.data(om.index(0, hs.index("X µm")))
      .replace(",", "")), float(objs["cx"][top]) * 0.5, 0.01))
pt = ObjectModel()
pt.set_run({"cls": np.zeros(3, np.uint8), "cx": np.zeros(3), "cy": np.zeros(3), "score": np.ones(3)}, ["N"], ["#4fc3c8"], True, "µm²", 0.5)
check("a nucleus run's table keeps its three columns", pt.columnCount() == 3)
from workbench.review_tab import ReviewTab  # noqa: E402
RT = win.tools.results
RT.objects.set_run(objs, ["A", "B"], ["#e0524f", "#5aa0e6"], False, "µm²", 0.5); RT._style_columns()
check("the Review table scrolls across and down once an area run is shown", RT.table.horizontalScrollBarPolicy() == Qt.ScrollBarAsNeeded)
RT.objects.set_run(pt.objs, ["N"], ["#4fc3c8"], True, "µm²", 0.5); RT._style_columns()
check("... and not for a nucleus run", RT.table.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff)

# ---- exports
import csv  # noqa: E402
tmp = Path(tempfile.mkdtemp(prefix="diva_shapes_csv_"))
run = {"id": 3, "kind": "area", "title": "m", "started": 1.0, "ended": 2.0, "summary": summ,
       "record": {"mpp": 2.0, "slide": {"mpp": 0.5}}}
paths = runs.export_csv(run, objs, tmp, "s.svs")
rows = list(csv.reader(open(paths[1], encoding="utf-8-sig")))
head = next(r for r in rows if r and r[0] == "object")
check("the objects CSV has a column for each number", "circularity" in head and "aspect ratio" in head
      and "max feret diameter (µm)" in head and "holes" in head and len(head) == 3 + 9 + 2, head)
body = [r for r in rows if r and r[0].isdigit()]
check("... one row per object, as many values as headings", len(body) == len(cls) and all(len(r) == len(head) for r in body))

gj = doc.to_geojson()
f0 = gj["features"][0]["properties"]["diva"]
check("the GeoJSON export has each shape's numbers (µm), under DIVA's own key", f0["unit"] == "µm"
      and near(f0["stats"]["area"], 1250) and near(f0["stats"]["perim"], 150) and near(f0["stats"]["aspect"], 2)
      and set(f0["stats"]) == set(S.KEYS), f0)
back = A.AnnotationDoc(mpp=0.5)
back.from_geojson(gj)
check("... and reading it back still works", len(back.layers[0].annos) == 3)

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
print(f"{sum(ok for _, ok, _ in res)}/{len(res)} passed")
sys.stdout.flush()
leave(0)
