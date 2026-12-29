"""Spatial measures (spatial.py, in Quantify). Without the window, on made-up slides whose answers are known: a round
tumor's margin, core and bands against the circle's maths, and cells placed by hand in each; the same tissue scanned
at 0.5 and 0.25 µm/px, and with pixels that aren't square, gives the same numbers; a cut edge against glass makes no
margin, a tumor with no tissue around it no bands; two tumor pieces close together don't count tissue twice; a hole
in the tumor has its own front; neighbor distances against a count by brute force; a slide without a pixel size.
Then the dialog: what shows when, its values, the choices coming back; the table and CSV; and in the app, a queued
job and a double-click on a row outlining its band on the slide. argv: project root."""
import csv
import math
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_spatial_")))
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PySide6.QtCore import QEventLoop, QSettings, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as anno, dialogs, features, quantify as Q, runs, spatial, theme  # noqa: E402
from leave import leave  # noqa: E402

settings_file = Path(os.environ["DIVA_DATA"]) / "test-preferences.ini"
dialogs.settings = lambda: QSettings(str(settings_file), QSettings.IniFormat)

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


def wait_for(cond, limit=30):
    t0 = time.time()
    while not cond() and time.time() - t0 < limit:
        wait(50)
    return cond()


app = QApplication.instance() or QApplication([]); theme.apply(app)
MP = features.MASK_MPP
SIDE = 6000.0                                                   # the made-up slides: 6 x 6 mm


def ring_mm2(r0, r1):
    return math.pi * (r1 ** 2 - r0 ** 2) / 1e6


def disk(cx, cy, r, sx, sy, hole=0.0):
    """A disc given in µm, as a polygon in the px of a slide with that pixel size."""
    g = shapely.Point(cx, cy).buffer(r, quad_segs=256)
    if hole:
        g = g.difference(shapely.Point(cx, cy).buffer(hole, quad_segs=256))
    return shapely.transform(g, lambda p: p / [sx, sy])


class Slide:
    def __init__(self, sx, sy):
        self.mpp, self.mpp_xy = (sx + sy) / 2, (sx, sy)


full = np.ones((int(SIDE / MP) + 1,) * 2, bool)
# cells by their distance from the center (3000, 3000 µm), the tumor's radius 1200 µm
R = 1200
radii = {"core": [100, 400, 600], "margin in": [800, 1150], "margin out": [1260, 1640], "far": [1800, 2500]}
allr = [r for v in radii.values() for r in v]
ang = np.linspace(0.3, 5.9, len(allr))
ux, uy = 3000 + np.array(allr) * np.cos(ang), 3000 + np.array(allr) * np.sin(ang)


def slide_data(sx, sy, geom=None, mpp=True):
    s = Slide(sx, sy)
    return {"slide": s, "name": "s.svs", "key": "k", "mpp": s.mpp if mpp else None,
            "xy": (sx, sy) if mpp else None, "size": (SIDE / sx, SIDE / sy), "notes": [],
            "regions": {"Tumor": disk(3000, 3000, R, sx, sy) if geom is None else geom},
            "cells": {"set": 1, "x": ux / sx, "y": uy / sy, "cls": np.zeros(len(ux), np.int64), "classes": ["CD8"]}}


margin = {"tissue": False, "layers": ["Tumor"], "cells": True,
          "edge": {"layer": "Tumor", "mode": "margin", "margin": 500, "step": 50, "reach": 500}}
banded = dict(margin, edge={"layer": "Tumor", "mode": "bands", "margin": 500, "step": 250, "reach": 500})


def measured(d, opts, tissue=full):
    return {r["region"]: r for r in Q.measure(d, opts, tissue_of=lambda s: tissue)}


def near(a, b, rel=0.01):
    return a is not None and abs(a - b) <= rel * abs(b)


rows = measured(slide_data(0.5, 0.5), margin)
m, c = rows.get("Tumor, margin (±500 µm)"), rows.get("Tumor, core")
check("margin and core follow the layer's own row", list(rows) == ["Tumor", "Tumor, margin (±500 µm)", "Tumor, core"],
      list(rows))
check("the margin's area is the ring's", near(m["area"], ring_mm2(700, 1700)), (m["area"], ring_mm2(700, 1700)))
check("the core's area is the inner disc's", near(c["area"], ring_mm2(0, 700)), (c["area"], ring_mm2(0, 700)))
check("cells land in the right region: 4 in the margin, 3 in the core", m["cells"]["CD8"][0] == 4
      and c["cells"]["CD8"][0] == 3, (m["cells"], c["cells"]))
check("densities are per mm² of the band", near(m["cells"]["CD8"][1], 4 / ring_mm2(700, 1700)), m["cells"])

b = measured(slide_data(0.5, 0.5), banded)
names = ["Tumor", "Tumor, inside over 500 µm", "Tumor, inside 250–500 µm", "Tumor, inside 0–250 µm",
         "Tumor, outside 0–250 µm", "Tumor, outside 250–500 µm"]
check("bands run from deep inside to far outside, in plain words", list(b) == names, list(b))
want = [ring_mm2(0, 700), ring_mm2(700, 950), ring_mm2(950, 1200), ring_mm2(1200, 1450), ring_mm2(1450, 1700)]
got = [b[n]["area"] for n in names[1:]]
check("each band's area is its ring's", all(near(g, w, 0.015) for g, w in zip(got, want)), (got, want))
check("each cell is in one band, those beyond the last in none", [b[n]["cells"]["CD8"][0] for n in names[1:]]
      == [3, 1, 1, 1, 1], [b[n]["cells"] for n in names[1:]])
check("the numeric limits, inside negative", [(b[n]["from"], b[n]["to"]) for n in names[1:]]
      == [(None, -500), (-500, -250), (-250, 0), (0, 250), (250, 500)])

# ---- resolution
for label, (sx, sy) in (("40x (0.25 µm/px)", (0.25, 0.25)), ("10x (1 µm/px)", (1.0, 1.0)),
                        ("pixels that aren't square (0.25 x 0.5)", (0.25, 0.5))):
    mean = (sx + sy) / 2                                        # the mask as features.tissue_mask lays it out
    o = measured(slide_data(sx, sy), banded, np.ones((int(SIDE / sy * mean / MP) + 1,
                                                      int(SIDE / sx * mean / MP) + 1), bool))
    check(f"same tissue at {label}: same band areas and counts",
          all(near(o[n]["area"], b[n]["area"], 0.01) for n in names[1:])
          and [o[n]["cells"]["CD8"][0] for n in names[1:]] == [3, 1, 1, 1, 1],
          ([round(o[n]["area"], 3) for n in names[1:]], [o[n]["cells"]["CD8"][0] for n in names[1:]]))


class Props:
    mpp_xy = None
    mpp = 0.25


check("pixel size: x and y from the file when it has both, else the one, else none",
      spatial.pixel_size(Slide(0.25, 0.5)) == (0.25, 0.5) and spatial.pixel_size(Props()) == (0.25, 0.25)
      and spatial.pixel_size(object()) is None)
d = slide_data(0.5, 0.5, mpp=False)
d["slide"].mpp = d["slide"].mpp_xy = None
o = measured(d, margin)
check("a slide without a pixel size: no bands, and it says so", list(o) == ["Tumor"]
      and d["notes"] == ["no pixel size, so no spatial measures"], (list(o), d["notes"]))

# ---- what is and isn't a front
half = np.zeros_like(full)
half[:, : int(3000 / MP)] = True                                # glass right of x = 3000 µm
sq = shapely.box(2000 / 0.5, 2000 / 0.5, 3000 / 0.5, 4000 / 0.5)  # its right side lies on the cut edge
em = spatial.EdgeMap(sq, half, 0.5, (0.5, 0.5), (SIDE / 0.5,) * 2, 500)
band = em.band(-100, 0)
px = lambda x, y: (np.array([x / 0.5]), np.array([y / 0.5]))  # noqa: E731
check("a cut edge against glass makes no margin", not band.contains(*px(2960, 3000))[0]
      and band.contains(*px(2040, 3000))[0])
check("... and glass is in no band", not em.band(0, 500).contains(*px(3200, 3000))[0])
none = np.zeros_like(full)
none[int(2400 / MP):int(3600 / MP), int(2400 / MP):int(3600 / MP)] = True
d = slide_data(0.5, 0.5)
o = measured(d, margin, none)
check("no tissue outside the tumor: no bands, and it says so", list(o) == ["Tumor"]
      and d["notes"] == ["no tissue outside Tumor"], (list(o), d["notes"]))

two = shapely.union(disk(2000, 3000, 500, 0.5, 0.5), disk(3400, 3000, 500, 0.5, 0.5))
em = spatial.EdgeMap(two, full, 0.5, (0.5, 0.5), (SIDE / 0.5,) * 2, 500)
masks = [em.band(lo, hi).mask for lo, hi in ((0, 250), (250, 500))]
grid_two = sum(k.astype(np.uint8) for k in masks)
check("two pieces 400 µm apart: tissue between them counts once, at its nearest edge", grid_two.max() == 1
      and em.band(0, 250).contains(*px(2700, 3000))[0] and not em.band(250, 500).contains(*px(2700, 3000))[0])
em = spatial.EdgeMap(disk(3000, 3000, 1500, 0.5, 0.5, hole=600), full, 0.5, (0.5, 0.5), (SIDE / 0.5,) * 2, 500)
check("a hole in the tumor has its own front", em.band(-100, 0).contains(*px(3650, 3000))[0]
      and em.band(0, 100).contains(*px(3550, 3000))[0])

# an area run's map is split by the same bands
labels = np.zeros((600, 600), np.uint8)
labels[:, 300:] = 1                                             # 20 px a cell at 0.5 µm/px = 10 µm
d = slide_data(0.5, 0.5)
d["area"] = {"run": 3, "labels": labels, "px": 20.0, "classes": ["A", "B"]}
o = measured(d, dict(margin, area="M"))
cl = o["Tumor, core"]["classes"]
check("area classes are measured in a band too: half the core each", near(cl["A"][0], ring_mm2(0, 700) / 2, 0.02)
      and near(cl["B"][0], ring_mm2(0, 700) / 2, 0.02), cl)

# ---- neighbors
rng = np.random.default_rng(3)
n = 3000
x, y = rng.uniform(0, 8000, n), rng.uniform(0, 8000, n)
cls = rng.integers(0, 3, n)
mine, dist = spatial.neighbours(x, y, ["Tumor", "CD8", "CD4"], cls, "Tumor", (0.25, 0.5))
um = np.column_stack((x * 0.25, y * 0.5))
brute = {k: np.sqrt(((um[cls == 0][:, None] - um[cls == i][None]) ** 2).sum(-1)).min(1)
         for i, k in ((1, "CD8"), (2, "CD4"))}
check("neighbor distances match a count by brute force, in µm", set(dist) == {"CD8", "CD4"}
      and all(np.allclose(dist[k], brute[k]) for k in brute))
d = slide_data(0.5, 0.5)
d["cells"] = {"set": 1, "x": np.array([5000., 5000, 5000, 9000]), "y": np.array([5000., 5030, 5200, 9000]),
              "cls": np.array([0, 1, 1, 0]), "classes": ["Tumor", "CD8", "CD4"]}
nopts = {"tissue": True, "layers": [], "cells": True, "neighbours": {"source": "cells", "cls": "Tumor", "within": 20}}
r = measured(d, nopts)["Whole tissue"]
med = (15 + math.hypot(2000, 1900)) / 2
check("per region: the median distance and the share with one within 20 µm", near(r["neighbours"]["CD8"][0], med, 0.001)
      and r["neighbours"]["CD8"][1] == 50, r["neighbours"])
check("a class with no cells on the slide: no distance, 0 %", r["neighbours"]["CD4"] == (None, 0.0), r["neighbours"])

# ---- the table and the CSV
opts = dict(banded, neighbours={"source": "cells", "cls": "CD8", "within": 20})
rr = list(measured(slide_data(0.5, 0.5), banded).values())
result = {"rows": rr, "opts": opts, "slides": ["s.svs", "t.svs"], "secs": 1.0, "ended": time.time(),
          "notes": {"no tissue outside Tumor": 1}}
cols = Q.columns(result)
heads = [h for h, _f in cols]
check("table: From and To in µm, and the pixel size used", heads[3:6] == ["FROM µm", "TO µm", "µm/px"], heads)
row = {h: f(rr[2]) for h, f in cols}
check("... a band's limits and pixel size", (row["FROM µm"], row["TO µm"], row["µm/px"]) == ("-500", "-250", "0.5"), row)
check("... the summary says what couldn't be measured", "no tissue outside Tumor on 1 of 2" in Q.summary_text(result))
tmp = Path(tempfile.mkdtemp(prefix="diva_sp_"))
p = Q.export_csv(result, tmp / "s.csv")
head = {x[0]: x[1] for x in csv.reader(open(p, encoding="utf-8-sig")) if x and x[0].startswith("#") and len(x) > 1}
check("CSV head: the bands and the neighbors asked for", head.get("# around the edge of")
      == "Tumor, bands every 250 µm out to 500 µm" and head.get("# neighbors") == "from CD8, within 20 µm", head)

win_ = Q.QuantifyWindow(result)
shown = [win_.table.headerItem().text(i) for i in range(win_.table.columnCount())]
check("... on screen: no From / To (the CSV's), and µm stays µm (in capitals it would read as mm)",
      shown[3] == "µm/px" and not any("FROM" in h or h.startswith("TO ") for h in shown), shown)
check("... the band at the edge ends at 0, not -0", {h: f(rr[3]) for h, f in cols}["TO µm"] == "0")
win_.close()

# ---- the dialog
offer = {"layers": [("Tumor", 1), ("Stroma", 1)], "area": [], "nuclei": [], "phenotype": [("P", 1)], "cells": 1,
         "classes": {"cells": ["Tumor", "CD8"], "phenotype": {"P": ["Immune"]}}}
dlg = Q.QuantifyDialog([type("S", (), {"name": "s.svs"})()], offer, {"tissue": True})
dlg.show(); wait(100)
tumor, stroma = dlg.layers
check("dialog: nothing spatial shows until there is something to split or measure from",
      not tumor.sub.isVisible() and not dlg.edge_row.isVisible() and not dlg.near_cells.isVisible()
      and not dlg.near_ph.isVisible())
tumor.setChecked(True); wait(50)
check("... ticking a layer shows Split by edge under it, off", tumor.sub.isVisible() and not stroma.sub.isVisible()
      and tumor.split.currentText() == "No" and not dlg.edge_row.isVisible() and "edge" not in dlg.values())
tumor.split.setCurrentIndex(1); wait(50)
check("... margin and core: one setting, 500 µm", dlg.edge_row.isVisible() and dlg.margin.isVisible()
      and not dlg.step.isVisible() and dlg.values()["edge"]["mode"] == "margin" and dlg.margin.value() == 500)
tumor.split.setCurrentIndex(2); wait(50)
check("... Bands shows every / out to", dlg.step.isVisible() and dlg.reach.isVisible() and not dlg.margin.isVisible())
stroma.setChecked(True); stroma.split.setCurrentIndex(1); wait(50)
check("... one layer is split at a time", tumor.split.currentText() == "No" and dlg.values()["edge"]["layer"] == "Stroma")
stroma.setChecked(False); tumor.split.setCurrentIndex(2)
dlg.cells.setChecked(True); wait(50)
check("... cells ticked: Neighbors appears under them with their classes", dlg.near_cells.isVisible()
      and [dlg.near_cells.combo.itemText(i) for i in range(dlg.near_cells.combo.count())] == ["None", "Tumor", "CD8"]
      and not dlg.near_cells.within.isVisible())
dlg.phenotype.setCurrentIndex(1); wait(50)
check("... and under Phenotypes, with the run's classes", dlg.near_ph.isVisible()
      and [dlg.near_ph.combo.itemText(i) for i in range(dlg.near_ph.combo.count())] == ["None", "Immune"])
dlg.near_ph.combo.setCurrentIndex(1)
dlg.near_cells.combo.setCurrentIndex(2); dlg.near_cells.within.setValue(30); wait(50)
vals = dlg.values()
check("... its values; neighbors from one set of cells at a time",
      vals["edge"] == {"layer": "Tumor", "mode": "bands", "margin": 500, "step": 50, "reach": 500}
      and vals["neighbours"] == {"source": "cells", "cls": "CD8", "within": 30}
      and dlg.near_ph.combo.currentIndex() == 0, vals)
dlg.close()
again = Q.QuantifyDialog([type("S", (), {"name": "s.svs"})()], offer, vals)
check("... and they come back the next time", again.values() == vals, again.values())
again.layers[0].setChecked(False)
check("... unticking the layer takes its bands out", "edge" not in again.values())
again.close()

# ---- in the app
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
win.quantify.tissue_of = lambda s: np.ones((int(s.height * (s.mpp or 0.5) / MP) + 2,
                                             int(s.width * (s.mpp or 0.5) / MP) + 2), bool)
sl = {s.name: s for nn in DATABASE for s in folder_slides(nn)}["CMU-1-Small-Region.svs"]
win.open_slide(sl); wait(800)
check("a real slide gives its pixel size across and down", spatial.pixel_size(sl) is not None
      and sl.mpp_xy and abs(sum(sl.mpp_xy) / 2 - sl.mpp) < 1e-9, getattr(sl, "mpp_xy", None))
doc = win.annotation_doc(sl)
lay = anno.Layer("Tumor", "#e0524f")
lay.annos.append(anno.Annotation(anno.polygonal(shapely.box(sl.width * .3, sl.height * .3, sl.width * .7,
                                                            sl.height * .7)), "polygon"))
doc.layers = [lay]
doc.changed(); win.save_annotations(); wait(200)
win.add_demo_cells(400, seed=1)
wait(300)
job = win.quantify.queue([sl], {"tissue": False, "layers": ["Tumor"], "cells": True,
                                "edge": {"layer": "Tumor", "mode": "bands", "margin": 500, "step": 100, "reach": 200}})
wait_for(lambda: job.ended, 60)
qw = win.quantify.window
check("in the app: a queued job with the layer and its 5 bands", job.state == "done" and qw is not None
      and qw.table.topLevelItemCount() == 6, (job.state, job.message))
it = qw.table.topLevelItem(4)
qw.table.itemDoubleClicked.emit(it, 0); wait(500)
check("a double-click on a band's row outlines that band on its slide", win.viewer.slide is sl
      and len(win.viewer.results.region) > 0, len(win.viewer.results.region))
win.viewer.results.update(); wait(300)
on = win.viewer.viewport().grab().toImage()
win.viewer.set_layer("tissue", False); wait(300)
check("... with no analysis result shown: the outline doesn't need one", not win.viewer.result_shown
      and len(win.viewer.results.region) > 0)
QTest.keyClick(win.viewer, Qt.Key_Escape); wait(300)
off = win.viewer.viewport().grab().toImage()
check("... Esc takes it away", not win.viewer.results.region and on != off)
qw.close()

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info not in ("", None) else ""))
print(f"{sum(ok for _, ok, _ in res)}/{len(res)} passed")
sys.stdout.flush()
leave(0)
