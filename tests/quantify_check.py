"""Quantify (quantify.py). Without the window: measuring one slide from made-up data against numbers worked out by
hand (region areas, class areas and shares inside a shape and in the tissue, nuclei and cells counted inside, per
mm²; a slide without a pixel size gets counts only); the table's columns, empty where a slide has no run; the CSV
and its head. In the running app on CMU-1-Small-Region.svs with a Tumor layer, a made-up area run, a nucleus run
and demo cells: the dialog offers them (and Whole tissue); Quantify is a queued job whose result window shows the
rows; Export CSV; a second slide without those runs gets empty columns, not 0; a slide without the layer has no row
for it; the choices are remembered; the slide list's Quantify entry and Jobs > Quantify…; the job asked for again
after a restart (jobs.py spec). A stand-in tissue mask (no slide pixels read). argv: project root."""
import csv
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_quantify_")))
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PySide6.QtCore import QEventLoop, QSettings, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as anno, dialogs, features, quantify as Q, theme  # noqa: E402
from leave import leave  # noqa: E402

# Keep the suite's preferences in its own temporary data directory.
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

# ---- without the window
# a slide 4000 x 2000 px at 0.5 µm/px (2000 x 1000 µm); tissue: its left half
tissue = np.zeros((int(1000 / MP), int(2000 / MP)), bool)
tissue[:, : tissue.shape[1] // 2] = True
labels = np.full((200, 400), 255, np.uint8)        # px 10 level-0 px a cell (5 µm)
labels[:, :100] = 0                                 # class A: x < 1000 px
labels[:, 100:200] = 1                              # class B: 1000..2000 px
box = shapely.box(500, 0, 1500, 1000)               # 1000 x 1000 px = 500 x 500 µm = 0.25 mm²
x = np.array([600., 700., 1400., 3000., 3500.])
y = np.array([100., 200., 900., 100., 1900.])
d = {"slide": None, "name": "s1.svs", "key": "k1", "mpp": 0.5, "regions": {"Tumor": box},
     "area": {"run": 4, "labels": labels, "px": 10.0, "classes": ["A", "B"]},
     "nuclei": {"run": 5, "x": x, "y": y},
     "cells": {"set": 2, "x": x, "y": y, "cls": np.array([0, 1, 1, 0, 1]), "classes": ["T", "S"]}}
opts = {"tissue": True, "layers": ["Tumor"], "area": "M", "nuclei": "N", "cells": True}
rows = Q.measure(d, opts, tissue_of=lambda s: tissue)
t, tu = rows[0], rows[1]
close = lambda a, b: a is not None and abs(a - b) < 1e-6 * max(1, abs(b))  # noqa: E731
check("one row per region, Whole tissue first", [r["region"] for r in rows] == ["Whole tissue", "Tumor"])
check("region areas: the tissue mask's (1 mm²) and the shape's (0.25 mm²)", close(t["area"], 1.0)
      and close(tu["area"], 0.25), (t["area"], tu["area"]))
check("area classes in the shape: A and B 0.125 mm² each, half of it each",
      close(tu["classes"]["A"][0], 0.125) and close(tu["classes"]["B"][0], 0.125)
      and close(tu["classes"]["A"][1], 0.5), tu["classes"])
check("area classes in the tissue: A and B 0.5 mm² each", close(t["classes"]["A"][0], 0.5)
      and close(t["classes"]["B"][0], 0.5), t["classes"])
check("nuclei counted inside: 3 in the shape (12 per mm²), 3 in the tissue (left half)",
      tu["nuclei"][0] == 3 and close(tu["nuclei"][1], 12.0) and t["nuclei"][0] == 3, (tu["nuclei"], t["nuclei"]))
check("cells by class inside the shape: T 1, S 2 (per mm²: 4, 8)", tu["cells"]["T"][0] == 1
      and tu["cells"]["S"][0] == 2 and close(tu["cells"]["S"][1], 8.0), tu["cells"])
check("each row names the runs used", tu["runs"] == {"area": 4, "nuclei": 5, "cells": 2}, tu["runs"])
d2 = {"slide": None, "name": "s2.svs", "key": "k2", "mpp": None, "regions": {"Tumor": box},
      "nuclei": {"run": 9, "x": x, "y": y}}
r2 = Q.measure(d2, dict(opts, tissue=False))
check("a slide without a pixel size: counts, no areas or densities", r2[0]["area"] is None
      and r2[0]["nuclei"] == (3, None), r2[0])
result = {"rows": rows + r2, "opts": opts, "slides": ["s1.svs", "s2.svs"], "secs": 0.1, "ended": time.time()}
cols = Q.columns(result)
heads = [h for h, _f in cols]
row2 = {h: f(result["rows"][2]) for h, f in cols}
check("the table's columns: slide, region, area, each class's mm² and %, nuclei, cells by class, the runs",
      heads[:5] == ["SLIDE", "REGION", "AREA mm²", "A mm²", "A %"] and "NUCLEI /mm²" in heads
      and "S cells" in heads and heads[-3:] == ["AREA RUN", "NUCLEI RUN", "CELL SET"], heads)
check("... a slide without a run: those columns empty, not 0", row2["A mm²"] == "" and row2["S cells"] == ""
      and row2["NUCLEI"] == "3" and row2["AREA RUN"] == "", row2)
tmp = Path(tempfile.mkdtemp(prefix="diva_q_"))
p = Q.export_csv(result, tmp / "q.csv")
lines = list(csv.reader(open(p, encoding="utf-8-sig")))
head = {r[0]: r[1] for r in lines if r and r[0].startswith("#") and len(r) > 1}
body = [r for r in lines if r and not r[0].startswith("#")]
check("CSV: its head says the DIVA version, the regions and the runs picked; then the header and a row each",
      head.get("# DIVA version") and head.get("# regions") == "Whole tissue, Tumor" and head.get("# nuclei from")
      == "N" and body[0][:3] == ["SLIDE", "REGION", "AREA mm²"] and len(body) == 4 and body[2][1] == "Tumor"
      and body[2][2] == "0.2500", (head, body[:3]))
check("summary line: rows, slides, and what was missing", "3 rows from 2 slides" in Q.summary_text(result)
      and "'M' on 1 of 2" in Q.summary_text(result), Q.summary_text(result))

# ---- in the app
from workbench import runs  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
win.quantify.tissue_of = lambda s: np.ones((int(s.height * (s.mpp or 0.5) / MP) + 2,
                                             int(s.width * (s.mpp or 0.5) / MP) + 2), bool)
by = {s.name: s for n in DATABASE for s in folder_slides(n)}
sl, other = by["CMU-1-Small-Region.svs"], by.get("CMU-3.svs") or by.get("CMU-1.svs")
win.open_slide(sl); wait(800)
doc = win.annotation_doc(sl)
lay = anno.Layer("Tumor", "#e0524f")
lay.annos.append(anno.Annotation(anno.polygonal(shapely.box(0, 0, sl.width / 2, sl.height)), "polygon"))
doc.layers = [lay]
doc.changed(); win.save_annotations(); wait(200)
key = win._cell_key(sl)
lab = np.zeros((sl.height // 16, sl.width // 16), np.uint8)
lab[:, lab.shape[1] // 2:] = 1
img = np.zeros(lab.shape + (4,), np.uint8)
rid = win.run_store.start(key, "area", "Tissue model", runs.base_record(sl))["id"]
summ, objs = runs.area_stats(lab, 16.0, sl.mpp, [{"name": "Tumor", "color": "#e0524f"},
                                                 {"name": "Stroma", "color": "#5aa0e6"}])
mid = win.feature_store.add_map(key, None, img, 16.0, labels=lab)
win.run_store.finish(rid, summ, objs, mid)
nx = np.array([10., sl.width * 0.25, sl.width * 0.75])
ny = np.array([10., sl.height * 0.5, sl.height * 0.5])
nsum, nobj = runs.nuclei_stats(nx, ny, np.ones(3), sl.mpp, 1.0)
nid = win.run_store.start(key, "nuclei", "InstanSeg", runs.base_record(sl))["id"]
win.run_store.finish(nid, nsum, nobj)
psum, pobj = runs.phenotype_stats(nx, ny, np.array([[.9, .1], [.2, .8], [.7, .3]], np.float32),
                                  [{"name": "Tumor", "color": "#e0524f"}, {"name": "Immune", "color": "#4fc3c8"}])
pid = win.run_store.start(key, "phenotype", "Phenotyper", runs.base_record(sl))["id"]
win.run_store.finish(pid, psum, pobj)
win.add_demo_cells(200, seed=1)
win.add_detected_cells(sl, np.array([float(nx[1])]), np.array([float(ny[1])]), np.array([1.0]))
wait(300)
offer = Q.choices(win, [sl, other])
check("the dialog offers the slides' layers, area runs, nucleus runs and cells (on how many slides)",
      offer["layers"] == [("Tumor", 1)] and offer["area"] == [("Tissue model", 1)]
      and offer["nuclei"] == [("InstanSeg", 1)] and offer["phenotype"] == [("Phenotyper", 1)]
      and offer["cells"] == 1, offer)
dlg = Q.QuantifyDialog([sl, other], offer, {"tissue": False, "layers": []}, win)
check("... with nothing picked as a region, Quantify is grayed and says why", not dlg.ok.isEnabled()
      and dlg.problem.text() == "Pick a region")
dlg.layers[0].setChecked(True)
dlg.area.setCurrentIndex(1); dlg.nuclei.setCurrentIndex(1); dlg.phenotype.setCurrentIndex(1)
dlg.cells.setChecked(True)
vals = dlg.values()
check("... its values", dlg.ok.isEnabled() and vals == {"tissue": False, "layers": ["Tumor"], "area": "Tissue model",
                                                       "nuclei": "InstanSeg", "phenotype": "Phenotyper",
                                                       "cells": True}, vals)
dlg.close()
o = dict(vals, tissue=True)
job = win.quantify.queue([sl, other], o)
wait_for(lambda: job.ended, 30)
qw = win.quantify.window
check("Quantify runs as a queued job and its result window opens with the rows",
      job.state == "done" and qw is not None and qw.isVisible() and qw.table.topLevelItemCount() == 3,
      (job.state, job.message))
res_ = job.result
rows = {(r["slide"], r["region"]): r for r in res_["rows"]}
tum = rows.get((sl.name, "Tumor"))
check("... the Tumor row: half the slide, nearly all of it class Tumor; 2 of 3 nuclei",
      tum is not None and tum["classes"]["Tumor"][1] > 0.97 and tum["classes"]["Stroma"][1] < 0.02
      and tum["nuclei"][0] == 2, tum and (tum["classes"], tum["nuclei"]))
whole = rows.get((sl.name, "Whole tissue"))
check("... Whole tissue: every nucleus and all editable cells, including a detected dot in its run's class", whole is not None
      and whole["nuclei"][0] == 3 and sum(n for n, _d in whole["cells"].values()) == 201
      and whole["cells"]["Nuclei"][0] == 1, whole and whole["cells"])
check("... cells per mm² for every class, a run's too",
      all(d is not None for _n, d in whole["cells"].values()) and whole["nuclei"][1] is not None
      and "Nuclei /mm²" in {head for head, _ in Q.columns(res_)})
check("... the phenotype run: each predicted class counted per region, with density and its run",
      whole["phenotypes"]["Tumor"][0] == 2 and whole["phenotypes"]["Immune"][0] == 1
      and whole["phenotypes"]["Immune"][1] is not None
      and tum["phenotypes"]["Tumor"][0] == 1 and tum["phenotypes"]["Immune"][0] == 1
      and whole["runs"]["phenotype"] == pid
      and {"Tumor predicted /mm²", "PHENOTYPE RUN"} <= {head for head, _ in Q.columns(res_)},
      whole and whole["phenotypes"])
# field-of-view point runs: the whole-slide run wins when there is one; otherwise only the field is measured
fx = [0, 0, int(sl.width * 0.5), sl.height]
fsum, fobj = runs.phenotype_stats(nx[:2], ny[:2], np.array([[.9, .1], [.2, .8]], np.float32),
                                  [{"name": "Tumor", "color": "#e0524f"}, {"name": "Immune", "color": "#4fc3c8"}])
for title in ("Phenotyper", "Field phenotyper"):
    fid = win.run_store.start(key, "phenotype", title, dict(runs.base_record(sl), region=fx))["id"]
    win.run_store.finish(fid, fsum, fobj)
check("a newer field-of-view run doesn't replace the whole-slide run of the same name",
      Q.newest_run(win.run_store, key, ("phenotype",), "Phenotyper")["id"] == pid)
fopts = {"tissue": True, "layers": [], "phenotype": "Field phenotyper"}
check("a field-of-view-only phenotype run is offered", ("Field phenotyper", 1) in Q.choices(win, [sl])["phenotype"])
frow = Q.measure(Q.gather(win, [sl], fopts)[0], fopts, tissue_of=win.quantify.tissue_of)[0]
part = frow["covered"].get("phenotype")
check("... measured over the field only: its covered area, counts inside it, density per mm² of the field",
      part is not None and 0 < part < frow["area"] * 0.6
      and frow["phenotypes"]["Tumor"][0] == 1 and frow["phenotypes"]["Immune"][0] == 1
      and abs(frow["phenotypes"]["Immune"][1] - 1 / part) < 1e-9
      and "PHENOTYPE AREA mm²" in {h for h, _ in Q.columns({"rows": [frow], "opts": fopts})}
      and "a field of view on 1" in Q.summary_text({"rows": [frow], "opts": fopts, "slides": [sl.name]}),
      (part, frow["area"], frow["phenotypes"]))
ot = rows.get((other.name, "Whole tissue"))
check("... the other slide (no runs, no Tumor layer): a Whole tissue row with empty columns; no Tumor row",
      ot is not None and ot["classes"] == {} and ot["nuclei"] is None and (other.name, "Tumor") not in rows)
out = qw.export(str(tmp / "app.csv"))
check("Export CSV writes the table", out is not None and out.exists()
      and len([r for r in csv.reader(open(out, encoding="utf-8-sig")) if r and not r[0].startswith("#")]) == 4)
qw.close()
said = []
win.notify = lambda text, *a: said.append(text)
win.slides.list.clearSelection()
check("Analyze… offers Quantify", any(e["key"] == "quantify" and e["why"] is None for e in win.analyses([sl, other])))
asked = []
orig_exec = Q.QuantifyDialog.exec
settings = dialogs.settings()
settings.setValue("quantify/options", '{"tissue": false, "layers": ["Tumor"], "area": "Tissue model"}')
settings.sync()
Q.QuantifyDialog.exec = lambda self: (asked.append(self.values()), 0)[1]
win.quantify.ask([sl])
Q.QuantifyDialog.exec = orig_exec
check("... remembered: the layer and the area run picked last time", asked[-1]["layers"] == ["Tumor"]
      and asked[-1]["area"] == "Tissue model" and not asked[-1]["tissue"], asked[-1])
wait_for(lambda: not win.jobs.busy(), 30)
n0 = len(win.jobs.jobs)
ok = win.restore_job({"how": "quantify", "slides": [key], "options": o, "title": "Quantify 1 slide"})
check("a saved Quantify job asked for again after a restart", ok and win.jobs.jobs[-1].kind == "quantify"
      and len(win.jobs.jobs) == n0 + 1)
wait_for(lambda: win.jobs.jobs[-1].ended, 30)

for n, ok, info in res:
    print(("PASS " if ok else "FAIL ") + n + (f"  [{info}]" if info not in ("", None) else ""))
print(f"{sum(ok for _, ok, _ in res)}/{len(res)} passed")
sys.stdout.flush()
leave(0)
