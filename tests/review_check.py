"""The Review tab and analysis runs. Without the window: an older database's results removed once (a full copy
first), a run left running marked failed, an area run's summary and objects from a made-up map (areas, counts,
the object under a point), the CSV files. In the running app on CMU-1-Small-Region.svs labeled Glass and Tissue:
no runs ("No analysis results"); two runs of an area classifier get IDs and are listed newest first, the newest
shown, without switching tabs; each keeps how it was made (model and its version, resolution, min. size, slide);
its summary and object table; picking the older run shows its overlay; table and slide both ways (rows selected
outline the objects on the slide, a Select click on an object selects its row); ticked classes become layers in
one undo step; CSV export; nucleus detection saves a run and adds unassigned dots in one undo step;
Review can add missing dots from a run; View > Analysis runs lists running
and failed runs too; deleting a run. argv: project root."""
import os
import sqlite3
import sys
import tempfile
import io
import threading
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_review_")))
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PySide6.QtCore import QEventLoop, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as anno, cells, features, runs, theme, tissue_model as tm  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


def wait_for(cond, limit=120):
    t0 = time.time()
    while not cond() and time.time() - t0 < limit:
        wait(50)
    return cond()


# ---- without the window: the store
tmp = Path(tempfile.mkdtemp(prefix="diva_runs_"))
st = anno.AnnotationStore(tmp / "annotations.sqlite")
features.FeatureStore(st)
st.db.execute("INSERT INTO feature_maps (id, slide, created, px, w, h, image) VALUES (1, 'k', 0, 1, 1, 1, NULL)")
rs = runs.RunStore(st)
check("an older database's results are removed once, after a full copy",
      rs.cleared == 1 and st.db.execute("SELECT count(*) FROM feature_maps").fetchone()[0] == 0 and
      (tmp / "annotations.before-runs.sqlite").exists())
r1 = rs.start("k", "area", "m", {"a": 1})
r2 = rs.start("k", "area", "m", {})
st.flush()
st.close()
st = anno.AnnotationStore(tmp / "annotations.sqlite")
features.FeatureStore(st)
st.db.execute("INSERT INTO feature_maps (id, slide, created, px, w, h, image) VALUES (5, 'k', 0, 1, 1, 1, NULL)")
rs = runs.RunStore(st)
check("... only once (a result made since stays); a run left running is marked failed; IDs go on",
      rs.cleared == 0 and st.db.execute("SELECT count(*) FROM feature_maps").fetchone()[0] == 1 and
      rs.get(r1["id"])["status"] == "failed" and rs.start("k", "pca", "p", {})["id"] == 3)
st.close()

m = np.zeros((40, 50), np.uint8)
m[5:15, 5:15] = 1                         # a 100-cell piece of class 1
m[20:22, 30:33] = 1                       # a 6-cell piece
m[30:35, 40:45] = 255                     # no class
summ, objs = runs.area_stats(m, 4.0, 0.5, [{"name": "A", "color": "#111111"}, {"name": "B", "color": "#222222"}])
check("an area run's summary: each class's area (µm²), share and objects; no class left out",
      summ["unit"] == "µm²" and abs(summ["classes"][1]["area"] - 106 * 4.0) < 1e-6 and
      summ["classes"][1]["objects"] == 2 and summ["classes"][0]["objects"] == 1 and
      abs(summ["total"] - (2000 - 25) * 4.0) < 1e-6 and abs(sum(c["share"] for c in summ["classes"]) - 1) < 1e-9,
      summ)
cache = {}
i = runs.object_at(m, objs, 4.0, 10 * 4.0, 10 * 4.0, cache)
check("... its objects: one row each (area, center, box), and the object under a point",
      len(objs["cls"]) == 3 and i is not None and objs["cls"][i] == 1 and objs["area"][i] == 100 * 4.0 and
      runs.object_at(m, objs, 4.0, 42 * 4.0, 32 * 4.0, cache) is None)
check("... and its perimeter (µm): a 10 x 10 cell square (4 µm cells) is about 80, a 6-cell piece smaller",
      abs(float(objs["perim"][i]) - 80) < 4 and 0 < float(objs["perim"][int(np.flatnonzero(objs["area"] == 6 * 4.0)[0])]) < 30,
      "")
run = {"id": 7, "kind": "area", "title": "m", "started": time.time(), "ended": time.time(), "summary": summ,
       "record": {"mpp": 2.0, "slide": {"mpp": 0.5}}}
paths = runs.export_csv(run, objs, tmp, "slide.svs")
check("... the objects CSV has a perimeter column", "perimeter (µm)" in paths[1].read_text(encoding="utf-8-sig"))
txt = paths[0].read_text(encoding="utf-8-sig")
check("CSV: a summary and an objects file named after the slide and run, each saying what it is",
      [p.name for p in paths] == ["slide run 7 summary.csv", "slide run 7 objects.csv"] and "# analysis,7" in txt
      and "B,424.00" in txt and len(paths[1].read_text(encoding="utf-8-sig").splitlines()) == 6 + 1 + 3)

# ---- in the app
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1500, 950); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
tab, rv, v = win.tools.ai, win.tools.results, win.viewer
v.animate = False
sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(sl); wait(800)
win.tools.tabs.setCurrentWidget(rv); wait(100)
check("a slide with no runs: 'No analysis results'", rv.empty.isVisible() and rv.empty.text() == "No analysis results"
      and not rv.run_list.isVisible())
mask = features.tissue_mask(sl, mpp=8.0)
px = sl.width / mask.shape[1]
tissue = tm.mask_geometry(mask, px)
doc = win.annotation_doc(sl)
glass_l, tissue_l = anno.Layer("Glass", "#5aa0e6"), anno.Layer("Tissue", "#e0524f")
glass_l.annos.append(anno.Annotation(anno.polygonal(shapely.box(0, 0, sl.width, sl.height).difference(
    tissue.buffer(30 * px))), "polygon"))
tissue_l.annos.append(anno.Annotation(anno.polygonal(tissue.buffer(-20 * px)), "polygon"))
doc.layers = [glass_l, tissue_l]
doc.changed(); wait(100)
win.tools.tabs.setCurrentWidget(tab); wait(100)
tab.new_model("quick"); wait(50)
tab._finish_rename()
tab.add_class("Glass", "#5aa0e6"); tab.add_class("Tissue", "#e0524f"); wait(50)
tab._rebuild(); wait(50)
mdl = tab.model
check("the Train tab has no result button any more", not hasattr(tab, "annot_btn"))
tab._train_clicked(); wait(100)
# training refines until Stop: press it once every tile is read (or after 60 s), as a user would
read_all = []
win.tissue_job.progress.connect(lambda text, _f: read_all.append(1) if text.startswith("All tiles read") else None)
wait_for(lambda: read_all or win.tissue_job is None, 60)
if win.tissue_job is not None:
    win.tissue_job.finish_now()
wait_for(lambda: win.tissue_job is None, 240)
check("trained (with the time it was trained)", mdl.get("trained") and mdl.get("trained_at"))
ids = []
for _ in range(2):
    tab.run_btn.click(); wait(100)
    wait_for(lambda: win.tissue_job is None, 120)
    ids.append(win.shown_run(sl)["id"] if win.shown_run(sl) else None)
r = win.shown_run(sl)
check("two runs get analysis IDs in order; the newest is shown; the tab didn't switch",
      ids[0] is not None and ids[1] == ids[0] + 1 and r["id"] == ids[1] and
      win.tools.tabs.currentWidget() is tab and f"Run {ids[1]}" in tab.use_status.text(), (ids, tab.use_status.text()))
rec = r["record"]
check("a run keeps how it was made: the model and its version, resolution, min. size, the slide, DIVA",
      rec["model"]["name"] == mdl["name"] and rec["model"]["version"] == tm.model_version(mdl) and
      rec["model"]["trained_at"] == mdl["trained_at"] and rec["mpp"] == mdl["mpp"] and "min_area" in rec and
      rec["slide"]["name"] == sl.name and rec["slide"]["width"] == sl.width and rec.get("diva") and
      rec.get("secs") is not None, rec)
win.tools.tabs.setCurrentWidget(rv); wait(100)
items = [rv.run_list.topLevelItem(i) for i in range(rv.run_list.topLevelItemCount())]
summ = r["summary"]
objs = win.run_store.objects(r["id"])
check("the Review tab lists the slide's runs newest first, the shown one picked",
      [int(it.text(0)) for it in items] == [ids[1], ids[0]] and rv.run_list.currentItem() is items[0])
check("... its summary: area analyzed, each class's area, share and objects; a row per object",
      len(rv.summary.rows) == 2 and "Analyzed" in rv.total.text() and
      sum(c["objects"] for c in summ["classes"]) == len(objs["cls"]) == rv.objects.rowCount() and
      abs(sum(c["area"] for c in summ["classes"]) - summ["total"]) < 1e-6 * summ["total"], rv.total.text())
from PySide6.QtWidgets import QLabel  # noqa: E402
cut = [w.text() for w in rv.summary.findChildren(QLabel) if w.isVisible() and w.text() and
       w.fontMetrics().horizontalAdvance(w.text()) > w.width() + 1]
check("... the summary fits the panel: no title or number cut off, the class names whole",
      not cut and [n.text() for n, _v in rv.summary.rows] == ["Glass", "Tissue"] and
      all("…" not in n.fontMetrics().elidedText(n.text(), Qt.ElideRight, n.width()) for n, _v in rv.summary.rows),
      cut)
tp = win.tools
right = max(tp.mapTo(win, tp.rect().topRight()).x(), rv.mapTo(win, rv.rect().topRight()).x(),
            rv.table.mapTo(win, rv.table.rect().topRight()).x())
check("... the Review page fits the panel, and the panel the window (nothing runs off the right edge)",
      rv.widget().width() <= rv.viewport().width() and right <= win.width(),
      (rv.widget().width(), rv.viewport().width(), right, win.width(), win.minimumSizeHint().width(),
       tp.minimumSizeHint().width(), rv.minimumSizeHint().width(), rv.widget().minimumSizeHint().width()))
win.grab().save(str(Path(os.environ["DIVA_DATA"]) / "review_summary.png"))
print("screenshot:", Path(os.environ["DIVA_DATA"]) / "review_summary.png")
rv.run_list.setCurrentItem(items[1]); wait(100)
check("picking the older run shows its overlay on the slide", win.shown_run(sl)["id"] == ids[0] and
      v.result is not None and v.result.get("run") == ids[0])
rv.run_list.setCurrentItem(rv.run_list.topLevelItem(0)); wait(100)

# table -> slide
big = int(np.argmax(objs["area"]))
rv.select_objects([big]); wait(100)
check("table to slide: a selected row outlines its object on the slide", len(v.results.outline) == 1 and
      rv.selected_objects() == [big])
# slide -> table: a Select click on another object (shapes hidden so the click reaches the result)
for lay in doc.layers:
    lay.shown = False
doc.changed(); wait(100)
ov = win.feature_map(sl)
other = next(i for i in np.argsort(-objs["area"]) if i != big)
mk, (bx, by) = runs.object_mask(ov["labels"], objs, int(other), {})
rr, cc = np.argwhere(mk)[len(np.argwhere(mk)) // 2]
x, y = (bx + cc + 0.5) * ov["px"], (by + rr + 0.5) * ov["px"]
next(b for b in win.tool_buttons if b.toolTip().startswith("Select")).click(); wait(50)
v.centerOn(x, y); wait(200)
QTest.mouseClick(v.viewport(), Qt.LeftButton, Qt.NoModifier, v.mapFromScene(x, y)); wait(200)
check("slide to table: a Select click on an object selects its row (and outlines it)",
      rv.selected_objects() == [int(other)] and len(v.results.outline) == 1, (rv.selected_objects(), int(other)))

# layers
n_layers = len(doc.layers)
win.review.make_layers(r, picked=[0, 1]); wait(100)
names = [l.name for l in doc.layers[n_layers:]]
check("ticked classes become layers, one each, named after the run", names == [f"Glass (run {r['id']})",
                                                                               f"Tissue (run {r['id']})"], names)
win.undo(); wait(100)
check("... one undo step takes them all away", len(doc.layers) == n_layers)

# CSV
out = Path(tempfile.mkdtemp(prefix="diva_csv_"))
win.review.choose_folder = lambda: str(out)
rv.export_btn.click(); wait(100)
check("Export CSV writes the summary and the objects", sorted(p.name for p in out.iterdir()) ==
      sorted([f"CMU-1-Small-Region run {r['id']} summary.csv", f"CMU-1-Small-Region run {r['id']} objects.csv"]),
      list(out.iterdir()))

# nuclei
cs0 = win.cell_set(sl)
n0 = len(cs0) if cs0 is not None else 0
win.tools.tabs.setCurrentWidget(tab); wait(50)
tab.close_model(); wait(50)
tab.host.run(tab.builtin); wait(100)              # (what Analyze… > Find nuclei runs)
wait_for(lambda: win.tissue_job is None, 300)
rn = win.shown_run(sl)
cs1 = win.cell_set(sl)
count = rn["summary"]["classes"][0]["count"] if rn and rn["kind"] == "nuclei" else 0
check("nucleus detection creates a Review result and editable dots in a class of its own",
      count > 50 and cs1 is not None and len(cs1) == n0 + count and
      (cs1.data["cls"][n0:] == cs1.class_of_run(rn["id"])).all() and v.cells_shown and not v.result_shown)
win.tools.tabs.setCurrentWidget(rv); wait(100)
check("the run is listed with Add to Cells", int(rv.run_list.topLevelItem(0).text(0)) == rn["id"] and
      rv.convert_btn.text() == "Add to Cells" and rv.convert_btn.isEnabled())
rv.convert_btn.click(); wait(200)
check("Add to Cells leaves existing dots alone", len(cs1) == n0 + count)
win.undo(); wait(100)
check("one undo step removes the added dots and retains the raw run",
      len(cs1) == n0 and win.run_store.get(rn["id"]) is not None)
rv.convert_btn.click(); wait(200)
check("Add to Cells restores missing run dots, in the run's class",
      len(cs1) == n0 + count and (cs1.data["cls"][n0:] == cs1.class_of_run(rn["id"])).all())

# the log
bad = win.run_store.start(win._cell_key(sl), "area", "broken", {})
win.run_store.fail(bad["id"], "out of memory")
going = win.run_store.start(win._cell_key(sl), "area", "busy", {})
win.show_runs_window(); wait(100)
rows = {int(win.runs_window.list.topLevelItem(i).text(0)): win.runs_window.list.topLevelItem(i).text(6)
        for i in range(win.runs_window.list.topLevelItemCount())}
check("View > Analysis runs lists every run, running and failed ones too, with what went wrong",
      rows.get(going["id"]) == "Running" and rows.get(bad["id"]) == "Failed: out of memory" and
      rows.get(r["id"]) == "Done", rows)
win.run_store.fail(going["id"], "Canceled", cancelled=True)
win.review.refresh(); wait(50)
check("... the Review tab lists only finished runs", all(int(rv.run_list.topLevelItem(i).text(0)) not in
                                                         (bad["id"], going["id"])
                                                         for i in range(rv.run_list.topLevelItemCount())))
win.runs_window.close()

# a run without shape numbers (made before 0.18): nothing is worked out until the Review tab is looked at, then in
# the background, and saved
def without_shapes(rid):
    o = win.run_store.objects(rid)
    for k in runs.SHAPE_KEYS:
        o.pop(k, None)
    win.run_store.save_objects(rid, o)
    win.run_store._objects.pop(rid)                  # as after a restart: read from the database again


def saved_columns(rid):
    win._store.flush()
    row = win._store.db.execute("SELECT data FROM analysis_objects WHERE run=?", (rid,)).fetchone()
    return set(np.load(io.BytesIO(row[0])).files)


win.tools.tabs.setCurrentWidget(tab); wait(50)
rid = ids[1]                                      # an area run
win.show_run(sl, rid)
without_shapes(rid)
real, asked = runs.shape_columns, []
runs.shape_columns = lambda *a, **k: (asked.append(threading.current_thread().name), real(*a, **k))[1]
win._show_result(sl); wait(300)
check("an old run, Review out of sight: opening its slide works nothing out", not asked and
      "perim" not in saved_columns(rid), asked)
win.tools.tabs.setCurrentWidget(rv)
o = win.run_store.objects(rid)
check("... opening Review lists its objects at once", rv.objects.rowCount() == len(o["cls"]), rv.objects.rowCount())
hh = rv.table.horizontalHeader()
hh.setSortIndicator(rv.objects.columnCount() - 1, Qt.DescendingOrder)      # sorted by a position column
by = rv.objects.stats[-1]
rv.select_objects([0]); wait(20)
check("... the shape columns follow, worked out in the background",
      wait_for(lambda: "perim" in rv.objects.stats, 30) is not False and "perim" in rv.objects.stats
      and asked == ["diva-shapes"], (rv.objects.columnCount(), asked))
check("... the selection and sorting kept", rv.selected_objects() == [0] and rv.objects.stats[rv.objects.sort_col - 3]
      == by and hh.sortIndicatorSection() == rv.objects.sort_col, (rv.selected_objects(), rv.objects.sort_col, by))
hh.setSortIndicator(0, Qt.AscendingOrder)
check("... and saved, so it happens once", "perim" in saved_columns(rid))
without_shapes(rid)
asked.clear()
again = out / "again"
again.mkdir(exist_ok=True)
win.review.choose_folder = lambda: str(again)
win.review.export_csv(win.shown_run(sl)); wait(100)
check("... a CSV export of one has them at once", any("perimeter" in p.read_text(encoding="utf-8-sig")
                                                     for p in again.glob("*objects.csv")) and asked, asked)
runs.shape_columns = real

# deleting
win.review.confirm = lambda *a: True
win.review.delete_run(rn["id"]); wait(100)
check("deleting a run asks, removes it from the list and shows the next newest",
      win.run_store.get(rn["id"]) is None and win.shown_run(sl)["id"] == ids[1] and
      int(rv.run_list.topLevelItem(0).text(0)) == ids[1])

win.close()
ok = sum(r_[1] for r_ in res)
for name, good, info in res:
    print(("PASS " if good else "FAIL ") + name + (f"  [{info}]" if info != "" and not good else ""))
print(f"{ok}/{len(res)} passed")
