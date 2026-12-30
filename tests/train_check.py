"""The Train tab, basic functions only, on CMU-1-Small-Region.svs: no model at first; a new area classifier (four
types offered); classes matching annotation layers by name (Glass, Tissue, drawn here from
the tissue mask) or chosen by hand; the slides found by themselves, left out and used again; training (worker thread,
a learning curve drawn while it reads, Finish now, fixed check areas, validation score); running it on the slide (a saved, shown analysis result); a class made into an
annotation layer (one undo step); export and import; an older saved model brought up to date; saved models; the
area segmentation type. argv: project root."""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_train_")))
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PySide6.QtCore import QEventLoop, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as anno, features, resources, theme, tissue_model as tm  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench import sessionlog as _slog  # noqa: E402
LOGGED, _log = [], _slog.log
_slog.log = lambda kind, text: (LOGGED.append(text), _log(kind, text))[1]
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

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


def wait_job(limit=180):
    t0 = time.time()
    while win.tissue_job is not None and time.time() - t0 < limit:
        wait(100)


def check_field_of_view(model):
    view = win.viewer
    scale = view.transform().m11()
    center = view.mapToScene(view.viewport().rect()).boundingRect().center()
    preview = win.live_preview.isChecked()
    win.live_preview.setChecked(False)
    view._set_view(2.0, QPointF(sl.width / 2, sl.height / 2))
    rect = view.mapToScene(view.viewport().rect()).boundingRect()
    x0, y0 = max(0, int(np.floor(rect.left()))), max(0, int(np.floor(rect.top())))
    x1, y1 = min(sl.width, int(np.ceil(rect.right()))), min(sl.height, int(np.ceil(rect.bottom())))
    previous = win.shown_run(sl)["id"]
    tab.run_scope.setCurrentIndex(tab.run_scope.findData("view"))
    correct_button = tab.run_btn.text() == "Run on field of view"
    tab.run_btn.click()
    complete = wait_for(lambda: win.shown_run(sl)["id"] != previous and win.tissue_job is None, 120)
    run = win.shown_run(sl)
    overlay = win.feature_map(sl)
    check(f"{model['kind']} runs in the selected field of view",
          correct_button and complete and run["record"].get("region") == [x0, y0, x1 - x0, y1 - y0]
          and overlay is not None and overlay["params"].get("model_id") == model["id"], run["record"].get("region"))
    tab.run_scope.setCurrentIndex(tab.run_scope.findData("slide"))
    view._set_view(scale, center)
    win.live_preview.setChecked(preview)


app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
tab = win.tools.ai
check("no model at first: train a new one or open one, and no other section", tab.model is None
      and not tab.empty_box.isHidden() and tab.choose_box.isHidden() and tab.model_box.isHidden()
      and all(s.isHidden() for s in tab.sections))
tab.new_btn.click(); wait(50)
check("... a new one: choose one type, nothing made yet; Back returns", not tab.choose_box.isHidden()
      and tab.empty_box.isHidden() and tab.model is None and not tab.models
      and [c.name for c in tab.cards.values()] == ["Area classifier", "Area segmentation", "Cell phenotyping"])
tab.choose_back.click(); wait(30)
check("... back at the first question", not tab.empty_box.isHidden() and tab.choose_box.isHidden())

sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(sl); wait(800)
# labels: a Glass layer and a Tissue layer, drawn from the tissue mask (kept away from the edge between them)
m = features.tissue_mask(sl, mpp=8.0)
px = sl.width / m.shape[1]
tissue = tm.mask_geometry(m, px)
doc = win.annotation_doc(sl)
glass_l, tissue_l = anno.Layer("Glass", "#5aa0e6"), anno.Layer("tissue", "#e0524f")
glass_l.annos.append(anno.Annotation(anno.polygonal(shapely.box(0, 0, sl.width, sl.height).difference(
    tissue.buffer(30 * px))), "polygon"))
tissue_l.annos.append(anno.Annotation(anno.polygonal(tissue.buffer(-20 * px)), "polygon"))
doc.layers = [glass_l, tissue_l]
doc.changed()

win.tools.tabs.setCurrentWidget(tab); wait(100)
check("the three model types are available; detection is an analysis", [k for k, *_ in tm.TYPES] ==
      ["quick", "deep", "phenotype"] and all(r for *_, r in tm.TYPES))
tab.new_btn.click(); tab.cards["quick"].click(); wait(50)
tab._finish_rename()
from PySide6.QtWidgets import QComboBox  # noqa: E402
check("no dropdown in the tab; nothing to run yet, so no Run", not tab.findChildren(QComboBox) and tab.run_step.isHidden())
check("a new area classifier: its sections show, no classes yet, Train disabled with why",
      tab.model is not None and not tab.sections[0].isHidden() and not tab.model["classes"]
      and not tab.train_btn.isEnabled() and tab.type_label.text() == ""   # (its name says the type)
      and "two classes" in tab.ready_hint.text(), tab.ready_hint.text())
tab.add_class("Glass", "#5aa0e6"); tab.add_class("Tissue", "#e0524f"); wait(50)
areas = tab._summary[0][2] if tab._summary else []
check("classes match their layers by name (capitals ignored); the slide is found by itself, with its areas",
      tab._links == [[glass_l.id], [tissue_l.id]] and [s for s, *_ in tab._summary] == [sl]
      and tab.training_slides() == [sl] and len(areas) == 2 and all(a > 0 for a in areas), (tab._links, areas))
check("each class row has a visible ⋯ button", all(tab.class_list.itemWidget(tab.class_list.topLevelItem(i), 2)
                                                   is not None for i in range(2)))
doc.record("rename"); glass_l.name = "Background"; doc.changed(); tab.refresh_counts(); wait(50)
check("... a layer renamed away from the class's name drops out: the class shows None (nothing labeled), Train waits",
      tab._links[0] == [] and "None" in tab.class_list.topLevelItem(0).text(1) and not tab.train_btn.isEnabled(),
      tab.ready_hint.text())
tab.set_class_layers(0, [glass_l.id]); wait(50)
check("... layers chosen by hand are kept by ID, whatever their name",
      tab._links[0] == [glass_l.id] and not tab.model["classes"][0]["auto"] and tab.train_btn.isEnabled())
tab.match_by_name(0); doc.undo(); tab.refresh_counts(); wait(50)
check("... back to matching by name, the layer named Glass again", tab.model["classes"][0]["auto"]
      and tab._links[0] == [glass_l.id])
it = tab.slide_list.topLevelItem(0)
it.setCheckState(0, Qt.Unchecked); wait(50)
check("unticking the slide leaves it out: Train waits, saying why", tab.training_slides() == []
      and tab.model["excluded"] == [win._cell_key(sl)] and not tab.train_btn.isEnabled()
      and "Tick" in tab.ready_hint.text() and tab.slide_badge.text() == "0 of 1", tab.ready_hint.text())
tab.set_left_out([sl], False); wait(50)
check("... and used again", tab.training_slides() == [sl] and tab.model["excluded"] == [])
tab.slide_list.topLevelItem(0).setSelected(True); tab._leave_out_selected(); wait(50)
check("Delete on a selected slide leaves it out too", tab.training_slides() == [])
tab.set_left_out([sl], False); wait(50)
tab.res_combo.highlighted.emit(0); wait(50)
hint = win.viewer._cell_hint
check("browsing the Resolution list shows the cell size in the viewer (1 µm/px: 4 µm squares)",
      hint is not None and hint[1] == "Finest detail: 4 µm" and abs(hint[0] * sl.mpp - 4.0) < 0.01, hint)
check("validation on areas of every slide by default", tab.model.get("val_mode") == "areas"
      and tab.val_mode.currentData() == "areas")
# the area split: held-out blocks, a rim of each used for neither side, so no validation cell touches a training cell
rr, cc = np.mgrid[0:64, 0:64]
rc = np.stack([rr.ravel(), cc.ravel()], 1).astype(np.int32)
yy = (rc[:, 1] >= 32).astype(np.int16)
tr_, va_ = tm.split_areas([(rc.astype(np.float32), yy, rc)], 0.25, 2)
tr_pos = {tuple(v) for v in tr_[0][0].astype(int)}
va_pos = [tuple(v) for v in va_[0][0].astype(int)]
touch = any((r + dr, c + dc) in tr_pos for r, c in va_pos for dr in (-1, 0, 1) for dc in (-1, 0, 1))
check("area split: both classes kept back, no validation cell next to a training cell",
      len(va_pos) > 0 and set(va_[0][1].tolist()) == {0, 1} and not touch)
part = rc[:, 0] < 32                                   # half of it read so far: its blocks stay on the same side
tr_h, va_h = tm.split_areas([(rc[part].astype(np.float32), yy[part], rc[part])], 0.25, 2)
held_full = {tuple(v) for v in va_[0][0].astype(int)}
held_half = {tuple(v) for v in va_h[0][0].astype(int)}
check("area split is fixed: a block held back stays held back as more is read (the curve checks on the same areas)",
      held_half and held_half <= held_full and not ({tuple(v) for v in tr_h[0][0].astype(int)} & held_full),
      (len(held_half), len(held_full)))

check("whole-slide validation holds an image only if training keeps every represented class",
      tm.whole_slide_holdout([[3, 2], [3, 0], [0, 2]], .2) in ({1}, {2})
      and not tm.whole_slide_holdout([[3, 0], [0, 2]], .2))

# ---- this computer, and keeping each job within the memory free
total, free = resources.memory()
check("this computer's memory is read (total, free right now)", 0 < free <= total, (total, free))
g = resources.ai_gpu()
check("AI runs on the graphics card with the most memory of its own", g is None or
      g[2] == max(m_ for _i, _n, m_ in resources.gpus()), resources.gpus())
tab.show_computer(); wait(30)
check("Settings shows this computer on one line (memory free, the graphics card; in full in its tooltip)",
      " GB (" in tab.computer.text() and "free)" in tab.computer.text() and not tab.computer.wordWrap() and
      tab.computer.toolTip().startswith("This computer: "), (tab.computer.text(), tab.computer.toolTip()))
links = tab._links
items = [(sl, tm.class_regions(win._store, win._cell_key(sl), links))]
plan = tm.training_plan(tab.model, items)
check("training reads a planned sample: a few tiles, a small amount held, not cut short",
      0 < len(plan["units"]) <= tm.MAX_TILES and plan["bytes"] < 200 * 1024 ** 2 and not plan["cut"],
      (len(plan["units"]), plan["bytes"]))
tiny = tm.training_plan(tab.model, items, room=1_000_000)
check("... with little memory free the sample is cut short (and says so)", tiny["cut"], tiny["bytes"])
# a slide-sized labeled area: the plan stays small however much is labeled
whole = [anno.polygonal(shapely.box(0, 0, sl.width, sl.height)), anno.polygonal(shapely.box(0, 0, sl.width / 2,
                                                                                            sl.height))]
units = tm.plan_units(sl, whole, tm.TILE * tm._cell_px(sl, 1.0)[0])
check("plan_units finds the labeled squares and each class's area in them", units and
      abs(sum(u[2][0] for u in units) - sl.width * sl.height) < 1e-3 * sl.width * sl.height, len(units))
asked = []
real_budget = resources.budget
resources.budget = lambda share=resources.SHARE: 1_000_000          # almost no memory free
tab.host.confirm = lambda title, text, go: asked.append(text) or False
tab._train_clicked(); wait(50)
check("too little memory free: asks before training, and Cancel starts nothing", asked and win.tissue_job is None
      and "free" in asked[0], asked)
resources.budget = real_budget
del tab.host.confirm
said = []
_set_progress = tab.set_progress
tab.set_progress = lambda text, frac: (said.append((text, frac)), _set_progress(text, frac))
stages = []
_set_stage = tab.set_stage
tab.set_stage = lambda st: (stages.append(st), said.append(("stage", st)), _set_stage(st)) if st else _set_stage(st)
tab._train_clicked(); wait(100)
check("training runs on a worker thread (the button says Stop, nothing else shows)", win.tissue_job is not None
      and tab.train_btn.text() == "Stop" and tab.continue_btn.isHidden())
wait_for(lambda: "All tiles read" in tab.run_status.text(), 240)
tab._train_clicked()                                   # Stop: it never stops on its own
wait_job()
tab.set_progress = _set_progress
tab.set_stage = _set_stage
mod = tab.model
met = mod.get("metrics", {})
cv = mod.get("curve", {})
check("validated on held-out areas", "areas" in met.get("validated_on", ""), met.get("validated_on"))
check("trained: validation over 90% correct, a loss curve (train and val, over time) saved and drawn, its last "
      "point the final model",
      mod.get("trained") and met.get("accuracy", 0) > 0.9 and cv.get("acc") and
      abs(cv["acc"][-1] - met["accuracy"]) < 1e-9 and tab.curve.acc == cv["acc"]
      and len(cv["train"]) == len(cv["val"]) == len(cv["t"]) == len(cv["acc"]) and tab.curve.train == cv["train"]
      and tab.curve.val == cv["val"] and all(v is not None and v > 0 for v in cv["train"] + cv["val"]), (met.get("accuracy"), cv))
texts = [s for s, _f in said if s != "stage"]


def rising(xs):
    return all(b >= a - 1e-9 for a, b in zip(xs, xs[1:]))


parts, cur = [], None                                  # the bar's values per stage
for a, b in said:
    if a == "stage":
        cur = []
        parts.append((b, cur))
    elif cur is not None and isinstance(b, float) and b >= 0:
        cur.append(b)
check("the bar in two stages: red while it reads the validation areas (rising to full), then starting over gray "
      "while it reads training tiles (rising); the lines say which", stages[:1] == ["validation"] and
      texts[0].startswith("Reading validation areas") and parts and parts[0][1] and abs(parts[0][1][-1] - 1) < 1e-9
      and all(rising(v) for _st, v in parts) and
      (("training" in stages and any(t.startswith("Reading training tiles") for t in texts))
       or "Reading validation areas 1/1" in texts),    # (a one-tile sample here: all of it is validation)
      (stages, texts[:2] + texts[-2:]))
from workbench.widgets import _nice_span, _time_ticks  # noqa: E402
span = _nice_span(tab.curve.tx[-1])
check("the loss chart's time axis starts at 0 and reaches past the last point, its labels whole steps",
      _time_ticks(span)[0] == 0 and span >= tab.curve.tx[-1] and _time_ticks(span)[-1] == span, (tab.curve.tx[-1], span))
check("Stop ends it (one line says so; the chart stays shown); then Train again and Continue training",
      met.get("stopped") == "finish" and cv.get("stop") == ["finish"] and tab.curve.isVisible() and
      tab.run_status.text().startswith("Trained") and not tab.run_status.wordWrap() and
      tab.train_btn.text() == "Train again" and not tab.continue_btn.isHidden(),
      (met.get("stopped"), tab.run_status.text()))


def run_job(model, finish_at_first=False):
    """A training job straight on this slide's labels, a quick fit after every tile (normally every 1.5 s)."""
    real_every = tm.PREVIEW_EVERY
    tm.PREVIEW_EVERY = 0.0
    plan_ = tm.training_plan(model, items)
    job = tm.TrainJob(model, items, plan_)
    out = {"points": []}
    job.curve.connect(lambda c: out["points"].append(len(c["acc"])))
    if finish_at_first:
        job.curve.connect(lambda c: job.finish_now())
    job.progress.connect(lambda t, f: "All tiles read" in t and job.finish_now())   # (it trains until Stop)
    job.finished.connect(lambda r: out.update(r=r))
    job.failed.connect(lambda e: out.update(e=e))
    job.start()
    t0 = time.time()
    while not ("r" in out or "e" in out) and time.time() - t0 < 120:
        wait(50)
    tm.PREVIEW_EVERY = real_every
    return plan_, out


fine = dict(mod, mpp=0.5)                              # 0.5 µm/px: this small slide is several tiles
plan_, out = run_job(fine)
fc = out.get("r", {}).get("curve", {})
check("the curve fills in while it reads: points before the final fit, the share read rising",
      len(plan_["units"]) >= 3 and len(fc.get("acc", [])) >= 3 and fc["read"] == sorted(fc["read"])
      and out["points"][0] == 1, (out.get("e"), len(plan_["units"]), fc))
check("no Finish now button or versions list (Stop keeps what it has learned)", not hasattr(tab, "finish_btn")
      and not hasattr(tab, "versions"))
# Finish now: stops reading at the next tile and fits on what is read
plan_, out = run_job(fine, finish_at_first=True)
fr = out.get("r", {})
check("Finish now: stops reading after the point it was pressed at and fits on what is read (a usable model)",
      fr.get("head") is not None and len(fr["curve"]["acc"]) == 2 and fr["metrics"].get("accuracy", 0) > 0.8
      and fr["curve"]["read"][-1] < 1.0,
      (out.get("e"), len(plan_["units"]), fr.get("curve")))

asked = []
real_memory = resources.memory
resources.memory = lambda: (16 * resources.GB, 100 * 1024 ** 2)
tab.host.confirm = lambda title, text, go: asked.append(text) or False
tab.run_btn.click(); wait(50)
check("running with too little memory free: asks first, and Cancel starts nothing", asked and win.tissue_job is None,
      asked)
resources.memory = real_memory
del tab.host.confirm
tab.run_btn.click(); wait(30)
check("running it: its own bar under the Run button (Run says Stop), the training bar and button left alone",
      win.tissue_job is not None and not tab.run_progress.isHidden() and tab.progress.isHidden() and
      tab.run_btn.text() == "Stop" and tab.train_btn.text() != "Stop" and not tab.train_btn.isEnabled())
wait_job()
check("... gone when it's done", tab.run_progress.isHidden() and tab.run_btn.text() == "Run on this slide")
fm = win.feature_map(sl)
check("run on the slide: a saved analysis result from this model, shown", fm is not None and
      fm.get("params", {}).get("model_id") == mod["id"] and win.viewer.result is not None)
win._store.flush()
row = win.feature_store.latest_map(win._cell_key(sl))
check("... read back from the database with its model, classes and class numbers", row is not None and
      row["params"].get("model_id") == mod["id"] and len(row["params"].get("classes", [])) == 2 and
      row["labels"] is not None and row["labels"].shape == row["image"].shape[:2]
      and set(np.unique(row["labels"]).tolist()) <= {0, 1})
cells = tm.cells_from_image(fm["image"], fm["params"]["classes"]) if fm else None
share = float((cells == 1).mean()) if cells is not None else 0
want = float(m.mean())
check("its tissue share is close to the tissue mask's", abs(share - want) < 0.1, (round(share, 2), round(want, 2)))
check("the result is an analysis run (the Review tab makes layers from it)", win.shown_run(sl) is not None and
      win.shown_run(sl)["kind"] == "area" and not hasattr(tab, "annot_btn"))

win._store.flush()
saved = {x["name"]: x for x in win.model_store.all()}
s = saved.get(mod["name"])
check("the model is saved with its classes, slides and trained head", s is not None and len(s["classes"]) == 2
      and s["slides"] and s["head"] is not None and s["trained"])

check_field_of_view(mod)

# ---- handed to the helper program; an older saved model brought up to date
path = Path(os.environ["DIVA_DATA"]) / "handed.npz"
tm.write_model(mod, path)
im = tm.read_model(path)
check("the helper program gets the model as it is: classes and trained part", im["trained"]
      and [c["name"] for c in im["classes"]] == ["Glass", "Tissue"] and set(im["head"]) == set(mod["head"])
      and all(np.array_equal(im["head"][k], mod["head"][k]) for k in im["head"]), list(im["head"] or {}))
old = {"name": "Old", "classes": [{"name": "Glass", "color": "#5aa0e6", "layers": [glass_l.id]},
                                  {"name": "Tissue", "color": "#e0524f", "layers": [tissue_l.id]}],
       "slides": [win._cell_key(sl)]}
tab._upgrade(old, tab.host.layer_catalog())
check("an older saved model: classes linked to layers of their name match by name; its slide still used",
      all(c["auto"] for c in old["classes"]) and old["excluded"] == [])

# ---- the deep model (a few training steps only, to stay quick)
os.environ["DIVA_DEEP_REPORT_S"] = "0.05"          # a curve point every 0.05 s (normally 1 s)
tab.duplicate_model("deep"); wait(50)
dm = tab.model
check("Area segmentation: a duplicate as that type needs training again", dm.get("kind") == "deep"
      and not dm.get("trained") and tab.train_btn.isEnabled() and tab.type_label.text() == "Area segmentation")
tab._train_clicked(); wait(100)
wait_for(lambda: len(tab.curve.train) >= 60, 600)     # it trains until Stop (a report every 0.05 s here)
tab._train_clicked()
wait_job(300)
dmet = dm.get("metrics", {})
check("Area segmentation: trained in its own process while reading, validation over 90% correct, a learning "
      "curve with its loss", dm.get("trained") and dmet.get("accuracy", 0) > 0.9 and len(tab.curve.acc) >= 3 and
      len(tab.curve.train) == len(tab.curve.val) == len(tab.curve.tx) >= 3 and
      tab.curve.checkpoint and tab.curve.checkpoint["loss"] in tab.curve.val and
      tab.curve.saved_text().startswith("Saved at "),
      (dmet, len(tab.curve.acc), tab.run_status.text()))
check("Area segmentation: it trains until Stop, keeping the best network and its weights to continue from",
      dmet.get("stopped") == "finish" and dmet.get("recall") and
      "state" in dm["head"], (dmet.get("stopped"), tab.run_status.text()))
tab.run_btn.click(); wait(100); wait_job(300)
fm = win.feature_map(sl)
dcells = tm.cells_from_image(fm["image"], fm["params"]["classes"]) if fm else None
check("Area segmentation: run on the slide, a finer map than the quick model's, tissue share near the mask's",
      fm is not None and fm["params"].get("model_id") == dm["id"] and fm["px"] < 8
      and dcells is not None and abs(float((dcells == 1).mean()) - want) < 0.1,
      (fm["px"] if fm else None, float((dcells == 1).mean()) if dcells is not None else None))

check_field_of_view(dm)

startup = tm.TrainJob(dm, items)
check("stopping segmentation before its first fit cancels without requesting a checkpoint",
      startup.finish_now() and startup._cancel.is_set() and not startup._enough.is_set())

if sys.platform in ("win32", "darwin"):
    from unittest.mock import patch

    start_child = tm.subprocess.Popen
    devices = []

    def crash_first(args, **kwargs):
        devices.append(kwargs["env"].get("DIVA_AREA_CPU"))
        if len(devices) == 1:
            # A native failure has an NTSTATUS on Windows and a negative signal code on POSIX.
            crash = "import os; os._exit(-1073741819)" if os.name == "nt" else "import os; os.kill(os.getpid(), 9)"
            return start_child([sys.executable, "-I", "-c", crash], **kwargs)
        return start_child(args, **kwargs)

    bounds = (0, 0, 256, 256)
    from workbench import area_helper
    area_helper.close()                              # (one is open from the runs above)
    with patch.object(tm.subprocess, "Popen", crash_first):
        mapped, step, device = tm.RunJob(mod, sl, bounds)._isolated_map()
    check("a native GPU worker failure retries the area run on CPU and leaves DIVA running",
          len(devices) == 2 and devices[-1] == "1" and device == "CPU" and mapped.size > 0 and step > 0)
    check("... and the next run tries the graphics card again", area_helper._open[0] is None)
    first, again = tm.RunJob(mod, sl, bounds), tm.RunJob(mod, sl, bounds)
    a = first._isolated_map()[0]
    pid = area_helper._open[0].proc.pid
    b = again._isolated_map()[0]
    check("the helper stays open: the next run starts nothing and gives the same", np.array_equal(a, b)
          and area_helper._open[0].proc.pid == pid and "starting the helper" in first.steps
          and "starting the helper" not in again.steps, (first.steps, again.steps))
    stopped = tm.RunJob(mod, sl, bounds)
    stopped.cancel()
    try:
        stopped._isolated_map()
        said = ""
    except RuntimeError as e:
        said = str(e)
    check("stopping a run closes the helper; the next run works", said == "Canceled" and area_helper._open[0] is None
          and np.array_equal(tm.RunJob(mod, sl, bounds)._isolated_map()[0], a), said)
    area_helper.close()
    with patch.object(area_helper, "IDLE_S", 1):
        tm.RunJob(mod, sl, bounds)._isolated_map()
        idle = area_helper._open[0]
        check("left alone, the helper closes itself; the next run opens another", wait_for(lambda: not idle.alive(), 20)
              and np.array_equal(tm.RunJob(mod, sl, bounds)._isolated_map()[0], a)
              and area_helper._open[0] is not idle)
    area_helper.close()

timed = [t for t in LOGGED if " steps: " in t]
check("a run's log line says where its time went", any(all(k in t for k in ("starting the helper", "loading the model", "reading the slide")) for t in timed), timed[-2:])
win.close(); wait(200)
try:                                               # starting DIVA with a trained model saved (crashed once)
    win2 = MainWindow(); win2.show(); wait(300)
    t2 = win2.tools.ai
    fresh = t2.model is None and not t2.empty_box.isHidden() and t2.open_btn.isEnabled()
    t2.set_model(0); wait(50)
    m2 = t2.model
    check("DIVA starts fresh with saved models (Open saved… offered); opening one shows it, trained", fresh
          and m2 is not None and m2.get("trained") and m2.get("head") is not None and not t2.sections[0].isHidden())
    check("a trained model opens with its finished steps folded and Run open", not any(
        s.is_open() for s in t2.sections[:3]) and t2.run_step.is_open() and not t2.run_step.isHidden()) if m2 and not m2.get("stale") else None
    t2.back_btn.click()
    check("Back: the first question again", t2.model is None and not t2.empty_box.isHidden())
    win2.close()
except Exception as e:
    check("DIVA starts fresh with saved models; opening one shows it", False, repr(e))

ok = sum(r[1] for r in res)
for name, good, info in res:
    print(("PASS " if good else "FAIL ") + name + (f"  [{info}]" if info != "" and not good else ""))
print(f"{ok}/{len(res)} passed")
