"""Train the nucleus detector on dots in a checked area: the split, the page, a real training, a run, the preview."""
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import shapely
from PySide6.QtCore import QEventLoop, QPointF, QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

root = Path(sys.argv[1]).resolve()
shots = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
sys.path.insert(0, str(root))
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_detector_")

from workbench import annotations as anno, cells, dialogs, nuclei, nucleus_training as nt, pickers, theme  # noqa: E402
from workbench import tissue_model as tm  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

ini = Path(os.environ["DIVA_DATA"]) / "test-preferences.ini"
dialogs.settings = lambda: QSettings(str(ini), QSettings.IniFormat)


def wait_for(condition, seconds=10):
    until = time.monotonic() + seconds
    while not condition() and time.monotonic() < until:
        loop = QEventLoop()
        QTimer.singleShot(50, loop.quit)
        loop.exec()
    return bool(condition())


def check(description, success, detail=""):
    if not success:
        raise AssertionError(f"{description}: {detail}")
    print(f"PASS {description}", flush=True)


class Fake:
    def __init__(self, path):
        self.path, self.mpp, self.name = path, 0.25, path


# ---- the split and the score, on made-up dots
rng = np.random.default_rng(1)
xy = rng.uniform(0, 4000, (800, 2))
area = shapely.box(0, 0, 3000, 4000)
src = nt.regroup([nt.Source(Fake("a.svs"), area, xy), nt.Source(Fake("b.svs"), area, xy + 1),
                  nt.Source(Fake("a.svs"), area, xy)])
check("only dots inside the layer count", src[0].inside.sum() == (xy[:, 0] < 3000).sum())
check("copies of one image are kept on the same side", [s.group for s in src] == [0, 1, 0])
sp = nt.Split(src, 0.2, "areas")
n_train, n_held = nt.counts(src, sp)
check("about a fifth of the dots are kept back", sp.checked and abs(n_held / (n_train + n_held) - 0.2) < 0.03,
      (n_train, n_held))
p = src[0].xy
side = sp.side(src[0], p)
block = np.floor(p / nt.BLOCK).astype(int) @ [1, 1000]
check("a square is on one side as a whole", all(len(set(side[block == b])) == 1 for b in np.unique(block)))
check("... the same one every time", np.array_equal(side, nt.Split(src, 0.2, "areas").side(src[0], p)))
by_slide = nt.Split(src, 0.2, "slides")
check("whole slides: one image kept back, the other trains",
      len(by_slide.groups) == 1 and 0 < nt.counts(src, by_slide)[1] < sum(s.inside.sum() for s in src))
check("one slide can't be split by slides, a single spot can't be split by areas",
      not nt.Split(src[:1], 0.2, "slides").checked
      and not nt.Split([nt.Source(Fake("a"), area, [[10, 10], [12, 12]])], 0.2, "areas").checked)
check("off: nothing kept back", nt.counts(src, nt.Split(src, 0.2, "off"))[1] == 0)
found, dots = np.array([[0., 0], [3, 0], [50, 50], [90, 90]]), np.array([[1., 0], [53, 50], [70, 0]])
s = nt.score([(found, np.array([1, 1, 1, 0], bool), dots, np.ones(3, bool))])
check("the score pairs each find with one dot at most", (s["precision"], s["recall"]) == (2 / 3, 2 / 3), s)
s = nt.score([(np.array([[0., 0]]), np.array([True]), np.array([[2., 0]]), np.array([False]))])
check("a find whose dot is just outside is not a mistake", s["precision"] == 0 and s["dots"] == 0)

# ---- the trained network gives what its head gives on the sampled features
head = {k: rng.normal(0, 0.05, v).astype(np.float32) for k, v in nuclei.HEAD_SHAPES.items()}
x = nuclei.net_input(rng.integers(0, 255, (128, 128, 3), np.uint8))
maps = nuclei.session("instanseg", features_out=True)[0].run(None, {"x": x})
got = nuclei.session("instanseg", head)[0].run(None, {"x": x})[0][0, 0, 62, 41]
rr, cc = np.mgrid[60:65, 39:44].reshape(2, -1)
f = nt.sample(maps, rr, cc).astype(np.float32)
want = 1 / (1 + np.exp(-(np.maximum(f @ head["w1"].T + head["b1"], 0) @ head["w2"] + head["b2"]).mean()))
check("running = training: the same features, the same answer", abs(got - want) < 1e-3, (got, want))

# ---- it trains until told to stop and gives back the best epoch, not the last
Xf = rng.normal(0, 1, (600, nuclei.N_FEATURES)).astype(np.float16)
kf = (Xf[:, 0] + rng.normal(0, 1.5, 600) > 0).astype(int)
Xv = rng.normal(0, 1, (300, nuclei.N_FEATURES)).astype(np.float16)
kv = (Xv[:, 0] + rng.normal(0, 1.5, 300) > 0).astype(int)
seen = []
best = nt.fit(Xf, kf, (Xv, kv), on_epoch=lambda e, loss, val, b: seen.append((e, val, b)) or e == 45)
lowest = min(seen, key=lambda q: q[1])
check("training goes on until stopped, long after the best epoch", len(seen) == 45 and lowest[0] < 25, lowest)
check("each new best is noted as it comes", [q[2] for q in seen] == [min(seen[:i + 1], key=lambda q: q[1])[0] for i in range(45)])
same = nt.fit(Xf, kf, (Xv, kv), on_epoch=lambda e, *_a: e == lowest[0])
check("the best epoch is what it returns", all(np.array_equal(best[k], same[k]) for k in best))

# ---- it starts as InstanSeg's answer, and only a better cell score replaces that
check("with few dots an epoch must be clearly better", nt.gain(0.92, 400) > 0.013 and nt.gain(0.92, 1e6) == nt.GAIN)
two = nt.Source(Fake("c.svs"), shapely.union_all([shapely.box(0, 0, 1000, 1000), shapely.box(2000, 0, 3000, 1000)]),
                [(100 * k, 500) for k in range(1, 9)] + [(2100, 500)])
finds_ = np.array([(100 * k, 500) for k in range(1, 9)] + [(2000 + 100 * k, 500) for k in range(1, 9)]) / two.f
check("a shape where most finds have no dot is told apart from a dotted one", nt.half_dotted(two, finds_) == (1, 2))
kept = nt.fit(Xf, kf, (Xv, kv), on_epoch=lambda e, *_a: e == 3, judge=lambda h: (0.5, 0.4), bar=0.9)
check("no epoch above InstanSeg: InstanSeg is kept", kept.get("plain") == 1 and nuclei.learned(kept) is None)
nuclei.validate_head(kept)
told = []
marks = iter([0.91, 0.95, 0.93])
up = nt.fit(Xf, kf, (Xv, kv), on_epoch=lambda e, loss, val, b, s: told.append(b) or e == 3,
            judge=lambda h: (next(marks), 0.4), bar=0.9)
check("the epoch with the best score is kept, with its cut-off",
      told == [1, 2, 2] and not up.get("plain") and round(float(up["cut"]), 2) == 0.4, told)
rgb = rng.integers(0, 255, (128, 128, 3), np.uint8)
a_, b_ = nuclei.detect_tile("instanseg", rgb, head=kept), nuclei.detect_tile("instanseg", rgb)
check("a kept InstanSeg finds what InstanSeg finds", all(np.array_equal(p, q) for p, q in zip(a_, b_)))

# ---- the page
app = QApplication.instance() or QApplication([])
theme.apply(app)
from workbench import tissue_model as _tm  # noqa: E402
if not _tm.TRAIN_DETECTOR:                       # (kept off in DIVA for now: the code is still checked)
    _tm.TYPES.insert(2, _tm.DETECTOR_TYPE)
win = MainWindow()
win.resize(1500, 1150)
win.show()
QTest.qWaitForWindowExposed(win)
view, tab, host = win.viewer, win.tools.ai, win.tools.ai.host
view.animate = False
host.confirm = lambda *a: False
slide = next(s for folder in DATABASE for s in folder_slides(folder) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(slide)
QTest.qWait(400)
win.tools.tabs.setCurrentWidget(tab)
tab.new_model("cells")
tab._finish_rename()
m = tab.model
check("a new detector is ready to run and says what it starts from",
      tab.status.text() == "Ready" and tab.run_btn.isEnabled() and tab.type_label.text() == "Starts from InstanSeg")
check("it has Slides, Train and Run, no Classes", [q.isVisible() for q in tab.sections[:4]] == [False, True, True, True])
check("Train waits and says why", not tab.train_btn.isEnabled() and tab.ready_hint.text() == "Add a slide first")
check("+ says the slide has no annotations", "no annotations" in tab.add_slide_entries()[0][0])

# the dots: the darker half of what InstanSeg finds in an area, plus dots outside it that must not count
box = (300, 300, 1500, 2000)
xs, ys, sc = nuclei.detect(slide, "instanseg", (box[0], box[1], box[2] - box[0], box[3] - box[1]), use_mask=False)
grey = nuclei.read_at(slide, 0, 0, slide.width, slide.height, 0.5)[..., :3].mean(-1)
k = 0.5 / slide.mpp
dark = np.array([grey[int(y / k) - 3:int(y / k) + 4, int(x / k) - 3:int(x / k) + 4].mean() for x, y in zip(xs, ys)])
pick = dark < np.median(dark)
win.add_detected_cells(slide, np.append(xs[pick], 1800), np.append(ys[pick], 1800), np.append(sc[pick], 1))
doc = win.annotation_doc(slide)
layer = anno.Layer("Checked", "#5aa0e6")
layer.annos.append(anno.Annotation(shapely.box(*box).buffer(3), "polygon"))
doc.layers = [layer]
doc.changed()
tab.refresh_counts()
entries = tab.add_slide_entries()
check("+ offers the open slide's layers", entries[0][2] is False and [e[0] for e in entries[1:]] == ["Checked"], entries)
entries[1][1]()
row = tab.slide_list.topLevelItem(0)
n = int(pick.sum())
check("the slide's row names its layer and the dots inside it", row.text(1) == f"Checked: {n:,}", (row.text(1), n))
check("the split is said, and Train is ready",
      tab.train_btn.isEnabled() and "held-out dots" in tab.validation_hint.text()
      and sum(int(w.replace(",", "")) for w in tab.validation_hint.text().split() if w[0].isdigit()) == n,
      tab.validation_hint.text())
win.undo()
check("undo takes the slide off the list", not tab.slide_list.topLevelItemCount())
win.redo()
check("... and redo puts it back", tab.slide_list.topLevelItemCount() == 1)
tab.set_left_out([slide])
check("a slide left out stops counting", tab.ready_hint.text() == "Tick at least one slide")
tab.set_left_out([slide], False)
cs = win.cell_set(slide)
before = tab._summary[0][2][0]
win.add_detected_cells(slide, np.array([302.]), np.array([302.]), np.array([1.]))
check("a new dot joins by itself", wait_for(lambda: tab._summary[0][2][0] == before + 1, 5))
tab.set_dot_layer(slide, 10 ** 9)
check("a layer that is gone is pointed out", "No layer" in tab.slide_list.topLevelItem(0).text(1))
win.undo()

# ---- training it
QTest.mouseClick(tab.train_btn, Qt.LeftButton)
check("training starts and offers Stop", wait_for(lambda: tab.train_btn.text() == "Stop", 20))
QTest.qWait(300)
QTest.mouseClick(tab.train_btn, Qt.LeftButton)
check("Stop leaves the detector untrained", wait_for(lambda: win.tissue_job is None, 60) and not m.get("trained"))
QTest.mouseClick(tab.train_btn, Qt.LeftButton)
check("it reaches its epochs", wait_for(lambda: tab.run_status.text().startswith("Epoch"), 120), tab.run_status.text())
t0 = time.monotonic()
check("it goes on by itself, one epoch after another", wait_for(lambda: len(tab.curve.train) > 30, 60)
      and win.tissue_job is not None, len(tab.curve.train))
print(f"{len(tab.curve.train)} epochs shown after {time.monotonic() - t0:.1f} s: {tab.curve.tx[-3:]}")
gaps, last = [], time.monotonic()
until = last + 2
while time.monotonic() < until:
    QTest.qWait(5)
    gaps.append(time.monotonic() - last)
    last = time.monotonic()
print(f"the window answers within {np.percentile(gaps, 99) * 1000:.0f} ms (99 %), {max(gaps) * 1000:.0f} ms at worst")
win.grab().save(str(shots / "detector_training.png"))
QTest.mouseClick(tab.train_btn, Qt.LeftButton)
wait_for(lambda: win.tissue_job is None, 90)
met = m.get("metrics") or {}
check("training finishes", m.get("trained") and tab.status.text() == "Trained", tab.run_status.text())
print("   ", met, flush=True)
check("it beats plain InstanSeg on what it was taught", met["f1"] > met["plain"]["f1"] + 0.03)
check("the page shows both scores", "Score" in tab.metrics.text() and "InstanSeg alone" in tab.metrics.text())
check("the curve shows training and validation loss", tab.curve.train and tab.curve.val)
check("the graph's time starts with the training", m["curve"]["t"][0] < 1.5, m["curve"]["t"])
cv = m["curve"]
check("the graph shows the cell score against InstanSeg's", tab.curve.score and 0 <= tab.curve.plain <= 1)
check("Stop keeps the epoch that found the cells best", cv["checkpoint"]["score"] >= max(cv["score"])
      and cv["checkpoint"]["score"] > cv["plain"]
      and met["saved_epoch"] == cv["checkpoint"]["epoch"] and f"Saved epoch {met['saved_epoch']}" in tab.run_status.text(),
      (met["saved_epoch"], tab.run_status.text()))
check("lists say Trained too", pickers.model_state(m) == "Trained" and pickers.model_runnable(m))
win.grab().save(str(shots / "detector_trained.png"))

# ---- running it
region = (box[0], box[1], box[2] - box[0], box[3] - box[1])
host.run(m, [slide], region=region)
check("the trained detector runs", wait_for(lambda: win.jobs.busy() == 0 and win.tissue_job is None, 120))
run = win.shown_run(slide)
objs = win.run_store.objects(run["id"])
check("the run says it was trained", run["record"]["detector"]["trained"]["version"] == nuclei.head_version(m["head"]))
check("a detector of your own runs at the finer size",
      nuclei.model_mpp(m) == nuclei.USER_MPP == run["record"]["mpp"] == run["record"]["detector"]["mpp"]
      and round(float(m["head"]["mpp"]), 4) == nuclei.USER_MPP, run["record"]["mpp"])
check("... trained or not; only the built-in one stays at InstanSeg's own",
      nuclei.model_mpp(dict(m, trained=False, head=None)) == nuclei.USER_MPP
      and nuclei.model_mpp(host.detector_model()) == nuclei.model_mpp(None) == 0.5)
old = dict(m, head={k: v for k, v in m["head"].items() if k != "mpp"}, stale=False)
tm._check_reading_size(old)
check("one trained before at 0.5 says it needs retraining", old["stale"] is True)
check("it finds something else than plain InstanSeg", 0 < len(objs["cx"]) != len(xs), (len(objs["cx"]), len(xs)))
view._set_view(1.0, QPointF(900, 1100))
win.live_preview.setChecked(True)
check("Live Preview shows the trained detector", wait_for(lambda: view.lp_image is not None
                                                           and "nuclei in the box" in view.lp_note, 60))
check("... with its own nuclei", win.tools.ai.host.engine._cache[0][3] == nuclei.head_version(m["head"]))
win.live_preview.setChecked(False)

# ---- kept, and as a file
win._store.flush()
again = next(q for q in win.model_store.all() if q["id"] == m["id"])
check("the training and its slides are saved", again["dot_layers"] == m["dot_layers"]
      and nuclei.head_version(again["head"]) == nuclei.head_version(m["head"]))
path = Path(os.environ["DIVA_DATA"]) / "d.npz"
tm.write_model(m, path)
back = tm.read_model(path)
check("a model file carries the training, not this database's slides",
      back["trained"] and not back.get("dot_layers") and nuclei.head_version(back["head"]) == nuclei.head_version(m["head"]))
view._set_view(1.0, QPointF(900, 1100))
doc = win.annotation_doc(slide)
shapes = lambda: sum(len(l.annos) for l in doc.layers)
tab.run_scope.setCurrentIndex(tab.run_scope.findData("view"))
check("running the view offers to annotate it, unticked", tab.view_anno.isVisible() and not tab.view_anno.isChecked())
was = shapes()
tab.view_anno.setChecked(True)
want = host.view_region()
QTest.mouseClick(tab.run_btn, Qt.LeftButton)
made = doc.layers[doc.active].annos[-1].geom.bounds
check("... and draws its rectangle when it runs", shapes() == was + 1
      and np.allclose(made, (want[0], want[1], want[0] + want[2], want[1] + want[3]), atol=1), (made, want))
wait_for(lambda: win.jobs.busy() == 0 and win.tissue_job is None, 120)
win.undo()
tab.view_anno.setChecked(False)
tab.run_scope.setCurrentIndex(tab.run_scope.findData("slide"))
check("the box is only there for the view", not tab.view_anno.isVisible())
tab.set_dot_layer(slide, None)
check("changing its slides asks for retraining", tab.status.text() == "Needs retraining" and tab.run_btn.isEnabled())
QTest.qWait(300)
win.close()
