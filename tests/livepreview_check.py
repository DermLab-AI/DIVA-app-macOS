"""Training and the Live Preview (workbench/live_preview.py) in the running app, on CMU-1-Small-Region.svs labeled
Glass and Tissue from its tissue mask. Area classifier: with an untrained model the box is at the model's resolution,
the zoom locked, nothing drawn yet; Start training (the button then says Stop, nothing else) opens the box; it
redraws from the refits; a label changed while it trains joins; "Shade unsure areas" whitens where it can't decide; it
trains until Stop (all read, it goes on refining), then offers Train again and Continue training; continuing starts
from its fit, its curve
carries on and it reads further; a small pan reuses the features; the zoom lock; closing frees it. Area segmentation:
it trains until Stop, keeping its weights; Continue training starts from them and never ends worse than it started.
argv: project root."""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_live_")))
os.environ["DIVA_DEEP_REPORT_S"] = "0.05"         # area segmentation: a curve point every 0.05 s (normally 1 s)
os.environ["DIVA_DEEP_SNAP_S"] = "0.3"            # a network snapshot every 0.3 s (normally 3 s)
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PySide6.QtCore import Qt, QEventLoop, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as anno, features, live_preview as lp, theme, tissue_model as tm  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, TUNE_PX, folder_slides  # noqa: E402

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


def wait_job(limit=300):
    return wait_for(lambda: win.tissue_job is None, limit)


app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1500, 950); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
tab, v = win.tools.ai, win.viewer
v.animate = False
sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(sl); wait(800)
m = features.tissue_mask(sl, mpp=8.0)
px = sl.width / m.shape[1]
tissue = tm.mask_geometry(m, px)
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
tab.model["mpp"] = 0.5                            # (9 tiles here: room to stop early and continue)
tab._rebuild(); wait(50)
mdl = tab.model

# ---- an untrained model: the preview fills the view, at the model's resolution
win.live_preview.setChecked(True); wait(300)
want = lp.model_scale(sl, 0.5)
check("an untrained area model: the box at the model's resolution, the zoom locked, nothing drawn yet",
      v.tuning_visible and v.lp_snap and v.tune_px > TUNE_PX and
      v.zoom_lock is not None and abs(v.transform().m11() - want) < 1e-6 and v.lp_image is None and
      "once it trains" in v.lp_note, (v.transform().m11(), want, v.lp_note))
win.live_preview.setChecked(False); wait(200)

# ---- training
tm.PREVIEW_EVERY = 0.0                            # a refit after every tile here (normally every 1.5 s)
_collect = tm.collect_tile


def slow_collect(*a, **k):                          # a slower read, so a label can change while it reads
    time.sleep(0.6)
    return _collect(*a, **k)


tm.collect_tile = slow_collect
check("the button says Start training; the loss chart shows before training (empty)", tab.train_btn.text() ==
      "Start training" and tab.train_btn.isEnabled() and tab.curve.isVisible() and not tab.curve.has_data())
v.zoom_by(0.8); wait(400)
view_before = (v.transform().m11(), v.horizontalScrollBar().value(), v.verticalScrollBar().value())
tab._train_clicked(); wait(150)
job = win.tissue_job
snaps = []
job.snapshot.connect(lambda h: snaps.append(1))
check("Start training: the button says Stop (nothing else)",
      job is not None and tab.train_btn.text() == "Stop" and tab.continue_btn.isHidden())
view_now = (v.transform().m11(), v.horizontalScrollBar().value(), v.verticalScrollBar().value())
check("training leaves the Live Preview closed and the view where it was", not win.live_preview.isChecked()
      and not v.tuning_visible and not v.lp_snap and v.zoom_lock is None and view_now == view_before,
      (view_before, view_now))
tab.preview_btn.click(); wait(150)
check("its button opens it while it trains", win.live_preview.isChecked() and v.lp_snap and v.tune_px > TUNE_PX)
a_before = job.items[0][1][1].area
doc.record("grow")
tissue_l.annos[0] = anno.Annotation(anno.polygonal(tissue.buffer(-10 * px)), "polygon")
doc.changed(tissue_l)
joined = wait_for(lambda: job.items[0][1][1].area > a_before, 30)
check("a label changed while it trains joins it (its tiles read again)", joined and win.tissue_job is job)
got_img = wait_for(lambda: v.lp_image is not None, 60)
check("the box shows the model while it trains (redrawn from its refits)", got_img and "training" in v.lp_note
      and snaps, (v.lp_note, len(snaps)))
tab.unsure_box.setChecked(True); wait(100)
shaded = wait_for(lambda: "unsure" in v.lp_note, 30)
check("'Shade unsure areas' whitens where it can't decide (the share said)", shaded, v.lp_note)
tab.unsure_box.setChecked(False); wait(100)
wait_for(lambda: len(tab.curve.acc) >= 1, 60)
tab._train_clicked()                               # Stop, partway
tm.collect_tile = _collect
ended = wait_job()
met1 = dict(mdl.get("metrics") or {})
n1 = len(mdl["curve"]["t"])
check("Stop keeps what it has learned and says so; then Train again and Continue training",
      ended and mdl.get("trained") and met1.get("stopped") == "finish" and tab.run_status.text().startswith("Trained")
      and tab.train_btn.text() == "Train again" and not tab.continue_btn.isHidden() and tab.continue_btn.isEnabled(),
      (met1.get("stopped"), tab.run_status.text()))
said_c = []
_sp = tab.set_progress
tab.set_progress = lambda text, frac: (said_c.append(text), _sp(text, frac))
tab.continue_btn.click(); wait(150)
cjob = win.tissue_job
check("Continue training: from where it stopped (its fit), the button says Stop", cjob is not None and
      cjob.resume and tab.train_btn.text() == "Stop" and tab.continue_btn.isHidden())
all_read = wait_for(lambda: "All tiles read" in tab.run_status.text(), 240)
wait(3000)
check("... it never stops on its own: all read, it goes on refining its fit until Stop", all_read and
      win.tissue_job is cjob and tab.train_btn.text() == "Stop", tab.run_status.text())
tab._train_clicked()                               # Stop
ended = wait_job()
tab.set_progress = _sp
met2 = mdl.get("metrics") or {}
tl = mdl["curve"]["train"]
check("... it carries on from the tiles the first run read (none read again: no check areas, the training loss "
      "going on from where it was, not starting low again)", cjob.from_cache and
      not any(t.startswith("Reading validation") for t in said_c) and tl[n1] is not None and tl[n1 - 1] is not None
      and tl[n1] > 0.5 * tl[n1 - 1], (cjob.from_cache, said_c[:2], tl[n1 - 1:n1 + 2]))
cv2 = mdl["curve"]
check("... Stop keeps it; its curve carries on after the first one; it read further",
      ended and met2.get("stopped") == "finish" and len(cv2["t"]) > n1 and
      cv2["t"][n1] >= cv2["t"][n1 - 1] and met2.get("read_tiles", 0) > met1.get("read_tiles", 0),
      (met2.get("stopped"), n1, len(cv2["t"]), met1.get("read_tiles"), met2.get("read_tiles")))
from PySide6.QtWidgets import QPushButton  # noqa: E402
wide = [b.text() for b in tab.findChildren(QPushButton) if b.isVisible() and
        b.mapTo(tab, b.rect().topRight()).x() > tab.viewport().width() + 1]
check("the Train tab fits its panel: Train again and Continue training one under the other, nothing past the edge",
      tab.widget().width() <= tab.viewport().width() and not wide and
      tab.continue_btn.y() > tab.train_btn.y(), (tab.widget().width(), tab.viewport().width(), wide))
i_vm = tab.val_mode.currentIndex()
tab.val_mode.setCurrentIndex(1 - i_vm); tab._val_mode_changed(1 - i_vm)
wait(100)
pal = tab.continue_btn.palette()
check("a setting changed after training: Continue training grayed out (it looks it) and a line says why",
      not tab.continue_btn.isEnabled() and tab.ready_hint.isVisible() and
      tab.ready_hint.text().startswith("Can't continue") and
      tab.continue_btn.styleSheet() == "" and app.styleSheet().count("QPushButton:disabled") == 1,
      (tab.continue_btn.isEnabled(), tab.ready_hint.text()))
tab.val_mode.setCurrentIndex(i_vm); tab._val_mode_changed(i_vm); wait(100)
from PySide6.QtCore import QPoint as _QP, QPointF as _QPF  # noqa: E402
from PySide6.QtGui import QWheelEvent as _QWE  # noqa: E402
tab.train_step.set_open(True); tab.run_step.set_open(True); wait(100)
tab.ensureWidgetVisible(tab.res_combo); wait(100)
before = (tab.res_combo.currentIndex(), tab.val_row.slider.value(), tab.min_area.value())
sb = tab.verticalScrollBar()
sb.setValue(sb.maximum() // 2); pos0 = sb.value()
errs = []
_hook = sys.excepthook
sys.excepthook = lambda *e: errs.append(e[0].__name__)       # (an error in the wheel's handling: caught here)
for w in (tab.res_combo, tab.val_row.slider, tab.min_area, tab.verticalScrollBar()):
    c = _QPF(w.rect().center())
    QApplication.sendEvent(w, _QWE(c, _QPF(w.mapToGlobal(c.toPoint())), _QP(), _QP(0, -120), Qt.NoButton,
                                   Qt.NoModifier, Qt.NoScrollPhase, False))
    wait(50)
sys.excepthook = _hook
check("scrolling the tab with the pointer over Resolution, the kept-back slider, Min. size or the scrollbar itself "
      "scrolls the tab, changes none of them and raises no error (it once passed the wheel to the scrollbar, which "
      "passed it back, until the stack overflowed)", (tab.res_combo.currentIndex(), tab.val_row.slider.value(),
                                                      tab.min_area.value()) == before and sb.value() != pos0
      and not errs, (before, sb.value(), pos0, errs[:3]))
wait(400)
eng = win.tools.ai.host.engine
cache = eng._cache
v.horizontalScrollBar().setValue(v.horizontalScrollBar().value() + 15); wait(600)
check("a small pan reuses the features (only the model step reruns)", eng._cache is cache)
said = []
win.notify = lambda text, ms=0, *a, **k: said.append(text)
v.zoom_step(1 / 8); v.zoom_to_mag(2); v.fit(); v.zoom_by(0.5); wait(300)
del win.notify
check("the zoom is locked while the preview is open, saying why", abs(v.transform().m11() - want) < 1e-6 and said
      and "Zoom locked" in said[0], (v.transform().m11(), said[:1]))
if len(sys.argv) > 2:                              # a picture of it, for a look
    win.grab().save(str(Path(sys.argv[2]) / "livepreview_classifier.png"))
win.live_preview.setChecked(False); wait(200)
v.zoom_step(1 / 2); wait(300)
check("closing it: plain again and the zoom free", not v.tuning_visible and not v.lp_snap and v.tune_px == TUNE_PX
      and v.zoom_lock is None and abs(v.transform().m11() - want / 2) < 1e-6)

# ---- area segmentation: until Stop; Continue training from its weights
tab.duplicate_model("deep"); wait(100)
dm = tab.model
tab._train_clicked(); wait(150)
wait_for(lambda: len(tab.curve.train) >= 40, 600)    # (a report every 0.05 s here)
tab._train_clicked()                               # Stop
wait_job(600)
d1 = dict(dm.get("metrics") or {})
check("segmentation: it trains until Stop, keeping its weights to continue from", dm.get("trained") and
      d1.get("stopped") == "finish" and "state" in dm["head"] and not tab.continue_btn.isHidden()
      and tab.continue_btn.isEnabled(), d1.get("stopped"))
tab.continue_btn.click(); wait(150)
djob = win.tissue_job
import io as _io  # noqa: E402
import torch  # noqa: E402
saved = torch.load(_io.BytesIO(bytes(np.asarray(dm["head"]["state"], np.uint8))), map_location="cpu")
check("segmentation: its saved weights come with AdamW's state and learning rate (so continuing keeps its momentum)",
      isinstance(saved, dict) and saved.get("opt", {}).get("state") and saved.get("lr_k") is not None,
      list(saved) if isinstance(saved, dict) else type(saved))
check("segmentation: Continue training starts from its weights", djob is not None and djob.resume)
n_d = len(tab.curve.train)
wait_for(lambda: len(tab.curve.train) >= n_d + 30, 600)
tab._train_clicked()                               # Stop
wait_job(600)
d2 = dm.get("metrics") or {}
check("... and never ends worse than it started (the weights it started from count as the best until beaten)",
      dm.get("trained") and d2.get("accuracy", 0) >= d1.get("accuracy", 0) - 0.02, (d1.get("accuracy"),
                                                                                       d2.get("accuracy")))
got = []                                          # its Live Preview: drawn from the trained network
tab.host.preview_refresh()                         # (makes the engine, if nothing has)
tab.host.engine.ready.connect(got.append)
win.live_preview.setChecked(True)
wait_for(lambda: got, 60)
check("segmentation: Live Preview draws the trained model", got and got[-1].get("image") is not None,
      [g.get("note") for g in got[-2:]])
win.live_preview.setChecked(False); wait(200)

win.close()
ok = sum(r[1] for r in res)
for name, good, info in res:
    print(("PASS " if good else "FAIL ") + name + (f"  [{info}]" if info != "" and not good else ""))
print(f"{ok}/{len(res)} passed")
